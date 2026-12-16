//! Streaming Dual-R1CS matrix combiners (`s1` over `F_2`, `s2` over `GF(2^128)`) and
//! coprocessor bus metadata for `#![no_std]` MagnetarVM verification.
//!
//! Instead of materializing thousands of `SparseRow` structs in heap memory (which would
//! allocate megabytes inside a constrained zkVM guest), every circuit streams its rows
//! straight into [`R1csCombAccum`], keeping peak RAM proportional to `row_bits`.

use alloc::vec;
use alloc::vec::Vec;

use crate::bus::{TAG_GF128, TAG_GF128_DOT, TAG_KECCAK, TAG_SHA256};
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

struct R1csCombAccum {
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

impl R1csCombAccum {
    fn new(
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

    #[inline(always)]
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
    fn push_s1(&mut self, a: &[u16], b: &[u16], c: &[u16]) {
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
    fn acc_gf_slice(&mut self, terms: &[(u16, GuestGf128)], scale: GuestGf128) {
        if scale.is_zero() {
            return;
        }
        for &(c, coeff) in terms {
            let v = if coeff == GuestGf128::ONE {
                scale
            } else {
                let mut prod = scale;
                crate::sys_gf128_mul(&mut prod.0, &coeff.0);
                prod
            };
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
    fn push_s2_packed_eq(
        &mut self,
        a: &[u16],
        w1: usize,
        bits1: usize,
        w2: Option<(usize, usize)>,
        extra: &[(u16, GuestGf128)],
    ) {
        let mut b = Vec::with_capacity(bits1 + w2.map_or(0, |(_, k)| k) + extra.len());
        b.extend_from_slice(extra);
        push_packed_word(&mut b, w1, bits1, 0);
        if let Some((col2, bits2)) = w2 {
            push_packed_word(&mut b, col2, bits2, 0);
        }
        self.push_s2_u(a, &b, &[]);
    }

    #[inline(never)]
    fn push_s2_mux(&mut self, sel_col: usize, lo: usize, hi: usize, out: usize, bits: usize) {
        let mut b = Vec::with_capacity(bits * 2);
        push_packed_word(&mut b, lo, bits, 0);
        push_packed_word(&mut b, hi, bits, 0);
        let mut c = Vec::with_capacity(bits * 2);
        push_packed_word(&mut c, out, bits, 0);
        push_packed_word(&mut c, lo, bits, 0);
        self.push_s2(&[(sel_col as u16, GuestGf128::ONE)], &b, &c);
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

    fn finish(self) -> (Vec<GuestGf128>, GuestGf128) {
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
const COL_JALR_TARGET: usize = 448 + 16;
const COL_CSHIFT_MASK: usize = 448 + 32;
const COL_ALIGN_MASK: usize = 448 + 38;
const COL_REG_RS1: usize = 512;
const COL_REG_RS2: usize = 576;
const COL_REG_RD: usize = 640;
const COL_RAM_OLD: usize = 704;
const COL_SHIFT_OUT: usize = 768;
const COL_BC_IMM: usize = 832;
const COL_FALLTHROUGH_MPC: usize = 896 + 16;
const COL_BRANCH_MPC: usize = 896 + 32;
const COL_BC_FLAGS: usize = 960;
const COL_RAM_ADDR: usize = 992;
const COL_BUS_AUX: usize = 1024;
const COL_CONST_ONE: usize = 2048;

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
    let out_len = if with_bus_aux { 2048 } else { TOTAL_WITNESS_BITS };
    let mut acc = R1csCombAccum::new(out_len, COL_CONST_ONE, r_row_1, r_row_2, *alpha, gamma);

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
    let one = GuestGf128::ONE;
    let c1 = COL_CONST_ONE as u16;
    let all_ones_64 = GuestGf128::from_u128(u64::MAX as u128);
    let fl = |bit: usize| (COL_BC_FLAGS + bit) as u16;
    let cout_col = (COL_ADDER_CARRY + 63) as u16;

    // 1. ALU A selection (3 rows)
    acc.push_s2_packed_eq(&[fl(F_A_RS1)], COL_ALU_A, 64, Some((COL_REG_RS1, 64)), &[]);
    {
        let mut b = vec![(c1, all_ones_64)];
        push_packed_word(&mut b, COL_ALU_A, 64, 0);
        push_packed_word(&mut b, COL_REG_RS1, 64, 0);
        push_packed_word(&mut b, COL_REG_RS2, 64, 0);
        acc.push_s2_u(&[fl(F_A_EQ)], &b, &[]);
    }
    acc.push_s2_packed_eq(
        &[c1, fl(F_A_RS1), fl(F_A_EQ)],
        COL_ALU_A,
        64,
        None,
        &[],
    );

    // 2. ALU B selection (5 rows)
    let ones_term = [(c1, all_ones_64)];
    for &(flag, src_col, invert) in &[
        (F_B_RS2, COL_REG_RS2, false),
        (F_B_NOT_RS2, COL_REG_RS2, true),
        (F_B_IMM, COL_BC_IMM, false),
        (F_B_NOT_IMM, COL_BC_IMM, true),
    ] {
        acc.push_s2_packed_eq(
            &[fl(flag)],
            COL_ALU_B,
            64,
            Some((src_col, 64)),
            if invert { &ones_term } else { &[] },
        );
    }
    acc.push_s2_packed_eq(
        &[c1, fl(F_B_RS2), fl(F_B_NOT_RS2), fl(F_B_IMM), fl(F_B_NOT_IMM)],
        COL_ALU_B,
        64,
        None,
        &[],
    );

    // 3. Direct copies + low_addr + RAM address binding (5 rows)
    acc.push_s2_packed_eq(&[c1], COL_MEM_OLD_COPY, 64, Some((COL_RAM_OLD, 64)), &[]);
    acc.push_s2_packed_eq(&[c1], COL_RS2_COPY, 64, Some((COL_REG_RS2, 64)), &[]);
    {
        let mut b = Vec::with_capacity(16);
        push_packed_word(&mut b, COL_LOW_ADDR, 3, 0);
        push_adder_sum_packed(&mut b, 0, 3);
        acc.push_s2_u(&[c1], &b, &[]);
    }
    {
        let mut b = vec![(c1, GuestGf128::from_u128((ram_base >> 3) as u128))];
        push_packed_word(&mut b, COL_RAM_ADDR, 32, 0);
        push_adder_sum_packed(&mut b, 3, 61);
        acc.push_s2_u(&[fl(F_IS_MEM)], &b, &[]);
    }
    acc.push_s2_packed_eq(&[c1, fl(F_IS_MEM)], COL_RAM_ADDR, 32, None, &[]);

    // 4. Sub-word load lane extraction muxes (3 rows)
    acc.push_s2_mux(COL_LOW_ADDR + 2, COL_MEM_OLD_COPY, COL_MEM_OLD_COPY + 32, COL_W32, 32);
    acc.push_s2_mux(COL_LOW_ADDR + 1, COL_W32, COL_W32 + 16, COL_W16, 16);
    acc.push_s2_mux(COL_LOW_ADDR, COL_W16, COL_W16 + 8, COL_W8, 8);

    // 5. Sign extension bit `rd_sign_bit` (5 rows)
    {
        let mut b = vec![(COL_RD_SIGN_BIT as u16, one)];
        push_adder_sum_packed(&mut b, 31, 1);
        acc.push_s2(&[(fl(F_RD_SUMW), one)], &b, &[]);
    }
    for &(flag, bit_col) in &[
        (F_SEXT_W32, COL_W32 + 31),
        (F_SEXT_W16, COL_W16 + 15),
        (F_SEXT_W8, COL_W8 + 7),
    ] {
        acc.push_s2(
            &[(fl(flag), one)],
            &[(COL_RD_SIGN_BIT as u16, one), (bit_col as u16, one)],
            &[],
        );
    }
    acc.push_s2(
        &[
            (c1, one),
            (fl(F_RD_SUMW), one),
            (fl(F_SEXT_W32), one),
            (fl(F_SEXT_W16), one),
            (fl(F_SEXT_W8), one),
        ],
        &[(COL_RD_SIGN_BIT as u16, one)],
        &[],
    );

    // 6. Signed comparison `lt_signed` (1 row)
    acc.push_s2(
        &[((COL_ALU_A + 63) as u16, one), ((COL_ALU_B + 63) as u16, one)],
        &[((COL_ALU_A + 63) as u16, one), (c1, one), (cout_col, one)],
        &[(COL_LT_SIGNED as u16, one), ((COL_ALU_A + 63) as u16, one)],
    );

    // 7. Branch condition `branch_taken` (3 rows)
    acc.push_s2(
        &[(fl(F_BR_CARRY), one), (fl(F_BR_NOT_CARRY), one)],
        &[(COL_BRANCH_TAKEN as u16, one), (cout_col, one), (fl(F_BR_NOT_CARRY), one)],
        &[],
    );
    acc.push_s2(
        &[(fl(F_BR_LTS), one), (fl(F_BR_GES), one)],
        &[(COL_BRANCH_TAKEN as u16, one), (COL_LT_SIGNED as u16, one), (fl(F_BR_GES), one)],
        &[],
    );
    acc.push_s2(
        &[
            (c1, one),
            (fl(F_BR_CARRY), one),
            (fl(F_BR_NOT_CARRY), one),
            (fl(F_BR_LTS), one),
            (fl(F_BR_GES), one),
        ],
        &[(COL_BRANCH_TAKEN as u16, one), (fl(F_IS_JAL), one)],
        &[],
    );

    // 8. `next_mpc` and `jalr_target` (2 rows)
    acc.push_s2_mux(COL_BRANCH_TAKEN, COL_FALLTHROUGH_MPC, COL_BRANCH_MPC, COL_NEXT_MPC, 16);
    {
        let mut b = vec![
            (c1, GuestGf128::from_u128(((rom_base >> 17) as u128) << 16)),
            ((COL_JALR_TARGET + 15) as u16, GuestGf128::from_u128(1u128 << 63)),
        ];
        push_packed_word(&mut b, COL_JALR_TARGET, 15, 1);
        push_adder_sum_packed(&mut b, 1, 63);
        acc.push_s2_u(&[fl(F_IS_JALR)], &b, &[]);
    }

    // 9. `rd_val` selection (17 rows)
    {
        let mut b = Vec::with_capacity(256);
        push_packed_word(&mut b, COL_REG_RD, 64, 0);
        push_adder_sum_packed(&mut b, 0, 64);
        acc.push_s2_u(&[fl(F_RD_SUM)], &b, &[]);
    }
    {
        let mut b = vec![(COL_RD_SIGN_BIT as u16, mask_bits_gf128(32, 64))];
        push_packed_word(&mut b, COL_REG_RD, 64, 0);
        push_adder_sum_packed(&mut b, 0, 32);
        acc.push_s2_u(&[fl(F_RD_SUMW)], &b, &[]);
    }
    acc.push_s2_packed_eq(&[fl(F_RD_AND)], COL_REG_RD, 64, Some((COL_AND_OUT, 64)), &[]);
    {
        let mut b = Vec::with_capacity(192);
        push_packed_word(&mut b, COL_REG_RD, 64, 0);
        push_packed_word(&mut b, COL_ALU_A, 64, 0);
        push_packed_word(&mut b, COL_ALU_B, 64, 0);
        acc.push_s2_u(&[fl(F_RD_XOR)], &b, &[]);
    }
    {
        let mut b = Vec::with_capacity(256);
        push_packed_word(&mut b, COL_REG_RD, 64, 0);
        push_packed_word(&mut b, COL_ALU_A, 64, 0);
        push_packed_word(&mut b, COL_ALU_B, 64, 0);
        push_packed_word(&mut b, COL_AND_OUT, 64, 0);
        acc.push_s2_u(&[fl(F_RD_OR)], &b, &[]);
    }
    acc.push_s2_packed_eq(&[fl(F_RD_LTU)], COL_REG_RD, 64, None, &[(c1, one), (cout_col, one)]);
    acc.push_s2_packed_eq(&[fl(F_RD_LTS)], COL_REG_RD, 64, None, &[(COL_LT_SIGNED as u16, one)]);
    acc.push_s2_packed_eq(&[fl(F_RD_SHIFT)], COL_REG_RD, 64, Some((COL_SHIFT_OUT, 64)), &[]);
    acc.push_s2_u(
        &[fl(F_RD_COND_SHIFT)],
        &[(COL_COND_SHIFT_BIT as u16, one)],
        &[(COL_CSHIFT_EN as u16, one)],
    );
    acc.push_s2_packed_eq(&[COL_CSHIFT_EN as u16], COL_REG_RD, 64, Some((COL_SHIFT_OUT, 64)), &[]);
    acc.push_s2_packed_eq(
        &[fl(F_RD_COND_SHIFT), COL_CSHIFT_EN as u16],
        COL_REG_RD,
        64,
        Some((COL_REG_RS1, 64)),
        &[],
    );
    for &(flag, src_col, bits) in &[
        (F_RD_IMM, COL_BC_IMM, 64usize),
        (F_RD_LD, COL_MEM_OLD_COPY, 64),
        (F_RD_LW, COL_W32, 32),
        (F_RD_LH, COL_W16, 16),
        (F_RD_LB, COL_W8, 8),
    ] {
        let sign_ext = [(COL_RD_SIGN_BIT as u16, mask_bits_gf128(bits, 64))];
        acc.push_s2_packed_eq(
            &[fl(flag)],
            COL_REG_RD,
            64,
            Some((src_col, bits)),
            if bits < 64 { &sign_ext } else { &[] },
        );
    }
    acc.push_s2_packed_eq(
        &[
            c1,
            fl(F_RD_SUM),
            fl(F_RD_SUMW),
            fl(F_RD_AND),
            fl(F_RD_XOR),
            fl(F_RD_OR),
            fl(F_RD_LTU),
            fl(F_RD_LTS),
            fl(F_RD_SHIFT),
            fl(F_RD_COND_SHIFT),
            fl(F_RD_IMM),
            fl(F_RD_LD),
            fl(F_RD_LW),
            fl(F_RD_LH),
            fl(F_RD_LB),
            fl(F_RD_MULDIV),
        ],
        COL_REG_RD,
        64,
        None,
        &[],
    );

    // 10. Conditional shift selector mask & `cond_shift_bit` (8 rows)
    acc.push_s2_packed_eq(&[fl(F_RD_COND_SHIFT)], COL_CSHIFT_MASK, 6, Some((COL_BRANCH_MPC, 6)), &[]);
    acc.push_s2_packed_eq(&[c1, fl(F_RD_COND_SHIFT)], COL_CSHIFT_MASK, 6, None, &[]);
    for s in 0..6 {
        acc.push_s2_u(
            &[(COL_CSHIFT_MASK + s) as u16],
            &[(COL_COND_SHIFT_BIT as u16, one), ((COL_REG_RS2 + s) as u16, one)],
            &[],
        );
    }

    // 11. Memory alignment enforcement (5 rows)
    acc.push_s2_packed_eq(&[fl(F_IS_MEM)], COL_ALIGN_MASK, 3, Some((COL_BRANCH_MPC, 3)), &[]);
    acc.push_s2_packed_eq(&[c1, fl(F_IS_MEM)], COL_ALIGN_MASK, 3, None, &[]);
    for s in 0..3 {
        acc.push_s2_u(
            &[(COL_ALIGN_MASK + s) as u16],
            &[((COL_LOW_ADDR + s) as u16, one)],
            &[],
        );
    }

    // 12. RV64M GKR bus output bridge (row 57)
    acc.push_s2_packed_eq(&[fl(F_RD_MULDIV)], COL_REG_RD, 64, Some((COL_BUS_AUX, 64)), &[]);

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

#[inline(never)]
fn push_packed_mul(
    dst: &mut Vec<(u16, GuestGf128)>,
    word: usize,
    start_bit: usize,
    num_bits: usize,
    gf_shift: usize,
) {
    for i in 0..num_bits {
        dst.push((md_col(word, start_bit + i), GuestGf128::bit(gf_shift + i)));
    }
}

#[inline]
fn l0_sum_bit(t: usize, b: usize) -> usize {
    if b < 64 {
        (W_L0_SUM_LO + t) * 64 + b
    } else if b == 64 {
        W_L0_SUM64 * 64 + t
    } else {
        W_L0_COUT * 64 + t
    }
}

#[inline]
fn l0_car_bit(t: usize, b: usize) -> usize {
    if b < 64 {
        (W_L0_CAR_LO + t) * 64 + b
    } else if b == 64 {
        W_L0_CAR64 * 64 + t
    } else {
        W_L0_COUT * 64 + t
    }
}

#[inline]
fn l1_sum_bit(t: usize, b: usize) -> usize {
    if b < 64 {
        (W_L1_SUM_LO + t) * 64 + b
    } else if b < 68 {
        W_L1_TOP * 64 + t * 4 + (b - 64)
    } else {
        (W_L1_TOP + 2) * 64 + t
    }
}

#[inline]
fn l1_car_bit(t: usize, b: usize) -> usize {
    if b < 64 {
        (W_L1_CAR_LO + t) * 64 + b
    } else if b < 68 {
        (W_L1_TOP + 1) * 64 + t * 4 + (b - 64)
    } else {
        (W_L1_TOP + 2) * 64 + t
    }
}

#[inline]
fn l2_sum_bit(t: usize, b: usize) -> usize {
    if b < 64 {
        (W_L2_SUM_LO + t) * 64 + b
    } else {
        (W_L2_SUM_HI + t / 4) * 64 + (t % 4) * 16 + (b - 64)
    }
}

#[inline]
fn l2_car_bit(t: usize, b: usize) -> usize {
    if b < 64 {
        (W_L2_CAR_LO + t) * 64 + b
    } else {
        (W_L2_CAR_HI + t / 4) * 64 + (t % 4) * 16 + (b - 64)
    }
}

#[inline]
fn l3_sum_bit(t: usize, b: usize) -> usize {
    if b < 64 {
        (W_L3_SUM_LO + t) * 64 + b
    } else {
        (W_L3_SUM_HI + t) * 64 + (b - 64)
    }
}

#[inline]
fn l3_car_bit(t: usize, b: usize) -> usize {
    if b < 64 {
        (W_L3_CAR_LO + t) * 64 + b
    } else {
        (W_L3_CAR_HI + t) * 64 + (b - 64)
    }
}

#[inline]
fn l4_sum_bit(t: usize, b: usize) -> usize {
    if b < 64 {
        (W_L4_SUM_LO + t) * 64 + b
    } else {
        (W_L4_SUM_HI + t) * 64 + (b - 64)
    }
}

#[inline]
fn l4_car_bit(t: usize, b: usize) -> usize {
    if b < 64 {
        (W_L4_CAR_LO + t) * 64 + b
    } else {
        (W_L4_CAR_HI + t) * 64 + (b - 64)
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
    f: fn(usize, usize) -> usize,
    t: usize,
    len: usize,
    shift: usize,
) {
    for b in 0..len {
        dst.push((f(t, b) as u16, GuestGf128::bit(shift + b)));
    }
}

#[inline(never)]
fn push_muldiv_oh_sum_check(acc: &mut R1csCombAccum, c1: u16, flag_bit: usize, mask: u16) {
    let one = GuestGf128::ONE;
    let mut b = vec![(md_col(W_CTRL, flag_bit), one)];
    for o in 0..13usize {
        if (mask & (1u16 << o)) != 0 {
            b.push((md_col(W_CTRL, M_BIT_OH + o), one));
        }
    }
    acc.push_s2_u(&[c1], &b, &[]);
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
    acc.push_s2_u(&[c1], &b, &[]);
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
    let one = GuestGf128::ONE;

    // s1 1. Partial products
    for k in 0..64 {
        for i in 0..64 {
            acc.push_s1(
                &[md_col(W_UX, i)],
                &[md_col(W_UY, k)],
                &[md_col(W_PP_BASE + k, i)],
            );
        }
    }

    // s1 2. Adder tree ripple carries L0..L5
    for t in 0..32 {
        for b in 0..65 {
            let va = (b < 64).then(|| (W_PP_BASE + 2 * t) * 64 + b);
            let vb = (b >= 1).then(|| (W_PP_BASE + 2 * t + 1) * 64 + (b - 1));
            let cin = (b > 0).then(|| l0_car_bit(t, b - 1));
            push_muldiv_ripple_step(&mut acc, va, vb, cin, l0_car_bit(t, b));
        }
    }
    let tree_levels: [(usize, usize, usize, usize, usize, fn(usize, usize) -> usize, fn(usize, usize) -> usize, fn(usize, usize) -> usize); 4] = [
        (16, 68, 66, 2, 69, l0_sum_bit, l1_sum_bit, l1_car_bit),
        (8, 73, 69, 4, 74, l1_sum_bit, l2_sum_bit, l2_car_bit),
        (4, 81, 74, 8, 82, l2_sum_bit, l3_sum_bit, l3_car_bit),
        (2, 97, 82, 16, 98, l3_sum_bit, l4_sum_bit, l4_car_bit),
    ];
    for &(cnt, car_steps, in_len, sh_b, _out_len, f_in, _f_out, f_car) in &tree_levels {
        for t in 0..cnt {
            for b in 0..car_steps {
                let va = (b < in_len).then(|| f_in(2 * t, b));
                let vb = (b >= sh_b).then(|| f_in(2 * t + 1, b - sh_b));
                let cin = (b > 0).then(|| f_car(t, b - 1));
                push_muldiv_ripple_step(&mut acc, va, vb, cin, f_car(t, b));
            }
        }
    }
    for b in 0..128 {
        let va = (b < 98).then(|| l4_sum_bit(0, b));
        let vb = (b >= 32).then(|| l4_sum_bit(1, b - 32));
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
        acc.push_s1(
            &[md_col(W_DECODE_TMP, DT_LO_BASE + (op_code & 3))],
            &[md_col(W_DECODE_TMP, DT_HI_BASE + (op_code >> 2))],
            &[dst],
        );
    }
    acc.push_s1(&[md_col(W_CTRL, M_BIT_IS_DIV)], &[c1, md_col(W_CTRL, M_BIT_B_IS_ZERO)], &[md_col(W_CTRL, M_BIT_DIV_NZ)]);
    acc.push_s1(&[md_col(W_CTRL, M_BIT_A_SIGNED)], &[md_col(W_EFF_A, 63)], &[md_col(W_CTRL, M_BIT_A_NEG)]);
    acc.push_s1(&[md_col(W_CTRL, M_BIT_B_SIGNED)], &[md_col(W_EFF_B, 63)], &[md_col(W_CTRL, M_BIT_B_NEG)]);
    acc.push_s1(&[md_col(W_CTRL, M_BIT_IS_DIV)], &[md_col(W_CTRL, M_BIT_A_NEG), md_col(W_CTRL, M_BIT_B_NEG)], &[md_col(W_CTRL, M_BIT_Q_NEG)]);
    acc.push_s1(&[md_col(W_CTRL, M_BIT_IS_DIV)], &[md_col(W_CTRL, M_BIT_A_NEG)], &[md_col(W_CTRL, M_BIT_R_NEG)]);
    acc.push_s1(&[md_col(W_CTRL, M_BIT_WORD_S)], &[md_col(W_A, 31)], &[md_col(W_CTRL, M_BIT_EFF_A_S31)]);
    acc.push_s1(&[md_col(W_CTRL, M_BIT_WORD_S)], &[md_col(W_B, 31)], &[md_col(W_CTRL, M_BIT_EFF_B_S31)]);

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
    for t in 0..32 {
        let mut r = Vec::with_capacity(259);
        push_sum_bits_gf(&mut r, l0_sum_bit, t, 66, 0);
        for b in 0..64 {
            r.push((((W_PP_BASE + 2 * t) * 64 + b) as u16, GuestGf128::bit(b)));
            r.push((((W_PP_BASE + 2 * t + 1) * 64 + b) as u16, GuestGf128::bit(b + 1)));
        }
        push_sum_bits_gf(&mut r, l0_car_bit, t, 65, 1);
        acc.push_s2_u(&[c1], &r, &[]);
    }
    for &(cnt, car_steps, in_len, sh_b, out_len, f_in, f_out, f_car) in &tree_levels {
        for t in 0..cnt {
            let mut r = Vec::with_capacity(out_len + in_len * 2 + car_steps);
            push_sum_bits_gf(&mut r, f_out, t, out_len, 0);
            push_sum_bits_gf(&mut r, f_in, 2 * t, in_len, 0);
            push_sum_bits_gf(&mut r, f_in, 2 * t + 1, in_len, sh_b);
            push_sum_bits_gf(&mut r, f_car, t, car_steps, 1);
            acc.push_s2_u(&[c1], &r, &[]);
        }
    }
    {
        let mut r = Vec::with_capacity(449);
        push_packed_mul(&mut r, W_PLO, 0, 64, 0);
        push_packed_mul(&mut r, W_PHI, 0, 64, 64);
        push_sum_bits_gf(&mut r, l4_sum_bit, 0, 98, 0);
        push_sum_bits_gf(&mut r, l4_sum_bit, 1, 96, 32);
        for b in 0..63 {
            r.push(((W_L5_CAR_LO * 64 + b) as u16, GuestGf128::bit(b + 1)));
        }
        for b in 0..64 {
            let car = if b == 0 { W_L5_CAR_LO * 64 + 63 } else { W_L5_CAR_HI * 64 + (b - 1) };
            r.push((car as u16, GuestGf128::bit(64 + b)));
        }
        acc.push_s2_u(&[c1], &r, &[]);
    }

    // s2 2. Forbid >= 13 & linear control flags
    for k in 0..3 {
        acc.push_s2_u(&[c1], &[(md_col(W_DECODE_TMP, DT_FORBID_OP_BASE + k), one)], &[]);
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

    acc.push_s2_u(&[c1], &[(md_col(W_CTRL, M_BIT_P_NEG), one), (md_col(W_CTRL, M_BIT_A_NEG), one), (md_col(W_CTRL, M_BIT_B_NEG), one)], &[]);
    acc.push_s2_u(&[md_col(W_CTRL, M_BIT_P_NEG)], &[(md_col(W_CAR_SLO, 63), one)], &[(md_col(W_CTRL, M_BIT_SLO_COUT), one)]);
    acc.push_s2_u(&[c1], &[(md_col(W_CTRL, M_BIT_B_IS_ZERO), one), (md_col(W_CAR_BZERO, 63), one)], &[]);

    // s2 3. eff_a & eff_b checks
    push_muldiv_eff_checks(&mut acc, c1, W_A, W_EFF_A, M_BIT_EFF_A_S31);
    push_muldiv_eff_checks(&mut acc, c1, W_B, W_EFF_B, M_BIT_EFF_B_S31);

    // s2 4. Conditional negations
    for &(out_w, src_w, flag_bit, cin_bit, car_w) in &NEG_SPECS {
        push_muldiv_cond_neg_sum(&mut acc, c1, out_w, src_w, flag_bit, cin_bit, car_w);
    }

    // s2 5. Multiplier input routing
    acc.push_s2_packed_eq(&[c1], W_UY * 64, 64, Some((W_B_ABS * 64, 64)), &[]);
    acc.push_s2_packed_eq(&[md_col(W_CTRL, M_BIT_IS_MUL)], W_UX * 64, 64, Some((W_A_ABS * 64, 64)), &[]);
    acc.push_s2_packed_eq(&[md_col(W_CTRL, M_BIT_IS_DIV)], W_UX * 64, 64, Some((W_QU * 64, 64)), &[]);

    // s2 6. Division verification
    acc.push_s2_packed_eq(&[md_col(W_CTRL, M_BIT_DIV_NZ)], W_PHI * 64, 64, None, &[]);
    {
        let mut b = Vec::with_capacity(256);
        push_packed_mul(&mut b, W_PLO, 0, 64, 0);
        push_packed_mul(&mut b, W_RU, 0, 64, 0);
        push_packed_mul(&mut b, W_A_ABS, 0, 64, 0);
        push_packed_mul(&mut b, W_CAR_DIVSUM, 0, 64, 1);
        acc.push_s2_u(&[md_col(W_CTRL, M_BIT_DIV_NZ)], &b, &[]);
    }
    acc.push_s2_u(
        &[md_col(W_CTRL, M_BIT_DIV_NZ)],
        &[(md_col(W_CAR_DIVLT, 63), one)],
        &[],
    );

    // s2 7. rd output selection
    acc.push_s2_packed_eq(&[md_col(W_CTRL, M_BIT_OH)], W_RD * 64, 64, Some((W_SLO * 64, 64)), &[]);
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
    acc.push_s2_packed_eq(
        &[md_col(W_CTRL, M_BIT_OH + 4)],
        W_RD * 64,
        64,
        Some((W_PLO * 64, 32)),
        &[(md_col(W_CTRL, M_BIT_RD_S31), sign_hi_32)],
    );
    acc.push_s2_u(
        &[md_col(W_CTRL, M_BIT_IS_WORD)],
        &[(md_col(W_CTRL, M_BIT_RD_S31), one), (md_col(W_RD, 31), one)],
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
    let sign_extra = [(md_col(W_CTRL, M_BIT_RD_S31), sign_hi_32)];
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GuestCoprocKind {
    Sha256,
    Keccak,
    Gf128,
    Gf128Dot,
}

pub enum CoprocMatrixEval {
    Sha256 { c_const: GuestGf128 },
    Comb(R1csCombResult),
}

impl GuestCoprocKind {
    pub const fn tag(self) -> u64 {
        match self {
            Self::Sha256 => TAG_SHA256,
            Self::Keccak => TAG_KECCAK,
            Self::Gf128 => TAG_GF128,
            Self::Gf128Dot => TAG_GF128_DOT,
        }
    }

    pub const fn row_log_bits(self) -> usize {
        match self {
            Self::Sha256 => SHA256_ROW_LOG_BITS,
            Self::Keccak => KECCAK_ROW_LOG_BITS,
            Self::Gf128 => GF128_ROW_LOG_BITS,
            Self::Gf128Dot => GF128_DOT_ROW_LOG_BITS,
        }
    }

    pub const fn bus_col_log_bits(self) -> usize {
        match self {
            Self::Sha256 => 11,
            Self::Keccak => 12,
            Self::Gf128 => GF128_ROW_LOG_BITS,
            Self::Gf128Dot => GF128_DOT_ROW_LOG_BITS,
        }
    }

    pub const fn s1_log_rows(self) -> usize {
        match self {
            Self::Sha256 => 15,
            Self::Keccak => 16,
            Self::Gf128 | Self::Gf128Dot => 0,
        }
    }

    pub const fn s2_log_rows(self) -> usize {
        match self {
            Self::Sha256 => 8,
            Self::Keccak => 0,
            Self::Gf128 => 2,
            Self::Gf128Dot => 5,
        }
    }

    pub const fn has_s1(self) -> bool {
        matches!(self, Self::Sha256 | Self::Keccak)
    }

    pub const fn has_s2(self) -> bool {
        matches!(self, Self::Sha256 | Self::Gf128 | Self::Gf128Dot)
    }

    pub const fn in_log_beats(self) -> usize {
        match self {
            Self::Sha256 => 4,
            Self::Keccak => 5,
            Self::Gf128 => 2,
            Self::Gf128Dot => 7,
        }
    }

    pub const fn out_log_beats(self) -> usize {
        match self {
            Self::Sha256 => 2,
            Self::Keccak => 5,
            Self::Gf128 | Self::Gf128Dot => 1,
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
            Self::Keccak => CoprocMatrixEval::Comb(R1csCombResult::from_dense(
                eval_keccak_matrices(r_row_1, r_row_2, alpha, gamma),
                *alpha,
            )),
            Self::Gf128 => CoprocMatrixEval::Comb(R1csCombResult::from_dense(
                eval_gf128_matrices(r_row_1, r_row_2, alpha, gamma),
                *alpha,
            )),
            Self::Gf128Dot => CoprocMatrixEval::Comb(R1csCombResult::from_dense(
                eval_gf128_dot_matrices(r_row_1, r_row_2, alpha, gamma),
                *alpha,
            )),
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

#[inline(never)]
fn xor_expr(a: &[u16], b: &[u16]) -> Vec<u16> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        let va = a[i];
        let vb = b[j];
        if va < vb {
            out.push(va);
            i += 1;
        } else if vb < va {
            out.push(vb);
            j += 1;
        } else {
            i += 1;
            j += 1;
        }
    }
    if i < a.len() {
        out.extend_from_slice(&a[i..]);
    }
    if j < b.len() {
        out.extend_from_slice(&b[j..]);
    }
    out
}

type Word32Val = [GuestGf128; 32];

#[inline(never)]
fn word32_val(eq_col: &[GuestGf128], start_col: usize) -> Word32Val {
    core::array::from_fn(|b| eq_col[start_col + b])
}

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
    fn alloc_word32(&mut self) -> (usize, Word32Val) {
        let off = self.alloc_bits(32);
        let w = word32_val(&self.eq_col, off);
        (off, w)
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
        let block_idx = (self.s1_idx - n) >> 4;
        let hi = self.eq_r1_hi[block_idx];
        let eq_lo = &self.eq_r1_lo[..n];
        let mut pa = crate::field::dot(&self.buf_a[..n], eq_lo);
        crate::sys_gf128_mul(&mut pa.0, &hi.0);
        self.acc_a1 += pa;
        let mut pb = crate::field::dot(&self.buf_b[..n], eq_lo);
        crate::sys_gf128_mul(&mut pb.0, &hi.0);
        self.acc_b1 += pb;
        let mut pc = crate::field::dot(&self.buf_c[..n], eq_lo);
        crate::sys_gf128_mul(&mut pc.0, &hi.0);
        self.acc_c1 += pc;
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
    fn emit_ripple_add(&mut self, x: &Word32Val, y: &Word32Val) -> Word32Val {
        let (_, out) = self.alloc_word32();
        self.emit_ripple_add_into(x, y, &out);
        out
    }

    #[inline(never)]
    fn emit_ch(&mut self, e: &Word32Val, f: &Word32Val, g: &Word32Val) -> Word32Val {
        let (_, out) = self.alloc_word32();
        for i in 0..32 {
            self.push_s1(e[i], f[i] + g[i], out[i] + g[i]);
        }
        out
    }

    #[inline(never)]
    fn emit_maj(&mut self, a: &Word32Val, b: &Word32Val, c: &Word32Val) -> Word32Val {
        let (_, out) = self.alloc_word32();
        for i in 0..32 {
            self.push_s1(a[i] + b[i], c[i] + a[i], out[i] + a[i]);
        }
        out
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
    let eq_r1_lo_v = eq_table(&r_row_1[..4]);
    let mut eq_r1_lo = [GuestGf128::ZERO; 16];
    eq_r1_lo.copy_from_slice(&eq_r1_lo_v);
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

    let state_in: [Word32Val; 8] = core::array::from_fn(|i| {
        let w_idx = 2 + (i / 2);
        let bit_off = (i & 1) * 32;
        word32_val(&s.eq_col, w_idx * 64 + bit_off)
    });

    let mut w_sched: Vec<Word32Val> = Vec::with_capacity(64);
    for t in 0..16 {
        let w_idx = 6 + (t / 2);
        let u32_off = (t & 1) * 32;
        let val: Word32Val = core::array::from_fn(|bit| {
            let be_byte = bit >> 3;
            let le_byte = 3 - be_byte;
            let col = w_idx * 64 + u32_off + le_byte * 8 + (bit & 7);
            s.eq_col[col]
        });
        w_sched.push(val);
    }

    let mut s0 = [GuestGf128::ZERO; 32];
    let mut s1 = [GuestGf128::ZERO; 32];
    let mut u1 = [GuestGf128::ZERO; 32];
    let mut v1 = [GuestGf128::ZERO; 32];
    let mut u2 = [GuestGf128::ZERO; 32];
    let mut v2 = [GuestGf128::ZERO; 32];
    let mut u3 = [GuestGf128::ZERO; 32];
    let mut v3 = [GuestGf128::ZERO; 32];
    let mut kt = [GuestGf128::ZERO; 32];

    for t in 16..64 {
        sigma_val(&w_sched[t - 15], 7, 18, 3, true, &mut s0);
        sigma_val(&w_sched[t - 2], 17, 19, 10, true, &mut s1);
        s.emit_csa(&s1, &w_sched[t - 7], &s0, &mut u1, &mut v1);
        s.emit_csa(&u1, &v1, &w_sched[t - 16], &mut u2, &mut v2);
        let wt = s.emit_ripple_add(&u2, &v2);
        w_sched.push(wt);
    }

    let [mut ra, mut rb, mut rc, mut rd, mut re, mut rf, mut rg, mut rh] = state_in;
    for t in 0..64 {
        sigma_val(&re, 6, 11, 25, false, &mut s1);
        let ch = s.emit_ch(&re, &rf, &rg);
        sigma_val(&ra, 2, 13, 22, false, &mut s0);
        let maj = s.emit_maj(&ra, &rb, &rc);

        s.emit_csa(&rh, &s1, &ch, &mut u1, &mut v1);
        s.emit_csa(&u1, &v1, &w_sched[t], &mut u2, &mut v2);
        const_w32_val(K256[t], en_val, &mut kt);
        s.emit_csa(&u2, &v2, &kt, &mut u3, &mut v3);
        let t1 = s.emit_ripple_add(&u3, &v3);
        let e_new = s.emit_ripple_add(&rd, &t1);
        s.emit_csa(&t1, &s0, &maj, &mut u1, &mut v1);
        let a_new = s.emit_ripple_add(&u1, &v1);

        rh = rg;
        rg = rf;
        rf = re;
        re = e_new;
        rd = rc;
        rc = rb;
        rb = ra;
        ra = a_new;
    }

    let working = [ra, rb, rc, rd, re, rf, rg, rh];
    for i in 0..8 {
        let w_idx = 14 + (i / 2);
        let bit_off = (i & 1) * 32;
        let out_i = word32_val(&s.eq_col, w_idx * 64 + bit_off);
        s.emit_ripple_add_into(&state_in[i], &working[i], &out_i);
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

#[inline(never)]
fn keccak_state_cols(base_word: usize) -> [[u16; 64]; 25] {
    let mut out = [[0u16; 64]; 25];
    for lane in 0..25 {
        let start = (base_word + lane) * 64;
        for z in 0..64 {
            out[lane][z] = (start + z) as u16;
        }
    }
    out
}

#[inline(never)]
pub fn eval_keccak_matrices(
    r_row_1: &[GuestGf128],
    r_row_2: &[GuestGf128],
    alpha: &[GuestGf128; 5],
    gamma: GuestGf128,
) -> (Vec<GuestGf128>, GuestGf128) {
    let row_bits = 1usize << KECCAK_ROW_LOG_BITS;
    let col_const_one = row_bits as u16;
    let col_en = (W_COPROC_CTRL * 64 + BIT_COPROC_EN) as u16;
    let mut acc = R1csCombAccum::new(row_bits, row_bits, r_row_1, r_row_2, *alpha, gamma);

    let mut cur_in: [[u16; 64]; 25] = keccak_state_cols(2);
    let mut c: [[[u16; 5]; 64]; 5] = [[[0; 5]; 64]; 5];
    let mut d: Vec<Vec<u16>> = vec![Vec::new(); 5 * 64];
    let mut b: Vec<Vec<u16>> = vec![Vec::new(); 25 * 64];
    let mut a_terms = Vec::with_capacity(16);

    for rnd in 0..24 {
        for x in 0..5 {
            for z in 0..64 {
                c[x][z] = [
                    cur_in[x][z],
                    cur_in[x + 5][z],
                    cur_in[x + 10][z],
                    cur_in[x + 15][z],
                    cur_in[x + 20][z],
                ];
            }
        }
        for x in 0..5 {
            let p = (x + 4) % 5;
            let n = (x + 1) % 5;
            for z in 0..64 {
                let rz = (z + 63) & 63;
                d[x * 64 + z] = xor_expr(&c[p][z], &c[n][rz]);
            }
        }
        for y in 0..5 {
            for x in 0..5 {
                let idx = x + 5 * y;
                let r = RHO_OFFSETS[idx] as usize;
                let nidx = y + 5 * ((2 * x + 3 * y) % 5);
                for z in 0..64 {
                    let nz = (z + r) & 63;
                    b[nidx * 64 + nz] = xor_expr(&[cur_in[idx][z]], &d[x * 64 + z]);
                }
            }
        }
        let out_cols = keccak_state_cols(keccak_round_word_base(rnd));
        let rc = KECCAK_RC[rnd];
        for y in 0..5 {
            for x in 0..5 {
                let idx = x + 5 * y;
                let idx1 = ((x + 1) % 5) + 5 * y;
                let idx2 = ((x + 2) % 5) + 5 * y;
                for z in 0..64 {
                    let out_col = out_cols[idx][z];
                    let b0 = &b[idx * 64 + z];
                    let b1 = &b[idx1 * 64 + z];
                    let b2 = &b[idx2 * 64 + z];
                    a_terms.clear();
                    a_terms.push(col_const_one);
                    a_terms.extend_from_slice(b1);
                    let mut c_cols = xor_expr(b0, &[out_col]);
                    if x == 0 && y == 0 && ((rc >> z) & 1) != 0 {
                        c_cols = xor_expr(&c_cols, &[col_en]);
                    }
                    acc.push_s1(&a_terms, b2, &c_cols);
                }
            }
        }
        cur_in = out_cols;
    }

    acc.finish()
}

// --- GF(2^128) & GF(2^128) DOT16 ---

fn pack_128_terms(start_word: usize) -> Vec<(u16, GuestGf128)> {
    let mut terms = Vec::with_capacity(128);
    let base = start_word * 64;
    for i in 0..128 {
        terms.push(((base + i) as u16, GuestGf128::from_u128(1u128 << i)));
    }
    terms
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

    let a_t = pack_128_terms(2);
    let b_t = pack_128_terms(4);
    let c_t = pack_128_terms(6);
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

    let mut acc_rhs = pack_128_terms(2);
    for i in 0..16 {
        let a_t = pack_128_terms(4 + 2 * i);
        let b_t = pack_128_terms(36 + 2 * i);
        let p_t = pack_128_terms(68 + 2 * i);
        acc_rhs.extend_from_slice(&p_t);
        acc.push_s2(&a_t, &b_t, &p_t);
    }
    let acc_out_t = pack_128_terms(100);
    acc.push_s2(&[(col_en, one)], &acc_rhs, &acc_out_t);
    let inactive = [(c1, one), (col_en, one)];
    acc.push_s2(&inactive, &pack_128_terms(2), &[]);
    acc.push_s2(&inactive, &acc_out_t, &[]);
    acc.finish()
}
