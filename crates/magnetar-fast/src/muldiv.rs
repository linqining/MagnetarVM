//! Native RV64M (13-instruction Multiply / Divide / Remainder) Coprocessor
//! over `F_2` / `GF(2^128)` R1CS + `MosaicPCS` + GKR Grand-Product Bus.
//!
//! Each RV64M instruction executes in **1 CPU virtual cycle** (`F_RD_MULDIV`) and emits a
//! single 16,384-bit (`256 x u64` = `128 x Gf128`) row into the sparse `MulDiv` table
//! of power-of-two height `T_M = 2^n_m`.
//!
//! Inside each `MulDiv` row:
//! - One unified unsigned `64 x 64 -> 128`-bit multiplier verified by a 6-level binary
//!   ripple-carry adder tree (`4,096` `pp` ANDs + `4,462` carry ANDs in `S1_M`, and
//!   `63` 128-bit packed sum checks in `S2_M`).
//! - Division / remainder (`DIV, DIVU, REM, REMU, DIVW, DIVUW, REMW, REMUW`) reduces
//!   to `|a| = q_u * |b| + r_u` with `r_u < |b|`, zero 128-bit overflow (`p_hi == 0`),
//!   exact RV64M `b == 0` and `MIN / -1` semantics, and `*W` 32-bit sign extension.

use crate::bus::{
    prove_bus_leaf_inner, prove_grand_product_inner, verify_bus_leaf, verify_bus_leaf_inner,
    verify_grand_product, verify_grand_product_inner, BusError, BusLeafProof, GrandProductProof,
    TAG_MULDIV,
};
use crate::field::{eq_eval, eq_table, fold_lsb_in_place, mle_eval, ByteBitLut, Gf128};
use crate::mosaic::{BitClaim, ZkBitClaim, ZkVerifyBitClaim};
use crate::rv64i::{compute_adder, SparseRow};
use crate::sumcheck::{gruen_deg3_round, verify_sumcheck, SumcheckProof};
use crate::transcript::Transcript;
use crate::zk_sumcheck::{
    prove_product2_rounds_opt, ZkLinear, ZkProverCtx, ZkRoundMasker, ZkVal, ZkVerifierCtx,
};
use magnetar_spec::{arith, Op};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const MULDIV_ROW_BITS: usize = 16_384;
pub const MULDIV_ROW_LOG_BITS: usize = 14;
pub const MULDIV_ROW_U64_WORDS: usize = 256;
pub const MULDIV_ROW_GF128_WORDS: usize = 128;
pub const MULDIV_COL_CONST_ONE: usize = MULDIV_ROW_BITS;

pub const MULDIV_S1_LOG_ROWS: usize = 14;
pub const MULDIV_S1_ROWS: usize = 1 << MULDIV_S1_LOG_ROWS; // 16,384
pub const MULDIV_S2_LOG_ROWS: usize = 7;
pub const MULDIV_S2_ROWS: usize = 1 << MULDIV_S2_LOG_ROWS; // 128

#[derive(Debug, Error)]
pub enum MulDivError {
    #[error("MulDiv verification failed: {0}")]
    Verify(&'static str),
    #[error(transparent)]
    Bus(#[from] BusError),
}

/// Canonical 4-bit encoding of the 13 RV64M operations (`0..13`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum MulDivOp {
    Mul = 0,
    Mulh = 1,
    Mulhsu = 2,
    Mulhu = 3,
    Mulw = 4,
    Div = 5,
    Divu = 6,
    Rem = 7,
    Remu = 8,
    Divw = 9,
    Divuw = 10,
    Remw = 11,
    Remuw = 12,
}

impl MulDivOp {
    pub fn from_op(op: Op) -> Option<Self> {
        Some(match op {
            Op::Mul => Self::Mul,
            Op::Mulh => Self::Mulh,
            Op::Mulhsu => Self::Mulhsu,
            Op::Mulhu => Self::Mulhu,
            Op::Mulw => Self::Mulw,
            Op::Div => Self::Div,
            Op::Divu => Self::Divu,
            Op::Rem => Self::Rem,
            Op::Remu => Self::Remu,
            Op::Divw => Self::Divw,
            Op::Divuw => Self::Divuw,
            Op::Remw => Self::Remw,
            Op::Remuw => Self::Remuw,
            _ => return None,
        })
    }

    pub fn from_u8(v: u8) -> Option<Self> {
        Some(match v {
            0 => Self::Mul,
            1 => Self::Mulh,
            2 => Self::Mulhsu,
            3 => Self::Mulhu,
            4 => Self::Mulw,
            5 => Self::Div,
            6 => Self::Divu,
            7 => Self::Rem,
            8 => Self::Remu,
            9 => Self::Divw,
            10 => Self::Divuw,
            11 => Self::Remw,
            12 => Self::Remuw,
            _ => return None,
        })
    }

    #[inline]
    pub fn eval(self, a: u64, b: u64) -> u64 {
        match self {
            Self::Mul => arith::mul(a, b),
            Self::Mulh => arith::mulh(a, b),
            Self::Mulhsu => arith::mulhsu(a, b),
            Self::Mulhu => arith::mulhu(a, b),
            Self::Mulw => arith::mulw(a, b),
            Self::Div => arith::div(a, b),
            Self::Divu => arith::divu(a, b),
            Self::Rem => arith::rem(a, b),
            Self::Remu => arith::remu(a, b),
            Self::Divw => arith::divw(a, b),
            Self::Divuw => arith::divuw(a, b),
            Self::Remw => arith::remw(a, b),
            Self::Remuw => arith::remuw(a, b),
        }
    }

    #[inline]
    pub fn is_mul(self) -> bool {
        (self as u8) <= 4
    }

    #[inline]
    pub fn is_word(self) -> bool {
        matches!(
            self,
            Self::Mulw | Self::Divw | Self::Divuw | Self::Remw | Self::Remuw
        )
    }

    #[inline]
    pub fn a_signed(self) -> bool {
        matches!(
            self,
            Self::Mulh | Self::Mulhsu | Self::Div | Self::Rem | Self::Divw | Self::Remw
        )
    }

    #[inline]
    pub fn b_signed(self) -> bool {
        matches!(
            self,
            Self::Mulh | Self::Div | Self::Rem | Self::Divw | Self::Remw
        )
    }
}

/// One executed RV64M instruction event recorded during trace execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MulDivEvent {
    pub op: MulDivOp,
    pub a: u64,
    pub b: u64,
    pub rd: u64,
}

// ============================================================================
// Witness `u64` word layout (`0..256` -> `0..16,384` bits)
// ============================================================================

const W_CTRL: usize = 0;
const W_A: usize = 1; // bus operand 0 (bits 64..128)
const W_B: usize = 2; // bus operand 1 (bits 128..192)
const W_RD: usize = 3; // bus output   (bits 192..256)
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
// `W_DECODE_TMP = 27`: intermediate pair AND gates for 1-of-13 opcode decoder + top carries
const W_DECODE_TMP: usize = 27;
// Bits inside `W_DECODE_TMP`:
// 0..4: lo pairs (nb0&nb1, b0&nb1, nb0&b1, b0&b1)
// 4..8: hi pairs (nb2&nb3, b2&nb3, nb2&b3, b2&b3)
// 8..11: oh[13..16] (must be zero!)
// 11: div_rem_sum_hi_bit = 0 overflow guard? No, `car_divsum[63]` is enough!
// 16..20: `eff_a` sign flags for sext32 (`eff_a_w_sign`, `eff_b_w_sign`, `div_zero_flag`, `mulw_sign`)
//Wait: keep `W_DECODE_TMP` bits crystal clear:
const DT_LO_BASE: usize = 0; // 4 bits
const DT_HI_BASE: usize = 4; // 4 bits
const DT_FORBID_OP_BASE: usize = 8; // 3 bits (op 13, 14, 15 must be 0!)
const DT_Q_Z: usize = 12;
const DT_Q64_NZ: usize = 13;
const DT_QW_NZ: usize = 14;
const DT_R64_Z: usize = 15;
const DT_RW_Z: usize = 16;
const DT_R64_NZ: usize = 17;
const DT_RW_NZ: usize = 18;

// Bits inside `W_CTRL` (word 0):
pub const M_BIT_OP: usize = 0; // 4 bits: 0..4
pub const M_BIT_EN: usize = 4; // 1 bit
const M_BIT_OH: usize = 5; // 13 bits: 5..18
const M_BIT_IS_MUL: usize = 18;
const M_BIT_IS_DIV: usize = 19;
const M_BIT_IS_WORD: usize = 20;
const M_BIT_WORD_U: usize = 21; // Divuw | Remuw | Mulw (zero-extended 32b!)
const M_BIT_WORD_S: usize = 22; // Divw | Remw (sign-extended 32b operands!)
const M_BIT_A_SIGNED: usize = 23;
const M_BIT_B_SIGNED: usize = 24;
const M_BIT_B_IS_ZERO: usize = 25;
const M_BIT_DIV_NZ: usize = 26; // is_div & (1 ^ b_is_zero)
const M_BIT_A_NEG: usize = 27;
const M_BIT_B_NEG: usize = 28;
const M_BIT_P_NEG: usize = 29;
const M_BIT_Q_NEG: usize = 30;
const M_BIT_R_NEG: usize = 31;
const M_BIT_SLO_COUT: usize = 32; // carry-out of s_lo passed as cin to s_hi
const M_BIT_EFF_A_S31: usize = 33; // eff_a[31] & word_s
const M_BIT_EFF_B_S31: usize = 34; // eff_b[31] & word_s
const M_BIT_RD_S31: usize = 35; // low-32 sign bit for sext32(rd) on W-ops

// Partial products & 6-level binary ripple adder tree (`words 32..236`):
const W_PP_BASE: usize = 32; // 64 words (`32..96`)
                             // Level 0: 32 adds of 65 bits (`pp[2t] + (pp[2t+1] << 1)`), 66-bit result:
const W_L0_SUM_LO: usize = 96; // 32 words
const W_L0_CAR_LO: usize = 128; // 32 words
const W_L0_SUM64: usize = 160; // bit t = sum0[t][64]
const W_L0_CAR64: usize = 161; // bit t = car0[t][64]
const W_L0_COUT: usize = 162; // bit t = car0[t][65] (= sum0[t][65])
                              // Level 1: 16 adds of 68 bits (`L0[2t] + (L0[2t+1] << 2)`), 69-bit result:
const W_L1_SUM_LO: usize = 163; // 16 words (`163..179`)
const W_L1_CAR_LO: usize = 179; // 16 words (`179..195`)
const W_L1_TOP: usize = 195; // 2 words: for t in 0..16, bits `64..68` of sum in w[195] (4b each!), `64..69` of car in w[196] (5b each -> 16*5 = 80b! Use 2 words!)
                             // Actually let's give L1 top bits cleanly aligned `u8` / nibble words:
                             // `w[195]`: sum[t][64..68] (16 * 4b = 64 bits -> 1 exact word!)
                             // `w[196]`: car[t][64..68] (16 * 4b = 64 bits -> 1 exact word!)
                             // `w[197]`: bit t = car[t][68] (cout68 = sum[t][68], 16 bits!)
                             // Level 2: 8 adds of 73 bits (`L1[2t] + (L1[2t+1] << 4)`), 74-bit result:
const W_L2_SUM_LO: usize = 198; // 8 words (`198..206`)
const W_L2_SUM_HI: usize = 206; // 1 word: 8 * 10 bits = 80b? Split cleanly: 8 x 9b? Wait `73 - 64 = 9` bits sum + 1 cout = 10 bits! Use 2 words (`w[206]` has t=0..4 * 10b, `w[207]` has t=4..8 * 10b -> wait: even cleaner, 8 x `10b` packed at `t * 16` in 2 words `w[206..208]`: 4 per u64 -> 16 bits/item!)
const W_L2_CAR_LO: usize = 208; // 8 words (`208..216`)
const W_L2_CAR_HI: usize = 216; // 2 words (`216..218`, 4 items/word * 16b: bits 0..10 = car[64..74])
                                // Level 3: 4 adds of 81 bits -> 82-bit result (2 x 64b words each for sum & car):
const W_L3_SUM_LO: usize = 218; // 4 words (`218..222`)
const W_L3_SUM_HI: usize = 222; // 4 words (`222..226`)
const W_L3_CAR_LO: usize = 226; // 4 words (`226..230`)
const W_L3_CAR_HI: usize = 230; // 4 words (`230..234`)
                                // Level 4: 2 adds of 97 bits -> 98-bit result:
const W_L4_SUM_LO: usize = 234; // 2 words (`234..236`)
const W_L4_SUM_HI: usize = 236; // 2 words (`236..238`)
const W_L4_CAR_LO: usize = 238; // 2 words (`238..240`)
const W_L4_CAR_HI: usize = 240; // 2 words (`240..242`)
                                // Level 5: 1 add of 128 bits (`L4[0] + (L4[1] << 64)`) -> sum IS `(W_PLO, W_PHI)`!
const W_L5_CAR_LO: usize = 242;
const W_L5_CAR_HI: usize = 243;
// Total words used: `244` of `256` (`244..256` unused zero padding)!

#[inline]
fn col(word: usize, bit: usize) -> u16 {
    debug_assert!(word < MULDIV_ROW_U64_WORDS && bit < 64);
    (word * 64 + bit) as u16
}

fn push_packed_mul(
    dst: &mut Vec<(u16, Gf128)>,
    word: usize,
    start_bit: usize,
    num_bits: usize,
    gf_shift: usize,
) {
    for i in 0..num_bits {
        dst.push((col(word, start_bit + i), Gf128(1u128 << (gf_shift + i))));
    }
}

/// Bit-coordinate in `w[0..256]` for sum/carries of Level 0..5.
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
        (W_L1_TOP) * 64 + t * 4 + (b - 64)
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
        let w_off = t / 4;
        let in_w = (t % 4) * 16 + (b - 64);
        (W_L2_SUM_HI + w_off) * 64 + in_w
    }
}

#[inline]
fn l2_car_bit(t: usize, b: usize) -> usize {
    if b < 64 {
        (W_L2_CAR_LO + t) * 64 + b
    } else {
        let w_off = t / 4;
        let in_w = (t % 4) * 16 + (b - 64);
        (W_L2_CAR_HI + w_off) * 64 + in_w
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

/// Read arbitrary bit `idx` inside `w: &[u64; 256]`.
#[inline(always)]
fn get_bit(w: &[u64; MULDIV_ROW_U64_WORDS], bit_idx: usize) -> u64 {
    (w[bit_idx >> 6] >> (bit_idx & 63)) & 1
}

/// Set bit `idx` inside `w: &mut [u64; 256]`.
#[inline(always)]
fn set_bit(w: &mut [u64; MULDIV_ROW_U64_WORDS], bit_idx: usize, val: u64) {
    if val != 0 {
        w[bit_idx >> 6] |= 1u64 << (bit_idx & 63);
    }
}

/// Build the full 16,384-bit (`[u64; 256]`) witness row for one `MulDivEvent` (`en = true` or padding `false`).
pub fn build_muldiv_row_words(ev: MulDivEvent, en: bool) -> [u64; MULDIV_ROW_U64_WORDS] {
    let mut w = [0u64; MULDIV_ROW_U64_WORDS];
    let op = ev.op;
    let op_u8 = op as u8;
    let is_mul = op.is_mul();
    let is_div = !is_mul;
    let is_word = op.is_word();
    let word_u = matches!(op, MulDivOp::Mulw | MulDivOp::Divuw | MulDivOp::Remuw);
    let word_s = matches!(op, MulDivOp::Divw | MulDivOp::Remw);
    let a_signed = op.a_signed();
    let b_signed = op.b_signed();

    let eff_a = if word_u {
        ev.a & 0xffff_ffff
    } else if word_s {
        (ev.a as i32 as i64) as u64
    } else {
        ev.a
    };
    let eff_b = if word_u {
        ev.b & 0xffff_ffff
    } else if word_s {
        (ev.b as i32 as i64) as u64
    } else {
        ev.b
    };

    let b_is_zero = eff_b == 0;
    let div_nz = is_div && !b_is_zero;
    let a_neg = a_signed && ((eff_a >> 63) != 0);
    let b_neg = b_signed && ((eff_b >> 63) != 0);
    let p_neg = a_neg ^ b_neg;
    let q_neg = is_div && (a_neg ^ b_neg);
    let r_neg = is_div && a_neg;

    let (a_abs, car_aabs) = if a_neg {
        compute_adder(!eff_a, 0, true)
    } else {
        compute_adder(eff_a, 0, false)
    };
    let (b_abs, car_babs) = if b_neg {
        compute_adder(!eff_b, 0, true)
    } else {
        compute_adder(eff_b, 0, false)
    };

    let (q_u, r_u) = if div_nz {
        (a_abs / b_abs, a_abs % b_abs)
    } else {
        (0u64, 0u64)
    };

    let (q_s, car_qs) = if q_neg {
        compute_adder(!q_u, 0, true)
    } else {
        compute_adder(q_u, 0, false)
    };
    let (r_s, car_rs) = if r_neg {
        compute_adder(!r_u, 0, true)
    } else {
        compute_adder(r_u, 0, false)
    };

    let u_x = if is_div { q_u } else { a_abs };
    let u_y = b_abs;
    let full_prod = (u_x as u128) * (u_y as u128);
    let p_lo = full_prod as u64;
    let p_hi = (full_prod >> 64) as u64;

    let (s_lo, car_slo) = if p_neg {
        compute_adder(!p_lo, 0, true)
    } else {
        compute_adder(p_lo, 0, false)
    };
    let slo_cout = (car_slo >> 63) & 1 != 0;
    let (s_hi, car_shi) = if p_neg {
        compute_adder(!p_hi, 0, slo_cout)
    } else {
        compute_adder(p_hi, 0, false)
    };

    let (_div_sum, car_divsum) = compute_adder(p_lo, r_u, false);
    let (_div_lt, car_divlt) = compute_adder(r_u, !b_abs, true);
    let (_bzero_s, car_bzero) = compute_adder(!eff_b, 0, true);

    let rd_s31 = if is_word { (ev.rd >> 31) & 1 } else { 0 };
    let eff_a_s31 = if word_s { (eff_a >> 31) & 1 } else { 0 };
    let eff_b_s31 = if word_s { (eff_b >> 31) & 1 } else { 0 };

    // Populate W_CTRL
    let mut ctrl = (op_u8 as u64)
        | ((en as u64) << M_BIT_EN)
        | (1u64 << (M_BIT_OH + op_u8 as usize))
        | ((is_mul as u64) << M_BIT_IS_MUL)
        | ((is_div as u64) << M_BIT_IS_DIV)
        | ((is_word as u64) << M_BIT_IS_WORD)
        | ((word_u as u64) << M_BIT_WORD_U)
        | ((word_s as u64) << M_BIT_WORD_S)
        | ((a_signed as u64) << M_BIT_A_SIGNED)
        | ((b_signed as u64) << M_BIT_B_SIGNED)
        | ((b_is_zero as u64) << M_BIT_B_IS_ZERO)
        | ((div_nz as u64) << M_BIT_DIV_NZ)
        | ((a_neg as u64) << M_BIT_A_NEG)
        | ((b_neg as u64) << M_BIT_B_NEG)
        | ((p_neg as u64) << M_BIT_P_NEG)
        | ((q_neg as u64) << M_BIT_Q_NEG)
        | ((r_neg as u64) << M_BIT_R_NEG)
        | ((slo_cout as u64) << M_BIT_SLO_COUT)
        | (eff_a_s31 << M_BIT_EFF_A_S31)
        | (eff_b_s31 << M_BIT_EFF_B_S31)
        | (rd_s31 << M_BIT_RD_S31);
    w[W_CTRL] = ctrl;
    let _ = &mut ctrl;

    w[W_A] = ev.a;
    w[W_B] = ev.b;
    w[W_RD] = ev.rd;
    w[W_EFF_A] = eff_a;
    w[W_EFF_B] = eff_b;
    w[W_A_ABS] = a_abs;
    w[W_B_ABS] = b_abs;
    w[W_UX] = u_x;
    w[W_UY] = u_y;
    w[W_PLO] = p_lo;
    w[W_PHI] = p_hi;
    w[W_SLO] = s_lo;
    w[W_SHI] = s_hi;
    w[W_QU] = q_u;
    w[W_RU] = r_u;
    w[W_QS] = q_s;
    w[W_RS] = r_s;
    w[W_CAR_AABS] = car_aabs;
    w[W_CAR_BABS] = car_babs;
    w[W_CAR_SLO] = car_slo;
    w[W_CAR_SHI] = car_shi;
    w[W_CAR_QS] = car_qs;
    w[W_CAR_RS] = car_rs;
    w[W_CAR_DIVSUM] = car_divsum;
    w[W_CAR_DIVLT] = car_divlt;
    w[W_CAR_BZERO] = car_bzero;

    // 1-of-13 decoder intermediates & div/rem output selectors
    let lo = op_u8 & 3;
    let hi = (op_u8 >> 2) & 3;
    let is_q64 = matches!(op, MulDivOp::Div | MulDivOp::Divu);
    let is_qw = matches!(op, MulDivOp::Divw | MulDivOp::Divuw);
    let is_r64 = matches!(op, MulDivOp::Rem | MulDivOp::Remu);
    let is_rw = matches!(op, MulDivOp::Remw | MulDivOp::Remuw);
    let q_z = (is_q64 || is_qw) && b_is_zero;
    let q64_nz = is_q64 && !b_is_zero;
    let qw_nz = is_qw && !b_is_zero;
    let r64_z = is_r64 && b_is_zero;
    let rw_z = is_rw && b_is_zero;
    let r64_nz = is_r64 && !b_is_zero;
    let rw_nz = is_rw && !b_is_zero;
    w[W_DECODE_TMP] = (1u64 << (DT_LO_BASE + lo as usize))
        | (1u64 << (DT_HI_BASE + hi as usize))
        | ((q_z as u64) << DT_Q_Z)
        | ((q64_nz as u64) << DT_Q64_NZ)
        | ((qw_nz as u64) << DT_QW_NZ)
        | ((r64_z as u64) << DT_R64_Z)
        | ((rw_z as u64) << DT_RW_Z)
        | ((r64_nz as u64) << DT_R64_NZ)
        | ((rw_nz as u64) << DT_RW_NZ);

    // Partial products `pp[k] = if (u_y >> k) & 1 != 0 { u_x } else { 0 }`
    for k in 0..64 {
        w[W_PP_BASE + k] = if ((u_y >> k) & 1) != 0 { u_x } else { 0 };
    }

    // Ripple helper over `bits` steps starting at `cin = 0`:
    // Computes `(sum_bits[0..bits], car_bits[0..bits])` where `car[i]` is carry-out of bit `i`
    // (so `car[bits - 1]` is overall carry-out `= sum[bits]`!).
    let ripple_u128 = |va: u128, vb: u128, bits: usize| -> (u128, u128) {
        let mut s = 0u128;
        let mut c = 0u128;
        let mut cin = 0u128;
        for b in 0..bits {
            let ai = (va >> b) & 1;
            let bi = (vb >> b) & 1;
            let si = ai ^ bi ^ cin;
            let cout = (ai & bi) | (cin & (ai ^ bi));
            s |= si << b;
            c |= cout << b;
            cin = cout;
        }
        (s, c)
    };

    // Level 0: 32 adds of 65 bits -> 66b result
    let mut l0_vals = [0u128; 32];
    for t in 0..32 {
        let a = w[W_PP_BASE + 2 * t] as u128;
        let b = (w[W_PP_BASE + 2 * t + 1] as u128) << 1;
        let (s, c) = ripple_u128(a, b, 65);
        let cout = (c >> 64) & 1;
        l0_vals[t] = s | (cout << 65);
        w[W_L0_SUM_LO + t] = s as u64;
        w[W_L0_CAR_LO + t] = c as u64;
        set_bit(&mut w, l0_sum_bit(t, 64), ((s >> 64) & 1) as u64);
        set_bit(&mut w, l0_sum_bit(t, 65), cout as u64);
        set_bit(&mut w, l0_car_bit(t, 64), cout as u64);
    }

    // Level 1: 16 adds of 68 bits -> 69b result
    let mut l1_vals = [0u128; 16];
    for t in 0..16 {
        let a = l0_vals[2 * t];
        let b = l0_vals[2 * t + 1] << 2;
        let (s, c) = ripple_u128(a, b, 68);
        let cout = (c >> 67) & 1;
        l1_vals[t] = s | (cout << 68);
        w[W_L1_SUM_LO + t] = s as u64;
        w[W_L1_CAR_LO + t] = c as u64;
        for bb in 64..68 {
            set_bit(&mut w, l1_sum_bit(t, bb), ((s >> bb) & 1) as u64);
            set_bit(&mut w, l1_car_bit(t, bb), ((c >> bb) & 1) as u64);
        }
        set_bit(&mut w, l1_car_bit(t, 68), cout as u64);
    }

    // Level 2: 8 adds of 73 bits -> 74b result
    let mut l2_vals = [0u128; 8];
    for t in 0..8 {
        let a = l1_vals[2 * t];
        let b = l1_vals[2 * t + 1] << 4;
        let (s, c) = ripple_u128(a, b, 73);
        let cout = (c >> 72) & 1;
        l2_vals[t] = s | (cout << 73);
        w[W_L2_SUM_LO + t] = s as u64;
        w[W_L2_CAR_LO + t] = c as u64;
        for bb in 64..73 {
            set_bit(&mut w, l2_sum_bit(t, bb), ((s >> bb) & 1) as u64);
            set_bit(&mut w, l2_car_bit(t, bb), ((c >> bb) & 1) as u64);
        }
        set_bit(&mut w, l2_sum_bit(t, 73), cout as u64);
        set_bit(&mut w, l2_car_bit(t, 73), cout as u64);
    }

    // Level 3: 4 adds of 81 bits -> 82b result
    let mut l3_vals = [0u128; 4];
    for t in 0..4 {
        let a = l2_vals[2 * t];
        let b = l2_vals[2 * t + 1] << 8;
        let (s, c) = ripple_u128(a, b, 81);
        let cout = (c >> 80) & 1;
        l3_vals[t] = s | (cout << 81);
        w[W_L3_SUM_LO + t] = s as u64;
        w[W_L3_SUM_HI + t] = ((s >> 64) | (cout << 17)) as u64;
        w[W_L3_CAR_LO + t] = c as u64;
        w[W_L3_CAR_HI + t] = ((c >> 64) | (cout << 17)) as u64;
    }

    // Level 4: 2 adds of 97 bits -> 98b result
    let mut l4_vals = [0u128; 2];
    for t in 0..2 {
        let a = l3_vals[2 * t];
        let b = l3_vals[2 * t + 1] << 16;
        let (s, c) = ripple_u128(a, b, 97);
        let cout = (c >> 96) & 1;
        l4_vals[t] = s | (cout << 97);
        w[W_L4_SUM_LO + t] = s as u64;
        w[W_L4_SUM_HI + t] = ((s >> 64) | (cout << 33)) as u64;
        w[W_L4_CAR_LO + t] = c as u64;
        w[W_L4_CAR_HI + t] = ((c >> 64) | (cout << 33)) as u64;
    }

    // Level 5: 1 add of 128 bits -> `(p_lo, p_hi)` (`L4[0] + (L4[1] << 32)`)
    {
        let a = l4_vals[0];
        let b = l4_vals[1] << 32;
        let (s, c) = ripple_u128(a, b, 128);
        debug_assert_eq!(s, full_prod);
        w[W_L5_CAR_LO] = c as u64;
        w[W_L5_CAR_HI] = (c >> 64) as u64;
    }

    w
}

/// Sparse Dual-SIMD R1CS definition for the `MulDiv` coprocessor:
/// - `s1_rows`: `16,384` (`2^14`) `F_2` quadratic constraints over `W[0..16384]`
/// - `s2_rows`: `128` (`2^7`) `GF(2^128)` packed constraints over `W[0..16384]`
#[derive(Clone, Debug)]
pub struct MulDivR1cs {
    pub s1_rows: Vec<SparseRow>,
    pub s2_rows: Vec<SparseRow>,
    pub(crate) flat_s1: std::sync::Arc<std::sync::OnceLock<crate::precompile::FlatF2Csr>>,
    pub(crate) flat_s2: std::sync::Arc<std::sync::OnceLock<crate::precompile::FlatGf128Csr>>,
}

impl MulDivR1cs {
    #[inline]
    pub(crate) fn flat_s1(&self) -> &crate::precompile::FlatF2Csr {
        self.flat_s1
            .get_or_init(|| crate::precompile::FlatF2Csr::from_sparse_rows(&self.s1_rows))
    }

    #[inline]
    pub(crate) fn flat_s2(&self) -> &crate::precompile::FlatGf128Csr {
        self.flat_s2
            .get_or_init(|| crate::precompile::FlatGf128Csr::from_sparse_rows(&self.s2_rows))
    }
}

/// Process-wide cached `MulDivR1cs` (with pre-initialized `FlatF2Csr` and `FlatGf128Csr`).
pub fn universal_muldiv_r1cs() -> &'static MulDivR1cs {
    static CACHE: std::sync::OnceLock<MulDivR1cs> = std::sync::OnceLock::new();
    CACHE.get_or_init(|| {
        let r = build_muldiv_r1cs();
        let _ = r.flat_s1();
        let _ = r.flat_s2();
        r
    })
}

/// Build the complete `MulDivR1cs` matrices (`S1_M` and `S2_M`).
pub fn build_muldiv_r1cs() -> MulDivR1cs {
    let one = Gf128::ONE;
    let c1 = MULDIV_COL_CONST_ONE as u16;
    let mut s1 = Vec::with_capacity(MULDIV_S1_ROWS);

    // Helper: add 1-bit ripple-carry step `(a ^ cin) * (b ^ cin) = cout ^ cin`
    let push_ripple_step = |rows: &mut Vec<SparseRow>,
                            a: Option<usize>,
                            b: Option<usize>,
                            cin: Option<usize>,
                            cout: usize| {
        let mut ta = Vec::new();
        let mut tb = Vec::new();
        let mut tc = vec![(cout as u16, one)];
        if let Some(ca) = a {
            ta.push((ca as u16, one));
        }
        if let Some(cb) = b {
            tb.push((cb as u16, one));
        }
        if let Some(ci) = cin {
            ta.push((ci as u16, one));
            tb.push((ci as u16, one));
            tc.push((ci as u16, one));
        }
        rows.push(SparseRow {
            a: ta,
            b: tb,
            c: tc,
        });
    };

    // 1. 4,096 Partial products: `u_x[i] * u_y[k] = pp[k][i]`
    for k in 0..64 {
        for i in 0..64 {
            s1.push(SparseRow {
                a: vec![(col(W_UX, i), one)],
                b: vec![(col(W_UY, k), one)],
                c: vec![(col(W_PP_BASE + k, i), one)],
            });
        }
    }

    // 2. Binary adder tree ripple carries (`L0..L5`)
    // L0 (32 * 65 = 2,080 rows)
    for t in 0..32 {
        for b in 0..65 {
            let va = (b < 64).then(|| (W_PP_BASE + 2 * t) * 64 + b);
            let vb = (b >= 1).then(|| (W_PP_BASE + 2 * t + 1) * 64 + (b - 1));
            let cin = (b > 0).then(|| l0_car_bit(t, b - 1));
            let cout = l0_car_bit(t, b);
            push_ripple_step(&mut s1, va, vb, cin, cout);
        }
    }
    // L1 (16 * 68 = 1,088 rows)
    for t in 0..16 {
        for b in 0..68 {
            let va = (b < 66).then(|| l0_sum_bit(2 * t, b));
            let vb = (b >= 2).then(|| l0_sum_bit(2 * t + 1, b - 2));
            let cin = (b > 0).then(|| l1_car_bit(t, b - 1));
            let cout = l1_car_bit(t, b);
            push_ripple_step(&mut s1, va, vb, cin, cout);
        }
    }
    // L2 (8 * 73 = 584 rows)
    for t in 0..8 {
        for b in 0..73 {
            let va = (b < 69).then(|| l1_sum_bit(2 * t, b));
            let vb = (b >= 4).then(|| l1_sum_bit(2 * t + 1, b - 4));
            let cin = (b > 0).then(|| l2_car_bit(t, b - 1));
            let cout = l2_car_bit(t, b);
            push_ripple_step(&mut s1, va, vb, cin, cout);
        }
    }
    // L3 (4 * 81 = 324 rows)
    for t in 0..4 {
        for b in 0..81 {
            let va = (b < 74).then(|| l2_sum_bit(2 * t, b));
            let vb = (b >= 8).then(|| l2_sum_bit(2 * t + 1, b - 8));
            let cin = (b > 0).then(|| l3_car_bit(t, b - 1));
            let cout = l3_car_bit(t, b);
            push_ripple_step(&mut s1, va, vb, cin, cout);
        }
    }
    // L4 (2 * 97 = 194 rows)
    for t in 0..2 {
        for b in 0..97 {
            let va = (b < 82).then(|| l3_sum_bit(2 * t, b));
            let vb = (b >= 16).then(|| l3_sum_bit(2 * t + 1, b - 16));
            let cin = (b > 0).then(|| l4_car_bit(t, b - 1));
            let cout = l4_car_bit(t, b);
            push_ripple_step(&mut s1, va, vb, cin, cout);
        }
    }
    // L5 (128 rows): `L4[0]` (bits 0..98) + `L4[1] << 32` (bits 32..128)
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
        push_ripple_step(&mut s1, va, vb, cin, cout);
    }

    // 3. 1-of-13 opcode decoder (24 AND gates)
    // lo pairs:
    let b0 = col(W_CTRL, M_BIT_OP);
    let b1 = col(W_CTRL, M_BIT_OP + 1);
    let b2 = col(W_CTRL, M_BIT_OP + 2);
    let b3 = col(W_CTRL, M_BIT_OP + 3);
    for idx in 0..4usize {
        let mut a = if (idx & 1) != 0 {
            vec![(b0, one)]
        } else {
            vec![(c1, one), (b0, one)]
        };
        let b = if (idx & 2) != 0 {
            vec![(b1, one)]
        } else {
            vec![(c1, one), (b1, one)]
        };
        s1.push(SparseRow {
            a: core::mem::take(&mut a),
            b,
            c: vec![(col(W_DECODE_TMP, DT_LO_BASE + idx), one)],
        });
    }
    for idx in 0..4usize {
        let a = if (idx & 1) != 0 {
            vec![(b2, one)]
        } else {
            vec![(c1, one), (b2, one)]
        };
        let b = if (idx & 2) != 0 {
            vec![(b3, one)]
        } else {
            vec![(c1, one), (b3, one)]
        };
        s1.push(SparseRow {
            a,
            b,
            c: vec![(col(W_DECODE_TMP, DT_HI_BASE + idx), one)],
        });
    }
    for op_code in 0..16usize {
        let dst = if op_code < 13 {
            col(W_CTRL, M_BIT_OH + op_code)
        } else {
            col(W_DECODE_TMP, DT_FORBID_OP_BASE + (op_code - 13))
        };
        s1.push(SparseRow {
            a: vec![(col(W_DECODE_TMP, DT_LO_BASE + (op_code & 3)), one)],
            b: vec![(col(W_DECODE_TMP, DT_HI_BASE + (op_code >> 2)), one)],
            c: vec![(dst, one)],
        });
    }
    // Control AND flags (`div_nz`, `a_neg`, `b_neg`, `q_neg`, `r_neg`, `eff_a_s31`, `eff_b_s31`)
    s1.push(SparseRow {
        a: vec![(col(W_CTRL, M_BIT_IS_DIV), one)],
        b: vec![(c1, one), (col(W_CTRL, M_BIT_B_IS_ZERO), one)],
        c: vec![(col(W_CTRL, M_BIT_DIV_NZ), one)],
    });
    s1.push(SparseRow {
        a: vec![(col(W_CTRL, M_BIT_A_SIGNED), one)],
        b: vec![(col(W_EFF_A, 63), one)],
        c: vec![(col(W_CTRL, M_BIT_A_NEG), one)],
    });
    s1.push(SparseRow {
        a: vec![(col(W_CTRL, M_BIT_B_SIGNED), one)],
        b: vec![(col(W_EFF_B, 63), one)],
        c: vec![(col(W_CTRL, M_BIT_B_NEG), one)],
    });
    s1.push(SparseRow {
        a: vec![(col(W_CTRL, M_BIT_IS_DIV), one)],
        b: vec![
            (col(W_CTRL, M_BIT_A_NEG), one),
            (col(W_CTRL, M_BIT_B_NEG), one),
        ],
        c: vec![(col(W_CTRL, M_BIT_Q_NEG), one)],
    });
    s1.push(SparseRow {
        a: vec![(col(W_CTRL, M_BIT_IS_DIV), one)],
        b: vec![(col(W_CTRL, M_BIT_A_NEG), one)],
        c: vec![(col(W_CTRL, M_BIT_R_NEG), one)],
    });
    s1.push(SparseRow {
        a: vec![(col(W_CTRL, M_BIT_WORD_S), one)],
        b: vec![(col(W_A, 31), one)],
        c: vec![(col(W_CTRL, M_BIT_EFF_A_S31), one)],
    });
    s1.push(SparseRow {
        a: vec![(col(W_CTRL, M_BIT_WORD_S), one)],
        b: vec![(col(W_B, 31), one)],
        c: vec![(col(W_CTRL, M_BIT_EFF_B_S31), one)],
    });

    // 4. 64-bit ripple adders (`a_abs`, `b_abs`, `s_lo`, `s_hi`, `q_s`, `r_s`, `div_sum`, `div_lt`, `b_is_zero`) = 9 * 64 = 576 rows!
    let push_neg_carries = |rows: &mut Vec<SparseRow>,
                            src_w: usize,
                            flag_bit: usize,
                            cin_opt: Option<usize>,
                            car_w: usize| {
        for i in 0..64 {
            // Addend A = `src[i] ^ flag_bit`, Addend B = 0, cin = (if i == 0 { cin_opt } else { Some(car_w[i-1]) })
            let mut ta = vec![(col(src_w, i), one), (col(W_CTRL, flag_bit), one)];
            let mut tb = Vec::new();
            let cout = col(car_w, i);
            let mut tc = vec![(cout, one)];
            if let Some(ci) = if i == 0 {
                cin_opt
            } else {
                Some(car_w * 64 + i - 1)
            } {
                ta.push((ci as u16, one));
                tb.push((ci as u16, one));
                tc.push((ci as u16, one));
            }
            rows.push(SparseRow {
                a: ta,
                b: tb,
                c: tc,
            });
        }
    };
    push_neg_carries(
        &mut s1,
        W_EFF_A,
        M_BIT_A_NEG,
        Some(W_CTRL * 64 + M_BIT_A_NEG),
        W_CAR_AABS,
    );
    push_neg_carries(
        &mut s1,
        W_EFF_B,
        M_BIT_B_NEG,
        Some(W_CTRL * 64 + M_BIT_B_NEG),
        W_CAR_BABS,
    );
    push_neg_carries(
        &mut s1,
        W_PLO,
        M_BIT_P_NEG,
        Some(W_CTRL * 64 + M_BIT_P_NEG),
        W_CAR_SLO,
    );
    push_neg_carries(
        &mut s1,
        W_PHI,
        M_BIT_P_NEG,
        Some(W_CTRL * 64 + M_BIT_SLO_COUT),
        W_CAR_SHI,
    );
    push_neg_carries(
        &mut s1,
        W_QU,
        M_BIT_Q_NEG,
        Some(W_CTRL * 64 + M_BIT_Q_NEG),
        W_CAR_QS,
    );
    push_neg_carries(
        &mut s1,
        W_RU,
        M_BIT_R_NEG,
        Some(W_CTRL * 64 + M_BIT_R_NEG),
        W_CAR_RS,
    );

    // `div_sum`: `p_lo + r_u` (`cin = 0`)
    for i in 0..64 {
        let cin = (i > 0).then(|| W_CAR_DIVSUM * 64 + i - 1);
        push_ripple_step(
            &mut s1,
            Some(W_PLO * 64 + i),
            Some(W_RU * 64 + i),
            cin,
            W_CAR_DIVSUM * 64 + i,
        );
    }
    // `div_lt`: `r_u + (!b_abs) + 1`
    for i in 0..64 {
        let cin = if i == 0 {
            MULDIV_COL_CONST_ONE
        } else {
            W_CAR_DIVLT * 64 + i - 1
        };
        let cout = col(W_CAR_DIVLT, i);
        s1.push(SparseRow {
            a: vec![(col(W_RU, i), one), (cin as u16, one)],
            b: vec![(c1, one), (col(W_B_ABS, i), one), (cin as u16, one)],
            c: vec![(cout, one), (cin as u16, one)],
        });
    }
    // `b_is_zero`: `(!eff_b) + 1`
    for i in 0..64 {
        let cin = if i == 0 {
            MULDIV_COL_CONST_ONE
        } else {
            W_CAR_BZERO * 64 + i - 1
        };
        let cout = col(W_CAR_BZERO, i);
        s1.push(SparseRow {
            a: vec![(c1, one), (col(W_EFF_B, i), one), (cin as u16, one)],
            b: vec![(cin as u16, one)],
            c: vec![(cout, one), (cin as u16, one)],
        });
    }
    // Div/Rem output selector AND gates (`DT_Q_Z..DT_RW_NZ`)
    s1.push(SparseRow {
        a: vec![
            (col(W_CTRL, M_BIT_OH + 5), one),
            (col(W_CTRL, M_BIT_OH + 6), one),
            (col(W_CTRL, M_BIT_OH + 9), one),
            (col(W_CTRL, M_BIT_OH + 10), one),
        ],
        b: vec![(col(W_CTRL, M_BIT_B_IS_ZERO), one)],
        c: vec![(col(W_DECODE_TMP, DT_Q_Z), one)],
    });
    s1.push(SparseRow {
        a: vec![
            (col(W_CTRL, M_BIT_OH + 5), one),
            (col(W_CTRL, M_BIT_OH + 6), one),
        ],
        b: vec![(c1, one), (col(W_CTRL, M_BIT_B_IS_ZERO), one)],
        c: vec![(col(W_DECODE_TMP, DT_Q64_NZ), one)],
    });
    s1.push(SparseRow {
        a: vec![
            (col(W_CTRL, M_BIT_OH + 9), one),
            (col(W_CTRL, M_BIT_OH + 10), one),
        ],
        b: vec![(c1, one), (col(W_CTRL, M_BIT_B_IS_ZERO), one)],
        c: vec![(col(W_DECODE_TMP, DT_QW_NZ), one)],
    });
    s1.push(SparseRow {
        a: vec![
            (col(W_CTRL, M_BIT_OH + 7), one),
            (col(W_CTRL, M_BIT_OH + 8), one),
        ],
        b: vec![(col(W_CTRL, M_BIT_B_IS_ZERO), one)],
        c: vec![(col(W_DECODE_TMP, DT_R64_Z), one)],
    });
    s1.push(SparseRow {
        a: vec![
            (col(W_CTRL, M_BIT_OH + 11), one),
            (col(W_CTRL, M_BIT_OH + 12), one),
        ],
        b: vec![(col(W_CTRL, M_BIT_B_IS_ZERO), one)],
        c: vec![(col(W_DECODE_TMP, DT_RW_Z), one)],
    });
    s1.push(SparseRow {
        a: vec![
            (col(W_CTRL, M_BIT_OH + 7), one),
            (col(W_CTRL, M_BIT_OH + 8), one),
        ],
        b: vec![(c1, one), (col(W_CTRL, M_BIT_B_IS_ZERO), one)],
        c: vec![(col(W_DECODE_TMP, DT_R64_NZ), one)],
    });
    s1.push(SparseRow {
        a: vec![
            (col(W_CTRL, M_BIT_OH + 11), one),
            (col(W_CTRL, M_BIT_OH + 12), one),
        ],
        b: vec![(c1, one), (col(W_CTRL, M_BIT_B_IS_ZERO), one)],
        c: vec![(col(W_DECODE_TMP, DT_RW_NZ), one)],
    });

    assert!(s1.len() <= MULDIV_S1_ROWS);
    while s1.len() < MULDIV_S1_ROWS {
        s1.push(SparseRow::default());
    }

    // -------------------------------------------------------------------------
    // `s2_rows` over `GF(2^128)` (`<= 128` rows): 128-bit packed checks!
    // -------------------------------------------------------------------------
    let mut s2 = Vec::with_capacity(MULDIV_S2_ROWS);
    let push_bit_gf = |dst: &mut Vec<(u16, Gf128)>, bit_idx: usize, gf_pos: usize| {
        dst.push((bit_idx as u16, Gf128(1u128 << gf_pos)));
    };
    let push_sum_bits_gf =
        |dst: &mut Vec<(u16, Gf128)>, f: &dyn Fn(usize, usize) -> usize, t: usize, len: usize| {
            for b in 0..len {
                dst.push((f(t, b) as u16, Gf128(1u128 << b)));
            }
        };
    let push_add_pair_gf = |dst: &mut Vec<(u16, Gf128)>,
                            fa: &dyn Fn(usize, usize) -> usize,
                            ta: usize,
                            len_a: usize,
                            fb: &dyn Fn(usize, usize) -> usize,
                            tb: usize,
                            len_b: usize,
                            sh_b: usize,
                            fcar: &dyn Fn(usize, usize) -> usize,
                            tc: usize,
                            car_steps: usize| {
        for b in 0..len_a {
            dst.push((fa(ta, b) as u16, Gf128(1u128 << b)));
        }
        for b in 0..len_b {
            dst.push((fb(tb, b) as u16, Gf128(1u128 << (sh_b + b))));
        }
        for b in 0..car_steps {
            dst.push((fcar(tc, b) as u16, Gf128(1u128 << (b + 1))));
        }
    };

    // 1. L0..L5 sum correctness (63 rows!)
    for t in 0..32 {
        let mut r = Vec::new();
        push_sum_bits_gf(&mut r, &l0_sum_bit, t, 66);
        for b in 0..64 {
            push_bit_gf(&mut r, (W_PP_BASE + 2 * t) * 64 + b, b);
            push_bit_gf(&mut r, (W_PP_BASE + 2 * t + 1) * 64 + b, b + 1);
        }
        for b in 0..65 {
            push_bit_gf(&mut r, l0_car_bit(t, b), b + 1);
        }
        s2.push(SparseRow {
            a: vec![(c1, one)],
            b: r,
            c: vec![],
        });
    }
    for t in 0..16 {
        let mut r = Vec::new();
        push_sum_bits_gf(&mut r, &l1_sum_bit, t, 69);
        push_add_pair_gf(
            &mut r,
            &l0_sum_bit,
            2 * t,
            66,
            &l0_sum_bit,
            2 * t + 1,
            66,
            2,
            &l1_car_bit,
            t,
            68,
        );
        s2.push(SparseRow {
            a: vec![(c1, one)],
            b: r,
            c: vec![],
        });
    }
    for t in 0..8 {
        let mut r = Vec::new();
        push_sum_bits_gf(&mut r, &l2_sum_bit, t, 74);
        push_add_pair_gf(
            &mut r,
            &l1_sum_bit,
            2 * t,
            69,
            &l1_sum_bit,
            2 * t + 1,
            69,
            4,
            &l2_car_bit,
            t,
            73,
        );
        s2.push(SparseRow {
            a: vec![(c1, one)],
            b: r,
            c: vec![],
        });
    }
    for t in 0..4 {
        let mut r = Vec::new();
        push_sum_bits_gf(&mut r, &l3_sum_bit, t, 82);
        push_add_pair_gf(
            &mut r,
            &l2_sum_bit,
            2 * t,
            74,
            &l2_sum_bit,
            2 * t + 1,
            74,
            8,
            &l3_car_bit,
            t,
            81,
        );
        s2.push(SparseRow {
            a: vec![(c1, one)],
            b: r,
            c: vec![],
        });
    }
    for t in 0..2 {
        let mut r = Vec::new();
        push_sum_bits_gf(&mut r, &l4_sum_bit, t, 98);
        push_add_pair_gf(
            &mut r,
            &l3_sum_bit,
            2 * t,
            82,
            &l3_sum_bit,
            2 * t + 1,
            82,
            16,
            &l4_car_bit,
            t,
            97,
        );
        s2.push(SparseRow {
            a: vec![(c1, one)],
            b: r,
            c: vec![],
        });
    }
    // Level 5 -> `(W_PLO, W_PHI)` (1 row)
    {
        let mut r = Vec::new();
        push_packed_mul(&mut r, W_PLO, 0, 64, 0);
        push_packed_mul(&mut r, W_PHI, 0, 64, 64);
        for b in 0..98 {
            push_bit_gf(&mut r, l4_sum_bit(0, b), b);
        }
        for b in 0..96 {
            push_bit_gf(&mut r, l4_sum_bit(1, b), 32 + b);
        }
        for b in 0..63 {
            push_bit_gf(&mut r, W_L5_CAR_LO * 64 + b, b + 1);
        }
        for b in 0..64 {
            let car = if b == 0 {
                W_L5_CAR_LO * 64 + 63
            } else {
                W_L5_CAR_HI * 64 + (b - 1)
            };
            push_bit_gf(&mut r, car, 64 + b);
        }
        s2.push(SparseRow {
            a: vec![(c1, one)],
            b: r,
            c: vec![],
        });
    }

    // 2. Forbid invalid opcodes >= 13 & derive linear control flags (~15 rows)
    for k in 0..3 {
        s2.push(SparseRow {
            a: vec![(c1, one)],
            b: vec![(col(W_DECODE_TMP, DT_FORBID_OP_BASE + k), one)],
            c: vec![],
        });
    }
    let oh_sum_check = |rows: &mut Vec<SparseRow>, flag_bit: usize, ops: &[usize]| {
        let mut b = vec![(col(W_CTRL, flag_bit), one)];
        for &o in ops {
            b.push((col(W_CTRL, M_BIT_OH + o), one));
        }
        rows.push(SparseRow {
            a: vec![(c1, one)],
            b,
            c: vec![],
        });
    };
    oh_sum_check(&mut s2, M_BIT_IS_MUL, &[0, 1, 2, 3, 4]);
    oh_sum_check(&mut s2, M_BIT_IS_DIV, &[5, 6, 7, 8, 9, 10, 11, 12]);
    oh_sum_check(&mut s2, M_BIT_IS_WORD, &[4, 9, 10, 11, 12]);
    oh_sum_check(&mut s2, M_BIT_WORD_U, &[4, 10, 12]);
    oh_sum_check(&mut s2, M_BIT_WORD_S, &[9, 11]);
    oh_sum_check(&mut s2, M_BIT_A_SIGNED, &[1, 2, 5, 7, 9, 11]);
    oh_sum_check(&mut s2, M_BIT_B_SIGNED, &[1, 5, 7, 9, 11]);

    // p_neg == a_neg ^ b_neg; slo_cout == car_slo[63] & p_neg; b_is_zero == car_bzero[63]
    s2.push(SparseRow {
        a: vec![(c1, one)],
        b: vec![
            (col(W_CTRL, M_BIT_P_NEG), one),
            (col(W_CTRL, M_BIT_A_NEG), one),
            (col(W_CTRL, M_BIT_B_NEG), one),
        ],
        c: vec![],
    });
    s2.push(SparseRow {
        a: vec![(col(W_CTRL, M_BIT_P_NEG), one)],
        b: vec![(col(W_CAR_SLO, 63), one)],
        c: vec![(col(W_CTRL, M_BIT_SLO_COUT), one)],
    });
    s2.push(SparseRow {
        a: vec![(c1, one)],
        b: vec![
            (col(W_CTRL, M_BIT_B_IS_ZERO), one),
            (col(W_CAR_BZERO, 63), one),
        ],
        c: vec![],
    });

    // 3. `eff_a` & `eff_b` checks (word_u -> low 32b zero-ext; word_s -> low 32b sign-ext; else copy a/b) (6 rows)
    let push_eff_checks =
        |rows: &mut Vec<SparseRow>, raw_w: usize, eff_w: usize, word_s31_bit: usize| {
            // 64b full: `(1 ^ is_word) * (eff + raw) = 0`
            let mut b_full = Vec::new();
            push_packed_mul(&mut b_full, eff_w, 0, 64, 0);
            push_packed_mul(&mut b_full, raw_w, 0, 64, 0);
            rows.push(SparseRow {
                a: vec![(c1, one), (col(W_CTRL, M_BIT_IS_WORD), one)],
                b: b_full,
                c: vec![],
            });
            // word_u: `word_u * (eff[0..64] + raw[0..32]) = 0`
            let mut b_wu = Vec::new();
            push_packed_mul(&mut b_wu, eff_w, 0, 64, 0);
            push_packed_mul(&mut b_wu, raw_w, 0, 32, 0);
            rows.push(SparseRow {
                a: vec![(col(W_CTRL, M_BIT_WORD_U), one)],
                b: b_wu,
                c: vec![],
            });
            // word_s: `word_s * (eff[0..64] + raw[0..32] + word_s31 * 0xffffffff_00000000) = 0`
            let mut b_ws = vec![(col(W_CTRL, word_s31_bit), Gf128(0xffff_ffff_0000_0000))];
            push_packed_mul(&mut b_ws, eff_w, 0, 64, 0);
            push_packed_mul(&mut b_ws, raw_w, 0, 32, 0);
            rows.push(SparseRow {
                a: vec![(col(W_CTRL, M_BIT_WORD_S), one)],
                b: b_ws,
                c: vec![],
            });
        };
    push_eff_checks(&mut s2, W_A, W_EFF_A, M_BIT_EFF_A_S31);
    push_eff_checks(&mut s2, W_B, W_EFF_B, M_BIT_EFF_B_S31);

    // 4. Sum constraints for conditional negations (`a_abs`, `b_abs`, `s_lo`, `s_hi`, `q_s`, `r_s`) (6 rows)
    let push_cond_neg_sum = |rows: &mut Vec<SparseRow>,
                             out_w: usize,
                             src_w: usize,
                             flag_bit: usize,
                             cin_bit: usize,
                             car_w: usize| {
        let mut b = vec![
            (col(W_CTRL, flag_bit), Gf128(u64::MAX as u128)),
            (col(W_CTRL, cin_bit), one),
        ];
        push_packed_mul(&mut b, out_w, 0, 64, 0);
        push_packed_mul(&mut b, src_w, 0, 64, 0);
        push_packed_mul(&mut b, car_w, 0, 63, 1);
        rows.push(SparseRow {
            a: vec![(c1, one)],
            b,
            c: vec![],
        });
    };
    push_cond_neg_sum(
        &mut s2,
        W_A_ABS,
        W_EFF_A,
        M_BIT_A_NEG,
        M_BIT_A_NEG,
        W_CAR_AABS,
    );
    push_cond_neg_sum(
        &mut s2,
        W_B_ABS,
        W_EFF_B,
        M_BIT_B_NEG,
        M_BIT_B_NEG,
        W_CAR_BABS,
    );
    push_cond_neg_sum(&mut s2, W_SLO, W_PLO, M_BIT_P_NEG, M_BIT_P_NEG, W_CAR_SLO);
    push_cond_neg_sum(
        &mut s2,
        W_SHI,
        W_PHI,
        M_BIT_P_NEG,
        M_BIT_SLO_COUT,
        W_CAR_SHI,
    );
    push_cond_neg_sum(&mut s2, W_QS, W_QU, M_BIT_Q_NEG, M_BIT_Q_NEG, W_CAR_QS);
    push_cond_neg_sum(&mut s2, W_RS, W_RU, M_BIT_R_NEG, M_BIT_R_NEG, W_CAR_RS);

    // 5. Multiplier input routing: `u_y == b_abs`, `is_mul => u_x == a_abs`, `is_div => u_x == q_u` (3 rows)
    {
        let mut b = Vec::new();
        push_packed_mul(&mut b, W_UY, 0, 64, 0);
        push_packed_mul(&mut b, W_B_ABS, 0, 64, 0);
        s2.push(SparseRow {
            a: vec![(c1, one)],
            b,
            c: vec![],
        });
    }
    {
        let mut b = Vec::new();
        push_packed_mul(&mut b, W_UX, 0, 64, 0);
        push_packed_mul(&mut b, W_A_ABS, 0, 64, 0);
        s2.push(SparseRow {
            a: vec![(col(W_CTRL, M_BIT_IS_MUL), one)],
            b,
            c: vec![],
        });
    }
    {
        let mut b = Vec::new();
        push_packed_mul(&mut b, W_UX, 0, 64, 0);
        push_packed_mul(&mut b, W_QU, 0, 64, 0);
        s2.push(SparseRow {
            a: vec![(col(W_CTRL, M_BIT_IS_DIV), one)],
            b,
            c: vec![],
        });
    }

    // 6. Division verification when `div_nz == 1`:
    //    (a) `p_hi == 0`
    //    (b) `p_lo + r_u == a_abs` AND `car_divsum[63] == 0`
    //    (c) `car_divlt[63] == 0` (`r_u < b_abs`)
    {
        let mut b = Vec::new();
        push_packed_mul(&mut b, W_PHI, 0, 64, 0);
        s2.push(SparseRow {
            a: vec![(col(W_CTRL, M_BIT_DIV_NZ), one)],
            b,
            c: vec![],
        });
    }
    {
        let mut b = Vec::new();
        push_packed_mul(&mut b, W_PLO, 0, 64, 0);
        push_packed_mul(&mut b, W_RU, 0, 64, 0);
        push_packed_mul(&mut b, W_A_ABS, 0, 64, 0);
        push_packed_mul(&mut b, W_CAR_DIVSUM, 0, 64, 1); // bit 64 is overflow `car_divsum[63]`!
        s2.push(SparseRow {
            a: vec![(col(W_CTRL, M_BIT_DIV_NZ), one)],
            b,
            c: vec![],
        });
    }
    s2.push(SparseRow {
        a: vec![(col(W_CTRL, M_BIT_DIV_NZ), one)],
        b: vec![(col(W_CAR_DIVLT, 63), one)],
        c: vec![],
    });

    // 7. `rd` output selection across all 13 ops (7 rows!)
    // - Mul (oh[0]): rd == s_lo (= p_lo)
    {
        let mut b = Vec::new();
        push_packed_mul(&mut b, W_RD, 0, 64, 0);
        push_packed_mul(&mut b, W_SLO, 0, 64, 0);
        s2.push(SparseRow {
            a: vec![(col(W_CTRL, M_BIT_OH), one)],
            b,
            c: vec![],
        });
    }
    // - Mulh/Mulhsu/Mulhu (oh[1], oh[2], oh[3]): rd == s_hi
    {
        let mut b = Vec::new();
        push_packed_mul(&mut b, W_RD, 0, 64, 0);
        push_packed_mul(&mut b, W_SHI, 0, 64, 0);
        s2.push(SparseRow {
            a: vec![
                (col(W_CTRL, M_BIT_OH + 1), one),
                (col(W_CTRL, M_BIT_OH + 2), one),
                (col(W_CTRL, M_BIT_OH + 3), one),
            ],
            b,
            c: vec![],
        });
    }
    // - Mulw (oh[4]): rd == sext32(p_lo[0..32]) (and rd_s31 == p_lo[31])
    {
        let mut b = vec![(col(W_CTRL, M_BIT_RD_S31), Gf128(0xffff_ffff_0000_0000))];
        push_packed_mul(&mut b, W_RD, 0, 64, 0);
        push_packed_mul(&mut b, W_PLO, 0, 32, 0);
        s2.push(SparseRow {
            a: vec![(col(W_CTRL, M_BIT_OH + 4), one)],
            b,
            c: vec![],
        });
    }
    // - W-op sign bit check: `is_word * (rd_s31 + rd[31]) = 0`
    s2.push(SparseRow {
        a: vec![(col(W_CTRL, M_BIT_IS_WORD), one)],
        b: vec![(col(W_CTRL, M_BIT_RD_S31), one), (col(W_RD, 31), one)],
        c: vec![],
    });
    // - Div quotient / Rem output selection (7 rows: Q_Z, Q64_NZ, QW_NZ, R64_Z, RW_Z, R64_NZ, RW_NZ)
    {
        let mut b = vec![(c1, Gf128(u64::MAX as u128))];
        push_packed_mul(&mut b, W_RD, 0, 64, 0);
        s2.push(SparseRow {
            a: vec![(col(W_DECODE_TMP, DT_Q_Z), one)],
            b,
            c: vec![],
        });
    }
    {
        let mut b = Vec::new();
        push_packed_mul(&mut b, W_RD, 0, 64, 0);
        push_packed_mul(&mut b, W_QS, 0, 64, 0);
        s2.push(SparseRow {
            a: vec![(col(W_DECODE_TMP, DT_Q64_NZ), one)],
            b,
            c: vec![],
        });
    }
    {
        let mut b = vec![(col(W_CTRL, M_BIT_RD_S31), Gf128(0xffff_ffff_0000_0000))];
        push_packed_mul(&mut b, W_RD, 0, 64, 0);
        push_packed_mul(&mut b, W_QS, 0, 32, 0);
        s2.push(SparseRow {
            a: vec![(col(W_DECODE_TMP, DT_QW_NZ), one)],
            b,
            c: vec![],
        });
    }
    {
        let mut b = Vec::new();
        push_packed_mul(&mut b, W_RD, 0, 64, 0);
        push_packed_mul(&mut b, W_EFF_A, 0, 64, 0);
        s2.push(SparseRow {
            a: vec![(col(W_DECODE_TMP, DT_R64_Z), one)],
            b,
            c: vec![],
        });
    }
    {
        let mut b = vec![(col(W_CTRL, M_BIT_RD_S31), Gf128(0xffff_ffff_0000_0000))];
        push_packed_mul(&mut b, W_RD, 0, 64, 0);
        push_packed_mul(&mut b, W_EFF_A, 0, 32, 0);
        s2.push(SparseRow {
            a: vec![(col(W_DECODE_TMP, DT_RW_Z), one)],
            b,
            c: vec![],
        });
    }
    {
        let mut b = Vec::new();
        push_packed_mul(&mut b, W_RD, 0, 64, 0);
        push_packed_mul(&mut b, W_RS, 0, 64, 0);
        s2.push(SparseRow {
            a: vec![(col(W_DECODE_TMP, DT_R64_NZ), one)],
            b,
            c: vec![],
        });
    }
    {
        let mut b = vec![(col(W_CTRL, M_BIT_RD_S31), Gf128(0xffff_ffff_0000_0000))];
        push_packed_mul(&mut b, W_RD, 0, 64, 0);
        push_packed_mul(&mut b, W_RS, 0, 32, 0);
        s2.push(SparseRow {
            a: vec![(col(W_DECODE_TMP, DT_RW_NZ), one)],
            b,
            c: vec![],
        });
    }

    assert!(s2.len() <= MULDIV_S2_ROWS, "s2 rows {} > 128", s2.len());
    while s2.len() < MULDIV_S2_ROWS {
        s2.push(SparseRow::default());
    }

    MulDivR1cs {
        s1_rows: s1,
        s2_rows: s2,
        flat_s1: std::sync::Arc::new(std::sync::OnceLock::new()),
        flat_s2: std::sync::Arc::new(std::sync::OnceLock::new()),
    }
}

// ============================================================================
// Pack + Prover + Statement-Only Verifier for `MulDivProof`
// ============================================================================

/// Evaluate a single sparse `s1` or `s2` row over `W[0..16384]`.
#[inline]
pub fn eval_muldiv_sparse_row(
    row: &SparseRow,
    w: &[u64; MULDIV_ROW_U64_WORDS],
) -> (Gf128, Gf128, Gf128) {
    let eval_side = |terms: &[(u16, Gf128)]| -> Gf128 {
        let mut acc = Gf128::ZERO;
        for &(col_idx, coeff) in terms {
            let bit_on = if (col_idx as usize) == MULDIV_COL_CONST_ONE {
                1u64
            } else {
                get_bit(w, col_idx as usize)
            };
            if bit_on != 0 {
                acc += coeff;
            }
        }
        acc
    };
    (eval_side(&row.a), eval_side(&row.b), eval_side(&row.c))
}

/// Pack `events` (padded with `en = 0` `Mul(0, 0) -> 0` NOP rows up to `T_M = 2^log_rows`)
/// into `rows_words` (`T_M` rows of `256` `u64` words) and directly into `packed_dst` (`T_M * 128` `Gf128`s).
pub fn pack_muldiv_component(
    events: &[MulDivEvent],
    log_rows: usize,
    packed_dst: &mut [Gf128],
) -> Vec<[u64; MULDIV_ROW_U64_WORDS]> {
    let t_m = 1usize << log_rows;
    assert!(events.len() <= t_m);
    assert_eq!(packed_dst.len(), t_m * MULDIV_ROW_GF128_WORDS);

    let rows: Vec<[u64; MULDIV_ROW_U64_WORDS]> = (0..t_m)
        .into_par_iter()
        .map(|j| {
            if let Some(&ev) = events.get(j) {
                build_muldiv_row_words(ev, true)
            } else {
                build_muldiv_row_words(
                    MulDivEvent {
                        op: MulDivOp::Mul,
                        a: 0,
                        b: 0,
                        rd: 0,
                    },
                    false,
                )
            }
        })
        .collect();

    let dst_u64: &mut [u64] = bytemuck::cast_slice_mut(packed_dst);
    dst_u64
        .par_chunks_exact_mut(MULDIV_ROW_U64_WORDS)
        .zip(rows.par_iter())
        .for_each(|(dst, src)| dst.copy_from_slice(src));

    rows
}

/// Complete proof for the `MulDiv` coprocessor + GKR Grand-Product Bus linkage.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MulDivProof {
    pub log_rows: usize,
    pub s1_row_proof: SumcheckProof,
    pub s2_row_proof: SumcheckProof,
    pub cyc_proof: SumcheckProof,
    pub cyc_evals: [Gf128; 5],
    pub inner_col_proof: SumcheckProof,
    pub row_w_eval: Gf128,
    pub gp_proof: GrandProductProof,
    pub leaf_proof: BusLeafProof,
    pub bus_col_proof: SumcheckProof,
    pub bus_col_eval: Gf128,
}

fn eval_combined_muldiv_matrices(
    r1cs: &MulDivR1cs,
    r_row_1: &[Gf128],
    r_row_2: &[Gf128],
    alpha: &[Gf128; 5],
    gamma: Gf128,
) -> (Vec<Gf128>, Gf128) {
    let eq_r1 = eq_table(r_row_1);
    let eq_r2 = eq_table(r_row_2);
    let mut m_comb = vec![Gf128::ZERO; MULDIV_ROW_BITS];
    let mut c_const = Gf128::ZERO;

    let mut acc_terms = |terms: &[(u16, Gf128)], scale: Gf128| {
        if scale.is_zero() {
            return;
        }
        for &(c_idx, coeff) in terms {
            let v = if coeff == Gf128::ONE {
                scale
            } else {
                scale * coeff
            };
            if (c_idx as usize) == MULDIV_COL_CONST_ONE {
                c_const += v;
            } else {
                m_comb[c_idx as usize] += v;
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

fn fold_muldiv_row_at_r_cyc(rows: &[[u64; MULDIV_ROW_U64_WORDS]], r_cyc: &[Gf128]) -> Vec<Gf128> {
    let t_m = rows.len();
    let eq_c = eq_table(r_cyc);
    let buckets = (0..t_m)
        .into_par_iter()
        .fold(
            || vec![[Gf128::ZERO; 16]; MULDIV_ROW_U64_WORDS * 16],
            |mut acc, j| {
                let ew = eq_c[j];
                let w = &rows[j];
                for seg in 0..MULDIV_ROW_U64_WORDS {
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
            || vec![[Gf128::ZERO; 16]; MULDIV_ROW_U64_WORDS * 16],
            |mut a, b| {
                for i in 0..a.len() {
                    for nib in 0..16 {
                        a[i][nib] += b[i][nib];
                    }
                }
                a
            },
        );

    let mut w_eval = vec![Gf128::ZERO; MULDIV_ROW_BITS];
    for seg in 0..MULDIV_ROW_U64_WORDS {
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
                w_eval[seg * 64 + n * 4 + bit] = acc;
            }
        }
    }
    w_eval
}

fn build_muldiv_bus_col_weights(r_bus_bit: &[Gf128], beta_bus: &[Gf128; 5]) -> Vec<Gf128> {
    let eq_b6 = eq_table(r_bus_bit);
    let mut w = vec![Gf128::ZERO; 256];
    for b in 0..4 {
        w[b] = beta_bus[1] * Gf128(1u128 << b);
    }
    for i in 0..64 {
        w[64 + i] = beta_bus[2] * eq_b6[i];
        w[128 + i] = beta_bus[3] * eq_b6[i];
        w[192 + i] = beta_bus[4] * eq_b6[i];
    }
    w
}

/// Fold the low 256 bits (`op, en, a, b, rd`) of every `MulDiv` row at `r_j`.
fn eval_muldiv_lo256_at_rj(rows: &[[u64; MULDIV_ROW_U64_WORDS]], r_j: &[Gf128]) -> Vec<Gf128> {
    let eq_c = eq_table(r_j);
    let buckets = (0..rows.len())
        .into_par_iter()
        .fold(
            || vec![[Gf128::ZERO; 16]; 4 * 16],
            |mut acc, j| {
                let ew = eq_c[j];
                let w = &rows[j];
                for seg in 0..4 {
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
            || vec![[Gf128::ZERO; 16]; 4 * 16],
            |mut a, b| {
                for i in 0..64 {
                    for nib in 0..16 {
                        a[i][nib] += b[i][nib];
                    }
                }
                a
            },
        );
    let mut out = vec![Gf128::ZERO; 256];
    for seg in 0..4 {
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

/// Prove the `MulDiv` coprocessor R1CS relation + GKR Grand-Product Bus receiver leaf.
///
/// Emits `3` `BitClaim`s on MosaicPCS component `comp_id`.
///
/// **Fiat–Shamir requirement**: Callers MUST absorb the `MosaicPCS` commitment root and
/// `muldiv_log_rows` into `transcript` prior to sampling `(r_bus_bit, beta_bus, gamma_bus)`,
/// as `prove_magnetar` / `verify_magnetar` do via `init_magnetar_transcript`.
pub fn prove_muldiv(
    comp_id: usize,
    rows: &[[u64; MULDIV_ROW_U64_WORDS]],
    log_rows: usize,
    r_bus_bit: &[Gf128],
    beta_bus: &[Gf128; 5],
    gamma_bus: Gf128,
    r1cs: &MulDivR1cs,
    transcript: &mut Transcript,
) -> (MulDivProof, Vec<BitClaim>) {
    let (proof, claims, _) = prove_muldiv_inner(
        comp_id, rows, log_rows, r_bus_bit, beta_bus, gamma_bus, r1cs, None, transcript,
    );
    (proof, claims)
}

/// Inner `MulDiv` coprocessor prover with optional shared ZK prover context.
/// In ZK mode returns `Some((gp_root_prod_zv, zk_bit_claims))`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prove_muldiv_inner(
    comp_id: usize,
    rows: &[[u64; MULDIV_ROW_U64_WORDS]],
    log_rows: usize,
    r_bus_bit: &[Gf128],
    beta_bus: &[Gf128; 5],
    gamma_bus: Gf128,
    r1cs: &MulDivR1cs,
    mut zk: Option<&mut ZkProverCtx>,
    transcript: &mut Transcript,
) -> (MulDivProof, Vec<BitClaim>, Option<(ZkVal, Vec<ZkBitClaim>)>) {
    let t_m = 1usize << log_rows;
    assert_eq!(rows.len(), t_m);
    assert_eq!(r_bus_bit.len(), 6);

    let tau_cyc = transcript.challenge_vec(log_rows);
    let tau_row_1 = transcript.challenge_vec(MULDIV_S1_LOG_ROWS);
    let tau_row_2 = transcript.challenge_vec(MULDIV_S2_LOG_ROWS);
    let eq_cyc = eq_table(&tau_cyc);

    let flat_rows: &[u64] = bytemuck::cast_slice(rows);
    let w_folded = crate::precompile::fold_bits_weighted(flat_rows, MULDIV_ROW_U64_WORDS, &eq_cyc);
    let s1 = r1cs.flat_s1();
    let s2 = r1cs.flat_s2();

    // 1A: 64-call bit-sliced `s1` evaluation + GPU/deferred-fold 14-round Gruen deg-3 sumcheck!
    const S1_BYTES: usize = MULDIV_S1_ROWS / 8;
    let (mut a_masks_flat, mut b_masks_flat) = crate::precompile::build_s1_masks_bitsliced(
        s1,
        S1_BYTES,
        flat_rows,
        MULDIV_ROW_U64_WORDS,
        MULDIV_COL_CONST_ONE,
        t_m,
    );
    let mut c1_folded = vec![Gf128::ZERO; MULDIV_S1_ROWS];
    c1_folded[..s1.num_rows]
        .par_iter_mut()
        .enumerate()
        .for_each(|(r, dst)| {
            let mut acc = Gf128::ZERO;
            for &col_idx in s1.c_row(r) {
                acc += w_folded[col_idx as usize];
            }
            *dst = acc;
        });

    let mut s1_masker = zk.as_deref_mut().map(|z| {
        z.begin_sumcheck(
            MULDIV_S1_LOG_ROWS,
            3,
            Gf128::ZERO,
            &ZkLinear::zero(),
            transcript,
        )
    });
    let mut s1_rounds = Vec::with_capacity(MULDIV_S1_LOG_ROWS);
    let mut r_row_1 = Vec::with_capacity(MULDIV_S1_LOG_ROWS);
    let mut claim_1 = Gf128::ZERO;
    let mut eq_prefix_1 = Gf128::ONE;

    let gpu_s1 = if t_m.saturating_mul(S1_BYTES) >= 131_072 {
        let init_state = (
            transcript.clone(),
            s1_masker.clone(),
            claim_1,
            eq_prefix_1,
            Vec::with_capacity(MULDIV_S1_LOG_ROWS),
            Vec::with_capacity(MULDIV_S1_LOG_ROWS),
        );
        crate::gpu::prove_coproc_s1_bitmask_with_cb_cuda(
            &a_masks_flat,
            &b_masks_flat,
            &c1_folded,
            &eq_cyc,
            &tau_row_1,
            t_m,
            MULDIV_S1_LOG_ROWS,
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

    let (mut ca1, mut cb1) =
        if let Some(((t_after, m_after, c_after, eq_after, r_vec, c_vec), va1, vb1)) = gpu_s1 {
            *transcript = t_after;
            s1_masker = m_after;
            claim_1 = c_after;
            eq_prefix_1 = eq_after;
            s1_rounds = r_vec;
            r_row_1 = c_vec;
            a_masks_flat.clear();
            a_masks_flat.shrink_to_fit();
            b_masks_flat.clear();
            b_masks_flat.shrink_to_fit();
            (va1, vb1)
        } else {
            const FOLD_ROUND: usize = 4;
            let mut s1_folded: Option<(Vec<Gf128>, Vec<Gf128>, usize)> = None;
            for round in 0..MULDIV_S1_LOG_ROWS {
                let tau_i = tau_row_1[round];
                let need_q1 = tau_i.is_zero();
                let eq_hi = eq_table(&tau_row_1[round + 1..]);
                let num_pairs = eq_hi.len();

                let (ab_q0, ab_q1, ab_q2) =
                    if let Some((ref a_flat, ref b_flat, cur_stride)) = s1_folded {
                        (0..t_m)
                            .into_par_iter()
                            .map(|j| {
                                let w_cyc = eq_cyc[j];
                                let aa = &a_flat[j * cur_stride..(j + 1) * cur_stride];
                                let bb = &b_flat[j * cur_stride..(j + 1) * cur_stride];
                                let mut t0 = Gf128::ZERO;
                                let mut t1 = Gf128::ZERO;
                                let mut t2 = Gf128::ZERO;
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
                                    let wp = eq_hi[p];
                                    let da = a0 + a1;
                                    let db = b0 + b1;
                                    t0 += wp * (a0 * b0);
                                    t2 += wp * (da * db);
                                    if need_q1 {
                                        t1 += wp * (a0 * db + da * b0);
                                    }
                                }
                                (w_cyc * t0, w_cyc * t1, w_cyc * t2)
                            })
                            .reduce(
                                || (Gf128::ZERO, Gf128::ZERO, Gf128::ZERO),
                                |(a0, a1, a2), (b0, b1, b2)| (a0 + b0, a1 + b1, a2 + b2),
                            )
                    } else if round < 3 {
                        let eq_r = eq_table(&r_row_1);
                        let grp_size = 1usize << round;
                        let pairs_per_byte = 4 >> round;
                        let mask = (1u8 << grp_size) - 1;
                        let mut val_lut = vec![Gf128::ZERO; 1 << grp_size];
                        for bits in 0..(1usize << grp_size) {
                            let mut acc = Gf128::ZERO;
                            for b in 0..grp_size {
                                if ((bits >> b) & 1) != 0 {
                                    acc += eq_r[b];
                                }
                            }
                            val_lut[bits] = acc;
                        }
                        (0..t_m)
                            .into_par_iter()
                            .map(|j| {
                                let w_cyc = eq_cyc[j];
                                let ab = &a_masks_flat[j * S1_BYTES..(j + 1) * S1_BYTES];
                                let bb = &b_masks_flat[j * S1_BYTES..(j + 1) * S1_BYTES];
                                let mut t0 = Gf128::ZERO;
                                let mut t1 = Gf128::ZERO;
                                let mut t2 = Gf128::ZERO;
                                for bi in 0..S1_BYTES {
                                    let a_byte = ab[bi];
                                    let b_byte = bb[bi];
                                    if a_byte == 0 || b_byte == 0 {
                                        continue;
                                    }
                                    for lp in 0..pairs_per_byte {
                                        let p = bi * pairs_per_byte + lp;
                                        let sh0 = (lp * 2) * grp_size;
                                        let sh1 = sh0 + grp_size;
                                        let a0 = val_lut[((a_byte >> sh0) & mask) as usize];
                                        let a1 = val_lut[((a_byte >> sh1) & mask) as usize];
                                        let b0 = val_lut[((b_byte >> sh0) & mask) as usize];
                                        let b1 = val_lut[((b_byte >> sh1) & mask) as usize];
                                        if (a0.is_zero() && a1.is_zero())
                                            || (b0.is_zero() && b1.is_zero())
                                        {
                                            continue;
                                        }
                                        let wp = eq_hi[p];
                                        let da = a0 + a1;
                                        let db = b0 + b1;
                                        t0 += wp * (a0 * b0);
                                        t2 += wp * (da * db);
                                        if need_q1 {
                                            t1 += wp * (a0 * db + da * b0);
                                        }
                                    }
                                }
                                (w_cyc * t0, w_cyc * t1, w_cyc * t2)
                            })
                            .reduce(
                                || (Gf128::ZERO, Gf128::ZERO, Gf128::ZERO),
                                |(a0, a1, a2), (b0, b1, b2)| (a0 + b0, a1 + b1, a2 + b2),
                            )
                    } else {
                        // `round == 3`: 1 byte per group (`stride = 1`)
                        let eq_r = eq_table(&r_row_1);
                        let mut byte_lut = [Gf128::ZERO; 256];
                        for b in 0..8usize {
                            let w = eq_r[b];
                            let bit = 1usize << b;
                            for prev in 0..bit {
                                byte_lut[prev | bit] = byte_lut[prev] + w;
                            }
                        }
                        (0..t_m)
                            .into_par_iter()
                            .map(|j| {
                                let w_cyc = eq_cyc[j];
                                let ab = &a_masks_flat[j * S1_BYTES..(j + 1) * S1_BYTES];
                                let bb = &b_masks_flat[j * S1_BYTES..(j + 1) * S1_BYTES];
                                let mut t0 = Gf128::ZERO;
                                let mut t1 = Gf128::ZERO;
                                let mut t2 = Gf128::ZERO;
                                for p in 0..num_pairs {
                                    let x0 = ab[2 * p];
                                    let x1 = ab[2 * p + 1];
                                    if (x0 | x1) == 0 {
                                        continue;
                                    }
                                    let y0 = bb[2 * p];
                                    let y1 = bb[2 * p + 1];
                                    if (y0 | y1) == 0 {
                                        continue;
                                    }
                                    let a0 = byte_lut[x0 as usize];
                                    let a1 = byte_lut[x1 as usize];
                                    let b0 = byte_lut[y0 as usize];
                                    let b1 = byte_lut[y1 as usize];
                                    let wp = eq_hi[p];
                                    let da = a0 + a1;
                                    let db = b0 + b1;
                                    t0 += wp * (a0 * b0);
                                    t2 += wp * (da * db);
                                    if need_q1 {
                                        t1 += wp * (a0 * db + da * b0);
                                    }
                                }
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
                let rp = gruen_deg3_round(
                    tau_i,
                    claim_1,
                    eq_prefix_1,
                    ab_q0 + c_q0,
                    ab_q2,
                    ab_q1 + c_q1,
                );
                let (sent_rp, r) = ZkRoundMasker::opt_mask_round(
                    s1_masker.as_mut(),
                    round,
                    rp.clone(),
                    transcript,
                );
                claim_1 = rp.eval_at(claim_1, r);
                eq_prefix_1 *= Gf128::ONE + tau_i + r;
                s1_rounds.push(sent_rp);
                r_row_1.push(r);
                fold_lsb_in_place(&mut c1_folded, r);

                if let Some((ref mut a_flat, ref mut b_flat, ref mut cur_stride)) = s1_folded {
                    fold_lsb_in_place(a_flat, r);
                    fold_lsb_in_place(b_flat, r);
                    *cur_stride /= 2;
                } else if round + 1 == FOLD_ROUND {
                    let eq_r = eq_table(&r_row_1);
                    let out_len = MULDIV_S1_ROWS >> FOLD_ROUND;
                    let stride = 1usize << (FOLD_ROUND - 3);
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
                    let mut a_flat = vec![Gf128::ZERO; t_m * out_len];
                    let mut b_flat = vec![Gf128::ZERO; t_m * out_len];
                    a_flat
                        .par_chunks_mut(out_len)
                        .zip(b_flat.par_chunks_mut(out_len))
                        .enumerate()
                        .for_each(|(j, (aa, bb_out))| {
                            let ab = &a_masks_flat[j * S1_BYTES..(j + 1) * S1_BYTES];
                            let bb = &b_masks_flat[j * S1_BYTES..(j + 1) * S1_BYTES];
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
                                bb_out[i] = b_acc;
                            }
                        });
                    a_masks_flat.clear();
                    a_masks_flat.shrink_to_fit();
                    b_masks_flat.clear();
                    b_masks_flat.shrink_to_fit();
                    s1_folded = Some((a_flat, b_flat, out_len));
                }
            }
            let (af, bf, st) = s1_folded.unwrap();
            debug_assert_eq!(st, 1);
            (af, bf)
        };
    drop(c1_folded);
    let eq1_inv = eq_prefix_1.inv().unwrap();
    let claim_1_cyc = claim_1 * eq1_inv;
    let s1_final_zv = s1_masker.map(|m_sk| {
        zk.as_deref_mut()
            .unwrap()
            .finish_sumcheck(m_sk, &r_row_1, claim_1)
    });
    let claim_1_lin = s1_final_zv.map(|z| z.lin.scale(eq1_inv));

    // 1B: Exact per-cycle S2 row rounds (`7` Gruen deg-3 rounds over `128` rows, flat contiguous!)
    let mut a2_flat = vec![Gf128::ZERO; t_m * MULDIV_S2_ROWS];
    let mut b2_flat = vec![Gf128::ZERO; t_m * MULDIV_S2_ROWS];
    a2_flat
        .par_chunks_mut(MULDIV_S2_ROWS)
        .zip(b2_flat.par_chunks_mut(MULDIV_S2_ROWS))
        .enumerate()
        .for_each(|(j, (aa, bb))| {
            let w = &rows[j];
            for r in 0..s2.num_rows {
                let (sa, sb) = crate::precompile::eval_flat_s2_ab(s2, r, w, MULDIV_COL_CONST_ONE);
                aa[r] = sa;
                bb[r] = sb;
            }
        });
    let mut c2_folded = vec![Gf128::ZERO; MULDIV_S2_ROWS];
    for r in 0..s2.num_rows {
        let mut acc = Gf128::ZERO;
        for &(col_idx, coeff) in s2.c_row(r) {
            acc += w_folded[col_idx as usize] * coeff;
        }
        c2_folded[r] = acc;
    }
    drop(w_folded);

    let mut s2_masker = zk.as_deref_mut().map(|z| {
        z.begin_sumcheck(
            MULDIV_S2_LOG_ROWS,
            3,
            Gf128::ZERO,
            &ZkLinear::zero(),
            transcript,
        )
    });
    let mut s2_rounds = Vec::with_capacity(MULDIV_S2_LOG_ROWS);
    let mut r_row_2 = Vec::with_capacity(MULDIV_S2_LOG_ROWS);
    let mut claim_2 = Gf128::ZERO;
    let mut eq_prefix_2 = Gf128::ONE;
    let mut cur_s2_stride = MULDIV_S2_ROWS;
    for round in 0..MULDIV_S2_LOG_ROWS {
        let tau_i = tau_row_2[round];
        let need_q1 = tau_i.is_zero();
        let eq_hi = eq_table(&tau_row_2[round + 1..]);
        let num_pairs = eq_hi.len();
        let (ab_q0, ab_q1, ab_q2) = (0..t_m)
            .into_par_iter()
            .map(|j| {
                let w_cyc = eq_cyc[j];
                let aa = &a2_flat[j * cur_s2_stride..(j + 1) * cur_s2_stride];
                let bb = &b2_flat[j * cur_s2_stride..(j + 1) * cur_s2_stride];
                let mut t0 = Gf128::ZERO;
                let mut t1 = Gf128::ZERO;
                let mut t2 = Gf128::ZERO;
                for p in 0..num_pairs {
                    let a0 = aa[2 * p];
                    let a1 = aa[2 * p + 1];
                    let b0 = bb[2 * p];
                    let b1 = bb[2 * p + 1];
                    if (a0.is_zero() && a1.is_zero()) || (b0.is_zero() && b1.is_zero()) {
                        continue;
                    }
                    let wp = eq_hi[p];
                    let da = a0 + a1;
                    let db = b0 + b1;
                    t0 += wp * (a0 * b0);
                    t2 += wp * (da * db);
                    if need_q1 {
                        t1 += wp * (a0 * db + da * b0);
                    }
                }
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
        let rp = gruen_deg3_round(
            tau_i,
            claim_2,
            eq_prefix_2,
            ab_q0 + c_q0,
            ab_q2,
            ab_q1 + c_q1,
        );
        let (sent_rp, r) =
            ZkRoundMasker::opt_mask_round(s2_masker.as_mut(), round, rp.clone(), transcript);
        claim_2 = rp.eval_at(claim_2, r);
        eq_prefix_2 *= Gf128::ONE + tau_i + r;
        s2_rounds.push(sent_rp);
        r_row_2.push(r);
        fold_lsb_in_place(&mut a2_flat, r);
        fold_lsb_in_place(&mut b2_flat, r);
        cur_s2_stride /= 2;
        fold_lsb_in_place(&mut c2_folded, r);
    }
    debug_assert_eq!(cur_s2_stride, 1);
    let mut ca2 = a2_flat;
    let mut cb2 = b2_flat;
    drop(c2_folded);
    drop(eq_cyc);
    let eq2_inv = eq_prefix_2.inv().unwrap();
    let claim_2_cyc = claim_2 * eq2_inv;
    let s2_final_zv = s2_masker.map(|m_sk| {
        zk.as_deref_mut()
            .unwrap()
            .finish_sumcheck(m_sk, &r_row_2, claim_2)
    });
    let claim_2_lin = s2_final_zv.map(|z| z.lin.scale(eq2_inv));

    // 2. Combined `log_rows` cycle sumcheck (zero 3rd matrix pass — reuse `ca1, cb1, ca2, cb2` + `O(nnz(C))` `col_w_c`!)
    let gamma_sc = transcript.challenge_gf128();
    let mut comb_claim = claim_1_cyc + gamma_sc * claim_2_cyc;
    let comb_lin = if zk.is_some() {
        let mut l = claim_1_lin.unwrap();
        l.add_scaled_in_place(&claim_2_lin.unwrap(), gamma_sc);
        Some(l)
    } else {
        None
    };

    let eq_r1 = eq_table(&r_row_1);
    let eq_r2 = eq_table(&r_row_2);
    let mut col_w_c = vec![Gf128::ZERO; MULDIV_ROW_BITS + 1];
    for r in 0..s1.num_rows {
        let er = eq_r1[r];
        for &col_idx in s1.c_row(r) {
            col_w_c[col_idx as usize] += er;
        }
    }
    for r in 0..s2.num_rows {
        let er = gamma_sc * eq_r2[r];
        for &(col_idx, coeff) in s2.c_row(r) {
            col_w_c[col_idx as usize] += er * coeff;
        }
    }
    let c_const_comb = col_w_c[MULDIV_COL_CONST_ONE];
    let mut cc_comb: Vec<Gf128> = (0..t_m)
        .into_par_iter()
        .map(|j| {
            let w = &rows[j];
            let mut acc = c_const_comb;
            for (wi, &word) in w.iter().enumerate() {
                let mut x = word;
                let base = wi * 64;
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
        let (sent_ce, ce_zvs) = z.blind_wires(&cyc_evals, b"md-cyc-evals", transcript);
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
        transcript.absorb_gf128_slice(b"md-cyc-evals", &cyc_evals);
        (cyc_evals, None)
    };

    // 3. 14-round inner col sum-check -> 1 MosaicPCS BitClaim on `comp_id`
    let alpha_v = transcript.challenge_vec(5);
    let alpha: [Gf128; 5] = alpha_v.try_into().unwrap();
    let (mut m_comb, c_const) =
        eval_combined_muldiv_matrices(r1cs, &r_row_1, &r_row_2, &alpha, gamma_sc);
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
    let mut w_eval = fold_muldiv_row_at_r_cyc(rows, &r_cyc);
    let (inner_rounds, r_col, inner_final_zv) = prove_product2_rounds_opt(
        &mut m_comb,
        &mut w_eval,
        MULDIV_ROW_LOG_BITS,
        Some(inner_claim),
        inner_lin.as_ref(),
        zk.as_deref_mut(),
        transcript,
    );
    let row_w_eval = w_eval[0];
    let (sent_row_w_eval, row_w_zv) = if let Some(z) = zk.as_deref_mut() {
        let (sent_rw, rw_zv) = z.blind_wire(row_w_eval, b"md-row-w", transcript);
        z.assert_eq(&inner_final_zv.unwrap().lin, &rw_zv.lin.scale(m_comb[0]));
        (sent_rw, Some(rw_zv))
    } else {
        transcript.absorb_gf128(b"md-row-w", row_w_eval);
        (row_w_eval, None)
    };

    // 4. Grand-Product Bus on Receiver side + Leaf Opening
    let eq_bus6 = eq_table(r_bus_bit);
    let bus_lut = ByteBitLut::from_weights(&eq_bus6);
    let mut en_bits = Vec::with_capacity(t_m);
    let mut h_vals = Vec::with_capacity(t_m);
    let mut leaves = Vec::with_capacity(t_m);
    for w in rows {
        let op_u8 = (w[W_CTRL] & 0xf) as u64;
        let en = ((w[W_CTRL] >> M_BIT_EN) & 1) as u8;
        let h = gamma_bus
            + beta_bus[0].mul_u64(TAG_MULDIV)
            + beta_bus[1].mul_u64(op_u8)
            + beta_bus[2] * bus_lut.eval_u64(w[W_A])
            + beta_bus[3] * bus_lut.eval_u64(w[W_B])
            + beta_bus[4] * bus_lut.eval_u64(w[W_RD]);
        en_bits.push(en);
        h_vals.push(h);
        leaves.push(if en != 0 { h } else { Gf128::ONE });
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

    // Link `leaf_proof.h_eval` via 8-round inner product over low 256 cols at `r_leaf_prime`
    let mut w_col_bus = build_muldiv_bus_col_weights(r_bus_bit, beta_bus);
    let bus_const = gamma_bus + beta_bus[0].mul_u64(TAG_MULDIV);
    let bus_claim_plain = h_zv.as_ref().map(|hz| hz.val + bus_const);
    let bus_claim_lin = h_zv
        .as_ref()
        .map(|hz| hz.lin.add(&ZkLinear::public(bus_const)));
    let mut row_lo = eval_muldiv_lo256_at_rj(rows, &r_leaf_prime);
    let (bus_rounds, r_col_bus, bus_final_zv) = prove_product2_rounds_opt(
        &mut w_col_bus,
        &mut row_lo,
        8,
        bus_claim_plain,
        bus_claim_lin.as_ref(),
        zk.as_deref_mut(),
        transcript,
    );
    let bus_col_eval = row_lo[0];
    let (sent_bus_col_eval, bus_col_zv) = if let Some(z) = zk.as_deref_mut() {
        let (sent_bc, bc_zv) = z.blind_wire(bus_col_eval, b"md-bus-col", transcript);
        z.assert_eq(&bus_final_zv.unwrap().lin, &bc_zv.lin.scale(w_col_bus[0]));
        (sent_bc, Some(bc_zv))
    } else {
        transcript.absorb_gf128(b"md-bus-col", bus_col_eval);
        (bus_col_eval, None)
    };

    let mut claims = Vec::with_capacity(3);
    // Claim 1: R1CS witness eval `(r_col || r_cyc)`
    let mut pt1 = Vec::with_capacity(MULDIV_ROW_LOG_BITS + log_rows);
    pt1.extend_from_slice(&r_col);
    pt1.extend_from_slice(&r_cyc);
    claims.push(BitClaim {
        comp_id,
        point: pt1.clone(),
        value: row_w_eval,
    });
    // Claim 2: Bus `en` bit `(bool_pt(M_BIT_EN) || r_leaf_prime)`
    let mut pt2 = Vec::with_capacity(MULDIV_ROW_LOG_BITS + log_rows);
    for b in 0..MULDIV_ROW_LOG_BITS {
        pt2.push(if ((M_BIT_EN >> b) & 1) != 0 {
            Gf128::ONE
        } else {
            Gf128::ZERO
        });
    }
    pt2.extend_from_slice(&r_leaf_prime);
    claims.push(BitClaim {
        comp_id,
        point: pt2.clone(),
        value: leaf_proof.en_eval,
    });
    // Claim 3: Bus `h` low-256 col eval `(r_col_bus || 0..0 || r_leaf_prime)`
    let mut pt3 = Vec::with_capacity(MULDIV_ROW_LOG_BITS + log_rows);
    pt3.extend_from_slice(&r_col_bus);
    pt3.resize(MULDIV_ROW_LOG_BITS, Gf128::ZERO);
    pt3.extend_from_slice(&r_leaf_prime);
    claims.push(BitClaim {
        comp_id,
        point: pt3.clone(),
        value: bus_col_eval,
    });

    let zk_out = gp_root_zv.map(|root_zv| {
        let zk_claims = vec![
            ZkBitClaim {
                comp_id,
                point: pt1,
                value: row_w_zv.unwrap(),
            },
            ZkBitClaim {
                comp_id,
                point: pt2,
                value: en_zv.unwrap(),
            },
            ZkBitClaim {
                comp_id,
                point: pt3,
                value: bus_col_zv.unwrap(),
            },
        ];
        (root_zv, zk_claims)
    });

    (
        MulDivProof {
            log_rows,
            s1_row_proof: SumcheckProof { rounds: s1_rounds },
            s2_row_proof: SumcheckProof { rounds: s2_rounds },
            cyc_proof: SumcheckProof { rounds: cyc_rounds },
            cyc_evals: sent_cyc_evals,
            inner_col_proof: SumcheckProof {
                rounds: inner_rounds,
            },
            row_w_eval: sent_row_w_eval,
            gp_proof,
            leaf_proof,
            bus_col_proof: SumcheckProof { rounds: bus_rounds },
            bus_col_eval: sent_bus_col_eval,
        },
        claims,
        zk_out,
    )
}

/// Statement-only verifier for `MulDivProof`.
///
/// Returns `(gp_proof.root_prod, mosaic_claims)` to match against CPU's GKR Grand-Product root.
pub fn verify_muldiv(
    comp_id: usize,
    r_bus_bit: &[Gf128],
    beta_bus: &[Gf128; 5],
    gamma_bus: Gf128,
    r1cs: &MulDivR1cs,
    proof: &MulDivProof,
    transcript: &mut Transcript,
) -> Result<(Gf128, Vec<BitClaim>), MulDivError> {
    let (root, claims, _) = verify_muldiv_inner(
        comp_id, r_bus_bit, beta_bus, gamma_bus, r1cs, proof, None, transcript,
    )?;
    Ok((root, claims))
}

/// Inner `MulDiv` verifier with optional shared ZK verifier context.
/// In ZK mode returns `Some((gp_root_prod_lin, zk_verify_bit_claims))`.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn verify_muldiv_inner(
    comp_id: usize,
    r_bus_bit: &[Gf128],
    beta_bus: &[Gf128; 5],
    gamma_bus: Gf128,
    r1cs: &MulDivR1cs,
    proof: &MulDivProof,
    mut zk: Option<&mut ZkVerifierCtx<'_>>,
    transcript: &mut Transcript,
) -> Result<
    (
        Gf128,
        Vec<BitClaim>,
        Option<(ZkLinear, Vec<ZkVerifyBitClaim>)>,
    ),
    MulDivError,
> {
    let log_rows = proof.log_rows;
    if log_rows < 4 || log_rows > 27 || r_bus_bit.len() != 6 {
        return Err(MulDivError::Verify("invalid MulDiv log_rows or r_bus_bit"));
    }
    let tau_cyc = transcript.challenge_vec(log_rows);
    let tau_row_1 = transcript.challenge_vec(MULDIV_S1_LOG_ROWS);
    let tau_row_2 = transcript.challenge_vec(MULDIV_S2_LOG_ROWS);

    if let Some(z) = zk.as_deref_mut() {
        let (r_row_1, s1_final_lin) = z
            .verify_sumcheck(
                &proof.s1_row_proof,
                &ZkLinear::zero(),
                MULDIV_S1_LOG_ROWS,
                3,
                transcript,
            )
            .map_err(MulDivError::Verify)?;
        let eq1_inv = eq_eval(&tau_row_1, &r_row_1)
            .inv()
            .ok_or(MulDivError::Verify("zero eq1"))?;
        let claim_1_lin = s1_final_lin.scale(eq1_inv);

        let (r_row_2, s2_final_lin) = z
            .verify_sumcheck(
                &proof.s2_row_proof,
                &ZkLinear::zero(),
                MULDIV_S2_LOG_ROWS,
                3,
                transcript,
            )
            .map_err(MulDivError::Verify)?;
        let eq2_inv = eq_eval(&tau_row_2, &r_row_2)
            .inv()
            .ok_or(MulDivError::Verify("zero eq2"))?;
        let claim_2_lin = s2_final_lin.scale(eq2_inv);

        let gamma_sc = transcript.challenge_gf128();
        let mut comb_lin = claim_1_lin;
        comb_lin.add_scaled_in_place(&claim_2_lin, gamma_sc);
        let (r_cyc, cyc_final_lin) = z
            .verify_sumcheck(&proof.cyc_proof, &comb_lin, log_rows, 3, transcript)
            .map_err(MulDivError::Verify)?;
        let cyc_lins = z
            .unblind_wires(&proof.cyc_evals, b"md-cyc-evals", transcript)
            .map_err(MulDivError::Verify)?;
        let prod1 = z
            .verify_product(&cyc_lins[0], &cyc_lins[1], transcript)
            .map_err(MulDivError::Verify)?;
        let prod2 = z
            .verify_product(&cyc_lins[2], &cyc_lins[3], transcript)
            .map_err(MulDivError::Verify)?;
        let mut rhs_cyc = prod1.add(&cyc_lins[4]);
        rhs_cyc.add_scaled_in_place(&prod2, gamma_sc);
        z.assert_eq(&cyc_final_lin, &rhs_cyc.scale(eq_eval(&tau_cyc, &r_cyc)));

        let alpha_v = transcript.challenge_vec(5);
        let alpha: [Gf128; 5] = alpha_v.try_into().unwrap();
        let (m_comb, c_const) =
            eval_combined_muldiv_matrices(r1cs, &r_row_1, &r_row_2, &alpha, gamma_sc);
        let mut inner_lin = ZkLinear::public(c_const);
        for i in 0..5 {
            inner_lin.add_scaled_in_place(&cyc_lins[i], alpha[i]);
        }
        let (r_col, inner_final_lin) = z
            .verify_sumcheck(
                &proof.inner_col_proof,
                &inner_lin,
                MULDIV_ROW_LOG_BITS,
                2,
                transcript,
            )
            .map_err(MulDivError::Verify)?;
        let row_w_lin = z
            .unblind_wire(proof.row_w_eval, b"md-row-w", transcript)
            .map_err(MulDivError::Verify)?;
        z.assert_eq(
            &inner_final_lin,
            &row_w_lin.scale(mle_eval(&m_comb, &r_col)),
        );

        let (r_gp_leaf, _, gp_zk) =
            verify_grand_product_inner(log_rows, &proof.gp_proof, Some(z), transcript)?;
        let (v_gp_leaf_lin, gp_root_lin) = gp_zk.unwrap();
        let (r_leaf_prime, leaf_zk) = verify_bus_leaf_inner(
            &r_gp_leaf,
            Gf128::ZERO,
            Some(&v_gp_leaf_lin),
            &proof.leaf_proof,
            Some(z),
            transcript,
        )?;
        let (en_lin, h_lin) = leaf_zk.unwrap();

        let w_col_bus = build_muldiv_bus_col_weights(r_bus_bit, beta_bus);
        let bus_lin = h_lin.add(&ZkLinear::public(
            gamma_bus + beta_bus[0].mul_u64(TAG_MULDIV),
        ));
        let (r_col_bus, bus_final_lin) = z
            .verify_sumcheck(&proof.bus_col_proof, &bus_lin, 8, 2, transcript)
            .map_err(MulDivError::Verify)?;
        let bus_col_lin = z
            .unblind_wire(proof.bus_col_eval, b"md-bus-col", transcript)
            .map_err(MulDivError::Verify)?;
        z.assert_eq(
            &bus_final_lin,
            &bus_col_lin.scale(mle_eval(&w_col_bus, &r_col_bus)),
        );

        let mut pt1 = Vec::with_capacity(MULDIV_ROW_LOG_BITS + log_rows);
        pt1.extend_from_slice(&r_col);
        pt1.extend_from_slice(&r_cyc);
        let mut pt2 = Vec::with_capacity(MULDIV_ROW_LOG_BITS + log_rows);
        for b in 0..MULDIV_ROW_LOG_BITS {
            pt2.push(if ((M_BIT_EN >> b) & 1) != 0 {
                Gf128::ONE
            } else {
                Gf128::ZERO
            });
        }
        pt2.extend_from_slice(&r_leaf_prime);
        let mut pt3 = Vec::with_capacity(MULDIV_ROW_LOG_BITS + log_rows);
        pt3.extend_from_slice(&r_col_bus);
        pt3.resize(MULDIV_ROW_LOG_BITS, Gf128::ZERO);
        pt3.extend_from_slice(&r_leaf_prime);

        let zk_claims = vec![
            ZkVerifyBitClaim {
                comp_id,
                point: pt1,
                value_lin: row_w_lin,
            },
            ZkVerifyBitClaim {
                comp_id,
                point: pt2,
                value_lin: en_lin,
            },
            ZkVerifyBitClaim {
                comp_id,
                point: pt3,
                value_lin: bus_col_lin,
            },
        ];
        return Ok((Gf128::ZERO, Vec::new(), Some((gp_root_lin, zk_claims))));
    }

    let (r_row_1, s1_final) = verify_sumcheck(
        &proof.s1_row_proof,
        Gf128::ZERO,
        MULDIV_S1_LOG_ROWS,
        3,
        transcript,
    )
    .ok_or(MulDivError::Verify("s1 row sumcheck failed"))?;
    let eq1_inv = eq_eval(&tau_row_1, &r_row_1)
        .inv()
        .ok_or(MulDivError::Verify("zero eq1"))?;
    let claim_1_cyc = s1_final * eq1_inv;

    let (r_row_2, s2_final) = verify_sumcheck(
        &proof.s2_row_proof,
        Gf128::ZERO,
        MULDIV_S2_LOG_ROWS,
        3,
        transcript,
    )
    .ok_or(MulDivError::Verify("s2 row sumcheck failed"))?;
    let eq2_inv = eq_eval(&tau_row_2, &r_row_2)
        .inv()
        .ok_or(MulDivError::Verify("zero eq2"))?;
    let claim_2_cyc = s2_final * eq2_inv;

    let gamma_sc = transcript.challenge_gf128();
    let comb_claim = claim_1_cyc + gamma_sc * claim_2_cyc;
    let (r_cyc, cyc_final) = verify_sumcheck(&proof.cyc_proof, comb_claim, log_rows, 3, transcript)
        .ok_or(MulDivError::Verify("cyc sumcheck failed"))?;
    let [va1, vb1, va2, vb2, vc_comb] = proof.cyc_evals;
    let expected_cyc = eq_eval(&tau_cyc, &r_cyc) * (va1 * vb1 + gamma_sc * (va2 * vb2) + vc_comb);
    if cyc_final != expected_cyc {
        return Err(MulDivError::Verify("cyc final mismatch"));
    }
    transcript.absorb_gf128_slice(b"md-cyc-evals", &proof.cyc_evals);

    let alpha_v = transcript.challenge_vec(5);
    let alpha: [Gf128; 5] = alpha_v.try_into().unwrap();
    let (m_comb, c_const) =
        eval_combined_muldiv_matrices(r1cs, &r_row_1, &r_row_2, &alpha, gamma_sc);
    let mut inner_claim = c_const;
    for i in 0..5 {
        inner_claim += alpha[i] * proof.cyc_evals[i];
    }
    let (r_col, inner_final) = verify_sumcheck(
        &proof.inner_col_proof,
        inner_claim,
        MULDIV_ROW_LOG_BITS,
        2,
        transcript,
    )
    .ok_or(MulDivError::Verify("inner col sumcheck failed"))?;
    if inner_final != mle_eval(&m_comb, &r_col) * proof.row_w_eval {
        return Err(MulDivError::Verify("inner col final mismatch"));
    }
    transcript.absorb_gf128(b"md-row-w", proof.row_w_eval);

    // Grand-Product + Leaf
    let (r_gp_leaf, v_gp_leaf) = verify_grand_product(log_rows, &proof.gp_proof, transcript)?;
    let r_leaf_prime = verify_bus_leaf(&r_gp_leaf, v_gp_leaf, &proof.leaf_proof, transcript)?;

    let w_col_bus = build_muldiv_bus_col_weights(r_bus_bit, beta_bus);
    let bus_claim = proof.leaf_proof.h_eval + gamma_bus + beta_bus[0].mul_u64(TAG_MULDIV);
    let (r_col_bus, bus_final) = verify_sumcheck(&proof.bus_col_proof, bus_claim, 8, 2, transcript)
        .ok_or(MulDivError::Verify("bus col sumcheck failed"))?;
    if bus_final != mle_eval(&w_col_bus, &r_col_bus) * proof.bus_col_eval {
        return Err(MulDivError::Verify("bus col final mismatch"));
    }
    transcript.absorb_gf128(b"md-bus-col", proof.bus_col_eval);

    let mut claims = Vec::with_capacity(3);
    let mut pt1 = Vec::with_capacity(MULDIV_ROW_LOG_BITS + log_rows);
    pt1.extend_from_slice(&r_col);
    pt1.extend_from_slice(&r_cyc);
    claims.push(BitClaim {
        comp_id,
        point: pt1,
        value: proof.row_w_eval,
    });
    let mut pt2 = Vec::with_capacity(MULDIV_ROW_LOG_BITS + log_rows);
    for b in 0..MULDIV_ROW_LOG_BITS {
        pt2.push(if ((M_BIT_EN >> b) & 1) != 0 {
            Gf128::ONE
        } else {
            Gf128::ZERO
        });
    }
    pt2.extend_from_slice(&r_leaf_prime);
    claims.push(BitClaim {
        comp_id,
        point: pt2,
        value: proof.leaf_proof.en_eval,
    });
    let mut pt3 = Vec::with_capacity(MULDIV_ROW_LOG_BITS + log_rows);
    pt3.extend_from_slice(&r_col_bus);
    pt3.resize(MULDIV_ROW_LOG_BITS, Gf128::ZERO);
    pt3.extend_from_slice(&r_leaf_prime);
    claims.push(BitClaim {
        comp_id,
        point: pt3,
        value: proof.bus_col_eval,
    });

    Ok((proof.gp_proof.root_prod, claims, None))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mosaic::{
        commit_mosaic, open_mosaic, verify_mosaic, warm_up_ring_switch, MosaicLayout,
    };

    #[test]
    fn muldiv_r1cs_all_13_ops_and_edge_cases() {
        let r1cs = build_muldiv_r1cs();
        let all_ops = [
            MulDivOp::Mul,
            MulDivOp::Mulh,
            MulDivOp::Mulhsu,
            MulDivOp::Mulhu,
            MulDivOp::Mulw,
            MulDivOp::Div,
            MulDivOp::Divu,
            MulDivOp::Rem,
            MulDivOp::Remu,
            MulDivOp::Divw,
            MulDivOp::Divuw,
            MulDivOp::Remw,
            MulDivOp::Remuw,
        ];
        let corner_pairs: &[(u64, u64)] = &[
            (0, 0),
            (7, 0),
            ((-7i64) as u64, 0),
            (0x8000_0000, 0),
            (0, 7),
            (7, 3),
            ((-100i64) as u64, 7),
            (100, (-7i64) as u64),
            ((-100i64) as u64, (-7i64) as u64),
            (i64::MIN as u64, u64::MAX), // signed 64b overflow MIN / -1!
            (i32::MIN as i64 as u64, u64::MAX), // signed 32b overflow MIN / -1!
            (0x8000_0000, 0xffff_ffff),  // 32b u32 edge
            (u64::MAX, u64::MAX),
            (0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3211),
        ];

        for &op in &all_ops {
            for &(a, b) in corner_pairs {
                let rd = op.eval(a, b);
                let w = build_muldiv_row_words(MulDivEvent { op, a, b, rd }, true);
                for (r, row) in r1cs.s1_rows.iter().enumerate() {
                    let (sa, sb, sc) = eval_muldiv_sparse_row(row, &w);
                    assert_eq!(
                        sa * sb,
                        sc,
                        "s1 failed for op={op:?} a={a:#x} b={b:#x} row={r}"
                    );
                }
                for (r, row) in r1cs.s2_rows.iter().enumerate() {
                    let (sa, sb, sc) = eval_muldiv_sparse_row(row, &w);
                    assert_eq!(
                        sa * sb,
                        sc,
                        "s2 failed for op={op:?} a={a:#x} b={b:#x} row={r}"
                    );
                }

                // Adversarial: flipping a bit in `rd` MUST break `s2`!
                let mut bad_w = w;
                bad_w[W_RD] ^= 1;
                let violated = r1cs.s2_rows.iter().any(|row| {
                    let (sa, sb, sc) = eval_muldiv_sparse_row(row, &bad_w);
                    sa * sb != sc
                });
                assert!(violated, "forged rd MUST violate s2 for {op:?}");
            }
        }
    }

    #[test]
    fn muldiv_end_to_end_prove_verify_and_tamper_with_mosaic() {
        warm_up_ring_switch();
        let events: Vec<MulDivEvent> = [
            (MulDivOp::Mul, 123456789u64, 987654321u64),
            (MulDivOp::Mulh, (-999_999i64) as u64, 123_456_789),
            (MulDivOp::Mulhsu, i64::MIN as u64, u64::MAX),
            (MulDivOp::Mulhu, u64::MAX, u64::MAX),
            (MulDivOp::Mulw, 0x8000_0001u64, 3),
            (MulDivOp::Div, i64::MIN as u64, u64::MAX),
            (MulDivOp::Divu, 0x1_0000_0000_0000u64, 0),
            (MulDivOp::Rem, (-100i64) as u64, 7),
            (MulDivOp::Remu, 0xdead_beef_cafe_babeu64, 97),
            (MulDivOp::Divw, i32::MIN as u32 as u64, u64::MAX),
            (MulDivOp::Divuw, 0x8000_0003u64, 2),
            (MulDivOp::Remw, 0xffff_ffff_8000_0000u64, 0),
            (MulDivOp::Remuw, 0x8000_0001u64, 0),
        ]
        .iter()
        .map(|&(op, a, b)| MulDivEvent {
            op,
            a,
            b,
            rd: op.eval(a, b),
        })
        .collect();

        let log_rows = 4; // 16 rows
        let layout = MosaicLayout::from_log_bits_zk(&[log_rows + MULDIV_ROW_LOG_BITS]).unwrap();
        let mut packed_g = vec![Gf128::ZERO; layout.packed_len()];
        let rows = pack_muldiv_component(
            &events,
            log_rows,
            &mut packed_g[layout.components[0].word_offset
                ..layout.components[0].word_offset + layout.components[0].word_len()],
        );
        let committed = commit_mosaic(layout.clone(), packed_g).unwrap();
        let commitment = committed.commitment().clone();

        let r1cs = build_muldiv_r1cs();
        let r_bus_bit: Vec<Gf128> = (0..6).map(|i| Gf128(50 + i * 9)).collect();
        let beta_bus = [Gf128(11), Gf128(22), Gf128(33), Gf128(44), Gf128(55)];
        let gamma_bus = Gf128(0xabc123);

        let mut pt = Transcript::new(b"md-e2e");
        let (md_proof, p_claims) = prove_muldiv(
            0, &rows, log_rows, &r_bus_bit, &beta_bus, gamma_bus, &r1cs, &mut pt,
        );
        let mproof = open_mosaic(committed, &p_claims, &mut pt).unwrap();

        let mut vt = Transcript::new(b"md-e2e");
        let (root_prod, v_claims) = verify_muldiv(
            0, &r_bus_bit, &beta_bus, gamma_bus, &r1cs, &md_proof, &mut vt,
        )
        .expect("honest MulDiv proof must verify");
        assert_eq!(p_claims, v_claims);
        assert_ne!(root_prod, Gf128::ONE);
        verify_mosaic(&layout, &commitment, &v_claims, &mproof, &mut vt)
            .expect("MosaicPCS verification of MulDiv claims must pass!");

        // Adversarial: tampering `bus_col_eval` must fail!
        let mut bad_md = md_proof.clone();
        bad_md.bus_col_eval += Gf128::ONE;
        let mut vt_bad = Transcript::new(b"md-e2e");
        let res = verify_muldiv(
            0,
            &r_bus_bit,
            &beta_bus,
            gamma_bus,
            &r1cs,
            &bad_md,
            &mut vt_bad,
        );
        assert!(res.is_err());
    }

    #[test]
    fn muldiv_zk_roundtrip_and_tamper() {
        use crate::mosaic::{commit_mosaic_zk, open_mosaic_zk_with_ctx, verify_mosaic_zk_with_ctx};
        use crate::rng::ZkRng;

        warm_up_ring_switch();
        let mut rng = ZkRng::from_seed([0x55u8; 32]);
        let events: Vec<MulDivEvent> = [
            (MulDivOp::Mul, 123456789u64, 987654321u64),
            (MulDivOp::Div, i64::MIN as u64, u64::MAX),
            (MulDivOp::Remu, 0xdead_beef_cafe_babeu64, 97),
            (MulDivOp::Mulhu, u64::MAX, u64::MAX),
        ]
        .iter()
        .map(|&(op, a, b)| MulDivEvent {
            op,
            a,
            b,
            rd: op.eval(a, b),
        })
        .collect();

        let log_rows = 4;
        let layout = MosaicLayout::from_log_bits_zk(&[log_rows + MULDIV_ROW_LOG_BITS]).unwrap();
        let mut packed_g = vec![Gf128::ZERO; layout.packed_len()];
        let rows = pack_muldiv_component(
            &events,
            log_rows,
            &mut packed_g[layout.components[0].word_offset
                ..layout.components[0].word_len() + layout.components[0].word_offset],
        );
        let committed = commit_mosaic_zk(layout.clone(), packed_g, &mut rng).unwrap();
        let commitment = committed.commitment().clone();

        let r1cs = build_muldiv_r1cs();
        let r_bus_bit: Vec<Gf128> = (0..6).map(|i| Gf128(50 + i * 9)).collect();
        let beta_bus = [Gf128(11), Gf128(22), Gf128(33), Gf128(44), Gf128(55)];
        let gamma_bus = Gf128(0xabc123);

        let mut ctx = ZkProverCtx::new(2048, 32, &mut rng);
        let cm_zk = ctx.commitment();
        let log_m = ctx.log_m();
        let num_rand = ctx.num_rand_slots;
        let num_prod = ctx.num_prods;

        let mut pt = Transcript::new(b"md-zk");
        pt.absorb_hash(b"zk-aux-cm", &cm_zk);
        let (md_proof, _, md_zk) = prove_muldiv_inner(
            0,
            &rows,
            log_rows,
            &r_bus_bit,
            &beta_bus,
            gamma_bus,
            &r1cs,
            Some(&mut ctx),
            &mut pt,
        );
        let (_root_zv, bit_claims) = md_zk.unwrap();
        let mosaic_proof =
            open_mosaic_zk_with_ctx(committed, &bit_claims, &mut ctx, &mut rng, &mut pt)
                .expect("open_mosaic_zk_with_ctx must succeed");
        let (sc_masked_inits, zk_products, aux_proof) = ctx.finish(&mut rng, &mut pt);

        let run_verify = |flip_w: bool| -> Result<(), String> {
            let mut vt = Transcript::new(b"md-zk");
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
            let mut bad_md = md_proof.clone();
            if flip_w {
                bad_md.row_w_eval += Gf128::ONE;
            }
            let (_, _, v_zk) = verify_muldiv_inner(
                0,
                &r_bus_bit,
                &beta_bus,
                gamma_bus,
                &r1cs,
                &bad_md,
                Some(&mut vctx),
                &mut vt,
            )
            .map_err(|e| e.to_string())?;
            let (_, v_claims) = v_zk.unwrap();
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

        run_verify(false).expect("ZK MulDiv + Mosaic must verify");
        assert!(run_verify(true).is_err(), "tampered row_w_eval must fail");
    }
}
