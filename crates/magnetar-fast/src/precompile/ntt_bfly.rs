//! Native 8-lane fused 28-bit Solinas NTT Butterfly precompile (`SYS_NTT_BFLY8 = 0x0106`).
//!
//! For `limb in {0, 1}` selecting:
//! - `limb = 0`: `Q0 = 2^28 - 2^16 + 1 = 268_369_921` (`D0 = 2^28 - Q0 = 0x0_FFFF`)
//! - `limb = 1`: `Q1 = 2^28 - 2^16 - 2^13 + 1 = 268_361_729` (`D1 = 2^28 - Q1 = 0x1_1FFF`)
//!
//! Given 8 lanes of `(u[i], b[i], zeta[i])` with `u[i] < Q_limb` and `b[i], zeta[i] < 2^28`:
//! - `v[i]     = (b[i] * zeta[i]) mod Q_limb`
//! - `u_out[i] = (u[i] + v[i]) mod Q_limb`
//! - `v_out[i] = (u[i] - v[i]) mod Q_limb`
//!
//! All 8 full modular NTT butterflies (multiply + Solinas quotient-remainder reduction +
//! modular add + modular subtract + exact range checks) fit in ONE `2^15`-bit (`32,768`-bit)
//! coprocessor row! This eliminates RV64I Solinas shift-add loops and cuts RLWE NTT cycles by ~10x.
//!
//! Layout (`w[0..512]`):
//! - `w[0]`: `W_COPROC_CTRL` (`bit 0 = en`)
//! - `w[1]`: `W_COPROC_CID` (`call_id`)
//! - `w[2..6]`:   `u[0..8]` packed 2 x `u32` per `u64` (4 in beats from `a1`)
//! - `w[6..10]`:  `b[0..8]` packed 2 x `u32` per `u64` (4 in beats from `a2`)
//! - `w[10..14]`: `zeta[0..8]` packed 2 x `u32` per `u64` (4 in beats from `a3[0..4]`)
//! - `w[14]`:     `limb` (`0` or `1`, 1 in beat from `a3[4]`) -> 13 total in beats (`in_log_beats = 4`)
//! - `w[15..19]`: `u_out[0..8]` packed 2 x `u32` per `u64` (4 out beats to `a0[0..4]`)
//! - `w[19..23]`: `v_out[0..8]` packed 2 x `u32` per `u64` (4 out beats to `a0[4..8]`) -> 8 total out beats

use crate::bus::TAG_NTT_BFLY8;
use crate::field::Gf128;
use crate::precompile::{
    CoprocSpec, PrecompileKind, BIT_COPROC_EN, W_COPROC_CID, W_COPROC_CTRL,
};
use crate::rv64i::SparseRow;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

pub const NTT_BFLY8_ROW_LOG_BITS: usize = 15; // 32,768 bits = 512 x u64
pub const NTT_BFLY8_ROW_WORDS: usize = 512;
pub const NTT_BFLY8_LANES: usize = 8;

pub const Q0: u64 = 268_369_921; // 2^28 - 2^16 + 1
pub const Q1: u64 = 268_361_729; // 2^28 - 2^16 - 2^13 + 1

const W_U_BASE: usize = 2; // w[2..6]
const W_B_BASE: usize = 6; // w[6..10]
const W_Z_BASE: usize = 10; // w[10..14]
const W_LIMB: usize = 14; // w[14]
const W_UOUT_BASE: usize = 15; // w[15..19]
const W_VOUT_BASE: usize = 19; // w[19..23]
const INTERNAL_START_BIT: usize = 23 * 64; // 1472

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NttBfly8Event {
    pub call_id: u64,
    pub u_words: [u64; 4],
    pub b_words: [u64; 4],
    pub z_words: [u64; 4],
    pub limb: u64,
    pub u_out_words: [u64; 4],
    pub v_out_words: [u64; 4],
}

#[inline(always)]
fn unpack_lane(words: &[u64; 4], lane: usize) -> u64 {
    ((words[lane >> 1] >> ((lane & 1) * 32)) & 0xffff_ffff) as u64
}

#[inline(always)]
fn pack_lanes(vals: &[u64; 8]) -> [u64; 4] {
    let mut out = [0u64; 4];
    for k in 0..4 {
        out[k] = (vals[2 * k] & 0xffff_ffff) | ((vals[2 * k + 1] & 0xffff_ffff) << 32);
    }
    out
}

impl NttBfly8Event {
    /// Evaluate 8 lanes of Solinas NTT butterfly, returning `None` if `limb > 1`,
    /// any `u[i] >= Q_m`, or any `b[i], zeta[i] >= 2^28` (or upper bits `[28..32)` set).
    #[inline]
    pub fn try_eval(
        call_id: u64,
        u_words: [u64; 4],
        b_words: [u64; 4],
        z_words: [u64; 4],
        limb: u64,
    ) -> Option<Self> {
        if limb > 1 {
            return None;
        }
        let q = if limb == 0 { Q0 } else { Q1 };
        let mut u_out = [0u64; 8];
        let mut v_out = [0u64; 8];
        for lane in 0..8 {
            let u = unpack_lane(&u_words, lane);
            let b = unpack_lane(&b_words, lane);
            let z = unpack_lane(&z_words, lane);
            if u >= q || b >= (1u64 << 28) || z >= (1u64 << 28) {
                return None;
            }
            let v = (b * z) % q;
            let s = u + v;
            u_out[lane] = if s >= q { s - q } else { s };
            v_out[lane] = if u >= v { u - v } else { u + q - v };
        }
        Some(Self {
            call_id,
            u_words,
            b_words,
            z_words,
            limb,
            u_out_words: pack_lanes(&u_out),
            v_out_words: pack_lanes(&v_out),
        })
    }

    #[inline]
    pub fn eval(
        call_id: u64,
        u_words: [u64; 4],
        b_words: [u64; 4],
        z_words: [u64; 4],
        limb: u64,
    ) -> Self {
        Self::try_eval(call_id, u_words, b_words, z_words, limb)
            .expect("NttBfly8Event::eval: operand or limb out of valid 28-bit range")
    }

    #[inline]
    pub fn try_from_dma_words(call_id: u64, dma_in: &[u64]) -> Option<Self> {
        let u_words: [u64; 4] = dma_in[0..4].try_into().unwrap();
        let b_words: [u64; 4] = dma_in[4..8].try_into().unwrap();
        let z_words: [u64; 4] = dma_in[8..12].try_into().unwrap();
        let limb = dma_in[12];
        Self::try_eval(call_id, u_words, b_words, z_words, limb)
    }

    #[inline]
    pub fn from_dma_words(call_id: u64, dma_in: &[u64]) -> Self {
        Self::try_from_dma_words(call_id, dma_in)
            .expect("NttBfly8Event::from_dma_words: operand or limb out of valid 28-bit range")
    }
}

#[inline(always)]
fn set_bit(row: &mut [u64], bit: usize, val: u64) {
    if (val & 1) != 0 {
        row[bit >> 6] |= 1u64 << (bit & 63);
    }
}

#[inline(always)]
fn get_bit(row: &[u64], bit: usize) -> u64 {
    (row[bit >> 6] >> (bit & 63)) & 1
}

/// A linear bit expression over F_2 (0, 1, or 2 witness column indices XORed together).
#[derive(Clone, Copy, Debug)]
enum BitRef {
    Zero,
    Col(u16),
    Xor2(u16, u16),
}

impl BitRef {
    #[inline]
    fn push_to(self, dst: &mut Vec<(u16, Gf128)>, coeff: Gf128) {
        match self {
            BitRef::Zero => {}
            BitRef::Col(c) => dst.push((c, coeff)),
            BitRef::Xor2(a, b) => {
                dst.push((a, coeff));
                dst.push((b, coeff));
            }
        }
    }

    #[inline]
    fn eval(self, row: &[u64]) -> u64 {
        match self {
            BitRef::Zero => 0,
            BitRef::Col(c) => get_bit(row, c as usize),
            BitRef::Xor2(a, b) => get_bit(row, a as usize) ^ get_bit(row, b as usize),
        }
    }
}

/// D_m = 2^28 - Q_m = 0x0_FFFF (m=0) or 0x1_1FFF (m=1).
/// Every bit of `g * D_m` (for a 1-bit gate `g` and `gm = g & m`) is a single `BitRef`!
/// - bits 0..13:  `g`
/// - bits 13..16: `g ^ gm` (1 when m=0, 0 when m=1)
/// - bit  16:     `gm`     (0 when m=0, 1 when m=1)
/// - bits 17..28: `0`
fn dm_gated_bits(g: u16, gm: u16) -> [BitRef; 17] {
    core::array::from_fn(|bit| {
        if bit < 13 {
            BitRef::Col(g)
        } else if bit < 16 {
            BitRef::Xor2(g, gm)
        } else {
            BitRef::Col(gm)
        }
    })
}

/// Mode for unified spec/witness topology builder: guarantees bit-for-bit identical column layout.
struct BflyBuilder<'a> {
    next_bit: usize,
    s1: Option<Vec<SparseRow>>,
    s2: Option<Vec<SparseRow>>,
    row: Option<&'a mut [u64]>,
    col_const_one: u16,
    col_en: u16,
    col_m: u16,
}

impl<'a> BflyBuilder<'a> {
    fn new_spec() -> Self {
        Self {
            next_bit: INTERNAL_START_BIT,
            s1: Some(Vec::with_capacity(18_000)),
            s2: Some(Vec::with_capacity(512)),
            row: None,
            col_const_one: (1usize << NTT_BFLY8_ROW_LOG_BITS) as u16,
            col_en: (W_COPROC_CTRL * 64 + BIT_COPROC_EN) as u16,
            col_m: (W_LIMB * 64) as u16,
        }
    }

    fn new_witness(row: &'a mut [u64]) -> Self {
        Self {
            next_bit: INTERNAL_START_BIT,
            s1: None,
            s2: None,
            row: Some(row),
            col_const_one: (1usize << NTT_BFLY8_ROW_LOG_BITS) as u16,
            col_en: (W_COPROC_CTRL * 64 + BIT_COPROC_EN) as u16,
            col_m: (W_LIMB * 64) as u16,
        }
    }

    #[inline]
    fn alloc(&mut self, n: usize) -> usize {
        let off = self.next_bit;
        self.next_bit += n;
        debug_assert!(self.next_bit <= (1usize << NTT_BFLY8_ROW_LOG_BITS));
        off
    }

    /// Emit `a * b = out` (allocates 1 bit `out`, emits 1 `s1` row).
    #[inline]
    fn emit_and(&mut self, a: u16, b: u16) -> u16 {
        let out = self.alloc(1) as u16;
        if let Some(ref mut s1) = self.s1 {
            s1.push(SparseRow {
                a: vec![(a, Gf128::ONE)],
                b: vec![(b, Gf128::ONE)],
                c: vec![(out, Gf128::ONE)],
            });
        }
        if let Some(ref mut row) = self.row {
            let v = get_bit(row, a as usize) & get_bit(row, b as usize);
            set_bit(row, out as usize, v);
        }
        out
    }

    /// Emit `x + (y << shift) = out` with ripple carries over `BitRef` operands.
    ///
    /// - If `out_fixed` is `None`: allocates sum bits and returns `W_out = max(x.len(), shift + y.len()) + 1`,
    ///   reusing `x[0..shift]` directly and final carry as MSB.
    /// - If `out_fixed` is `Some((target, check_zero_cout))`: verifies `x + (y << shift) == target`
    ///   across `0..target.len()`; if `check_zero_cout` is true, also constrains top carry-out == 0!
    fn emit_add_shifted(
        &mut self,
        x: &[BitRef],
        y: &[BitRef],
        shift: usize,
        out_fixed: Option<(&[BitRef], bool)>,
    ) -> Vec<BitRef> {
        let one = Gf128::ONE;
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

        let out_cols: Vec<BitRef> = match out_fixed {
            Some((target, _)) => target.to_vec(),
            None => {
                let sum_off = self.alloc(active_len);
                let mut v = Vec::with_capacity(max_w + 1);
                for i in 0..shift {
                    v.push(x[i]);
                }
                for k in 0..active_len {
                    v.push(BitRef::Col((sum_off + k) as u16));
                }
                v.push(BitRef::Col((car_off + num_carries - 1) as u16));
                v
            }
        };

        if let Some(ref mut s1) = self.s1 {
            for k in 0..num_carries {
                let bit = shift + k;
                let xb = x.get(bit).copied().unwrap_or(BitRef::Zero);
                let yb = y.get(k).copied().unwrap_or(BitRef::Zero);
                let cout = (car_off + k) as u16;
                if k == 0 {
                    let mut a_t = Vec::with_capacity(2);
                    let mut b_t = Vec::with_capacity(2);
                    xb.push_to(&mut a_t, one);
                    yb.push_to(&mut b_t, one);
                    s1.push(SparseRow {
                        a: a_t,
                        b: b_t,
                        c: vec![(cout, one)],
                    });
                } else {
                    let cin = (car_off + k - 1) as u16;
                    let mut a_t = Vec::with_capacity(3);
                    let mut b_t = Vec::with_capacity(3);
                    xb.push_to(&mut a_t, one);
                    a_t.push((cin, one));
                    yb.push_to(&mut b_t, one);
                    b_t.push((cin, one));
                    s1.push(SparseRow {
                        a: a_t,
                        b: b_t,
                        c: vec![(cout, one), (cin, one)],
                    });
                }
            }
        }

        if let Some(ref mut s2) = self.s2 {
            let start_check = if out_fixed.is_some() { 0 } else { shift };
            let mut b_terms = Vec::with_capacity((active_hi - start_check + 1) * 5);
            for bit in start_check..active_hi {
                let coeff = Gf128(1u128 << (bit - start_check));
                out_cols[bit].push_to(&mut b_terms, coeff);
                let xb = x.get(bit).copied().unwrap_or(BitRef::Zero);
                xb.push_to(&mut b_terms, coeff);
                if bit >= shift {
                    let k = bit - shift;
                    let yb = y.get(k).copied().unwrap_or(BitRef::Zero);
                    yb.push_to(&mut b_terms, coeff);
                    if k > 0 {
                        b_terms.push(((car_off + k - 1) as u16, coeff));
                    }
                }
            }
            if check_zero_cout {
                let top_car = (car_off + num_carries - 1) as u16;
                let coeff = Gf128(1u128 << (active_hi - start_check));
                b_terms.push((top_car, coeff));
            }
            s2.push(SparseRow {
                a: vec![(self.col_const_one, one)],
                b: b_terms,
                c: Vec::new(),
            });
        }

        if let Some(ref mut row) = self.row {
            let mut cin = 0u64;
            for k in 0..active_len {
                let bit = shift + k;
                let xv = x.get(bit).map_or(0, |r| r.eval(row));
                let yv = y.get(k).map_or(0, |r| r.eval(row));
                let sum = xv ^ yv ^ cin;
                let cout = (xv & yv) | (xv & cin) | (yv & cin);
                if out_fixed.is_none() {
                    if let BitRef::Col(c) = out_cols[bit] {
                        set_bit(row, c as usize, sum);
                    }
                }
                if k < num_carries {
                    set_bit(row, car_off + k, cout);
                }
                cin = cout;
            }
        }

        out_cols
    }

    /// Enforce 28-bit `val < Q_m` by proving `carry_out_27(val + D_m) == 0` (28 carries, 0 sums!).
    fn emit_lt_q(&mut self, val: &[BitRef; 28], dm: &[BitRef; 17], lt_zero_b_terms: &mut Vec<(u16, Gf128)>, slot_bit: usize) {
        let one = Gf128::ONE;
        // Since dm[17..28] == 0:
        //   k = 0: car[0] = val[0] & dm[0]
        //   1 <= k < 17: (val[k] ^ car[k-1]) * (dm[k] ^ car[k-1]) = car[k] ^ car[k-1]
        //   17 <= k < 28: val[k] * car[k-1] = car[k]   (since dm[k] == 0!)
        // Final condition: car[27] == 0 (packed into shared s2 row!).
        let car_off = self.alloc(28);
        if let Some(ref mut s1) = self.s1 {
            for k in 0..28 {
                let cout = (car_off + k) as u16;
                if k == 0 {
                    let mut a_t = Vec::with_capacity(1);
                    let mut b_t = Vec::with_capacity(2);
                    val[0].push_to(&mut a_t, one);
                    dm[0].push_to(&mut b_t, one);
                    s1.push(SparseRow {
                        a: a_t,
                        b: b_t,
                        c: vec![(cout, one)],
                    });
                } else if k < 17 {
                    let cin = (car_off + k - 1) as u16;
                    let mut a_t = Vec::with_capacity(2);
                    let mut b_t = Vec::with_capacity(3);
                    val[k].push_to(&mut a_t, one);
                    a_t.push((cin, one));
                    dm[k].push_to(&mut b_t, one);
                    b_t.push((cin, one));
                    s1.push(SparseRow {
                        a: a_t,
                        b: b_t,
                        c: vec![(cout, one), (cin, one)],
                    });
                } else {
                    let cin = (car_off + k - 1) as u16;
                    let mut a_t = Vec::with_capacity(1);
                    val[k].push_to(&mut a_t, one);
                    s1.push(SparseRow {
                        a: a_t,
                        b: vec![(cin, one)],
                        c: vec![(cout, one)],
                    });
                }
            }
        }
        lt_zero_b_terms.push(((car_off + 27) as u16, Gf128(1u128 << slot_bit)));

        if let Some(ref mut row) = self.row {
            let mut cin = 0u64;
            for k in 0..28 {
                let xv = val[k].eval(row);
                let yv = if k < 17 { dm[k].eval(row) } else { 0 };
                let cout = (xv & yv) | (xv & cin) | (yv & cin);
                set_bit(row, car_off + k, cout);
                cin = cout;
            }
        }
    }

    fn emit_lane(&mut self, lane: usize, dm_en: &[BitRef; 17], lt_zero_b_terms: &mut Vec<(u16, Gf128)>) {
        let u_base = (W_U_BASE + (lane >> 1)) * 64 + (lane & 1) * 32;
        let b_base = (W_B_BASE + (lane >> 1)) * 64 + (lane & 1) * 32;
        let z_base = (W_Z_BASE + (lane >> 1)) * 64 + (lane & 1) * 32;
        let uo_base = (W_UOUT_BASE + (lane >> 1)) * 64 + (lane & 1) * 32;
        let vo_base = (W_VOUT_BASE + (lane >> 1)) * 64 + (lane & 1) * 32;

        let u_bits: [BitRef; 28] = core::array::from_fn(|i| BitRef::Col((u_base + i) as u16));
        let uo_bits: [BitRef; 28] = core::array::from_fn(|i| BitRef::Col((uo_base + i) as u16));
        let vo_bits: [BitRef; 28] = core::array::from_fn(|i| BitRef::Col((vo_base + i) as u16));

        // 1. 28 x 28 -> 56-bit product `prod = b * zeta`
        let mut pp: Vec<Vec<BitRef>> = Vec::with_capacity(28);
        for k in 0..28 {
            let zk = (z_base + k) as u16;
            let mut row_cols = Vec::with_capacity(28);
            for j in 0..28 {
                let col = self.emit_and((b_base + j) as u16, zk);
                row_cols.push(BitRef::Col(col));
            }
            pp.push(row_cols);
        }
        // Binary adder tree over 28 rows:
        // Level 0: 14 pairs (shift 1)
        let mut l0 = Vec::with_capacity(14);
        for t in 0..14 {
            l0.push(self.emit_add_shifted(&pp[2 * t], &pp[2 * t + 1], 1, None));
        }
        // Level 1: 7 pairs (shift 2)
        let mut l1 = Vec::with_capacity(7);
        for t in 0..7 {
            l1.push(self.emit_add_shifted(&l0[2 * t], &l0[2 * t + 1], 2, None));
        }
        // Level 2: 3 pairs (shift 4) + l1[6] passthrough
        let mut l2 = Vec::with_capacity(4);
        for t in 0..3 {
            l2.push(self.emit_add_shifted(&l1[2 * t], &l1[2 * t + 1], 4, None));
        }
        l2.push(l1[6].clone());
        // Level 3: 2 pairs (shift 8)
        let l3_0 = self.emit_add_shifted(&l2[0], &l2[1], 8, None);
        let l3_1 = self.emit_add_shifted(&l2[2], &l2[3], 8, None);
        // Level 4: final 56-bit product `prod = l3_0 + (l3_1 << 16)`
        let prod_off = self.alloc(56);
        let prod_bits: Vec<BitRef> = (0..56).map(|i| BitRef::Col((prod_off + i) as u16)).collect();
        if let Some(ref mut row) = self.row {
            let mut b_val = 0u64;
            let mut z_val = 0u64;
            for i in 0..28 {
                b_val |= get_bit(row, b_base + i) << i;
                z_val |= get_bit(row, z_base + i) << i;
            }
            let p_val = b_val * z_val;
            for i in 0..56 {
                set_bit(row, prod_off + i, (p_val >> i) & 1);
            }
        }
        self.emit_add_shifted(&l3_0, &l3_1, 16, Some((&prod_bits, true)));

        // 2. Solinas quotient-remainder reduction:
        //    `prod + (quo << 16) + (mq << 13) == (quo << 28) + quo + v` (57-bit exact!)
        //    with 29-bit `quo` (handles ANY 28-bit b, zeta) and 28-bit `v < Q_m`.
        let quo_off = self.alloc(29);
        let v_off = self.alloc(28);
        if let Some(ref mut row) = self.row {
            let en = get_bit(row, self.col_en as usize);
            if en != 0 {
                let m = get_bit(row, self.col_m as usize);
                let q = if m == 0 { Q0 } else { Q1 };
                let mut b_val = 0u64;
                let mut z_val = 0u64;
                for i in 0..28 {
                    b_val |= get_bit(row, b_base + i) << i;
                    z_val |= get_bit(row, z_base + i) << i;
                }
                let p_val = b_val * z_val;
                let quo_val = p_val / q;
                let v_val = p_val % q;
                for i in 0..29 {
                    set_bit(row, quo_off + i, (quo_val >> i) & 1);
                }
                for i in 0..28 {
                    set_bit(row, v_off + i, (v_val >> i) & 1);
                }
            }
        }
        let quo_bits: Vec<BitRef> = (0..29).map(|i| BitRef::Col((quo_off + i) as u16)).collect();
        let v_bits: [BitRef; 28] = core::array::from_fn(|i| BitRef::Col((v_off + i) as u16));
        let mut mq_bits = Vec::with_capacity(29);
        for i in 0..29 {
            let c = self.emit_and(self.col_m, (quo_off + i) as u16);
            mq_bits.push(BitRef::Col(c));
        }

        // RHS = (quo << 28) + quo + v (58-bit; exact sum <= 2^57 - 1)
        let qv = self.emit_add_shifted(&quo_bits, &v_bits, 0, None); // 30 bits
        let rhs = self.emit_add_shifted(&qv, &quo_bits, 28, None); // 58 bits
        // LHS = prod + (quo << 16) + (mq << 13) == rhs!
        let lhs1 = self.emit_add_shifted(&prod_bits, &quo_bits, 16, None); // 57 bits
        self.emit_add_shifted(&lhs1, &mq_bits, 13, Some((&rhs, true)));

        // Range checks: `u < Q_m`, `v < Q_m`, `u_out < Q_m`, `v_out < Q_m`
        self.emit_lt_q(&u_bits, dm_en, lt_zero_b_terms, lane * 4);
        self.emit_lt_q(&v_bits, dm_en, lt_zero_b_terms, lane * 4 + 1);
        self.emit_lt_q(&uo_bits, dm_en, lt_zero_b_terms, lane * 4 + 2);
        self.emit_lt_q(&vo_bits, dm_en, lt_zero_b_terms, lane * 4 + 3);

        // 3. Butterfly add: `u + v + c_add * D_m == u_out + (c_add << 28)` (29-bit exact)
        let c_add = self.alloc(1) as u16;
        let c_sub = self.alloc(1) as u16;
        if let Some(ref mut row) = self.row {
            let en = get_bit(row, self.col_en as usize);
            if en != 0 {
                let m = get_bit(row, self.col_m as usize);
                let q = if m == 0 { Q0 } else { Q1 };
                let mut u_val = 0u64;
                let mut v_val = 0u64;
                for i in 0..28 {
                    u_val |= get_bit(row, u_base + i) << i;
                    v_val |= get_bit(row, v_off + i) << i;
                }
                set_bit(row, c_add as usize, u64::from(u_val + v_val >= q));
                set_bit(row, c_sub as usize, u64::from(u_val < v_val));
            }
        }
        let cam = self.emit_and(c_add, self.col_m);
        let dm_add = dm_gated_bits(c_add, cam);
        let uv_sum = self.emit_add_shifted(&u_bits, &v_bits, 0, None); // 29 bits
        let mut uo_rhs = Vec::with_capacity(29);
        uo_rhs.extend_from_slice(&uo_bits);
        uo_rhs.push(BitRef::Col(c_add));
        self.emit_add_shifted(&uv_sum, &dm_add, 0, Some((&uo_rhs, true)));

        // 4. Butterfly sub: `v_out + v + c_sub * D_m == u + (c_sub << 28)` (29-bit exact)
        let csm = self.emit_and(c_sub, self.col_m);
        let dm_sub = dm_gated_bits(c_sub, csm);
        let vov_sum = self.emit_add_shifted(&vo_bits, &v_bits, 0, None); // 29 bits
        let mut vo_rhs = Vec::with_capacity(29);
        vo_rhs.extend_from_slice(&u_bits);
        vo_rhs.push(BitRef::Col(c_sub));
        self.emit_add_shifted(&vov_sum, &dm_sub, 0, Some((&vo_rhs, true)));
    }
}

/// Cached static `CoprocSpec` for `SYS_NTT_BFLY8`.
pub fn ntt_bfly8_coproc_spec_cached() -> &'static CoprocSpec {
    static CACHE: std::sync::OnceLock<CoprocSpec> = std::sync::OnceLock::new();
    CACHE.get_or_init(ntt_bfly8_coproc_spec)
}

/// Build the static `CoprocSpec` for `SYS_NTT_BFLY8`.
pub fn ntt_bfly8_coproc_spec() -> CoprocSpec {
    let mut b = BflyBuilder::new_spec();
    let one = Gf128::ONE;
    let col_en = b.col_en;
    let col_m = b.col_m;
    let col_c1 = b.col_const_one;

    // `em = en & m` (enforces `D_m == 0` on inactive rows where `en == 0`!)
    let em = b.emit_and(col_en, col_m);
    let dm_en = dm_gated_bits(col_en, em);

    let mut lt_zero_b_terms: Vec<(u16, Gf128)> = Vec::with_capacity(32);
    for lane in 0..NTT_BFLY8_LANES {
        b.emit_lane(lane, &dm_en, &mut lt_zero_b_terms);
    }
    debug_assert!(
        b.next_bit <= (1usize << NTT_BFLY8_ROW_LOG_BITS),
        "ntt_bfly8 exceeded 2^15 bits: {}",
        b.next_bit
    );

    let s2 = b.s2.as_mut().unwrap();
    // 1. Single s2 row enforcing ALL 32 range checks (`car[27] == 0`) simultaneously!
    s2.push(SparseRow {
        a: vec![(col_c1, one)],
        b: lt_zero_b_terms,
        c: Vec::new(),
    });

    // 2. Upper-4-bit zero guards on all 5 packed u32 arrays (u, b, z, u_out, v_out) +
    //    bits 1..64 of `limb` word == 0! (Total: 40 * 4 + 63 = 223 bits -> 2 s2 rows!)
    let mut hi_terms_0 = Vec::with_capacity(128);
    let mut hi_terms_1 = Vec::with_capacity(128);
    let mut idx = 0usize;
    for w in [
        W_U_BASE,
        W_U_BASE + 1,
        W_U_BASE + 2,
        W_U_BASE + 3,
        W_B_BASE,
        W_B_BASE + 1,
        W_B_BASE + 2,
        W_B_BASE + 3,
        W_Z_BASE,
        W_Z_BASE + 1,
        W_Z_BASE + 2,
        W_Z_BASE + 3,
        W_UOUT_BASE,
        W_UOUT_BASE + 1,
        W_UOUT_BASE + 2,
        W_UOUT_BASE + 3,
        W_VOUT_BASE,
        W_VOUT_BASE + 1,
        W_VOUT_BASE + 2,
        W_VOUT_BASE + 3,
    ] {
        for half in 0..2 {
            for bit in 28..32 {
                let c = (w * 64 + half * 32 + bit) as u16;
                if idx < 128 {
                    hi_terms_0.push((c, Gf128(1u128 << idx)));
                } else {
                    hi_terms_1.push((c, Gf128(1u128 << (idx - 128))));
                }
                idx += 1;
            }
        }
    }
    for bit in 1..64 {
        let c = (W_LIMB * 64 + bit) as u16;
        hi_terms_1.push((c, Gf128(1u128 << (idx - 128))));
        idx += 1;
    }
    debug_assert!(idx <= 256);
    s2.push(SparseRow {
        a: vec![(col_c1, one)],
        b: hi_terms_0,
        c: Vec::new(),
    });
    s2.push(SparseRow {
        a: vec![(col_c1, one)],
        b: hi_terms_1,
        c: Vec::new(),
    });

    // 3. Inactive-row guards: `(1 + en) * io_word == 0` for all 21 I/O words (`w[2..23]`) in 11 s2 rows!
    let inactive = vec![(col_c1, one), (col_en, one)];
    let mut w = W_U_BASE;
    while w < W_VOUT_BASE + 4 {
        let mut terms = Vec::with_capacity(128);
        for bit in 0..64 {
            terms.push(((w * 64 + bit) as u16, Gf128(1u128 << bit)));
        }
        if w + 1 < W_VOUT_BASE + 4 {
            for bit in 0..64 {
                terms.push((((w + 1) * 64 + bit) as u16, Gf128(1u128 << (64 + bit))));
            }
        }
        s2.push(SparseRow {
            a: inactive.clone(),
            b: terms,
            c: Vec::new(),
        });
        w += 2;
    }

    let s1_rows = b.s1.unwrap();
    let s2_rows = b.s2.unwrap();
    let s1_log_rows = s1_rows.len().next_power_of_two().trailing_zeros() as usize;
    let s2_log_rows = s2_rows.len().next_power_of_two().trailing_zeros() as usize;

    // 13 input beats (`w[2..15]`) padded to 2^4 = 16; 8 output beats (`w[15..23]`) exact 2^3 = 8!
    let mut in_beat_valid = vec![0u8; 16];
    let mut in_beat_word_cols = vec![None; 16];
    for i in 0..13 {
        in_beat_valid[i] = 1;
        in_beat_word_cols[i] = Some(W_U_BASE + i);
    }

    CoprocSpec {
        kind: PrecompileKind::NttBfly8,
        tag: TAG_NTT_BFLY8,
        row_log_bits: NTT_BFLY8_ROW_LOG_BITS,
        bus_col_log_bits: NTT_BFLY8_ROW_LOG_BITS,
        s1_log_rows,
        s2_log_rows,
        s1_rows,
        s2_rows,
        s1_wide: Vec::new(),
        s2_wide: Vec::new(),
        in_log_beats: 4,
        in_beat_valid,
        in_beat_word_cols,
        out_log_beats: 3,
        out_beat_valid: vec![1; 8],
        out_beat_word_cols: (W_UOUT_BASE..W_VOUT_BASE + 4).map(Some).collect(),
        flat_s1: std::sync::Arc::new(std::sync::OnceLock::new()),
        flat_s2: std::sync::Arc::new(std::sync::OnceLock::new()),
    }
}

/// Pack `events` into a power-of-two `flat_rows` buffer (`2^log_rows * 512` `u64` words).
pub fn pack_ntt_bfly8_rows(events: &[NttBfly8Event], log_rows: usize) -> Vec<u64> {
    let t_m = 1usize << log_rows;
    assert!(events.len() <= t_m);
    let mut flat = vec![0u64; t_m * NTT_BFLY8_ROW_WORDS];
    flat.par_chunks_exact_mut(NTT_BFLY8_ROW_WORDS)
        .enumerate()
        .for_each(|(i, row)| {
            if let Some(ev) = events.get(i) {
                row[W_COPROC_CTRL] = 1u64 << BIT_COPROC_EN;
                row[W_COPROC_CID] = ev.call_id;
                row[W_U_BASE..W_B_BASE].copy_from_slice(&ev.u_words);
                row[W_B_BASE..W_Z_BASE].copy_from_slice(&ev.b_words);
                row[W_Z_BASE..W_LIMB].copy_from_slice(&ev.z_words);
                row[W_LIMB] = ev.limb & 1;
                row[W_UOUT_BASE..W_VOUT_BASE].copy_from_slice(&ev.u_out_words);
                row[W_VOUT_BASE..W_VOUT_BASE + 4].copy_from_slice(&ev.v_out_words);

                let mut b = BflyBuilder::new_witness(row);
                let em = b.emit_and(b.col_en, b.col_m);
                let dm_en = dm_gated_bits(b.col_en, em);
                let mut dummy = Vec::new();
                for lane in 0..NTT_BFLY8_LANES {
                    b.emit_lane(lane, &dm_en, &mut dummy);
                }
            }
        });
    flat
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mosaic::{commit_mosaic, open_mosaic, verify_mosaic, MosaicLayout};
    use crate::precompile::{
        check_coproc_r1cs, pack_coproc_component, prove_coproc_bus, verify_coproc_bus,
    };
    use crate::transcript::Transcript;

    #[test]
    fn ntt_bfly8_r1cs_and_mosaic_end_to_end() {
        let spec = ntt_bfly8_coproc_spec();
        assert_eq!(spec.row_log_bits, 15);
        assert!(spec.s1_rows.len() <= (1 << 15));
        assert!(spec.s2_rows.len() <= (1 << 9));

        let mut events = Vec::new();
        // Edge cases for Q0 and Q1: 0, 1, Q-1, max b=z=Q-1, u+v >= Q, u < v, and b=z=2^28-1!
        for (idx, (limb, q)) in [(0u64, Q0), (1u64, Q1)].into_iter().enumerate() {
            let u = pack_lanes(&[0, 1, q - 1, q - 1, 0, 42, q - 7, 123_456_789]);
            let b = pack_lanes(&[0, 1, q - 1, (1 << 28) - 1, q - 1, 99_999_999, q - 1, 200_000_000]);
            let z = pack_lanes(&[0, 1, q - 1, (1 << 28) - 1, 1, 88_888_888, q - 2, 150_000_000]);
            events.push(NttBfly8Event::eval(idx as u64 + 1, u, b, z, limb));
        }
        // Additional random-like events
        for c in 3..10u64 {
            let limb = c & 1;
            let q = if limb == 0 { Q0 } else { Q1 };
            let mut u = [0u64; 8];
            let mut b = [0u64; 8];
            let mut z = [0u64; 8];
            for k in 0..8 {
                let s = c * 17 + (k as u64) * 31 + 7;
                u[k] = (s.wrapping_mul(0x9e37_79b9)) % q;
                b[k] = (s.wrapping_mul(0x517c_c1b7)) % q;
                z[k] = (s.wrapping_mul(0x2545_f491)) % q;
            }
            events.push(NttBfly8Event::eval(c, pack_lanes(&u), pack_lanes(&b), pack_lanes(&z), limb));
        }

        let log_rows = 4;
        let flat = pack_ntt_bfly8_rows(&events, log_rows);
        check_coproc_r1cs(&spec, &flat).unwrap();

        let layout = MosaicLayout::from_log_bits(&[log_rows + spec.row_log_bits]).unwrap();
        let mut packed = vec![Gf128::ZERO; layout.packed_len()];
        pack_coproc_component(&spec, &flat, log_rows, &mut packed);
        let committed = commit_mosaic(layout.clone(), packed).unwrap();

        let mut tp = Transcript::new(b"ntt-bfly8-test");
        tp.absorb_bytes(b"root", &committed.commitment().root);
        let r_in_bit = tp.challenge_vec(6);
        let beta_in: [Gf128; 4] = tp.challenge_vec(4).try_into().unwrap();
        let gamma_in = tp.challenge_gf128();
        let r_out_bit = tp.challenge_vec(6);
        let beta_out: [Gf128; 4] = tp.challenge_vec(4).try_into().unwrap();
        let gamma_out = tp.challenge_gf128();
        let (proof, p_claims) = prove_coproc_bus(
            &spec, 0, &flat, log_rows, &r_in_bit, &beta_in, gamma_in, &r_out_bit, &beta_out,
            gamma_out, &mut tp,
        );
        let mosaic_proof = open_mosaic(committed, &p_claims, &mut tp).unwrap();

        let mut packed2 = vec![Gf128::ZERO; layout.packed_len()];
        pack_coproc_component(&spec, &flat, log_rows, &mut packed2);
        let cm2 = commit_mosaic(layout.clone(), packed2).unwrap().commitment().clone();
        let mut tv = Transcript::new(b"ntt-bfly8-test");
        tv.absorb_bytes(b"root", &cm2.root);
        let rv_in = tv.challenge_vec(6);
        let bv_in: [Gf128; 4] = tv.challenge_vec(4).try_into().unwrap();
        let gv_in = tv.challenge_gf128();
        let rv_out = tv.challenge_vec(6);
        let bv_out: [Gf128; 4] = tv.challenge_vec(4).try_into().unwrap();
        let gv_out = tv.challenge_gf128();
        let (_, _, v_claims) = verify_coproc_bus(
            &spec, 0, &rv_in, &bv_in, gv_in, &rv_out, &bv_out, gv_out, &proof, &mut tv,
        )
        .unwrap();
        verify_mosaic(&layout, &cm2, &v_claims, &mosaic_proof, &mut tv).unwrap();

        // Tamper `u_out` MUST fail R1CS!
        let mut bad_out = flat.clone();
        bad_out[W_UOUT_BASE] ^= 1;
        assert!(check_coproc_r1cs(&spec, &bad_out).is_err());

        // Tamper `v_out` MUST fail R1CS!
        let mut bad_vout = flat.clone();
        bad_vout[W_VOUT_BASE + 1] ^= 1 << 32;
        assert!(check_coproc_r1cs(&spec, &bad_vout).is_err());

        // Tamper upper bit (>= 2^28) MUST fail R1CS!
        let mut bad_hi = flat.clone();
        bad_hi[W_U_BASE] |= 1 << 28;
        assert!(check_coproc_r1cs(&spec, &bad_hi).is_err());

        // Tamper inactive padding row MUST fail R1CS!
        let mut bad_pad = flat;
        bad_pad[11 * NTT_BFLY8_ROW_WORDS + W_UOUT_BASE] ^= 1;
        assert!(check_coproc_r1cs(&spec, &bad_pad).is_err());
    }
}
