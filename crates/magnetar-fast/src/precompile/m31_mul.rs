//! Native 8-lane Mersenne-31 (`P = 2^31 - 1 = 0x7FFF_FFFF`) modular multiplier precompile
//! (`SYS_M31_MUL8 = 0x010B`).
//!
//! Designed for Circle STARK / STWO recursion (`M31` / `CM31` / `QM31` arithmetic) inside
//! MagnetarVM: computes `out[i] = ((a[i] as u64) * (b[i] as u64) % P) as u32` for `i in 0..8`
//! in a single `2^15`-bit (`32,768`-bit = `512 x u64`) coprocessor row (`s1_log_rows = 14`,
//! `s2_log_rows = 8`) — **4x fewer committed bits per multiply** than general RV64M `muldiv`
//! (`16,384` bits/op), **half the `s1` sumcheck domain of `MUL32_8`**, and **zero-slack
//! canonical reduction `< P`** baked directly into the binary R1CS!
//!
//! Exact algebraic relation per lane over `Z`:
//! - Inputs `a, b` and output `c` have MSB bit 31 = 0 (`a, b, c in [0, 2^31 - 1]`).
//! - Witness quotient `q in [0, 2^31 - 1]` (31 bits) satisfies exact 62-bit integer equality:
//!   `a * b + q = (q << 31) | c`  <=>  `a * b = (2^31 - 1) * q + c`
//!   (since `a*b + q <= (2^31 - 1)^2 + (2^31 - 1) = 2^62 - 2^31 < 2^62`, zero overflow!).
//! - Canonical bound `c < 2^31 - 1` enforced by 30-gate AND-chain `c_0 & c_1 & ... & c_30 = 0`.
//!
//! Layout (`w[0..512]`):
//! - `w[0]`: `W_COPROC_CTRL` (`bit 0 = en`)
//! - `w[1]`: `W_COPROC_CID` (`call_id`)
//! - `w[2..6]`: `a[0..8]` packed 2 x `u32` per `u64` (4 input DMA beats from `a1`)
//! - `w[6..10]`: `b[0..8]` packed 2 x `u32` per `u64` (4 input DMA beats from `a2`)
//! - `w[10..14]`: `c[0..8]` packed 2 x `u32` per `u64` (4 output DMA beats to `a0`)
//! - `bits 896..25112`: 8 independent 31x31+q adder trees + `c != P` AND-chains (`3,027` bits/lane).

use crate::bus::TAG_M31_MUL8;
use crate::field::Gf128;
use crate::precompile::{
    CoprocSpec, PrecompileKind, BIT_COPROC_EN, W_COPROC_CID, W_COPROC_CTRL,
};
use crate::rv64i::SparseRow;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

pub const M31_P: u32 = 0x7FFF_FFFF; // 2^31 - 1
pub const M31_MUL8_ROW_LOG_BITS: usize = 15; // 32,768 bits = 512 x u64
pub const M31_MUL8_ROW_WORDS: usize = 512;
pub const M31_MUL8_LANES: usize = 8;

const W_A_BASE: usize = 2; // w[2..6]
const W_B_BASE: usize = 6; // w[6..10]
const W_C_BASE: usize = 10; // w[10..14]
const INTERNAL_START_BIT: usize = 14 * 64; // 896

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct M31Mul8Event {
    pub call_id: u64,
    /// `a[0..8]` packed as 4 LE `u64` words (`a[2k]` in lo32, `a[2k+1]` in hi32; all `< 2^31`).
    pub a_words: [u64; 4],
    /// `b[0..8]` packed as 4 LE `u64` words (`b[2k]` in lo32, `b[2k+1]` in hi32; all `< 2^31`).
    pub b_words: [u64; 4],
    /// `c[0..8]` packed as 4 LE `u64` words (`c[i] = (a[i]*b[i]) mod (2^31-1) < 2^31-1`).
    pub c_words: [u64; 4],
}

impl M31Mul8Event {
    /// Evaluate 8 lanes of Mersenne-31 modular multiplication.
    ///
    /// Returns `None` if any lane input has bit 31 set (`>= 2^31`).
    #[inline]
    pub fn try_eval(call_id: u64, a_words: [u64; 4], b_words: [u64; 4]) -> Option<Self> {
        let mut c_words = [0u64; 4];
        let p = M31_P as u64;
        for k in 0..4 {
            let a0 = (a_words[k] as u32) as u64;
            let a1 = ((a_words[k] >> 32) as u32) as u64;
            let b0 = (b_words[k] as u32) as u64;
            let b1 = ((b_words[k] >> 32) as u32) as u64;
            if ((a0 | a1 | b0 | b1) & 0x8000_0000) != 0 {
                return None;
            }
            let c0 = (a0 * b0) % p;
            let c1 = (a1 * b1) % p;
            c_words[k] = c0 | (c1 << 32);
        }
        Some(Self {
            call_id,
            a_words,
            b_words,
            c_words,
        })
    }

    #[inline]
    pub fn from_dma_words(call_id: u64, dma_in: &[u64]) -> Option<Self> {
        let a_words: [u64; 4] = dma_in[0..4].try_into().unwrap();
        let b_words: [u64; 4] = dma_in[4..8].try_into().unwrap();
        Self::try_eval(call_id, a_words, b_words)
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

struct M31TreeBuilder {
    next_bit: usize,
    s1: Vec<SparseRow>,
    s2: Vec<SparseRow>,
}

impl M31TreeBuilder {
    fn new(start_bit: usize) -> Self {
        Self {
            next_bit: start_bit,
            s1: Vec::with_capacity(16_384),
            s2: Vec::with_capacity(256),
        }
    }

    #[inline]
    fn alloc(&mut self, n: usize) -> usize {
        let off = self.next_bit;
        self.next_bit += n;
        debug_assert!(self.next_bit <= (1usize << M31_MUL8_ROW_LOG_BITS));
        off
    }

    fn emit_add_shifted(
        &mut self,
        x: &[u16],
        y: &[u16],
        shift: usize,
        out_fixed: Option<(&[u16], bool)>,
        col_const_one: u16,
    ) -> Vec<u16> {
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

        let out_cols: Vec<u16> = match out_fixed {
            Some((target, _)) => target.to_vec(),
            None => {
                let sum_off = self.alloc(active_len);
                let mut v = Vec::with_capacity(max_w + 1);
                for &xc in &x[..shift] {
                    v.push(xc);
                }
                for k in 0..active_len {
                    v.push((sum_off + k) as u16);
                }
                v.push((car_off + num_carries - 1) as u16);
                v
            }
        };

        for k in 0..num_carries {
            let bit = shift + k;
            let xb = x.get(bit).copied();
            let yb = y.get(k).copied();
            let cout = (car_off + k) as u16;
            if k == 0 {
                let mut a_t = Vec::with_capacity(1);
                let mut b_t = Vec::with_capacity(1);
                if let Some(c) = xb {
                    a_t.push((c, one));
                }
                if let Some(c) = yb {
                    b_t.push((c, one));
                }
                self.s1.push(SparseRow {
                    a: a_t,
                    b: b_t,
                    c: vec![(cout, one)],
                });
            } else {
                let cin = (car_off + k - 1) as u16;
                let mut a_t = Vec::with_capacity(2);
                let mut b_t = Vec::with_capacity(2);
                if let Some(c) = xb {
                    a_t.push((c, one));
                }
                a_t.push((cin, one));
                if let Some(c) = yb {
                    b_t.push((c, one));
                }
                b_t.push((cin, one));
                self.s1.push(SparseRow {
                    a: a_t,
                    b: b_t,
                    c: vec![(cout, one), (cin, one)],
                });
            }
        }

        let mut b_terms: Vec<(u16, Gf128)> = Vec::with_capacity(active_hi * 4 + 1);
        let start_check = if out_fixed.is_some() { 0 } else { shift };
        for bit in start_check..active_hi {
            let coeff = Gf128(1u128 << (bit - start_check));
            b_terms.push((out_cols[bit], coeff));
            if let Some(&xc) = x.get(bit) {
                b_terms.push((xc, coeff));
            }
            if bit >= shift {
                let k = bit - shift;
                if let Some(&yc) = y.get(k) {
                    b_terms.push((yc, coeff));
                }
                if k > 0 {
                    b_terms.push(((car_off + k - 1) as u16, coeff));
                }
            }
        }
        if check_zero_cout {
            let coeff = Gf128(1u128 << (active_hi - start_check));
            b_terms.push(((car_off + num_carries - 1) as u16, coeff));
        }
        self.s2.push(SparseRow {
            a: vec![(col_const_one, one)],
            b: b_terms,
            c: Vec::new(),
        });

        out_cols
    }

    fn emit_lane(&mut self, lane: usize, col_const_one: u16) {
        let one = Gf128::ONE;
        let a_base = (W_A_BASE + (lane >> 1)) * 64 + (lane & 1) * 32;
        let b_base = (W_B_BASE + (lane >> 1)) * 64 + (lane & 1) * 32;
        let c_base = (W_C_BASE + (lane >> 1)) * 64 + (lane & 1) * 32;

        // 1. Allocate 31-bit witness quotient `q = floor((a * b) / P)`
        let q_off = self.alloc(31);
        let q_cols: Vec<u16> = (0..31).map(|i| (q_off + i) as u16).collect();

        // 2. 31 x 31 partial products
        let mut pp: Vec<Vec<u16>> = Vec::with_capacity(31);
        for k in 0..31 {
            let pp_off = self.alloc(31);
            let bk = (b_base + k) as u16;
            let mut row_cols = Vec::with_capacity(31);
            for j in 0..31 {
                let col = (pp_off + j) as u16;
                self.s1.push(SparseRow {
                    a: vec![((a_base + j) as u16, one)],
                    b: vec![(bk, one)],
                    c: vec![(col, one)],
                });
                row_cols.push(col);
            }
            pp.push(row_cols);
        }

        // 3. Fold `+ q` into `pp[0]` at shift 0 -> 32-bit `pp[0] + q`
        pp[0] = self.emit_add_shifted(&pp[0], &q_cols, 0, None, col_const_one);

        // 4. 4-level binary adder tree over 31 addends (shifts 1, 2, 4, 8)
        let mut cur = pp;
        let mut shift = 1usize;
        while cur.len() > 2 {
            let pairs = cur.len() / 2;
            let has_odd = (cur.len() & 1) != 0;
            let mut next = Vec::with_capacity(pairs + has_odd as usize);
            for t in 0..pairs {
                next.push(self.emit_add_shifted(
                    &cur[2 * t],
                    &cur[2 * t + 1],
                    shift,
                    None,
                    col_const_one,
                ));
            }
            if has_odd {
                next.push(cur.pop().unwrap());
            }
            cur = next;
            shift <<= 1;
        }
        debug_assert_eq!(cur.len(), 2);
        debug_assert_eq!(shift, 16);

        // 5. Level 4 final 62-bit add: `cur[0] + (cur[1] << 16) == [c_0..c_30, q_0..q_30]`
        //    with explicit carry-out == 0 check.
        let mut target_62 = Vec::with_capacity(62);
        for i in 0..31 {
            target_62.push((c_base + i) as u16);
        }
        for i in 0..31 {
            target_62.push((q_off + i) as u16);
        }
        self.emit_add_shifted(&cur[0], &cur[1], 16, Some((&target_62, true)), col_const_one);

        // 6. Canonical bound `c < 2^31 - 1`: `c[0] & c[1] & ... & c[30] == 0`
        //    29 intermediate AND bits + 30 s1 constraints (final AND constrained to 0).
        let and_off = self.alloc(29);
        self.s1.push(SparseRow {
            a: vec![(c_base as u16, one)],
            b: vec![((c_base + 1) as u16, one)],
            c: vec![(and_off as u16, one)],
        });
        for k in 1..29 {
            self.s1.push(SparseRow {
                a: vec![((and_off + k - 1) as u16, one)],
                b: vec![((c_base + k + 1) as u16, one)],
                c: vec![((and_off + k) as u16, one)],
            });
        }
        self.s1.push(SparseRow {
            a: vec![((and_off + 28) as u16, one)],
            b: vec![((c_base + 30) as u16, one)],
            c: Vec::new(),
        });
    }
}

/// Cached static `CoprocSpec` for `SYS_M31_MUL8`.
pub fn m31_mul8_coproc_spec_cached() -> &'static CoprocSpec {
    static CACHE: std::sync::OnceLock<CoprocSpec> = std::sync::OnceLock::new();
    CACHE.get_or_init(m31_mul8_coproc_spec)
}

/// Build the static `CoprocSpec` for `SYS_M31_MUL8`.
pub fn m31_mul8_coproc_spec() -> CoprocSpec {
    let col_const_one = (1usize << M31_MUL8_ROW_LOG_BITS) as u16;
    let col_en = (W_COPROC_CTRL * 64 + BIT_COPROC_EN) as u16;
    let one = Gf128::ONE;

    let mut tb = M31TreeBuilder::new(INTERNAL_START_BIT);
    for lane in 0..M31_MUL8_LANES {
        tb.emit_lane(lane, col_const_one);
    }
    debug_assert!(
        tb.next_bit <= (1usize << M31_MUL8_ROW_LOG_BITS),
        "m31_mul8 exceeded 2^15 bits: {}",
        tb.next_bit
    );
    debug_assert!(
        tb.s1.len() <= (1usize << 14),
        "m31_mul8 s1 exceeded 2^14 rows: {}",
        tb.s1.len()
    );

    // 1 s2 row enforcing bit 31 == 0 on all 8 a_i, 8 b_i, 8 c_i (24 MSBs packed into GF(2^128)).
    let mut msb_terms = Vec::with_capacity(24);
    let mut bit_pos = 0usize;
    for base_w in [W_A_BASE, W_B_BASE, W_C_BASE] {
        for lane in 0..M31_MUL8_LANES {
            let msb_col = (base_w + (lane >> 1)) * 64 + (lane & 1) * 32 + 31;
            msb_terms.push((msb_col as u16, Gf128(1u128 << bit_pos)));
            bit_pos += 1;
        }
    }
    tb.s2.push(SparseRow {
        a: vec![(col_const_one, one)],
        b: msb_terms,
        c: Vec::new(),
    });

    // Inactive-row guards: `(1 + en) * packed_128(w[2k], w[2k+1]) == 0` for 12 I/O words (6 rows).
    let inactive = vec![(col_const_one, one), (col_en, one)];
    for pair in 0..6 {
        let start_w = W_A_BASE + 2 * pair;
        let mut terms = Vec::with_capacity(128);
        for b in 0..128 {
            terms.push(((start_w * 64 + b) as u16, Gf128(1u128 << b)));
        }
        tb.s2.push(SparseRow {
            a: inactive.clone(),
            b: terms,
            c: Vec::new(),
        });
    }
    debug_assert_eq!(tb.s2.len(), 255);

    CoprocSpec {
        kind: PrecompileKind::M31Mul8,
        tag: TAG_M31_MUL8,
        row_log_bits: M31_MUL8_ROW_LOG_BITS,
        bus_col_log_bits: M31_MUL8_ROW_LOG_BITS,
        s1_log_rows: 14, // 16,384 >= 16,136
        s2_log_rows: 8,  // 256 >= 255
        s1_rows: tb.s1,
        s2_rows: tb.s2,
        s1_wide: Vec::new(),
        s2_wide: Vec::new(),
        in_log_beats: 3, // 8 input words: a[0..4], b[0..4]
        in_beat_valid: vec![1; 8],
        in_beat_word_cols: (W_A_BASE..W_C_BASE).map(Some).collect(),
        out_log_beats: 2, // 4 output words: c[0..4]
        out_beat_valid: vec![1; 4],
        out_beat_word_cols: (W_C_BASE..W_C_BASE + 4).map(Some).collect(),
        flat_s1: std::sync::Arc::new(std::sync::OnceLock::new()),
        flat_s2: std::sync::Arc::new(std::sync::OnceLock::new()),
    }
}

fn fill_add_shifted(
    row: &mut [u64],
    next_bit: &mut usize,
    x: &[u16],
    y: &[u16],
    shift: usize,
    out_fixed: Option<(&[u16], bool)>,
) -> Vec<u16> {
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
    let car_off = *next_bit;
    *next_bit += num_carries;

    let out_cols: Vec<u16> = match out_fixed {
        Some((target, _)) => target.to_vec(),
        None => {
            let sum_off = *next_bit;
            *next_bit += active_len;
            let mut v = Vec::with_capacity(max_w + 1);
            for &xc in &x[..shift] {
                v.push(xc);
            }
            for k in 0..active_len {
                v.push((sum_off + k) as u16);
            }
            v.push((car_off + num_carries - 1) as u16);
            v
        }
    };

    let mut cin = 0u64;
    for k in 0..active_len {
        let bit = shift + k;
        let xv = x.get(bit).map_or(0, |&c| get_bit(row, c as usize));
        let yv = y.get(k).map_or(0, |&c| get_bit(row, c as usize));
        let sum = xv ^ yv ^ cin;
        let cout = (xv & yv) | (xv & cin) | (yv & cin);
        if out_fixed.is_none() {
            set_bit(row, out_cols[bit] as usize, sum);
        }
        if k < num_carries {
            set_bit(row, car_off + k, cout);
        }
        cin = cout;
    }

    out_cols
}

fn fill_lane(row: &mut [u64], next_bit: &mut usize, lane: usize) {
    let a_base = (W_A_BASE + (lane >> 1)) * 64 + (lane & 1) * 32;
    let b_base = (W_B_BASE + (lane >> 1)) * 64 + (lane & 1) * 32;
    let c_base = (W_C_BASE + (lane >> 1)) * 64 + (lane & 1) * 32;

    let a_val = ((row[W_A_BASE + (lane >> 1)] >> ((lane & 1) * 32)) & 0x7FFF_FFFF) as u64;
    let b_val = ((row[W_B_BASE + (lane >> 1)] >> ((lane & 1) * 32)) & 0x7FFF_FFFF) as u64;
    let q_val = (a_val * b_val) / (M31_P as u64);

    let q_off = *next_bit;
    *next_bit += 31;
    let mut q_cols = Vec::with_capacity(31);
    for i in 0..31 {
        set_bit(row, q_off + i, (q_val >> i) & 1);
        q_cols.push((q_off + i) as u16);
    }

    let mut pp: Vec<Vec<u16>> = Vec::with_capacity(31);
    for k in 0..31 {
        let pp_off = *next_bit;
        *next_bit += 31;
        let bk = get_bit(row, b_base + k);
        let mut row_cols = Vec::with_capacity(31);
        for j in 0..31 {
            let aj = get_bit(row, a_base + j);
            set_bit(row, pp_off + j, aj & bk);
            row_cols.push((pp_off + j) as u16);
        }
        pp.push(row_cols);
    }

    pp[0] = fill_add_shifted(row, next_bit, &pp[0], &q_cols, 0, None);

    let mut cur = pp;
    let mut shift = 1usize;
    while cur.len() > 2 {
        let pairs = cur.len() / 2;
        let has_odd = (cur.len() & 1) != 0;
        let mut next = Vec::with_capacity(pairs + has_odd as usize);
        for t in 0..pairs {
            next.push(fill_add_shifted(
                row,
                next_bit,
                &cur[2 * t],
                &cur[2 * t + 1],
                shift,
                None,
            ));
        }
        if has_odd {
            next.push(cur.pop().unwrap());
        }
        cur = next;
        shift <<= 1;
    }

    let mut target_62 = Vec::with_capacity(62);
    for i in 0..31 {
        target_62.push((c_base + i) as u16);
    }
    for i in 0..31 {
        target_62.push((q_off + i) as u16);
    }
    fill_add_shifted(row, next_bit, &cur[0], &cur[1], 16, Some((&target_62, true)));

    let and_off = *next_bit;
    *next_bit += 29;
    let mut acc = get_bit(row, c_base) & get_bit(row, c_base + 1);
    set_bit(row, and_off, acc);
    for k in 1..29 {
        acc &= get_bit(row, c_base + k + 1);
        set_bit(row, and_off + k, acc);
    }
}

/// Pack `events` into a power-of-two `flat_rows` buffer (`2^log_rows * 512` `u64` words).
pub fn pack_m31_mul8_rows(events: &[M31Mul8Event], log_rows: usize) -> Vec<u64> {
    let t_m = 1usize << log_rows;
    assert!(events.len() <= t_m);
    let mut flat = vec![0u64; t_m * M31_MUL8_ROW_WORDS];
    flat.par_chunks_exact_mut(M31_MUL8_ROW_WORDS)
        .enumerate()
        .for_each(|(i, row)| {
            if let Some(ev) = events.get(i) {
                row[W_COPROC_CTRL] = 1u64 << BIT_COPROC_EN;
                row[W_COPROC_CID] = ev.call_id;
                row[W_A_BASE..W_B_BASE].copy_from_slice(&ev.a_words);
                row[W_B_BASE..W_C_BASE].copy_from_slice(&ev.b_words);
                row[W_C_BASE..W_C_BASE + 4].copy_from_slice(&ev.c_words);
                let mut next_bit = INTERNAL_START_BIT;
                for lane in 0..M31_MUL8_LANES {
                    fill_lane(row, &mut next_bit, lane);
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

    fn pack_lanes(v: &[u32; 8]) -> [u64; 4] {
        [
            (v[0] as u64) | ((v[1] as u64) << 32),
            (v[2] as u64) | ((v[3] as u64) << 32),
            (v[4] as u64) | ((v[5] as u64) << 32),
            (v[6] as u64) | ((v[7] as u64) << 32),
        ]
    }

    #[test]
    fn m31_mul8_r1cs_and_mosaic_end_to_end() {
        let spec = m31_mul8_coproc_spec();
        let mut events = Vec::new();
        // Edge cases: 0, 1, P-1, P (0x7FFF_FFFF -> mod P == 0), P*P -> 0, (P-1)*(P-1) -> 1!
        events.push(
            M31Mul8Event::try_eval(
                1,
                pack_lanes(&[0, 1, M31_P - 1, M31_P, M31_P, 123456789, 0x7FFF_FFFE, 0x4000_0000]),
                pack_lanes(&[M31_P - 1, M31_P, M31_P - 1, M31_P, 1, 987654321, 2, 0x4000_0000]),
            )
            .unwrap(),
        );
        // Reject bit-31 set inputs!
        assert!(M31Mul8Event::try_eval(2, pack_lanes(&[0x8000_0000, 0, 0, 0, 0, 0, 0, 0]), [0; 4]).is_none());

        for c in 2..10u64 {
            let mut a = [0u32; 8];
            let mut b = [0u32; 8];
            for i in 0..8 {
                let s = c.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(i as u64 * 17);
                a[i] = ((s ^ (s >> 31)) as u32) & M31_P;
                b[i] = ((s.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 17) as u32) & M31_P;
            }
            events.push(M31Mul8Event::try_eval(c, pack_lanes(&a), pack_lanes(&b)).unwrap());
        }

        let log_rows = 4;
        let flat = pack_m31_mul8_rows(&events, log_rows);
        check_coproc_r1cs(&spec, &flat).unwrap();

        // Full Mosaic + GKR Bus prove & verify
        let layout = MosaicLayout::from_log_bits(&[log_rows + spec.row_log_bits]).unwrap();
        let mut packed = vec![Gf128::ZERO; layout.packed_len()];
        pack_coproc_component(&spec, &flat, log_rows, &mut packed);
        let committed = commit_mosaic(layout.clone(), packed).unwrap();

        let mut tp = Transcript::new(b"m31-mul8-test");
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
        let mut tv = Transcript::new(b"m31-mul8-test");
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

        // 1. Tampering any output bit MUST fail R1CS!
        let mut bad_flat = flat.clone();
        bad_flat[W_C_BASE + 1] ^= 1 << 11;
        assert!(check_coproc_r1cs(&spec, &bad_flat).is_err());

        // 2. Forging non-canonical `c = P = 0x7FFF_FFFF` with `q = 0` for `1 * P` MUST fail R1CS!
        //    Lane 1 of row 0 has `a = 1, b = P`, honest `q = 1, c = 0`.
        let mut non_canon = flat.clone();
        // Set lane 1 output `c = P` (in hi32 of w[W_C_BASE]) and recompute witness with forced q = 0
        non_canon[W_C_BASE] |= (M31_P as u64) << 32;
        // Manually clear lane 1 q bits and check even if arithmetic were re-witnessed with q=0,
        // the c != P AND-chain rejects `c = P`!
        let mut forged_row = vec![0u64; M31_MUL8_ROW_WORDS];
        forged_row[W_COPROC_CTRL] = 1u64 << BIT_COPROC_EN;
        forged_row[W_COPROC_CID] = 99;
        forged_row[W_A_BASE] = 1u64; // lane 0: a = 1
        forged_row[W_B_BASE] = M31_P as u64; // lane 0: b = P
        forged_row[W_C_BASE] = M31_P as u64; // forged non-canonical c = P (instead of 0)
        // Fill lane 0 with forced q = 0 (satisfies a*b + 0 = (0 << 31) | P, but violates c < P!)
        {
            let mut nb = INTERNAL_START_BIT;
            let q_off = nb;
            nb += 31; // q = 0
            let q_cols: Vec<u16> = (0..31).map(|i| (q_off + i) as u16).collect();
            let mut pp: Vec<Vec<u16>> = Vec::with_capacity(31);
            for k in 0..31 {
                let pp_off = nb;
                nb += 31;
                let bk = get_bit(&forged_row, W_B_BASE * 64 + k);
                let mut rc = Vec::with_capacity(31);
                for j in 0..31 {
                    let aj = get_bit(&forged_row, W_A_BASE * 64 + j);
                    set_bit(&mut forged_row, pp_off + j, aj & bk);
                    rc.push((pp_off + j) as u16);
                }
                pp.push(rc);
            }
            pp[0] = fill_add_shifted(&mut forged_row, &mut nb, &pp[0], &q_cols, 0, None);
            let mut cur = pp;
            let mut shift = 1usize;
            while cur.len() > 2 {
                let pairs = cur.len() / 2;
                let has_odd = (cur.len() & 1) != 0;
                let mut next = Vec::with_capacity(pairs + has_odd as usize);
                for t in 0..pairs {
                    next.push(fill_add_shifted(&mut forged_row, &mut nb, &cur[2 * t], &cur[2 * t + 1], shift, None));
                }
                if has_odd {
                    next.push(cur.pop().unwrap());
                }
                cur = next;
                shift <<= 1;
            }
            let mut target_62 = Vec::with_capacity(62);
            for i in 0..31 {
                target_62.push((W_C_BASE * 64 + i) as u16);
            }
            for i in 0..31 {
                target_62.push((q_off + i) as u16);
            }
            fill_add_shifted(&mut forged_row, &mut nb, &cur[0], &cur[1], 16, Some((&target_62, true)));
            let and_off = nb;
            nb += 29;
            for k in 0..29 {
                set_bit(&mut forged_row, and_off + k, 1);
            }
            for lane in 1..M31_MUL8_LANES {
                fill_lane(&mut forged_row, &mut nb, lane);
            }
        }
        assert!(check_coproc_r1cs(&spec, &forged_row).is_err());

        // 3. Tampering an inactive padding row MUST fail R1CS!
        let mut bad_pad = flat;
        bad_pad[12 * M31_MUL8_ROW_WORDS + W_C_BASE] ^= 1;
        assert!(check_coproc_r1cs(&spec, &bad_pad).is_err());
    }
}
