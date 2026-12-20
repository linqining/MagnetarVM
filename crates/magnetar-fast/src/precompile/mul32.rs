//! Native 8-lane unsigned `32 x 32 -> 64`-bit batched multiplier precompile (`SYS_MUL32_8 = 0x0105`).
//!
//! Designed for post-quantum / lattice / small-field cryptography (RLWE, ML-KEM, ML-DSA,
//! BabyBear/KoalaBear/Solinas-28 NTTs): computes `out[i] = (a[i] as u64) * (b[i] as u64)` for
//! `i in 0..8` in a single `2^15`-bit (`32,768`-bit = `512 x u64`) coprocessor row —
//! **4x fewer committed bits per multiply** than general RV64M `muldiv` (`16,384` bits/op),
//! while keeping the guest free of `uses_muldiv` overhead.
//!
//! Layout (`w[0..512]`):
//! - `w[0]`: `W_COPROC_CTRL` (`bit 0 = en`)
//! - `w[1]`: `W_COPROC_CID` (`call_id`)
//! - `w[2..6]`: `a[0..8]` packed 2 x `u32` per `u64` (4 input DMA beats from `a1`)
//! - `w[6..10]`: `b[0..8]` packed 2 x `u32` per `u64` (4 input DMA beats from `a2`)
//! - `w[10..18]`: `out[0..8]` as 8 x `u64` (8 output DMA beats to `a0`)
//! - `bits 1152..27128`: 8 independent 5-level binary ripple-carry adder trees (`3,103` bits/lane).

use crate::bus::TAG_MUL32_8;
use crate::field::Gf128;
use crate::precompile::{
    CoprocSpec, PrecompileKind, BIT_COPROC_EN, W_COPROC_CID, W_COPROC_CTRL,
};
use crate::rv64i::SparseRow;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

pub const MUL32_8_ROW_LOG_BITS: usize = 15; // 32,768 bits = 512 x u64
pub const MUL32_8_ROW_WORDS: usize = 512;
pub const MUL32_8_LANES: usize = 8;

const W_A_BASE: usize = 2; // w[2..6]
const W_B_BASE: usize = 6; // w[6..10]
const W_C_BASE: usize = 10; // w[10..18]
const INTERNAL_START_BIT: usize = 18 * 64; // 1152

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Mul32x8Event {
    pub call_id: u64,
    /// `a[0..8]` packed as 4 LE `u64` words (`a[2k]` in lo32, `a[2k+1]` in hi32).
    pub a_words: [u64; 4],
    /// `b[0..8]` packed as 4 LE `u64` words (`b[2k]` in lo32, `b[2k+1]` in hi32).
    pub b_words: [u64; 4],
    /// `c[i] = (a[i] as u64) * (b[i] as u64)` for `i in 0..8`.
    pub c_words: [u64; 8],
}

impl Mul32x8Event {
    #[inline]
    pub fn eval(call_id: u64, a_words: [u64; 4], b_words: [u64; 4]) -> Self {
        let mut c_words = [0u64; 8];
        for k in 0..4 {
            let a0 = (a_words[k] as u32) as u64;
            let a1 = ((a_words[k] >> 32) as u32) as u64;
            let b0 = (b_words[k] as u32) as u64;
            let b1 = ((b_words[k] >> 32) as u32) as u64;
            c_words[2 * k] = a0 * b0;
            c_words[2 * k + 1] = a1 * b1;
        }
        Self {
            call_id,
            a_words,
            b_words,
            c_words,
        }
    }

    #[inline]
    pub fn from_dma_words(call_id: u64, dma_in: &[u64]) -> Self {
        let a_words: [u64; 4] = dma_in[0..4].try_into().unwrap();
        let b_words: [u64; 4] = dma_in[4..8].try_into().unwrap();
        Self::eval(call_id, a_words, b_words)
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

/// Shared bit-allocation + constraint/witness builder for one 32x32->64 binary adder tree.
/// Keeping spec construction and witness packing driven by the EXACT same topology prevents
/// any column-index drift.
struct TreeBuilder {
    next_bit: usize,
    s1: Vec<SparseRow>,
    s2: Vec<SparseRow>,
}

impl TreeBuilder {
    fn new(start_bit: usize) -> Self {
        Self {
            next_bit: start_bit,
            s1: Vec::with_capacity(17_000),
            s2: Vec::with_capacity(256),
        }
    }

    #[inline]
    fn alloc(&mut self, n: usize) -> usize {
        let off = self.next_bit;
        self.next_bit += n;
        debug_assert!(self.next_bit <= (1usize << MUL32_8_ROW_LOG_BITS));
        off
    }

    /// Emit `x + (y << shift) = out` with ripple carries.
    ///
    /// - If `out_fixed` is `None`: returns `W_out = max(x.len(), shift + y.len()) + 1` bit columns,
    ///   reusing `x[0..shift]` directly and `last_carry` as MSB `out[W_out - 1]`.
    /// - If `out_fixed` is `Some(target)` (final Level 4, `target.len() == 64`): writes/checks
    ///   directly against `target[0..64]` (including `target[0..shift] == x[0..shift]`).
    fn emit_add_shifted(
        &mut self,
        x: &[u16],
        y: &[u16],
        shift: usize,
        out_fixed: Option<&[u16]>,
        col_const_one: u16,
    ) -> Vec<u16> {
        let one = Gf128::ONE;
        let max_w = x.len().max(shift + y.len());
        let (active_hi, has_cout) = match out_fixed {
            Some(target) => (target.len(), false),
            None => (max_w, true),
        };
        let active_len = active_hi - shift;
        let num_carries = if has_cout {
            active_len
        } else {
            active_len - 1
        };
        let car_off = self.alloc(num_carries);

        let out_cols: Vec<u16> = match out_fixed {
            Some(target) => target.to_vec(),
            None => {
                let sum_off = self.alloc(active_len);
                let mut v = Vec::with_capacity(max_w + 1);
                for i in 0..shift {
                    v.push(x[i]);
                }
                for k in 0..active_len {
                    v.push((sum_off + k) as u16);
                }
                v.push((car_off + num_carries - 1) as u16);
                v
            }
        };

        // Carry constraints in s1:
        //   At k=0 (cin = 0): x_bit * y_bit = car[0]
        //   At k>0: (x_bit ^ cin) * (y_bit ^ cin) = cout ^ cin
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

        // Packed sum check in ONE s2 row (fits in GF(2^128) since active_hi <= 64):
        //   sum_bit == x_bit ^ y_bit ^ cin_bit  for all checked bit positions.
        let mut b_terms: Vec<(u16, Gf128)> = Vec::with_capacity(active_hi * 4);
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
        let c_base = (W_C_BASE + lane) * 64;

        // 1. 32 x 32 partial products
        let mut pp: Vec<Vec<u16>> = Vec::with_capacity(32);
        for k in 0..32 {
            let pp_off = self.alloc(32);
            let bk = (b_base + k) as u16;
            let mut row_cols = Vec::with_capacity(32);
            for j in 0..32 {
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

        // 2. Level 0..3 binary adder tree
        let mut cur = pp;
        let mut shift = 1usize;
        for _level in 0..4 {
            let mut next = Vec::with_capacity(cur.len() / 2);
            for t in 0..(cur.len() / 2) {
                let sum = self.emit_add_shifted(&cur[2 * t], &cur[2 * t + 1], shift, None, col_const_one);
                next.push(sum);
            }
            cur = next;
            shift <<= 1;
        }
        debug_assert_eq!(cur.len(), 2);
        debug_assert_eq!(shift, 16);

        // 3. Level 4 final 64-bit add into `c[lane]` (`c_base..c_base+64`)
        let c_cols: Vec<u16> = (0..64).map(|i| (c_base + i) as u16).collect();
        self.emit_add_shifted(&cur[0], &cur[1], 16, Some(&c_cols), col_const_one);
    }
}

/// Cached static `CoprocSpec` for `SYS_MUL32_8`.
pub fn mul32_8_coproc_spec_cached() -> &'static CoprocSpec {
    static CACHE: std::sync::OnceLock<CoprocSpec> = std::sync::OnceLock::new();
    CACHE.get_or_init(mul32_8_coproc_spec)
}

/// Build the static `CoprocSpec` for `SYS_MUL32_8`.
pub fn mul32_8_coproc_spec() -> CoprocSpec {
    let col_const_one = (1usize << MUL32_8_ROW_LOG_BITS) as u16;
    let col_en = (W_COPROC_CTRL * 64 + BIT_COPROC_EN) as u16;
    let one = Gf128::ONE;

    let mut tb = TreeBuilder::new(INTERNAL_START_BIT);
    for lane in 0..MUL32_8_LANES {
        tb.emit_lane(lane, col_const_one);
    }
    debug_assert!(tb.next_bit <= (1usize << MUL32_8_ROW_LOG_BITS));

    // Inactive-row guards: `(1 + en) * packed_128(w[2k], w[2k+1]) == 0` for all 16 I/O words (8 rows).
    let inactive = vec![(col_const_one, one), (col_en, one)];
    for pair in 0..8 {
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
    debug_assert_eq!(tb.s2.len(), 256);

    CoprocSpec {
        kind: PrecompileKind::Mul32x8,
        tag: TAG_MUL32_8,
        row_log_bits: MUL32_8_ROW_LOG_BITS,
        bus_col_log_bits: MUL32_8_ROW_LOG_BITS,
        s1_log_rows: 15, // 32,768 >= 16,696
        s2_log_rows: 8,  // 256 == 256
        s1_rows: tb.s1,
        s2_rows: tb.s2,
        s1_wide: Vec::new(),
        s2_wide: Vec::new(),
        in_log_beats: 3, // 8 input words: a[0..4], b[0..4]
        in_beat_valid: vec![1; 8],
        in_beat_word_cols: (W_A_BASE..W_C_BASE).map(Some).collect(),
        out_log_beats: 3, // 8 output words: c[0..8]
        out_beat_valid: vec![1; 8],
        out_beat_word_cols: (W_C_BASE..W_C_BASE + 8).map(Some).collect(),
        flat_s1: std::sync::Arc::new(std::sync::OnceLock::new()),
        flat_s2: std::sync::Arc::new(std::sync::OnceLock::new()),
    }
}

/// Witness filler matching `TreeBuilder::emit_add_shifted` bit-for-bit.
fn fill_add_shifted(
    row: &mut [u64],
    next_bit: &mut usize,
    x: &[u16],
    y: &[u16],
    shift: usize,
    out_fixed: Option<&[u16]>,
) -> Vec<u16> {
    let max_w = x.len().max(shift + y.len());
    let (active_hi, has_cout) = match out_fixed {
        Some(target) => (target.len(), false),
        None => (max_w, true),
    };
    let active_len = active_hi - shift;
    let num_carries = if has_cout {
        active_len
    } else {
        active_len - 1
    };
    let car_off = *next_bit;
    *next_bit += num_carries;

    let out_cols: Vec<u16> = match out_fixed {
        Some(target) => target.to_vec(),
        None => {
            let sum_off = *next_bit;
            *next_bit += active_len;
            let mut v = Vec::with_capacity(max_w + 1);
            for i in 0..shift {
                v.push(x[i]);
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
    let c_base = (W_C_BASE + lane) * 64;

    let mut pp: Vec<Vec<u16>> = Vec::with_capacity(32);
    for k in 0..32 {
        let pp_off = *next_bit;
        *next_bit += 32;
        let bk = get_bit(row, b_base + k);
        let mut row_cols = Vec::with_capacity(32);
        for j in 0..32 {
            let aj = get_bit(row, a_base + j);
            set_bit(row, pp_off + j, aj & bk);
            row_cols.push((pp_off + j) as u16);
        }
        pp.push(row_cols);
    }

    let mut cur = pp;
    let mut shift = 1usize;
    for _level in 0..4 {
        let mut next = Vec::with_capacity(cur.len() / 2);
        for t in 0..(cur.len() / 2) {
            let sum = fill_add_shifted(row, next_bit, &cur[2 * t], &cur[2 * t + 1], shift, None);
            next.push(sum);
        }
        cur = next;
        shift <<= 1;
    }
    let c_cols: Vec<u16> = (0..64).map(|i| (c_base + i) as u16).collect();
    fill_add_shifted(row, next_bit, &cur[0], &cur[1], 16, Some(&c_cols));
}

/// Pack `events` into a power-of-two `flat_rows` buffer (`2^log_rows * 512` `u64` words).
pub fn pack_mul32_8_rows(events: &[Mul32x8Event], log_rows: usize) -> Vec<u64> {
    let t_m = 1usize << log_rows;
    assert!(events.len() <= t_m);
    let mut flat = vec![0u64; t_m * MUL32_8_ROW_WORDS];
    flat.par_chunks_exact_mut(MUL32_8_ROW_WORDS)
        .enumerate()
        .for_each(|(i, row)| {
            if let Some(ev) = events.get(i) {
                row[W_COPROC_CTRL] = 1u64 << BIT_COPROC_EN;
                row[W_COPROC_CID] = ev.call_id;
                row[W_A_BASE..W_B_BASE].copy_from_slice(&ev.a_words);
                row[W_B_BASE..W_C_BASE].copy_from_slice(&ev.b_words);
                row[W_C_BASE..W_C_BASE + 8].copy_from_slice(&ev.c_words);
                let mut next_bit = INTERNAL_START_BIT;
                for lane in 0..MUL32_8_LANES {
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
    use crate::precompile::{check_coproc_r1cs, pack_coproc_component, prove_coproc_bus, verify_coproc_bus};
    use crate::transcript::Transcript;

    #[test]
    fn mul32_8_r1cs_and_mosaic_end_to_end() {
        let spec = mul32_8_coproc_spec();
        let mut events = Vec::new();
        // Include edge cases: 0, 1, 2^28-1, u32::MAX * u32::MAX!
        events.push(Mul32x8Event::eval(
            1,
            [
                (0u64) | (1u64 << 32),
                (u32::MAX as u64) | ((268_369_920u64) << 32),
                (0x1234_5678u64) | ((0x9abc_def0u64) << 32),
                (0xffff_0001u64) | ((0x0fff_0000u64) << 32),
            ],
            [
                (u32::MAX as u64) | (1u64 << 32),
                (u32::MAX as u64) | ((268_369_920u64) << 32),
                (0x8765_4321u64) | ((0xfedc_ba98u64) << 32),
                (0x0001_ffffu64) | ((0x0ffe_e000u64) << 32),
            ],
        ));
        for c in 2..9u64 {
            let a = [
                c.wrapping_mul(0x9e37_79b9_7f4a_7c15),
                c.wrapping_mul(0x517c_c1b7_2722_0a95),
                c ^ 0xdead_beef_cafe_babe,
                c.wrapping_add(0x0fff_0001_0ffe_e001),
            ];
            let b = [
                c.wrapping_mul(0x2545_f491_4f6c_dd1d),
                c ^ 0x0123_4567_89ab_cdef,
                c.wrapping_mul(0xfedc_ba98_7654_3210),
                0xffff_ffff_ffff_ffff ^ c,
            ];
            events.push(Mul32x8Event::eval(c, a, b));
        }

        let log_rows = 4;
        let flat = pack_mul32_8_rows(&events, log_rows);
        check_coproc_r1cs(&spec, &flat).unwrap();

        let layout = MosaicLayout::from_log_bits(&[log_rows + spec.row_log_bits]).unwrap();
        let mut packed = vec![Gf128::ZERO; layout.packed_len()];
        pack_coproc_component(&spec, &flat, log_rows, &mut packed);
        let committed = commit_mosaic(layout.clone(), packed).unwrap();

        let mut tp = Transcript::new(b"mul32-8-test");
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
        let mut tv = Transcript::new(b"mul32-8-test");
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

        // Tampering ANY output bit MUST fail R1CS!
        let mut bad_flat = flat.clone();
        bad_flat[W_C_BASE + 3] ^= 1 << 17;
        assert!(check_coproc_r1cs(&spec, &bad_flat).is_err());

        // Tampering an inactive padding row MUST fail R1CS!
        let mut bad_pad = flat;
        bad_pad[12 * MUL32_8_ROW_WORDS + W_C_BASE] ^= 1;
        assert!(check_coproc_r1cs(&spec, &bad_pad).is_err());
    }
}
