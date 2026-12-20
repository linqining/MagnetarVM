//! Native BLAKE3 compression precompile (`SYS_BLAKE3_COMPRESS = 0x0108`).
//!
//! Uses 3-input Carry-Save Adders (CSA) inside the 56 G-function calls of the
//! 7-round BLAKE3 permutation to pack an entire compression (supporting both
//! 8-word chaining value and full 16-word XOF output) into:
//! - **`22,832 <= 32,768` (`2^15`) witness bits** (`512` `u64` words/call)
//! - **`10,416 <= 16,384` (`2^14`) `s1` (`F_2`) rows**
//! - **`100 <= 128` (`2^7`) `s2` (`GF(2^128)`) rows**

use crate::bus::TAG_BLAKE3;
use crate::field::Gf128;
use crate::precompile::{
    CoprocSpec, PrecompileKind, BIT_COPROC_EN, W_COPROC_CID, W_COPROC_CTRL,
};
use crate::rv64i::SparseRow;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

pub const BLAKE3_ROW_LOG_BITS: usize = 15; // 32,768 bits = 512 x u64
pub const BLAKE3_ROW_WORDS: usize = 512;

pub const BLAKE3_IV: [u32; 8] = [
    0x6A09_E667,
    0xBB67_AE85,
    0x3C6E_F372,
    0xA54F_F53A,
    0x510E_527F,
    0x9B05_688C,
    0x1F83_D9AB,
    0x5BE0_CD19,
];

const MSG_PERMUTATION: [usize; 16] = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Blake3Event {
    pub call_id: u64,
    /// Initial 16-word BLAKE3 state `[cv[0..8], IV[0..4], t_lo, t_hi, block_len, flags]`
    /// packed as 8 LE `u64` words from `[a0..a0+64)`.
    pub state_in: [u64; 8],
    /// 16-word message block `m[0..16]` packed as 8 LE `u64` words from `[a1..a1+64)`.
    pub block_in: [u64; 8],
    /// Full 16-word BLAKE3 compression output (`out[0..8] = s[0..8]^s[8..16]`,
    /// `out[8..16] = s[8..16]^init[0..8]`) written back to `[a0..a0+64)`.
    pub state_out: [u64; 8],
}

impl Blake3Event {
    #[inline]
    fn g(state: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, mx: u32, my: u32) {
        state[a] = state[a].wrapping_add(state[b]).wrapping_add(mx);
        state[d] = (state[d] ^ state[a]).rotate_right(16);
        state[c] = state[c].wrapping_add(state[d]);
        state[b] = (state[b] ^ state[c]).rotate_right(12);
        state[a] = state[a].wrapping_add(state[b]).wrapping_add(my);
        state[d] = (state[d] ^ state[a]).rotate_right(8);
        state[c] = state[c].wrapping_add(state[d]);
        state[b] = (state[b] ^ state[c]).rotate_right(7);
    }

    /// Standard 7-round BLAKE3 compression function taking full 16-word initial state `init`
    /// and 16-word LE message block `m`, returning the full 16-word XOF/CV output.
    pub fn compress_words(init: &[u32; 16], block: &[u32; 16]) -> [u32; 16] {
        let mut s = *init;
        let mut m = *block;
        for round in 0..7 {
            Self::g(&mut s, 0, 4, 8, 12, m[0], m[1]);
            Self::g(&mut s, 1, 5, 9, 13, m[2], m[3]);
            Self::g(&mut s, 2, 6, 10, 14, m[4], m[5]);
            Self::g(&mut s, 3, 7, 11, 15, m[6], m[7]);
            Self::g(&mut s, 0, 5, 10, 15, m[8], m[9]);
            Self::g(&mut s, 1, 6, 11, 12, m[10], m[11]);
            Self::g(&mut s, 2, 7, 8, 13, m[12], m[13]);
            Self::g(&mut s, 3, 4, 9, 14, m[14], m[15]);
            if round < 6 {
                let mut next_m = [0u32; 16];
                for i in 0..16 {
                    next_m[i] = m[MSG_PERMUTATION[i]];
                }
                m = next_m;
            }
        }
        let mut out = [0u32; 16];
        for i in 0..8 {
            out[i] = s[i] ^ s[i + 8];
            out[i + 8] = s[i + 8] ^ init[i];
        }
        out
    }

    pub fn eval(call_id: u64, state_in: [u64; 8], block_in: [u64; 8]) -> Self {
        let mut init = [0u32; 16];
        let mut block = [0u32; 16];
        for i in 0..8 {
            init[2 * i] = state_in[i] as u32;
            init[2 * i + 1] = (state_in[i] >> 32) as u32;
            block[2 * i] = block_in[i] as u32;
            block[2 * i + 1] = (block_in[i] >> 32) as u32;
        }
        let out = Self::compress_words(&init, &block);
        let mut state_out = [0u64; 8];
        for i in 0..8 {
            state_out[i] = (out[2 * i] as u64) | ((out[2 * i + 1] as u64) << 32);
        }
        Self {
            call_id,
            state_in,
            block_in,
            state_out,
        }
    }
}

type BitExpr = Vec<u16>;
type Word32Expr = [BitExpr; 32];

#[inline]
fn col_word32(start_col: usize) -> Word32Expr {
    core::array::from_fn(|b| vec![(start_col + b) as u16])
}

fn xor_expr(a: &[u16], b: &[u16]) -> BitExpr {
    let mut out = Vec::with_capacity(a.len() + b.len());
    out.extend_from_slice(a);
    out.extend_from_slice(b);
    out.sort_unstable();
    let mut dedup: Vec<u16> = Vec::with_capacity(out.len());
    for v in out {
        if dedup.last() == Some(&v) {
            dedup.pop();
        } else {
            dedup.push(v);
        }
    }
    dedup
}

fn rotr_w32(w: &Word32Expr, r: usize) -> Word32Expr {
    core::array::from_fn(|b| w[(b + r) & 31].clone())
}

fn xor2_w32(a: &Word32Expr, b: &Word32Expr) -> Word32Expr {
    core::array::from_fn(|i| xor_expr(&a[i], &b[i]))
}

fn xor3_w32(a: &Word32Expr, b: &Word32Expr, c: &Word32Expr) -> Word32Expr {
    core::array::from_fn(|i| xor_expr(&xor_expr(&a[i], &b[i]), &c[i]))
}

#[inline]
fn to_terms_f2(expr: &[u16]) -> Vec<(u16, Gf128)> {
    expr.iter().map(|&c| (c, Gf128::ONE)).collect()
}

/// Packs 4 x 32-bit linear equality checks into a single 128-bit `s2` row (`1 * sum = 0`).
struct Blake3Builder {
    next_bit: usize,
    col_c1: u16,
    s1: Vec<SparseRow>,
    s2: Vec<SparseRow>,
    s2_pending_terms: Vec<(u16, Gf128)>,
    s2_pending_slots: usize,
}

impl Blake3Builder {
    fn new(start_bit: usize, col_c1: u16) -> Self {
        Self {
            next_bit: start_bit,
            col_c1,
            s1: Vec::with_capacity(11_000),
            s2: Vec::with_capacity(128),
            s2_pending_terms: Vec::with_capacity(512),
            s2_pending_slots: 0,
        }
    }

    fn alloc_bits(&mut self, n: usize) -> usize {
        let off = self.next_bit;
        self.next_bit += n;
        assert!(self.next_bit <= (1usize << BLAKE3_ROW_LOG_BITS));
        off
    }

    fn alloc_word32(&mut self) -> (usize, Word32Expr) {
        let off = self.alloc_bits(32);
        (off, col_word32(off))
    }

    fn push_s2_zero_w32(&mut self, diff: &Word32Expr) {
        let base_bit = self.s2_pending_slots * 32;
        for i in 0..32 {
            let coeff = Gf128(1u128 << (base_bit + i));
            for &col in &diff[i] {
                self.s2_pending_terms.push((col, coeff));
            }
        }
        self.s2_pending_slots += 1;
        if self.s2_pending_slots == 4 {
            self.flush_s2();
        }
    }

    fn flush_s2(&mut self) {
        if self.s2_pending_slots == 0 {
            return;
        }
        let mut terms = core::mem::take(&mut self.s2_pending_terms);
        terms.sort_unstable_by_key(|&(c, _)| c);
        let mut merged: Vec<(u16, Gf128)> = Vec::with_capacity(terms.len());
        for (c, v) in terms {
            if let Some(last) = merged.last_mut() {
                if last.0 == c {
                    last.1 += v;
                    continue;
                }
            }
            merged.push((c, v));
        }
        merged.retain(|&(_, v)| !v.is_zero());
        self.s2.push(SparseRow {
            a: vec![(self.col_c1, Gf128::ONE)],
            b: merged,
            c: Vec::new(),
        });
        self.s2_pending_slots = 0;
    }

    fn emit_csa(&mut self, x: &Word32Expr, y: &Word32Expr, z: &Word32Expr) -> (Word32Expr, Word32Expr) {
        let u = xor3_w32(x, y, z);
        let v_off = self.alloc_bits(31);
        for i in 0..31 {
            let a = xor_expr(&x[i], &y[i]);
            let b = xor_expr(&z[i], &x[i]);
            let c = xor_expr(&x[i], &[(v_off + i) as u16]);
            self.s1.push(SparseRow {
                a: to_terms_f2(&a),
                b: to_terms_f2(&b),
                c: to_terms_f2(&c),
            });
        }
        let mut v_shifted: Word32Expr = core::array::from_fn(|_| Vec::new());
        for i in 1..32 {
            v_shifted[i] = vec![(v_off + i - 1) as u16];
        }
        (u, v_shifted)
    }

    fn emit_ripple_add(&mut self, x: &Word32Expr, y: &Word32Expr) -> Word32Expr {
        let car_off = self.alloc_bits(31);
        let (_, out) = self.alloc_word32();
        for i in 0..31 {
            let cin_val = (car_off + i).saturating_sub(1) as u16;
            let cin_col: &[u16] = if i == 0 {
                &[]
            } else {
                core::slice::from_ref(&cin_val)
            };
            let a = xor_expr(&x[i], cin_col);
            let b = xor_expr(&y[i], cin_col);
            let c = xor_expr(&[(car_off + i) as u16], cin_col);
            self.s1.push(SparseRow {
                a: to_terms_f2(&a),
                b: to_terms_f2(&b),
                c: to_terms_f2(&c),
            });
        }
        let diff: Word32Expr = core::array::from_fn(|i| {
            let cin_val = (car_off + i).saturating_sub(1) as u16;
            let cin_col: &[u16] = if i == 0 {
                &[]
            } else {
                core::slice::from_ref(&cin_val)
            };
            xor_expr(&xor_expr(&out[i], &x[i]), &xor_expr(&y[i], cin_col))
        });
        self.push_s2_zero_w32(&diff);
        out
    }

    fn emit_add3(&mut self, x: &Word32Expr, y: &Word32Expr, z: &Word32Expr) -> Word32Expr {
        let (u, v) = self.emit_csa(x, y, z);
        self.emit_ripple_add(&u, &v)
    }

    fn materialize_w32(&mut self, expr: &Word32Expr) -> Word32Expr {
        let (_, out) = self.alloc_word32();
        let diff = xor2_w32(&out, expr);
        self.push_s2_zero_w32(&diff);
        out
    }

    fn emit_g(
        &mut self,
        v: &mut [Word32Expr; 16],
        a: usize,
        b: usize,
        c: usize,
        d: usize,
        mx: &Word32Expr,
        my: &Word32Expr,
    ) {
        let a1 = self.emit_add3(&v[a], &v[b], mx);
        let d1 = rotr_w32(&xor2_w32(&v[d], &a1), 16);
        let c1 = self.emit_ripple_add(&v[c], &d1);
        let b1 = rotr_w32(&xor2_w32(&v[b], &c1), 12);
        let a2 = self.emit_add3(&a1, &b1, my);
        let d2 = self.materialize_w32(&rotr_w32(&xor2_w32(&d1, &a2), 8));
        let c2 = self.emit_ripple_add(&c1, &d2);
        let b2 = self.materialize_w32(&rotr_w32(&xor2_w32(&b1, &c2), 7));
        v[a] = a2;
        v[b] = b2;
        v[c] = c2;
        v[d] = d2;
    }
}

/// Build the static Dual-R1CS + GKR-Bus schema for `SYS_BLAKE3_COMPRESS`.
///
/// Witness word layout (`0..512` `u64` words = `32,768` bits):
/// - `w[0]`     : `CTRL` (bit 0 = `en`)
/// - `w[1]`     : `CID` (call_id)
/// - `w[2..10]` : `state_in` (`16 x u32` LE, IN beats `0..8`)
/// - `w[10..18]`: `block_in` (`16 x u32` LE, IN beats `8..16`)
/// - `w[18..26]`: `state_out` (`16 x u32` LE, OUT beats `0..8`)
/// - `bits 1664..22832`: 56 G-calls (`378` bits each = `21,168` bits)
/// Cached static `CoprocSpec` for `SYS_BLAKE3_COMPRESS`.
pub fn blake3_coproc_spec_cached() -> &'static CoprocSpec {
    static CACHE: std::sync::OnceLock<CoprocSpec> = std::sync::OnceLock::new();
    CACHE.get_or_init(blake3_coproc_spec)
}

pub fn blake3_coproc_spec() -> CoprocSpec {
    let row_bits = 1usize << BLAKE3_ROW_LOG_BITS;
    let c1 = row_bits as u16;
    let col_en = (W_COPROC_CTRL * 64 + BIT_COPROC_EN) as u16;

    let init_state: [Word32Expr; 16] = core::array::from_fn(|i| col_word32(2 * 64 + i * 32));
    let mut m: [Word32Expr; 16] = core::array::from_fn(|i| col_word32(10 * 64 + i * 32));
    let out_words: [Word32Expr; 16] = core::array::from_fn(|i| col_word32(18 * 64 + i * 32));

    let mut b = Blake3Builder::new(26 * 64, c1);
    let mut v = init_state.clone();
    for round in 0..7 {
        b.emit_g(&mut v, 0, 4, 8, 12, &m[0], &m[1]);
        b.emit_g(&mut v, 1, 5, 9, 13, &m[2], &m[3]);
        b.emit_g(&mut v, 2, 6, 10, 14, &m[4], &m[5]);
        b.emit_g(&mut v, 3, 7, 11, 15, &m[6], &m[7]);
        b.emit_g(&mut v, 0, 5, 10, 15, &m[8], &m[9]);
        b.emit_g(&mut v, 1, 6, 11, 12, &m[10], &m[11]);
        b.emit_g(&mut v, 2, 7, 8, 13, &m[12], &m[13]);
        b.emit_g(&mut v, 3, 4, 9, 14, &m[14], &m[15]);
        if round < 6 {
            let next_m: [Word32Expr; 16] = core::array::from_fn(|i| m[MSG_PERMUTATION[i]].clone());
            m = next_m;
        }
    }

    // Final 16-word XOF/CV output equations:
    // out[i] = v[i] ^ v[i + 8], out[i + 8] = v[i + 8] ^ init[i]
    for i in 0..8 {
        let diff_lo = xor3_w32(&out_words[i], &v[i], &v[i + 8]);
        b.push_s2_zero_w32(&diff_lo);
    }
    for i in 0..8 {
        let diff_hi = xor3_w32(&out_words[i + 8], &v[i + 8], &init_state[i]);
        b.push_s2_zero_w32(&diff_hi);
    }
    b.flush_s2();

    // Inactive-row guards: `(1 ^ en) * io_words == 0` for all 24 I/O u64 words (`w[2..26]`, 12 rows).
    let inactive = vec![(c1, Gf128::ONE), (col_en, Gf128::ONE)];
    for pair in 0..12usize {
        let start_w = 2 + 2 * pair;
        let mut b_terms = Vec::with_capacity(128);
        for bit in 0..128usize {
            b_terms.push(((start_w * 64 + bit) as u16, Gf128(1u128 << bit)));
        }
        b.s2.push(SparseRow {
            a: inactive.clone(),
            b: b_terms,
            c: Vec::new(),
        });
    }

    debug_assert_eq!(b.next_bit, 22_832);
    debug_assert_eq!(b.s1.len(), 10_416);
    debug_assert_eq!(b.s2.len(), 100);

    CoprocSpec {
        kind: PrecompileKind::Blake3,
        tag: TAG_BLAKE3,
        row_log_bits: BLAKE3_ROW_LOG_BITS,
        bus_col_log_bits: 11, // 2048 bits = 32 words >= 26 I/O words
        s1_log_rows: 14, // 16,384 >= 10,416
        s2_log_rows: 7,  // 128 >= 100
        s1_rows: b.s1,
        s2_rows: b.s2,
        s1_wide: Vec::new(),
        s2_wide: Vec::new(),
        in_log_beats: 4,
        in_beat_valid: vec![1u8; 16],
        in_beat_word_cols: (2..18).map(Some).collect(),
        out_log_beats: 3,
        out_beat_valid: vec![1u8; 8],
        out_beat_word_cols: (18..26).map(Some).collect(),
        flat_s1: std::sync::Arc::new(std::sync::OnceLock::new()),
        flat_s2: std::sync::Arc::new(std::sync::OnceLock::new()),
    }
}

#[inline(always)]
fn write_bits(w: &mut [u64], start_bit: usize, val: u64, nbits: usize) {
    let mut v = val;
    for i in 0..nbits {
        let bit = start_bit + i;
        if (v & 1) != 0 {
            w[bit >> 6] |= 1u64 << (bit & 63);
        }
        v >>= 1;
    }
}

#[inline]
fn csa32_carry(x: u32, y: u32, z: u32) -> (u32, u32) {
    let u = x ^ y ^ z;
    let maj = (x & y) | (x & z) | (y & z);
    (u, maj)
}

#[inline]
fn ripple32(x: u32, y: u32) -> (u32, u32) {
    let mut car = 0u32;
    let mut c = 0u32;
    for i in 0..31 {
        let xi = (x >> i) & 1;
        let yi = (y >> i) & 1;
        c = (xi & yi) | (xi & c) | (yi & c);
        car |= c << i;
    }
    (x.wrapping_add(y), car)
}

/// Populate one 512-word (`32,768`-bit) witness row for a single `Blake3Event`.
pub fn pack_blake3_row(ev: &Blake3Event, w: &mut [u64]) {
    debug_assert_eq!(w.len(), BLAKE3_ROW_WORDS);
    w.fill(0);
    w[W_COPROC_CTRL] = 1u64 << BIT_COPROC_EN;
    w[W_COPROC_CID] = ev.call_id;
    w[2..10].copy_from_slice(&ev.state_in);
    w[10..18].copy_from_slice(&ev.block_in);
    w[18..26].copy_from_slice(&ev.state_out);

    let mut v = [0u32; 16];
    let mut m = [0u32; 16];
    for i in 0..8 {
        v[2 * i] = ev.state_in[i] as u32;
        v[2 * i + 1] = (ev.state_in[i] >> 32) as u32;
        m[2 * i] = ev.block_in[i] as u32;
        m[2 * i + 1] = (ev.block_in[i] >> 32) as u32;
    }

    let mut pos = 26 * 64usize;
    let emit_add3 = |x: u32, y: u32, z: u32, w: &mut [u64], pos: &mut usize| -> u32 {
        let (u, maj) = csa32_carry(x, y, z);
        write_bits(w, *pos, (maj & 0x7fff_ffff) as u64, 31);
        *pos += 31;
        let v_shifted = maj << 1;
        let (sum, car) = ripple32(u, v_shifted);
        write_bits(w, *pos, car as u64, 31);
        *pos += 31;
        write_bits(w, *pos, sum as u64, 32);
        *pos += 32;
        sum
    };
    let emit_add2 = |x: u32, y: u32, w: &mut [u64], pos: &mut usize| -> u32 {
        let (sum, car) = ripple32(x, y);
        write_bits(w, *pos, car as u64, 31);
        *pos += 31;
        write_bits(w, *pos, sum as u64, 32);
        *pos += 32;
        sum
    };

    for round in 0..7 {
        let g_calls: [(usize, usize, usize, usize, u32, u32); 8] = [
            (0, 4, 8, 12, m[0], m[1]),
            (1, 5, 9, 13, m[2], m[3]),
            (2, 6, 10, 14, m[4], m[5]),
            (3, 7, 11, 15, m[6], m[7]),
            (0, 5, 10, 15, m[8], m[9]),
            (1, 6, 11, 12, m[10], m[11]),
            (2, 7, 8, 13, m[12], m[13]),
            (3, 4, 9, 14, m[14], m[15]),
        ];
        for (a, b, c, d, mx, my) in g_calls {
            let a1 = emit_add3(v[a], v[b], mx, w, &mut pos);
            let d1 = (v[d] ^ a1).rotate_right(16);
            let c1 = emit_add2(v[c], d1, w, &mut pos);
            let b1 = (v[b] ^ c1).rotate_right(12);
            let a2 = emit_add3(a1, b1, my, w, &mut pos);
            let d2 = (d1 ^ a2).rotate_right(8);
            write_bits(w, pos, d2 as u64, 32);
            pos += 32;
            let c2 = emit_add2(c1, d2, w, &mut pos);
            let b2 = (b1 ^ c2).rotate_right(7);
            write_bits(w, pos, b2 as u64, 32);
            pos += 32;
            v[a] = a2;
            v[b] = b2;
            v[c] = c2;
            v[d] = d2;
        }
        if round < 6 {
            let mut next_m = [0u32; 16];
            for i in 0..16 {
                next_m[i] = m[MSG_PERMUTATION[i]];
            }
            m = next_m;
        }
    }
    debug_assert_eq!(pos, 22_832);
}

/// Pack `events` into `2^log_rows` flat witness rows (`2^log_rows * 512` `u64`s).
pub fn pack_blake3_rows(events: &[Blake3Event], log_rows: usize) -> Vec<u64> {
    let t_m = 1usize << log_rows;
    assert!(events.len() <= t_m);
    let mut flat = vec![0u64; t_m * BLAKE3_ROW_WORDS];
    flat.par_chunks_mut(BLAKE3_ROW_WORDS)
        .zip(events.par_iter())
        .for_each(|(row, ev)| pack_blake3_row(ev, row));
    flat
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::precompile::check_coproc_r1cs;
    use crate::mosaic::{commit_mosaic, open_mosaic, verify_mosaic, MosaicLayout};
    use crate::precompile::{pack_coproc_component, prove_coproc_bus, verify_coproc_bus};
    use crate::transcript::Transcript;

    fn blake3_single_block_hash(msg: &[u8]) -> [u8; 32] {
        assert!(msg.len() <= 64);
        let mut init = [0u32; 16];
        init[..8].copy_from_slice(&BLAKE3_IV);
        init[8..12].copy_from_slice(&BLAKE3_IV[..4]);
        init[12] = 0; // counter_lo
        init[13] = 0; // counter_hi
        init[14] = msg.len() as u32;
        init[15] = 1 | 2 | 8; // CHUNK_START | CHUNK_END | ROOT

        let mut blk = [0u8; 64];
        blk[..msg.len()].copy_from_slice(msg);
        let mut state_in = [0u64; 8];
        let mut block_in = [0u64; 8];
        for i in 0..8 {
            state_in[i] = (init[2 * i] as u64) | ((init[2 * i + 1] as u64) << 32);
            block_in[i] = u64::from_le_bytes(blk[i * 8..(i + 1) * 8].try_into().unwrap());
        }
        let ev = Blake3Event::eval(1, state_in, block_in);
        let mut out = [0u8; 32];
        for i in 0..4 {
            out[i * 8..(i + 1) * 8].copy_from_slice(&ev.state_out[i].to_le_bytes());
        }
        out
    }

    #[test]
    fn blake3_official_vectors_r1cs_mosaic_and_tamper() {
        let spec = blake3_coproc_spec();
        assert_eq!(spec.s1_rows.len(), 10_416);
        assert_eq!(spec.s2_rows.len(), 100);

        // Official BLAKE3 test vectors: "" and "abc"
        let empty = blake3_single_block_hash(b"");
        let expected_empty: [u8; 32] = [
            0xaf, 0x13, 0x49, 0xb9, 0xf5, 0xf9, 0xa1, 0xa6, 0xa0, 0x40, 0x4d, 0xea, 0x36, 0xdc,
            0xc9, 0x49, 0x9b, 0xcb, 0x25, 0xc9, 0xad, 0xc1, 0x12, 0xb7, 0xcc, 0x9a, 0x93, 0xca,
            0xe4, 0x1f, 0x32, 0x62,
        ];
        assert_eq!(empty, expected_empty, "BLAKE3(\"\") official vector mismatch");

        let abc = blake3_single_block_hash(b"abc");
        let expected_abc: [u8; 32] = [
            0x64, 0x37, 0xb3, 0xac, 0x38, 0x46, 0x51, 0x33, 0xff, 0xb6, 0x3b, 0x75, 0x27, 0x3a,
            0x8d, 0xb5, 0x48, 0xc5, 0x58, 0x46, 0x5d, 0x79, 0xdb, 0x03, 0xfd, 0x35, 0x9c, 0x6c,
            0xd5, 0xbd, 0x9d, 0x85,
        ];
        assert_eq!(abc, expected_abc, "BLAKE3(\"abc\") official vector mismatch");

        // Pack 3 active events + 13 inactive rows into 2^4 = 16 rows
        let mut init_abc = [0u32; 16];
        init_abc[..8].copy_from_slice(&BLAKE3_IV);
        init_abc[8..12].copy_from_slice(&BLAKE3_IV[..4]);
        init_abc[14] = 3;
        init_abc[15] = 11;
        let state_abc: [u64; 8] = core::array::from_fn(|i| {
            (init_abc[2 * i] as u64) | ((init_abc[2 * i + 1] as u64) << 32)
        });
        let mut block_abc = [0u64; 8];
        block_abc[0] = 0x0063_6261;

        let ev0 = Blake3Event::eval(1, state_abc, block_abc);
        let ev1 = Blake3Event::eval(2, ev0.state_out, [0xdead_beef_cafe_babe; 8]);
        let ev2 = Blake3Event::eval(3, [u64::MAX; 8], [0x0123_4567_89ab_cdef; 8]);

        let log_rows = 4;
        let flat = pack_blake3_rows(&[ev0, ev1, ev2], log_rows);
        check_coproc_r1cs(&spec, &flat).expect("BLAKE3 Dual-R1CS failed");

        // Adversarial tamper: flipping any output bit or inactive word must fail R1CS!
        let mut bad_out = flat.clone();
        bad_out[18] ^= 1;
        assert!(check_coproc_r1cs(&spec, &bad_out).is_err());
        let mut bad_inactive = flat.clone();
        bad_inactive[3 * BLAKE3_ROW_WORDS + 2] = 1;
        assert!(check_coproc_r1cs(&spec, &bad_inactive).is_err());

        // End-to-end CoprocBus + MosaicPCS roundtrip
        let layout = MosaicLayout::from_log_bits(&[spec.row_log_bits + log_rows]).unwrap();
        let mut packed = vec![Gf128::ZERO; layout.packed_len()];
        pack_coproc_component(&spec, &flat, log_rows, &mut packed);
        let committed = commit_mosaic(layout.clone(), packed).unwrap();
        let cm = committed.commitment();

        let mut pt = Transcript::new(b"test-blake3-coproc");
        let r_in = pt.challenge_vec(6);
        let beta_in: [Gf128; 4] = pt.challenge_vec(4).try_into().unwrap();
        let gamma_in = pt.challenge_gf128();
        let r_out = pt.challenge_vec(6);
        let beta_out: [Gf128; 4] = pt.challenge_vec(4).try_into().unwrap();
        let gamma_out = pt.challenge_gf128();

        let (proof, claims) = prove_coproc_bus(
            &spec, 0, &flat, log_rows, &r_in, &beta_in, gamma_in, &r_out, &beta_out, gamma_out,
            &mut pt,
        );
        let mproof = open_mosaic(committed, &claims, &mut pt).unwrap();

        let mut vt = Transcript::new(b"test-blake3-coproc");
        let vr_in = vt.challenge_vec(6);
        let vbeta_in: [Gf128; 4] = vt.challenge_vec(4).try_into().unwrap();
        let vgamma_in = vt.challenge_gf128();
        let vr_out = vt.challenge_vec(6);
        let vbeta_out: [Gf128; 4] = vt.challenge_vec(4).try_into().unwrap();
        let vgamma_out = vt.challenge_gf128();

        let (in_root, out_root, vclaims) = verify_coproc_bus(
            &spec, 0, &vr_in, &vbeta_in, vgamma_in, &vr_out, &vbeta_out, vgamma_out, &proof,
            &mut vt,
        )
        .unwrap();
        assert_eq!(in_root, proof.in_bus.gp_proof.root_prod);
        assert_eq!(out_root, proof.out_bus.gp_proof.root_prod);
        verify_mosaic(&layout, &cm, &vclaims, &mproof, &mut vt).unwrap();
    }
}
