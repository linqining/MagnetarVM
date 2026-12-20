//! Native 256-bit unsigned modular multiplication precompile (`SYS_UINT256_MODMUL = 0x0109`).
//!
//! Computes `r = (a * b) mod m` for 256-bit unsigned integers `a, b, m` (4 x `u64` LE limbs)
//! with `m > 0` and quotient `q = floor((a * b) / m) < 2^256` (always satisfied whenever
//! `a < m` or `b < m` — true for all secp256k1, P-256, Ed25519, and RSA modular operations).
//!
//! Soundness over `Z` (ZERO wrap-around possible):
//! 1. `prod_ab = a * b` (exact 512-bit unsigned product via 3-level pure-unsigned Karatsuba)
//! 2. `prod_qm = q * m` (exact 512-bit unsigned product via 3-level pure-unsigned Karatsuba)
//! 3. `prod_qm + r == prod_ab` with 512-bit unsigned `cout == 0` -> `q * m + r = a * b` in `Z`
//! 4. `r + diff + en == m` with 256-bit unsigned `cout == 0` -> when `en = 1`, `r < m` and `m >= 1`
//! 5. Inactive rows (`en = 0`): `(1 ^ en) * io_words == 0` forces `a = b = m = r = 0`
//!
//! Dimensions:
//! - `UINT256_ROW_LOG_BITS = 18` (`262,144` witness bits = `4,096` `u64` words/call)
//! - `s1_log_rows = 17` (`<= 131,072` `F_2` quadratic rows)
//! - `s2_log_rows = 10` (`<= 1,024` `GF(2^128)` 128-bit packed linear rows)

use crate::bus::TAG_UINT256;
use crate::field::Gf128;
use crate::precompile::{
    CoprocSpec, PrecompileKind, WideSparseRow, BIT_COPROC_EN, W_COPROC_CID, W_COPROC_CTRL,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

pub const UINT256_ROW_LOG_BITS: usize = 18; // 262,144 bits = 4,096 x u64
pub const UINT256_ROW_WORDS: usize = 4096;

pub const W_U256_A: usize = 2; // 4 x u64 (beats 0..4)
pub const W_U256_B: usize = 6; // 4 x u64 (beats 4..8)
pub const W_U256_M: usize = 10; // 4 x u64 (beats 8..12)
pub const W_U256_R: usize = 14; // 4 x u64 (OUT beats 0..4)
pub const W_U256_Q: usize = 18; // 4 x u64 (prover witness quotient)
pub const W_U256_DIFF: usize = 22; // 4 x u64 (`m - 1 - r` witness)
pub const U256_HEADER_WORDS: usize = 26;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Uint256Event {
    pub call_id: u64,
    pub a: [u64; 4],
    pub b: [u64; 4],
    pub m: [u64; 4],
    pub r: [u64; 4],
    pub q: [u64; 4],
}

/// Exact 256x256 -> 512-bit unsigned multiplication (8 x `u64` LE limbs).
pub fn mul_u256_wide(a: [u64; 4], b: [u64; 4]) -> [u64; 8] {
    let mut out = [0u64; 8];
    for i in 0..4 {
        let mut carry = 0u128;
        for j in 0..4 {
            let cur = (a[i] as u128) * (b[j] as u128) + (out[i + j] as u128) + carry;
            out[i + j] = cur as u64;
            carry = cur >> 64;
        }
        out[i + 4] = carry as u64;
    }
    out
}

/// Compare two 256-bit unsigned numbers (`a >= b`).
#[inline]
fn u256_ge(a: &[u64; 4], b: &[u64; 4]) -> bool {
    for i in (0..4).rev() {
        if a[i] != b[i] {
            return a[i] > b[i];
        }
    }
    true
}

/// Subtract `b` from `a` assuming `a >= b` (returns `a - b`).
#[inline]
fn u256_sub(a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
    let mut out = [0u64; 4];
    let mut borrow = 0u128;
    for i in 0..4 {
        let ai = a[i] as u128;
        let bi = (b[i] as u128) + borrow;
        if ai >= bi {
            out[i] = (ai - bi) as u64;
            borrow = 0;
        } else {
            out[i] = ((1u128 << 64) + ai - bi) as u64;
            borrow = 1;
        }
    }
    debug_assert_eq!(borrow, 0);
    out
}

/// Divide a 512-bit unsigned integer `num` by a non-zero 256-bit modulus `m`.
/// Returns `Some((q, r))` iff `m != 0` and `q < 2^256`, else `None`.
pub fn divmod_u512_by_u256(num: [u64; 8], m: [u64; 4]) -> Option<([u64; 4], [u64; 4])> {
    if m == [0; 4] {
        return None;
    }
    let hi = [num[4], num[5], num[6], num[7]];
    // `q < 2^256` iff `num < m * 2^256` iff `hi < m`!
    if u256_ge(&hi, &m) {
        return None;
    }
    // Binary long division over the 256 low bits starting with `rem = hi < m`.
    let mut rem = hi;
    let mut q = [0u64; 4];
    for bit_idx in (0..256).rev() {
        let in_bit = (num[bit_idx >> 6] >> (bit_idx & 63)) & 1;
        let carry_out = rem[3] >> 63;
        rem[3] = (rem[3] << 1) | (rem[2] >> 63);
        rem[2] = (rem[2] << 1) | (rem[1] >> 63);
        rem[1] = (rem[1] << 1) | (rem[0] >> 63);
        rem[0] = (rem[0] << 1) | in_bit;
        if carry_out != 0 || u256_ge(&rem, &m) {
            // Subtract `m` (wrapping on carry_out == 1 gives `(2^256 + rem) - m`).
            let mut borrow = 0u128;
            for i in 0..4 {
                let ai = rem[i] as u128;
                let bi = (m[i] as u128) + borrow;
                if ai >= bi {
                    rem[i] = (ai - bi) as u64;
                    borrow = 0;
                } else {
                    rem[i] = ((1u128 << 64) + ai - bi) as u64;
                    borrow = 1;
                }
            }
            debug_assert_eq!(borrow, carry_out as u128);
            q[bit_idx >> 6] |= 1u64 << (bit_idx & 63);
        }
    }
    Some((q, rem))
}

impl Uint256Event {
    /// Evaluate `(a * b) mod m`, returning `None` if `m == 0` or `floor(a*b/m) >= 2^256`.
    pub fn try_eval(call_id: u64, a: [u64; 4], b: [u64; 4], m: [u64; 4]) -> Option<Self> {
        let prod = mul_u256_wide(a, b);
        let (q, r) = divmod_u512_by_u256(prod, m)?;
        Some(Self {
            call_id,
            a,
            b,
            m,
            r,
            q,
        })
    }
}

/// Unified witness + R1CS builder guaranteeing bit-exact correspondence between
/// `uint256_coproc_spec()` and `pack_uint256_row()`.
struct U256Circuit<'a> {
    next_bit: usize,
    col_c1: u32,
    witness: Option<&'a mut [u64]>,
    s1: Option<Vec<WideSparseRow>>,
    s2: Option<Vec<WideSparseRow>>,
    s2_buf_terms: Vec<(u32, Gf128)>,
    s2_buf_bits: usize,
}

impl<'a> U256Circuit<'a> {
    fn for_spec() -> Self {
        Self {
            next_bit: U256_HEADER_WORDS * 64,
            col_c1: (1usize << UINT256_ROW_LOG_BITS) as u32,
            witness: None,
            s1: Some(Vec::with_capacity(131_072)),
            s2: Some(Vec::with_capacity(1024)),
            s2_buf_terms: Vec::with_capacity(512),
            s2_buf_bits: 0,
        }
    }

    #[inline(always)]
    fn alloc(&mut self, n: usize) -> u32 {
        let off = self.next_bit;
        self.next_bit += n;
        debug_assert!(self.next_bit <= (1usize << UINT256_ROW_LOG_BITS));
        off as u32
    }

    #[inline(always)]
    fn get_bit(&self, col: u32) -> u8 {
        if col == u32::MAX {
            return 0;
        }
        let c = col as usize;
        let w = self.witness.as_ref().unwrap();
        ((w[c >> 6] >> (c & 63)) & 1) as u8
    }

    #[inline(always)]
    fn set_bit(&mut self, col: u32, val: u8) {
        if val != 0 {
            let c = col as usize;
            let w = self.witness.as_mut().unwrap();
            w[c >> 6] |= 1u64 << (c & 63);
        }
    }

    #[inline(always)]
    fn push_s1(&mut self, a: Vec<(u32, Gf128)>, b: Vec<(u32, Gf128)>, c: Vec<(u32, Gf128)>) {
        if let Some(ref mut s1) = self.s1 {
            s1.push(WideSparseRow { a, b, c });
        }
    }

    /// Append one linear bit check `sum(cols) == 0` into the 128-bit `s2` accumulator.
    #[inline]
    fn push_s2_zero_bit(&mut self, cols: &[u32]) {
        if self.s2.is_none() {
            return;
        }
        if self.s2_buf_bits == 128 {
            self.flush_s2();
        }
        let coeff = Gf128(1u128 << self.s2_buf_bits);
        for &c in cols {
            if c != u32::MAX {
                self.s2_buf_terms.push((c, coeff));
            }
        }
        self.s2_buf_bits += 1;
    }

    fn flush_s2(&mut self) {
        if self.s2_buf_bits == 0 {
            return;
        }
        let Some(ref mut s2) = self.s2 else {
            return;
        };
        let mut terms = core::mem::take(&mut self.s2_buf_terms);
        terms.sort_unstable_by_key(|&(c, _)| c);
        let mut merged: Vec<(u32, Gf128)> = Vec::with_capacity(terms.len());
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
        s2.push(WideSparseRow {
            a: vec![(self.col_c1, Gf128::ONE)],
            b: merged,
            c: Vec::new(),
        });
        self.s2_buf_bits = 0;
    }

    /// Emit `x_bit & y_bit = out_bit` (`1` bit, `1` `s1` row).
    #[inline]
    fn emit_and(&mut self, x: u32, y: u32) -> u32 {
        let out = self.alloc(1);
        if self.witness.is_some() {
            let v = self.get_bit(x) & self.get_bit(y);
            self.set_bit(out, v);
        } else {
            self.push_s1(
                vec![(x, Gf128::ONE)],
                vec![(y, Gf128::ONE)],
                vec![(out, Gf128::ONE)],
            );
        }
        out
    }

    /// Emit full-adder carry gate: `(x ^ cin) * (y ^ cin) = cout ^ cin`.
    /// When `cout == u32::MAX`, enforces `cout == 0`!
    #[inline]
    fn emit_carry(&mut self, x: u32, y: u32, cin: u32, cout: u32) {
        if self.witness.is_some() {
            let xv = self.get_bit(x);
            let yv = self.get_bit(y);
            let cv = self.get_bit(cin);
            let next_c = (xv & yv) | (xv & cv) | (yv & cv);
            if cout == u32::MAX {
                debug_assert_eq!(next_c, 0, "unexpected overflow carry in U256Circuit");
            } else {
                self.set_bit(cout, next_c);
            }
            return;
        }
        // Specialize when x, y, or cin is statically zero (`u32::MAX`):
        // If two inputs are 0, cout is identically 0!
        let mut a = Vec::with_capacity(2);
        let mut b = Vec::with_capacity(2);
        let mut c = Vec::with_capacity(2);
        if x != u32::MAX {
            a.push((x, Gf128::ONE));
        }
        if cin != u32::MAX {
            a.push((cin, Gf128::ONE));
            b.push((cin, Gf128::ONE));
            c.push((cin, Gf128::ONE));
        }
        if y != u32::MAX {
            b.push((y, Gf128::ONE));
        }
        if cout != u32::MAX {
            c.push((cout, Gf128::ONE));
        }
        self.push_s1(a, b, c);
    }

    /// Unsigned ripple-carry addition `a + (b << shift) + cin`.
    /// - If `out_len == width` and `target == None`: allocates `width` sum bits, returns `out[0..width]`
    ///   with `cout` either placed as `out[width-1]` (when `keep_cout == true`) or forced to 0 (`keep_cout == false`).
    /// - If `target == Some(tgt)`: checks sum == `tgt` and forces final `cout == 0`!
    fn emit_add_general(
        &mut self,
        a: &[u32],
        b: &[u32],
        b_shift: usize,
        cin_init: u32,
        width: usize,
        keep_cout: bool,
        target: Option<&[u32]>,
    ) -> Vec<u32> {
        let sum_bits = if keep_cout { width - 1 } else { width };
        let out: Vec<u32> = match target {
            Some(tgt) => {
                debug_assert_eq!(tgt.len(), width);
                debug_assert!(!keep_cout);
                tgt.to_vec()
            }
            None => {
                let base = self.alloc(width);
                (0..width).map(|i| base + i as u32).collect()
            }
        };

        let mut cin = cin_init;
        for i in 0..sum_bits {
            let ai = if i < a.len() { a[i] } else { u32::MAX };
            let bi = if i >= b_shift && i - b_shift < b.len() {
                b[i - b_shift]
            } else {
                u32::MAX
            };

            let non_zero_inputs = (ai != u32::MAX) as usize
                + (bi != u32::MAX) as usize
                + (cin != u32::MAX) as usize;

            let next_c = if i + 1 == sum_bits && !keep_cout {
                // Enforce `cout == 0` on the final bit if >= 2 inputs can be non-zero!
                if non_zero_inputs >= 2 {
                    self.emit_carry(ai, bi, cin, u32::MAX);
                }
                u32::MAX
            } else if non_zero_inputs >= 2 {
                let c_col = if i + 1 == sum_bits && keep_cout {
                    out[width - 1]
                } else {
                    self.alloc(1)
                };
                self.emit_carry(ai, bi, cin, c_col);
                c_col
            } else {
                if i + 1 == sum_bits && keep_cout {
                    // Carry out is statically 0 -> enforce `out[width - 1] == 0`!
                    self.push_s2_zero_bit(&[out[width - 1]]);
                }
                u32::MAX
            };

            if self.witness.is_some() {
                let sum_bit = self.get_bit(ai) ^ self.get_bit(bi) ^ self.get_bit(cin);
                if target.is_some() {
                    debug_assert_eq!(sum_bit, self.get_bit(out[i]));
                } else {
                    self.set_bit(out[i], sum_bit);
                }
            } else {
                self.push_s2_zero_bit(&[out[i], ai, bi, cin]);
            }
            cin = next_c;
        }
        out
    }

    /// Exact unsigned schoolbook binary ripple-tree multiplication for small widths (`<= 36` bits).
    fn emit_schoolbook_mul(&mut self, x: &[u32], y: &[u32]) -> Vec<u32> {
        let wx = x.len();
        let wy = y.len();
        let mut rows: Vec<(usize, Vec<u32>)> = Vec::with_capacity(wy);
        for j in 0..wy {
            let mut row = Vec::with_capacity(wx);
            for i in 0..wx {
                row.push(self.emit_and(x[i], y[j]));
            }
            rows.push((j, row));
        }

        // Balanced binary reduction tree of unsigned additions.
        while rows.len() > 1 {
            let mut next = Vec::with_capacity((rows.len() + 1) / 2);
            let mut idx = 0usize;
            while idx + 1 < rows.len() {
                let (sh0, ref r0) = rows[idx];
                let (sh1, ref r1) = rows[idx + 1];
                let rel_shift = sh1 - sh0;
                // Max value of r0 + (r1 << rel_shift) fits in `(r1.len() + rel_shift).max(r0.len()) + 1` bits,
                // capped by exact `wx + wy - sh0` bits!
                let sum_w = ((r1.len() + rel_shift).max(r0.len()) + 1).min(wx + wy - sh0);
                // When `sum_w == r1.len() + rel_shift + 1` (not capped), the top bit is the carry-out.
                let natural_w = (r1.len() + rel_shift).max(r0.len()) + 1;
                let keep_cout = sum_w == natural_w;
                let sum = self.emit_add_general(r0, r1, rel_shift, u32::MAX, sum_w, keep_cout, None);
                next.push((sh0, sum));
                idx += 2;
            }
            if idx < rows.len() {
                next.push(rows[idx].clone());
            }
            rows = next;
        }
        let (sh, mut res) = rows.pop().unwrap();
        debug_assert_eq!(sh, 0);
        debug_assert_eq!(res.len(), wx + wy);
        res.truncate(wx + wy);
        res
    }

    /// Exact pure-unsigned recursive Karatsuba multiplier `x[0..w] * y[0..w] -> out[0..2w]`.
    fn emit_karatsuba_mul(&mut self, x: &[u32], y: &[u32]) -> Vec<u32> {
        let w = x.len();
        debug_assert_eq!(y.len(), w);
        if w <= 36 {
            return self.emit_schoolbook_mul(x, y);
        }

        let lo = w / 2;
        let hi = w - lo;
        let (x_lo, x_hi) = x.split_at(lo);
        let (y_lo, y_hi) = y.split_at(lo);

        // `sx = x_lo + x_hi` (`hi + 1` bits), `sy = y_lo + y_hi` (`hi + 1` bits)
        let sx = self.emit_add_general(x_lo, x_hi, 0, u32::MAX, hi + 1, true, None);
        let sy = self.emit_add_general(y_lo, y_hi, 0, u32::MAX, hi + 1, true, None);

        let p0 = self.emit_karatsuba_mul(x_lo, y_lo); // 2 * lo bits
        let p2 = self.emit_karatsuba_mul(x_hi, y_hi); // 2 * hi bits
        let p1 = self.emit_karatsuba_mul(&sx, &sy); // 2 * (hi + 1) bits

        // Pure-unsigned middle term `mid = p1 - p0 - p2` in `w + 1` bits:
        // Verified via `s02 = p0 + p2` (`2*hi + 1` bits) and `s02 + mid == p1` (`2*hi + 2` bits, `cout == 0`)!
        let s02 = self.emit_add_general(&p0, &p2, 0, u32::MAX, 2 * hi + 1, true, None);
        let mid_len = w + 1;
        let mid_base = self.alloc(mid_len);
        let mid: Vec<u32> = (0..mid_len).map(|i| mid_base + i as u32).collect();

        if self.witness.is_some() {
            // Compute witness `mid = p1 - s02` bit-by-bit (guaranteed non-negative & < 2^(w+1)).
            let mut borrow = 0i8;
            for i in 0..p1.len() {
                let p1i = self.get_bit(p1[i]) as i8;
                let s02i = if i < s02.len() {
                    self.get_bit(s02[i]) as i8
                } else {
                    0
                };
                let diff = p1i - s02i - borrow;
                let bit = (diff & 1) as u8;
                borrow = if diff < 0 { 1 } else { 0 };
                if i < mid_len {
                    self.set_bit(mid[i], bit);
                } else {
                    debug_assert_eq!(bit, 0);
                }
            }
            debug_assert_eq!(borrow, 0);
        }
        self.emit_add_general(&s02, &mid, 0, u32::MAX, p1.len(), false, Some(&p1));

        // Recombine `out = p0 + (mid << lo) + (p2 << (2 * lo))` in `2 * w` bits:
        // `p0` (`0..2*lo`) and `p2 << (2*lo)` (`2*lo..2*w`) are completely disjoint!
        let mut p02_hi = Vec::with_capacity(2 * w - lo);
        p02_hi.extend_from_slice(&p0[lo..]);
        p02_hi.extend_from_slice(&p2);
        let out_hi = self.emit_add_general(&p02_hi, &mid, 0, u32::MAX, 2 * w - lo, false, None);

        let mut out = Vec::with_capacity(2 * w);
        out.extend_from_slice(&p0[..lo]);
        out.extend_from_slice(&out_hi);
        out
    }

    fn run_full(&mut self) {
        let col_en = (W_COPROC_CTRL * 64 + BIT_COPROC_EN) as u32;
        let a_cols: Vec<u32> = (0..256).map(|i| (W_U256_A * 64 + i) as u32).collect();
        let b_cols: Vec<u32> = (0..256).map(|i| (W_U256_B * 64 + i) as u32).collect();
        let m_cols: Vec<u32> = (0..256).map(|i| (W_U256_M * 64 + i) as u32).collect();
        let r_cols: Vec<u32> = (0..256).map(|i| (W_U256_R * 64 + i) as u32).collect();
        let q_cols: Vec<u32> = (0..256).map(|i| (W_U256_Q * 64 + i) as u32).collect();
        let diff_cols: Vec<u32> = (0..256).map(|i| (W_U256_DIFF * 64 + i) as u32).collect();

        // 1. Exact 512-bit unsigned products `prod_ab = a * b` and `prod_qm = q * m`
        let prod_ab = self.emit_karatsuba_mul(&a_cols, &b_cols);
        let prod_qm = self.emit_karatsuba_mul(&q_cols, &m_cols);

        // 2. Exact 512-bit unsigned equality: `prod_qm + r == prod_ab` with `cout == 0`
        self.emit_add_general(&prod_qm, &r_cols, 0, u32::MAX, 512, false, Some(&prod_ab));

        // 3. Exact 256-bit unsigned inequality: `r + diff + en == m` with `cout == 0`
        //    When `en == 1`: proves `r < m` AND `m >= 1` over `Z`!
        self.emit_add_general(&r_cols, &diff_cols, 0, col_en, 256, false, Some(&m_cols));

        self.flush_s2();

        // 4. Inactive-row guards: `(1 ^ en) * io_words == 0` for `w[2..18]` (16 u64s = 8 s2 rows).
        if let Some(ref mut s2) = self.s2 {
            let inactive = vec![(self.col_c1, Gf128::ONE), (col_en, Gf128::ONE)];
            for pair in 0..8usize {
                let start_w = 2 + 2 * pair;
                let mut b_terms = Vec::with_capacity(128);
                for bit in 0..128usize {
                    b_terms.push(((start_w * 64 + bit) as u32, Gf128(1u128 << bit)));
                }
                s2.push(WideSparseRow {
                    a: inactive.clone(),
                    b: b_terms,
                    c: Vec::new(),
                });
            }
        }
    }
}

/// Cached static `CoprocSpec` for `SYS_UINT256_MODMUL`.
pub fn uint256_coproc_spec_cached() -> &'static CoprocSpec {
    static CACHE: std::sync::OnceLock<CoprocSpec> = std::sync::OnceLock::new();
    CACHE.get_or_init(uint256_coproc_spec)
}

/// Build the static Dual-R1CS + GKR-Bus schema for `SYS_UINT256_MODMUL`.
pub fn uint256_coproc_spec() -> CoprocSpec {
    let mut c = U256Circuit::for_spec();
    c.run_full();
    let s1_wide = c.s1.unwrap();
    let s2_wide = c.s2.unwrap();
    let s1_log_rows = s1_wide.len().next_power_of_two().max(8).trailing_zeros() as usize;
    let s2_log_rows = s2_wide.len().next_power_of_two().max(8).trailing_zeros() as usize;
    assert!(c.next_bit <= (1usize << UINT256_ROW_LOG_BITS));
    assert!(s1_log_rows <= 17, "s1_wide len {} > 2^17", s1_wide.len());
    assert!(s2_log_rows <= 10, "s2_wide len {} > 2^10", s2_wide.len());

    let mut in_beat_valid = vec![0u8; 16];
    let mut in_beat_word_cols = vec![None; 16];
    for i in 0..12 {
        in_beat_valid[i] = 1;
        in_beat_word_cols[i] = Some(W_U256_A + i);
    }

    CoprocSpec {
        kind: PrecompileKind::Uint256,
        tag: TAG_UINT256,
        row_log_bits: UINT256_ROW_LOG_BITS,
        bus_col_log_bits: 11, // 2048 bits = 32 words >= 18 I/O words
        s1_log_rows,
        s2_log_rows,
        s1_rows: Vec::new(),
        s2_rows: Vec::new(),
        s1_wide,
        s2_wide,
        in_log_beats: 4,
        in_beat_valid,
        in_beat_word_cols,
        out_log_beats: 2,
        out_beat_valid: vec![1u8; 4],
        out_beat_word_cols: (W_U256_R..W_U256_R + 4).map(Some).collect(),
        flat_s1: std::sync::Arc::new(std::sync::OnceLock::new()),
        flat_s2: std::sync::Arc::new(std::sync::OnceLock::new()),
    }
}

/// Compiled witness-generation opcode derived directly from `U256Circuit` so
/// 64-way bit-sliced packing is 100% guaranteed bit-exact with `uint256_coproc_spec()`.
#[derive(Clone, Copy)]
enum U256WitOp {
    /// `col[dst] = col[a] & col[b]`
    And { dst: u32, a: u32, b: u32 },
    /// `col[cout] = maj(col[a], col[b], col[c])`
    Carry { dst: u32, a: u32, b: u32, c: u32 },
    /// `col[dst] = col[a] ^ col[b] ^ col[c]`
    Xor3 { dst: u32, a: u32, b: u32, c: u32 },
    /// `diff = a - b - borrow` (`borrow` stored in `U256WitProg::borrow_reg`, reset by `SubStart`).
    SubStart,
    SubBit { dst: u32, a: u32, b: u32 },
}

struct U256WitCompiler {
    next_bit: usize,
    ops: Vec<U256WitOp>,
}

impl U256WitCompiler {
    fn new() -> Self {
        Self {
            next_bit: U256_HEADER_WORDS * 64,
            ops: Vec::with_capacity(300_000),
        }
    }

    #[inline(always)]
    fn alloc(&mut self, n: usize) -> u32 {
        let off = self.next_bit;
        self.next_bit += n;
        debug_assert!(self.next_bit <= (1usize << UINT256_ROW_LOG_BITS));
        off as u32
    }

    #[inline(always)]
    fn emit_and(&mut self, x: u32, y: u32) -> u32 {
        let out = self.alloc(1);
        self.ops.push(U256WitOp::And { dst: out, a: x, b: y });
        out
    }

    #[inline(always)]
    fn emit_carry(&mut self, x: u32, y: u32, cin: u32, cout: u32) {
        if cout != u32::MAX {
            self.ops.push(U256WitOp::Carry {
                dst: cout,
                a: x,
                b: y,
                c: cin,
            });
        }
    }

    fn emit_add_general(
        &mut self,
        a: &[u32],
        b: &[u32],
        b_shift: usize,
        cin_init: u32,
        width: usize,
        keep_cout: bool,
        target: Option<&[u32]>,
    ) -> (u32, usize) {
        let sum_bits = if keep_cout { width - 1 } else { width };
        let out_base = match target {
            Some(_) => u32::MAX,
            None => self.alloc(width),
        };
        let mut cin = cin_init;
        for i in 0..sum_bits {
            let ai = if i < a.len() { a[i] } else { u32::MAX };
            let bi = if i >= b_shift && i - b_shift < b.len() {
                b[i - b_shift]
            } else {
                u32::MAX
            };
            let non_zero_inputs = (ai != u32::MAX) as usize
                + (bi != u32::MAX) as usize
                + (cin != u32::MAX) as usize;
            let next_c = if i + 1 == sum_bits && !keep_cout {
                u32::MAX
            } else if non_zero_inputs >= 2 {
                let c_col = if i + 1 == sum_bits && keep_cout {
                    match target {
                        Some(tgt) => tgt[width - 1],
                        None => out_base + (width - 1) as u32,
                    }
                } else {
                    self.alloc(1)
                };
                self.emit_carry(ai, bi, cin, c_col);
                c_col
            } else {
                u32::MAX
            };
            if target.is_none() {
                self.ops.push(U256WitOp::Xor3 {
                    dst: out_base + i as u32,
                    a: ai,
                    b: bi,
                    c: cin,
                });
            }
            cin = next_c;
        }
        (out_base, width)
    }

    fn emit_schoolbook_mul(&mut self, x: &[u32], y: &[u32], out_buf: &mut Vec<u32>) {
        let wx = x.len();
        let wy = y.len();
        let mut flat: Vec<u32> = Vec::with_capacity(wx * wy * 2);
        let mut rows: Vec<(usize, usize, usize)> = Vec::with_capacity(wy);
        for j in 0..wy {
            let off = flat.len();
            let yj = y[j];
            for i in 0..wx {
                flat.push(self.emit_and(x[i], yj));
            }
            rows.push((j, off, wx));
        }

        let mut next_rows: Vec<(usize, usize, usize)> = Vec::with_capacity((wy + 1) / 2);
        let mut r0_tmp = Vec::with_capacity(wx + wy);
        let mut r1_tmp = Vec::with_capacity(wx + wy);
        while rows.len() > 1 {
            next_rows.clear();
            let mut idx = 0usize;
            while idx + 1 < rows.len() {
                let (sh0, off0, len0) = rows[idx];
                let (sh1, off1, len1) = rows[idx + 1];
                let rel_shift = sh1 - sh0;
                let natural_w = (len1 + rel_shift).max(len0) + 1;
                let sum_w = natural_w.min(wx + wy - sh0);
                let keep_cout = sum_w == natural_w;
                r0_tmp.clear();
                r0_tmp.extend_from_slice(&flat[off0..off0 + len0]);
                r1_tmp.clear();
                r1_tmp.extend_from_slice(&flat[off1..off1 + len1]);
                let (base, wlen) = self.emit_add_general(
                    &r0_tmp,
                    &r1_tmp,
                    rel_shift,
                    u32::MAX,
                    sum_w,
                    keep_cout,
                    None,
                );
                let off = flat.len();
                for k in 0..wlen {
                    flat.push(base + k as u32);
                }
                next_rows.push((sh0, off, wlen));
                idx += 2;
            }
            if idx < rows.len() {
                next_rows.push(rows[idx]);
            }
            core::mem::swap(&mut rows, &mut next_rows);
        }
        let (sh, off, len) = rows[0];
        debug_assert_eq!(sh, 0);
        debug_assert_eq!(len, wx + wy);
        out_buf.clear();
        out_buf.extend_from_slice(&flat[off..off + wx + wy]);
    }

    fn emit_karatsuba_mul(&mut self, x: &[u32], y: &[u32], out_buf: &mut Vec<u32>) {
        let w = x.len();
        debug_assert_eq!(y.len(), w);
        if w <= 36 {
            self.emit_schoolbook_mul(x, y, out_buf);
            return;
        }
        let lo = w / 2;
        let hi = w - lo;
        let (x_lo, x_hi) = x.split_at(lo);
        let (y_lo, y_hi) = y.split_at(lo);

        let (sx_b, sx_w) = self.emit_add_general(x_lo, x_hi, 0, u32::MAX, hi + 1, true, None);
        let sx: Vec<u32> = (0..sx_w).map(|i| sx_b + i as u32).collect();
        let (sy_b, sy_w) = self.emit_add_general(y_lo, y_hi, 0, u32::MAX, hi + 1, true, None);
        let sy: Vec<u32> = (0..sy_w).map(|i| sy_b + i as u32).collect();

        let mut p0 = Vec::with_capacity(2 * lo);
        self.emit_karatsuba_mul(x_lo, y_lo, &mut p0);
        let mut p2 = Vec::with_capacity(2 * hi);
        self.emit_karatsuba_mul(x_hi, y_hi, &mut p2);
        let mut p1 = Vec::with_capacity(2 * (hi + 1));
        self.emit_karatsuba_mul(&sx, &sy, &mut p1);

        let (s02_b, s02_w) = self.emit_add_general(&p0, &p2, 0, u32::MAX, 2 * hi + 1, true, None);
        let s02: Vec<u32> = (0..s02_w).map(|i| s02_b + i as u32).collect();
        let mid_len = w + 1;
        let mid_base = self.alloc(mid_len);
        let mid: Vec<u32> = (0..mid_len).map(|i| mid_base + i as u32).collect();

        self.ops.push(U256WitOp::SubStart);
        for i in 0..p1.len() {
            let s02i = if i < s02.len() { s02[i] } else { u32::MAX };
            let dst = if i < mid_len { mid[i] } else { u32::MAX };
            self.ops.push(U256WitOp::SubBit {
                dst,
                a: p1[i],
                b: s02i,
            });
        }
        self.emit_add_general(&s02, &mid, 0, u32::MAX, p1.len(), false, Some(&p1));

        let mut p02_hi = Vec::with_capacity(2 * w - lo);
        p02_hi.extend_from_slice(&p0[lo..]);
        p02_hi.extend_from_slice(&p2);
        let (out_hi_b, out_hi_w) =
            self.emit_add_general(&p02_hi, &mid, 0, u32::MAX, 2 * w - lo, false, None);

        out_buf.clear();
        out_buf.extend_from_slice(&p0[..lo]);
        for i in 0..out_hi_w {
            out_buf.push(out_hi_b + i as u32);
        }
    }

    fn compile() -> Vec<U256WitOp> {
        let mut c = Self::new();
        let col_en = (W_COPROC_CTRL * 64 + BIT_COPROC_EN) as u32;
        let a_cols: [u32; 256] = core::array::from_fn(|i| (W_U256_A * 64 + i) as u32);
        let b_cols: [u32; 256] = core::array::from_fn(|i| (W_U256_B * 64 + i) as u32);
        let m_cols: [u32; 256] = core::array::from_fn(|i| (W_U256_M * 64 + i) as u32);
        let r_cols: [u32; 256] = core::array::from_fn(|i| (W_U256_R * 64 + i) as u32);
        let q_cols: [u32; 256] = core::array::from_fn(|i| (W_U256_Q * 64 + i) as u32);
        let diff_cols: [u32; 256] = core::array::from_fn(|i| (W_U256_DIFF * 64 + i) as u32);

        let mut prod_ab = Vec::with_capacity(512);
        let mut prod_qm = Vec::with_capacity(512);
        c.emit_karatsuba_mul(&a_cols, &b_cols, &mut prod_ab);
        c.emit_karatsuba_mul(&q_cols, &m_cols, &mut prod_qm);
        c.emit_add_general(&prod_qm, &r_cols, 0, u32::MAX, 512, false, Some(&prod_ab));
        c.emit_add_general(&r_cols, &diff_cols, 0, col_en, 256, false, Some(&m_cols));
        c.ops
    }
}

#[inline]
fn uint256_wit_prog() -> &'static [U256WitOp] {
    static PROG: std::sync::OnceLock<Vec<U256WitOp>> = std::sync::OnceLock::new();
    PROG.get_or_init(U256WitCompiler::compile)
}

/// Execute the compiled witness program bit-sliced across up to 64 `Uint256Event`s at once!
fn pack_uint256_chunk64(events: &[Uint256Event], out_rows: &mut [u64]) {
    let chunk_len = events.len();
    debug_assert!(chunk_len <= 64);
    debug_assert_eq!(out_rows.len(), chunk_len * UINT256_ROW_WORDS);
    let prog = uint256_wit_prog();
    let row_bits = 1usize << UINT256_ROW_LOG_BITS;
    let mut cols = vec![0u64; row_bits];

    // Write header words (0..26) bit-sliced into `cols[0..26*64]`.
    for (local_j, ev) in events.iter().enumerate() {
        let bit_j = 1u64 << local_j;
        assert!(
            !ev.m.iter().all(|&w| w == 0) && !u256_ge(&ev.r, &ev.m),
            "invalid Uint256Event: modulus must be non-zero and r < m"
        );
        let m_minus_1 = u256_sub(ev.m, [1, 0, 0, 0]);
        let diff = u256_sub(m_minus_1, ev.r);
        let mut hdr = [0u64; U256_HEADER_WORDS];
        hdr[W_COPROC_CTRL] = 1u64 << BIT_COPROC_EN;
        hdr[W_COPROC_CID] = ev.call_id;
        hdr[W_U256_A..W_U256_A + 4].copy_from_slice(&ev.a);
        hdr[W_U256_B..W_U256_B + 4].copy_from_slice(&ev.b);
        hdr[W_U256_M..W_U256_M + 4].copy_from_slice(&ev.m);
        hdr[W_U256_R..W_U256_R + 4].copy_from_slice(&ev.r);
        hdr[W_U256_Q..W_U256_Q + 4].copy_from_slice(&ev.q);
        hdr[W_U256_DIFF..W_U256_DIFF + 4].copy_from_slice(&diff);

        for (wi, &word) in hdr.iter().enumerate() {
            let mut x = word;
            let base = wi * 64;
            while x != 0 {
                let b = x.trailing_zeros() as usize;
                cols[base + b] |= bit_j;
                x &= x - 1;
            }
        }
    }

    #[inline(always)]
    fn load(cols: &[u64], idx: u32) -> u64 {
        if idx == u32::MAX {
            0
        } else {
            cols[idx as usize]
        }
    }

    let mut borrow = 0u64;
    for &op in prog {
        match op {
            U256WitOp::And { dst, a, b } => {
                cols[dst as usize] = load(&cols, a) & load(&cols, b);
            }
            U256WitOp::Carry { dst, a, b, c } => {
                let av = load(&cols, a);
                let bv = load(&cols, b);
                let cv = load(&cols, c);
                cols[dst as usize] = (av & bv) | (av & cv) | (bv & cv);
            }
            U256WitOp::Xor3 { dst, a, b, c } => {
                cols[dst as usize] = load(&cols, a) ^ load(&cols, b) ^ load(&cols, c);
            }
            U256WitOp::SubStart => {
                borrow = 0;
            }
            U256WitOp::SubBit { dst, a, b } => {
                let av = load(&cols, a);
                let bv = load(&cols, b);
                let axb = av ^ bv;
                if dst != u32::MAX {
                    cols[dst as usize] = axb ^ borrow;
                }
                borrow = ((!av) & bv) | ((!axb) & borrow);
            }
        }
    }

    // Transpose `cols[0..row_bits]` back to `out_rows` (64x64 bit transpose per word!).
    out_rows.fill(0);
    for wi in 0..UINT256_ROW_WORDS {
        let base = wi * 64;
        for b in 0..64 {
            let mut m = cols[base + b];
            let bit_b = 1u64 << b;
            while m != 0 {
                let local_j = m.trailing_zeros() as usize;
                out_rows[local_j * UINT256_ROW_WORDS + wi] |= bit_b;
                m &= m - 1;
            }
        }
    }
}

/// Populate one 4,096-word (`262,144`-bit) witness row for a single `Uint256Event`.
pub fn pack_uint256_row(ev: &Uint256Event, w: &mut [u64]) {
    pack_uint256_chunk64(core::slice::from_ref(ev), w);
}

/// Pack `events` into `2^log_rows` flat witness rows (`2^log_rows * 4,096` `u64`s).
pub fn pack_uint256_rows(events: &[Uint256Event], log_rows: usize) -> Vec<u64> {
    let t_m = 1usize << log_rows;
    assert!(events.len() <= t_m);
    let mut flat = vec![0u64; t_m * UINT256_ROW_WORDS];
    let active_words = events.len() * UINT256_ROW_WORDS;
    flat[..active_words]
        .par_chunks_mut(64 * UINT256_ROW_WORDS)
        .zip(events.par_chunks(64))
        .for_each(|(out_chunk, ev_chunk)| pack_uint256_chunk64(ev_chunk, out_chunk));
    flat
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::precompile::check_coproc_r1cs;
    use crate::mosaic::{commit_mosaic, open_mosaic, verify_mosaic, MosaicLayout};
    use crate::precompile::{pack_coproc_component, prove_coproc_bus, verify_coproc_bus};
    use crate::transcript::Transcript;

    // secp256k1 field prime p = 2^256 - 2^32 - 977
    const SECP256K1_P: [u64; 4] = [
        0xFFFF_FFFE_FFFF_FC2F,
        0xFFFF_FFFF_FFFF_FFFF,
        0xFFFF_FFFF_FFFF_FFFF,
        0xFFFF_FFFF_FFFF_FFFF,
    ];
    // NIST P-256 field prime p = 2^256 - 2^224 + 2^192 + 2^96 - 1
    const P256_P: [u64; 4] = [
        0xFFFF_FFFF_FFFF_FFFF,
        0x0000_0000_FFFF_FFFF,
        0x0000_0000_0000_0000,
        0xFFFF_FFFF_0000_0001,
    ];
    // Curve25519 / Ed25519 field prime p = 2^255 - 19
    const ED25519_P: [u64; 4] = [
        0xFFFF_FFFF_FFFF_FFED,
        0xFFFF_FFFF_FFFF_FFFF,
        0xFFFF_FFFF_FFFF_FFFF,
        0x7FFF_FFFF_FFFF_FFFF,
    ];

    #[test]
    fn uint256_modmul_secp256k1_p256_ed25519_r1cs_mosaic_and_tamper() {
        let spec = uint256_coproc_spec();
        assert_eq!(spec.row_log_bits, 18);
        assert_eq!(spec.s1_wide.len(), 129_222);
        assert_eq!(spec.s2_wide.len(), 609);
        assert_eq!(spec.s1_log_rows, 17);
        assert_eq!(spec.s2_log_rows, 10);
        assert!(spec.s1_wide.len() <= (1 << 17));
        assert!(spec.s2_wide.len() <= (1 << 10));

        // Edge cases:
        // 1. (p-1)*(p-1) mod p == 1 for secp256k1, P-256, and Ed25519
        let secp_pm1 = u256_sub(SECP256K1_P, [1, 0, 0, 0]);
        let ev0 = Uint256Event::try_eval(1, secp_pm1, secp_pm1, SECP256K1_P).unwrap();
        assert_eq!(ev0.r, [1, 0, 0, 0]);

        let p256_pm1 = u256_sub(P256_P, [1, 0, 0, 0]);
        let ev1 = Uint256Event::try_eval(2, p256_pm1, p256_pm1, P256_P).unwrap();
        assert_eq!(ev1.r, [1, 0, 0, 0]);

        let ed_pm1 = u256_sub(ED25519_P, [1, 0, 0, 0]);
        let ev2 = Uint256Event::try_eval(3, ed_pm1, ed_pm1, ED25519_P).unwrap();
        assert_eq!(ev2.r, [1, 0, 0, 0]);

        // 2. Arbitrary large 256-bit operands + m = 1 (r == 0) + a = 0
        let a_big = [
            0x0123_4567_89ab_cdef,
            0xfedc_ba98_7654_3210,
            0xdead_beef_cafe_babe,
            0x7123_4567_89ab_cdef,
        ];
        let b_big = [
            0x9e37_79b9_7f4a_7c15,
            0xbf58_476d_1ce4_e5b9,
            0x94d0_49bb_1331_11eb,
            0x6a09_e667_bb67_ae85,
        ];
        let ev3 = Uint256Event::try_eval(4, a_big, b_big, SECP256K1_P).unwrap();
        let ev4 = Uint256Event::try_eval(5, [0; 4], b_big, SECP256K1_P).unwrap();
        assert_eq!(ev4.r, [0; 4]);
        let ev5 = Uint256Event::try_eval(6, [0x1234, 0, 0, 0], [0x5678, 0, 0, 0], [1, 0, 0, 0])
            .unwrap();
        assert_eq!(ev5.r, [0; 4]);

        // 3. Reject m == 0 and quotient overflow (a * b >= m * 2^256)
        assert!(Uint256Event::try_eval(99, a_big, b_big, [0; 4]).is_none());
        assert!(Uint256Event::try_eval(99, [u64::MAX; 4], [u64::MAX; 4], [1, 0, 0, 0]).is_none());

        let log_rows = 3; // 8 rows (6 active + 2 inactive)
        let flat = pack_uint256_rows(&[ev0.clone(), ev1, ev2, ev3, ev4, ev5], log_rows);
        check_coproc_r1cs(&spec, &flat).expect("UINT256 Dual-R1CS failed");

        // Adversarial tamper 1: flip result bit
        let mut bad_r = flat.clone();
        bad_r[W_U256_R] ^= 1;
        assert!(check_coproc_r1cs(&spec, &bad_r).is_err());

        // Adversarial tamper 2: non-canonical `r = r + m`, `q = q - 1` (violates `r < m`!)
        let mut bad_noncanon = flat.clone();
        let ev_bad = Uint256Event {
            call_id: 1,
            a: secp_pm1,
            b: secp_pm1,
            m: SECP256K1_P,
            r: [
                SECP256K1_P[0].wrapping_add(1),
                SECP256K1_P[1],
                SECP256K1_P[2],
                SECP256K1_P[3],
            ],
            q: u256_sub(ev0.q, [1, 0, 0, 0]),
        };
        // Even if attacker fills prod_qm + r == prod_ab correctly, `r + diff + 1 == m` cannot hold!
        bad_noncanon[W_U256_R..W_U256_R + 4].copy_from_slice(&ev_bad.r);
        bad_noncanon[W_U256_Q..W_U256_Q + 4].copy_from_slice(&ev_bad.q);
        assert!(check_coproc_r1cs(&spec, &bad_noncanon).is_err());

        // Adversarial tamper 3: non-zero word on inactive row
        let mut bad_inactive = flat.clone();
        bad_inactive[6 * UINT256_ROW_WORDS + W_U256_M] = 1;
        assert!(check_coproc_r1cs(&spec, &bad_inactive).is_err());

        // End-to-end CoprocBus + MosaicPCS roundtrip
        let layout = MosaicLayout::from_log_bits(&[spec.row_log_bits + log_rows]).unwrap();
        let mut packed = vec![Gf128::ZERO; layout.packed_len()];
        pack_coproc_component(&spec, &flat, log_rows, &mut packed);
        let committed = commit_mosaic(layout.clone(), packed).unwrap();
        let cm = committed.commitment();

        let mut pt = Transcript::new(b"test-uint256-coproc");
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

        let mut vt = Transcript::new(b"test-uint256-coproc");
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
