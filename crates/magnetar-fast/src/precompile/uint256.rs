//! Native 256-bit unsigned modular multiplication precompile (`SYS_UINT256_MODMUL = 0x0109`).
//!
//! Computes `r = (a * b) mod m` for 256-bit unsigned integers `a, b, m` (4 x `u64` LE limbs)
//! with `m > 0` and quotient `q = floor((a * b) / m) < 2^256` (always satisfied whenever
//! `a < m` or `b < m` — true for all secp256k1, P-256, Ed25519, BN254, and RSA modular operations).
//!
//! Soundness over `Z` (ZERO wrap-around possible):
//! 1. `prod_ab = a * b` (exact 512-bit unsigned product via 4-level Karatsuba + Dadda Carry-Save
//!    compression + exact zero-wrap Kronecker `8 x 16` partial-product packing in `GF(2^128)` `s2`)
//! 2. `prod_qm = q * m` (exact 512-bit unsigned product via the same Carry-Save + Kronecker tree)
//! 3. `prod_qm + r == prod_ab` with 512-bit unsigned `cout == 0` -> `q * m + r = a * b` in `Z`
//! 4. `r + diff + en == m` with 256-bit unsigned `cout == 0` -> when `en = 1`, `r < m` and `m >= 1`
//! 5. Inactive rows (`en = 0`): `(1 ^ en) * io_words == 0` forces `a = b = m = r = 0`
//!
//! Dimensions (`2x` smaller witness AND `2x` smaller `s1` R1CS vs ripple-carry Karatsuba):
//! - `UINT256_ROW_LOG_BITS = 17` (`131,072` witness bits = `2,048` `u64` words/call; `124,868` active)
//! - `s1_log_rows = 16` (`62,514 <= 65,536` `F_2` quadratic carry rows)
//! - `s2_log_rows = 10` (`819 <= 1,024` `GF(2^128)` rows: `135` linear/guard + `684` Kronecker `8x16`)

use crate::bus::TAG_UINT256;
use crate::field::Gf128;
use crate::precompile::{
    CoprocSpec, PrecompileKind, WideSparseRow, BIT_COPROC_EN, W_COPROC_CID, W_COPROC_CTRL,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

pub const UINT256_ROW_LOG_BITS: usize = 17; // 131,072 bits = 2,048 x u64
pub const UINT256_ROW_WORDS: usize = 2048;

pub const W_U256_A: usize = 2; // 4 x u64 (beats 0..4)
pub const W_U256_B: usize = 6; // 4 x u64 (beats 4..8)
pub const W_U256_M: usize = 10; // 4 x u64 (beats 8..12)
pub const W_U256_R: usize = 14; // 4 x u64 (OUT beats 0..4)
pub const W_U256_Q: usize = 18; // 4 x u64 (prover witness quotient)
pub const W_U256_DIFF: usize = 22; // 4 x u64 (`m - 1 - r` witness)
pub const U256_HEADER_WORDS: usize = 26;

const MAX_FANIN: usize = 12;
const KARATSUBA_CUTOFF: usize = 19;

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

/// Virtual `F_2`-linear wire representing the XOR of `0..=MAX_FANIN` witness bit columns.
#[derive(Clone, Copy)]
struct LinWire {
    fanin: u8,
    len: u8,
    cols: [u32; MAX_FANIN],
}

impl LinWire {
    const ZERO: Self = Self {
        fanin: 0,
        len: 0,
        cols: [0; MAX_FANIN],
    };

    #[inline(always)]
    fn col(c: u32) -> Self {
        let mut cols = [0u32; MAX_FANIN];
        cols[0] = c;
        Self {
            fanin: 1,
            len: 1,
            cols,
        }
    }

    #[inline(always)]
    fn slice(&self) -> &[u32] {
        &self.cols[..self.len as usize]
    }
}

/// Compute sorted modulo-2 symmetric difference of the witness columns across `wires`.
fn sym_diff_wires(wires: &[LinWire]) -> Vec<u32> {
    let total: usize = wires.iter().map(|w| w.len as usize).sum();
    if total == 0 {
        return Vec::new();
    }
    let mut raw = Vec::with_capacity(total);
    for w in wires {
        if w.fanin > 0 {
            raw.extend_from_slice(w.slice());
        }
    }
    raw.sort_unstable();
    let mut out = Vec::with_capacity(raw.len());
    let mut i = 0usize;
    while i < raw.len() {
        if i + 1 < raw.len() && raw[i] == raw[i + 1] {
            i += 2;
        } else {
            out.push(raw[i]);
            i += 1;
        }
    }
    out
}

/// Compiled bit-sliced witness-generation opcode derived directly from `U256Circuit` so
/// 64-way bit-sliced packing is 100% guaranteed bit-exact with `uint256_coproc_spec()`.
#[derive(Clone)]
enum U256WitOp {
    /// `col[dst] = col[a] & col[b]` (`u32::MAX` means constant 0).
    And { dst: u32, a: u32, b: u32 },
    /// `col[dst] = parity(cols[0..len])`.
    Xor {
        dst: u32,
        len: u8,
        cols: [u32; MAX_FANIN + 1],
    },
    /// `col[dst] = maj(parity(x), parity(y), parity(z))`.
    CarryLin {
        dst: u32,
        x: LinWire,
        y: LinWire,
        z: LinWire,
    },
    /// Reset 2-bit integer borrow `(borrow_lo, borrow_hi) = (0, 0)` for `mid = p1 - p0 - p2`.
    Sub2Start,
    /// `mid_i = p1_i - p0_i - p2_i - borrow` (`dst == u32::MAX` checks high bit == 0).
    Sub2Bit {
        dst: u32,
        p1: LinWire,
        p0: LinWire,
        p2: LinWire,
    },
}

/// Unified Dual-R1CS + bit-sliced witness compiler driving both `uint256_coproc_spec()`
/// and `uint256_wit_prog()` from a single deterministic circuit traversal.
struct U256Circuit {
    next_bit: usize,
    col_c1: u32,
    s1: Option<Vec<WideSparseRow>>,
    s2_lin: Option<Vec<WideSparseRow>>,
    s2_kron: Option<Vec<WideSparseRow>>,
    s2_buf_terms: Vec<(u32, Gf128)>,
    s2_buf_bits: usize,
    ops: Option<Vec<U256WitOp>>,
}

impl U256Circuit {
    fn for_spec() -> Self {
        Self {
            next_bit: U256_HEADER_WORDS * 64,
            col_c1: (1usize << UINT256_ROW_LOG_BITS) as u32,
            s1: Some(Vec::with_capacity(65_536)),
            s2_lin: Some(Vec::with_capacity(140)),
            s2_kron: Some(Vec::with_capacity(700)),
            s2_buf_terms: Vec::with_capacity(1024),
            s2_buf_bits: 0,
            ops: None,
        }
    }

    fn for_wit_prog() -> Self {
        Self {
            next_bit: U256_HEADER_WORDS * 64,
            col_c1: (1usize << UINT256_ROW_LOG_BITS) as u32,
            s1: None,
            s2_lin: None,
            s2_kron: None,
            s2_buf_terms: Vec::new(),
            s2_buf_bits: 0,
            ops: Some(Vec::with_capacity(130_000)),
        }
    }

    #[inline(always)]
    fn alloc(&mut self, n: usize) -> u32 {
        let off = self.next_bit;
        self.next_bit += n;
        debug_assert!(self.next_bit <= (1usize << UINT256_ROW_LOG_BITS));
        off as u32
    }

    #[inline]
    fn push_xor_op(&mut self, dst: u32, terms: &[u32]) {
        if let Some(ref mut ops) = self.ops {
            debug_assert!(terms.len() <= MAX_FANIN + 1);
            let mut cols = [0u32; MAX_FANIN + 1];
            cols[..terms.len()].copy_from_slice(terms);
            ops.push(U256WitOp::Xor {
                dst,
                len: terms.len() as u8,
                cols,
            });
        }
    }

    #[inline]
    fn push_s1_cols(&mut self, a_cols: &[u32], b_cols: &[u32], c_cols: &[u32]) {
        if let Some(ref mut s1) = self.s1 {
            let to_terms = |cs: &[u32]| -> Vec<(u32, Gf128)> {
                cs.iter().map(|&c| (c, Gf128::ONE)).collect()
            };
            s1.push(WideSparseRow {
                a: to_terms(a_cols),
                b: to_terms(b_cols),
                c: to_terms(c_cols),
            });
        }
    }

    #[inline]
    fn push_s2_zero_bit(&mut self, cols: &[u32]) {
        if self.s2_lin.is_none() {
            return;
        }
        if self.s2_buf_bits == 128 {
            self.flush_s2_lin();
        }
        let coeff = Gf128(1u128 << self.s2_buf_bits);
        for &c in cols {
            if c != u32::MAX {
                self.s2_buf_terms.push((c, coeff));
            }
        }
        self.s2_buf_bits += 1;
    }

    fn flush_s2_lin(&mut self) {
        if self.s2_buf_bits == 0 {
            return;
        }
        let Some(ref mut s2_lin) = self.s2_lin else {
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
        s2_lin.push(WideSparseRow {
            a: vec![(self.col_c1, Gf128::ONE)],
            b: merged,
            c: Vec::new(),
        });
        self.s2_buf_bits = 0;
    }

    /// XOR virtual `LinWire`s, materializing 1 fresh witness bit iff `fanin > MAX_FANIN`.
    fn xor_wires(&mut self, list: &[LinWire]) -> LinWire {
        let f_sum: usize = list.iter().map(|w| w.fanin as usize).sum();
        if f_sum == 0 {
            return LinWire::ZERO;
        }
        let terms = sym_diff_wires(list);
        debug_assert!(
            !terms.is_empty(),
            "unexpected duplicate wire cancellation in U256Circuit"
        );
        if f_sum > MAX_FANIN {
            let w = self.alloc(1);
            // Notice: `terms.len()` can be up to `3 * MAX_FANIN`, so emit via chunked or general op!
            self.emit_xor_general(w, &terms);
            let mut chk = Vec::with_capacity(terms.len() + 1);
            chk.push(w);
            chk.extend_from_slice(&terms);
            self.push_s2_zero_bit(&chk);
            LinWire::col(w)
        } else {
            let mut cols = [0u32; MAX_FANIN];
            cols[..terms.len()].copy_from_slice(&terms);
            LinWire {
                fanin: f_sum as u8,
                len: terms.len() as u8,
                cols,
            }
        }
    }

    fn emit_xor_general(&mut self, dst: u32, terms: &[u32]) {
        if self.ops.is_none() {
            return;
        }
        // `terms.len()` is at most `3 * MAX_FANIN = 36`; fold in chunks of `MAX_FANIN` into `dst`.
        if terms.len() <= MAX_FANIN + 1 {
            self.push_xor_op(dst, terms);
        } else {
            self.push_xor_op(dst, &terms[..MAX_FANIN + 1]);
            let mut off = MAX_FANIN + 1;
            while off < terms.len() {
                let take = (terms.len() - off).min(MAX_FANIN);
                let mut buf = [0u32; MAX_FANIN + 1];
                buf[0] = dst;
                buf[1..1 + take].copy_from_slice(&terms[off..off + take]);
                self.push_xor_op(dst, &buf[..1 + take]);
                off += take;
            }
        }
    }

    /// Materialize a virtual `LinWire` to a single witness bit column (or `None` if identically 0).
    fn materialize_1bit(&mut self, wire: LinWire) -> Option<u32> {
        if wire.fanin == 0 {
            None
        } else if wire.fanin == 1 {
            debug_assert_eq!(wire.len, 1);
            Some(wire.cols[0])
        } else {
            let w = self.alloc(1);
            let terms = wire.slice();
            self.emit_xor_general(w, terms);
            let mut chk = Vec::with_capacity(terms.len() + 1);
            chk.push(w);
            chk.extend_from_slice(terms);
            self.push_s2_zero_bit(&chk);
            Some(w)
        }
    }

    /// Full-adder carry gate `(x ^ z) * (y ^ z) = cout ^ z` (`1` witness bit when `keep_cout`).
    fn emit_carry(&mut self, x: LinWire, y: LinWire, z: LinWire, keep_cout: bool) -> LinWire {
        let nz = (x.fanin > 0) as usize + (y.fanin > 0) as usize + (z.fanin > 0) as usize;
        if nz < 2 {
            return LinWire::ZERO;
        }
        let cout = if keep_cout {
            let c_col = self.alloc(1);
            if let Some(ref mut ops) = self.ops {
                ops.push(U256WitOp::CarryLin {
                    dst: c_col,
                    x,
                    y,
                    z,
                });
            }
            LinWire::col(c_col)
        } else {
            LinWire::ZERO
        };
        if self.s1.is_some() {
            let a_cols = sym_diff_wires(&[x, z]);
            let b_cols = sym_diff_wires(&[y, z]);
            let c_cols = sym_diff_wires(&[cout, z]);
            self.push_s1_cols(&a_cols, &b_cols, &c_cols);
        }
        cout
    }

    /// Unsigned ripple-carry addition returning virtual `F_2`-linear sum bits (`0` sum witness bits!).
    fn add_virtual(
        &mut self,
        a: &[LinWire],
        b: &[LinWire],
        cin: LinWire,
        keep_cout: bool,
    ) -> Vec<LinWire> {
        let w = a.len().max(b.len());
        let mut out = Vec::with_capacity(w + usize::from(keep_cout));
        let mut c = cin;
        for i in 0..w {
            let ai = if i < a.len() { a[i] } else { LinWire::ZERO };
            let bi = if i < b.len() { b[i] } else { LinWire::ZERO };
            let nc = self.emit_carry(ai, bi, c, keep_cout || i + 1 < w);
            out.push(self.xor_wires(&[ai, bi, c]));
            c = nc;
        }
        if keep_cout {
            out.push(c);
        }
        out
    }

    /// Enforce `a + b + cin == target` over `Z` with `cout == 0`.
    fn check_eq_add(&mut self, a: &[LinWire], b: &[LinWire], target: &[LinWire], cin: LinWire) {
        let w = target.len();
        let mut c = cin;
        for i in 0..w {
            let ai = if i < a.len() { a[i] } else { LinWire::ZERO };
            let bi = if i < b.len() { b[i] } else { LinWire::ZERO };
            let ti = target[i];
            let nc = self.emit_carry(ai, bi, c, i + 1 < w);
            let f_tot =
                ai.fanin as usize + bi.fanin as usize + c.fanin as usize + ti.fanin as usize;
            if f_tot > 0 && self.s2_lin.is_some() {
                let terms = sym_diff_wires(&[ai, bi, c, ti]);
                self.push_s2_zero_bit(&terms);
            }
            c = nc;
        }
    }

    /// Enforce `a + b + d == target` over `Z` in 1 Carry-Save layer + 1 CPA (eliminating `s02`!).
    fn check_eq_add3(
        &mut self,
        a: &[LinWire],
        b: &[LinWire],
        d: &[LinWire],
        target: &[LinWire],
    ) {
        let w = target.len();
        let mut sums = Vec::with_capacity(w);
        let mut carries = Vec::with_capacity(w);
        carries.push(LinWire::ZERO);
        for i in 0..w {
            let ai = if i < a.len() { a[i] } else { LinWire::ZERO };
            let bi = if i < b.len() { b[i] } else { LinWire::ZERO };
            let di = if i < d.len() { d[i] } else { LinWire::ZERO };
            let nc = self.emit_carry(ai, bi, di, i + 1 < w);
            sums.push(self.xor_wires(&[ai, bi, di]));
            if i + 1 < w {
                carries.push(nc);
            }
        }
        self.check_eq_add(&sums, &carries, target, LinWire::ZERO);
    }

    /// Exact unsigned leaf multiplier (`w <= 19`) using:
    /// - Zero-wrap Kronecker `8 x 16 -> 128` partial-product packing in `GF(2^128)` `s2` (`0` `s1` rows!)
    /// - Dadda 3:2 Carry-Save tree with virtual `F_2`-linear sum wires + final CPA.
    fn emit_dadda_leaf(&mut self, x_in: &[LinWire], y_in: &[LinWire]) -> Vec<LinWire> {
        let w = x_in.len();
        debug_assert_eq!(y_in.len(), w);
        let x: Vec<Option<u32>> = x_in.iter().map(|&wi| self.materialize_1bit(wi)).collect();
        let y: Vec<Option<u32>> = y_in.iter().map(|&wi| self.materialize_1bit(wi)).collect();

        let mut pp = vec![vec![LinWire::ZERO; w]; w];
        let mut i0 = 0usize;
        while i0 < w {
            let nx = (w - i0).min(8);
            let mut j0 = 0usize;
            while j0 < w {
                let ny = (w - j0).min(16);
                let base = self.alloc(nx * ny);
                if let Some(ref mut ops) = self.ops {
                    for v in 0..ny {
                        let y_col = y[j0 + v].unwrap_or(u32::MAX);
                        for u in 0..nx {
                            let x_col = x[i0 + u].unwrap_or(u32::MAX);
                            let dst = base + (u + nx * v) as u32;
                            ops.push(U256WitOp::And {
                                dst,
                                a: x_col,
                                b: y_col,
                            });
                        }
                    }
                }
                if let Some(ref mut s2_kron) = self.s2_kron {
                    let mut a_terms = Vec::with_capacity(nx);
                    for u in 0..nx {
                        if let Some(xc) = x[i0 + u] {
                            a_terms.push((xc, Gf128(1u128 << u)));
                        }
                    }
                    let mut b_terms = Vec::with_capacity(ny);
                    for v in 0..ny {
                        if let Some(yc) = y[j0 + v] {
                            b_terms.push((yc, Gf128(1u128 << (8 * v))));
                        }
                    }
                    let mut c_terms = Vec::with_capacity(nx * ny);
                    for v in 0..ny {
                        for u in 0..nx {
                            let dst = base + (u + nx * v) as u32;
                            c_terms.push((dst, Gf128(1u128 << (u + 8 * v))));
                        }
                    }
                    s2_kron.push(WideSparseRow {
                        a: a_terms,
                        b: b_terms,
                        c: c_terms,
                    });
                }
                for v in 0..ny {
                    for u in 0..nx {
                        pp[i0 + u][j0 + v] = LinWire::col(base + (u + nx * v) as u32);
                    }
                }
                j0 += 16;
            }
            i0 += 8;
        }

        let mut cols: Vec<Vec<LinWire>> = vec![Vec::with_capacity(w); 2 * w];
        for i in 0..w {
            for j in 0..w {
                cols[i + j].push(pp[i][j]);
            }
        }

        const DADDA_DESC: [usize; 7] = [19, 13, 9, 6, 4, 3, 2];
        let max_h = cols.iter().map(Vec::len).max().unwrap_or(0);
        for &th in &DADDA_DESC {
            if th >= max_h {
                continue;
            }
            let mut nc: Vec<Vec<LinWire>> = vec![Vec::new(); 2 * w + 1];
            for k in 0..(2 * w) {
                // Stable insertion sort by `fanin` ascending (matches `#![no_std]` guest verifier 1:1).
                for idx in 1..cols[k].len() {
                    let mut j = idx;
                    while j > 0 && cols[k][j - 1].fanin > cols[k][j].fanin {
                        cols[k].swap(j - 1, j);
                        j -= 1;
                    }
                }
                let mut head = 0usize;
                while (cols[k].len() - head) + nc[k].len() > th {
                    let avail = cols[k].len() - head;
                    let rem = avail + nc[k].len() - th;
                    if rem >= 2 && avail >= 3 {
                        let a = cols[k][head];
                        let b = cols[k][head + 1];
                        let c = cols[k][head + 2];
                        head += 3;
                        nc[k + 1].push(self.emit_carry(a, b, c, true));
                        let s_wire = self.xor_wires(&[a, b, c]);
                        cols[k].push(s_wire);
                    } else if avail >= 2 {
                        let a = cols[k][head];
                        let b = cols[k][head + 1];
                        head += 2;
                        nc[k + 1].push(self.emit_carry(a, b, LinWire::ZERO, true));
                        let s_wire = self.xor_wires(&[a, b]);
                        cols[k].push(s_wire);
                    } else {
                        break;
                    }
                }
                if head > 0 {
                    cols[k].drain(0..head);
                }
                cols[k].extend_from_slice(&nc[k]);
            }
        }

        let r0: Vec<LinWire> = (0..(2 * w))
            .map(|k| cols[k].first().copied().unwrap_or(LinWire::ZERO))
            .collect();
        let r1: Vec<LinWire> = (0..(2 * w))
            .map(|k| cols[k].get(1).copied().unwrap_or(LinWire::ZERO))
            .collect();
        let mut res = self.add_virtual(&r0, &r1, LinWire::ZERO, false);
        res.truncate(2 * w);
        res
    }

    /// Pure-unsigned 4-level recursive Karatsuba + Dadda Carry-Save multiplier.
    fn emit_karatsuba_mul(&mut self, x: &[LinWire], y: &[LinWire]) -> Vec<LinWire> {
        let w = x.len();
        debug_assert_eq!(y.len(), w);
        if w <= KARATSUBA_CUTOFF {
            return self.emit_dadda_leaf(x, y);
        }

        let lo = w / 2;
        let (x_lo, x_hi) = x.split_at(lo);
        let (y_lo, y_hi) = y.split_at(lo);

        let sx = self.add_virtual(x_lo, x_hi, LinWire::ZERO, true);
        let sy = self.add_virtual(y_lo, y_hi, LinWire::ZERO, true);

        let p0 = self.emit_karatsuba_mul(x_lo, y_lo);
        let p2 = self.emit_karatsuba_mul(x_hi, y_hi);
        let p1 = self.emit_karatsuba_mul(&sx, &sy);

        let mid_len = w + 1;
        let mid_base = self.alloc(mid_len);
        let mid: Vec<LinWire> = (0..mid_len)
            .map(|i| LinWire::col(mid_base + i as u32))
            .collect();

        if let Some(ref mut ops) = self.ops {
            ops.push(U256WitOp::Sub2Start);
            for i in 0..p1.len() {
                let p0i = if i < p0.len() { p0[i] } else { LinWire::ZERO };
                let p2i = if i < p2.len() { p2[i] } else { LinWire::ZERO };
                let dst = if i < mid_len {
                    mid_base + i as u32
                } else {
                    u32::MAX
                };
                ops.push(U256WitOp::Sub2Bit {
                    dst,
                    p1: p1[i],
                    p0: p0i,
                    p2: p2i,
                });
            }
        }
        self.check_eq_add3(&p0, &p2, &mid, &p1);

        let mut p02_hi = Vec::with_capacity(2 * w - lo);
        p02_hi.extend_from_slice(&p0[lo..]);
        p02_hi.extend_from_slice(&p2);
        let out_hi = self.add_virtual(&p02_hi, &mid, LinWire::ZERO, false);

        let mut out = Vec::with_capacity(2 * w);
        out.extend_from_slice(&p0[..lo]);
        out.extend_from_slice(&out_hi[..2 * w - lo]);
        out
    }

    fn run_full(&mut self) {
        let col_en = LinWire::col((W_COPROC_CTRL * 64 + BIT_COPROC_EN) as u32);
        let load_hdr = |start_w: usize| -> Vec<LinWire> {
            (0..256)
                .map(|i| LinWire::col((start_w * 64 + i) as u32))
                .collect()
        };
        let a_cols = load_hdr(W_U256_A);
        let b_cols = load_hdr(W_U256_B);
        let m_cols = load_hdr(W_U256_M);
        let r_cols = load_hdr(W_U256_R);
        let q_cols = load_hdr(W_U256_Q);
        let diff_cols = load_hdr(W_U256_DIFF);

        // 1. Exact 512-bit unsigned products `prod_ab = a * b` and `prod_qm = q * m`
        let prod_ab = self.emit_karatsuba_mul(&a_cols, &b_cols);
        let prod_qm = self.emit_karatsuba_mul(&q_cols, &m_cols);

        // 2. Exact 512-bit unsigned equality: `prod_qm + r == prod_ab` with `cout == 0`
        self.check_eq_add(&prod_qm, &r_cols, &prod_ab, LinWire::ZERO);

        // 3. Exact 256-bit unsigned inequality: `r + diff + en == m` with `cout == 0`
        self.check_eq_add(&r_cols, &diff_cols, &m_cols, col_en);

        self.flush_s2_lin();

        // 4. Inactive-row guards: `(1 ^ en) * io_words == 0` for `w[2..18]` (16 u64s = 8 s2 rows).
        if let Some(ref mut s2_lin) = self.s2_lin {
            let inactive = vec![
                (self.col_c1, Gf128::ONE),
                ((W_COPROC_CTRL * 64 + BIT_COPROC_EN) as u32, Gf128::ONE),
            ];
            for pair in 0..8usize {
                let start_w = 2 + 2 * pair;
                let mut b_terms = Vec::with_capacity(128);
                for bit in 0..128usize {
                    b_terms.push(((start_w * 64 + bit) as u32, Gf128(1u128 << bit)));
                }
                s2_lin.push(WideSparseRow {
                    a: inactive.clone(),
                    b: b_terms,
                    c: Vec::new(),
                });
            }
        }
    }
}

/// Number of leading `s2` rows that contain `col_c1` (`1 << UINT256_ROW_LOG_BITS`) in `A`
/// (`127` packed linear zero-check rows + `8` inactive-row guard rows = `135`).
pub const UINT256_S2_CONST_ROWS: usize = 135;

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
    let mut s2_wide = c.s2_lin.unwrap();
    assert_eq!(
        s2_wide.len(),
        UINT256_S2_CONST_ROWS,
        "UINT256_S2_CONST_ROWS mismatch with s2_lin + 8 inactive rows"
    );
    let s2_kron = c.s2_kron.unwrap();
    s2_wide.extend(s2_kron);

    let s1_log_rows = s1_wide.len().next_power_of_two().max(8).trailing_zeros() as usize;
    let s2_log_rows = s2_wide.len().next_power_of_two().max(8).trailing_zeros() as usize;
    assert!(c.next_bit <= (1usize << UINT256_ROW_LOG_BITS));
    assert_eq!(s1_log_rows, 16, "s1_wide len {} != 2^16 tier", s1_wide.len());
    assert_eq!(s2_log_rows, 10, "s2_wide len {} != 2^10 tier", s2_wide.len());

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

#[inline]
fn uint256_wit_prog() -> &'static [U256WitOp] {
    static PROG: std::sync::OnceLock<Vec<U256WitOp>> = std::sync::OnceLock::new();
    PROG.get_or_init(|| {
        let mut c = U256Circuit::for_wit_prog();
        c.run_full();
        c.ops.unwrap()
    })
}

/// Execute the compiled witness program bit-sliced across up to 64 `Uint256Event`s at once!
fn pack_uint256_chunk64(events: &[Uint256Event], out_rows: &mut [u64]) {
    let chunk_len = events.len();
    debug_assert!(chunk_len <= 64);
    debug_assert_eq!(out_rows.len(), chunk_len * UINT256_ROW_WORDS);
    let prog = uint256_wit_prog();
    let row_bits = 1usize << UINT256_ROW_LOG_BITS;
    let mut cols = vec![0u64; row_bits];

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

    #[inline(always)]
    fn eval_wire(cols: &[u64], w: &LinWire) -> u64 {
        let mut acc = 0u64;
        for &c in w.slice() {
            acc ^= cols[c as usize];
        }
        acc
    }

    let mut borrow_lo = 0u64;
    let mut borrow_hi = 0u64;
    for op in prog {
        match *op {
            U256WitOp::And { dst, a, b } => {
                cols[dst as usize] = load(&cols, a) & load(&cols, b);
            }
            U256WitOp::Xor { dst, len, cols: cs } => {
                let mut acc = 0u64;
                for &c in &cs[..len as usize] {
                    acc ^= cols[c as usize];
                }
                cols[dst as usize] = acc;
            }
            U256WitOp::CarryLin { dst, ref x, ref y, ref z } => {
                let xv = eval_wire(&cols, x);
                let yv = eval_wire(&cols, y);
                let zv = eval_wire(&cols, z);
                cols[dst as usize] = (xv & yv) | (xv & zv) | (yv & zv);
            }
            U256WitOp::Sub2Start => {
                debug_assert_eq!(borrow_lo | borrow_hi, 0);
                borrow_lo = 0;
                borrow_hi = 0;
            }
            U256WitOp::Sub2Bit {
                dst,
                ref p1,
                ref p0,
                ref p2,
            } => {
                let p1v = eval_wire(&cols, p1);
                let p0v = eval_wire(&cols, p0);
                let p2v = eval_wire(&cols, p2);
                let sa = p0v ^ p2v;
                let ca = p0v & p2v;
                let s0 = sa ^ borrow_lo;
                let cb = sa & borrow_lo;
                let u1 = ca | cb;
                let u2 = borrow_hi;
                let mid_v = p1v ^ s0;
                let b0 = (!p1v) & s0;
                if dst != u32::MAX {
                    cols[dst as usize] = mid_v;
                } else {
                    debug_assert_eq!(mid_v, 0);
                }
                borrow_lo = b0 ^ u1 ^ u2;
                borrow_hi = (b0 & u1) | (b0 & u2) | (u1 & u2);
            }
        }
    }
    debug_assert_eq!(borrow_lo | borrow_hi, 0);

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

/// Populate one 2,048-word (`131,072`-bit) witness row for a single `Uint256Event`.
pub fn pack_uint256_row(ev: &Uint256Event, w: &mut [u64]) {
    pack_uint256_chunk64(core::slice::from_ref(ev), w);
}

/// Pack `events` into `2^log_rows` flat witness rows (`2^log_rows * 2,048` `u64`s).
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
    use crate::mosaic::{commit_mosaic, open_mosaic, verify_mosaic, MosaicLayout};
    use crate::precompile::{
        check_coproc_r1cs, pack_coproc_component, prove_coproc_bus, verify_coproc_bus,
    };
    use crate::transcript::Transcript;

    const SECP256K1_P: [u64; 4] = [
        0xFFFF_FFFE_FFFF_FC2F,
        0xFFFF_FFFF_FFFF_FFFF,
        0xFFFF_FFFF_FFFF_FFFF,
        0xFFFF_FFFF_FFFF_FFFF,
    ];
    const P256_P: [u64; 4] = [
        0xFFFF_FFFF_FFFF_FFFF,
        0x0000_0000_FFFF_FFFF,
        0x0000_0000_0000_0000,
        0xFFFF_FFFF_0000_0001,
    ];
    const ED25519_P: [u64; 4] = [
        0xFFFF_FFFF_FFFF_FFED,
        0xFFFF_FFFF_FFFF_FFFF,
        0xFFFF_FFFF_FFFF_FFFF,
        0x7FFF_FFFF_FFFF_FFFF,
    ];

    #[test]
    fn uint256_modmul_secp256k1_p256_ed25519_r1cs_mosaic_and_tamper() {
        let spec = uint256_coproc_spec();
        assert_eq!(spec.row_log_bits, 17);
        assert_eq!(spec.s1_wide.len(), 62_514);
        assert_eq!(spec.s2_wide.len(), 819);
        assert_eq!(spec.s1_log_rows, 16);
        assert_eq!(spec.s2_log_rows, 10);
        assert!(spec.s1_wide.len() <= (1 << 16));
        assert!(spec.s2_wide.len() <= (1 << 10));

        let secp_pm1 = u256_sub(SECP256K1_P, [1, 0, 0, 0]);
        let ev0 = Uint256Event::try_eval(1, secp_pm1, secp_pm1, SECP256K1_P).unwrap();
        assert_eq!(ev0.r, [1, 0, 0, 0]);

        let p256_pm1 = u256_sub(P256_P, [1, 0, 0, 0]);
        let ev1 = Uint256Event::try_eval(2, p256_pm1, p256_pm1, P256_P).unwrap();
        assert_eq!(ev1.r, [1, 0, 0, 0]);

        let ed_pm1 = u256_sub(ED25519_P, [1, 0, 0, 0]);
        let ev2 = Uint256Event::try_eval(3, ed_pm1, ed_pm1, ED25519_P).unwrap();
        assert_eq!(ev2.r, [1, 0, 0, 0]);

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
        let ev5 =
            Uint256Event::try_eval(6, [0x1234, 0, 0, 0], [0x5678, 0, 0, 0], [1, 0, 0, 0]).unwrap();
        assert_eq!(ev5.r, [0; 4]);

        assert!(Uint256Event::try_eval(99, a_big, b_big, [0; 4]).is_none());
        assert!(Uint256Event::try_eval(99, [u64::MAX; 4], [u64::MAX; 4], [1, 0, 0, 0]).is_none());

        let log_rows = 3;
        let flat = pack_uint256_rows(&[ev0.clone(), ev1, ev2, ev3, ev4, ev5], log_rows);
        check_coproc_r1cs(&spec, &flat).expect("UINT256 Dual-R1CS failed");

        let mut bad_r = flat.clone();
        bad_r[W_U256_R] ^= 1;
        assert!(check_coproc_r1cs(&spec, &bad_r).is_err());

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
        bad_noncanon[W_U256_R..W_U256_R + 4].copy_from_slice(&ev_bad.r);
        bad_noncanon[W_U256_Q..W_U256_Q + 4].copy_from_slice(&ev_bad.q);
        assert!(check_coproc_r1cs(&spec, &bad_noncanon).is_err());

        let mut bad_inactive = flat.clone();
        bad_inactive[6 * UINT256_ROW_WORDS + W_U256_M] = 1;
        assert!(check_coproc_r1cs(&spec, &bad_inactive).is_err());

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
