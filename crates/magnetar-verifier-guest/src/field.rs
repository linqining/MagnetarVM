//! `#![no_std]` `GF(2^128)` arithmetic, Itoh-Tsujii inversion, and MLE helpers.

use alloc::vec;
use alloc::vec::Vec;
use core::ops::{Add, AddAssign, Mul, MulAssign};

use crate::{sys_gf128_dot16, GuestGf128};

impl Add for GuestGf128 {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self([self.0[0] ^ rhs.0[0], self.0[1] ^ rhs.0[1]])
    }
}

impl AddAssign for GuestGf128 {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        self.0[0] ^= rhs.0[0];
        self.0[1] ^= rhs.0[1];
    }
}

impl Mul for GuestGf128 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        GuestGf128::mul(self, rhs)
    }
}

impl MulAssign for GuestGf128 {
    #[inline(never)]
    fn mul_assign(&mut self, rhs: Self) {
        crate::sys_gf128_mul(&mut self.0, &rhs.0);
    }
}

impl GuestGf128 {
    #[inline(always)]
    pub const fn is_zero(self) -> bool {
        self.0[0] == 0 && self.0[1] == 0
    }

    #[inline(always)]
    pub const fn from_bool(b: bool) -> Self {
        if b {
            Self::ONE
        } else {
            Self::ZERO
        }
    }

    #[inline(never)]
    pub fn mul_u64(self, rhs: u64) -> Self {
        if rhs == 0 {
            Self::ZERO
        } else if rhs == 1 {
            self
        } else {
            self * Self([rhs, 0])
        }
    }

    /// Multiplicative inverse in `GF(2^128)` via Itoh-Tsujii chain (`12` muls + `127` squares).
    #[inline(never)]
    pub fn inv(self) -> Option<Self> {
        if self.is_zero() {
            return None;
        }
        fn pow2n_mul(mut x: GuestGf128, n: usize, rhs: GuestGf128) -> GuestGf128 {
            let mut i = 0;
            while i < n {
                let s = x.0;
                crate::sys_gf128_mul(&mut x.0, &s);
                i += 1;
            }
            crate::sys_gf128_mul(&mut x.0, &rhs.0);
            x
        }
        // Build t[k] = self^(2^(2^k) - 1) for k = 0..=6 (1, 2, 4, 8, 16, 32, 64 bits).
        let mut t = [self; 7];
        for k in 0..6 {
            t[k + 1] = pow2n_mul(t[k], 1usize << k, t[k]);
        }
        // Combine 64 + 32 + 16 + 8 + 4 + 2 + 1 = 127 bits, then final square -> 2^128 - 2.
        let mut acc = t[6];
        for k in (0..6).rev() {
            acc = pow2n_mul(acc, 1usize << k, t[k]);
        }
        let s = acc.0;
        crate::sys_gf128_mul(&mut acc.0, &s);
        Some(acc)
    }
}

/// Evaluate `eq(a, b) = prod_i (1 + a_i + b_i)` in characteristic 2.
#[inline(never)]
pub fn eq_eval(a: &[GuestGf128], b: &[GuestGf128]) -> GuestGf128 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = GuestGf128::ONE;
    for i in 0..a.len() {
        let term = GuestGf128::ONE + a[i] + b[i];
        crate::sys_gf128_mul(&mut acc.0, &term.0);
    }
    acc
}

/// Evaluate `eq(r, idx)` where `idx` encodes LSB-first Boolean bits (`r[0]` = bit 0).
#[inline(never)]
pub fn eq_eval_bool(r: &[GuestGf128], idx: usize) -> GuestGf128 {
    let mut acc = GuestGf128::ONE;
    for (b, &rb) in r.iter().enumerate() {
        let bit = if b < usize::BITS as usize {
            (idx >> b) & 1
        } else {
            0
        };
        if bit != 0 {
            crate::sys_gf128_mul(&mut acc.0, &rb.0);
        } else {
            let term = GuestGf128::ONE + rb;
            crate::sys_gf128_mul(&mut acc.0, &term.0);
        }
    }
    acc
}

/// Write the LSB-first `eq(r, x)` table of size `2^r.len()` directly into raw `ptr`
/// without requiring pre-zeroed memory (every output slot `0..(1 << r.len())` is written
/// monotonically from `ptr[0] = ONE` outward before ever being read).
///
/// # Safety
/// `ptr` must be valid for writes of `1usize << r.len()` `GuestGf128` elements.
#[inline(never)]
pub unsafe fn eq_table_raw_ptr(r: &[GuestGf128], ptr: *mut GuestGf128) {
    ptr.write(GuestGf128::ONE);
    let mut cur_len = 1usize;
    for &ri in r {
        #[cfg(feature = "zk")]
        if cur_len >= 16 {
            let r16 = [ri.0; 16];
            let mut off = 0usize;
            while off < cur_len {
                let p_lo = ptr.add(off);
                let p_hi = ptr.add(cur_len + off);
                crate::sys_gf128_mul16_ptr(
                    p_hi as *mut [u64; 2],
                    p_lo as *const [u64; 2],
                    r16.as_ptr(),
                );
                for j in 0..16 {
                    let v = *p_lo.add(j);
                    let v1 = *p_hi.add(j);
                    p_lo.add(j).write(v + v1);
                }
                off += 16;
            }
            cur_len <<= 1;
            continue;
        }
        let mut p_lo = ptr.add(cur_len);
        let mut p_hi = ptr.add(cur_len * 2);
        while p_lo > ptr {
            p_lo = p_lo.sub(1);
            p_hi = p_hi.sub(1);
            let v = *p_lo;
            let mut v1_limbs = v.0;
            crate::sys_gf128_mul(&mut v1_limbs, &ri.0);
            let v1 = GuestGf128(v1_limbs);
            p_lo.write(v + v1);
            p_hi.write(v1);
        }
        cur_len <<= 1;
    }
}

/// Write the LSB-first `eq(r, x)` table of size `2^r.len()` into `out`.
#[inline]
pub fn eq_table_into(r: &[GuestGf128], out: &mut [GuestGf128]) {
    let total = 1usize << r.len();
    debug_assert_eq!(out.len(), total);
    unsafe {
        eq_table_raw_ptr(r, out.as_mut_ptr());
    }
}

/// Build the LSB-first `eq(r, x)` table of size `2^r.len()` without redundant pre-zeroing `memset`.
#[inline(never)]
pub fn eq_table(r: &[GuestGf128]) -> Vec<GuestGf128> {
    let total = 1usize << r.len();
    let mut table = Vec::with_capacity(total);
    unsafe {
        eq_table_raw_ptr(r, table.as_mut_ptr());
        table.set_len(total);
    }
    table
}

/// Fold a multilinear evaluation vector in place on variable 0 (LSB-first).
#[inline]
pub fn fold_lsb_in_place(v: &mut Vec<GuestGf128>, r: GuestGf128) {
    let half = v.len() / 2;
    for i in 0..half {
        let v0 = v[2 * i];
        let v1 = v[2 * i + 1];
        let mut diff = v0 + v1;
        crate::sys_gf128_mul(&mut diff.0, &r.0);
        v[i] = v0 + diff;
    }
    v.truncate(half);
}

/// Inner product `<a, b>` over `GF(2^128)` batched 16 elements at a time via `SYS_GF128_DOT16`.
#[inline(never)]
pub fn dot(a: &[GuestGf128], b: &[GuestGf128]) -> GuestGf128 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = [0u64; 2];
    let mut i = 0;
    while i + 16 <= a.len() {
        let a_blk = unsafe { &*(a.as_ptr().add(i) as *const [[u64; 2]; 16]) };
        let b_blk = unsafe { &*(b.as_ptr().add(i) as *const [[u64; 2]; 16]) };
        sys_gf128_dot16(&mut acc, a_blk, b_blk);
        i += 16;
    }
    let mut res = GuestGf128(acc);
    while i < a.len() {
        res += a[i] * b[i];
        i += 1;
    }
    res
}

/// Evaluate MLE of a table of size `eq_lo.len() * eq_hi.len()` using precomputed split `eq` tables.
#[inline(never)]
pub fn mle_eval_with_eq(
    table: &[GuestGf128],
    eq_lo: &[GuestGf128],
    eq_hi: &[GuestGf128],
) -> GuestGf128 {
    let lo_len = eq_lo.len();
    debug_assert_eq!(table.len(), lo_len * eq_hi.len());
    let mut acc = GuestGf128::ZERO;
    for (h, &eh) in eq_hi.iter().enumerate() {
        if !eh.is_zero() {
            acc += eh * dot(&table[h * lo_len..(h + 1) * lo_len], eq_lo);
        }
    }
    acc
}

/// Evaluate MLE of a table of size `2^point.len()` at `point` (LSB-first).
#[inline(never)]
pub fn mle_eval(table: &[GuestGf128], point: &[GuestGf128]) -> GuestGf128 {
    debug_assert_eq!(table.len(), 1usize << point.len());
    if point.is_empty() {
        return table[0];
    }
    if point.len() >= 8 {
        let lo_bits = point.len() / 2;
        let eq_lo = eq_table(&point[..lo_bits]);
        let eq_hi = eq_table(&point[lo_bits..]);
        return mle_eval_with_eq(table, &eq_lo, &eq_hi);
    }
    let r0 = point[0];
    let half = table.len() / 2;
    let mut folded = Vec::with_capacity(half);
    for i in 0..half {
        let v0 = table[2 * i];
        let v1 = table[2 * i + 1];
        folded.push(v0 + r0 * (v0 + v1));
    }
    for &r in &point[1..] {
        fold_lsb_in_place(&mut folded, r);
    }
    folded[0]
}

/// Evaluate multilinear extension `LT_tilde(a, b)` for `sum_{x < y} eq(a,x)*eq(b,y)` in `O(n)`.
#[inline(never)]
pub fn lt_eval(a: &[GuestGf128], b: &[GuestGf128]) -> GuestGf128 {
    debug_assert_eq!(a.len(), b.len());
    let mut eq_hi = GuestGf128::ONE;
    let mut acc = GuestGf128::ZERO;
    for i in (0..a.len()).rev() {
        let mut term = eq_hi;
        let one_a = GuestGf128::ONE + a[i];
        crate::sys_gf128_mul(&mut term.0, &one_a.0);
        crate::sys_gf128_mul(&mut term.0, &b[i].0);
        acc += term;
        let eq_i = GuestGf128::ONE + a[i] + b[i];
        crate::sys_gf128_mul(&mut eq_hi.0, &eq_i.0);
    }
    acc
}

/// Evaluate `inc_tilde(x, y) = sum_{j=0}^{2^n-2} eq(x, j) * eq(y, j+1)` in `O(n)`.
#[inline(never)]
pub fn inc_eval(x: &[GuestGf128], y: &[GuestGf128]) -> GuestGf128 {
    debug_assert_eq!(x.len(), y.len());
    let n = x.len();
    let mut suffix = vec![GuestGf128::ONE; n + 1];
    for i in (0..n).rev() {
        let eq_i = GuestGf128::ONE + x[i] + y[i];
        let mut s = suffix[i + 1];
        crate::sys_gf128_mul(&mut s.0, &eq_i.0);
        suffix[i] = s;
    }
    let mut acc = GuestGf128::ZERO;
    let mut prefix = GuestGf128::ONE;
    for k in 0..n {
        let mut term = prefix;
        let one_x = GuestGf128::ONE + x[k];
        crate::sys_gf128_mul(&mut term.0, &one_x.0);
        crate::sys_gf128_mul(&mut term.0, &y[k].0);
        crate::sys_gf128_mul(&mut term.0, &suffix[k + 1].0);
        acc += term;
        let mut step = x[k];
        let one_y = GuestGf128::ONE + y[k];
        crate::sys_gf128_mul(&mut step.0, &one_y.0);
        crate::sys_gf128_mul(&mut prefix.0, &step.0);
    }
    acc
}

/// Rank-1 4-variable evaluation point `R_PACK16` and scale `C_PACK16` such that
/// `sum_{b=0}^{15} X^b * f(b) == C_PACK16 * mle(f, R_PACK16)`.
pub fn pack16_point_and_scale() -> ([GuestGf128; 4], GuestGf128) {
    let mut pts = [GuestGf128::ZERO; 4];
    let mut scale = GuestGf128::ONE;
    for k in 0..4 {
        let xk = GuestGf128::from_u128(1u128 << (1usize << k));
        let denom = GuestGf128::ONE + xk;
        pts[k] = xk * denom.inv().unwrap();
        scale *= denom;
    }
    (pts, scale)
}

/// Evaluate the 4-variable MLE of a 16-bit integer `v` (bit `b` at index `b`) at `r` (len 4).
pub fn mle_u16_bits(v: u16, r: &[GuestGf128]) -> GuestGf128 {
    debug_assert_eq!(r.len(), 4);
    let eq = eq_table(r);
    let mut acc = GuestGf128::ZERO;
    for b in 0..16 {
        if ((v >> b) & 1) != 0 {
            acc += eq[b];
        }
    }
    acc
}

/// Rank-1 5-variable evaluation point `R_PACK32` and scale `C_PACK32` such that
/// `sum_{b=0}^{31} X^b * f(b) == C_PACK32 * mle(f, R_PACK32)`.
pub fn pack32_point_and_scale() -> ([GuestGf128; 5], GuestGf128) {
    let mut pts = [GuestGf128::ZERO; 5];
    let mut scale = GuestGf128::ONE;
    for k in 0..5 {
        let xk = GuestGf128::from_u128(1u128 << (1usize << k));
        let denom = GuestGf128::ONE + xk;
        pts[k] = xk * denom.inv().unwrap();
        scale *= denom;
    }
    (pts, scale)
}

/// Evaluate the 5-variable MLE of a 32-bit integer `v` (bit `b` at index `b`) at `r` (len 5).
pub fn mle_u32_bits(v: u32, r: &[GuestGf128]) -> GuestGf128 {
    debug_assert_eq!(r.len(), 5);
    let mut eq = [GuestGf128::ZERO; 32];
    eq_table_into(r, &mut eq);
    let mut acc = GuestGf128::ZERO;
    let mut m = v;
    while m != 0 {
        let b = m.trailing_zeros() as usize;
        m &= m - 1;
        acc += eq[b];
    }
    acc
}

/// Given `r[0..c]` with `1 + r_t + r_t^2 != 0`, compute `(r', C(r))` such that
/// `eq(r, u)^3 == C(r) * eq(r', u)`.
pub fn frobenius_r_prime_and_c(r: &[GuestGf128]) -> Option<(Vec<GuestGf128>, GuestGf128)> {
    let mut r_prime = Vec::with_capacity(r.len());
    let mut c_prod = GuestGf128::ONE;
    for &rt in r {
        let rt2 = rt.square();
        let ct = GuestGf128::ONE + rt + rt2;
        let ct_inv = ct.inv()?;
        let rt3 = rt2 * rt;
        r_prime.push(rt3 * ct_inv);
        c_prod *= ct;
    }
    Some((r_prime, c_prod))
}

/// Pure-RV64I shift-only `trailing_zeros` to avoid De Bruijn 64-bit multiply (`__muldi3`).
#[inline(never)]
pub(crate) fn ctz64(mut x: u64) -> usize {
    const CTZ4: [u8; 16] = [4, 0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0];
    let lo = (x & 0xf) as usize;
    if lo != 0 {
        return CTZ4[lo] as usize;
    }
    if x == 0 {
        return 64;
    }
    let mut n = 4usize;
    x >>= 4;
    if (x & 0xffff_ffff) == 0 {
        n += 32;
        x >>= 32;
    }
    if (x & 0xffff) == 0 {
        n += 16;
        x >>= 16;
    }
    if (x & 0xff) == 0 {
        n += 8;
        x >>= 8;
    }
    if (x & 0xf) == 0 {
        n += 4;
        x >>= 4;
    }
    n + CTZ4[(x & 0xf) as usize] as usize
}

/// Evaluate bit-vector of `word: u64` weighted by `eq6` (len 64).
#[inline]
pub fn eval_u64_with_eq6(word: u64, eq6: &[GuestGf128]) -> GuestGf128 {
    let mut acc = GuestGf128::ZERO;
    let mut w = word;
    let mut base = 0usize;
    while w != 0 {
        let nib = (w & 0xf) as usize;
        if nib != 0 {
            if (nib & 1) != 0 {
                acc += eq6[base];
            }
            if (nib & 2) != 0 {
                acc += eq6[base + 1];
            }
            if (nib & 4) != 0 {
                acc += eq6[base + 2];
            }
            if (nib & 8) != 0 {
                acc += eq6[base + 3];
            }
        }
        w >>= 4;
        base += 4;
    }
    acc
}
