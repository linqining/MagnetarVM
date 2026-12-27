//! Quadratic Binary Tower Extension Field `GF(2^256) = GF(2^128)[Y] / (Y^2 + Y + X^127)`.
//!
//! Built atop `Gf128 = F_2[X] / (X^128 + X^7 + X^2 + X + 1)`:
//! - In `Gf128`, `Tr_{GF(2^128)/F_2}(X^127) = 1`, so `Y^2 + Y + X^127` is irreducible over `Gf128`.
//! - Every element `z = lo + hi * Y` packs cleanly into one native 256-bit EVM `uint256` word
//!   (`(uint256(hi) << 128) | uint256(lo)` in big-endian `bytes32` calldata).
//! - Addition/subtraction is 256-bit bitwise XOR.
//! - Multiplication uses 3-`Gf128` Karatsuba (`lo = p0 + X^127 * p1`, `hi = p01 + p0`) plus a
//!   carry-free shift-and-XOR `mul_x127`.
//! - Inversion uses the quadratic Galois norm `N(z) = z * z_bar = lo*(lo + hi) + X^127 * hi^2`
//!   in `Gf128`, requiring only **one** `Gf128::inv()` call.

use std::fmt;
use std::ops::{Add, AddAssign, Mul, MulAssign, Sub, SubAssign};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::field::Gf128;

/// Quadratic extension constant `GAMMA = X^127` in `Gf128` (`Tr(X^127) = 1`).
pub const TOWER_GAMMA_X127: Gf128 = Gf128(1u128 << 127);

/// Multiply `u in Gf128` by `X^127` modulo `X^128 + X^7 + X^2 + X + 1` (`0x87`) using pure shifts & XORs.
///
/// Algebraically: write `u = b_0 + X * q` (`b_0 = u & 1`, `q = u >> 1`, `deg(q) <= 126`).
/// Then `u * X^127 = b_0 * X^127 + q * X^128 = (b_0 << 127) + q * 0x87 (mod P(X))`.
#[inline(always)]
pub const fn mul_x127(u: Gf128) -> Gf128 {
    let raw = u.0;
    let b0_term = (raw & 1) << 127;
    let q = raw >> 1; // deg <= 126
    let mask_121 = (1u128 << 121) - 1;
    let q_lo = q & mask_121; // deg <= 120 => deg(q_lo * 0x87) <= 127
    let q_hi = q >> 121; // 6 bits, deg <= 5
    let lo_prod = q_lo ^ (q_lo << 1) ^ (q_lo << 2) ^ (q_lo << 7);
    let p = q_hi ^ (q_hi << 1) ^ (q_hi << 2) ^ (q_hi << 7); // <= 13 bits (deg 121..133)
    let p_in = (p & 0x7f) << 121;
    let t = p >> 7; // overflow bits at deg 128..133 (<= 6 bits)
    let t_red = t ^ (t << 1) ^ (t << 2) ^ (t << 7);
    Gf128(b0_term ^ lo_prod ^ p_in ^ t_red)
}

/// Element `lo + hi * Y` of `GF(2^256) = GF(2^128)[Y] / (Y^2 + Y + X^127)`.
#[derive(Clone, Copy, PartialEq, Eq, Default, Hash, Serialize, Deserialize)]
#[repr(C)]
pub struct Gf256 {
    pub lo: Gf128,
    pub hi: Gf128,
}

impl fmt::Debug for Gf256 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Gf256(hi={:032x}, lo={:032x})", self.hi.0, self.lo.0)
    }
}

impl Gf256 {
    pub const ZERO: Self = Self {
        lo: Gf128::ZERO,
        hi: Gf128::ZERO,
    };
    pub const ONE: Self = Self {
        lo: Gf128::ONE,
        hi: Gf128::ZERO,
    };
    pub const Y: Self = Self {
        lo: Gf128::ZERO,
        hi: Gf128::ONE,
    };

    #[inline(always)]
    pub const fn new(lo: Gf128, hi: Gf128) -> Self {
        Self { lo, hi }
    }

    #[inline(always)]
    pub const fn from_gf128(x: Gf128) -> Self {
        Self {
            lo: x,
            hi: Gf128::ZERO,
        }
    }

    #[inline(always)]
    pub const fn from_u64(x: u64) -> Self {
        Self {
            lo: Gf128(x as u128),
            hi: Gf128::ZERO,
        }
    }

    #[inline(always)]
    pub const fn from_bool(b: bool) -> Self {
        Self {
            lo: Gf128(b as u128),
            hi: Gf128::ZERO,
        }
    }

    #[inline(always)]
    pub const fn is_zero(self) -> bool {
        self.lo.0 == 0 && self.hi.0 == 0
    }

    /// Encode into a canonical 32-byte EVM `bytes32` big-endian word `(uint256(hi) << 128) | uint256(lo)`.
    ///
    /// On EVM, `let w := calldataload(ptr)` yields `lo = and(w, MASK_128)` and `hi = shr(128, w)`
    /// directly with zero endianness byte-swaps.
    #[inline]
    pub fn to_evm_bytes32(self) -> [u8; 32] {
        let mut out = [0u8; 32];
        out[0..16].copy_from_slice(&self.hi.0.to_be_bytes());
        out[16..32].copy_from_slice(&self.lo.0.to_be_bytes());
        out
    }

    /// Decode from a canonical 32-byte EVM `bytes32` big-endian word `(uint256(hi) << 128) | uint256(lo)`.
    #[inline]
    pub fn from_evm_bytes32(bytes: &[u8; 32]) -> Self {
        let hi = u128::from_be_bytes(bytes[0..16].try_into().unwrap());
        let lo = u128::from_be_bytes(bytes[16..32].try_into().unwrap());
        Self {
            lo: Gf128(lo),
            hi: Gf128(hi),
        }
    }

    /// Multiply an extension element `self in GF(2^256)` by a subfield scalar `s in GF(2^128)` (2 `Gf128` muls).
    #[inline(always)]
    pub fn mul_gf128(self, s: Gf128) -> Self {
        Self {
            lo: self.lo * s,
            hi: self.hi * s,
        }
    }

    /// Add a subfield scalar `s in GF(2^128)`.
    #[inline(always)]
    pub fn add_gf128(self, s: Gf128) -> Self {
        Self {
            lo: self.lo + s,
            hi: self.hi,
        }
    }

    /// Frobenius squaring `(a_0 + a_1 Y)^2 = (a_0^2 + X^127 * a_1^2) + a_1^2 * Y`.
    #[inline(always)]
    pub fn square(self) -> Self {
        let lo_sq = self.lo.square();
        let hi_sq = self.hi.square();
        Self {
            lo: lo_sq + mul_x127(hi_sq),
            hi: hi_sq,
        }
    }

    /// Repeated Frobenius `self^(2^k)`.
    #[inline]
    pub fn pow2k(mut self, k: usize) -> Self {
        for _ in 0..k {
            self = self.square();
        }
        self
    }

    /// Multiplicative inverse in `GF(2^256)` via Galois conjugation over `GF(2^128)`:
    /// `z_bar = (lo + hi) + hi * Y`, `N(z) = z * z_bar = lo * (lo + hi) + X^127 * hi^2 in GF(2^128)^*`,
    /// `z^(-1) = z_bar * N(z)^(-1)`.
    #[inline]
    pub fn inv(self) -> Option<Self> {
        if self.is_zero() {
            return None;
        }
        let conj_lo = self.lo + self.hi;
        let norm = self.lo * conj_lo + mul_x127(self.hi.square());
        let norm_inv = norm.inv()?;
        Some(Self {
            lo: conj_lo * norm_inv,
            hi: self.hi * norm_inv,
        })
    }

    /// Montgomery batch inversion over `GF(2^256)`.
    pub fn batch_inv(elems: &[Self]) -> Option<Vec<Self>> {
        let n = elems.len();
        if n == 0 {
            return Some(Vec::new());
        }
        let mut prefix = Vec::with_capacity(n);
        let mut acc = Self::ONE;
        for &e in elems {
            if e.is_zero() {
                return None;
            }
            acc *= e;
            prefix.push(acc);
        }
        let mut inv_acc = acc.inv()?;
        let mut out = vec![Self::ZERO; n];
        for i in (1..n).rev() {
            out[i] = inv_acc * prefix[i - 1];
            inv_acc *= elems[i];
        }
        out[0] = inv_acc;
        Some(out)
    }
}

impl Add for Gf256 {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self {
            lo: self.lo + rhs.lo,
            hi: self.hi + rhs.hi,
        }
    }
}

impl AddAssign for Gf256 {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        self.lo += rhs.lo;
        self.hi += rhs.hi;
    }
}

impl Sub for Gf256 {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        self + rhs
    }
}

impl SubAssign for Gf256 {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) {
        *self += rhs;
    }
}

impl Mul for Gf256 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        let p0 = self.lo * rhs.lo;
        let p1 = self.hi * rhs.hi;
        let p01 = (self.lo + self.hi) * (rhs.lo + rhs.hi);
        Self {
            lo: p0 + mul_x127(p1),
            hi: p01 + p0,
        }
    }
}

impl MulAssign for Gf256 {
    #[inline(always)]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

/// Evaluate `eq(a, b) = prod_i ((1 + a_i)*(1 + b_i) + a_i*b_i) = prod_i (1 + a_i + b_i)`?
/// Note: for arbitrary `a_i, b_i in GF(2^256)`, `eq(a_i, b_i) = a_i * b_i + (1 + a_i) * (1 + b_i) = 1 + a_i + b_i` ONLY when `a_i` or `b_i` is Boolean!
/// For general `a_i, b_i in GF(2^256)`, `a_i*b_i + (1 + a_i)*(1 + b_i) = 1 + a_i + b_i`?
/// Wait: `(1 + a)*(1 + b) + a*b = 1 + a + b + a*b + a*b = 1 + a + b` IDENTICALLY IN CHARACTERISTIC 2!!
/// Wait: careful! At `b = 0`: `1 + a + 0 = 1 + a` (matches `(1-a)(1-0) + a*0`!).
/// At `b = 1`: `1 + a + 1 = a` (matches `(1-a)(1-1) + a*1`!)!
/// Because `2 * a * b = 0` in characteristic 2, the multilinear equality kernel over ANY field of
/// characteristic 2 IS LITERALLY `prod_i (1 + a_i + b_i)` for ALL `a_i, b_i in GF(2^256)`!
#[inline]
pub fn eq_eval_gf256(a: &[Gf256], b: &[Gf256]) -> Gf256 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = Gf256::ONE;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc *= Gf256::ONE + x + y;
    }
    acc
}

/// Expand the `2^k` equality table `out[mask] = eq(r, bits(mask))` (LSB-first: `r[0]` selects bit 0).
pub fn eq_table_gf256(r: &[Gf256]) -> Vec<Gf256> {
    let n = 1usize << r.len();
    let mut table = vec![Gf256::ZERO; n];
    table[0] = Gf256::ONE;
    for (i, &ri) in r.iter().enumerate() {
        let step = 1usize << i;
        let one_plus_r = Gf256::ONE + ri;
        for j in 0..step {
            let v = table[j];
            table[j + step] = v * ri;
            table[j] = v * one_plus_r;
        }
    }
    table
}

/// Evaluate the multilinear extension of a base-field `Gf128` hypercube table `evals` (`len = 2^k`)
/// at an extension-field point `r in GF(2^256)^k`.
pub fn mle_eval_gf128_at_gf256(evals: &[Gf128], r: &[Gf256]) -> Gf256 {
    assert_eq!(evals.len(), 1usize << r.len());
    if r.is_empty() {
        return Gf256::from_gf128(evals[0]);
    }
    let lo_bits = r.len() / 2;
    let eq_lo = eq_table_gf256(&r[..lo_bits]);
    let eq_hi = eq_table_gf256(&r[lo_bits..]);
    let stride = 1usize << lo_bits;
    if eq_hi.len() >= 64 {
        eq_hi
            .par_iter()
            .enumerate()
            .map(|(hi, &whi)| {
                let row = &evals[hi * stride..(hi + 1) * stride];
                let mut row_acc = Gf256::ZERO;
                for (&v, &wlo) in row.iter().zip(eq_lo.iter()) {
                    if !v.is_zero() {
                        row_acc += wlo.mul_gf128(v);
                    }
                }
                row_acc * whi
            })
            .reduce(|| Gf256::ZERO, |a, b| a + b)
    } else {
        let mut total = Gf256::ZERO;
        for (hi, &whi) in eq_hi.iter().enumerate() {
            let row = &evals[hi * stride..(hi + 1) * stride];
            let mut row_acc = Gf256::ZERO;
            for (&v, &wlo) in row.iter().zip(eq_lo.iter()) {
                if !v.is_zero() {
                    row_acc += wlo.mul_gf128(v);
                }
            }
            total += row_acc * whi;
        }
        total
    }
}

/// Evaluate the multilinear extension of a `Gf256` hypercube table `evals` (`len = 2^k`) at `r`.
pub fn mle_eval_gf256(evals: &[Gf256], r: &[Gf256]) -> Gf256 {
    assert_eq!(evals.len(), 1usize << r.len());
    if r.is_empty() {
        return evals[0];
    }
    let eq = eq_table_gf256(r);
    let mut acc = Gf256::ZERO;
    for (&v, &w) in evals.iter().zip(eq.iter()) {
        acc += v * w;
    }
    acc
}

/// Evaluate a multilinear monomial-basis polynomial `coeffs[0..2^k]` at `r[0..k]` (`r[0]` = LSB variable).
pub fn eval_multilinear_monomial_gf256(coeffs: &[Gf256], r: &[Gf256]) -> Gf256 {
    assert_eq!(coeffs.len(), 1usize << r.len());
    let mut cur = coeffs.to_vec();
    let mut half = cur.len() / 2;
    for &ri in r {
        for i in 0..half {
            cur[i] = cur[2 * i] + ri * cur[2 * i + 1];
        }
        cur.truncate(half);
        half /= 2;
    }
    cur[0]
}

/// Fold a `Gf256` Lagrange evaluation table along its LSB variable (`out[i] = v[2i] + r*(v[2i] + v[2i+1])`).
pub fn fold_lsb_gf256_in_place(vals: &mut Vec<Gf256>, r: Gf256) {
    let half = vals.len() / 2;
    for i in 0..half {
        let v0 = vals[2 * i];
        let v1 = vals[2 * i + 1];
        vals[i] = v0 + r * (v0 + v1);
    }
    vals.truncate(half);
}

/// Lift and fold a base-field `Gf128` Lagrange evaluation table along its LSB variable by `r in GF(2^256)`.
pub fn fold_lsb_gf128_to_gf256(vals: &[Gf128], r: Gf256) -> Vec<Gf256> {
    let half = vals.len() / 2;
    let mut out = vec![Gf256::ZERO; half];
    if half >= 4096 {
        out.par_iter_mut().enumerate().for_each(|(i, slot)| {
            let v0 = vals[2 * i];
            let diff = v0 + vals[2 * i + 1];
            *slot = r.mul_gf128(diff).add_gf128(v0);
        });
    } else {
        for i in 0..half {
            let v0 = vals[2 * i];
            let diff = v0 + vals[2 * i + 1];
            out[i] = r.mul_gf128(diff).add_gf128(v0);
        }
    }
    out
}

/// Self-inverse characteristic-2 Boolean hypercube Möbius transform (`Lagrange <-> Multilinear Monomial`)
/// over `Gf128` (`O(n * 2^n)` pure 128-bit XOR, zero multiplications).
pub fn mobius_gf128_in_place(buf: &mut [Gf128]) {
    let n = buf.len();
    assert!(n.is_power_of_two());
    let log_n = n.trailing_zeros() as usize;
    for bit in 0..log_n {
        let step = 1usize << bit;
        let stride = step << 1;
        if n >= 65_536 && stride >= 2048 {
            buf.par_chunks_exact_mut(stride).for_each(|chunk| {
                let (lo, hi) = chunk.split_at_mut(step);
                for (l, h) in lo.iter().zip(hi.iter_mut()) {
                    *h += *l;
                }
            });
        } else {
            for base in (0..n).step_by(stride) {
                for j in 0..step {
                    let v = buf[base + j];
                    buf[base + step + j] += v;
                }
            }
        }
    }
}

/// Self-inverse characteristic-2 Boolean hypercube Möbius transform over `Gf256`.
pub fn mobius_gf256_in_place(buf: &mut [Gf256]) {
    let n = buf.len();
    assert!(n.is_power_of_two());
    let log_n = n.trailing_zeros() as usize;
    for bit in 0..log_n {
        let step = 1usize << bit;
        let stride = step << 1;
        for base in (0..n).step_by(stride) {
            for j in 0..step {
                let v = buf[base + j];
                buf[base + step + j] += v;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tower_gamma_x127_has_trace_one_and_fast_mul_x127_is_exact() {
        // 1. Check Tr_{GF(2^128)/F_2}(X^127) = sum_{k=0..127} (X^127)^(2^k) == 1
        let mut trace = Gf128::ZERO;
        let mut cur = TOWER_GAMMA_X127;
        for _ in 0..128 {
            trace += cur;
            cur = cur.square();
        }
        assert_eq!(
            trace,
            Gf128::ONE,
            "Tr(X^127) must equal 1 so Y^2 + Y + X^127 is irreducible over GF(2^128)"
        );

        // 2. Check mul_x127 matches full Gf128 multiplication across all 128 basis vectors & random words
        for b in 0..128 {
            let basis = Gf128(1u128 << b);
            assert_eq!(mul_x127(basis), basis * TOWER_GAMMA_X127, "basis bit {b}");
        }
        let mut state = 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210u128;
        for _ in 0..4096 {
            state = state
                .wrapping_mul(0x9e37_79b9_7f4a_7c15_f39c_c060_5ced_c835)
                .wrapping_add(0xbf58_476d_1ce4_e5b9);
            let u = Gf128(state);
            assert_eq!(mul_x127(u), u * TOWER_GAMMA_X127);
        }
    }

    #[test]
    fn gf256_field_axioms_frobenius_inversion_and_evm_bytes32() {
        let a = Gf256::new(
            Gf128(0x0123_4567_89ab_cdef_fedc_ba98_7654_3210),
            Gf128(0xf0e1_d2c3_b4a5_9687_7869_5a4b_3c2d_1e0f),
        );
        let b = Gf256::new(
            Gf128(0xdead_beef_cafe_babe_1357_9bdf_2468_ace0),
            Gf128(0x0eca_8642_fdb9_7531_aaaa_5555_cccc_3333),
        );
        let c = Gf256::new(
            Gf128(0x8888_7777_6666_5555_4444_3333_2222_1111),
            Gf128(0x9999_0000_ffff_eeee_dddd_bbbb_1234_5678),
        );

        // Defining polynomial Y^2 + Y + X^127 == 0
        assert_eq!(
            Gf256::Y * Gf256::Y + Gf256::Y + Gf256::from_gf128(TOWER_GAMMA_X127),
            Gf256::ZERO
        );

        // Commutativity, associativity, distributivity
        assert_eq!(a * b, b * a);
        assert_eq!((a * b) * c, a * (b * c));
        assert_eq!(a * (b + c), a * b + a * c);
        assert_eq!(a * Gf256::ONE, a);
        assert_eq!(a + a, Gf256::ZERO);

        // Squaring, Frobenius homomorphism, and Fermat z^(2^256) == z
        assert_eq!(a.square(), a * a);
        assert_eq!((a + b).square(), a.square() + b.square());
        assert_eq!((a * b).square(), a.square() * b.square());
        assert_eq!(a.pow2k(256), a);
        assert_ne!(a.pow2k(128), a, "non-subfield element must not lie in GF(2^128)");

        // Galois-norm inversion and batch inversion
        let inv_a = a.inv().expect("non-zero element in GF(2^256) is invertible");
        assert_eq!(a * inv_a, Gf256::ONE);
        assert_eq!(Gf256::ZERO.inv(), None);

        let batch = Gf256::batch_inv(&[a, b, c]).unwrap();
        assert_eq!(batch[0], inv_a);
        assert_eq!(b * batch[1], Gf256::ONE);
        assert_eq!(c * batch[2], Gf256::ONE);

        // EVM bytes32 big-endian layout
        let enc = a.to_evm_bytes32();
        assert_eq!(&enc[0..16], &a.hi.0.to_be_bytes());
        assert_eq!(&enc[16..32], &a.lo.0.to_be_bytes());
        assert_eq!(Gf256::from_evm_bytes32(&enc), a);
    }

    #[test]
    fn mobius_transform_matches_mle_evaluation() {
        let k = 7usize;
        let evals: Vec<Gf128> = (0..(1usize << k))
            .map(|i| Gf128(((i as u128).wrapping_mul(0x9e37_79b9_7f4a_7c15)) ^ ((i as u128) << 83)))
            .collect();
        let r: Vec<Gf256> = (0..k)
            .map(|i| {
                Gf256::new(
                    Gf128(0x1111 + (i as u128) * 97),
                    Gf128(0x2222 + (i as u128) * 131),
                )
            })
            .collect();

        let mle_val = mle_eval_gf128_at_gf256(&evals, &r);

        let mut mono = evals.clone();
        mobius_gf128_in_place(&mut mono);
        let mono_gf256: Vec<Gf256> = mono.iter().copied().map(Gf256::from_gf128).collect();
        let mono_val = eval_multilinear_monomial_gf256(&mono_gf256, &r);
        assert_eq!(mle_val, mono_val);

        // Self-inverse check
        mobius_gf128_in_place(&mut mono);
        assert_eq!(mono, evals);
    }
}
