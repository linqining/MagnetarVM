//! Hardware-accelerated binary field arithmetic for Magnetar.
//!
//! Primary extension field: `GF(2^128) = F_2[X] / (X^128 + X^7 + X^2 + X + 1)`
//! (polynomial basis, GHASH modulus `0x87`).
//!
//! Uses 100% NEON-register ARM64 `vmull_p64`/`vmull_high_p64` with 2-pmull `0x87`
//! reduction (zero NEON<->GPR transfers!) on aarch64, and `PCLMULQDQ` on x86_64.

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::ops::{Add, AddAssign, BitXor, BitXorAssign, Mul, MulAssign, Neg, Sub, SubAssign};

/// Element of `K = GF(2^128) = F_2[X] / (X^128 + X^7 + X^2 + X + 1)`.
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(transparent)]
pub struct Gf128(pub u128);

unsafe impl Zeroable for Gf128 {}
unsafe impl Pod for Gf128 {}

impl Gf128 {
    pub const ZERO: Self = Self(0);
    pub const ONE: Self = Self(1);

    #[inline(always)]
    pub const fn new(v: u128) -> Self {
        Self(v)
    }

    #[inline(always)]
    pub const fn from_u64(v: u64) -> Self {
        Self(v as u128)
    }

    #[inline(always)]
    pub const fn from_bool(b: bool) -> Self {
        Self(b as u128)
    }

    #[inline(always)]
    pub const fn raw(self) -> u128 {
        self.0
    }

    #[inline(always)]
    pub const fn is_zero(self) -> bool {
        self.0 == 0
    }

    /// Squaring in `GF(2^128)`: `(a0 + a1*X^64)^2 = a0^2 + a1^2*X^128`.
    #[inline(always)]
    pub fn square(self) -> Self {
        #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
        {
            return unsafe { square_neon(self.0) };
        }
        #[cfg(all(target_arch = "aarch64", not(target_feature = "aes")))]
        {
            if std::arch::is_aarch64_feature_detected!("aes") {
                return unsafe { square_neon(self.0) };
            }
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
        {
            return unsafe { square_x86(self.0) };
        }
        #[cfg(all(target_arch = "x86_64", not(target_feature = "pclmulqdq")))]
        {
            if std::is_x86_feature_detected!("pclmulqdq") {
                return unsafe { square_x86(self.0) };
            }
        }
        #[allow(unreachable_code)]
        {
            self * self
        }
    }

    /// Frobenius power `self^(2^k)`.
    #[inline]
    pub fn pow2k(mut self, k: usize) -> Self {
        for _ in 0..k {
            self = self.square();
        }
        self
    }

    /// Multiplicative inverse in `GF(2^128)` via Itoh–Tsujii addition chain.
    pub fn inv(self) -> Option<Self> {
        if self.0 == 0 {
            return None;
        }
        let x1 = self;
        let x2 = x1.square() * x1;
        let x3 = x2.square() * x1;
        let x6 = x3.pow2k(3) * x3;
        let x7 = x6.square() * x1;
        let x14 = x7.pow2k(7) * x7;
        let x15 = x14.square() * x1;
        let x30 = x15.pow2k(15) * x15;
        let x31 = x30.square() * x1;
        let x62 = x31.pow2k(31) * x31;
        let x63 = x62.square() * x1;
        let x126 = x63.pow2k(63) * x63;
        let x127 = x126.square() * x1;
        Some(x127.square())
    }

    /// Batch inversion (Montgomery's trick).
    pub fn batch_inv(values: &[Self]) -> Option<Vec<Self>> {
        if values.is_empty() {
            return Some(Vec::new());
        }
        let mut prefix = Vec::with_capacity(values.len());
        let mut acc = Self::ONE;
        for &v in values {
            if v.is_zero() {
                return None;
            }
            acc *= v;
            prefix.push(acc);
        }
        let mut inv_acc = acc.inv()?;
        let mut out = vec![Self::ZERO; values.len()];
        for i in (1..values.len()).rev() {
            out[i] = inv_acc * prefix[i - 1];
            inv_acc *= values[i];
        }
        out[0] = inv_acc;
        Some(out)
    }

    /// Fast 128x64 carryless multiply `self * Gf128(rhs as u128)` using only 3 `pmull`s.
    #[inline(always)]
    pub fn mul_u64(self, rhs: u64) -> Self {
        if rhs == 0 {
            return Self::ZERO;
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
        {
            return unsafe { mul_u64_neon(self.0, rhs) };
        }
        #[cfg(all(target_arch = "aarch64", not(target_feature = "aes")))]
        {
            if std::arch::is_aarch64_feature_detected!("aes") {
                return unsafe { mul_u64_neon(self.0, rhs) };
            }
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
        {
            return unsafe { mul_u64_x86(self.0, rhs) };
        }
        #[cfg(all(target_arch = "x86_64", not(target_feature = "pclmulqdq")))]
        {
            if std::is_x86_feature_detected!("pclmulqdq") {
                return unsafe { mul_u64_x86(self.0, rhs) };
            }
        }
        #[allow(unreachable_code)]
        {
            self * Self(rhs as u128)
        }
    }

    /// Multiply by `X` (the polynomial generator `2`).
    #[inline(always)]
    pub const fn mul_x(self) -> Self {
        let hi = (self.0 >> 127) & 1;
        Self((self.0 << 1) ^ (0u128.wrapping_sub(hi) & 0x87))
    }

    /// Multiply slice in place by scalar `s`.
    #[inline]
    pub fn mul_slice_assign(slice: &mut [Self], s: Self) {
        if s == Self::ONE || slice.is_empty() {
            return;
        }
        if s == Self::ZERO {
            slice.fill(Self::ZERO);
            return;
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
        {
            unsafe { mul_slice_neon(slice, s.0) };
            return;
        }
        #[cfg(all(target_arch = "aarch64", not(target_feature = "aes")))]
        {
            if std::arch::is_aarch64_feature_detected!("aes") {
                unsafe { mul_slice_neon(slice, s.0) };
                return;
            }
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("pclmulqdq") {
                unsafe { mul_slice_x86(slice, s.0) };
                return;
            }
        }
        #[allow(unreachable_code)]
        for v in slice.iter_mut() {
            *v *= s;
        }
    }

    /// Butterfly step for additive NTT: `u[i] ^= lambda * w[i]; w[i] ^= u[i];`
    #[inline]
    pub fn ntt_butterfly_slice(u: &mut [Self], w: &mut [Self], lambda: Self) {
        debug_assert_eq!(u.len(), w.len());
        if lambda == Self::ZERO {
            for (ui, wi) in u.iter_mut().zip(w.iter_mut()) {
                wi.0 ^= ui.0;
            }
            return;
        }
        if lambda == Self::ONE {
            for (ui, wi) in u.iter_mut().zip(w.iter_mut()) {
                let u_new = ui.0 ^ wi.0;
                ui.0 = u_new;
                wi.0 ^= u_new;
            }
            return;
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
        {
            unsafe { ntt_butterfly_neon(u, w, lambda.0) };
            return;
        }
        #[cfg(all(target_arch = "aarch64", not(target_feature = "aes")))]
        {
            if std::arch::is_aarch64_feature_detected!("aes") {
                unsafe { ntt_butterfly_neon(u, w, lambda.0) };
                return;
            }
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("pclmulqdq") {
                unsafe { ntt_butterfly_x86(u, w, lambda.0) };
                return;
            }
        }
        #[allow(unreachable_code)]
        for (ui, wi) in u.iter_mut().zip(w.iter_mut()) {
            let u_new = *ui + lambda * *wi;
            *ui = u_new;
            *wi += u_new;
        }
    }

    /// Dot product `sum_i a[i] * b[i]` with deferred 256->128 reduction.
    #[inline]
    pub fn dot(a: &[Self], b: &[Self]) -> Self {
        debug_assert_eq!(a.len(), b.len());
        #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
        {
            return unsafe { dot_neon(a, b) };
        }
        #[cfg(all(target_arch = "aarch64", not(target_feature = "aes")))]
        {
            if std::arch::is_aarch64_feature_detected!("aes") {
                return unsafe { dot_neon(a, b) };
            }
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("pclmulqdq") {
                return unsafe { dot_x86(a, b) };
            }
        }
        #[allow(unreachable_code)]
        {
            let mut acc = Self::ZERO;
            for (&x, &y) in a.iter().zip(b.iter()) {
                acc += x * y;
            }
            acc
        }
    }

    /// Sum-check degree-2 pair sums `(sum f[2i]*g[2i], sum (f[2i]^f[2i+1])*(g[2i]^g[2i+1]))`
    /// with pure-NEON deferred reduction (reduces ONCE per slice!).
    #[inline]
    pub fn product2_sum(f: &[Self], g: &[Self]) -> (Self, Self) {
        debug_assert_eq!(f.len(), g.len());
        debug_assert_eq!(f.len() & 1, 0);
        #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
        {
            return unsafe { product2_sum_neon(f, g) };
        }
        #[cfg(all(target_arch = "aarch64", not(target_feature = "aes")))]
        {
            if std::arch::is_aarch64_feature_detected!("aes") {
                return unsafe { product2_sum_neon(f, g) };
            }
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("pclmulqdq") {
                return unsafe { product2_sum_x86(f, g) };
            }
        }
        #[allow(unreachable_code)]
        {
            let half = f.len() / 2;
            let mut s0 = Self::ZERO;
            let mut s2 = Self::ZERO;
            for i in 0..half {
                let f0 = f[2 * i];
                let f1 = f[2 * i + 1];
                let g0 = g[2 * i];
                let g1 = g[2 * i + 1];
                s0 += f0 * g0;
                s2 += (f0 + f1) * (g0 + g1);
            }
            (s0, s2)
        }
    }

    /// `dst[i] ^= src[i]`.
    #[inline]
    pub fn xor_assign_slice(dst: &mut [Self], src: &[Self]) {
        debug_assert_eq!(dst.len(), src.len());
        for (d, s) in dst.iter_mut().zip(src.iter()) {
            d.0 ^= s.0;
        }
    }

    /// Parallel `dst[i] ^= src[i]` when `dst.len() >= 32_768`.
    #[inline]
    pub fn par_xor_assign_slice(dst: &mut [Self], src: &[Self]) {
        debug_assert_eq!(dst.len(), src.len());
        if dst.len() >= 32_768 {
            use rayon::prelude::*;
            dst.par_chunks_mut(16_384)
                .zip(src.par_chunks(16_384))
                .for_each(|(d, s)| Self::xor_assign_slice(d, s));
        } else {
            Self::xor_assign_slice(dst, src);
        }
    }

    /// `dst[i] ^= scalar * src[i]`.
    #[inline]
    pub fn axpy_slice(dst: &mut [Self], src: &[Self], scalar: Self) {
        debug_assert_eq!(dst.len(), src.len());
        if scalar == Self::ZERO {
            return;
        }
        if scalar == Self::ONE {
            Self::xor_assign_slice(dst, src);
            return;
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
        {
            unsafe { axpy_neon(dst, src, scalar.0) };
            return;
        }
        #[cfg(all(target_arch = "aarch64", not(target_feature = "aes")))]
        {
            if std::arch::is_aarch64_feature_detected!("aes") {
                unsafe { axpy_neon(dst, src, scalar.0) };
                return;
            }
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("pclmulqdq") {
                unsafe { axpy_x86(dst, src, scalar.0) };
                return;
            }
        }
        #[allow(unreachable_code)]
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d += scalar * s;
        }
    }

    /// Parallel `dst[i] ^= scalar * src[i]` when `dst.len() >= 32_768`.
    #[inline]
    pub fn par_axpy_slice(dst: &mut [Self], src: &[Self], scalar: Self) {
        debug_assert_eq!(dst.len(), src.len());
        if scalar == Self::ZERO {
            return;
        }
        if scalar == Self::ONE {
            Self::par_xor_assign_slice(dst, src);
            return;
        }
        if dst.len() >= 32_768 {
            use rayon::prelude::*;
            dst.par_chunks_mut(16_384)
                .zip(src.par_chunks(16_384))
                .for_each(|(d, s)| Self::axpy_slice(d, s, scalar));
        } else {
            Self::axpy_slice(dst, src, scalar);
        }
    }

    /// Sum-check degree-2 pair sums across two disjoint block slices:
    /// returns `(sum_k f0[k]*g0[k], sum_k (f0[k]^f1[k])*(g0[k]^g1[k]))` with deferred reduction.
    #[inline]
    pub fn product2_sum_disjoint(f0: &[Self], f1: &[Self], g0: &[Self], g1: &[Self]) -> (Self, Self) {
        debug_assert_eq!(f0.len(), f1.len());
        debug_assert_eq!(f0.len(), g0.len());
        debug_assert_eq!(f0.len(), g1.len());
        #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
        {
            return unsafe { product2_sum_disjoint_neon(f0, f1, g0, g1) };
        }
        #[cfg(all(target_arch = "aarch64", not(target_feature = "aes")))]
        {
            if std::arch::is_aarch64_feature_detected!("aes") {
                return unsafe { product2_sum_disjoint_neon(f0, f1, g0, g1) };
            }
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("pclmulqdq") {
                return unsafe { product2_sum_disjoint_x86(f0, f1, g0, g1) };
            }
        }
        #[allow(unreachable_code)]
        {
            let mut s0 = Self::ZERO;
            let mut s2 = Self::ZERO;
            for k in 0..f0.len() {
                let a0 = f0[k];
                let a1 = f1[k];
                let b0 = g0[k];
                let b1 = g1[k];
                s0 += a0 * b0;
                s2 += (a0 + a1) * (b0 + b1);
            }
            (s0, s2)
        }
    }

    #[inline(always)]
    pub const fn to_le_bytes(self) -> [u8; 16] {
        self.0.to_le_bytes()
    }

    #[inline(always)]
    pub const fn from_le_bytes(bytes: [u8; 16]) -> Self {
        Self(u128::from_le_bytes(bytes))
    }
}

/// Pure-NEON 128x128 carryless multiply + 2-pmull reduction mod `X^128 + 0x87`.
///
/// Zero NEON <-> GPR register transfers!
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,aes")]
#[inline]
unsafe fn mul_neon_vec(
    a: core::arch::aarch64::uint64x2_t,
    b: core::arch::aarch64::uint64x2_t,
    b_xor: core::arch::aarch64::poly64x2_t,
    poly_vec: core::arch::aarch64::poly64x2_t,
) -> core::arch::aarch64::uint64x2_t {
    use core::arch::aarch64::*;
    let zero = vdupq_n_u8(0);
    let ap = vreinterpretq_p64_u64(a);
    let bp = vreinterpretq_p64_u64(b);

    // Karatsuba: 3 pmull instructions, all in NEON registers
    let z0: uint64x2_t = core::mem::transmute(vmull_p64(
        vgetq_lane_u64::<0>(a),
        vgetq_lane_u64::<0>(b),
    ));
    let z2: uint64x2_t = core::mem::transmute(vmull_high_p64(ap, bp));
    // a_xor = (a0 ^ a1) in high lane for vmull_high_p64
    let a_swap = vextq_u64::<1>(a, a);
    let a_xor = vreinterpretq_p64_u64(veorq_u64(a, a_swap));
    let z1_raw: uint64x2_t = core::mem::transmute(vmull_high_p64(a_xor, b_xor));
    let z1 = veorq_u64(veorq_u64(z1_raw, z0), z2);

    // Combine into 256-bit (lo, hi) using vextq_u8 (single-cycle NEON byte shift!)
    let z1_b = vreinterpretq_u8_u64(z1);
    let z1_shl64 = vreinterpretq_u64_u8(vextq_u8::<8>(zero, z1_b));
    let z1_shr64 = vreinterpretq_u64_u8(vextq_u8::<8>(z1_b, zero));
    let lo = veorq_u64(z0, z1_shl64);
    let hi = veorq_u64(z2, z1_shr64);

    // 2-pmull reduction mod X^128 + 0x87 (pure NEON!):
    // p1 = hi_1 * 0x87 (71 bits: low 64 -> bits 64..127, high 7 -> xor into hi_0)
    let p1: uint64x2_t = core::mem::transmute(vmull_high_p64(vreinterpretq_p64_u64(hi), poly_vec));
    let p1_b = vreinterpretq_u8_u64(p1);
    let p1_lo_shl64 = vreinterpretq_u64_u8(vextq_u8::<8>(zero, p1_b));
    let p1_hi_shr64 = vreinterpretq_u64_u8(vextq_u8::<8>(p1_b, zero));
    // hi_adj has (hi_0 ^ p1_hi) in lane 0; move to lane 1 via vextq_u64::<1> for vmull_high_p64
    let hi_adj = veorq_u64(hi, p1_hi_shr64);
    let hi_adj_hi = vreinterpretq_p64_u64(vextq_u64::<1>(hi_adj, hi_adj));
    let p0: uint64x2_t = core::mem::transmute(vmull_high_p64(hi_adj_hi, poly_vec));

    veorq_u64(veorq_u64(lo, p0), p1_lo_shl64)
}

/// Pure-NEON 256->128 reduction mod `X^128 + 0x87`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,aes")]
#[inline]
unsafe fn reduce_neon_vec(
    lo: core::arch::aarch64::uint64x2_t,
    hi: core::arch::aarch64::uint64x2_t,
) -> core::arch::aarch64::uint64x2_t {
    use core::arch::aarch64::*;
    let zero = vdupq_n_u8(0);
    let poly_vec = vreinterpretq_p64_u64(vdupq_n_u64(0x87));
    let p1: uint64x2_t = core::mem::transmute(vmull_high_p64(vreinterpretq_p64_u64(hi), poly_vec));
    let p1_b = vreinterpretq_u8_u64(p1);
    let p1_lo_shl64 = vreinterpretq_u64_u8(vextq_u8::<8>(zero, p1_b));
    let p1_hi_shr64 = vreinterpretq_u64_u8(vextq_u8::<8>(p1_b, zero));
    let hi_adj = veorq_u64(hi, p1_hi_shr64);
    let hi_adj_hi = vreinterpretq_p64_u64(vextq_u64::<1>(hi_adj, hi_adj));
    let p0: uint64x2_t = core::mem::transmute(vmull_high_p64(hi_adj_hi, poly_vec));
    veorq_u64(veorq_u64(lo, p0), p1_lo_shl64)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,aes")]
#[inline]
unsafe fn mul_neon(a: u128, b: u128) -> Gf128 {
    use core::arch::aarch64::*;
    let av: uint64x2_t = core::mem::transmute(a);
    let bv: uint64x2_t = core::mem::transmute(b);
    let b_swap = vextq_u64::<1>(bv, bv);
    let b_xor = vreinterpretq_p64_u64(veorq_u64(bv, b_swap));
    let poly_vec = vreinterpretq_p64_u64(vdupq_n_u64(0x87));
    let res = mul_neon_vec(av, bv, b_xor, poly_vec);
    Gf128(core::mem::transmute(res))
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,aes")]
#[inline]
unsafe fn mul_u64_neon(a: u128, b: u64) -> Gf128 {
    use core::arch::aarch64::*;
    let av: uint64x2_t = core::mem::transmute(a);
    let bv = vdupq_n_u64(b);
    let poly_vec = vreinterpretq_p64_u64(vdupq_n_u64(0x87));
    let zero = vdupq_n_u8(0);
    // p_lo = a_lo * b (lane 0), p_hi = a_hi * b (lane 1) — stays 100% in NEON registers!
    let p_lo: uint64x2_t = core::mem::transmute(vmull_p64(
        vgetq_lane_u64::<0>(av),
        vgetq_lane_u64::<0>(bv),
    ));
    let p_hi: uint64x2_t = core::mem::transmute(vmull_high_p64(
        vreinterpretq_p64_u64(av),
        vreinterpretq_p64_u64(bv),
    ));
    let p_hi_shl64 = vreinterpretq_u64_u8(vextq_u8::<8>(zero, vreinterpretq_u8_u64(p_hi)));
    // Since deg(p_hi) <= 126, deg(p_hi_hi) <= 62, so deg(p_hi_hi * 0x87) <= 69 < 128 (single reduction!).
    let red: uint64x2_t = core::mem::transmute(vmull_high_p64(
        vreinterpretq_p64_u64(p_hi),
        poly_vec,
    ));
    Gf128(core::mem::transmute(veorq_u64(
        veorq_u64(p_lo, p_hi_shl64),
        red,
    )))
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,aes")]
#[inline]
unsafe fn square_neon(a: u128) -> Gf128 {
    use core::arch::aarch64::*;
    let av: uint64x2_t = core::mem::transmute(a);
    let ap = vreinterpretq_p64_u64(av);
    let lo: uint64x2_t = core::mem::transmute(vmull_p64(
        vgetq_lane_u64::<0>(av),
        vgetq_lane_u64::<0>(av),
    ));
    let hi: uint64x2_t = core::mem::transmute(vmull_high_p64(ap, ap));
    Gf128(core::mem::transmute(reduce_neon_vec(lo, hi)))
}

/// Precomputed fixed multiplier `b` over `GF(2^128) = F_2[X]/(X^128 + 0x87)`.
///
/// Precomputes `b_sh = (b * X^64) mod (X^128 + 0x87) = s0 + s1 * X^64` (`deg(b1 * 0x87) <= 70 < 128`)
/// and packs `b_lo_pair = (b0, s0)` and `b_hi_pair = (b1, s1)`.
/// Then for any `a = a0 + a1 * X^64`:
/// - `L = a0 * b0 ^ a1 * s0` (`deg <= 126`, no reduction needed!)
/// - `Q = a0 * b1 ^ a1 * s1` (`deg <= 126 => deg(Q_hi) <= 62 => deg(Q_hi * 0x87) <= 69 < 128`!)
/// - `a * b = L ^ (Q_lo << 64) ^ (Q_hi * 0x87)` in **10 NEON instructions** (vs 18 for Karatsuba,
///   with 4 independent `pmull`s, 1 `vextq` instead of 6, and 1-stage reduction instead of 2!).
///
/// Crucially, `b -> (b_lo_pair, b_hi_pair)` is `F_2`-linear, so `FixedGf128(x ^ y) = FixedGf128(x) ^ FixedGf128(y)`!
#[derive(Clone, Copy)]
pub struct FixedGf128 {
    #[cfg(target_arch = "aarch64")]
    pub(crate) b_lo: [u64; 2],
    #[cfg(target_arch = "aarch64")]
    pub(crate) b_hi: [u64; 2],
    #[cfg(not(target_arch = "aarch64"))]
    pub(crate) raw: Gf128,
}

impl FixedGf128 {
    pub const ZERO: Self = Self {
        #[cfg(target_arch = "aarch64")]
        b_lo: [0, 0],
        #[cfg(target_arch = "aarch64")]
        b_hi: [0, 0],
        #[cfg(not(target_arch = "aarch64"))]
        raw: Gf128::ZERO,
    };

    #[inline(always)]
    pub fn new(b: Gf128) -> Self {
        #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
        {
            return unsafe { fixed_gf128_new_neon(b.0) };
        }
        #[cfg(all(target_arch = "aarch64", not(target_feature = "aes")))]
        {
            if std::arch::is_aarch64_feature_detected!("aes") {
                return unsafe { fixed_gf128_new_neon(b.0) };
            }
            let b0 = b.0 as u64;
            let b1 = (b.0 >> 64) as u64;
            let b_sh = ((b0 as u128) << 64) ^ mul_soft(b1 as u128, 0x87).0;
            return Self {
                b_lo: [b0, b_sh as u64],
                b_hi: [b1, (b_sh >> 64) as u64],
            };
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            Self { raw: b }
        }
    }

    #[inline(always)]
    pub fn xor(self, rhs: Self) -> Self {
        #[cfg(target_arch = "aarch64")]
        {
            Self {
                b_lo: [self.b_lo[0] ^ rhs.b_lo[0], self.b_lo[1] ^ rhs.b_lo[1]],
                b_hi: [self.b_hi[0] ^ rhs.b_hi[0], self.b_hi[1] ^ rhs.b_hi[1]],
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            Self {
                raw: self.raw + rhs.raw,
            }
        }
    }

    #[inline(always)]
    pub fn mul(self, a: Gf128) -> Gf128 {
        #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
        {
            return unsafe {
                use core::arch::aarch64::*;
                let av: uint64x2_t = core::mem::transmute(a.0);
                let blo: uint64x2_t = core::mem::transmute(self.b_lo);
                let bhi: uint64x2_t = core::mem::transmute(self.b_hi);
                let poly_vec = vreinterpretq_p64_u64(vdupq_n_u64(0x87));
                let zero = vdupq_n_u8(0);
                Gf128(core::mem::transmute(mul_fixed_neon_vec(
                    av, blo, bhi, poly_vec, zero,
                )))
            };
        }
        #[cfg(all(target_arch = "aarch64", not(target_feature = "aes")))]
        {
            if std::arch::is_aarch64_feature_detected!("aes") {
                return unsafe {
                    use core::arch::aarch64::*;
                    let av: uint64x2_t = core::mem::transmute(a.0);
                    let blo: uint64x2_t = core::mem::transmute(self.b_lo);
                    let bhi: uint64x2_t = core::mem::transmute(self.b_hi);
                    let poly_vec = vreinterpretq_p64_u64(vdupq_n_u64(0x87));
                    let zero = vdupq_n_u8(0);
                    Gf128(core::mem::transmute(mul_fixed_neon_vec(
                        av, blo, bhi, poly_vec, zero,
                    )))
                };
            }
            return Gf128((self.b_lo[0] as u128) | ((self.b_hi[0] as u128) << 64)) * a;
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            self.raw * a
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,aes")]
#[inline]
unsafe fn fixed_gf128_new_neon(b: u128) -> FixedGf128 {
    use core::arch::aarch64::*;
    let zero = vdupq_n_u8(0);
    let poly_vec = vreinterpretq_p64_u64(vdupq_n_u64(0x87));
    let bv: uint64x2_t = core::mem::transmute(b);
    let b_shl64 = vreinterpretq_u64_u8(vextq_u8::<8>(zero, vreinterpretq_u8_u64(bv)));
    let b1_red: uint64x2_t =
        core::mem::transmute(vmull_high_p64(vreinterpretq_p64_u64(bv), poly_vec));
    let b_sh = veorq_u64(b_shl64, b1_red);
    let b_lo = vzip1q_u64(bv, b_sh);
    let b_hi = vzip2q_u64(bv, b_sh);
    FixedGf128 {
        b_lo: core::mem::transmute(b_lo),
        b_hi: core::mem::transmute(b_hi),
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,aes")]
#[inline]
pub(crate) unsafe fn mul_fixed_neon_vec(
    a: core::arch::aarch64::uint64x2_t,
    b_lo: core::arch::aarch64::uint64x2_t,
    b_hi: core::arch::aarch64::uint64x2_t,
    poly_vec: core::arch::aarch64::poly64x2_t,
    zero: core::arch::aarch64::uint8x16_t,
) -> core::arch::aarch64::uint64x2_t {
    use core::arch::aarch64::*;
    let ap = vreinterpretq_p64_u64(a);
    let blo_p = vreinterpretq_p64_u64(b_lo);
    let bhi_p = vreinterpretq_p64_u64(b_hi);
    let a0 = vgetq_lane_u64::<0>(a);

    let l0: uint64x2_t = core::mem::transmute(vmull_p64(a0, vgetq_lane_u64::<0>(b_lo)));
    let l1: uint64x2_t = core::mem::transmute(vmull_high_p64(ap, blo_p));
    let q0: uint64x2_t = core::mem::transmute(vmull_p64(a0, vgetq_lane_u64::<0>(b_hi)));
    let q1: uint64x2_t = core::mem::transmute(vmull_high_p64(ap, bhi_p));

    let l = veorq_u64(l0, l1);
    let q = veorq_u64(q0, q1);
    let q_shl64 = vreinterpretq_u64_u8(vextq_u8::<8>(zero, vreinterpretq_u8_u64(q)));
    let red: uint64x2_t = core::mem::transmute(vmull_high_p64(vreinterpretq_p64_u64(q), poly_vec));
    veorq_u64(veorq_u64(l, q_shl64), red)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,aes")]
unsafe fn mul_slice_neon(slice: &mut [Gf128], s: u128) {
    use core::arch::aarch64::*;
    let fx = fixed_gf128_new_neon(s);
    let blo: uint64x2_t = core::mem::transmute(fx.b_lo);
    let bhi: uint64x2_t = core::mem::transmute(fx.b_hi);
    let poly_vec = vreinterpretq_p64_u64(vdupq_n_u64(0x87));
    let zero = vdupq_n_u8(0);
    let ptr = slice.as_mut_ptr() as *mut u64;
    let len = slice.len();
    let mut i = 0;
    while i + 4 <= len {
        let a0 = vld1q_u64(ptr.add(i * 2));
        let a1 = vld1q_u64(ptr.add((i + 1) * 2));
        let a2 = vld1q_u64(ptr.add((i + 2) * 2));
        let a3 = vld1q_u64(ptr.add((i + 3) * 2));
        let r0 = mul_fixed_neon_vec(a0, blo, bhi, poly_vec, zero);
        let r1 = mul_fixed_neon_vec(a1, blo, bhi, poly_vec, zero);
        let r2 = mul_fixed_neon_vec(a2, blo, bhi, poly_vec, zero);
        let r3 = mul_fixed_neon_vec(a3, blo, bhi, poly_vec, zero);
        vst1q_u64(ptr.add(i * 2), r0);
        vst1q_u64(ptr.add((i + 1) * 2), r1);
        vst1q_u64(ptr.add((i + 2) * 2), r2);
        vst1q_u64(ptr.add((i + 3) * 2), r3);
        i += 4;
    }
    while i < len {
        let a0 = vld1q_u64(ptr.add(i * 2));
        let r0 = mul_fixed_neon_vec(a0, blo, bhi, poly_vec, zero);
        vst1q_u64(ptr.add(i * 2), r0);
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,aes")]
unsafe fn ntt_butterfly_neon(u: &mut [Gf128], w: &mut [Gf128], lambda: u128) {
    use core::arch::aarch64::*;
    let fx = fixed_gf128_new_neon(lambda);
    let blo: uint64x2_t = core::mem::transmute(fx.b_lo);
    let bhi: uint64x2_t = core::mem::transmute(fx.b_hi);
    let poly_vec = vreinterpretq_p64_u64(vdupq_n_u64(0x87));
    let zero = vdupq_n_u8(0);
    let len = u.len();
    let u_ptr = u.as_mut_ptr() as *mut u64;
    let w_ptr = w.as_mut_ptr() as *mut u64;
    let mut i = 0;
    // 4x unrolled with 10-instruction fixed-twiddle kernel to saturate all Apple Silicon NEON/PMULL pipes!
    while i + 4 <= len {
        let w0 = vld1q_u64(w_ptr.add(i * 2));
        let w1 = vld1q_u64(w_ptr.add((i + 1) * 2));
        let w2 = vld1q_u64(w_ptr.add((i + 2) * 2));
        let w3 = vld1q_u64(w_ptr.add((i + 3) * 2));
        let u0 = vld1q_u64(u_ptr.add(i * 2));
        let u1 = vld1q_u64(u_ptr.add((i + 1) * 2));
        let u2 = vld1q_u64(u_ptr.add((i + 2) * 2));
        let u3 = vld1q_u64(u_ptr.add((i + 3) * 2));
        let p0 = mul_fixed_neon_vec(w0, blo, bhi, poly_vec, zero);
        let p1 = mul_fixed_neon_vec(w1, blo, bhi, poly_vec, zero);
        let p2 = mul_fixed_neon_vec(w2, blo, bhi, poly_vec, zero);
        let p3 = mul_fixed_neon_vec(w3, blo, bhi, poly_vec, zero);
        let u0_new = veorq_u64(u0, p0);
        let u1_new = veorq_u64(u1, p1);
        let u2_new = veorq_u64(u2, p2);
        let u3_new = veorq_u64(u3, p3);
        vst1q_u64(u_ptr.add(i * 2), u0_new);
        vst1q_u64(u_ptr.add((i + 1) * 2), u1_new);
        vst1q_u64(u_ptr.add((i + 2) * 2), u2_new);
        vst1q_u64(u_ptr.add((i + 3) * 2), u3_new);
        vst1q_u64(w_ptr.add(i * 2), veorq_u64(w0, u0_new));
        vst1q_u64(w_ptr.add((i + 1) * 2), veorq_u64(w1, u1_new));
        vst1q_u64(w_ptr.add((i + 2) * 2), veorq_u64(w2, u2_new));
        vst1q_u64(w_ptr.add((i + 3) * 2), veorq_u64(w3, u3_new));
        i += 4;
    }
    while i < len {
        let w0 = vld1q_u64(w_ptr.add(i * 2));
        let u0 = vld1q_u64(u_ptr.add(i * 2));
        let p0 = mul_fixed_neon_vec(w0, blo, bhi, poly_vec, zero);
        let u0_new = veorq_u64(u0, p0);
        let w0_new = veorq_u64(w0, u0_new);
        vst1q_u64(u_ptr.add(i * 2), u0_new);
        vst1q_u64(w_ptr.add(i * 2), w0_new);
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,aes")]
unsafe fn axpy_neon(dst: &mut [Gf128], src: &[Gf128], s: u128) {
    use core::arch::aarch64::*;
    let fx = fixed_gf128_new_neon(s);
    let blo: uint64x2_t = core::mem::transmute(fx.b_lo);
    let bhi: uint64x2_t = core::mem::transmute(fx.b_hi);
    let poly_vec = vreinterpretq_p64_u64(vdupq_n_u64(0x87));
    let zero = vdupq_n_u8(0);
    let len = dst.len();
    let d_ptr = dst.as_mut_ptr() as *mut u64;
    let s_ptr = src.as_ptr() as *const u64;
    let mut i = 0;
    while i + 4 <= len {
        let s0 = vld1q_u64(s_ptr.add(i * 2));
        let s1 = vld1q_u64(s_ptr.add((i + 1) * 2));
        let s2 = vld1q_u64(s_ptr.add((i + 2) * 2));
        let s3 = vld1q_u64(s_ptr.add((i + 3) * 2));
        let d0 = vld1q_u64(d_ptr.add(i * 2));
        let d1 = vld1q_u64(d_ptr.add((i + 1) * 2));
        let d2 = vld1q_u64(d_ptr.add((i + 2) * 2));
        let d3 = vld1q_u64(d_ptr.add((i + 3) * 2));
        let p0 = mul_fixed_neon_vec(s0, blo, bhi, poly_vec, zero);
        let p1 = mul_fixed_neon_vec(s1, blo, bhi, poly_vec, zero);
        let p2 = mul_fixed_neon_vec(s2, blo, bhi, poly_vec, zero);
        let p3 = mul_fixed_neon_vec(s3, blo, bhi, poly_vec, zero);
        vst1q_u64(d_ptr.add(i * 2), veorq_u64(d0, p0));
        vst1q_u64(d_ptr.add((i + 1) * 2), veorq_u64(d1, p1));
        vst1q_u64(d_ptr.add((i + 2) * 2), veorq_u64(d2, p2));
        vst1q_u64(d_ptr.add((i + 3) * 2), veorq_u64(d3, p3));
        i += 4;
    }
    while i < len {
        let s0 = vld1q_u64(s_ptr.add(i * 2));
        let d0 = vld1q_u64(d_ptr.add(i * 2));
        let p0 = mul_fixed_neon_vec(s0, blo, bhi, poly_vec, zero);
        vst1q_u64(d_ptr.add(i * 2), veorq_u64(d0, p0));
        i += 1;
    }
}

/// Pure-NEON 2x-unrolled deferred-reduction dot product on ARM64: reduces ONCE at the end!
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,aes")]
unsafe fn dot_neon(a: &[Gf128], b: &[Gf128]) -> Gf128 {
    use core::arch::aarch64::*;
    let zero = vdupq_n_u8(0);
    let mut acc_z0 = vdupq_n_u64(0);
    let mut acc_z1 = vdupq_n_u64(0);
    let mut acc_z2 = vdupq_n_u64(0);
    let mut acc_w0 = vdupq_n_u64(0);
    let mut acc_w1 = vdupq_n_u64(0);
    let mut acc_w2 = vdupq_n_u64(0);
    let a_ptr = a.as_ptr() as *const u64;
    let b_ptr = b.as_ptr() as *const u64;
    let len = a.len();
    let mut i = 0;
    while i + 2 <= len {
        let av0 = vld1q_u64(a_ptr.add(i * 2));
        let bv0 = vld1q_u64(b_ptr.add(i * 2));
        let av1 = vld1q_u64(a_ptr.add((i + 1) * 2));
        let bv1 = vld1q_u64(b_ptr.add((i + 1) * 2));

        let z0: uint64x2_t = core::mem::transmute(vmull_p64(
            vgetq_lane_u64::<0>(av0),
            vgetq_lane_u64::<0>(bv0),
        ));
        let z2: uint64x2_t = core::mem::transmute(vmull_high_p64(
            vreinterpretq_p64_u64(av0),
            vreinterpretq_p64_u64(bv0),
        ));
        let a0_xor = vreinterpretq_p64_u64(veorq_u64(av0, vextq_u64::<1>(av0, av0)));
        let b0_xor = vreinterpretq_p64_u64(veorq_u64(bv0, vextq_u64::<1>(bv0, bv0)));
        let z1: uint64x2_t = core::mem::transmute(vmull_high_p64(a0_xor, b0_xor));

        let w0: uint64x2_t = core::mem::transmute(vmull_p64(
            vgetq_lane_u64::<0>(av1),
            vgetq_lane_u64::<0>(bv1),
        ));
        let w2: uint64x2_t = core::mem::transmute(vmull_high_p64(
            vreinterpretq_p64_u64(av1),
            vreinterpretq_p64_u64(bv1),
        ));
        let a1_xor = vreinterpretq_p64_u64(veorq_u64(av1, vextq_u64::<1>(av1, av1)));
        let b1_xor = vreinterpretq_p64_u64(veorq_u64(bv1, vextq_u64::<1>(bv1, bv1)));
        let w1: uint64x2_t = core::mem::transmute(vmull_high_p64(a1_xor, b1_xor));

        acc_z0 = veorq_u64(acc_z0, z0);
        acc_z2 = veorq_u64(acc_z2, z2);
        acc_z1 = veorq_u64(acc_z1, z1);
        acc_w0 = veorq_u64(acc_w0, w0);
        acc_w2 = veorq_u64(acc_w2, w2);
        acc_w1 = veorq_u64(acc_w1, w1);
        i += 2;
    }
    while i < len {
        let av = vld1q_u64(a_ptr.add(i * 2));
        let bv = vld1q_u64(b_ptr.add(i * 2));
        let z0: uint64x2_t = core::mem::transmute(vmull_p64(
            vgetq_lane_u64::<0>(av),
            vgetq_lane_u64::<0>(bv),
        ));
        let z2: uint64x2_t = core::mem::transmute(vmull_high_p64(
            vreinterpretq_p64_u64(av),
            vreinterpretq_p64_u64(bv),
        ));
        let a_xor = vreinterpretq_p64_u64(veorq_u64(av, vextq_u64::<1>(av, av)));
        let b_xor = vreinterpretq_p64_u64(veorq_u64(bv, vextq_u64::<1>(bv, bv)));
        let z1: uint64x2_t = core::mem::transmute(vmull_high_p64(a_xor, b_xor));
        acc_z0 = veorq_u64(acc_z0, z0);
        acc_z2 = veorq_u64(acc_z2, z2);
        acc_z1 = veorq_u64(acc_z1, z1);
        i += 1;
    }
    acc_z0 = veorq_u64(acc_z0, acc_w0);
    acc_z1 = veorq_u64(acc_z1, acc_w1);
    acc_z2 = veorq_u64(acc_z2, acc_w2);
    let mid = veorq_u64(veorq_u64(acc_z1, acc_z0), acc_z2);
    let mid_b = vreinterpretq_u8_u64(mid);
    let lo = veorq_u64(acc_z0, vreinterpretq_u64_u8(vextq_u8::<8>(zero, mid_b)));
    let hi = veorq_u64(acc_z2, vreinterpretq_u64_u8(vextq_u8::<8>(mid_b, zero)));
    Gf128(core::mem::transmute(reduce_neon_vec(lo, hi)))
}

/// Pure-NEON deferred-reduction degree-2 sumcheck accumulator `(c0, c2)` on ARM64:
/// only 6 `pmull`s per pair and 2 reductions total per chunk!
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,aes")]
unsafe fn product2_sum_neon(f: &[Gf128], g: &[Gf128]) -> (Gf128, Gf128) {
    use core::arch::aarch64::*;
    let zero = vdupq_n_u8(0);
    let mut a0_z0 = vdupq_n_u64(0);
    let mut a0_z1 = vdupq_n_u64(0);
    let mut a0_z2 = vdupq_n_u64(0);
    let mut a2_z0 = vdupq_n_u64(0);
    let mut a2_z1 = vdupq_n_u64(0);
    let mut a2_z2 = vdupq_n_u64(0);
    let fp = f.as_ptr() as *const u64;
    let gp = g.as_ptr() as *const u64;
    let half = f.len() / 2;
    let mut i = 0;
    while i < half {
        let f0 = vld1q_u64(fp.add(i * 4));
        let f1 = vld1q_u64(fp.add(i * 4 + 2));
        let g0 = vld1q_u64(gp.add(i * 4));
        let g1 = vld1q_u64(gp.add(i * 4 + 2));

        // s0 += f0 * g0
        let f0p = vreinterpretq_p64_u64(f0);
        let g0p = vreinterpretq_p64_u64(g0);
        let z0: uint64x2_t = core::mem::transmute(vmull_p64(
            vgetq_lane_u64::<0>(f0),
            vgetq_lane_u64::<0>(g0),
        ));
        let z2: uint64x2_t = core::mem::transmute(vmull_high_p64(f0p, g0p));
        let f0x = vreinterpretq_p64_u64(veorq_u64(f0, vextq_u64::<1>(f0, f0)));
        let g0x = vreinterpretq_p64_u64(veorq_u64(g0, vextq_u64::<1>(g0, g0)));
        let z1: uint64x2_t = core::mem::transmute(vmull_high_p64(f0x, g0x));
        a0_z0 = veorq_u64(a0_z0, z0);
        a0_z2 = veorq_u64(a0_z2, z2);
        a0_z1 = veorq_u64(a0_z1, z1);

        // s2 += (f0 ^ f1) * (g0 ^ g1)
        let df = veorq_u64(f0, f1);
        let dg = veorq_u64(g0, g1);
        let dfp = vreinterpretq_p64_u64(df);
        let dgp = vreinterpretq_p64_u64(dg);
        let w0: uint64x2_t = core::mem::transmute(vmull_p64(
            vgetq_lane_u64::<0>(df),
            vgetq_lane_u64::<0>(dg),
        ));
        let w2: uint64x2_t = core::mem::transmute(vmull_high_p64(dfp, dgp));
        let dfx = vreinterpretq_p64_u64(veorq_u64(df, vextq_u64::<1>(df, df)));
        let dgx = vreinterpretq_p64_u64(veorq_u64(dg, vextq_u64::<1>(dg, dg)));
        let w1: uint64x2_t = core::mem::transmute(vmull_high_p64(dfx, dgx));
        a2_z0 = veorq_u64(a2_z0, w0);
        a2_z2 = veorq_u64(a2_z2, w2);
        a2_z1 = veorq_u64(a2_z1, w1);

        i += 1;
    }
    let mid0 = vreinterpretq_u8_u64(veorq_u64(veorq_u64(a0_z1, a0_z0), a0_z2));
    let lo0 = veorq_u64(a0_z0, vreinterpretq_u64_u8(vextq_u8::<8>(zero, mid0)));
    let hi0 = veorq_u64(a0_z2, vreinterpretq_u64_u8(vextq_u8::<8>(mid0, zero)));
    let r0 = Gf128(core::mem::transmute(reduce_neon_vec(lo0, hi0)));

    let mid2 = vreinterpretq_u8_u64(veorq_u64(veorq_u64(a2_z1, a2_z0), a2_z2));
    let lo2 = veorq_u64(a2_z0, vreinterpretq_u64_u8(vextq_u8::<8>(zero, mid2)));
    let hi2 = veorq_u64(a2_z2, vreinterpretq_u64_u8(vextq_u8::<8>(mid2, zero)));
    let r2 = Gf128(core::mem::transmute(reduce_neon_vec(lo2, hi2)));
    (r0, r2)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,aes")]
unsafe fn product2_sum_disjoint_neon(
    f0_s: &[Gf128],
    f1_s: &[Gf128],
    g0_s: &[Gf128],
    g1_s: &[Gf128],
) -> (Gf128, Gf128) {
    use core::arch::aarch64::*;
    let zero = vdupq_n_u8(0);
    let mut a0_z0 = vdupq_n_u64(0);
    let mut a0_z1 = vdupq_n_u64(0);
    let mut a0_z2 = vdupq_n_u64(0);
    let mut a2_z0 = vdupq_n_u64(0);
    let mut a2_z1 = vdupq_n_u64(0);
    let mut a2_z2 = vdupq_n_u64(0);
    let f0p = f0_s.as_ptr() as *const u64;
    let f1p = f1_s.as_ptr() as *const u64;
    let g0p = g0_s.as_ptr() as *const u64;
    let g1p = g1_s.as_ptr() as *const u64;
    let len = f0_s.len();
    let mut i = 0;
    while i < len {
        let f0 = vld1q_u64(f0p.add(i * 2));
        let f1 = vld1q_u64(f1p.add(i * 2));
        let g0 = vld1q_u64(g0p.add(i * 2));
        let g1 = vld1q_u64(g1p.add(i * 2));

        let z0: uint64x2_t = core::mem::transmute(vmull_p64(
            vgetq_lane_u64::<0>(f0),
            vgetq_lane_u64::<0>(g0),
        ));
        let z2: uint64x2_t = core::mem::transmute(vmull_high_p64(
            vreinterpretq_p64_u64(f0),
            vreinterpretq_p64_u64(g0),
        ));
        let f0x = vreinterpretq_p64_u64(veorq_u64(f0, vextq_u64::<1>(f0, f0)));
        let g0x = vreinterpretq_p64_u64(veorq_u64(g0, vextq_u64::<1>(g0, g0)));
        let z1: uint64x2_t = core::mem::transmute(vmull_high_p64(f0x, g0x));
        a0_z0 = veorq_u64(a0_z0, z0);
        a0_z2 = veorq_u64(a0_z2, z2);
        a0_z1 = veorq_u64(a0_z1, z1);

        let df = veorq_u64(f0, f1);
        let dg = veorq_u64(g0, g1);
        let w0: uint64x2_t = core::mem::transmute(vmull_p64(
            vgetq_lane_u64::<0>(df),
            vgetq_lane_u64::<0>(dg),
        ));
        let w2: uint64x2_t = core::mem::transmute(vmull_high_p64(
            vreinterpretq_p64_u64(df),
            vreinterpretq_p64_u64(dg),
        ));
        let dfx = vreinterpretq_p64_u64(veorq_u64(df, vextq_u64::<1>(df, df)));
        let dgx = vreinterpretq_p64_u64(veorq_u64(dg, vextq_u64::<1>(dg, dg)));
        let w1: uint64x2_t = core::mem::transmute(vmull_high_p64(dfx, dgx));
        a2_z0 = veorq_u64(a2_z0, w0);
        a2_z2 = veorq_u64(a2_z2, w2);
        a2_z1 = veorq_u64(a2_z1, w1);

        i += 1;
    }
    let mid0 = vreinterpretq_u8_u64(veorq_u64(veorq_u64(a0_z1, a0_z0), a0_z2));
    let lo0 = veorq_u64(a0_z0, vreinterpretq_u64_u8(vextq_u8::<8>(zero, mid0)));
    let hi0 = veorq_u64(a0_z2, vreinterpretq_u64_u8(vextq_u8::<8>(mid0, zero)));
    let r0 = Gf128(core::mem::transmute(reduce_neon_vec(lo0, hi0)));

    let mid2 = vreinterpretq_u8_u64(veorq_u64(veorq_u64(a2_z1, a2_z0), a2_z2));
    let lo2 = veorq_u64(a2_z0, vreinterpretq_u64_u8(vextq_u8::<8>(zero, mid2)));
    let hi2 = veorq_u64(a2_z2, vreinterpretq_u64_u8(vextq_u8::<8>(mid2, zero)));
    let r2 = Gf128(core::mem::transmute(reduce_neon_vec(lo2, hi2)));
    (r0, r2)
}

#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
const fn reduce_gf128(lo: u128, hi: u128) -> u128 {
    let o = (hi >> 121) ^ (hi >> 126) ^ (hi >> 127);
    let t = hi ^ o;
    lo ^ t ^ (t << 1) ^ (t << 2) ^ (t << 7)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "pclmulqdq,sse2")]
#[inline]
unsafe fn mul_x86(a: u128, b: u128) -> Gf128 {
    use core::arch::x86_64::*;
    let av = _mm_set_epi64x((a >> 64) as i64, a as i64);
    let bv = _mm_set_epi64x((b >> 64) as i64, b as i64);
    let z0 = _mm_clmulepi64_si128(av, bv, 0x00);
    let z2 = _mm_clmulepi64_si128(av, bv, 0x11);
    let z1a = _mm_clmulepi64_si128(av, bv, 0x01);
    let z1b = _mm_clmulepi64_si128(av, bv, 0x10);
    let z1 = _mm_xor_si128(z1a, z1b);
    let lo: u128 = core::mem::transmute(_mm_xor_si128(z0, _mm_slli_si128(z1, 8)));
    let hi: u128 = core::mem::transmute(_mm_xor_si128(z2, _mm_srli_si128(z1, 8)));
    Gf128(reduce_gf128(lo, hi))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "pclmulqdq,sse2")]
#[inline]
unsafe fn mul_u64_x86(a: u128, b: u64) -> Gf128 {
    use core::arch::x86_64::*;
    let av = _mm_set_epi64x((a >> 64) as i64, a as i64);
    let bv = _mm_set_epi64x(0, b as i64);
    let z0 = _mm_clmulepi64_si128(av, bv, 0x00);
    let z1 = _mm_clmulepi64_si128(av, bv, 0x01);
    let lo: u128 = core::mem::transmute(_mm_xor_si128(z0, _mm_slli_si128(z1, 8)));
    let hi: u128 = core::mem::transmute(_mm_srli_si128(z1, 8));
    Gf128(reduce_gf128(lo, hi))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "pclmulqdq,sse2")]
#[inline]
unsafe fn square_x86(a: u128) -> Gf128 {
    use core::arch::x86_64::*;
    let av = _mm_set_epi64x((a >> 64) as i64, a as i64);
    let lo: u128 = core::mem::transmute(_mm_clmulepi64_si128(av, av, 0x00));
    let hi: u128 = core::mem::transmute(_mm_clmulepi64_si128(av, av, 0x11));
    Gf128(reduce_gf128(lo, hi))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "pclmulqdq,sse2")]
unsafe fn mul_slice_x86(slice: &mut [Gf128], s: u128) {
    for v in slice.iter_mut() {
        *v = mul_x86(v.0, s);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "pclmulqdq,sse2")]
unsafe fn ntt_butterfly_x86(u: &mut [Gf128], w: &mut [Gf128], lambda: u128) {
    for (ui, wi) in u.iter_mut().zip(w.iter_mut()) {
        let prod = mul_x86(wi.0, lambda);
        let u_new = ui.0 ^ prod.0;
        ui.0 = u_new;
        wi.0 ^= u_new;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "pclmulqdq,sse2")]
unsafe fn dot_x86(a: &[Gf128], b: &[Gf128]) -> Gf128 {
    use core::arch::x86_64::*;
    let mut acc_z0 = _mm_setzero_si128();
    let mut acc_z1 = _mm_setzero_si128();
    let mut acc_z2 = _mm_setzero_si128();
    for (&x, &y) in a.iter().zip(b.iter()) {
        let av = _mm_set_epi64x((x.0 >> 64) as i64, x.0 as i64);
        let bv = _mm_set_epi64x((y.0 >> 64) as i64, y.0 as i64);
        acc_z0 = _mm_xor_si128(acc_z0, _mm_clmulepi64_si128(av, bv, 0x00));
        acc_z2 = _mm_xor_si128(acc_z2, _mm_clmulepi64_si128(av, bv, 0x11));
        let z1 = _mm_xor_si128(
            _mm_clmulepi64_si128(av, bv, 0x01),
            _mm_clmulepi64_si128(av, bv, 0x10),
        );
        acc_z1 = _mm_xor_si128(acc_z1, z1);
    }
    let lo: u128 = core::mem::transmute(_mm_xor_si128(acc_z0, _mm_slli_si128(acc_z1, 8)));
    let hi: u128 = core::mem::transmute(_mm_xor_si128(acc_z2, _mm_srli_si128(acc_z1, 8)));
    Gf128(reduce_gf128(lo, hi))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "pclmulqdq,sse2")]
unsafe fn product2_sum_x86(f: &[Gf128], g: &[Gf128]) -> (Gf128, Gf128) {
    use core::arch::x86_64::*;
    let half = f.len() / 2;
    let mut s0_z0 = _mm_setzero_si128();
    let mut s0_z1 = _mm_setzero_si128();
    let mut s0_z2 = _mm_setzero_si128();
    let mut s2_z0 = _mm_setzero_si128();
    let mut s2_z1 = _mm_setzero_si128();
    let mut s2_z2 = _mm_setzero_si128();

    for i in 0..half {
        let f0 = f[2 * i].0;
        let f1 = f[2 * i + 1].0;
        let g0 = g[2 * i].0;
        let g1 = g[2 * i + 1].0;
        let f01 = f0 ^ f1;
        let g01 = g0 ^ g1;

        let f0v = _mm_set_epi64x((f0 >> 64) as i64, f0 as i64);
        let g0v = _mm_set_epi64x((g0 >> 64) as i64, g0 as i64);
        s0_z0 = _mm_xor_si128(s0_z0, _mm_clmulepi64_si128(f0v, g0v, 0x00));
        s0_z2 = _mm_xor_si128(s0_z2, _mm_clmulepi64_si128(f0v, g0v, 0x11));
        s0_z1 = _mm_xor_si128(
            s0_z1,
            _mm_xor_si128(
                _mm_clmulepi64_si128(f0v, g0v, 0x01),
                _mm_clmulepi64_si128(f0v, g0v, 0x10),
            ),
        );

        let f01v = _mm_set_epi64x((f01 >> 64) as i64, f01 as i64);
        let g01v = _mm_set_epi64x((g01 >> 64) as i64, g01 as i64);
        s2_z0 = _mm_xor_si128(s2_z0, _mm_clmulepi64_si128(f01v, g01v, 0x00));
        s2_z2 = _mm_xor_si128(s2_z2, _mm_clmulepi64_si128(f01v, g01v, 0x11));
        s2_z1 = _mm_xor_si128(
            s2_z1,
            _mm_xor_si128(
                _mm_clmulepi64_si128(f01v, g01v, 0x01),
                _mm_clmulepi64_si128(f01v, g01v, 0x10),
            ),
        );
    }

    let lo0: u128 = core::mem::transmute(_mm_xor_si128(s0_z0, _mm_slli_si128(s0_z1, 8)));
    let hi0: u128 = core::mem::transmute(_mm_xor_si128(s0_z2, _mm_srli_si128(s0_z1, 8)));
    let lo2: u128 = core::mem::transmute(_mm_xor_si128(s2_z0, _mm_slli_si128(s2_z1, 8)));
    let hi2: u128 = core::mem::transmute(_mm_xor_si128(s2_z2, _mm_srli_si128(s2_z1, 8)));
    (Gf128(reduce_gf128(lo0, hi0)), Gf128(reduce_gf128(lo2, hi2)))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "pclmulqdq,sse2")]
unsafe fn product2_sum_disjoint_x86(
    f0: &[Gf128],
    f1: &[Gf128],
    g0: &[Gf128],
    g1: &[Gf128],
) -> (Gf128, Gf128) {
    use core::arch::x86_64::*;
    let len = f0.len();
    let mut s0_z0 = _mm_setzero_si128();
    let mut s0_z1 = _mm_setzero_si128();
    let mut s0_z2 = _mm_setzero_si128();
    let mut s2_z0 = _mm_setzero_si128();
    let mut s2_z1 = _mm_setzero_si128();
    let mut s2_z2 = _mm_setzero_si128();

    for i in 0..len {
        let a0 = f0[i].0;
        let a1 = f1[i].0;
        let b0 = g0[i].0;
        let b1 = g1[i].0;
        let a01 = a0 ^ a1;
        let b01 = b0 ^ b1;

        let a0v = _mm_set_epi64x((a0 >> 64) as i64, a0 as i64);
        let b0v = _mm_set_epi64x((b0 >> 64) as i64, b0 as i64);
        s0_z0 = _mm_xor_si128(s0_z0, _mm_clmulepi64_si128(a0v, b0v, 0x00));
        s0_z2 = _mm_xor_si128(s0_z2, _mm_clmulepi64_si128(a0v, b0v, 0x11));
        s0_z1 = _mm_xor_si128(
            s0_z1,
            _mm_xor_si128(
                _mm_clmulepi64_si128(a0v, b0v, 0x01),
                _mm_clmulepi64_si128(a0v, b0v, 0x10),
            ),
        );

        let a01v = _mm_set_epi64x((a01 >> 64) as i64, a01 as i64);
        let b01v = _mm_set_epi64x((b01 >> 64) as i64, b01 as i64);
        s2_z0 = _mm_xor_si128(s2_z0, _mm_clmulepi64_si128(a01v, b01v, 0x00));
        s2_z2 = _mm_xor_si128(s2_z2, _mm_clmulepi64_si128(a01v, b01v, 0x11));
        s2_z1 = _mm_xor_si128(
            s2_z1,
            _mm_xor_si128(
                _mm_clmulepi64_si128(a01v, b01v, 0x01),
                _mm_clmulepi64_si128(a01v, b01v, 0x10),
            ),
        );
    }

    let lo0: u128 = core::mem::transmute(_mm_xor_si128(s0_z0, _mm_slli_si128(s0_z1, 8)));
    let hi0: u128 = core::mem::transmute(_mm_xor_si128(s0_z2, _mm_srli_si128(s0_z1, 8)));
    let lo2: u128 = core::mem::transmute(_mm_xor_si128(s2_z0, _mm_slli_si128(s2_z1, 8)));
    let hi2: u128 = core::mem::transmute(_mm_xor_si128(s2_z2, _mm_srli_si128(s2_z1, 8)));
    (Gf128(reduce_gf128(lo0, hi0)), Gf128(reduce_gf128(lo2, hi2)))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "pclmulqdq,sse2")]
unsafe fn axpy_x86(dst: &mut [Gf128], src: &[Gf128], scalar: u128) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        d.0 ^= mul_x86(scalar, s.0).0;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "pclmulqdq,sse2")]
unsafe fn fold_lsb_slice_x86(src: &[Gf128], dst: &mut [Gf128], r: u128) {
    for (j, out) in dst.iter_mut().enumerate() {
        let v0 = src[j * 2].0;
        let v1 = src[j * 2 + 1].0;
        *out = Gf128(v0 ^ mul_x86(r, v1 ^ v0).0);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "pclmulqdq,sse2")]
unsafe fn fold_lsb_inplace_x86(values: &mut [Gf128], base: usize, r: u128) {
    for i in 0..base {
        let v0 = values[2 * i].0;
        let v1 = values[2 * i + 1].0;
        values[i] = Gf128(v0 ^ mul_x86(r, v1 ^ v0).0);
    }
}

/// Unreduced 128x128 carryless product `(lo, hi)` over `F_2[X]` (`deg <= 254`).
#[inline(always)]
pub(crate) fn clmul_u128_unreduced(a: u128, b: u128) -> (u128, u128) {
    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    {
        return unsafe { clmul_u128_unreduced_neon(a, b) };
    }
    #[cfg(all(target_arch = "aarch64", not(target_feature = "aes")))]
    {
        if std::arch::is_aarch64_feature_detected!("aes") {
            return unsafe { clmul_u128_unreduced_neon(a, b) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("pclmulqdq") {
            return unsafe { clmul_u128_unreduced_x86(a, b) };
        }
    }
    #[allow(unreachable_code)]
    {
        let mut lo = 0u128;
        let mut hi = 0u128;
        for bit in 0..128 {
            if ((b >> bit) & 1) != 0 {
                if bit == 0 {
                    lo ^= a;
                } else {
                    lo ^= a << bit;
                    hi ^= a >> (128 - bit);
                }
            }
        }
        (lo, hi)
    }
}

/// Reduce an unreduced 256-bit `(lo, hi)` polynomial modulo `X^128 + X^7 + X^2 + X + 1`.
#[inline(always)]
pub(crate) fn reduce_gf128_256(lo: u128, hi: u128) -> u128 {
    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    {
        return unsafe {
            let lv: core::arch::aarch64::uint64x2_t = core::mem::transmute(lo);
            let hv: core::arch::aarch64::uint64x2_t = core::mem::transmute(hi);
            core::mem::transmute(reduce_neon_vec(lv, hv))
        };
    }
    #[cfg(all(target_arch = "aarch64", not(target_feature = "aes")))]
    {
        if std::arch::is_aarch64_feature_detected!("aes") {
            return unsafe {
                let lv: core::arch::aarch64::uint64x2_t = core::mem::transmute(lo);
                let hv: core::arch::aarch64::uint64x2_t = core::mem::transmute(hi);
                core::mem::transmute(reduce_neon_vec(lv, hv))
            };
        }
    }
    #[allow(unreachable_code)]
    {
        let o = (hi >> 121) ^ (hi >> 126) ^ (hi >> 127);
        let t = hi ^ o;
        lo ^ t ^ (t << 1) ^ (t << 2) ^ (t << 7)
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,aes")]
#[inline]
unsafe fn clmul_u128_unreduced_neon(a: u128, b: u128) -> (u128, u128) {
    use core::arch::aarch64::*;
    let zero = vdupq_n_u8(0);
    let av: uint64x2_t = core::mem::transmute(a);
    let bv: uint64x2_t = core::mem::transmute(b);
    let z0: uint64x2_t = core::mem::transmute(vmull_p64(
        vgetq_lane_u64::<0>(av),
        vgetq_lane_u64::<0>(bv),
    ));
    let z2: uint64x2_t = core::mem::transmute(vmull_high_p64(
        vreinterpretq_p64_u64(av),
        vreinterpretq_p64_u64(bv),
    ));
    let ax = vreinterpretq_p64_u64(veorq_u64(av, vextq_u64::<1>(av, av)));
    let bx = vreinterpretq_p64_u64(veorq_u64(bv, vextq_u64::<1>(bv, bv)));
    let z1_raw: uint64x2_t = core::mem::transmute(vmull_high_p64(ax, bx));
    let z1b = vreinterpretq_u8_u64(veorq_u64(veorq_u64(z1_raw, z0), z2));
    let lo: u128 = core::mem::transmute(veorq_u64(
        z0,
        vreinterpretq_u64_u8(vextq_u8::<8>(zero, z1b)),
    ));
    let hi: u128 = core::mem::transmute(veorq_u64(
        z2,
        vreinterpretq_u64_u8(vextq_u8::<8>(z1b, zero)),
    ));
    (lo, hi)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "pclmulqdq,sse2")]
#[inline]
unsafe fn clmul_u128_unreduced_x86(a: u128, b: u128) -> (u128, u128) {
    use core::arch::x86_64::*;
    let av = _mm_set_epi64x((a >> 64) as i64, a as i64);
    let bv = _mm_set_epi64x((b >> 64) as i64, b as i64);
    let z0 = _mm_clmulepi64_si128(av, bv, 0x00);
    let z2 = _mm_clmulepi64_si128(av, bv, 0x11);
    let z1 = _mm_xor_si128(
        _mm_clmulepi64_si128(av, bv, 0x01),
        _mm_clmulepi64_si128(av, bv, 0x10),
    );
    let lo: u128 = core::mem::transmute(_mm_xor_si128(z0, _mm_slli_si128(z1, 8)));
    let hi: u128 = core::mem::transmute(_mm_xor_si128(z2, _mm_srli_si128(z1, 8)));
    (lo, hi)
}

/// Portable software fallback for 128x128 carryless multiply.
#[allow(dead_code)]
fn mul_soft(a: u128, b: u128) -> Gf128 {
    let mut res = 0u128;
    let mut cur = a;
    let mut rhs = b;
    while rhs != 0 {
        if rhs & 1 != 0 {
            res ^= cur;
        }
        let hi = (cur >> 127) & 1;
        cur = (cur << 1) ^ (0u128.wrapping_sub(hi) & 0x87);
        rhs >>= 1;
    }
    Gf128(res)
}

impl Mul for Gf128 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
        {
            return unsafe { mul_neon(self.0, rhs.0) };
        }
        #[cfg(all(target_arch = "aarch64", not(target_feature = "aes")))]
        {
            if std::arch::is_aarch64_feature_detected!("aes") {
                return unsafe { mul_neon(self.0, rhs.0) };
            }
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
        {
            return unsafe { mul_x86(self.0, rhs.0) };
        }
        #[cfg(all(target_arch = "x86_64", not(target_feature = "pclmulqdq")))]
        {
            if std::is_x86_feature_detected!("pclmulqdq") {
                return unsafe { mul_x86(self.0, rhs.0) };
            }
        }
        #[allow(unreachable_code)]
        mul_soft(self.0, rhs.0)
    }
}

impl MulAssign for Gf128 {
    #[inline(always)]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

#[allow(clippy::suspicious_arithmetic_impl)]
impl Add for Gf128 {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self(self.0 ^ rhs.0)
    }
}

#[allow(clippy::suspicious_arithmetic_impl)]
impl AddAssign for Gf128 {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        self.0 ^= rhs.0;
    }
}

#[allow(clippy::suspicious_arithmetic_impl)]
impl Sub for Gf128 {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self(self.0 ^ rhs.0)
    }
}

#[allow(clippy::suspicious_arithmetic_impl)]
impl SubAssign for Gf128 {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) {
        self.0 ^= rhs.0;
    }
}

impl Neg for Gf128 {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        self
    }
}

impl BitXor for Gf128 {
    type Output = Self;
    #[inline(always)]
    fn bitxor(self, rhs: Self) -> Self {
        Self(self.0 ^ rhs.0)
    }
}

impl BitXorAssign for Gf128 {
    #[inline(always)]
    fn bitxor_assign(&mut self, rhs: Self) {
        self.0 ^= rhs.0;
    }
}

impl fmt::Debug for Gf128 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Gf128(0x{:032x})", self.0)
    }
}

impl fmt::Display for Gf128 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "0x{:032x}", self.0)
    }
}

/// Evaluate `eq(a, b) = prod_i (1 + a_i + b_i)`.
#[inline]
pub fn eq_eval(a: &[Gf128], b: &[Gf128]) -> Gf128 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = Gf128::ONE;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc *= Gf128::ONE + x + y;
    }
    acc
}

/// Evaluate `eq(point, idx)` where `idx` is a Boolean point (little-endian bits).
#[inline]
pub fn eq_eval_bool(point: &[Gf128], idx: usize) -> Gf128 {
    let mut acc = Gf128::ONE;
    for (b, &r) in point.iter().enumerate() {
        let term = if (idx >> b) & 1 == 1 {
            r
        } else {
            Gf128::ONE + r
        };
        acc *= term;
    }
    acc
}

/// Build the full table `eq(point, x)` for all `x in [0..2^n]` (LSB-first).
pub fn eq_table(point: &[Gf128]) -> Vec<Gf128> {
    eq_table_scaled(point, Gf128::ONE)
}

/// Build `scale * eq(point, x)` into an existing `Vec<Gf128>` buffer (reusing its physical
/// pages without `mmap`/`munmap` churn when `table.capacity() >= 2^n`).
pub fn eq_table_scaled_into(table: &mut Vec<Gf128>, point: &[Gf128], scale: Gf128) {
    use rayon::prelude::*;
    let len = 1usize << point.len();
    table.clear();
    if table.capacity() < len {
        table.reserve_exact(len);
    }
    // SAFETY: `table[0]` is written immediately, and each doubling iteration writes every
    // element of `table[half..2*half]` from `table[0..half]` before it is read.
    unsafe {
        table.set_len(len);
    }
    table[0] = scale;
    for (bit, &r) in point.iter().enumerate() {
        let half = 1usize << bit;
        let (lo, hi) = table.split_at_mut(half);
        let hi = &mut hi[..half];
        if half >= 16_384 {
            lo.par_chunks_mut(4096)
                .zip(hi.par_chunks_mut(4096))
                .for_each(|(l, h)| {
                    h.copy_from_slice(l);
                    Gf128::mul_slice_assign(h, r);
                    Gf128::xor_assign_slice(l, h);
                });
        } else {
            hi.copy_from_slice(lo);
            Gf128::mul_slice_assign(hi, r);
            Gf128::xor_assign_slice(lo, hi);
        }
    }
}

/// Build `eq(point, x)` into an existing `Vec<Gf128>` buffer (zero allocation when capacity suffices!).
pub fn eq_table_into(table: &mut Vec<Gf128>, point: &[Gf128]) {
    eq_table_scaled_into(table, point, Gf128::ONE);
}

/// Build `scale * eq(point, x)` for all `x in [0..2^n]` in parallel when large.
pub fn eq_table_scaled(point: &[Gf128], scale: Gf128) -> Vec<Gf128> {
    let mut table = Vec::with_capacity(1usize << point.len());
    eq_table_scaled_into(&mut table, point, scale);
    table
}

/// Evaluate `LT_tilde(a, b)` where `LT(j', j) = 1` iff `j' < j` (LSB-first).
pub fn lt_eval(a: &[Gf128], b: &[Gf128]) -> Gf128 {
    debug_assert_eq!(a.len(), b.len());
    let mut eq_hi = Gf128::ONE;
    let mut acc = Gf128::ZERO;
    for i in (0..a.len()).rev() {
        acc += eq_hi * (Gf128::ONE + a[i]) * b[i];
        eq_hi *= Gf128::ONE + a[i] + b[i];
    }
    acc
}

/// Build table `L[j'] = LT_tilde(j', r)` for all Boolean `j' in [0..2^n]` in `O(2^n)` time.
pub fn lt_table(r: &[Gf128]) -> Vec<Gf128> {
    let n = r.len();
    if n == 0 {
        return vec![Gf128::ZERO];
    }
    let mut eq_cur = vec![Gf128::ONE];
    let mut lt_cur = vec![Gf128::ZERO];
    for &rb in r.iter().rev() {
        let cur_len = eq_cur.len();
        let mut eq_next = vec![Gf128::ZERO; cur_len * 2];
        let mut lt_next = vec![Gf128::ZERO; cur_len * 2];
        if cur_len >= 8192 {
            use rayon::prelude::*;
            let fx_rb = FixedGf128::new(rb);
            eq_cur
                .par_chunks(4096)
                .zip(lt_cur.par_chunks(4096))
                .zip(eq_next.par_chunks_mut(8192))
                .zip(lt_next.par_chunks_mut(8192))
                .for_each(|(((ec, lc), en), ln)| {
                    for i in 0..ec.len() {
                        let e = ec[i];
                        let l = lc[i];
                        let er = fx_rb.mul(e);
                        en[2 * i] = e + er;
                        ln[2 * i] = l + er;
                        en[2 * i + 1] = er;
                        ln[2 * i + 1] = l;
                    }
                });
        } else {
            let fx_rb = FixedGf128::new(rb);
            for i in 0..cur_len {
                let e = eq_cur[i];
                let l = lt_cur[i];
                let er = fx_rb.mul(e);
                eq_next[2 * i] = e + er;
                lt_next[2 * i] = l + er;
                eq_next[2 * i + 1] = er;
                lt_next[2 * i + 1] = l;
            }
        }
        eq_cur = eq_next;
        lt_cur = lt_next;
    }
    lt_cur
}

/// Evaluate MLE `f_tilde(point)` for `f: [Gf128; 2^n]` (LSB-first).
pub fn mle_eval(values: &[Gf128], point: &[Gf128]) -> Gf128 {
    debug_assert_eq!(values.len(), 1usize << point.len());
    if point.is_empty() {
        return values[0];
    }
    let eq = eq_table(point);
    Gf128::dot(values, &eq)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,aes")]
unsafe fn fold_lsb_slice_neon(src: &[Gf128], dst: &mut [Gf128], r: u128) {
    use core::arch::aarch64::*;
    let fx = fixed_gf128_new_neon(r);
    let blo: uint64x2_t = core::mem::transmute(fx.b_lo);
    let bhi: uint64x2_t = core::mem::transmute(fx.b_hi);
    let poly_vec = vreinterpretq_p64_u64(vdupq_n_u64(0x87));
    let zero = vdupq_n_u8(0);
    let sp = src.as_ptr() as *const u64;
    let dp = dst.as_mut_ptr() as *mut u64;
    let len = dst.len();
    let mut i = 0;
    while i + 4 <= len {
        let v0a = vld1q_u64(sp.add(i * 4));
        let v1a = vld1q_u64(sp.add(i * 4 + 2));
        let v0b = vld1q_u64(sp.add(i * 4 + 4));
        let v1b = vld1q_u64(sp.add(i * 4 + 6));
        let v0c = vld1q_u64(sp.add(i * 4 + 8));
        let v1c = vld1q_u64(sp.add(i * 4 + 10));
        let v0d = vld1q_u64(sp.add(i * 4 + 12));
        let v1d = vld1q_u64(sp.add(i * 4 + 14));
        let pa = mul_fixed_neon_vec(veorq_u64(v0a, v1a), blo, bhi, poly_vec, zero);
        let pb = mul_fixed_neon_vec(veorq_u64(v0b, v1b), blo, bhi, poly_vec, zero);
        let pc = mul_fixed_neon_vec(veorq_u64(v0c, v1c), blo, bhi, poly_vec, zero);
        let pd = mul_fixed_neon_vec(veorq_u64(v0d, v1d), blo, bhi, poly_vec, zero);
        vst1q_u64(dp.add(i * 2), veorq_u64(v0a, pa));
        vst1q_u64(dp.add(i * 2 + 2), veorq_u64(v0b, pb));
        vst1q_u64(dp.add(i * 2 + 4), veorq_u64(v0c, pc));
        vst1q_u64(dp.add(i * 2 + 6), veorq_u64(v0d, pd));
        i += 4;
    }
    while i < len {
        let v0 = vld1q_u64(sp.add(i * 4));
        let v1 = vld1q_u64(sp.add(i * 4 + 2));
        let p = mul_fixed_neon_vec(veorq_u64(v0, v1), blo, bhi, poly_vec, zero);
        vst1q_u64(dp.add(i * 2), veorq_u64(v0, p));
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,aes")]
unsafe fn fold_lsb_inplace_neon(values: &mut [Gf128], half: usize, r: u128) {
    use core::arch::aarch64::*;
    let fx = fixed_gf128_new_neon(r);
    let blo: uint64x2_t = core::mem::transmute(fx.b_lo);
    let bhi: uint64x2_t = core::mem::transmute(fx.b_hi);
    let poly_vec = vreinterpretq_p64_u64(vdupq_n_u64(0x87));
    let zero = vdupq_n_u8(0);
    let ptr = values.as_mut_ptr() as *mut u64;
    let mut i = 0;
    while i + 4 <= half {
        let v0a = vld1q_u64(ptr.add(i * 4));
        let v1a = vld1q_u64(ptr.add(i * 4 + 2));
        let v0b = vld1q_u64(ptr.add(i * 4 + 4));
        let v1b = vld1q_u64(ptr.add(i * 4 + 6));
        let v0c = vld1q_u64(ptr.add(i * 4 + 8));
        let v1c = vld1q_u64(ptr.add(i * 4 + 10));
        let v0d = vld1q_u64(ptr.add(i * 4 + 12));
        let v1d = vld1q_u64(ptr.add(i * 4 + 14));
        let pa = mul_fixed_neon_vec(veorq_u64(v0a, v1a), blo, bhi, poly_vec, zero);
        let pb = mul_fixed_neon_vec(veorq_u64(v0b, v1b), blo, bhi, poly_vec, zero);
        let pc = mul_fixed_neon_vec(veorq_u64(v0c, v1c), blo, bhi, poly_vec, zero);
        let pd = mul_fixed_neon_vec(veorq_u64(v0d, v1d), blo, bhi, poly_vec, zero);
        vst1q_u64(ptr.add(i * 2), veorq_u64(v0a, pa));
        vst1q_u64(ptr.add(i * 2 + 2), veorq_u64(v0b, pb));
        vst1q_u64(ptr.add(i * 2 + 4), veorq_u64(v0c, pc));
        vst1q_u64(ptr.add(i * 2 + 6), veorq_u64(v0d, pd));
        i += 4;
    }
    while i < half {
        let v0 = vld1q_u64(ptr.add(i * 4));
        let v1 = vld1q_u64(ptr.add(i * 4 + 2));
        let p = mul_fixed_neon_vec(veorq_u64(v0, v1), blo, bhi, poly_vec, zero);
        vst1q_u64(ptr.add(i * 2), veorq_u64(v0, p));
        i += 1;
    }
}

/// Fold `src` (length `2 * dst.len()`) into disjoint `dst` on bit 0 (`dst[i] = src[2i] + r * (src[2i+1] + src[2i])`),
/// using parallel NEON chunks when large.
pub fn fold_lsb_from_slice(src: &[Gf128], dst: &mut [Gf128], r: Gf128) {
    debug_assert_eq!(src.len(), dst.len() * 2);
    if dst.len() >= 16_384 {
        use rayon::prelude::*;
        dst.par_chunks_mut(8192)
            .enumerate()
            .for_each(|(ci, chunk)| {
                let s = &src[ci * 16384..ci * 16384 + chunk.len() * 2];
                #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
                {
                    unsafe { fold_lsb_slice_neon(s, chunk, r.0) };
                    return;
                }
                #[cfg(all(target_arch = "aarch64", not(target_feature = "aes")))]
                {
                    if std::arch::is_aarch64_feature_detected!("aes") {
                        unsafe { fold_lsb_slice_neon(s, chunk, r.0) };
                        return;
                    }
                }
                #[cfg(target_arch = "x86_64")]
                {
                    if std::is_x86_feature_detected!("pclmulqdq") {
                        unsafe { fold_lsb_slice_x86(s, chunk, r.0) };
                        return;
                    }
                }
                #[allow(unreachable_code)]
                for (j, out) in chunk.iter_mut().enumerate() {
                    let v0 = s[j * 2];
                    let v1 = s[j * 2 + 1];
                    *out = v0 + r * (v1 + v0);
                }
            });
    } else {
        #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
        {
            unsafe { fold_lsb_slice_neon(src, dst, r.0) };
            return;
        }
        #[cfg(all(target_arch = "aarch64", not(target_feature = "aes")))]
        {
            if std::arch::is_aarch64_feature_detected!("aes") {
                unsafe { fold_lsb_slice_neon(src, dst, r.0) };
                return;
            }
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("pclmulqdq") {
                unsafe { fold_lsb_slice_x86(src, dst, r.0) };
                return;
            }
        }
        #[allow(unreachable_code)]
        for (j, out) in dst.iter_mut().enumerate() {
            let v0 = src[j * 2];
            let v1 = src[j * 2 + 1];
            *out = v0 + r * (v1 + v0);
        }
    }
}

/// Fold a length-`2k` slice IN PLACE on bit 0 (`out[i] = v[2i] + r * (v[2i+1] + v[2i])`).
///
/// Uses a dyadic zero-allocation parallel in-place algorithm:
/// Stage 0 folds `0..base` sequentially in-place; each subsequent stage doubles the range
/// `[s..min(2*s, half)]`, reading from strictly disjoint `[2*s..2*end]` in parallel!
/// Zero heap allocations, zero `mmap`/`munmap` page-fault churn, and zero extra peak RAM!
pub fn fold_lsb_in_place(values: &mut Vec<Gf128>, r: Gf128) {
    let half = values.len() / 2;
    if half == 0 {
        values.clear();
        return;
    }
    let base = 16_384usize.min(half);
    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    unsafe {
        fold_lsb_inplace_neon(values, base, r.0);
    }
    #[cfg(all(target_arch = "aarch64", not(target_feature = "aes")))]
    {
        if std::arch::is_aarch64_feature_detected!("aes") {
            unsafe { fold_lsb_inplace_neon(values, base, r.0) };
        } else {
            for i in 0..base {
                let v0 = values[2 * i];
                let v1 = values[2 * i + 1];
                values[i] = v0 + r * (v1 + v0);
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("pclmulqdq") {
            unsafe { fold_lsb_inplace_x86(values, base, r.0) };
        } else {
            for i in 0..base {
                let v0 = values[2 * i];
                let v1 = values[2 * i + 1];
                values[i] = v0 + r * (v1 + v0);
            }
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        for i in 0..base {
            let v0 = values[2 * i];
            let v1 = values[2 * i + 1];
            values[i] = v0 + r * (v1 + v0);
        }
    }
    let mut s = base;
    while s < half {
        let end = (s * 2).min(half);
        let count = end - s;
        let (left, right) = values.split_at_mut(2 * s);
        let dst = &mut left[s..end];
        let src = &right[..2 * count];
        fold_lsb_from_slice(src, dst, r);
        s = end;
    }
    values.truncate(half);
}

/// Fold multiple length-`2k` vectors IN PLACE simultaneously using a single Rayon dispatch
/// when the vectors are large, avoiding sequential per-array thread-pool barriers in multi-array sum-checks.
pub fn fold_lsb_many_in_place(vecs: &mut [&mut Vec<Gf128>], r: Gf128) {
    if vecs.is_empty() {
        return;
    }
    let half = vecs[0].len() / 2;
    if vecs.len() >= 2 && half >= 4096 {
        use rayon::prelude::*;
        vecs.par_iter_mut().for_each(|v| fold_lsb_in_place(v, r));
    } else {
        for v in vecs.iter_mut() {
            fold_lsb_in_place(v, r);
        }
    }
}

/// Fast Dual-R1CS Gruen Split-Eq chunk evaluator over `start..end` (`need_q1 == false` fast path
/// uses `FixedGf128` for `eq_hi` and `gamma` plus unreduced NEON Karatsuba accumulation!).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn dual_r1cs_gruen_range(
    a1: &[Gf128],
    b1: &[Gf128],
    a2: &[Gf128],
    b2: &[Gf128],
    cc: &[Gf128],
    eq_lo: &[Gf128],
    eq_hi: &[Gf128],
    lo_bits: usize,
    fx_gamma: FixedGf128,
    need_q1: bool,
    start: usize,
    end: usize,
) -> (Gf128, Gf128, Gf128) {
    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    if !need_q1 {
        let (s0, s2) = unsafe {
            dual_r1cs_gruen_range_neon(
                a1, b1, a2, b2, cc, eq_lo, eq_hi, lo_bits, fx_gamma, start, end,
            )
        };
        return (s0, Gf128::ZERO, s2);
    }
    #[cfg(all(target_arch = "aarch64", not(target_feature = "aes")))]
    if !need_q1 && std::arch::is_aarch64_feature_detected!("aes") {
        let (s0, s2) = unsafe {
            dual_r1cs_gruen_range_neon(
                a1, b1, a2, b2, cc, eq_lo, eq_hi, lo_bits, fx_gamma, start, end,
            )
        };
        return (s0, Gf128::ZERO, s2);
    }

    let lo_mask = (1usize << lo_bits) - 1;
    let mut s0 = Gf128::ZERO;
    let mut s1 = Gf128::ZERO;
    let mut s2 = Gf128::ZERO;
    let mut cur_hi = usize::MAX;
    let mut fx_eh = FixedGf128::ZERO;
    for i in start..end {
        let hi_idx = i >> lo_bits;
        if hi_idx != cur_hi {
            cur_hi = hi_idx;
            fx_eh = FixedGf128::new(eq_hi[hi_idx]);
        }
        let w = fx_eh.mul(eq_lo[i & lo_mask]);
        let u0 = a1[2 * i];
        let u1 = a1[2 * i + 1];
        let v0 = b1[2 * i];
        let v1 = b1[2 * i + 1];
        let x0 = a2[2 * i];
        let x1 = a2[2 * i + 1];
        let y0 = b2[2 * i];
        let y1 = b2[2 * i + 1];
        let z0 = cc[2 * i];
        let du = u0 + u1;
        let dv = v0 + v1;
        let dx = x0 + x1;
        let dy = y0 + y1;
        s0 += w * (u0 * v0 + fx_gamma.mul(x0 * y0) + z0);
        s2 += w * (du * dv + fx_gamma.mul(dx * dy));
        if need_q1 {
            let z1 = cc[2 * i + 1];
            s1 += w * ((u0 * dv + du * v0) + fx_gamma.mul(x0 * dy + dx * y0) + (z0 + z1));
        }
    }
    (s0, s1, s2)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,aes")]
#[allow(clippy::too_many_arguments)]
unsafe fn dual_r1cs_gruen_range_neon(
    a1: &[Gf128],
    b1: &[Gf128],
    a2: &[Gf128],
    b2: &[Gf128],
    cc: &[Gf128],
    eq_lo: &[Gf128],
    eq_hi: &[Gf128],
    lo_bits: usize,
    fx_gamma: FixedGf128,
    start: usize,
    end: usize,
) -> (Gf128, Gf128) {
    use core::arch::aarch64::*;
    let zero = vdupq_n_u8(0);
    let poly_vec = vreinterpretq_p64_u64(vdupq_n_u64(0x87));
    let g_blo: uint64x2_t = core::mem::transmute(fx_gamma.b_lo);
    let g_bhi: uint64x2_t = core::mem::transmute(fx_gamma.b_hi);
    let lo_mask = (1usize << lo_bits) - 1;

    let mut s0_z0 = vdupq_n_u64(0);
    let mut s0_z1 = vdupq_n_u64(0);
    let mut s0_z2 = vdupq_n_u64(0);
    let mut s2_z0 = vdupq_n_u64(0);
    let mut s2_z1 = vdupq_n_u64(0);
    let mut s2_z2 = vdupq_n_u64(0);

    let a1p = a1.as_ptr() as *const u64;
    let b1p = b1.as_ptr() as *const u64;
    let a2p = a2.as_ptr() as *const u64;
    let b2p = b2.as_ptr() as *const u64;
    let ccp = cc.as_ptr() as *const u64;
    let elop = eq_lo.as_ptr() as *const u64;

    let mut cur_hi = usize::MAX;
    let mut eh_blo = vdupq_n_u64(0);
    let mut eh_bhi = vdupq_n_u64(0);

    for i in start..end {
        let hi_idx = i >> lo_bits;
        if hi_idx != cur_hi {
            cur_hi = hi_idx;
            let fx_eh = fixed_gf128_new_neon(eq_hi[hi_idx].0);
            eh_blo = core::mem::transmute(fx_eh.b_lo);
            eh_bhi = core::mem::transmute(fx_eh.b_hi);
        }
        let elo = vld1q_u64(elop.add((i & lo_mask) * 2));
        let w = mul_fixed_neon_vec(elo, eh_blo, eh_bhi, poly_vec, zero);
        let wp = vreinterpretq_p64_u64(w);
        let wx = vreinterpretq_p64_u64(veorq_u64(w, vextq_u64::<1>(w, w)));
        let w0_lane = vgetq_lane_u64::<0>(w);

        let off = i * 4;
        let u0 = vld1q_u64(a1p.add(off));
        let u1 = vld1q_u64(a1p.add(off + 2));
        let v0 = vld1q_u64(b1p.add(off));
        let v1 = vld1q_u64(b1p.add(off + 2));
        let x0 = vld1q_u64(a2p.add(off));
        let x1 = vld1q_u64(a2p.add(off + 2));
        let y0 = vld1q_u64(b2p.add(off));
        let y1 = vld1q_u64(b2p.add(off + 2));
        let z0 = vld1q_u64(ccp.add(off));

        let du = veorq_u64(u0, u1);
        let dv = veorq_u64(v0, v1);
        let dx = veorq_u64(x0, x1);
        let dy = veorq_u64(y0, y1);

        let v0_xor = vreinterpretq_p64_u64(veorq_u64(v0, vextq_u64::<1>(v0, v0)));
        let y0_xor = vreinterpretq_p64_u64(veorq_u64(y0, vextq_u64::<1>(y0, y0)));
        let uv0 = mul_neon_vec(u0, v0, v0_xor, poly_vec);
        let xy0 = mul_neon_vec(x0, y0, y0_xor, poly_vec);
        let g_xy0 = mul_fixed_neon_vec(xy0, g_blo, g_bhi, poly_vec, zero);
        let t0 = veorq_u64(veorq_u64(uv0, g_xy0), z0);

        let dv_xor = vreinterpretq_p64_u64(veorq_u64(dv, vextq_u64::<1>(dv, dv)));
        let dy_xor = vreinterpretq_p64_u64(veorq_u64(dy, vextq_u64::<1>(dy, dy)));
        let dudv = mul_neon_vec(du, dv, dv_xor, poly_vec);
        let dxdy = mul_neon_vec(dx, dy, dy_xor, poly_vec);
        let g_dxdy = mul_fixed_neon_vec(dxdy, g_blo, g_bhi, poly_vec, zero);
        let t2 = veorq_u64(dudv, g_dxdy);

        // Unreduced accumulation of `w * t0` and `w * t2`!
        let m0_0: uint64x2_t = core::mem::transmute(vmull_p64(w0_lane, vgetq_lane_u64::<0>(t0)));
        let m0_2: uint64x2_t = core::mem::transmute(vmull_high_p64(wp, vreinterpretq_p64_u64(t0)));
        let t0x = vreinterpretq_p64_u64(veorq_u64(t0, vextq_u64::<1>(t0, t0)));
        let m0_1: uint64x2_t = core::mem::transmute(vmull_high_p64(wx, t0x));
        s0_z0 = veorq_u64(s0_z0, m0_0);
        s0_z2 = veorq_u64(s0_z2, m0_2);
        s0_z1 = veorq_u64(s0_z1, m0_1);

        let m2_0: uint64x2_t = core::mem::transmute(vmull_p64(w0_lane, vgetq_lane_u64::<0>(t2)));
        let m2_2: uint64x2_t = core::mem::transmute(vmull_high_p64(wp, vreinterpretq_p64_u64(t2)));
        let t2x = vreinterpretq_p64_u64(veorq_u64(t2, vextq_u64::<1>(t2, t2)));
        let m2_1: uint64x2_t = core::mem::transmute(vmull_high_p64(wx, t2x));
        s2_z0 = veorq_u64(s2_z0, m2_0);
        s2_z2 = veorq_u64(s2_z2, m2_2);
        s2_z1 = veorq_u64(s2_z1, m2_1);
    }

    let mid0 = vreinterpretq_u8_u64(veorq_u64(veorq_u64(s0_z1, s0_z0), s0_z2));
    let lo0 = veorq_u64(s0_z0, vreinterpretq_u64_u8(vextq_u8::<8>(zero, mid0)));
    let hi0 = veorq_u64(s0_z2, vreinterpretq_u64_u8(vextq_u8::<8>(mid0, zero)));
    let r0 = Gf128(core::mem::transmute(reduce_neon_vec(lo0, hi0)));

    let mid2 = vreinterpretq_u8_u64(veorq_u64(veorq_u64(s2_z1, s2_z0), s2_z2));
    let lo2 = veorq_u64(s2_z0, vreinterpretq_u64_u8(vextq_u8::<8>(zero, mid2)));
    let hi2 = veorq_u64(s2_z2, vreinterpretq_u64_u8(vextq_u8::<8>(mid2, zero)));
    let r2 = Gf128(core::mem::transmute(reduce_neon_vec(lo2, hi2)));
    (r0, r2)
}

/// Precomputed 8-bit byte-chunk LUT for folding a bit vector against `Gf128` weights.
#[derive(Clone, Debug)]
pub struct ByteBitLut {
    pub tables: Vec<[Gf128; 256]>,
}

impl ByteBitLut {
    pub fn from_weights(weights: &[Gf128]) -> Self {
        let num_bytes = weights.len().div_ceil(8);
        let mut tables = Vec::with_capacity(num_bytes);
        for b in 0..num_bytes {
            let mut tbl = [Gf128::ZERO; 256];
            for bit in 0..8 {
                let idx = b * 8 + bit;
                if idx < weights.len() {
                    let w = weights[idx];
                    let step = 1usize << bit;
                    for j in 0..step {
                        tbl[j + step] = tbl[j] + w;
                    }
                }
            }
            tables.push(tbl);
        }
        Self { tables }
    }

    #[inline(always)]
    pub fn eval_u64(&self, bits: u64) -> Gf128 {
        if bits == 0 {
            return Gf128::ZERO;
        }
        let tbls: &[[Gf128; 256]; 8] = self.tables[..8].try_into().unwrap();
        let b = bits.to_le_bytes();
        let a0 = tbls[0][b[0] as usize] + tbls[1][b[1] as usize];
        let a1 = tbls[2][b[2] as usize] + tbls[3][b[3] as usize];
        let a2 = tbls[4][b[4] as usize] + tbls[5][b[5] as usize];
        let a3 = tbls[6][b[6] as usize] + tbls[7][b[7] as usize];
        (a0 + a1) + (a2 + a3)
    }

    #[inline(always)]
    pub fn eval_u128(&self, bits: u128) -> Gf128 {
        if bits == 0 {
            return Gf128::ZERO;
        }
        let tbls: &[[Gf128; 256]; 16] = self.tables[..16].try_into().unwrap();
        eval_u128_tbl16_dense(tbls, bits)
    }

    /// Borrow the underlying 16-byte LUT array once outside a tight loop so every inner call
    /// performs zero slice length checks and zero data-dependent `lo/hi` branches!
    #[inline(always)]
    pub fn as_tbl16(&self) -> &[[Gf128; 256]; 16] {
        self.tables[..16].try_into().expect("ByteBitLut requires >= 16 byte tables")
    }
}

/// Branchless 16-byte LUT evaluation for dense 128-bit field elements (e.g. Ring-Switching).
#[inline(always)]
pub fn eval_u128_tbl16_dense(tbls: &[[Gf128; 256]; 16], bits: u128) -> Gf128 {
    let b = bits.to_le_bytes();
    let a0 = tbls[0][b[0] as usize] + tbls[1][b[1] as usize];
    let a1 = tbls[2][b[2] as usize] + tbls[3][b[3] as usize];
    let a2 = tbls[4][b[4] as usize] + tbls[5][b[5] as usize];
    let a3 = tbls[6][b[6] as usize] + tbls[7][b[7] as usize];
    let a4 = tbls[8][b[8] as usize] + tbls[9][b[9] as usize];
    let a5 = tbls[10][b[10] as usize] + tbls[11][b[11] as usize];
    let a6 = tbls[12][b[12] as usize] + tbls[13][b[13] as usize];
    let a7 = tbls[14][b[14] as usize] + tbls[15][b[15] as usize];
    ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7))
}

/// Sparse-fast 16-byte LUT evaluation (fast-paths `bits == 0`, branchless on `lo`/`hi` when non-zero).
#[inline(always)]
pub fn eval_u128_tbl16(tbls: &[[Gf128; 256]; 16], bits: u128) -> Gf128 {
    if bits == 0 {
        return Gf128::ZERO;
    }
    eval_u128_tbl16_dense(tbls, bits)
}

/// Evaluate the increment-by-1 multilinear extension `inc(x, y)` (LSB-first):
/// equals 1 on Boolean `(x, y)` iff `y == x + 1` (with `inc(2^n - 1, y) = 0`).
pub fn inc_eval(x: &[Gf128], y: &[Gf128]) -> Gf128 {
    debug_assert_eq!(x.len(), y.len());
    let n = x.len();
    // Suffix products of eq(x[i], y[i]) for i > k
    let mut suffix = vec![Gf128::ONE; n + 1];
    for i in (0..n).rev() {
        let eq_i = Gf128::ONE + x[i] + y[i];
        suffix[i] = suffix[i + 1] * eq_i;
    }
    let mut acc = Gf128::ZERO;
    let mut prefix = Gf128::ONE; // prod_{i < k} x[i] * (1 + y[i])
    for k in 0..n {
        acc += prefix * (Gf128::ONE + x[k]) * y[k] * suffix[k + 1];
        prefix *= x[k] * (Gf128::ONE + y[k]);
    }
    acc
}

/// Rank-1 4-variable evaluation point `R_PACK16` and scale `C_PACK16` such that
/// `sum_{b=0}^{15} X^b * f(b) == C_PACK16 * mle(f, R_PACK16)` for ANY 16-bit function `f`!
pub fn pack16_point_and_scale() -> ([Gf128; 4], Gf128) {
    // X^{2^k} = Gf128(1 << (1 << k)) for k = 0, 1, 2, 3
    let mut pts = [Gf128::ZERO; 4];
    let mut scale = Gf128::ONE;
    for k in 0..4 {
        let xk = Gf128(1u128 << (1usize << k));
        let denom = Gf128::ONE + xk;
        pts[k] = xk * denom.inv().unwrap();
        scale *= denom;
    }
    (pts, scale)
}

/// Evaluate the 4-variable MLE of a 16-bit integer `v` (bit `b` at index `b`) at `r` (len 4).
pub fn mle_u16_bits(v: u16, r: &[Gf128]) -> Gf128 {
    debug_assert_eq!(r.len(), 4);
    let eq = eq_table(r);
    let mut acc = Gf128::ZERO;
    for b in 0..16 {
        if ((v >> b) & 1) != 0 {
            acc += eq[b];
        }
    }
    acc
}

/// Rank-1 5-variable evaluation point `R_PACK32` and scale `C_PACK32` such that
/// `sum_{b=0}^{31} X^b * f(b) == C_PACK32 * mle(f, R_PACK32)` for ANY 32-bit function `f`!
pub fn pack32_point_and_scale() -> ([Gf128; 5], Gf128) {
    let mut pts = [Gf128::ZERO; 5];
    let mut scale = Gf128::ONE;
    for k in 0..5 {
        let xk = Gf128(1u128 << (1usize << k));
        let denom = Gf128::ONE + xk;
        pts[k] = xk * denom.inv().unwrap();
        scale *= denom;
    }
    (pts, scale)
}

/// Evaluate the 5-variable MLE of a 32-bit integer `v` (bit `b` at index `b`) at `r` (len 5).
pub fn mle_u32_bits(v: u32, r: &[Gf128]) -> Gf128 {
    debug_assert_eq!(r.len(), 5);
    let eq = eq_table(r);
    let mut acc = Gf128::ZERO;
    let mut m = v;
    while m != 0 {
        let b = m.trailing_zeros() as usize;
        m &= m - 1;
        acc += eq[b];
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gf128_field_axioms_and_inv() {
        let a = Gf128(0x0123_4567_89ab_cdef_fedc_ba98_7654_3210);
        let b = Gf128(0xdead_beef_cafe_babe_1122_3344_5566_7788);
        let c = Gf128(0x9988_7766_5544_3322_aabb_ccdd_eeff_0011);

        assert_eq!(a * b, mul_soft(a.0, b.0));
        assert_eq!(b * c, mul_soft(b.0, c.0));
        assert_eq!(a.mul_u64(0xdead_beef_cafe_babe), a * Gf128(0xdead_beef_cafe_babe));
        assert_eq!(a.mul_u64(0), Gf128::ZERO);
        let (p16, c16) = pack16_point_and_scale();
        assert_eq!(mle_u16_bits(0xbeef, &p16) * c16, Gf128(0xbeef));
        let rx = [Gf128(0x11), Gf128(0x22), Gf128(0x33), Gf128(0x44)];
        let ry = [Gf128(0x55), Gf128(0x66), Gf128(0x77), Gf128(0x88)];
        let eq_x = eq_table(&rx);
        let eq_y = eq_table(&ry);
        let mut inc_ref = Gf128::ZERO;
        for j in 0..15usize {
            inc_ref += eq_x[j] * eq_y[j + 1];
        }
        assert_eq!(inc_eval(&rx, &ry), inc_ref);
        assert_eq!(a.square(), a * a);
        assert_eq!(a.mul_x(), a * Gf128(2));
        assert_eq!(a * b, b * a);
        assert_eq!((a * b) * c, a * (b * c));
        assert_eq!(a * (b + c), a * b + a * c);
        assert_eq!(a + a, Gf128::ZERO);

        let a_inv = a.inv().unwrap();
        assert_eq!(a * a_inv, Gf128::ONE);
        assert_eq!(Gf128::ZERO.inv(), None);

        let batch = Gf128::batch_inv(&[a, b, c]).unwrap();
        assert_eq!(batch[0] * a, Gf128::ONE);
        assert_eq!(batch[1] * b, Gf128::ONE);
        assert_eq!(batch[2] * c, Gf128::ONE);

        // Check slice kernels match scalar
        let mut u = vec![a, b, c, a + b, b + c];
        let mut w = vec![b, c, a, c + a, a];
        let mut u_ref = u.clone();
        let mut w_ref = w.clone();
        let lam = Gf128(0x7777_8888_9999_aaaa_bbbb_cccc_dddd_eeee);
        Gf128::ntt_butterfly_slice(&mut u, &mut w, lam);
        for (ui, wi) in u_ref.iter_mut().zip(w_ref.iter_mut()) {
            let un = *ui + lam * *wi;
            *ui = un;
            *wi += un;
        }
        assert_eq!(u, u_ref);
        assert_eq!(w, w_ref);
        assert_eq!(
            Gf128::dot(&u, &w),
            u.iter()
                .zip(&w)
                .fold(Gf128::ZERO, |acc, (&x, &y)| acc + x * y)
        );
    }

    #[test]
    fn lt_table_matches_eval_and_boolean_hypercube() {
        let r = vec![Gf128(0x1234), Gf128(0x5678), Gf128(0x9abc), Gf128(0xdef0)];
        let table = lt_table(&r);
        assert_eq!(table.len(), 16);
        let eq_r = eq_table(&r);
        for jp in 0..16usize {
            let mut expected = Gf128::ZERO;
            for j in 0..16usize {
                if jp < j {
                    expected += eq_r[j];
                }
            }
            assert_eq!(table[jp], expected, "mismatch at j'={jp}");
        }
        let a = vec![Gf128(0xaaaa), Gf128(0xbbbb), Gf128(0xcccc), Gf128(0xdddd)];
        assert_eq!(mle_eval(&table, &a), lt_eval(&a, &r));
    }

    #[test]
    fn byte_bit_lut_matches_manual_sum() {
        let weights: Vec<Gf128> = (0..128)
            .map(|i| Gf128(((i as u128).wrapping_mul(0x9e37_79b9_7f4a_7c15)) ^ 0x12345))
            .collect();
        let lut = ByteBitLut::from_weights(&weights);
        let bits = 0xf0e1_d2c3_b4a5_9687_1357_9bdf_2468_ace0u128;
        let mut expected = Gf128::ZERO;
        for i in 0..128 {
            if (bits >> i) & 1 == 1 {
                expected += weights[i];
            }
        }
        assert_eq!(lut.eval_u128(bits), expected);
    }

    #[test]
    fn fixed_gf128_and_4x_simd_kernels_match_scalar_bit_for_bit() {
        let edge_scalars = [
            Gf128::ZERO,
            Gf128::ONE,
            Gf128(u128::MAX),
            Gf128(1u128 << 127),
            Gf128((1u128 << 63) | (1u128 << 127)),
            Gf128(0xdead_beef_cafe_babe_fedc_ba98_7654_3210),
            Gf128(0x8000_0000_0000_0001_8000_0000_0000_0001),
        ];
        let inputs: Vec<Gf128> = (0..73)
            .map(|i| {
                let lo = (i as u128).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (1u128 << 63);
                let hi = (i as u128).wrapping_mul(0xd1b5_4a32_d192_ed03) ^ (1u128 << 63);
                Gf128(lo | (hi << 64))
            })
            .collect();

        for &s in &edge_scalars {
            let fx = FixedGf128::new(s);
            for &x in &inputs {
                assert_eq!(fx.mul(x), mul_soft(s.0, x.0), "FixedGf128 mismatch for s={s}, x={x}");
            }
            for &s2 in &edge_scalars {
                let fx2 = FixedGf128::new(s2);
                let fx_xor = fx.xor(fx2);
                for &x in &inputs[..8] {
                    assert_eq!(fx_xor.mul(x), (s + s2) * x);
                }
            }
        }

        let r = Gf128(0xfedc_ba98_7654_3210_89ab_cdef_0123_4567);
        for len in [1usize, 2, 3, 4, 5, 7, 15, 16, 17, 33] {
            let mut a = inputs[..len].to_vec();
            let a_ref: Vec<Gf128> = a.iter().map(|&v| v * r).collect();
            Gf128::mul_slice_assign(&mut a, r);
            assert_eq!(a, a_ref);

            let mut dst = inputs[5..5 + len].to_vec();
            let src = &inputs[..len];
            let dst_ref: Vec<Gf128> = dst.iter().zip(src).map(|(&d, &s)| d + r * s).collect();
            Gf128::axpy_slice(&mut dst, src, r);
            assert_eq!(dst, dst_ref);

            let pairs = &inputs[..2 * len];
            let mut folded_slice = vec![Gf128::ZERO; len];
            fold_lsb_from_slice(pairs, &mut folded_slice, r);
            let mut folded_inp = pairs.to_vec();
            fold_lsb_in_place(&mut folded_inp, r);
            let folded_ref: Vec<Gf128> = (0..len)
                .map(|i| pairs[2 * i] + r * (pairs[2 * i] + pairs[2 * i + 1]))
                .collect();
            assert_eq!(folded_slice, folded_ref);
            assert_eq!(folded_inp, folded_ref);

            let f0 = &inputs[..len];
            let f1 = &inputs[1..1 + len];
            let g0 = &inputs[2..2 + len];
            let g1 = &inputs[3..3 + len];
            let (s0, s2) = Gf128::product2_sum_disjoint(f0, f1, g0, g1);
            let mut r0 = Gf128::ZERO;
            let mut r2 = Gf128::ZERO;
            for i in 0..len {
                r0 += f0[i] * g0[i];
                r2 += (f0[i] + f1[i]) * (g0[i] + g1[i]);
            }
            assert_eq!((s0, s2), (r0, r2));
        }
    }
}
