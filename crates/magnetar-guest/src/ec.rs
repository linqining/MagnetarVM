//! 256-bit modular arithmetic and elliptic-curve primitives (`secp256k1`, `p256`, `ed25519`)
//! accelerated by MagnetarVM's `SYS_UINT256_MODMUL` (`0x0109`) precompile.
//!
//! All field and scalar multiplications execute through [`crate::precompile::uint256_modmul`],
//! allowing `#![no_std]` guest programs to verify secp256k1/P-256 ECDSA signatures and perform
//! Ed25519 curve arithmetic with ~200x fewer RV64 cycles than software big-integer multiplication.

use crate::precompile::{uint256_modmul, uint256_modmul_ref, uint256_modsqr_ref};

/// 256-bit unsigned integer stored as 4 little-endian `u64` limbs.
pub type U256 = [u64; 4];

pub const U256_ZERO: U256 = [0, 0, 0, 0];
pub const U256_ONE: U256 = [1, 0, 0, 0];

/// Decode big-endian 32-byte array into `U256`.
#[inline]
pub fn from_be_bytes(bytes: &[u8; 32]) -> U256 {
    [
        u64::from_be_bytes([
            bytes[24], bytes[25], bytes[26], bytes[27], bytes[28], bytes[29], bytes[30], bytes[31],
        ]),
        u64::from_be_bytes([
            bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
        ]),
        u64::from_be_bytes([
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]),
        u64::from_be_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]),
    ]
}

/// Encode `U256` into big-endian 32-byte array.
#[inline]
pub fn to_be_bytes(x: U256) -> [u8; 32] {
    let mut out = [0u8; 32];
    out[0..8].copy_from_slice(&x[3].to_be_bytes());
    out[8..16].copy_from_slice(&x[2].to_be_bytes());
    out[16..24].copy_from_slice(&x[1].to_be_bytes());
    out[24..32].copy_from_slice(&x[0].to_be_bytes());
    out
}

/// Decode little-endian 32-byte array into `U256`.
#[inline]
pub fn from_le_bytes(bytes: &[u8; 32]) -> U256 {
    [
        u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]),
        u64::from_le_bytes([
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]),
        u64::from_le_bytes([
            bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
        ]),
        u64::from_le_bytes([
            bytes[24], bytes[25], bytes[26], bytes[27], bytes[28], bytes[29], bytes[30], bytes[31],
        ]),
    ]
}

/// Encode `U256` into little-endian 32-byte array.
#[inline]
pub fn to_le_bytes(x: U256) -> [u8; 32] {
    let mut out = [0u8; 32];
    out[0..8].copy_from_slice(&x[0].to_le_bytes());
    out[8..16].copy_from_slice(&x[1].to_le_bytes());
    out[16..24].copy_from_slice(&x[2].to_le_bytes());
    out[24..32].copy_from_slice(&x[3].to_le_bytes());
    out
}

#[inline]
pub fn u256_is_zero(a: U256) -> bool {
    (a[0] | a[1] | a[2] | a[3]) == 0
}

#[inline(always)]
pub fn u256_ge(a: U256, b: U256) -> bool {
    if a[3] != b[3] {
        return a[3] > b[3];
    }
    if a[2] != b[2] {
        return a[2] > b[2];
    }
    if a[1] != b[1] {
        return a[1] > b[1];
    }
    a[0] >= b[0]
}

#[inline(always)]
pub fn u256_lt(a: U256, b: U256) -> bool {
    !u256_ge(a, b)
}

#[inline(always)]
fn u256_add_carry(a: U256, b: U256) -> (U256, bool) {
    let (r0, c0) = a[0].overflowing_add(b[0]);
    let (t1, c1a) = a[1].overflowing_add(b[1]);
    let (r1, c1b) = t1.overflowing_add(c0 as u64);
    let c1 = c1a | c1b;
    let (t2, c2a) = a[2].overflowing_add(b[2]);
    let (r2, c2b) = t2.overflowing_add(c1 as u64);
    let c2 = c2a | c2b;
    let (t3, c3a) = a[3].overflowing_add(b[3]);
    let (r3, c3b) = t3.overflowing_add(c2 as u64);
    ([r0, r1, r2, r3], c3a | c3b)
}

#[inline(always)]
fn u256_sub_borrow(a: U256, b: U256) -> (U256, bool) {
    let (r0, b0) = a[0].overflowing_sub(b[0]);
    let (t1, b1a) = a[1].overflowing_sub(b[1]);
    let (r1, b1b) = t1.overflowing_sub(b0 as u64);
    let b1 = b1a | b1b;
    let (t2, b2a) = a[2].overflowing_sub(b[2]);
    let (r2, b2b) = t2.overflowing_sub(b1 as u64);
    let b2 = b2a | b2b;
    let (t3, b3a) = a[3].overflowing_sub(b[3]);
    let (r3, b3b) = t3.overflowing_sub(b2 as u64);
    ([r0, r1, r2, r3], b3a | b3b)
}

#[inline(always)]
pub fn u256_add_no_carry(a: U256, b: U256) -> U256 {
    u256_add_carry(a, b).0
}

#[inline(always)]
pub fn u256_sub_borrow_pub(a: U256, b: U256) -> (U256, bool) {
    u256_sub_borrow(a, b)
}

/// Reduce any 256-bit value modulo `m` (using `uint256_modmul(a, 1, m)` so it is exact in 1 call).
#[inline]
pub fn reduce_mod(a: U256, m: U256) -> U256 {
    if u256_lt(a, m) {
        a
    } else {
        uint256_modmul(a, U256_ONE, m)
    }
}

/// `(a + b) mod m`, assuming `a < m` and `b < m`.
#[inline]
pub fn add_mod(a: U256, b: U256, m: U256) -> U256 {
    let (sum, carry) = u256_add_carry(a, b);
    if carry || u256_ge(sum, m) {
        u256_sub_borrow(sum, m).0
    } else {
        sum
    }
}

/// `(a - b) mod m`, assuming `a < m` and `b < m`.
#[inline]
pub fn sub_mod(a: U256, b: U256, m: U256) -> U256 {
    let (diff, borrow) = u256_sub_borrow(a, b);
    if borrow {
        u256_add_carry(diff, m).0
    } else {
        diff
    }
}

/// `(-a) mod m`, assuming `a < m`.
#[inline]
pub fn neg_mod(a: U256, m: U256) -> U256 {
    if u256_is_zero(a) {
        U256_ZERO
    } else {
        u256_sub_borrow(m, a).0
    }
}

/// `(a * b) mod m` backed by `SYS_UINT256_MODMUL`.
#[inline]
pub fn mul_mod(a: U256, b: U256, m: U256) -> U256 {
    uint256_modmul(a, b, m)
}

/// Zero-copy `(a * *b) mod *m` backed by `SYS_UINT256_MODMUL`.
#[inline(always)]
pub fn mul_mod_ref(a: U256, b: &U256, m: &U256) -> U256 {
    uint256_modmul_ref(a, b, m)
}

/// `a^2 mod m` backed by `SYS_UINT256_MODMUL`.
#[inline]
pub fn sq_mod(a: U256, m: U256) -> U256 {
    uint256_modsqr_ref(a, &m)
}

/// Zero-copy `a^2 mod *m` backed by `SYS_UINT256_MODMUL` (`a0 == a1`).
#[inline(always)]
pub fn sq_mod_ref(a: U256, m: &U256) -> U256 {
    uint256_modsqr_ref(a, m)
}

/// `base^exp mod m` via binary square-and-multiply backed by `SYS_UINT256_MODMUL`.
pub fn pow_mod(base: U256, exp: U256, m: U256) -> U256 {
    let mut res = U256_ONE;
    let b = reduce_mod(base, m);
    let mut started = false;
    for limb in (0..4).rev() {
        let w = exp[limb];
        for bit in (0..64).rev() {
            if started {
                res = sq_mod(res, m);
            }
            if ((w >> bit) & 1) != 0 {
                res = if started { mul_mod(res, b, m) } else { b };
                started = true;
            }
        }
    }
    res
}

/// Right-shift a 256-bit integer by 1 bit.
#[inline]
fn u256_shr1(a: U256) -> U256 {
    [
        (a[0] >> 1) | (a[1] << 63),
        (a[1] >> 1) | (a[2] << 63),
        (a[2] >> 1) | (a[3] << 63),
        a[3] >> 1,
    ]
}

/// Halve `x mod m` for odd modulus `m`: `if x even { x/2 } else { (x+m)/2 }`.
#[inline]
fn half_mod_odd(x: U256, m: U256) -> U256 {
    if (x[0] & 1) == 0 {
        u256_shr1(x)
    } else {
        let (sum, carry) = u256_add_carry(x, m);
        let mut r = u256_shr1(sum);
        if carry {
            r[3] |= 1u64 << 63;
        }
        r
    }
}

/// Pure-RV64I binary extended GCD computing `a^(-1) mod m` for odd prime `m` and `0 < a < m`.
/// Zero `SYS_UINT256_MODMUL` calls; callers verify `mul_mod(a, inv, m) == 1` once.
pub fn gcd_inv_u256(a: U256, m: U256) -> Option<U256> {
    if u256_is_zero(a) || (m[0] & 1) == 0 {
        return None;
    }
    let mut u = a;
    let mut v = m;
    let mut x1 = U256_ONE;
    let mut x2 = U256_ZERO;
    while u != U256_ONE && v != U256_ONE {
        while (u[0] & 1) == 0 {
            u = u256_shr1(u);
            x1 = half_mod_odd(x1, m);
            if u == U256_ZERO {
                return None;
            }
        }
        while (v[0] & 1) == 0 {
            v = u256_shr1(v);
            x2 = half_mod_odd(x2, m);
            if v == U256_ZERO {
                return None;
            }
        }
        if u256_ge(u, v) {
            u = u256_sub_borrow(u, v).0;
            x1 = sub_mod(x1, x2, m);
        } else {
            v = u256_sub_borrow(v, u).0;
            x2 = sub_mod(x2, x1, m);
        }
    }
    if u == U256_ONE {
        Some(x1)
    } else {
        Some(x2)
    }
}

/// Modular inverse `a^(-1) mod p` for odd prime `p > 2`.
/// Uses pure-RV64I binary extended GCD plus **1 verified `SYS_UINT256_MODMUL` check**
/// (`a * inv == 1 mod p` and `inv < p`), cutting ~384 modmuls down to 1 (100% deterministic & sound).
pub fn inv_mod_prime(a: U256, p: U256) -> Option<U256> {
    let a = reduce_mod(a, p);
    if u256_is_zero(a) {
        return None;
    }
    let inv = gcd_inv_u256(a, p)?;
    if !u256_lt(inv, p) || mul_mod(a, inv, p) != U256_ONE {
        return None;
    }
    Some(inv)
}

/// Batch-invert `zs` into `out` using Montgomery's trick (1 `inv_mod_prime` + `3*(n-1)` modmuls).
pub fn batch_inv_mod_prime<const N: usize>(zs: &[U256; N], p: U256) -> Option<[U256; N]> {
    let mut prefix = [U256_ONE; N];
    let mut acc = U256_ONE;
    for i in 0..N {
        prefix[i] = acc;
        acc = mul_mod(acc, zs[i], p);
    }
    let mut inv_acc = inv_mod_prime(acc, p)?;
    let mut out = [U256_ZERO; N];
    for i in (0..N).rev() {
        out[i] = mul_mod(inv_acc, prefix[i], p);
        inv_acc = mul_mod(inv_acc, zs[i], p);
    }
    Some(out)
}

/// Exact 256x256 -> 512-bit unsigned multiplication (pure RV64I, 0 precompile calls).
fn u256_mul_wide(a: U256, b: U256) -> [u64; 8] {
    let mut out = [0u64; 8];
    for i in 0..4 {
        let mut carry = 0u128;
        for j in 0..4 {
            let v = (a[i] as u128) * (b[j] as u128) + (out[i + j] as u128) + carry;
            out[i + j] = v as u64;
            carry = v >> 64;
        }
        out[i + 4] = carry as u64;
    }
    out
}

#[inline]
fn get_bit(x: U256, idx: usize) -> bool {
    ((x[idx >> 6] >> (idx & 63)) & 1) != 0
}

// ============================================================================
// Short Weierstrass Helper (used by secp256k1 & P-256)
// ============================================================================

/// Affine point on a short Weierstrass curve `y^2 = x^3 + a*x + b (mod p)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShortWeierstrassAffine {
    pub x: U256,
    pub y: U256,
    pub infinity: bool,
}

impl ShortWeierstrassAffine {
    pub const IDENTITY: Self = Self {
        x: U256_ZERO,
        y: U256_ZERO,
        infinity: true,
    };

    #[inline]
    pub const fn new(x: U256, y: U256) -> Self {
        Self {
            x,
            y,
            infinity: false,
        }
    }

    pub fn is_on_curve(&self, p: U256, a: U256, b: U256) -> bool {
        if self.infinity {
            return true;
        }
        if !u256_lt(self.x, p) || !u256_lt(self.y, p) {
            return false;
        }
        let y2 = sq_mod(self.y, p);
        let x2 = sq_mod(self.x, p);
        let x3 = mul_mod(x2, self.x, p);
        let ax = if u256_is_zero(a) {
            U256_ZERO
        } else {
            mul_mod(a, self.x, p)
        };
        let rhs = add_mod(add_mod(x3, ax, p), b, p);
        y2 == rhs
    }

    #[inline]
    pub fn neg(&self, p: U256) -> Self {
        if self.infinity || u256_is_zero(self.y) {
            *self
        } else {
            Self::new(self.x, neg_mod(self.y, p))
        }
    }

    #[inline]
    pub fn to_jacobian(&self) -> ShortWeierstrassJacobian {
        if self.infinity {
            ShortWeierstrassJacobian::IDENTITY
        } else {
            ShortWeierstrassJacobian {
                x: self.x,
                y: self.y,
                z: U256_ONE,
            }
        }
    }
}

/// Fast verified affine doubling using a prover-supplied slope hint `lambda`:
/// verifies `lambda * 2y == 3x^2 + a (mod p)` (**4 modmuls**).
/// Returns `None` if the slope hint is invalid (`>= p` or wrong equation).
pub fn affine_double_hint(
    pt: &ShortWeierstrassAffine,
    p: U256,
    a: U256,
    a_is_zero: bool,
    lambda: U256,
) -> Option<ShortWeierstrassAffine> {
    affine_double_hint_ref(pt, &p, &a, a_is_zero, lambda)
}

#[inline]
fn affine_double_hint_ref(
    pt: &ShortWeierstrassAffine,
    p: &U256,
    a: &U256,
    a_is_zero: bool,
    lambda: U256,
) -> Option<ShortWeierstrassAffine> {
    if pt.infinity || u256_is_zero(pt.y) {
        return Some(ShortWeierstrassAffine::IDENTITY);
    }
    if !u256_lt(lambda, *p) {
        return None;
    }
    let x2 = sq_mod_ref(pt.x, p);
    let mut num = add_mod(add_mod(x2, x2, *p), x2, *p);
    if !a_is_zero {
        num = add_mod(num, *a, *p);
    }
    let den = add_mod(pt.y, pt.y, *p);
    if mul_mod_ref(lambda, &den, p) != num {
        return None;
    }
    let l2 = sq_mod_ref(lambda, p);
    let x3 = sub_mod(l2, add_mod(pt.x, pt.x, *p), *p);
    let dx = sub_mod(pt.x, x3, *p);
    let y3 = sub_mod(mul_mod_ref(lambda, &dx, p), pt.y, *p);
    Some(ShortWeierstrassAffine::new(x3, y3))
}

/// Fast verified affine addition using a prover-supplied slope hint `lambda`:
/// verifies `lambda * (x2 - x1) == y2 - y1 (mod p)` (**3 modmuls**).
/// Handles identity, doubling, and inverse points soundly.
pub fn affine_add_hint(
    p1: &ShortWeierstrassAffine,
    p2: &ShortWeierstrassAffine,
    p: U256,
    a: U256,
    a_is_zero: bool,
    next_slope: &mut (impl FnMut() -> U256 + ?Sized),
) -> Option<ShortWeierstrassAffine> {
    affine_add_hint_ref(p1, p2, &p, &a, a_is_zero, next_slope)
}

#[inline]
fn affine_add_hint_ref(
    p1: &ShortWeierstrassAffine,
    p2: &ShortWeierstrassAffine,
    p: &U256,
    a: &U256,
    a_is_zero: bool,
    next_slope: &mut (impl FnMut() -> U256 + ?Sized),
) -> Option<ShortWeierstrassAffine> {
    if p1.infinity {
        return Some(*p2);
    }
    if p2.infinity {
        return Some(*p1);
    }
    if p1.x == p2.x {
        if p1.y == p2.y {
            let lambda = next_slope();
            return affine_double_hint_ref(p1, p, a, a_is_zero, lambda);
        } else {
            return Some(ShortWeierstrassAffine::IDENTITY);
        }
    }
    let lambda = next_slope();
    if !u256_lt(lambda, *p) {
        return None;
    }
    let dx = sub_mod(p2.x, p1.x, *p);
    let dy = sub_mod(p2.y, p1.y, *p);
    if mul_mod_ref(lambda, &dx, p) != dy {
        return None;
    }
    let l2 = sq_mod_ref(lambda, p);
    let x3 = sub_mod(sub_mod(l2, p1.x, *p), p2.x, *p);
    let dx13 = sub_mod(p1.x, x3, *p);
    let y3 = sub_mod(mul_mod_ref(lambda, &dx13, p), p1.y, *p);
    Some(ShortWeierstrassAffine::new(x3, y3))
}

/// Eisenträger–Lauter–Montgomery fused affine `2 * p1 + p2` (**5 modmuls** instead of `4 + 3 = 7`),
/// omitting the intermediate ordinate `y_{p1 + p2}` via `(lambda_1 + lambda_2)(x_1 - x_3) == 2 y_1`.
/// Handles all identity, doubling, and inverse point edge cases soundly.
#[inline]
fn affine_dbl_add_hint_ref(
    p1: &ShortWeierstrassAffine,
    p2: &ShortWeierstrassAffine,
    p: &U256,
    a: &U256,
    a_is_zero: bool,
    next_slope: &mut (impl FnMut() -> U256 + ?Sized),
) -> Option<ShortWeierstrassAffine> {
    if p1.infinity {
        return Some(*p2);
    }
    if p2.infinity {
        let s = next_slope();
        return affine_double_hint_ref(p1, p, a, a_is_zero, s);
    }
    if p1.x == p2.x {
        if p1.y == p2.y {
            let s = next_slope();
            let dbl = affine_double_hint_ref(p1, p, a, a_is_zero, s)?;
            return affine_add_hint_ref(&dbl, p1, p, a, a_is_zero, next_slope);
        } else {
            // 2 * P + (-P) = P
            return Some(*p1);
        }
    }
    let lam1 = next_slope();
    if !u256_lt(lam1, *p) {
        return None;
    }
    let dx12 = sub_mod(p2.x, p1.x, *p);
    let dy12 = sub_mod(p2.y, p1.y, *p);
    if mul_mod_ref(lam1, &dx12, p) != dy12 {
        return None;
    }
    let x3 = sub_mod(sub_mod(sq_mod_ref(lam1, p), p1.x, *p), p2.x, *p);
    if x3 == p1.x {
        // Since p2 != O and x1 != x2, x_{p1+p2} == x1 iff p1 + p2 = -p1 (or 2*p1 = O when y1 == 0).
        return if u256_is_zero(p1.y) {
            Some(*p2)
        } else {
            Some(ShortWeierstrassAffine::IDENTITY)
        };
    }
    let lam2 = next_slope();
    if !u256_lt(lam2, *p) {
        return None;
    }
    let l12 = add_mod(lam1, lam2, *p);
    let dx13 = sub_mod(p1.x, x3, *p);
    let two_y1 = add_mod(p1.y, p1.y, *p);
    if mul_mod_ref(l12, &dx13, p) != two_y1 {
        return None;
    }
    let x4 = sub_mod(sub_mod(sq_mod_ref(lam2, p), p1.x, *p), x3, *p);
    let dx14 = sub_mod(p1.x, x4, *p);
    let y4 = sub_mod(mul_mod_ref(lam2, &dx14, p), p1.y, *p);
    Some(ShortWeierstrassAffine::new(x4, y4))
}

/// Compute exact affine slope for doubling `pt` (host/hint-generator helper).
#[inline]
pub fn affine_double_slope(pt: &ShortWeierstrassAffine, p: U256, a: U256, a_is_zero: bool) -> U256 {
    let x2 = sq_mod(pt.x, p);
    let mut num = add_mod(add_mod(x2, x2, p), x2, p);
    if !a_is_zero {
        num = add_mod(num, a, p);
    }
    let den = add_mod(pt.y, pt.y, p);
    let inv = gcd_inv_u256(den, p).unwrap_or(U256_ZERO);
    mul_mod(num, inv, p)
}

/// Compute exact affine slope for adding `p1 + p2` when `p1.x != p2.x` (host/hint-generator helper).
#[inline]
pub fn affine_add_slope(p1: &ShortWeierstrassAffine, p2: &ShortWeierstrassAffine, p: U256) -> U256 {
    let dx = sub_mod(p2.x, p1.x, p);
    let dy = sub_mod(p2.y, p1.y, p);
    let inv = gcd_inv_u256(dx, p).unwrap_or(U256_ZERO);
    mul_mod(dy, inv, p)
}

    /// Complete Jacobian doubling specialized for `a = 0` (`secp256k1`, `dbl-2009-l`, 7 modmuls).
/// Jacobian projective point `(X, Y, Z)` representing `(X / Z^2, Y / Z^3)`; `Z == 0` is infinity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShortWeierstrassJacobian {
    pub x: U256,
    pub y: U256,
    pub z: U256,
}

impl ShortWeierstrassJacobian {
    pub fn double_a0(&self, p: U256) -> Self {
        if self.is_identity() || u256_is_zero(self.y) {
            return Self::IDENTITY;
        }
        let a_sq = sq_mod(self.x, p);
        let b_sq = sq_mod(self.y, p);
        let c_sq = sq_mod(b_sq, p);
        let xb = add_mod(self.x, b_sq, p);
        let d_raw = sub_mod(sub_mod(sq_mod(xb, p), a_sq, p), c_sq, p);
        let d = add_mod(d_raw, d_raw, p); // 4 * X * Y^2
        let e = add_mod(add_mod(a_sq, a_sq, p), a_sq, p); // 3 * X^2
        let f = sq_mod(e, p);
        let x3 = sub_mod(f, add_mod(d, d, p), p);
        let c2 = add_mod(c_sq, c_sq, p);
        let c4 = add_mod(c2, c2, p);
        let c8 = add_mod(c4, c4, p);
        let y3 = sub_mod(mul_mod(e, sub_mod(d, x3, p), p), c8, p);
        let yz = mul_mod(self.y, self.z, p);
        let z3 = add_mod(yz, yz, p);
        Self {
            x: x3,
            y: y3,
            z: z3,
        }
    }

    /// Complete Jacobian doubling specialized for `a = p - 3` (`P-256`, `dbl-2001-b`, 8 modmuls).
    pub fn double_am3(&self, p: U256) -> Self {
        if self.is_identity() || u256_is_zero(self.y) {
            return Self::IDENTITY;
        }
        let delta = sq_mod(self.z, p);
        let gamma = sq_mod(self.y, p);
        let beta = mul_mod(self.x, gamma, p);
        let xmd = sub_mod(self.x, delta, p);
        let xpd = add_mod(self.x, delta, p);
        let t = mul_mod(xmd, xpd, p);
        let alpha = add_mod(add_mod(t, t, p), t, p);
        let beta2 = add_mod(beta, beta, p);
        let beta4 = add_mod(beta2, beta2, p);
        let beta8 = add_mod(beta4, beta4, p);
        let x3 = sub_mod(sq_mod(alpha, p), beta8, p);
        let ypz = add_mod(self.y, self.z, p);
        let z3 = sub_mod(sub_mod(sq_mod(ypz, p), gamma, p), delta, p);
        let g2 = sq_mod(gamma, p);
        let g4 = add_mod(g2, g2, p);
        let g8 = add_mod(g4, g4, p);
        let g8 = add_mod(g8, g8, p); // 8 * gamma^2
        let y3 = sub_mod(mul_mod(alpha, sub_mod(beta4, x3, p), p), g8, p);
        Self {
            x: x3,
            y: y3,
            z: z3,
        }
    }

    /// Fast mixed Jacobian + Affine addition (`madd-2007-bl`, 11 modmuls) with full edge cases.
    pub fn add_mixed(&self, other: &ShortWeierstrassAffine, p: U256, a: U256, a_is_zero: bool, a_is_m3: bool) -> Self {
        if self.is_identity() {
            return other.to_jacobian();
        }
        if other.infinity {
            return *self;
        }
        let z1z1 = sq_mod(self.z, p);
        let u2 = mul_mod(other.x, z1z1, p);
        let s2 = mul_mod(other.y, mul_mod(self.z, z1z1, p), p);
        if u2 == self.x {
            if s2 == self.y {
                return if a_is_zero {
                    self.double_a0(p)
                } else if a_is_m3 {
                    self.double_am3(p)
                } else {
                    self.double(p, a)
                };
            } else {
                return Self::IDENTITY;
            }
        }
        let h = sub_mod(u2, self.x, p);
        let hh = sq_mod(h, p);
        let i = add_mod(hh, hh, p);
        let i = add_mod(i, i, p); // 4 * hh
        let j = mul_mod(h, i, p);
        let r = sub_mod(s2, self.y, p);
        let r = add_mod(r, r, p);
        let v = mul_mod(self.x, i, p);
        let x3 = sub_mod(sub_mod(sq_mod(r, p), j, p), add_mod(v, v, p), p);
        let y1j = mul_mod(self.y, j, p);
        let y3 = sub_mod(mul_mod(r, sub_mod(v, x3, p), p), add_mod(y1j, y1j, p), p);
        let z1ph = add_mod(self.z, h, p);
        let z3 = sub_mod(sub_mod(sq_mod(z1ph, p), z1z1, p), hh, p);
        Self {
            x: x3,
            y: y3,
            z: z3,
        }
    }
    pub const IDENTITY: Self = Self {
        x: U256_ONE,
        y: U256_ONE,
        z: U256_ZERO,
    };

    #[inline]
    pub fn is_identity(&self) -> bool {
        u256_is_zero(self.z)
    }

    pub fn to_affine(&self, p: U256) -> ShortWeierstrassAffine {
        if self.is_identity() {
            return ShortWeierstrassAffine::IDENTITY;
        }
        let z_inv = inv_mod_prime(self.z, p).unwrap();
        let z_inv2 = sq_mod(z_inv, p);
        let z_inv3 = mul_mod(z_inv2, z_inv, p);
        ShortWeierstrassAffine::new(mul_mod(self.x, z_inv2, p), mul_mod(self.y, z_inv3, p))
    }

    /// Standard Jacobian doubling for `y^2 = x^3 + a*x + b (mod p)`.
    pub fn double(&self, p: U256, a: U256) -> Self {
        if self.is_identity() || u256_is_zero(self.y) {
            return Self::IDENTITY;
        }
        let y2 = sq_mod(self.y, p);
        let xy2 = mul_mod(self.x, y2, p);
        let s = add_mod(xy2, xy2, p);
        let s = add_mod(s, s, p); // 4 * X * Y^2
        let x2 = sq_mod(self.x, p);
        let mut m = add_mod(add_mod(x2, x2, p), x2, p); // 3 * X^2
        if !u256_is_zero(a) {
            let z2 = sq_mod(self.z, p);
            let z4 = sq_mod(z2, p);
            m = add_mod(m, mul_mod(a, z4, p), p);
        }
        let m2 = sq_mod(m, p);
        let two_s = add_mod(s, s, p);
        let x3 = sub_mod(m2, two_s, p);

        let y4 = sq_mod(y2, p);
        let two_y4 = add_mod(y4, y4, p);
        let four_y4 = add_mod(two_y4, two_y4, p);
        let eight_y4 = add_mod(four_y4, four_y4, p);
        let y3 = sub_mod(mul_mod(m, sub_mod(s, x3, p), p), eight_y4, p);
        let yz = mul_mod(self.y, self.z, p);
        let z3 = add_mod(yz, yz, p);
        Self {
            x: x3,
            y: y3,
            z: z3,
        }
    }

    /// Complete Jacobian addition handling identity, doubling, and inverse cases.
    pub fn add(&self, other: &Self, p: U256, a: U256) -> Self {
        if self.is_identity() {
            return *other;
        }
        if other.is_identity() {
            return *self;
        }
        let z1_2 = sq_mod(self.z, p);
        let z2_2 = sq_mod(other.z, p);
        let u1 = mul_mod(self.x, z2_2, p);
        let u2 = mul_mod(other.x, z1_2, p);
        let z1_3 = mul_mod(z1_2, self.z, p);
        let z2_3 = mul_mod(z2_2, other.z, p);
        let s1 = mul_mod(self.y, z2_3, p);
        let s2 = mul_mod(other.y, z1_3, p);
        if u1 == u2 {
            if s1 == s2 {
                return self.double(p, a);
            } else {
                return Self::IDENTITY;
            }
        }
        let h = sub_mod(u2, u1, p);
        let r = sub_mod(s2, s1, p);
        let h2 = sq_mod(h, p);
        let h3 = mul_mod(h2, h, p);
        let u1_h2 = mul_mod(u1, h2, p);
        let two_u1_h2 = add_mod(u1_h2, u1_h2, p);
        let x3 = sub_mod(sub_mod(sq_mod(r, p), h3, p), two_u1_h2, p);
        let y3 = sub_mod(mul_mod(r, sub_mod(u1_h2, x3, p), p), mul_mod(s1, h3, p), p);
        let z3 = mul_mod(mul_mod(self.z, other.z, p), h, p);
        Self {
            x: x3,
            y: y3,
            z: z3,
        }
    }

    /// Scalar multiplication `k * self` via binary double-and-add.
    pub fn scalar_mul(&self, k: U256, p: U256, a: U256) -> Self {
        let mut acc = Self::IDENTITY;
        let mut started = false;
        for bit in (0..256).rev() {
            if started {
                acc = acc.double(p, a);
            }
            if get_bit(k, bit) {
                acc = if started { acc.add(self, p, a) } else { *self };
                started = true;
            }
        }
        acc
    }
}

/// Fast no-inversion ECDSA x-coordinate check for Jacobian point `(X, Y, Z)` (`Z != 0`):
/// checks `X == r * Z^2 (mod p)` or (`r + n < p && X == (r + n) * Z^2 (mod p)`).
#[inline]
fn ecdsa_check_x_jac(pt: &ShortWeierstrassJacobian, r: U256, p: U256, n: U256) -> bool {
    if pt.is_identity() {
        return false;
    }
    let z2 = sq_mod(pt.z, p);
    if mul_mod(r, z2, p) == pt.x {
        return true;
    }
    let (r_plus_n, carry) = u256_add_carry(r, n);
    if !carry && u256_lt(r_plus_n, p) {
        return mul_mod(r_plus_n, z2, p) == pt.x;
    }
    false
}

// ============================================================================
// Exact 512-bit Signed Integer LLL Lattice Reducer & wNAF + `2P + Q` Engine
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct I512 {
    neg: bool,
    mag: [u64; 8],
}

impl I512 {
    const ZERO: Self = Self {
        neg: false,
        mag: [0; 8],
    };

    #[inline]
    fn from_u256(x: U256) -> Self {
        Self {
            neg: false,
            mag: [x[0], x[1], x[2], x[3], 0, 0, 0, 0],
        }
    }

    #[inline]
    fn from_i64(v: i64) -> Self {
        if v == 0 {
            Self::ZERO
        } else if v < 0 {
            Self {
                neg: true,
                mag: [v.wrapping_neg() as u64, 0, 0, 0, 0, 0, 0, 0],
            }
        } else {
            Self {
                neg: false,
                mag: [v as u64, 0, 0, 0, 0, 0, 0, 0],
            }
        }
    }

    #[inline]
    fn is_zero(&self) -> bool {
        (self.mag[0]
            | self.mag[1]
            | self.mag[2]
            | self.mag[3]
            | self.mag[4]
            | self.mag[5]
            | self.mag[6]
            | self.mag[7])
            == 0
    }

    #[inline]
    fn mag_ge(a: &[u64; 8], b: &[u64; 8]) -> bool {
        for i in (0..8).rev() {
            if a[i] != b[i] {
                return a[i] > b[i];
            }
        }
        true
    }

    #[inline]
    fn mag_add(a: &[u64; 8], b: &[u64; 8]) -> [u64; 8] {
        let mut out = [0u64; 8];
        let mut c = 0u128;
        for i in 0..8 {
            let s = (a[i] as u128) + (b[i] as u128) + c;
            out[i] = s as u64;
            c = s >> 64;
        }
        out
    }

    #[inline]
    fn mag_sub(a: &[u64; 8], b: &[u64; 8]) -> [u64; 8] {
        let mut out = [0u64; 8];
        let mut br = 0u128;
        for i in 0..8 {
            let ai = a[i] as u128;
            let bi = (b[i] as u128) + br;
            if ai >= bi {
                out[i] = (ai - bi) as u64;
                br = 0;
            } else {
                out[i] = ((1u128 << 64) + ai - bi) as u64;
                br = 1;
            }
        }
        out
    }

    #[inline]
    fn add(self, rhs: Self) -> Self {
        if self.is_zero() {
            return rhs;
        }
        if rhs.is_zero() {
            return self;
        }
        if self.neg == rhs.neg {
            Self {
                neg: self.neg,
                mag: Self::mag_add(&self.mag, &rhs.mag),
            }
        } else if Self::mag_ge(&self.mag, &rhs.mag) {
            let m = Self::mag_sub(&self.mag, &rhs.mag);
            let mut r = Self {
                neg: self.neg,
                mag: m,
            };
            if r.is_zero() {
                r.neg = false;
            }
            r
        } else {
            let m = Self::mag_sub(&rhs.mag, &self.mag);
            let mut r = Self {
                neg: rhs.neg,
                mag: m,
            };
            if r.is_zero() {
                r.neg = false;
            }
            r
        }
    }

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        let mut nr = rhs;
        if !nr.is_zero() {
            nr.neg = !nr.neg;
        }
        self.add(nr)
    }

    fn shl_mul_i64(self, q: i64, shift: u32) -> Self {
        if self.is_zero() || q == 0 {
            return Self::ZERO;
        }
        let q_neg = q < 0;
        let q_abs = q.unsigned_abs() as u128;
        let mut prod = [0u64; 8];
        let mut carry = 0u128;
        for i in 0..8 {
            let v = (self.mag[i] as u128) * q_abs + carry;
            prod[i] = v as u64;
            carry = v >> 64;
        }
        let word_sh = (shift / 64) as usize;
        let bit_sh = shift % 64;
        let mut shifted = [0u64; 8];
        if word_sh < 8 {
            for i in word_sh..8 {
                let mut w = prod[i - word_sh] << bit_sh;
                if bit_sh > 0 && i > word_sh {
                    w |= prod[i - word_sh - 1] >> (64 - bit_sh);
                }
                shifted[i] = w;
            }
        }
        let mut out = Self {
            neg: self.neg ^ q_neg,
            mag: shifted,
        };
        if out.is_zero() {
            out.neg = false;
        }
        out
    }

    #[inline]
    fn to_f64(&self) -> f64 {
        let mut hi_idx = None;
        for i in (0..8).rev() {
            if self.mag[i] != 0 {
                hi_idx = Some(i);
                break;
            }
        }
        let Some(i) = hi_idx else {
            return 0.0;
        };
        let scale_i = f64::from_bits((((i as i32) * 64 + 1023) as u64) << 52);
        let mut val = (self.mag[i] as f64) * scale_i;
        if i > 0 {
            let scale_lo = f64::from_bits(((((i - 1) as i32) * 64 + 1023) as u64) << 52);
            val += (self.mag[i - 1] as f64) * scale_lo;
        }
        if self.neg {
            -val
        } else {
            val
        }
    }
}

#[inline]
fn f64_abs_core(x: f64) -> f64 {
    f64::from_bits(x.to_bits() & 0x7fff_ffff_ffff_ffff)
}

#[inline]
fn f64_top_integer_step(mu: f64) -> (i64, u32) {
    let bits = mu.to_bits();
    let neg = (bits >> 63) != 0;
    let exp = (((bits >> 52) & 0x7ff) as i32) - 1023;
    if exp < -1 {
        return (0, 0);
    }
    if exp <= 48 {
        let a = f64::from_bits(bits & 0x7fff_ffff_ffff_ffff);
        let mag = (a + 0.5) as i64;
        return (if neg { -mag } else { mag }, 0);
    }
    let sig = ((bits & ((1u64 << 52) - 1)) | (1u64 << 52)) >> 8;
    let shift = (exp - 44) as u32;
    let q = sig as i64;
    (if neg { -q } else { q }, shift)
}

fn compute_gs<const D: usize>(
    basis: &[[I512; D]; D],
    b_star: &mut [[f64; D]; D],
    mu: &mut [[f64; D]; D],
    b_norm: &mut [f64; D],
    up_to: usize,
) {
    for i in 0..=up_to {
        for c in 0..D {
            b_star[i][c] = basis[i][c].to_f64();
        }
        for j in 0..i {
            let mut dot = 0.0f64;
            for c in 0..D {
                dot += basis[i][c].to_f64() * b_star[j][c];
            }
            let m = if b_norm[j] > 0.0 { dot / b_norm[j] } else { 0.0 };
            mu[i][j] = m;
            for c in 0..D {
                b_star[i][c] -= m * b_star[j][c];
            }
        }
        let mut nrm = 0.0f64;
        for c in 0..D {
            nrm += b_star[i][c] * b_star[i][c];
        }
        b_norm[i] = nrm;
    }
}

/// Exact-integer LLL basis reduction (`delta = 0.99`) using step-limited IEEE-754 Gram-Schmidt.
/// Every row operation is applied in exact `I512` arithmetic so lattice membership is unconditional.
fn lll_reduce<const D: usize>(basis: &mut [[I512; D]; D]) {
    let mut b_star = [[0.0f64; D]; D];
    let mut mu = [[0.0f64; D]; D];
    let mut b_norm = [0.0f64; D];
    compute_gs(basis, &mut b_star, &mut mu, &mut b_norm, D - 1);

    let mut k = 1usize;
    let mut iters = 0usize;
    while k < D && iters < 1024 {
        iters += 1;
        for j in (0..k).rev() {
            for _ in 0..8 {
                if f64_abs_core(mu[k][j]) <= 0.501 {
                    break;
                }
                let (q, sh) = f64_top_integer_step(mu[k][j]);
                if q == 0 {
                    break;
                }
                for c in 0..D {
                    let sub_term = basis[j][c].shl_mul_i64(q, sh);
                    basis[k][c] = basis[k][c].sub(sub_term);
                }
                compute_gs(basis, &mut b_star, &mut mu, &mut b_norm, k);
            }
        }
        let m_prev = mu[k][k - 1];
        if b_norm[k] >= (0.99 - m_prev * m_prev) * b_norm[k - 1] {
            k += 1;
        } else {
            basis.swap(k, k - 1);
            compute_gs(basis, &mut b_star, &mut mu, &mut b_norm, k);
            if k > 1 {
                k -= 1;
            }
        }
    }
}

/// Fast `u128` width-`w` Non-Adjacent Form encoder using `trailing_zeros()` to skip zero runs.
#[inline]
fn encode_wnaf_u128<const MAX_BITS: usize>(mut k: u128, width: u32) -> ([i8; MAX_BITS], usize) {
    let mut out = [0i8; MAX_BITS];
    let mask = (1u128 << width) - 1;
    let half = 1i64 << (width - 1);
    let full = 1i64 << width;
    let mut pos = 0usize;
    let mut top = 0usize;
    while k != 0 {
        let tz = k.trailing_zeros() as usize;
        pos += tz;
        k >>= tz;
        let rem = (k & mask) as i64;
        let d = if rem >= half { rem - full } else { rem };
        out[pos] = d as i8;
        top = pos + 1;
        if d > 0 {
            k -= d as u128;
        } else {
            k += (-d) as u128;
        }
        k >>= width;
        pos += width as usize;
    }
    (out, top)
}

/// Fast 192-bit (`[u64; 3]`) width-`w` Non-Adjacent Form encoder using `trailing_zeros()` to skip zero runs.
#[inline]
fn encode_wnaf_u192<const MAX_BITS: usize>(mut k: [u64; 3], width: u32) -> ([i8; MAX_BITS], usize) {
    #[inline(always)]
    fn shr_u192(a: [u64; 3], s: usize) -> [u64; 3] {
        if s >= 192 {
            [0, 0, 0]
        } else if s >= 128 {
            [a[2] >> (s - 128), 0, 0]
        } else if s >= 64 {
            let b = s - 64;
            if b == 0 {
                [a[1], a[2], 0]
            } else {
                [(a[1] >> b) | (a[2] << (64 - b)), a[2] >> b, 0]
            }
        } else if s == 0 {
            a
        } else {
            [
                (a[0] >> s) | (a[1] << (64 - s)),
                (a[1] >> s) | (a[2] << (64 - s)),
                a[2] >> s,
            ]
        }
    }

    let mut out = [0i8; MAX_BITS];
    let mask = (1u64 << width) - 1;
    let half = 1i64 << (width - 1);
    let full = 1i64 << width;
    let mut pos = 0usize;
    let mut top = 0usize;
    while (k[0] | k[1] | k[2]) != 0 {
        let tz = if k[0] != 0 {
            k[0].trailing_zeros() as usize
        } else if k[1] != 0 {
            64 + k[1].trailing_zeros() as usize
        } else {
            128 + k[2].trailing_zeros() as usize
        };
        pos += tz;
        k = shr_u192(k, tz);
        let rem = (k[0] & mask) as i64;
        let d = if rem >= half { rem - full } else { rem };
        out[pos] = d as i8;
        top = pos + 1;
        if d > 0 {
            let (r0, b0) = k[0].overflowing_sub(d as u64);
            let (r1, b1) = k[1].overflowing_sub(b0 as u64);
            let r2 = k[2].wrapping_sub(b1 as u64);
            k = [r0, r1, r2];
        } else {
            let (r0, c0) = k[0].overflowing_add((-d) as u64);
            let (r1, c1) = k[1].overflowing_add(c0 as u64);
            let r2 = k[2].wrapping_add(c1 as u64);
            k = [r0, r1, r2];
        }
        k = shr_u192(k, width as usize);
        pos += width as usize;
    }
    (out, top)
}

#[inline]
fn affine_double_with_x2_hint_ref(
    pt: &ShortWeierstrassAffine,
    x2: U256,
    p: &U256,
    a: &U256,
    a_is_zero: bool,
    lambda: U256,
) -> Option<ShortWeierstrassAffine> {
    if pt.infinity || u256_is_zero(pt.y) {
        return Some(ShortWeierstrassAffine::IDENTITY);
    }
    if !u256_lt(lambda, *p) {
        return None;
    }
    let mut num = add_mod(add_mod(x2, x2, *p), x2, *p);
    if !a_is_zero {
        num = add_mod(num, *a, *p);
    }
    let den = add_mod(pt.y, pt.y, *p);
    if mul_mod_ref(lambda, &den, p) != num {
        return None;
    }
    let l2 = sq_mod_ref(lambda, p);
    let x3 = sub_mod(l2, add_mod(pt.x, pt.x, *p), *p);
    let dx = sub_mod(pt.x, x3, *p);
    let y3 = sub_mod(mul_mod_ref(lambda, &dx, p), pt.y, *p);
    Some(ShortWeierstrassAffine::new(x3, y3))
}

#[inline]
fn push_affine_double_ref(
    pt: &ShortWeierstrassAffine,
    p: &U256,
    a: &U256,
    a_is_zero: bool,
    slopes: &mut alloc::vec::Vec<U256>,
) -> ShortWeierstrassAffine {
    let s = affine_double_slope(pt, *p, *a, a_is_zero);
    slopes.push(s);
    affine_double_hint_ref(pt, p, a, a_is_zero, s).unwrap()
}

#[inline]
fn push_affine_add_ref(
    p1: &ShortWeierstrassAffine,
    p2: &ShortWeierstrassAffine,
    p: &U256,
    a: &U256,
    a_is_zero: bool,
    slopes: &mut alloc::vec::Vec<U256>,
) -> ShortWeierstrassAffine {
    if p1.infinity {
        return *p2;
    }
    if p2.infinity {
        return *p1;
    }
    if p1.x == p2.x {
        if p1.y == p2.y {
            push_affine_double_ref(p1, p, a, a_is_zero, slopes)
        } else {
            ShortWeierstrassAffine::IDENTITY
        }
    } else {
        let s = affine_add_slope(p1, p2, *p);
        slopes.push(s);
        affine_add_hint_ref(p1, p2, p, a, a_is_zero, &mut || s).unwrap()
    }
}

#[inline]
fn push_affine_dbl_add_ref(
    p1: &ShortWeierstrassAffine,
    p2: &ShortWeierstrassAffine,
    p: &U256,
    a: &U256,
    a_is_zero: bool,
    slopes: &mut alloc::vec::Vec<U256>,
) -> ShortWeierstrassAffine {
    if p1.infinity {
        return *p2;
    }
    if p2.infinity {
        return push_affine_double_ref(p1, p, a, a_is_zero, slopes);
    }
    if p1.x == p2.x {
        if p1.y == p2.y {
            let dbl = push_affine_double_ref(p1, p, a, a_is_zero, slopes);
            return push_affine_add_ref(&dbl, p1, p, a, a_is_zero, slopes);
        } else {
            return *p1;
        }
    }
    let lam1 = affine_add_slope(p1, p2, *p);
    slopes.push(lam1);
    let x3 = sub_mod(sub_mod(sq_mod_ref(lam1, p), p1.x, *p), p2.x, *p);
    if x3 == p1.x {
        return if u256_is_zero(p1.y) {
            *p2
        } else {
            ShortWeierstrassAffine::IDENTITY
        };
    }
    let dx13 = sub_mod(p1.x, x3, *p);
    let two_y1 = add_mod(p1.y, p1.y, *p);
    let inv_dx13 = gcd_inv_u256(dx13, *p).unwrap_or(U256_ZERO);
    let lam2 = sub_mod(mul_mod_ref(two_y1, &inv_dx13, p), lam1, *p);
    slopes.push(lam2);
    let mut it = [lam1, lam2].into_iter();
    affine_dbl_add_hint_ref(p1, p2, p, a, a_is_zero, &mut || it.next().unwrap()).unwrap()
}

#[inline]
fn is_on_curve_x2_ref(
    pt: &ShortWeierstrassAffine,
    p: &U256,
    a: &U256,
    b: &U256,
    a_is_zero: bool,
) -> Option<U256> {
    if pt.infinity || !u256_lt(pt.x, *p) || !u256_lt(pt.y, *p) {
        return None;
    }
    let y2 = sq_mod_ref(pt.y, p);
    let x2 = sq_mod_ref(pt.x, p);
    let x3 = mul_mod_ref(x2, &pt.x, p);
    let rhs = if a_is_zero {
        add_mod(x3, *b, *p)
    } else {
        add_mod(add_mod(x3, mul_mod_ref(pt.x, a, p), *p), *b, *p)
    };
    if y2 == rhs {
        Some(x2)
    } else {
        None
    }
}

/// Deterministic fast 4-bit windowed Shamir MSM in Jacobian coordinates (`u1*G + u2*Q`).
#[allow(clippy::too_many_arguments)]
fn msm2_window4_jac(
    g: &ShortWeierstrassAffine,
    q: &ShortWeierstrassAffine,
    u1: U256,
    u2: U256,
    p: U256,
    a: U256,
    a_is_zero: bool,
    a_is_m3: bool,
) -> ShortWeierstrassJacobian {
    let mut tg_j = [ShortWeierstrassJacobian::IDENTITY; 15];
    let mut tq_j = [ShortWeierstrassJacobian::IDENTITY; 15];
    tg_j[0] = g.to_jacobian();
    tq_j[0] = q.to_jacobian();
    for i in 1..15 {
        tg_j[i] = tg_j[i - 1].add_mixed(g, p, a, a_is_zero, a_is_m3);
        tq_j[i] = tq_j[i - 1].add_mixed(q, p, a, a_is_zero, a_is_m3);
    }
    let mut zs = [U256_ONE; 30];
    for i in 0..15 {
        if !tg_j[i].is_identity() {
            zs[i] = tg_j[i].z;
        }
        if !tq_j[i].is_identity() {
            zs[15 + i] = tq_j[i].z;
        }
    }
    let invs = batch_inv_mod_prime(&zs, p).unwrap();
    let mut tg = [ShortWeierstrassAffine::IDENTITY; 16];
    let mut tq = [ShortWeierstrassAffine::IDENTITY; 16];
    for i in 0..15 {
        if !tg_j[i].is_identity() {
            let zi2 = sq_mod(invs[i], p);
            let zi3 = mul_mod(zi2, invs[i], p);
            tg[i + 1] = ShortWeierstrassAffine::new(
                mul_mod(tg_j[i].x, zi2, p),
                mul_mod(tg_j[i].y, zi3, p),
            );
        }
        if !tq_j[i].is_identity() {
            let zi2 = sq_mod(invs[15 + i], p);
            let zi3 = mul_mod(zi2, invs[15 + i], p);
            tq[i + 1] = ShortWeierstrassAffine::new(
                mul_mod(tq_j[i].x, zi2, p),
                mul_mod(tq_j[i].y, zi3, p),
            );
        }
    }
    let mut acc = ShortWeierstrassJacobian::IDENTITY;
    for w in (0..64).rev() {
        if !acc.is_identity() {
            for _ in 0..4 {
                acc = if a_is_zero {
                    acc.double_a0(p)
                } else if a_is_m3 {
                    acc.double_am3(p)
                } else {
                    acc.double(p, a)
                };
            }
        }
        let d1 = ((u1[w >> 4] >> ((w & 15) * 4)) & 0xf) as usize;
        let d2 = ((u2[w >> 4] >> ((w & 15) * 4)) & 0xf) as usize;
        if d1 != 0 {
            acc = acc.add_mixed(&tg[d1], p, a, a_is_zero, a_is_m3);
        }
        if d2 != 0 {
            acc = acc.add_mixed(&tq[d2], p, a, a_is_zero, a_is_m3);
        }
    }
    acc
}

#[allow(clippy::too_many_arguments)]
fn ecdsa_verify_short_weierstrass(
    p: U256,
    n: U256,
    a: U256,
    b: U256,
    a_is_zero: bool,
    a_is_m3: bool,
    g: ShortWeierstrassAffine,
    msg_hash: &[u8; 32],
    r_bytes: &[u8; 32],
    s_bytes: &[u8; 32],
    pubkey: &ShortWeierstrassAffine,
) -> bool {
    if pubkey.infinity || !pubkey.is_on_curve(p, a, b) {
        return false;
    }
    let r = from_be_bytes(r_bytes);
    let s = from_be_bytes(s_bytes);
    if u256_is_zero(r) || !u256_lt(r, n) || u256_is_zero(s) || !u256_lt(s, n) {
        return false;
    }
    let z = reduce_mod(from_be_bytes(msg_hash), n);
    let w = match inv_mod_prime(s, n) {
        Some(w) => w,
        None => return false,
    };
    let u1 = mul_mod(z, w, n);
    let u2 = mul_mod(r, w, n);
    let pt = msm2_window4_jac(&g, pubkey, u1, u2, p, a, a_is_zero, a_is_m3);
    ecdsa_check_x_jac(&pt, r, p, n)
}

// ============================================================================
// secp256k1 (Bitcoin / Ethereum)
// ============================================================================

pub mod secp256k1 {
    use super::*;

    /// Field prime `p = 2^256 - 2^32 - 977`.
    pub const P: U256 = [
        0xFFFF_FFFE_FFFF_FC2F,
        0xFFFF_FFFF_FFFF_FFFF,
        0xFFFF_FFFF_FFFF_FFFF,
        0xFFFF_FFFF_FFFF_FFFF,
    ];
    /// Group order `n`.
    pub const N: U256 = [
        0xBFD2_5E8C_D036_4141,
        0xBAAE_DCE6_AF48_A03B,
        0xFFFF_FFFF_FFFF_FFFE,
        0xFFFF_FFFF_FFFF_FFFF,
    ];
    pub const A: U256 = U256_ZERO;
    pub const B: U256 = [7, 0, 0, 0];
    pub const GX: U256 = [
        0x59F2_815B_16F8_1798,
        0x029B_FCDB_2DCE_28D9,
        0x55A0_6295_CE87_0B07,
        0x79BE_667E_F9DC_BBAC,
    ];
    pub const GY: U256 = [
        0x9C47_D08F_FB10_D4B8,
        0xFD17_B448_A685_5419,
        0x5DA4_FBFC_0E11_08A8,
        0x483A_DA77_26A3_C465,
    ];

    pub type AffinePoint = ShortWeierstrassAffine;
    pub type ProjectivePoint = ShortWeierstrassJacobian;

    #[inline]
    pub const fn generator() -> AffinePoint {
        AffinePoint::new(GX, GY)
    }

    #[inline]
    pub fn is_on_curve(pt: &AffinePoint) -> bool {
        pt.is_on_curve(P, A, B)
    }

    #[inline]
    pub fn scalar_mul(pt: &AffinePoint, k: U256) -> AffinePoint {
        pt.to_jacobian().scalar_mul(k, P, A).to_affine(P)
    }

    /// GLV endomorphism constants for `secp256k1`: `phi(x, y) = (BETA * x mod p, y) == LAMBDA * (x, y)`.
    pub const GLV_BETA: U256 = [
        0xC1396C28719501EE,
        0x9CF0497512F58995,
        0x6E64479EAC3434E9,
        0x7AE96A2B657C0710,
    ];
    pub const GLV_LAMBDA: U256 = [
        0xDF02967C1B23BD72,
        0x122E22EA20816678,
        0xA5261C028812645A,
        0x5363AD4CC05C30E0,
    ];
    const GLV_A1: U256 = [0xE86C90E49284EB15, 0x3086D221A7D46BCD, 0, 0];
    const GLV_ABS_B1: U256 = [0x6F547FA90ABFE4C3, 0xE4437ED6010E8828, 0, 0];
    const GLV_A2: U256 = [0x57C1108D9D44CFD8, 0x14CA50F7A8E2F3F6, 1, 0];
    const GLV_B2: U256 = [0xE86C90E49284EB15, 0x3086D221A7D46BCD, 0, 0];
    const GLV_G1: U256 = [
        0xE893209A45DBB031,
        0x3DAA8A1471E8CA7F,
        0xE86C90E49284EB15,
        0x3086D221A7D46BCD,
    ];
    const GLV_G2: U256 = [
        0x1571B4AE8AC47F71,
        0x221208AC9DF506C6,
        0x6F547FA90ABFE4C4,
        0xE4437ED6010E8828,
    ];

    #[inline]
    fn u512_add(a: [u64; 8], b: [u64; 8]) -> [u64; 8] {
        let mut out = [0u64; 8];
        let mut carry = 0u128;
        for i in 0..8 {
            let s = (a[i] as u128) + (b[i] as u128) + carry;
            out[i] = s as u64;
            carry = s >> 64;
        }
        out
    }

    #[inline]
    fn u512_ge(a: [u64; 8], b: [u64; 8]) -> bool {
        for i in (0..8).rev() {
            if a[i] != b[i] {
                return a[i] > b[i];
            }
        }
        true
    }

    #[inline]
    fn u512_sub(a: [u64; 8], b: [u64; 8]) -> [u64; 8] {
        let mut out = [0u64; 8];
        let mut borrow = 0u128;
        for i in 0..8 {
            let lhs = a[i] as u128;
            let rhs = (b[i] as u128) + borrow;
            if lhs >= rhs {
                out[i] = (lhs - rhs) as u64;
                borrow = 0;
            } else {
                out[i] = ((1u128 << 64) + lhs - rhs) as u64;
                borrow = 1;
            }
        }
        out
    }

    /// Decompose `k < n` into `(neg1, k1, neg2, k2)` with `k1, k2 < 2^129` such that
    /// `(signed(neg1, k1) + signed(neg2, k2) * GLV_LAMBDA) mod n == k`.
    /// Strictly verified in-guest with 1 `SYS_UINT256_MODMUL` call!
    pub fn glv_split(k: U256) -> (bool, U256, bool, U256) {
        let p1 = u256_mul_wide(k, GLV_G1);
        let p2 = u256_mul_wide(k, GLV_G2);
        let c1: U256 = [p1[6], p1[7], 0, 0];
        let c2: U256 = [p2[6], p2[7], 0, 0];

        let k_w: [u64; 8] = [k[0], k[1], k[2], k[3], 0, 0, 0, 0];
        let c1a1 = u256_mul_wide(c1, GLV_A1);
        let c2a2 = u256_mul_wide(c2, GLV_A2);
        let sub_k1 = u512_add(c1a1, c2a2);
        let (neg1, k1_w) = if u512_ge(k_w, sub_k1) {
            (false, u512_sub(k_w, sub_k1))
        } else {
            (true, u512_sub(sub_k1, k_w))
        };
        let k1 = [k1_w[0], k1_w[1], k1_w[2], k1_w[3]];

        let c1b1 = u256_mul_wide(c1, GLV_ABS_B1);
        let c2b2 = u256_mul_wide(c2, GLV_B2);
        let (neg2, k2_w) = if u512_ge(c1b1, c2b2) {
            (false, u512_sub(c1b1, c2b2))
        } else {
            (true, u512_sub(c2b2, c1b1))
        };
        let k2 = [k2_w[0], k2_w[1], k2_w[2], k2_w[3]];

        assert!(k1[3] == 0 && (k1[2] >> 2) == 0, "glv_split: k1 exceeds 130 bits");
        assert!(k2[3] == 0 && (k2[2] >> 2) == 0, "glv_split: k2 exceeds 130 bits");
        let sk1 = if neg1 { neg_mod(k1, N) } else { k1 };
        let sk2 = if neg2 { neg_mod(k2, N) } else { k2 };
        assert_eq!(add_mod(sk1, mul_mod(sk2, GLV_LAMBDA, N), N), k);
        (neg1, k1, neg2, k2)
    }

    /// Pure-RV64IM Solinas multiplication modulo `P = 2^256 - 0x1_0000_03D1` (0 precompile calls).
    #[inline]
    pub fn mul_mod_k256_p_cpu(a: U256, b: U256) -> U256 {
        const C_P: u128 = 0x1_0000_03D1;
        let prod = u256_mul_wide(a, b);
        let mut r = [0u64; 4];
        let mut carry = 0u128;
        for i in 0..4 {
            let v = (prod[i] as u128) + (prod[4 + i] as u128) * C_P + carry;
            r[i] = v as u64;
            carry = v >> 64;
        }
        let mut c2 = carry * C_P;
        let v0 = (r[0] as u128) + (c2 as u64 as u128);
        r[0] = v0 as u64;
        c2 = (c2 >> 64) + (v0 >> 64);
        for item in r.iter_mut().skip(1) {
            let vi = (*item as u128) + c2;
            *item = vi as u64;
            c2 = vi >> 64;
        }
        if c2 != 0 {
            let (r2, _) = u256_add_carry(r, [0x1_0000_03D1, 0, 0, 0]);
            r = r2;
        }
        if !u256_lt(r, P) {
            let (r2, _) = u256_sub_borrow(r, P);
            r = r2;
        }
        r
    }

    /// Pure-RV64IM Crandall/Solinas multiplication modulo `N = 2^256 - C_N` (0 precompile calls).
    #[inline]
    pub fn mul_mod_k256_n_cpu(a: U256, b: U256) -> U256 {
        const C_N: U256 = [0x402D_A173_2FC9_BEBF, 0x4551_2319_50B7_5FC4, 1, 0];
        let prod = u256_mul_wide(a, b);
        let lo1 = [prod[0], prod[1], prod[2], prod[3], 0, 0, 0, 0];
        let hi1 = [prod[4], prod[5], prod[6], prod[7]];
        let p1 = u512_add(lo1, u256_mul_wide(hi1, C_N));
        let lo2 = [p1[0], p1[1], p1[2], p1[3], 0, 0, 0, 0];
        let hi2 = [p1[4], p1[5], p1[6], p1[7]];
        let mut p2 = u512_add(lo2, u256_mul_wide(hi2, C_N));
        while p2[4] != 0 {
            let lo3 = [p2[0], p2[1], p2[2], p2[3], 0, 0, 0, 0];
            let hi3 = [p2[4], 0, 0, 0];
            p2 = u512_add(lo3, u256_mul_wide(hi3, C_N));
        }
        let mut r = [p2[0], p2[1], p2[2], p2[3]];
        if !u256_lt(r, N) {
            let (r2, _) = u256_sub_borrow(r, N);
            r = r2;
        }
        r
    }

    #[inline]
    pub fn glv_phi(pt: &AffinePoint) -> AffinePoint {
        if pt.infinity {
            *pt
        } else {
            AffinePoint::new(mul_mod_ref(pt.x, &GLV_BETA_REF, &P_REF), pt.y)
        }
    }

    static P_REF: U256 = P;
    static N_REF: U256 = N;
    static A_REF: U256 = A;
    static B_REF: U256 = B;
    static GLV_BETA_REF: U256 = GLV_BETA;
    static GLV_LAMBDA_REF: U256 = GLV_LAMBDA;

    /// Precomputed odd multiples `[1*G, 3*G, ..., 31*G]` (`w = 6` wNAF).
    pub static TG_ODD_K256: [AffinePoint; 16] = [
        ShortWeierstrassAffine::new([0x59F2815B16F81798, 0x029BFCDB2DCE28D9, 0x55A06295CE870B07, 0x79BE667EF9DCBBAC], [0x9C47D08FFB10D4B8, 0xFD17B448A6855419, 0x5DA4FBFC0E1108A8, 0x483ADA7726A3C465]),
        ShortWeierstrassAffine::new([0x8601F113BCE036F9, 0xB531C845836F99B0, 0x49344F85F89D5229, 0xF9308A019258C310], [0x6CB9FD7584B8E672, 0x6500A99934C2231B, 0x0FE337E62A37F356, 0x388F7B0F632DE814]),
        ShortWeierstrassAffine::new([0xCBA8D569B240EFE4, 0xE88B84BDDC619AB7, 0x55B4A7250A5C5128, 0x2F8BDE4D1A072093], [0xDCA87D3AA6AC62D6, 0xF788271BAB0D6840, 0xD4DBA9DDA6C9C426, 0xD8AC222636E5E3D6]),
        ShortWeierstrassAffine::new([0xE92BDDEDCAC4F9BC, 0x3D419B7E0330E39C, 0xA398F365F2EA7A0E, 0x5CBDF0646E5DB4EA], [0xA5082628087264DA, 0xA813D0B813FDE7B5, 0xA3178D6D861A54DB, 0x6AEBCA40BA255960]),
        ShortWeierstrassAffine::new([0xC35F110DFC27CCBE, 0xE09796974C57E714, 0x09AD178A9F559ABD, 0xACD484E2F0C7F653], [0x05CC262AC64F9C37, 0xADD888A4375F8E0F, 0x64380971763B61E9, 0xCC338921B0A7D9FD]),
        ShortWeierstrassAffine::new([0xBBEC17895DA008CB, 0x5649980BE5C17891, 0x5EF4246B70C65AAC, 0x774AE7F858A9411E], [0x301D74C9C953C61B, 0x372DB1E2DFF9D6A8, 0x0243DD56D7B7B365, 0xD984A032EB6B5E19]),
        ShortWeierstrassAffine::new([0xDEEDDF8F19405AA8, 0xB075FBC6610E58CD, 0xC7D1D205C3748651, 0xF28773C2D975288B], [0x29B5CB52DB03ED81, 0x3A1A06DA521FA91F, 0x758212EB65CDAF47, 0x0AB0902E8D880A89]),
        ShortWeierstrassAffine::new([0x44ADBCF8E27E080E, 0x31E5946F3C85F79E, 0x5A465AE3095FF411, 0xD7924D4F7D43EA96], [0xC504DC9FF6A26B58, 0xEA40AF2BD896D3A5, 0x83842EC228CC6DEF, 0x581E2872A86C72A6]),
        ShortWeierstrassAffine::new([0x66E4FAA04A2D4A34, 0xEB9898AE79B97687, 0xA420FEE807EACF21, 0xDEFDEA4CDB677750], [0xCFB199F69E56EB77, 0xCED1F4A04A95C0F6, 0xE997B0EAD2A93DAE, 0x4211AB0694635168]),
        ShortWeierstrassAffine::new([0x7475656138385B6C, 0xF06ACFEBD7E86D27, 0x93EF5CFF444F4979, 0x2B4EA0A797A443D2], [0xB570C854E5C09B7A, 0x1A01F60C50269763, 0xB343083B5A1C8613, 0x85E89BC037945D93]),
        ShortWeierstrassAffine::new([0x81340AEF25BE59D5, 0x1D9AD40271F81071, 0x4F93FA332CE33330, 0x352BBF4A4CDD1256], [0x67BD3D8BCF81998C, 0x4A1B3B2E71B1039C, 0xD59C18259DDA3E1F, 0x321EB4075348F534]),
        ShortWeierstrassAffine::new([0xDC9CDADD4ECACC3F, 0xE42AB8DFEFF5FF29, 0x0230010559879124, 0x2FA2104D6B38D11B], [0x423BA76B532B7D67, 0x181D70ECFC882648, 0xB64569335BD5DD80, 0x02DE1068295DD865]),
        ShortWeierstrassAffine::new([0x69CA0CD7F5453714, 0x263C3D84E09572E2, 0xAB21A9B066EDDA83, 0x9248279B09B4D68D], [0xE54A32CE97CB3402, 0x3FC0DE2A887912FF, 0x5D1AA71BDEA2B1FF, 0x73016F7BF234AADE]),
        ShortWeierstrassAffine::new([0x7E996D443DEE8729, 0x2F570E144BF615C0, 0x8E70132FB0BEB752, 0xDAED4F2BE3A8BF27], [0xAB40E52290BE1C55, 0x3F83C230F3AFA726, 0xD4A1ACA87EF8D700, 0xA69DCE4A7D6C98E8]),
        ShortWeierstrassAffine::new([0xE6A3B5E87D22E7DB, 0x11ECD9E9FDF281B0, 0x8ACF28D7CBB19F90, 0xC44D12C7065D812E], [0xA039063F0E0E6482, 0x0E106E861EDF61C5, 0x76C45926C982FDAC, 0x2119A460CE326CDC]),
        ShortWeierstrassAffine::new([0xB61C65CBD269E6B4, 0x152B695336C28063, 0xC89A20CFDED60853, 0x6A245BF6DC698504], [0xFD5E6348100D8A82, 0x8B33BA48D0423B6E, 0x8B3F5126F16A24AD, 0xE022CF42C2BD4A70]),
    ];

    /// Precomputed odd multiples `[1*phi(G), 3*phi(G), ..., 31*phi(G)]` (`w = 6` wNAF).
    pub static TG_PHI_ODD_K256: [AffinePoint; 16] = [
        ShortWeierstrassAffine::new([0xA7BBA04400B88FCB, 0x872844067F15E98D, 0xAB0102B696902325, 0xBCACE2E99DA01887], [0x9C47D08FFB10D4B8, 0xFD17B448A6855419, 0x5DA4FBFC0E1108A8, 0x483ADA7726A3C465]),
        ShortWeierstrassAffine::new([0xF7F0728C77206B2F, 0x8AF1E022C6DC8E1C, 0x8DCD8DCF2A28FA2F, 0xDF6EDF03731F9B4B], [0x6CB9FD7584B8E672, 0x6500A99934C2231B, 0x0FE337E62A37F356, 0x388F7B0F632DE814]),
        ShortWeierstrassAffine::new([0x138C694695A83668, 0xA045693EE0D097CC, 0xF79F54FBCCB94671, 0x337B52E3ACDA49DF], [0xDCA87D3AA6AC62D6, 0xF788271BAB0D6840, 0xD4DBA9DDA6C9C426, 0xD8AC222636E5E3D6]),
        ShortWeierstrassAffine::new([0x3BC4686E4E53BC94, 0x0D3B20E20FAF7AAA, 0xA4FEC4D1C095C06E, 0x13F26E754BEA0B77], [0xA5082628087264DA, 0xA813D0B813FDE7B5, 0xA3178D6D861A54DB, 0x6AEBCA40BA255960]),
        ShortWeierstrassAffine::new([0x20CD912E65953A52, 0xB565CDF5EF6D44E1, 0x7B6558AFEC58AB20, 0x87B404037E44E819], [0x05CC262AC64F9C37, 0xADD888A4375F8E0F, 0x64380971763B61E9, 0xCC338921B0A7D9FD]),
        ShortWeierstrassAffine::new([0xC5FF4334BB209CE7, 0x79859BB70B5FF620, 0x8D897C41BEBF1A26, 0x51F4D3D1171DAC1D], [0x301D74C9C953C61B, 0x372DB1E2DFF9D6A8, 0x0243DD56D7B7B365, 0xD984A032EB6B5E19]),
        ShortWeierstrassAffine::new([0x60AAEE6A475FB678, 0x32907ED74A3D0562, 0x07046C4578FC783B, 0xF14D58374BB890A2], [0x29B5CB52DB03ED81, 0x3A1A06DA521FA91F, 0x758212EB65CDAF47, 0x0AB0902E8D880A89]),
        ShortWeierstrassAffine::new([0x3AC0A40C71B1B3B4, 0x05CC3BC9C1C0A639, 0x0E1B4825512B6948, 0x805F1105F5F9454A], [0xC504DC9FF6A26B58, 0xEA40AF2BD896D3A5, 0x83842EC228CC6DEF, 0x581E2872A86C72A6]),
        ShortWeierstrassAffine::new([0xC640B26AF6433CC9, 0x5CD58547A6754102, 0xDD08754CC8986867, 0xC2E95843A1F110E2], [0xCFB199F69E56EB77, 0xCED1F4A04A95C0F6, 0xE997B0EAD2A93DAE, 0x4211AB0694635168]),
        ShortWeierstrassAffine::new([0x5D2EB9142ED76769, 0x57BAFB25D78EEB1C, 0x3272082DBFC45CC5, 0x54F51A8F5A6BB0F6], [0xB570C854E5C09B7A, 0x1A01F60C50269763, 0xB343083B5A1C8613, 0x85E89BC037945D93]),
        ShortWeierstrassAffine::new([0x2FDEAAB069CBBC35, 0x592BC884809F2969, 0xA63D667A0A204325, 0x680EB70F9B7E452E], [0x67BD3D8BCF81998C, 0x4A1B3B2E71B1039C, 0xD59C18259DDA3E1F, 0x321EB4075348F534]),
        ShortWeierstrassAffine::new([0xB6704DCE788930FC, 0x47C5360F34A09B26, 0xCFE162A03AED4DA4, 0xBAE0440B1659BC6E], [0x423BA76B532B7D67, 0x181D70ECFC882648, 0xB64569335BD5DD80, 0x02DE1068295DD865]),
        ShortWeierstrassAffine::new([0x8D758E87EF3195BE, 0xE15B71F68400AA85, 0x1F7497E0301D395F, 0xF7554ECE5468C831], [0xE54A32CE97CB3402, 0x3FC0DE2A887912FF, 0x5D1AA71BDEA2B1FF, 0x73016F7BF234AADE]),
        ShortWeierstrassAffine::new([0x837A2DFEF61B7229, 0x546322C61318A794, 0x1D6D435F1AC76911, 0x8CA980CFE497BE98], [0xAB40E52290BE1C55, 0x3F83C230F3AFA726, 0xD4A1ACA87EF8D700, 0xA69DCE4A7D6C98E8]),
        ShortWeierstrassAffine::new([0xC5C56571D53BA020, 0x1B9C0525119BD70C, 0x188C807E0658F9EB, 0xE48590B373B31775], [0xA039063F0E0E6482, 0x0E106E861EDF61C5, 0x76C45926C982FDAC, 0x2119A460CE326CDC]),
        ShortWeierstrassAffine::new([0x8F8022A6AFAC1B9B, 0x20BA50015945EB46, 0xE84D275183B19A3A, 0xE6034C74DAE527C2], [0xFD5E6348100D8A82, 0x8B33BA48D0423B6E, 0x8B3F5126F16A24AD, 0xE022CF42C2BD4A70]),
    ];

    /// Precomputed `ja * G + jb * phi(G)` indexed by `ja | (jb << 2)`.
    pub static TG_PP: [AffinePoint; 16] = [
        ShortWeierstrassAffine::IDENTITY,
        ShortWeierstrassAffine::new([0x59F2815B16F81798, 0x029BFCDB2DCE28D9, 0x55A06295CE870B07, 0x79BE667EF9DCBBAC], [0x9C47D08FFB10D4B8, 0xFD17B448A6855419, 0x5DA4FBFC0E1108A8, 0x483ADA7726A3C465]),
        ShortWeierstrassAffine::new([0xABAC09B95C709EE5, 0x5C778E4B8CEF3CA7, 0x3045406E95C07CD8, 0xC6047F9441ED7D6D], [0x236431A950CFE52A, 0xF7F632653266D0E1, 0xA3C58419466CEAEE, 0x1AE168FEA63DC339]),
        ShortWeierstrassAffine::new([0x8601F113BCE036F9, 0xB531C845836F99B0, 0x49344F85F89D5229, 0xF9308A019258C310], [0x6CB9FD7584B8E672, 0x6500A99934C2231B, 0x0FE337E62A37F356, 0x388F7B0F632DE814]),
        ShortWeierstrassAffine::new([0xA7BBA04400B88FCB, 0x872844067F15E98D, 0xAB0102B696902325, 0xBCACE2E99DA01887], [0x9C47D08FFB10D4B8, 0xFD17B448A6855419, 0x5DA4FBFC0E1108A8, 0x483ADA7726A3C465]),
        ShortWeierstrassAffine::new([0xFE51DE5EE84F50FB, 0x763BBF1E531BED98, 0xFF5E9AB39AE8D1D3, 0xC994B69768832BCB], [0x63B82F6F04EF2777, 0x02E84BB7597AABE6, 0xA25B0403F1EEF757, 0xB7C52588D95C3B9A]),
        ShortWeierstrassAffine::new([0x8A8024C287137285, 0x4A06AE626D1AA9D4, 0xB477BC17FB29266D, 0xFEDACD78D93F2B0C], [0xAF8CF042FC8F98DD, 0xA2BE64E49DACF635, 0x8816BFC96D426A90, 0x21789AC4E8872C80]),
        ShortWeierstrassAffine::new([0x995B3FBF9F3FECBE, 0x690D9B68150AC9E1, 0x3551EC02B3C13DDC, 0x78FEDDE5567BBCBB], [0xEA1C991FC3C3BB79, 0xFD8A27E6D4344266, 0x630C8FE12AD7EB13, 0x1969EA1F85D00C62]),
        ShortWeierstrassAffine::new([0x3E995B6ED89250E1, 0xD2FAD8CCE43837EF, 0x4135EE7D59F87B33, 0xC360A6D0B34CE6DF], [0x236431A950CFE52A, 0xF7F632653266D0E1, 0xA3C58419466CEAEE, 0x1AE168FEA63DC339]),
        ShortWeierstrassAffine::new([0x8B112D8D3791FE29, 0xD0F8017B39773438, 0xAC5D3940E1B11F25, 0x6D605C2BD9FC9D34], [0x50730FBC03706352, 0x5D419B1B625309CA, 0x77E9403692BD956F, 0xDE87653B1778D37F]),
        ShortWeierstrassAffine::new([0x15BA9AD5CAFD0898, 0xD08D98E78ED88B69, 0x8E84D114104707F3, 0x769AD99B0AC59BB3], [0xDC9BCE55AF301705, 0x0809CD9ACD992F1E, 0x5C3A7BE6B9931511, 0xE51E970159C23CC6]),
        ShortWeierstrassAffine::new([0x3E51B2CD75919A7E, 0xF461DDA51B58F67F, 0xE438C54E4FC8AEE0, 0x06F9D996F44D56B0], [0x68B1F230D773C0A5, 0x2D5B2558F101B4EA, 0xD10F126A37B3520C, 0x1D0D4E9164E48C91]),
        ShortWeierstrassAffine::new([0xF7F0728C77206B2F, 0x8AF1E022C6DC8E1C, 0x8DCD8DCF2A28FA2F, 0xDF6EDF03731F9B4B], [0x6CB9FD7584B8E672, 0x6500A99934C2231B, 0x0FE337E62A37F356, 0x388F7B0F632DE814]),
        ShortWeierstrassAffine::new([0x414D43261CA09516, 0xABEEFBC9A84A23CB, 0x804FE8071E5B4BE9, 0xD7CB5CA1B5AA8614], [0x974E0DCE288C3B8A, 0xD2A4DAA70EFE4B15, 0x2EF0ED95C84CADF3, 0xE2F2B16E9B1B736E]),
        ShortWeierstrassAffine::new([0xBD6770FFB13BAED8, 0x3D65EFA5F4EE93AC, 0xB4EB62B31CB96E90, 0xD6D62D8AA24A20C0], [0x15E366DF3C3C40B6, 0x0275D8192BCBBD99, 0x9CF3701ED52814EC, 0xE69615E07A2FF39D]),
        ShortWeierstrassAffine::new([0x820D9C5DCBFF5636, 0xBFDC5797B5B3D832, 0x28FE22AADD39B3A6, 0x276096FAFA87A1A4], [0x934602897B4715BD, 0x9AFF5666CB3DDCE4, 0xF01CC819D5C80CA9, 0xC77084F09CD217EB]),
    ];

    /// Precomputed `ja * G - jb * phi(G)` indexed by `ja | (jb << 2)`.
    pub static TG_PM: [AffinePoint; 16] = [
        ShortWeierstrassAffine::IDENTITY,
        ShortWeierstrassAffine::new([0x59F2815B16F81798, 0x029BFCDB2DCE28D9, 0x55A06295CE870B07, 0x79BE667EF9DCBBAC], [0x9C47D08FFB10D4B8, 0xFD17B448A6855419, 0x5DA4FBFC0E1108A8, 0x483ADA7726A3C465]),
        ShortWeierstrassAffine::new([0xABAC09B95C709EE5, 0x5C778E4B8CEF3CA7, 0x3045406E95C07CD8, 0xC6047F9441ED7D6D], [0x236431A950CFE52A, 0xF7F632653266D0E1, 0xA3C58419466CEAEE, 0x1AE168FEA63DC339]),
        ShortWeierstrassAffine::new([0x8601F113BCE036F9, 0xB531C845836F99B0, 0x49344F85F89D5229, 0xF9308A019258C310], [0x6CB9FD7584B8E672, 0x6500A99934C2231B, 0x0FE337E62A37F356, 0x388F7B0F632DE814]),
        ShortWeierstrassAffine::new([0xA7BBA04400B88FCB, 0x872844067F15E98D, 0xAB0102B696902325, 0xBCACE2E99DA01887], [0x63B82F6F04EF2777, 0x02E84BB7597AABE6, 0xA25B0403F1EEF757, 0xB7C52588D95C3B9A]),
        ShortWeierstrassAffine::new([0xEA6EADAE415A87B0, 0xE5015022596E21F2, 0x9F2B0AA72325BA6C, 0x93C4D65B4CC437BE], [0x50730FBC03706352, 0x5D419B1B625309CA, 0x77E9403692BD956F, 0xDE87653B1778D37F]),
        ShortWeierstrassAffine::new([0x80610A0B6DCDCC9B, 0x5FAF26913C5CE5B5, 0x9B7752AA91DC0535, 0x213AC9C75608233A], [0x974E0DCE288C3B8A, 0xD2A4DAA70EFE4B15, 0x2EF0ED95C84CADF3, 0xE2F2B16E9B1B736E]),
        ShortWeierstrassAffine::new([0x9E3670DC2CF2C805, 0x5B77577E4BD86C2A, 0x5086A40304D1E675, 0xFC993A189DCD710A], [0x499BB55E113191C8, 0x17CEF4A0680D5D91, 0x8771A8029CB16D97, 0x88E05E85027F504D]),
        ShortWeierstrassAffine::new([0x3E995B6ED89250E1, 0xD2FAD8CCE43837EF, 0x4135EE7D59F87B33, 0xC360A6D0B34CE6DF], [0xDC9BCE55AF301705, 0x0809CD9ACD992F1E, 0x5C3A7BE6B9931511, 0xE51E970159C23CC6]),
        ShortWeierstrassAffine::new([0xA93D4F3EAF845CC8, 0x598C74F1F606A271, 0x15C2B14A2F855393, 0xB02AF490073A2284], [0x15E366DF3C3C40B6, 0x0275D8192BCBBD99, 0x9CF3701ED52814EC, 0xE69615E07A2FF39D]),
        ShortWeierstrassAffine::new([0x82EE9485B961EBAB, 0xE9E98F77DC659BA6, 0x32FB1ABFCBA65A87, 0xFF5B9193A20BEAEE], [0x231D5D157E9BAACF, 0x0EDCC707EFB3B9D3, 0x8442AF05408FA524, 0x94E8308C6E9DD8FA]),
        ShortWeierstrassAffine::new([0xB6FD362FC492F3CD, 0xDE9C7BB5F078901C, 0x5B9CD580C35C3618, 0x475AAF0E4F268C07], [0x0AAE495131B71FCD, 0x8F584303372FFEE6, 0x9786CE9D6B683DDC, 0x0831D9E85B2A3BD0]),
        ShortWeierstrassAffine::new([0xF7F0728C77206B2F, 0x8AF1E022C6DC8E1C, 0x8DCD8DCF2A28FA2F, 0xDF6EDF03731F9B4B], [0x934602897B4715BD, 0x9AFF5666CB3DDCE4, 0xF01CC819D5C80CA9, 0xC77084F09CD217EB]),
        ShortWeierstrassAffine::new([0x54CA421DFA812369, 0x841082FF8B4919A2, 0xFEA9B0238AF992B0, 0xA7DAD633CF238F95], [0xAF0455B0551CEB59, 0xD015FEECE5E7371E, 0x124CBEFAE252347A, 0xC936BE0A2D5B98B7]),
        ShortWeierstrassAffine::new([0xAA25950D93599F45, 0x6F9EB3B99C8AE7A8, 0xD30249FAC9779231, 0x689B7156F0196AFB], [0x984804F9CBDB1692, 0x1069F15892C26440, 0x3D748E215EF0C8BE, 0x416180D407310EB1]),
        ShortWeierstrassAffine::new([0x5DF877F3E440D47F, 0xD8A36770D4D4A0F9, 0x9EBDB1C52E695561, 0x312F46731D933245], [0xE8B52E3A628D01F1, 0xE448D987896A6130, 0xF279CEB6510E7F57, 0x27FFF22A894BB1E5]),
    ];

    #[inline]
    fn encode_signed_112(v: &I512) -> Option<U256> {
        if (v.mag[2] | v.mag[3] | v.mag[4] | v.mag[5] | v.mag[6] | v.mag[7]) != 0
            || (v.mag[1] >> 48) != 0
        {
            return None;
        }
        Some([v.mag[0], v.mag[1], 0, u64::from(v.neg && !v.is_zero())])
    }

    #[inline]
    fn decode_signed_112(raw: U256) -> Option<(bool, U256, U256)> {
        if raw[2] != 0 || raw[3] > 1 || (raw[1] >> 48) != 0 {
            return None;
        }
        let mag = [raw[0], raw[1], 0, 0];
        let neg = raw[3] == 1;
        if neg && u256_is_zero(mag) {
            return None;
        }
        let mod_n = if neg { neg_mod(mag, N) } else { mag };
        Some((neg, mag, mod_n))
    }

    #[inline]
    fn u112_from_mag(m: U256) -> u128 {
        (m[0] as u128) | ((m[1] as u128) << 64)
    }

    #[inline]
    fn eff_k256_bit_cnt(da0: i8, da1: i8, db0: i8, db1: i8, dc0: i8, dc1: i8) -> usize {
        let g_ops = if da0 != 0 && da1 != 0 && da0.unsigned_abs() <= 3 && da1.unsigned_abs() <= 3 {
            1
        } else {
            usize::from(da0 != 0) + usize::from(da1 != 0)
        };
        g_ops
            + usize::from(db0 != 0)
            + usize::from(db1 != 0)
            + usize::from(dc0 != 0)
            + usize::from(dc1 != 0)
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn collect_k256_bit_ops(
        da0: i8,
        na0: bool,
        da1: i8,
        na1: bool,
        db0: i8,
        nb0: bool,
        db1: i8,
        nb1: bool,
        dc0: i8,
        nc0: bool,
        dc1: i8,
        nc1: bool,
    ) -> ([(u8, u8, bool); 6], usize) {
        let mut ops = [(0u8, 0u8, false); 6];
        let mut cnt = 0usize;
        if da0 != 0 && da1 != 0 && da0.unsigned_abs() <= 3 && da1.unsigned_abs() <= 3 {
            let ja = da0.unsigned_abs();
            let jb = da1.unsigned_abs();
            let sa0 = (da0 < 0) ^ na0;
            let sa1 = (da1 < 0) ^ na1;
            let idx = ja | (jb << 2);
            let sid = if sa0 == sa1 { 6 } else { 7 };
            ops[cnt] = (sid, idx, sa0);
            cnt += 1;
            let mut push_d = |sid: u8, d: i8, sgn: bool| {
                if d != 0 {
                    let abs_d = d.unsigned_abs();
                    let idx = if abs_d == 2 { 0x80 } else { abs_d >> 1 };
                    ops[cnt] = (sid, idx, (d < 0) ^ sgn);
                    cnt += 1;
                }
            };
            push_d(2, db0, nb0);
            push_d(3, db1, nb1);
            push_d(4, dc0, nc0);
            push_d(5, dc1, nc1);
        } else {
            let mut push_d = |sid: u8, d: i8, sgn: bool| {
                if d != 0 {
                    let abs_d = d.unsigned_abs();
                    let idx = if abs_d == 2 { 0x80 } else { abs_d >> 1 };
                    ops[cnt] = (sid, idx, (d < 0) ^ sgn);
                    cnt += 1;
                }
            };
            push_d(0, da0, na0);
            push_d(1, da1, na1);
            push_d(2, db0, nb0);
            push_d(3, db1, nb1);
            push_d(4, dc0, nc0);
            push_d(5, dc1, nc1);
        }
        (ops, cnt)
    }

    #[inline]
    fn plan_k256_schedule(
        wa0: &mut [i8; 120],
        wa1: &mut [i8; 120],
        wb0: &mut [i8; 120],
        wb1: &mut [i8; 120],
        wc0: &mut [i8; 120],
        wc1: &mut [i8; 120],
        top: usize,
    ) -> (usize, u8, bool, usize, u8, bool) {
        let mut max_q = 0usize;
        let mut mask_q = 0u8;
        let mut phi_q2 = false;
        let mut max_r = 0usize;
        let mut mask_r = 0u8;
        let mut phi_r2 = false;
        for bit in 0..top {
            if wb0[bit] != 0 {
                let idx = (wb0[bit].unsigned_abs() as usize) >> 1;
                if idx > max_q {
                    max_q = idx;
                }
            }
            if wb1[bit] != 0 {
                let idx = (wb1[bit].unsigned_abs() as usize) >> 1;
                if idx > max_q {
                    max_q = idx;
                }
                mask_q |= 1u8 << idx;
            }
            if wc0[bit] != 0 {
                let idx = (wc0[bit].unsigned_abs() as usize) >> 1;
                if idx > max_r {
                    max_r = idx;
                }
            }
            if wc1[bit] != 0 {
                let idx = (wc1[bit].unsigned_abs() as usize) >> 1;
                if idx > max_r {
                    max_r = idx;
                }
                mask_r |= 1u8 << idx;
            }
        }
        // Slide colliding `±1` down 1 bit:
        // 1) Zero-cost joint `TG_PP`/`TG_PM` merge slide into `bit - 1` (`-3` modmuls!).
        // 2) Empty-slot slide into `bit - 1` (`-2` modmuls!).
        for bit in (1..top.saturating_sub(1)).rev() {
            if eff_k256_bit_cnt(wa0[bit], wa1[bit], wb0[bit], wb1[bit], wc0[bit], wc1[bit]) >= 2 {
                if (wa0[bit] == 1 || wa0[bit] == -1)
                    && (wa1[bit] == 0 || wa1[bit].unsigned_abs() > 3)
                    && wa0[bit - 1] == 0
                    && wa1[bit - 1] != 0
                    && wa1[bit - 1].unsigned_abs() <= 3
                {
                    wa0[bit - 1] = wa0[bit] * 2;
                    wa0[bit] = 0;
                } else if (wa1[bit] == 1 || wa1[bit] == -1)
                    && (wa0[bit] == 0 || wa0[bit].unsigned_abs() > 3)
                    && wa1[bit - 1] == 0
                    && wa0[bit - 1] != 0
                    && wa0[bit - 1].unsigned_abs() <= 3
                {
                    wa1[bit - 1] = wa1[bit] * 2;
                    wa1[bit] = 0;
                }
            }
            let cnt = eff_k256_bit_cnt(wa0[bit], wa1[bit], wb0[bit], wb1[bit], wc0[bit], wc1[bit]);
            if cnt < 2 {
                continue;
            }
            let next_cnt = eff_k256_bit_cnt(
                wa0[bit - 1],
                wa1[bit - 1],
                wb0[bit - 1],
                wb1[bit - 1],
                wc0[bit - 1],
                wc1[bit - 1],
            );
            if next_cnt != 0 {
                continue;
            }
            let g_merged = wa0[bit] != 0
                && wa1[bit] != 0
                && wa0[bit].unsigned_abs() <= 3
                && wa1[bit].unsigned_abs() <= 3;
            if g_merged && wa0[bit].unsigned_abs() == 1 && wa1[bit].unsigned_abs() == 1 {
                wa0[bit - 1] = wa0[bit] * 2;
                wa1[bit - 1] = wa1[bit] * 2;
                wa0[bit] = 0;
                wa1[bit] = 0;
            } else if !g_merged && (wa0[bit] == 1 || wa0[bit] == -1) {
                wa0[bit - 1] = wa0[bit] * 2;
                wa0[bit] = 0;
            } else if !g_merged && (wa1[bit] == 1 || wa1[bit] == -1) {
                wa1[bit - 1] = wa1[bit] * 2;
                wa1[bit] = 0;
            } else if wb0[bit] == 1 || wb0[bit] == -1 {
                wb0[bit - 1] = wb0[bit] * 2;
                wb0[bit] = 0;
            } else if wc0[bit] == 1 || wc0[bit] == -1 {
                wc0[bit - 1] = wc0[bit] * 2;
                wc0[bit] = 0;
            } else if wb1[bit] == 1 || wb1[bit] == -1 {
                wb1[bit - 1] = wb1[bit] * 2;
                wb1[bit] = 0;
                phi_q2 = true;
            } else if wc1[bit] == 1 || wc1[bit] == -1 {
                wc1[bit - 1] = wc1[bit] * 2;
                wc1[bit] = 0;
                phi_r2 = true;
            }
        }
        (max_q, mask_q, phi_q2, max_r, mask_r, phi_r2)
    }

    /// Estimate exact modmul cost of a 6D GLV short vector `[c0, c1, a0, a1, b0, b1]`.
    fn score_k256_vec(v: &[I512; 6], max_allowed_cost: usize) -> Option<usize> {
        let mut enc = [U256_ZERO; 6];
        for i in 0..6 {
            enc[i] = encode_signed_112(&v[i])?;
        }
        let a0_m = [enc[2][0], enc[2][1], 0, 0];
        let a1_m = [enc[3][0], enc[3][1], 0, 0];
        let b0_m = [enc[4][0], enc[4][1], 0, 0];
        let b1_m = [enc[5][0], enc[5][1], 0, 0];
        let c0_m = [enc[0][0], enc[0][1], 0, 0];
        let c1_m = [enc[1][0], enc[1][1], 0, 0];

        let (mut wa0, ta0) = encode_wnaf_u128::<120>(u112_from_mag(a0_m), 6);
        let (mut wa1, ta1) = encode_wnaf_u128::<120>(u112_from_mag(a1_m), 6);
        let (mut wb0, tb0) = encode_wnaf_u128::<120>(u112_from_mag(b0_m), 4);
        let (mut wb1, tb1) = encode_wnaf_u128::<120>(u112_from_mag(b1_m), 4);
        let (mut wc0, tc0) = encode_wnaf_u128::<120>(u112_from_mag(c0_m), 4);
        let (mut wc1, tc1) = encode_wnaf_u128::<120>(u112_from_mag(c1_m), 4);
        let top = ta0.max(ta1).max(tb0).max(tb1).max(tc0).max(tc1);
        if top == 0 || (top.saturating_sub(1) * 4 >= max_allowed_cost) {
            return None;
        }
        let (max_q, mask_q, phi_q2, max_r, mask_r, phi_r2) = plan_k256_schedule(
            &mut wa0, &mut wa1, &mut wb0, &mut wb1, &mut wc0, &mut wc1, top,
        );
        let mut cost = (3 + max_q * 3 + mask_q.count_ones() as usize + usize::from(phi_q2))
            + (3 + max_r * 3 + mask_r.count_ones() as usize + usize::from(phi_r2));
        let mut started = false;
        for bit in (0..top).rev() {
            let cnt = eff_k256_bit_cnt(wa0[bit], wa1[bit], wb0[bit], wb1[bit], wc0[bit], wc1[bit]);
            if !started {
                started = true;
                cost += cnt.saturating_sub(1) * 3;
            } else if cnt == 0 {
                cost += 4;
            } else {
                cost += 5 + (cnt - 1) * 3;
            }
            if cost >= max_allowed_cost {
                return None;
            }
        }
        let (_, _, c0_n) = decode_signed_112(enc[0])?;
        let (_, _, c1_n) = decode_signed_112(enc[1])?;
        let nu = add_mod(c0_n, mul_mod_ref(c1_n, &GLV_LAMBDA_REF, &N_REF), N);
        if u256_is_zero(nu) {
            return None;
        }
        Some(cost)
    }

    #[inline]
    fn i512_signed_u256(neg: bool, x: U256) -> I512 {
        let mut r = I512::from_u256(x);
        if !r.is_zero() {
            r.neg = neg;
        }
        r
    }

    fn find_short_k256_scalars(u1: U256, u2: U256) -> [U256; 6] {
        // Start from the GLV-pre-reduced 6x6 basis (det = N^2, all entries <= 129 bits!)
        // so the remaining reduction down to ~84 bits spans only ~44 bits (well inside f64's 53-bit mantissa).
        let (n1, k1, n2, k2) = glv_split(u1);
        let (n3, k3, n4, k4) = glv_split(u2);
        let lam_u1 = mul_mod_ref(u1, &GLV_LAMBDA_REF, &N_REF);
        let lam_u2 = mul_mod_ref(u2, &GLV_LAMBDA_REF, &N_REF);
        let (ln1, lk1, ln2, lk2) = glv_split(lam_u1);
        let (ln3, lk3, ln4, lk4) = glv_split(lam_u2);

        let z0 = I512::ZERO;
        let one = I512::from_i64(1);
        let a1 = I512::from_u256(GLV_A1);
        let mb1 = i512_signed_u256(true, GLV_ABS_B1); // A1 - |B1| * LAMBDA == 0 (mod N)
        let a2 = I512::from_u256(GLV_A2);
        let pb2 = I512::from_u256(GLV_B2); // A2 + B2 * LAMBDA == N == 0 (mod N)

        let mut basis: [[I512; 6]; 6] = [
            [
                one,
                z0,
                i512_signed_u256(n1, k1),
                i512_signed_u256(n2, k2),
                i512_signed_u256(n3, k3),
                i512_signed_u256(n4, k4),
            ],
            [
                z0,
                one,
                i512_signed_u256(ln1, lk1),
                i512_signed_u256(ln2, lk2),
                i512_signed_u256(ln3, lk3),
                i512_signed_u256(ln4, lk4),
            ],
            [z0, z0, a1, mb1, z0, z0],
            [z0, z0, a2, pb2, z0, z0],
            [z0, z0, z0, z0, a1, mb1],
            [z0, z0, z0, z0, a2, pb2],
        ];
        lll_reduce(&mut basis);

        let mut best_cost = usize::MAX;
        let mut best_vec = basis[0];
        // Full 6D Voronoi cell search over `[-1, 0, 1]^6` (`364` projective sign patterns)
        // followed by 3 rounds of greedy `±basis[i]` / `±2*basis[i]` local descent!
        for idx in 1..729usize {
            let mut rem = idx;
            let mut coeffs = [0i64; 6];
            let mut first_nz = 0i64;
            for cf in &mut coeffs {
                *cf = (rem % 3) as i64 - 1;
                rem /= 3;
                if first_nz == 0 && *cf != 0 {
                    first_nz = *cf;
                }
            }
            if first_nz < 0 {
                continue;
            }
            let mut cand = [z0; 6];
            for (bi, &cf) in coeffs.iter().enumerate() {
                if cf == 1 {
                    for d in 0..6 {
                        cand[d] = cand[d].add(basis[bi][d]);
                    }
                } else if cf == -1 {
                    for d in 0..6 {
                        cand[d] = cand[d].sub(basis[bi][d]);
                    }
                }
            }
            if let Some(c) = score_k256_vec(&cand, best_cost) {
                best_cost = c;
                best_vec = cand;
            }
        }
        for _ in 0..4 {
            let cur = best_vec;
            let prev_best = best_cost;
            for bi in 0..6 {
                for mult in [-2i64, -1, 1, 2] {
                    let mut cand = cur;
                    for d in 0..6 {
                        cand[d] = cand[d].add(basis[bi][d].shl_mul_i64(mult, 0));
                    }
                    if let Some(c) = score_k256_vec(&cand, best_cost) {
                        best_cost = c;
                        best_vec = cand;
                    }
                }
                for bj in (bi + 1)..6 {
                    for s1 in [-1i64, 1] {
                        for s2 in [-1i64, 1] {
                            let mut cand = cur;
                            for d in 0..6 {
                                let delta = basis[bi][d]
                                    .shl_mul_i64(s1, 0)
                                    .add(basis[bj][d].shl_mul_i64(s2, 0));
                                cand[d] = cand[d].add(delta);
                            }
                            if let Some(c) = score_k256_vec(&cand, best_cost) {
                                best_cost = c;
                                best_vec = cand;
                            }
                        }
                    }
                }
            }
            if best_cost == prev_best {
                break;
            }
        }
        let mut out = [U256_ZERO; 6];
        for i in 0..6 {
            out[i] = encode_signed_112(&best_vec[i]).expect("6D LLL short scalar exceeds 112 bits");
        }
        out
    }

    fn build_odd8_masked_and_phi_hint(
        base: &AffinePoint,
        base_x2: U256,
        max_odd: usize,
        phi_mask: u8,
        need_phi_p2: bool,
        next_slope: &mut impl FnMut() -> U256,
    ) -> Option<(AffinePoint, AffinePoint, [AffinePoint; 4], [AffinePoint; 4])> {
        let s2 = next_slope();
        let p2 = affine_double_with_x2_hint_ref(base, base_x2, &P_REF, &A_REF, true, s2)?;
        let phi_p2 = if need_phi_p2 {
            glv_phi(&p2)
        } else {
            AffinePoint::IDENTITY
        };
        let mut odds = [AffinePoint::IDENTITY; 4];
        odds[0] = *base;
        for i in 1..=max_odd {
            odds[i] = affine_add_hint_ref(&odds[i - 1], &p2, &P_REF, &A_REF, true, next_slope)?;
        }
        let mut phi_odds = [AffinePoint::IDENTITY; 4];
        for i in 0..=max_odd {
            if ((phi_mask >> i) & 1) != 0 {
                phi_odds[i] = glv_phi(&odds[i]);
            }
        }
        Some((p2, phi_p2, odds, phi_odds))
    }

    fn push_odd8_masked_and_phi(
        base: &AffinePoint,
        base_x2: U256,
        max_odd: usize,
        phi_mask: u8,
        need_phi_p2: bool,
        slopes: &mut alloc::vec::Vec<U256>,
    ) -> (AffinePoint, AffinePoint, [AffinePoint; 4], [AffinePoint; 4]) {
        let s2 = affine_double_slope(base, P, A, true);
        slopes.push(s2);
        let p2 = affine_double_with_x2_hint_ref(base, base_x2, &P_REF, &A_REF, true, s2).unwrap();
        let phi_p2 = if need_phi_p2 {
            glv_phi(&p2)
        } else {
            AffinePoint::IDENTITY
        };
        let mut odds = [AffinePoint::IDENTITY; 4];
        odds[0] = *base;
        for i in 1..=max_odd {
            odds[i] = push_affine_add_ref(&odds[i - 1], &p2, &P_REF, &A_REF, true, slopes);
        }
        let mut phi_odds = [AffinePoint::IDENTITY; 4];
        for i in 0..=max_odd {
            if ((phi_mask >> i) & 1) != 0 {
                phi_odds[i] = glv_phi(&odds[i]);
            }
        }
        (p2, phi_p2, odds, phi_odds)
    }

    /// Generate exact affine hints (`R.x, R.y`, 6D GLV-LLL ~84-bit scalars, and `2P + Q` slopes)
    /// for [`ecdsa_verify_prehashed_with_hints`] (`< 512` modmuls -> `2^9` coprocessor rows!).
    pub fn generate_ecdsa_slope_hints(
        msg_hash: &[u8; 32],
        r_bytes: &[u8; 32],
        s_bytes: &[u8; 32],
        pubkey: &AffinePoint,
    ) -> alloc::vec::Vec<U256> {
        let mut slopes = alloc::vec::Vec::with_capacity(200);
        let r = from_be_bytes(r_bytes);
        let s = from_be_bytes(s_bytes);
        let Some(qx2) = is_on_curve_x2_ref(pubkey, &P_REF, &A_REF, &B_REF, true) else {
            return slopes;
        };
        if u256_is_zero(r) || !u256_lt(r, N) || u256_is_zero(s) || !u256_lt(s, N) {
            return slopes;
        }
        let z = reduce_mod(from_be_bytes(msg_hash), N);
        let Some(w) = inv_mod_prime(s, N) else {
            return slopes;
        };
        let u1 = mul_mod_ref(z, &w, &N_REF);
        let u2 = mul_mod_ref(r, &w, &N_REF);
        let r_pt = msm2_window4_jac(&generator(), pubkey, u1, u2, P, A, true, false).to_affine(P);
        let Some(rx2) = is_on_curve_x2_ref(&r_pt, &P_REF, &A_REF, &B_REF, true) else {
            return slopes;
        };
        if reduce_mod(r_pt.x, N) != r {
            return slopes;
        }
        let sc = find_short_k256_scalars(u1, u2);
        slopes.push(r_pt.x);
        slopes.push(r_pt.y);
        slopes.extend_from_slice(&sc);

        let (nc0, mc0, _) = decode_signed_112(sc[0]).unwrap();
        let (nc1, mc1, _) = decode_signed_112(sc[1]).unwrap();
        let (na0, ma0, _) = decode_signed_112(sc[2]).unwrap();
        let (na1, ma1, _) = decode_signed_112(sc[3]).unwrap();
        let (nb0, mb0, _) = decode_signed_112(sc[4]).unwrap();
        let (nb1, mb1, _) = decode_signed_112(sc[5]).unwrap();

        let (mut wa0, ta0) = encode_wnaf_u128::<120>(u112_from_mag(ma0), 6);
        let (mut wa1, ta1) = encode_wnaf_u128::<120>(u112_from_mag(ma1), 6);
        let (mut wb0, tb0) = encode_wnaf_u128::<120>(u112_from_mag(mb0), 4);
        let (mut wb1, tb1) = encode_wnaf_u128::<120>(u112_from_mag(mb1), 4);
        let (mut wc0, tc0) = encode_wnaf_u128::<120>(u112_from_mag(mc0), 4);
        let (mut wc1, tc1) = encode_wnaf_u128::<120>(u112_from_mag(mc1), 4);
        let top = ta0.max(ta1).max(tb0).max(tb1).max(tc0).max(tc1);
        let (max_q, mask_q, phi_q2, max_r, mask_r, phi_r2) = plan_k256_schedule(
            &mut wa0, &mut wa1, &mut wb0, &mut wb1, &mut wc0, &mut wc1, top,
        );

        let neg_r = r_pt.neg(P);
        let (q2, phi_q2_pt, tq, tq_phi) =
            push_odd8_masked_and_phi(pubkey, qx2, max_q, mask_q, phi_q2, &mut slopes);
        let (r2, phi_r2_pt, tr, tr_phi) =
            push_odd8_masked_and_phi(&neg_r, rx2, max_r, mask_r, phi_r2, &mut slopes);

        let mut acc = AffinePoint::IDENTITY;
        for bit in (0..top).rev() {
            let (ops, cnt) = collect_k256_bit_ops(
                wa0[bit], na0, wa1[bit], na1, wb0[bit], nb0, wb1[bit], nb1, wc0[bit], nc0,
                wc1[bit], nc1,
            );

            let lookup_pt = |(sid, idx, neg): (u8, u8, bool)| -> AffinePoint {
                let base = match (sid, idx) {
                    (0, 0x80) => TG_PP[2],
                    (0, i) => TG_ODD_K256[i as usize],
                    (1, 0x80) => TG_PP[8],
                    (1, i) => TG_PHI_ODD_K256[i as usize],
                    (2, 0x80) => q2,
                    (2, i) => tq[i as usize],
                    (3, 0x80) => phi_q2_pt,
                    (3, i) => tq_phi[i as usize],
                    (4, 0x80) => r2,
                    (4, i) => tr[i as usize],
                    (5, 0x80) => phi_r2_pt,
                    (5, i) => tr_phi[i as usize],
                    (6, i) => TG_PP[i as usize],
                    (_, i) => TG_PM[i as usize],
                };
                if neg {
                    base.neg(P)
                } else {
                    base
                }
            };

            if acc.infinity {
                for &op in ops.iter().take(cnt) {
                    let pt = lookup_pt(op);
                    acc = push_affine_add_ref(&acc, &pt, &P_REF, &A_REF, true, &mut slopes);
                }
            } else if cnt == 0 {
                acc = push_affine_double_ref(&acc, &P_REF, &A_REF, true, &mut slopes);
            } else {
                let pt0 = lookup_pt(ops[0]);
                acc = push_affine_dbl_add_ref(&acc, &pt0, &P_REF, &A_REF, true, &mut slopes);
                for &op in ops.iter().take(cnt).skip(1) {
                    let pt = lookup_pt(op);
                    acc = push_affine_add_ref(&acc, &pt, &P_REF, &A_REF, true, &mut slopes);
                }
            }
        }
        debug_assert!(acc.infinity, "secp256k1 6D LLL MSM must sum to identity");
        slopes
    }

    /// Ultra-fast sound ECDSA verification using 6D GLV-LLL ~84-bit scalars + fused `2P + Q`
    /// affine slopes (`< 512` modmuls, unconditionally verified in-guest).
    ///
    /// Note: Matches SEC1 / FIPS 186-4 and accepts both `(r, s)` and `(r, N - s)`.
    /// Protocols requiring non-malleable signatures (e.g., Ethereum EIP-2) must enforce `s <= N / 2`.
    pub fn ecdsa_verify_prehashed_with_hints(
        msg_hash: &[u8; 32],
        r_bytes: &[u8; 32],
        s_bytes: &[u8; 32],
        pubkey: &AffinePoint,
        next_slope: &mut impl FnMut() -> U256,
    ) -> bool {
        let Some(qx2) = is_on_curve_x2_ref(pubkey, &P_REF, &A_REF, &B_REF, true) else {
            return false;
        };
        let r = from_be_bytes(r_bytes);
        let s = from_be_bytes(s_bytes);
        if u256_is_zero(r) || !u256_lt(r, N) || u256_is_zero(s) || !u256_lt(s, N) {
            return false;
        }
        let rx = next_slope();
        let ry = next_slope();
        let r_pt = AffinePoint::new(rx, ry);
        let Some(rx2) = is_on_curve_x2_ref(&r_pt, &P_REF, &A_REF, &B_REF, true) else {
            return false;
        };
        if reduce_mod(rx, N) != r {
            return false;
        }
        let (Some((nc0, mc0, c0_n)), Some((nc1, mc1, c1_n))) =
            (decode_signed_112(next_slope()), decode_signed_112(next_slope()))
        else {
            return false;
        };
        let (Some((na0, ma0, a0_n)), Some((na1, ma1, a1_n))) =
            (decode_signed_112(next_slope()), decode_signed_112(next_slope()))
        else {
            return false;
        };
        let (Some((nb0, mb0, b0_n)), Some((nb1, mb1, b1_n))) =
            (decode_signed_112(next_slope()), decode_signed_112(next_slope()))
        else {
            return false;
        };

        let nu = add_mod(c0_n, mul_mod_k256_n_cpu(c1_n, GLV_LAMBDA), N);
        if u256_is_zero(nu) {
            return false;
        }
        let z = reduce_mod(from_be_bytes(msg_hash), N);
        let a_comb = add_mod(a0_n, mul_mod_k256_n_cpu(a1_n, GLV_LAMBDA), N);
        if mul_mod_k256_n_cpu(a_comb, s) != mul_mod_k256_n_cpu(nu, z) {
            return false;
        }
        let b_comb = add_mod(b0_n, mul_mod_k256_n_cpu(b1_n, GLV_LAMBDA), N);
        if mul_mod_k256_n_cpu(b_comb, s) != mul_mod_k256_n_cpu(nu, r) {
            return false;
        }

        let (mut wa0, ta0) = encode_wnaf_u128::<120>(u112_from_mag(ma0), 6);
        let (mut wa1, ta1) = encode_wnaf_u128::<120>(u112_from_mag(ma1), 6);
        let (mut wb0, tb0) = encode_wnaf_u128::<120>(u112_from_mag(mb0), 4);
        let (mut wb1, tb1) = encode_wnaf_u128::<120>(u112_from_mag(mb1), 4);
        let (mut wc0, tc0) = encode_wnaf_u128::<120>(u112_from_mag(mc0), 4);
        let (mut wc1, tc1) = encode_wnaf_u128::<120>(u112_from_mag(mc1), 4);
        let top = ta0.max(ta1).max(tb0).max(tb1).max(tc0).max(tc1);
        if top == 0 {
            return false;
        }
        let (max_q, mask_q, phi_q2, max_r, mask_r, phi_r2) = plan_k256_schedule(
            &mut wa0, &mut wa1, &mut wb0, &mut wb1, &mut wc0, &mut wc1, top,
        );

        let neg_r = r_pt.neg(P);
        let Some((q2, phi_q2_pt, tq, tq_phi)) =
            build_odd8_masked_and_phi_hint(pubkey, qx2, max_q, mask_q, phi_q2, next_slope)
        else {
            return false;
        };
        let Some((r2, phi_r2_pt, tr, tr_phi)) =
            build_odd8_masked_and_phi_hint(&neg_r, rx2, max_r, mask_r, phi_r2, next_slope)
        else {
            return false;
        };

        let mut acc = AffinePoint::IDENTITY;
        for bit in (0..top).rev() {
            let (ops, cnt) = collect_k256_bit_ops(
                wa0[bit], na0, wa1[bit], na1, wb0[bit], nb0, wb1[bit], nb1, wc0[bit], nc0,
                wc1[bit], nc1,
            );

            let lookup_pt = |(sid, idx, neg): (u8, u8, bool)| -> AffinePoint {
                let base = match (sid, idx) {
                    (0, 0x80) => TG_PP[2],
                    (0, i) => TG_ODD_K256[i as usize],
                    (1, 0x80) => TG_PP[8],
                    (1, i) => TG_PHI_ODD_K256[i as usize],
                    (2, 0x80) => q2,
                    (2, i) => tq[i as usize],
                    (3, 0x80) => phi_q2_pt,
                    (3, i) => tq_phi[i as usize],
                    (4, 0x80) => r2,
                    (4, i) => tr[i as usize],
                    (5, 0x80) => phi_r2_pt,
                    (5, i) => tr_phi[i as usize],
                    (6, i) => TG_PP[i as usize],
                    (_, i) => TG_PM[i as usize],
                };
                if neg {
                    base.neg(P)
                } else {
                    base
                }
            };

            if acc.infinity {
                for &op in ops.iter().take(cnt) {
                    let pt = lookup_pt(op);
                    let Some(next_acc) =
                        affine_add_hint_ref(&acc, &pt, &P_REF, &A_REF, true, next_slope)
                    else {
                        return false;
                    };
                    acc = next_acc;
                }
            } else if cnt == 0 {
                let s_dbl = next_slope();
                let Some(next_acc) = affine_double_hint_ref(&acc, &P_REF, &A_REF, true, s_dbl) else {
                    return false;
                };
                acc = next_acc;
            } else {
                let pt0 = lookup_pt(ops[0]);
                let Some(mut next_acc) =
                    affine_dbl_add_hint_ref(&acc, &pt0, &P_REF, &A_REF, true, next_slope)
                else {
                    return false;
                };
                for &op in ops.iter().take(cnt).skip(1) {
                    let pt = lookup_pt(op);
                    let Some(added) =
                        affine_add_hint_ref(&next_acc, &pt, &P_REF, &A_REF, true, next_slope)
                    else {
                        return false;
                    };
                    next_acc = added;
                }
                acc = next_acc;
            }
        }
        acc.infinity
    }

    #[inline]
    pub fn ecdsa_verify_prehashed(
        msg_hash: &[u8; 32],
        r: &[u8; 32],
        s: &[u8; 32],
        pubkey: &AffinePoint,
    ) -> bool {
        ecdsa_verify_short_weierstrass(P, N, A, B, true, false, generator(), msg_hash, r, s, pubkey)
    }
}

// ============================================================================
// NIST P-256 / secp256r1 (TLS / WebAuthn / Passkeys)
// ============================================================================

pub mod p256 {
    use super::*;

    /// Field prime `p = 2^256 - 2^224 + 2^192 + 2^96 - 1`.
    pub const P: U256 = [
        0xFFFF_FFFF_FFFF_FFFF,
        0x0000_0000_FFFF_FFFF,
        0x0000_0000_0000_0000,
        0xFFFF_FFFF_0000_0001,
    ];
    /// Group order `n`.
    pub const N: U256 = [
        0xF3B9_CAC2_FC63_2551,
        0xBCE6_FAAD_A717_9E84,
        0xFFFF_FFFF_FFFF_FFFF,
        0xFFFF_FFFF_0000_0000,
    ];
    /// Curve coefficient `a = p - 3`.
    pub const A: U256 = [
        0xFFFF_FFFF_FFFF_FFFC,
        0x0000_0000_FFFF_FFFF,
        0x0000_0000_0000_0000,
        0xFFFF_FFFF_0000_0001,
    ];
    /// Curve coefficient `b`.
    pub const B: U256 = [
        0x3BCE_3C3E_27D2_604B,
        0x651D_06B0_CC53_B0F6,
        0xB3EB_BD55_7698_86BC,
        0x5AC6_35D8_AA3A_93E7,
    ];
    pub const GX: U256 = [
        0xF4A1_3945_D898_C296,
        0x7703_7D81_2DEB_33A0,
        0xF8BC_E6E5_63A4_40F2,
        0x6B17_D1F2_E12C_4247,
    ];
    pub const GY: U256 = [
        0xCBB6_4068_37BF_51F5,
        0x2BCE_3357_6B31_5ECE,
        0x8EE7_EB4A_7C0F_9E16,
        0x4FE3_42E2_FE1A_7F9B,
    ];

    pub type AffinePoint = ShortWeierstrassAffine;
    pub type ProjectivePoint = ShortWeierstrassJacobian;

    #[inline]
    pub const fn generator() -> AffinePoint {
        AffinePoint::new(GX, GY)
    }

    #[inline]
    pub fn is_on_curve(pt: &AffinePoint) -> bool {
        pt.is_on_curve(P, A, B)
    }

    #[inline]
    pub fn scalar_mul(pt: &AffinePoint, k: U256) -> AffinePoint {
        pt.to_jacobian().scalar_mul(k, P, A).to_affine(P)
    }

    /// Precomputed `i * G` table for `i in 0..16`.
    pub static TG_P256: [AffinePoint; 16] = [
        ShortWeierstrassAffine::IDENTITY,
        ShortWeierstrassAffine::new([0xF4A13945D898C296, 0x77037D812DEB33A0, 0xF8BCE6E563A440F2, 0x6B17D1F2E12C4247], [0xCBB6406837BF51F5, 0x2BCE33576B315ECE, 0x8EE7EB4A7C0F9E16, 0x4FE342E2FE1A7F9B]),
        ShortWeierstrassAffine::new([0xA60B48FC47669978, 0xC08969E277F21B35, 0x8A52380304B51AC3, 0x7CF27B188D034F7E], [0x9E04B79D227873D1, 0xBA7DADE63CE98229, 0x293D9AC69F7430DB, 0x07775510DB8ED040]),
        ShortWeierstrassAffine::new([0xFB41661BC6E7FD6C, 0xE6C6B721EFADA985, 0xC8F7EF951D4BF165, 0x5ECBE4D1A6330A44], [0x9A79B127A27D5032, 0xD82AB036384FB83D, 0x374B06CE1A64A2EC, 0x8734640C4998FF7E]),
        ShortWeierstrassAffine::new([0x509302446B030852, 0x031FE2DB785596EF, 0xA02DDE659EE62BD0, 0xE2534A3532D08FBB], [0x5C42C23F184ED8C6, 0x4EFC96C3F30EE005, 0x19DFEE5FDA862D76, 0xE0F1575A4C633CC7]),
        ShortWeierstrassAffine::new([0x21554A0DC3D033ED, 0xEF8C82FD1F5BE524, 0xD784C85608668FDF, 0x51590B7A515140D2], [0xD1D0BB44FDA16DA4, 0x0D012F00D4D80888, 0x8AE1BF36BF8A7926, 0xE0C17DA8904A727D]),
        ShortWeierstrassAffine::new([0xC6B0AAE93C2291A9, 0x024C740DEBB215B4, 0x92D3242CB897DDE3, 0xB01A172A76A4602C], [0xFD7C48538FC77FE2, 0x1C00F7701C7E16BD, 0x6FEC0E2DFBA70379, 0xE85C10743237DAD5]),
        ShortWeierstrassAffine::new([0x300628703187B2A3, 0x7EF9F8B8A80FEF5B, 0x25BB30667C01FB60, 0x8E533B6FA0BF7B46], [0xC55E1A86C1F400B4, 0x53C73633CB041B21, 0x6D069F83A6F59000, 0x73EB1DBDE0331836]),
        ShortWeierstrassAffine::new([0xB4DD9DC1DB6FB393, 0xC1D238980FCE97DB, 0x4042742D3AB54CAD, 0x62D9779DBEE9B053], [0xDA540A6A0F09957E, 0xA2ED51F6BBE76A78, 0x4FF15D771167CEE0, 0xAD5ACCBD91E9D824]),
        ShortWeierstrassAffine::new([0xD79E8A4B90949EE0, 0x9E0ACB8C2C6DF8B3, 0x878938D51D71F872, 0xEA68D7B6FEDF0B71], [0xE85A224A4DD048FA, 0x4D714FEAA4DE823F, 0x87014A964A8EA0C8, 0x2A2744C972C9FCE7]),
        ShortWeierstrassAffine::new([0x4C36069404C5723F, 0x45CA6C471C48306E, 0x591214D1EA223FB5, 0xCEF66D6B2A3A993E], [0xCA34BBAA44AF0773, 0x590DED29FE751EEE, 0x6E123CDD9D3B4C10, 0x878662A229AAAE90]),
        ShortWeierstrassAffine::new([0x433391D374BC21D1, 0x16742ED0255048BF, 0x0638379DB0C21CDA, 0x3ED113B7883B4C59], [0xE2F8EEFCE82A3740, 0x090D04DA5E9889DA, 0x24C843AFA4F4C68A, 0x9099209ACCC4C8A2]),
        ShortWeierstrassAffine::new([0xD500C5EE8624E3C4, 0x79983028B2F82C99, 0x4626537320E5D551, 0x741DD5BDA817D95E], [0x1995FF22CD4481D3, 0x8EEB912C35BA5CA7, 0x567383554887B154, 0x0770B46A9C385FDC]),
        ShortWeierstrassAffine::new([0x98E15D9D46072C01, 0x792E284B65EAD58A, 0x61805DF2D85EE2FC, 0x177C837AE0AC495A], [0x9C43BBE2EFC7BFD8, 0x26EE14C3A1FB4DF3, 0xA24091ADB40F4E72, 0x63BB58CD4EBEA558]),
        ShortWeierstrassAffine::new([0x5709277324D2920B, 0xF126ACBE7A069C5E, 0x7A76647F4336DF3C, 0x54E77A001C3862B9], [0x1BA7C82F60D0B375, 0x7171EA7773509008, 0x42121F8C05A2E7C3, 0xF599F1BB29F43175]),
        ShortWeierstrassAffine::new([0x63668C63E59B9D5F, 0xAE03AF92DE3A0EF1, 0xADFB378999888265, 0xF0454DC6971ABAE7], [0x47E59CDE0D034F36, 0x2A3B21CE75B5FA3F, 0x4E6594E51F9643E6, 0xB5B93EE3592E2D1F]),
    ];

    static P_REF: U256 = P;
    static N_REF: U256 = N;
    static A_REF: U256 = A;
    static B_REF: U256 = B;

    /// Precomputed odd multiples `[1*G, 3*G, ..., 31*G]` (`w = 6` wNAF).
    pub static TG_ODD_P256: [AffinePoint; 16] = [
        ShortWeierstrassAffine::new([0xF4A13945D898C296, 0x77037D812DEB33A0, 0xF8BCE6E563A440F2, 0x6B17D1F2E12C4247], [0xCBB6406837BF51F5, 0x2BCE33576B315ECE, 0x8EE7EB4A7C0F9E16, 0x4FE342E2FE1A7F9B]),
        ShortWeierstrassAffine::new([0xFB41661BC6E7FD6C, 0xE6C6B721EFADA985, 0xC8F7EF951D4BF165, 0x5ECBE4D1A6330A44], [0x9A79B127A27D5032, 0xD82AB036384FB83D, 0x374B06CE1A64A2EC, 0x8734640C4998FF7E]),
        ShortWeierstrassAffine::new([0x21554A0DC3D033ED, 0xEF8C82FD1F5BE524, 0xD784C85608668FDF, 0x51590B7A515140D2], [0xD1D0BB44FDA16DA4, 0x0D012F00D4D80888, 0x8AE1BF36BF8A7926, 0xE0C17DA8904A727D]),
        ShortWeierstrassAffine::new([0x300628703187B2A3, 0x7EF9F8B8A80FEF5B, 0x25BB30667C01FB60, 0x8E533B6FA0BF7B46], [0xC55E1A86C1F400B4, 0x53C73633CB041B21, 0x6D069F83A6F59000, 0x73EB1DBDE0331836]),
        ShortWeierstrassAffine::new([0xD79E8A4B90949EE0, 0x9E0ACB8C2C6DF8B3, 0x878938D51D71F872, 0xEA68D7B6FEDF0B71], [0xE85A224A4DD048FA, 0x4D714FEAA4DE823F, 0x87014A964A8EA0C8, 0x2A2744C972C9FCE7]),
        ShortWeierstrassAffine::new([0x433391D374BC21D1, 0x16742ED0255048BF, 0x0638379DB0C21CDA, 0x3ED113B7883B4C59], [0xE2F8EEFCE82A3740, 0x090D04DA5E9889DA, 0x24C843AFA4F4C68A, 0x9099209ACCC4C8A2]),
        ShortWeierstrassAffine::new([0x98E15D9D46072C01, 0x792E284B65EAD58A, 0x61805DF2D85EE2FC, 0x177C837AE0AC495A], [0x9C43BBE2EFC7BFD8, 0x26EE14C3A1FB4DF3, 0xA24091ADB40F4E72, 0x63BB58CD4EBEA558]),
        ShortWeierstrassAffine::new([0x63668C63E59B9D5F, 0xAE03AF92DE3A0EF1, 0xADFB378999888265, 0xF0454DC6971ABAE7], [0x47E59CDE0D034F36, 0x2A3B21CE75B5FA3F, 0x4E6594E51F9643E6, 0xB5B93EE3592E2D1F]),
        ShortWeierstrassAffine::new([0xBA1ABCE34738A73E, 0x5FA68678F0D64AF8, 0x9C0984B66F75301A, 0x47776904C0F1CC3A], [0x32F787FF71F1FCDC, 0x81B2804428D5733F, 0x6231856577648E83, 0xAA005EE6B5B95728]),
        ShortWeierstrassAffine::new([0xC1FC7B74AB03ED83, 0x782C452257884895, 0xCE39B7C17108C507, 0xCB6D2861102C0C25], [0xE39150752BCECDAA, 0xA496716E30FA3E03, 0x5C35E7100D6D6CE4, 0x58D7614B24D9EF51]),
        ShortWeierstrassAffine::new([0xFD76364E67399E83, 0x3A582139F42B1523, 0x2E4AC86EB473BCA5, 0x3250FCF686637C7B], [0x15DE24A071D48C09, 0x897CD3C33B566A82, 0x97B3090D1D7EB88C, 0x42E7C342667D3593]),
        ShortWeierstrassAffine::new([0x672E573045CA7896, 0x3C0BC0A5DF64A4FE, 0xD28A3E39D4583FA6, 0x0E91C7239C2640D7], [0x138046543140AD55, 0x7E68833575E7A5AE, 0x1A22733BB8E0BD6D, 0x5DF65C3B550DBA22]),
        ShortWeierstrassAffine::new([0x84A4DC45F200D687, 0x41652FC5B76F1B24, 0x85F4F52D8C07FA84, 0x3A67E2554B0C0BB6], [0xA9ED16B302F79324, 0x8C188AF735A7618A, 0x26DAF267163AFB0D, 0x27D0F1872F1FCF43]),
        ShortWeierstrassAffine::new([0xF2E201173B0883D1, 0x576355BD683E54AB, 0xDEBA2FAC4611F378, 0x184FFA5819D80D51], [0x20D242C260906E6F, 0x45BDECCC63F04916, 0xA4C6D90826CB9995, 0xC0A66E276688F359]),
        ShortWeierstrassAffine::new([0xDEDD693D1C784DEF, 0xFD8CD1C688B58A41, 0xA7C36DA090853B8C, 0xD6D33ADEFA195B07], [0x550C124593D1BCA6, 0x09A166AB4B95EDED, 0x3F78245F558A5DCB, 0x84AABA16EE195D7E]),
        ShortWeierstrassAffine::new([0x3E3F9AA0A1B45B8B, 0xFAC9DB7D52A95B3E, 0xA85DA026A7AE9AA0, 0x301D9E502DC7E05D], [0xD58DB6AEA17EE267, 0x298D9AE46887CA61, 0xE0D23C026B017D72, 0x6551B6F6B3061223]),
    ];

    #[inline]
    fn encode_signed_188(v: &I512) -> Option<U256> {
        if (v.mag[3] | v.mag[4] | v.mag[5] | v.mag[6] | v.mag[7]) != 0 || (v.mag[2] >> 60) != 0 {
            return None;
        }
        Some([
            v.mag[0],
            v.mag[1],
            v.mag[2],
            u64::from(v.neg && !v.is_zero()),
        ])
    }

    #[inline]
    fn decode_signed_188(raw: U256) -> Option<(bool, U256, U256)> {
        if raw[3] > 1 || (raw[2] >> 60) != 0 {
            return None;
        }
        let mag = [raw[0], raw[1], raw[2], 0];
        let neg = raw[3] == 1;
        if neg && u256_is_zero(mag) {
            return None;
        }
        let mod_n = if neg { neg_mod(mag, N) } else { mag };
        Some((neg, mag, mod_n))
    }

    fn score_p256_vec(v: &[I512; 3]) -> Option<usize> {
        let mut enc = [U256_ZERO; 3];
        for i in 0..3 {
            enc[i] = encode_signed_188(&v[i])?;
        }
        let (_, m_k1, _) = decode_signed_188(enc[0])?;
        let (_, m_k2, _) = decode_signed_188(enc[1])?;
        let (_, m_nu, _) = decode_signed_188(enc[2])?;
        if u256_is_zero(m_nu) {
            return None;
        }
        let (w1, t1) = encode_wnaf_u192::<200>([m_k1[0], m_k1[1], m_k1[2]], 6);
        let (w2, t2) = encode_wnaf_u192::<200>([m_k2[0], m_k2[1], m_k2[2]], 5);
        let (w3, t3) = encode_wnaf_u192::<200>([m_nu[0], m_nu[1], m_nu[2]], 5);
        let top = t1.max(t2).max(t3);
        if top == 0 {
            return None;
        }
        let mut cost = 0usize;
        let mut started = false;
        for bit in (0..top).rev() {
            let cnt = usize::from(w1[bit] != 0)
                + usize::from(w2[bit] != 0)
                + usize::from(w3[bit] != 0);
            if !started {
                started = true;
                cost += cnt.saturating_sub(1) * 3;
            } else if cnt == 0 {
                cost += 4;
            } else {
                cost += 5 + (cnt - 1) * 3;
            }
        }
        Some(cost)
    }

    fn find_short_p256_scalars(u1: U256, u2: U256) -> [U256; 3] {
        let z0 = I512::ZERO;
        let one = I512::from_i64(1);
        let mut basis: [[I512; 3]; 3] = [
            [I512::from_u256(u1), I512::from_u256(u2), one],
            [I512::from_u256(N), z0, z0],
            [z0, I512::from_u256(N), z0],
        ];
        lll_reduce(&mut basis);

        let mut best_cost = usize::MAX;
        let mut best_vec = basis[0];
        let mut check = |cand: [I512; 3]| {
            if let Some(c) = score_p256_vec(&cand) {
                if c < best_cost {
                    best_cost = c;
                    best_vec = cand;
                }
            }
        };
        for i in 0..3 {
            check(basis[i]);
        }
        for i in 0..3 {
            for j in (i + 1)..3 {
                let mut vp = [z0; 3];
                let mut vm = [z0; 3];
                for c in 0..3 {
                    vp[c] = basis[i][c].add(basis[j][c]);
                    vm[c] = basis[i][c].sub(basis[j][c]);
                }
                check(vp);
                check(vm);
            }
        }
        [
            encode_signed_188(&best_vec[0]).expect("3D LLL k1 exceeds 188 bits"),
            encode_signed_188(&best_vec[1]).expect("3D LLL k2 exceeds 188 bits"),
            encode_signed_188(&best_vec[2]).expect("3D LLL nu exceeds 188 bits"),
        ]
    }

    fn build_odd8_hint(
        base: &AffinePoint,
        base_x2: U256,
        next_slope: &mut (impl FnMut() -> U256 + ?Sized),
    ) -> Option<[AffinePoint; 8]> {
        let s2 = next_slope();
        let p2 = affine_double_with_x2_hint_ref(base, base_x2, &P_REF, &A_REF, false, s2)?;
        let mut out = [AffinePoint::IDENTITY; 8];
        out[0] = *base;
        for i in 1..8 {
            out[i] = affine_add_hint_ref(&out[i - 1], &p2, &P_REF, &A_REF, false, next_slope)?;
        }
        Some(out)
    }

    fn push_odd8(
        base: &AffinePoint,
        base_x2: U256,
        slopes: &mut alloc::vec::Vec<U256>,
    ) -> [AffinePoint; 8] {
        let s2 = affine_double_slope(base, P, A, false);
        slopes.push(s2);
        let p2 = affine_double_with_x2_hint_ref(base, base_x2, &P_REF, &A_REF, false, s2).unwrap();
        let mut out = [AffinePoint::IDENTITY; 8];
        out[0] = *base;
        for i in 1..8 {
            out[i] = push_affine_add_ref(&out[i - 1], &p2, &P_REF, &A_REF, false, slopes);
        }
        out
    }

    /// Generate exact affine hints (`R.x, R.y`, 3D LLL ~171-bit scalars, and `2P + Q` slopes)
    /// for [`ecdsa_verify_prehashed_with_hints`] (`~810 <= 1024` modmuls -> `2^10` coprocessor rows!).
    pub fn generate_ecdsa_slope_hints(
        msg_hash: &[u8; 32],
        r_bytes: &[u8; 32],
        s_bytes: &[u8; 32],
        pubkey: &AffinePoint,
    ) -> alloc::vec::Vec<U256> {
        let mut slopes = alloc::vec::Vec::with_capacity(320);
        let r = from_be_bytes(r_bytes);
        let s = from_be_bytes(s_bytes);
        let Some(qx2) = is_on_curve_x2_ref(pubkey, &P_REF, &A_REF, &B_REF, false) else {
            return slopes;
        };
        if u256_is_zero(r) || !u256_lt(r, N) || u256_is_zero(s) || !u256_lt(s, N) {
            return slopes;
        }
        let z = reduce_mod(from_be_bytes(msg_hash), N);
        let Some(w) = inv_mod_prime(s, N) else {
            return slopes;
        };
        let u1 = mul_mod_ref(z, &w, &N_REF);
        let u2 = mul_mod_ref(r, &w, &N_REF);
        let r_pt = msm2_window4_jac(&generator(), pubkey, u1, u2, P, A, false, true).to_affine(P);
        let Some(rx2) = is_on_curve_x2_ref(&r_pt, &P_REF, &A_REF, &B_REF, false) else {
            return slopes;
        };
        if reduce_mod(r_pt.x, N) != r {
            return slopes;
        }
        let sc = find_short_p256_scalars(u1, u2);
        slopes.push(r_pt.x);
        slopes.push(r_pt.y);
        slopes.extend_from_slice(&sc);

        let (nk1, mk1, _) = decode_signed_188(sc[0]).unwrap();
        let (nk2, mk2, _) = decode_signed_188(sc[1]).unwrap();
        let (nnu, mnu, _) = decode_signed_188(sc[2]).unwrap();

        let neg_r = r_pt.neg(P);
        let tq = push_odd8(pubkey, qx2, &mut slopes);
        let tr = push_odd8(&neg_r, rx2, &mut slopes);

        let (w1, t1) = encode_wnaf_u192::<200>([mk1[0], mk1[1], mk1[2]], 6);
        let (w2, t2) = encode_wnaf_u192::<200>([mk2[0], mk2[1], mk2[2]], 5);
        let (w3, t3) = encode_wnaf_u192::<200>([mnu[0], mnu[1], mnu[2]], 5);
        let top = t1.max(t2).max(t3);

        let mut acc = AffinePoint::IDENTITY;
        for bit in (0..top).rev() {
            let mut ops: [(u8, u8, bool); 3] = [(0, 0, false); 3];
            let mut cnt = 0usize;
            let mut push_d = |sid: u8, d: i8, sgn: bool| {
                if d != 0 {
                    ops[cnt] = (sid, d.unsigned_abs() >> 1, (d < 0) ^ sgn);
                    cnt += 1;
                }
            };
            push_d(0, w1[bit], nk1);
            push_d(1, w2[bit], nk2);
            push_d(2, w3[bit], nnu);

            let lookup_pt = |(sid, idx, neg): (u8, u8, bool)| -> AffinePoint {
                let base = match sid {
                    0 => TG_ODD_P256[idx as usize],
                    1 => tq[idx as usize],
                    _ => tr[idx as usize],
                };
                if neg {
                    base.neg(P)
                } else {
                    base
                }
            };

            if acc.infinity {
                for &op in ops.iter().take(cnt) {
                    let pt = lookup_pt(op);
                    acc = push_affine_add_ref(&acc, &pt, &P_REF, &A_REF, false, &mut slopes);
                }
            } else if cnt == 0 {
                acc = push_affine_double_ref(&acc, &P_REF, &A_REF, false, &mut slopes);
            } else {
                let pt0 = lookup_pt(ops[0]);
                acc = push_affine_dbl_add_ref(&acc, &pt0, &P_REF, &A_REF, false, &mut slopes);
                for &op in ops.iter().take(cnt).skip(1) {
                    let pt = lookup_pt(op);
                    acc = push_affine_add_ref(&acc, &pt, &P_REF, &A_REF, false, &mut slopes);
                }
            }
        }
        debug_assert!(acc.infinity, "P-256 3D LLL MSM must sum to identity");
        slopes
    }

    /// Ultra-fast sound P-256 ECDSA verification using 3D LLL ~171-bit scalars + fused `2P + Q`
    /// affine slopes (`~810 <= 1024` modmuls, unconditionally verified in-guest).
    pub fn ecdsa_verify_prehashed_with_hints(
        msg_hash: &[u8; 32],
        r_bytes: &[u8; 32],
        s_bytes: &[u8; 32],
        pubkey: &AffinePoint,
        next_slope: &mut (impl FnMut() -> U256 + ?Sized),
    ) -> bool {
        let Some(qx2) = is_on_curve_x2_ref(pubkey, &P_REF, &A_REF, &B_REF, false) else {
            return false;
        };
        let r = from_be_bytes(r_bytes);
        let s = from_be_bytes(s_bytes);
        if u256_is_zero(r) || !u256_lt(r, N) || u256_is_zero(s) || !u256_lt(s, N) {
            return false;
        }
        let rx = next_slope();
        let ry = next_slope();
        let r_pt = AffinePoint::new(rx, ry);
        let Some(rx2) = is_on_curve_x2_ref(&r_pt, &P_REF, &A_REF, &B_REF, false) else {
            return false;
        };
        if reduce_mod(rx, N) != r {
            return false;
        }
        let (Some((nk1, mk1, k1_n)), Some((nk2, mk2, k2_n)), Some((nnu, mnu, nu_n))) = (
            decode_signed_188(next_slope()),
            decode_signed_188(next_slope()),
            decode_signed_188(next_slope()),
        ) else {
            return false;
        };
        if u256_is_zero(mnu) {
            return false;
        }
        let z = reduce_mod(from_be_bytes(msg_hash), N);
        if mul_mod_ref(k1_n, &s, &N_REF) != mul_mod_ref(nu_n, &z, &N_REF) {
            return false;
        }
        if mul_mod_ref(k2_n, &s, &N_REF) != mul_mod_ref(nu_n, &r, &N_REF) {
            return false;
        }

        let neg_r = r_pt.neg(P);
        let Some(tq) = build_odd8_hint(pubkey, qx2, next_slope) else {
            return false;
        };
        let Some(tr) = build_odd8_hint(&neg_r, rx2, next_slope) else {
            return false;
        };

        let (w1, t1) = encode_wnaf_u192::<200>([mk1[0], mk1[1], mk1[2]], 6);
        let (w2, t2) = encode_wnaf_u192::<200>([mk2[0], mk2[1], mk2[2]], 5);
        let (w3, t3) = encode_wnaf_u192::<200>([mnu[0], mnu[1], mnu[2]], 5);
        let top = t1.max(t2).max(t3);
        if top == 0 {
            return false;
        }

        let mut acc = AffinePoint::IDENTITY;
        for bit in (0..top).rev() {
            let mut ops: [(u8, u8, bool); 3] = [(0, 0, false); 3];
            let mut cnt = 0usize;
            let mut push_d = |sid: u8, d: i8, sgn: bool| {
                if d != 0 {
                    ops[cnt] = (sid, d.unsigned_abs() >> 1, (d < 0) ^ sgn);
                    cnt += 1;
                }
            };
            push_d(0, w1[bit], nk1);
            push_d(1, w2[bit], nk2);
            push_d(2, w3[bit], nnu);

            let lookup_pt = |(sid, idx, neg): (u8, u8, bool)| -> AffinePoint {
                let base = match sid {
                    0 => TG_ODD_P256[idx as usize],
                    1 => tq[idx as usize],
                    _ => tr[idx as usize],
                };
                if neg {
                    base.neg(P)
                } else {
                    base
                }
            };

            if acc.infinity {
                for &op in ops.iter().take(cnt) {
                    let pt = lookup_pt(op);
                    let Some(next_acc) =
                        affine_add_hint_ref(&acc, &pt, &P_REF, &A_REF, false, next_slope)
                    else {
                        return false;
                    };
                    acc = next_acc;
                }
            } else if cnt == 0 {
                let s_dbl = next_slope();
                let Some(next_acc) = affine_double_hint_ref(&acc, &P_REF, &A_REF, false, s_dbl)
                else {
                    return false;
                };
                acc = next_acc;
            } else {
                let pt0 = lookup_pt(ops[0]);
                let Some(mut next_acc) =
                    affine_dbl_add_hint_ref(&acc, &pt0, &P_REF, &A_REF, false, next_slope)
                else {
                    return false;
                };
                for &op in ops.iter().take(cnt).skip(1) {
                    let pt = lookup_pt(op);
                    let Some(added) =
                        affine_add_hint_ref(&next_acc, &pt, &P_REF, &A_REF, false, next_slope)
                    else {
                        return false;
                    };
                    next_acc = added;
                }
                acc = next_acc;
            }
        }
        acc.infinity
    }

    #[inline]
    pub fn ecdsa_verify_prehashed(
        msg_hash: &[u8; 32],
        r: &[u8; 32],
        s: &[u8; 32],
        pubkey: &AffinePoint,
    ) -> bool {
        ecdsa_verify_short_weierstrass(P, N, A, B, false, true, generator(), msg_hash, r, s, pubkey)
    }
}

// ============================================================================
// Ed25519 (Twisted Edwards curve -x^2 + y^2 = 1 + d*x^2*y^2 mod 2^255 - 19)
// ============================================================================

pub mod ed25519 {
    use super::*;

    /// Field prime `p = 2^255 - 19`.
    pub const P: U256 = [
        0xFFFF_FFFF_FFFF_FFED,
        0xFFFF_FFFF_FFFF_FFFF,
        0xFFFF_FFFF_FFFF_FFFF,
        0x7FFF_FFFF_FFFF_FFFF,
    ];
    /// Prime-order subgroup order `L = 2^252 + 27742317777372353535851937790883648493`.
    pub const L: U256 = [
        0x5812_631A_5CF5_D3ED,
        0x14DE_F9DE_A2F7_9CD6,
        0x0000_0000_0000_0000,
        0x1000_0000_0000_0000,
    ];
    /// Edwards constant `d = -121665 / 121666 mod p`.
    pub const D: U256 = [
        0x75EB_4DCA_1359_78A3,
        0x0070_0A4D_4141_D8AB,
        0x8CC7_4079_7779_E898,
        0x5203_6CEE_2B6F_FE73,
    ];
    /// `2 * d mod p`.
    pub const D2: U256 = [
        0xEBD6_9B94_26B2_F159,
        0x00E0_149A_8283_B156,
        0x198E_80F2_EEF3_D130,
        0x2406_D9DC_56DF_FCE7,
    ];
    /// Basepoint `B_x`.
    pub const BX: U256 = [
        0xC956_2D60_8F25_D51A,
        0x692C_C760_9525_A7B2,
        0xC0A4_E231_FDD6_DC5C,
        0x2169_36D3_CD6E_53FE,
    ];
    /// Basepoint `B_y = 4 / 5 mod p`.
    pub const BY: U256 = [
        0x6666_6666_6666_6658,
        0x6666_6666_6666_6666,
        0x6666_6666_6666_6666,
        0x6666_6666_6666_6666,
    ];
    /// `sqrt(-1) = 2^((p - 1) / 4) mod p`.
    const SQRT_M1: U256 = [
        0xC4EE_1B27_4A0E_A0B0,
        0x2F43_1806_AD2F_E478,
        0x2B4D_0099_3DFB_D7A7,
        0x2B83_2480_4FC1_DF0B,
    ];
    /// `(p + 3) / 8`.
    const P_PLUS_3_DIV_8: U256 = [
        0xFFFF_FFFF_FFFF_FFFE,
        0xFFFF_FFFF_FFFF_FFFF,
        0xFFFF_FFFF_FFFF_FFFF,
        0x0FFF_FFFF_FFFF_FFFF,
    ];

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct AffinePoint {
        pub x: U256,
        pub y: U256,
    }

    /// Extended twisted Edwards coordinates `(X, Y, Z, T)` with `x = X/Z, y = Y/Z, xy = T/Z`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct ExtendedPoint {
        pub x: U256,
        pub y: U256,
        pub z: U256,
        pub t: U256,
    }

    impl AffinePoint {
        pub const IDENTITY: Self = Self {
            x: U256_ZERO,
            y: U256_ONE,
        };

        #[inline]
        pub const fn generator() -> Self {
            Self { x: BX, y: BY }
        }

        pub fn is_on_curve(&self) -> bool {
            if !u256_lt(self.x, P) || !u256_lt(self.y, P) {
                return false;
            }
            let x2 = sq_mod(self.x, P);
            let y2 = sq_mod(self.y, P);
            let lhs = sub_mod(y2, x2, P);
            let rhs = add_mod(U256_ONE, mul_mod(D, mul_mod(x2, y2, P), P), P);
            lhs == rhs
        }

        pub fn to_extended(&self) -> ExtendedPoint {
            ExtendedPoint {
                x: self.x,
                y: self.y,
                z: U256_ONE,
                t: mul_mod(self.x, self.y, P),
            }
        }

        /// RFC 8032 compressed 32-byte encoding (`y || sign(x)`).
        pub fn compress(&self) -> [u8; 32] {
            let mut out = to_le_bytes(self.y);
            out[31] |= ((self.x[0] & 1) as u8) << 7;
            out
        }

        /// RFC 8032 decompression from 32-byte encoding.
        pub fn decompress(bytes: &[u8; 32]) -> Option<Self> {
            let sign = (bytes[31] >> 7) & 1;
            let mut y_bytes = *bytes;
            y_bytes[31] &= 0x7f;
            let y = from_le_bytes(&y_bytes);
            if !u256_lt(y, P) {
                return None;
            }
            let y2 = sq_mod(y, P);
            let u = sub_mod(y2, U256_ONE, P); // y^2 - 1
            let v = add_mod(mul_mod(D, y2, P), U256_ONE, P); // d*y^2 + 1
            let v_inv = inv_mod_prime(v, P)?;
            let x2 = mul_mod(u, v_inv, P);
            if u256_is_zero(x2) {
                if sign != 0 {
                    return None;
                }
                return Some(Self { x: U256_ZERO, y });
            }
            let mut x = pow_mod(x2, P_PLUS_3_DIV_8, P);
            if sq_mod(x, P) != x2 {
                x = mul_mod(x, SQRT_M1, P);
                if sq_mod(x, P) != x2 {
                    return None;
                }
            }
            if ((x[0] & 1) as u8) != sign {
                x = neg_mod(x, P);
            }
            Some(Self { x, y })
        }
    }

    impl ExtendedPoint {
        pub const IDENTITY: Self = Self {
            x: U256_ZERO,
            y: U256_ONE,
            z: U256_ONE,
            t: U256_ZERO,
        };

        pub fn to_affine(&self) -> AffinePoint {
            let z_inv = inv_mod_prime(self.z, P).unwrap();
            AffinePoint {
                x: mul_mod(self.x, z_inv, P),
                y: mul_mod(self.y, z_inv, P),
            }
        }

        /// Complete unified twisted Edwards addition (`a = -1`, Hisil-Wong-Carter-Dawson 2008).
        pub fn add(&self, other: &Self) -> Self {
            let a = mul_mod(sub_mod(self.y, self.x, P), sub_mod(other.y, other.x, P), P);
            let b = mul_mod(add_mod(self.y, self.x, P), add_mod(other.y, other.x, P), P);
            let c = mul_mod(mul_mod(self.t, D2, P), other.t, P);
            let z_prod = mul_mod(self.z, other.z, P);
            let d = add_mod(z_prod, z_prod, P);
            let e = sub_mod(b, a, P);
            let f = sub_mod(d, c, P);
            let g = add_mod(d, c, P);
            let h = add_mod(b, a, P);
            Self {
                x: mul_mod(e, f, P),
                y: mul_mod(g, h, P),
                z: mul_mod(f, g, P),
                t: mul_mod(e, h, P),
            }
        }

        #[inline]
        pub fn double(&self) -> Self {
            self.add(self)
        }

        pub fn scalar_mul(&self, k: U256) -> Self {
            let mut acc = Self::IDENTITY;
            for bit in (0..256).rev() {
                acc = acc.double();
                if get_bit(k, bit) {
                    acc = acc.add(self);
                }
            }
            acc
        }
    }

    #[inline]
    pub fn scalar_mul(pt: &AffinePoint, k: U256) -> AffinePoint {
        pt.to_extended().scalar_mul(k).to_affine()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn secp256k1_curve_arithmetic_and_ecdsa() {
        let pm1 = sub_mod(U256_ZERO, U256_ONE, secp256k1::P);
        let nm1 = sub_mod(U256_ZERO, U256_ONE, secp256k1::N);
        for &(a, b) in &[
            (pm1, pm1),
            (pm1, secp256k1::GLV_BETA),
            (secp256k1::GX, secp256k1::GY),
        ] {
            assert_eq!(
                secp256k1::mul_mod_k256_p_cpu(a, b),
                mul_mod(a, b, secp256k1::P)
            );
        }
        for &(a, b) in &[
            (nm1, nm1),
            (nm1, secp256k1::GLV_LAMBDA),
            (secp256k1::GX, secp256k1::GLV_LAMBDA),
        ] {
            assert_eq!(
                secp256k1::mul_mod_k256_n_cpu(a, b),
                mul_mod(a, b, secp256k1::N)
            );
        }
        let g = secp256k1::generator();
        assert!(secp256k1::is_on_curve(&g));
        // 2*G known vector for secp256k1:
        // x = C6047F9441ED7D6D3045406E95C07CD85C778E4B8CEF3CA7ABAC09B95C709EE5
        // y = 1AE168FEA63DC339A3C58419466CEAEEF7F632653266D0E1236431A950CFE52A
        let g2 = secp256k1::scalar_mul(&g, [2, 0, 0, 0]);
        assert!(secp256k1::is_on_curve(&g2));
        assert_eq!(
            to_be_bytes(g2.x),
            [
                0xc6, 0x04, 0x7f, 0x94, 0x41, 0xed, 0x7d, 0x6d, 0x30, 0x45, 0x40, 0x6e, 0x95, 0xc0,
                0x7c, 0xd8, 0x5c, 0x77, 0x8e, 0x4b, 0x8c, 0xef, 0x3c, 0xa7, 0xab, 0xac, 0x09, 0xb9,
                0x5c, 0x70, 0x9e, 0xe5,
            ]
        );
        assert_eq!(
            to_be_bytes(g2.y),
            [
                0x1a, 0xe1, 0x68, 0xfe, 0xa6, 0x3d, 0xc3, 0x39, 0xa3, 0xc5, 0x84, 0x19, 0x46, 0x6c,
                0xea, 0xee, 0xf7, 0xf6, 0x32, 0x65, 0x32, 0x66, 0xd0, 0xe1, 0x23, 0x64, 0x31, 0xa9,
                0x50, 0xcf, 0xe5, 0x2a,
            ]
        );
        // Sign & verify deterministic ECDSA signature on secp256k1
        let sk: U256 = [0x1234_5678_9abc_def1, 0x42, 0, 0];
        let pk = secp256k1::scalar_mul(&g, sk);
        let k: U256 = [0xfedc_ba98_7654_3211, 0x99, 0, 0];
        let msg_hash = crate::precompile::sha256(b"magnetar-secp256k1-test");
        let z = reduce_mod(from_be_bytes(&msg_hash), secp256k1::N);
        let r_pt = secp256k1::scalar_mul(&g, k);
        let r = reduce_mod(r_pt.x, secp256k1::N);
        let k_inv = inv_mod_prime(k, secp256k1::N).unwrap();
        let s = mul_mod(k_inv, add_mod(z, mul_mod(r, sk, secp256k1::N), secp256k1::N), secp256k1::N);
        let r_b = to_be_bytes(r);
        let s_b = to_be_bytes(s);
        assert!(secp256k1::ecdsa_verify_prehashed(&msg_hash, &r_b, &s_b, &pk));
        let slopes = secp256k1::generate_ecdsa_slope_hints(&msg_hash, &r_b, &s_b, &pk);
        let mut idx = 0usize;
        assert!(secp256k1::ecdsa_verify_prehashed_with_hints(&msg_hash, &r_b, &s_b, &pk, &mut || {
            let v = slopes[idx];
            idx += 1;
            v
        }));
        assert_eq!(idx, slopes.len());
        let mut bad_slopes = slopes.clone();
        bad_slopes[5][0] ^= 1;
        let mut bidx = 0usize;
        assert!(!secp256k1::ecdsa_verify_prehashed_with_hints(&msg_hash, &r_b, &s_b, &pk, &mut || {
            let v = bad_slopes[bidx];
            bidx += 1;
            v
        }));
        // Tamper 1 bit of msg_hash -> rejected
        let mut bad_msg = msg_hash;
        bad_msg[0] ^= 1;
        assert!(!secp256k1::ecdsa_verify_prehashed(&bad_msg, &r_b, &s_b, &pk));
    }

    #[test]
    fn p256_curve_arithmetic_and_ecdsa() {
        let g = p256::generator();
        assert!(p256::is_on_curve(&g));
        // 2*G known vector for NIST P-256:
        // x = 7CF27B188D034F7E8A52380304B51AC3C08969E277F21B35A60B48FC47669978
        // y = 07775510DB8ED040293D9AC69F7430DBBA7DADE63CE982299E04B79D227873D1
        let g2 = p256::scalar_mul(&g, [2, 0, 0, 0]);
        assert!(p256::is_on_curve(&g2));
        assert_eq!(
            to_be_bytes(g2.x),
            [
                0x7c, 0xf2, 0x7b, 0x18, 0x8d, 0x03, 0x4f, 0x7e, 0x8a, 0x52, 0x38, 0x03, 0x04, 0xb5,
                0x1a, 0xc3, 0xc0, 0x89, 0x69, 0xe2, 0x77, 0xf2, 0x1b, 0x35, 0xa6, 0x0b, 0x48, 0xfc,
                0x47, 0x66, 0x99, 0x78,
            ]
        );
        assert_eq!(
            to_be_bytes(g2.y),
            [
                0x07, 0x77, 0x55, 0x10, 0xdb, 0x8e, 0xd0, 0x40, 0x29, 0x3d, 0x9a, 0xc6, 0x9f, 0x74,
                0x30, 0xdb, 0xba, 0x7d, 0xad, 0xe6, 0x3c, 0xe9, 0x82, 0x29, 0x9e, 0x04, 0xb7, 0x9d,
                0x22, 0x78, 0x73, 0xd1,
            ]
        );
        // Sign & verify deterministic ECDSA signature on P-256
        let sk: U256 = [0x0102_0304_0506_0709, 0x77, 0, 0];
        let pk = p256::scalar_mul(&g, sk);
        let k: U256 = [0x9988_7766_5544_3321, 0x55, 0, 0];
        let msg_hash = crate::precompile::sha256(b"magnetar-p256-test");
        let z = reduce_mod(from_be_bytes(&msg_hash), p256::N);
        let r_pt = p256::scalar_mul(&g, k);
        let r = reduce_mod(r_pt.x, p256::N);
        let k_inv = inv_mod_prime(k, p256::N).unwrap();
        let s = mul_mod(k_inv, add_mod(z, mul_mod(r, sk, p256::N), p256::N), p256::N);
        let r_b = to_be_bytes(r);
        let s_b = to_be_bytes(s);
        assert!(p256::ecdsa_verify_prehashed(&msg_hash, &r_b, &s_b, &pk));
        let slopes = p256::generate_ecdsa_slope_hints(&msg_hash, &r_b, &s_b, &pk);
        let mut idx = 0usize;
        assert!(p256::ecdsa_verify_prehashed_with_hints(&msg_hash, &r_b, &s_b, &pk, &mut || {
            let v = slopes[idx];
            idx += 1;
            v
        }));
        assert_eq!(idx, slopes.len());
        let mut bad_slopes = slopes.clone();
        bad_slopes[10][0] ^= 1;
        let mut bidx = 0usize;
        assert!(!p256::ecdsa_verify_prehashed_with_hints(&msg_hash, &r_b, &s_b, &pk, &mut || {
            let v = bad_slopes[bidx];
            bidx += 1;
            v
        }));
        let mut bad_s = s_b;
        bad_s[31] ^= 1;
        assert!(!p256::ecdsa_verify_prehashed(&msg_hash, &r_b, &bad_s, &pk));
    }

    #[test]
    fn precomputed_generator_tables_match_runtime() {
        let g1 = secp256k1::generator();
        let phi_g1 = secp256k1::glv_phi(&g1);
        let neg_phi_g1 = phi_g1.neg(secp256k1::P);
        for jb in 0..4u64 {
            for ja in 0..4u64 {
                let idx = (ja | (jb << 2)) as usize;
                let a_pt = if ja == 0 {
                    ShortWeierstrassAffine::IDENTITY
                } else {
                    secp256k1::scalar_mul(&g1, [ja, 0, 0, 0])
                };
                let b_pp = if jb == 0 {
                    ShortWeierstrassAffine::IDENTITY
                } else {
                    secp256k1::scalar_mul(&phi_g1, [jb, 0, 0, 0])
                };
                let b_pm = if jb == 0 {
                    ShortWeierstrassAffine::IDENTITY
                } else {
                    secp256k1::scalar_mul(&neg_phi_g1, [jb, 0, 0, 0])
                };
                let exp_pp = a_pt
                    .to_jacobian()
                    .add(&b_pp.to_jacobian(), secp256k1::P, secp256k1::A)
                    .to_affine(secp256k1::P);
                let exp_pm = a_pt
                    .to_jacobian()
                    .add(&b_pm.to_jacobian(), secp256k1::P, secp256k1::A)
                    .to_affine(secp256k1::P);
                assert_eq!(secp256k1::TG_PP[idx], exp_pp, "TG_PP[{idx}] mismatch");
                assert_eq!(secp256k1::TG_PM[idx], exp_pm, "TG_PM[{idx}] mismatch");
                assert!(secp256k1::is_on_curve(&secp256k1::TG_PP[idx]));
                assert!(secp256k1::is_on_curve(&secp256k1::TG_PM[idx]));
            }
        }
        let g2 = p256::generator();
        assert_eq!(p256::TG_P256[0], ShortWeierstrassAffine::IDENTITY);
        for i in 1..16u64 {
            let exp = p256::scalar_mul(&g2, [i, 0, 0, 0]);
            assert_eq!(p256::TG_P256[i as usize], exp, "TG_P256[{i}] mismatch");
            assert!(p256::is_on_curve(&p256::TG_P256[i as usize]));
        }
    }

    #[test]
    fn ed25519_curve_arithmetic_compress_and_order() {
        let b = ed25519::AffinePoint::generator();
        assert!(b.is_on_curve());
        // Compress & decompress round-trip on B and 7*B
        let b_comp = b.compress();
        assert_eq!(ed25519::AffinePoint::decompress(&b_comp), Some(b));
        let b7 = ed25519::scalar_mul(&b, [7, 0, 0, 0]);
        assert!(b7.is_on_curve());
        let b7_comp = b7.compress();
        assert_eq!(ed25519::AffinePoint::decompress(&b7_comp), Some(b7));
        // L * B == identity (0, 1) proves exact group order & complete Edwards arithmetic!
        let lb = ed25519::scalar_mul(&b, ed25519::L);
        assert_eq!(lb, ed25519::AffinePoint::IDENTITY);
    }
}
