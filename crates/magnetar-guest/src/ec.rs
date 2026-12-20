//! 256-bit modular arithmetic and elliptic-curve primitives (`secp256k1`, `p256`, `ed25519`)
//! accelerated by MagnetarVM's `SYS_UINT256_MODMUL` (`0x0109`) precompile.
//!
//! All field and scalar multiplications execute through [`crate::precompile::uint256_modmul`],
//! allowing `#![no_std]` guest programs to verify secp256k1/P-256 ECDSA signatures and perform
//! Ed25519 curve arithmetic with ~200x fewer RV64 cycles than software big-integer multiplication.

use crate::precompile::uint256_modmul;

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

/// `a^2 mod m` backed by `SYS_UINT256_MODMUL`.
#[inline]
pub fn sq_mod(a: U256, m: U256) -> U256 {
    uint256_modmul(a, a, m)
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
    if pt.infinity || u256_is_zero(pt.y) {
        return Some(ShortWeierstrassAffine::IDENTITY);
    }
    if !u256_lt(lambda, p) {
        return None;
    }
    let x2 = sq_mod(pt.x, p);
    let mut num = add_mod(add_mod(x2, x2, p), x2, p);
    if !a_is_zero {
        num = add_mod(num, a, p);
    }
    let den = add_mod(pt.y, pt.y, p);
    if mul_mod(lambda, den, p) != num {
        return None;
    }
    let l2 = sq_mod(lambda, p);
    let x3 = sub_mod(l2, add_mod(pt.x, pt.x, p), p);
    let y3 = sub_mod(mul_mod(lambda, sub_mod(pt.x, x3, p), p), pt.y, p);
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
    if p1.infinity {
        return Some(*p2);
    }
    if p2.infinity {
        return Some(*p1);
    }
    if p1.x == p2.x {
        if p1.y == p2.y {
            let lambda = next_slope();
            return affine_double_hint(p1, p, a, a_is_zero, lambda);
        } else {
            return Some(ShortWeierstrassAffine::IDENTITY);
        }
    }
    let lambda = next_slope();
    if !u256_lt(lambda, p) {
        return None;
    }
    let dx = sub_mod(p2.x, p1.x, p);
    let dy = sub_mod(p2.y, p1.y, p);
    if mul_mod(lambda, dx, p) != dy {
        return None;
    }
    let l2 = sq_mod(lambda, p);
    let x3 = sub_mod(sub_mod(l2, p1.x, p), p2.x, p);
    let y3 = sub_mod(mul_mod(lambda, sub_mod(p1.x, x3, p), p), p1.y, p);
    Some(ShortWeierstrassAffine::new(x3, y3))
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

/// Fast 4-bit windowed Shamir MSM `u1*G + u2*Q` in affine coordinates with verified slope hints.
fn msm2_window4_affine_hint(
    tg: &[ShortWeierstrassAffine; 16],
    q: &ShortWeierstrassAffine,
    u1: U256,
    u2: U256,
    p: U256,
    a: U256,
    a_is_zero: bool,
    next_slope: &mut (impl FnMut() -> U256 + ?Sized),
) -> Option<ShortWeierstrassAffine> {
    let mut tq = [ShortWeierstrassAffine::IDENTITY; 16];
    tq[1] = *q;
    for i in 2..16 {
        if (i & 1) == 0 {
            let s = next_slope();
            tq[i] = affine_double_hint(&tq[i / 2], p, a, a_is_zero, s)?;
        } else {
            tq[i] = affine_add_hint(&tq[i - 1], q, p, a, a_is_zero, next_slope)?;
        }
    }
    let mut acc = ShortWeierstrassAffine::IDENTITY;
    for w in (0..64).rev() {
        if !acc.infinity {
            for _ in 0..4 {
                let s = next_slope();
                acc = affine_double_hint(&acc, p, a, a_is_zero, s)?;
            }
        }
        let d1 = ((u1[w >> 4] >> ((w & 15) * 4)) & 0xf) as usize;
        let d2 = ((u2[w >> 4] >> ((w & 15) * 4)) & 0xf) as usize;
        if d1 != 0 {
            acc = affine_add_hint(&acc, &tg[d1], p, a, a_is_zero, next_slope)?;
        }
        if d2 != 0 {
            acc = affine_add_hint(&acc, &tq[d2], p, a, a_is_zero, next_slope)?;
        }
    }
    Some(acc)
}

/// Host/hint-generator counterpart of `msm2_window4_affine_hint`.
#[allow(clippy::too_many_arguments)]
fn gen_msm2_window4_slopes(
    tg: &[ShortWeierstrassAffine; 16],
    q: &ShortWeierstrassAffine,
    u1: U256,
    u2: U256,
    p: U256,
    a: U256,
    a_is_zero: bool,
    slopes: &mut alloc::vec::Vec<U256>,
) {
    let push_add = |p1: &ShortWeierstrassAffine,
                    p2: &ShortWeierstrassAffine,
                    sl: &mut alloc::vec::Vec<U256>|
     -> ShortWeierstrassAffine {
        if p1.infinity {
            return *p2;
        }
        if p2.infinity {
            return *p1;
        }
        if p1.x == p2.x {
            if p1.y == p2.y {
                let s = affine_double_slope(p1, p, a, a_is_zero);
                sl.push(s);
                affine_double_hint(p1, p, a, a_is_zero, s).unwrap()
            } else {
                ShortWeierstrassAffine::IDENTITY
            }
        } else {
            let s = affine_add_slope(p1, p2, p);
            sl.push(s);
            affine_add_hint(p1, p2, p, a, a_is_zero, &mut || s).unwrap()
        }
    };
    let mut tq = [ShortWeierstrassAffine::IDENTITY; 16];
    tq[1] = *q;
    for i in 2..16 {
        if (i & 1) == 0 {
            let s = affine_double_slope(&tq[i / 2], p, a, a_is_zero);
            slopes.push(s);
            tq[i] = affine_double_hint(&tq[i / 2], p, a, a_is_zero, s).unwrap();
        } else {
            tq[i] = push_add(&tq[i - 1], q, slopes);
        }
    }
    let mut acc = ShortWeierstrassAffine::IDENTITY;
    for w in (0..64).rev() {
        if !acc.infinity {
            for _ in 0..4 {
                let s = affine_double_slope(&acc, p, a, a_is_zero);
                slopes.push(s);
                acc = affine_double_hint(&acc, p, a, a_is_zero, s).unwrap();
            }
        }
        let d1 = ((u1[w >> 4] >> ((w & 15) * 4)) & 0xf) as usize;
        let d2 = ((u2[w >> 4] >> ((w & 15) * 4)) & 0xf) as usize;
        if d1 != 0 {
            acc = push_add(&acc, &tg[d1], slopes);
        }
        if d2 != 0 {
            acc = push_add(&acc, &tq[d2], slopes);
        }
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

    #[inline]
    pub fn glv_phi(pt: &AffinePoint) -> AffinePoint {
        if pt.infinity {
            *pt
        } else {
            AffinePoint::new(mul_mod(GLV_BETA, pt.x, P), pt.y)
        }
    }

    #[inline]
    fn get_2bit(k: U256, w: usize) -> usize {
        let bit = w * 2;
        if bit >= 128 {
            (k[2] & 0x3) as usize
        } else if bit >= 64 {
            ((k[1] >> (bit - 64)) & 0x3) as usize
        } else {
            ((k[0] >> bit) & 0x3) as usize
        }
    }

    /// Precomputed `ja * G + jb * phi(G)` indexed by `ja | (jb << 2)`.
    pub const TG_PP: [AffinePoint; 16] = [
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
    pub const TG_PM: [AffinePoint; 16] = [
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

    fn msm2_glv_affine_hint(
        q: &AffinePoint,
        u1: U256,
        u2: U256,
        next_slope: &mut impl FnMut() -> U256,
    ) -> Option<AffinePoint> {
        let (n1, k1, n2, k2) = glv_split(u1);
        let (n3, k3, n4, k4) = glv_split(u2);

        let tg = if n1 == n2 { &TG_PP } else { &TG_PM };
        let q1 = if n3 { q.neg(P) } else { *q };
        let q2_base = glv_phi(q);
        let q2 = if n4 { q2_base.neg(P) } else { q2_base };

        let build_tbl = |b1: &AffinePoint, b2: &AffinePoint, ns: &mut dyn FnMut() -> U256| -> Option<[AffinePoint; 16]> {
            let mut t = [AffinePoint::IDENTITY; 16];
            t[1] = *b1;
            let s = ns();
            t[2] = affine_double_hint(b1, P, A, true, s)?;
            t[3] = affine_add_hint(&t[2], b1, P, A, true, &mut *ns)?;
            t[4] = *b2;
            let s = ns();
            t[8] = affine_double_hint(b2, P, A, true, s)?;
            t[12] = affine_add_hint(&t[8], b2, P, A, true, &mut *ns)?;
            for jb in 1..4 {
                for ja in 1..4 {
                    t[ja | (jb << 2)] = affine_add_hint(&t[ja], &t[jb << 2], P, A, true, &mut *ns)?;
                }
            }
            Some(t)
        };
        let tq = build_tbl(&q1, &q2, next_slope)?;

        let mut acc = AffinePoint::IDENTITY;
        for w in (0..65).rev() {
            if !acc.infinity {
                for _ in 0..2 {
                    let s = next_slope();
                    acc = affine_double_hint(&acc, P, A, true, s)?;
                }
            }
            let ig = get_2bit(k1, w) | (get_2bit(k2, w) << 2);
            let iq = get_2bit(k3, w) | (get_2bit(k4, w) << 2);
            if ig != 0 {
                let pt_g = if n1 { tg[ig].neg(P) } else { tg[ig] };
                acc = affine_add_hint(&acc, &pt_g, P, A, true, next_slope)?;
            }
            if iq != 0 {
                acc = affine_add_hint(&acc, &tq[iq], P, A, true, next_slope)?;
            }
        }
        Some(acc)
    }

    /// Generate exact affine slope hints (first entry = `s^-1 mod N`) for [`ecdsa_verify_prehashed_with_hints`].
    pub fn generate_ecdsa_slope_hints(
        msg_hash: &[u8; 32],
        r_bytes: &[u8; 32],
        s_bytes: &[u8; 32],
        pubkey: &AffinePoint,
    ) -> alloc::vec::Vec<U256> {
        let mut slopes = alloc::vec::Vec::with_capacity(280);
        let r = from_be_bytes(r_bytes);
        let s = from_be_bytes(s_bytes);
        if pubkey.infinity || !pubkey.is_on_curve(P, A, B) || u256_is_zero(r) || !u256_lt(r, N) || u256_is_zero(s) || !u256_lt(s, N) {
            return slopes;
        }
        let z = reduce_mod(from_be_bytes(msg_hash), N);
        let w = match inv_mod_prime(s, N) {
            Some(w) => w,
            None => return slopes,
        };
        slopes.push(w);
        let u1 = mul_mod(z, w, N);
        let u2 = mul_mod(r, w, N);
        let (n1, k1, n2, k2) = glv_split(u1);
        let (n3, k3, n4, k4) = glv_split(u2);
        let tg = if n1 == n2 { &TG_PP } else { &TG_PM };
        let q1 = if n3 { pubkey.neg(P) } else { *pubkey };
        let q2_base = glv_phi(pubkey);
        let q2 = if n4 { q2_base.neg(P) } else { q2_base };

        let push_add = |p1: &AffinePoint,
                        p2: &AffinePoint,
                        sl: &mut alloc::vec::Vec<U256>|
         -> AffinePoint {
            if p1.infinity {
                return *p2;
            }
            if p2.infinity {
                return *p1;
            }
            if p1.x == p2.x {
                if p1.y == p2.y {
                    let s = affine_double_slope(p1, P, A, true);
                    sl.push(s);
                    affine_double_hint(p1, P, A, true, s).unwrap()
                } else {
                    AffinePoint::IDENTITY
                }
            } else {
                let s = affine_add_slope(p1, p2, P);
                sl.push(s);
                affine_add_hint(p1, p2, P, A, true, &mut || s).unwrap()
            }
        };
        let build_tbl = |b1: &AffinePoint,
                         b2: &AffinePoint,
                         sl: &mut alloc::vec::Vec<U256>|
         -> [AffinePoint; 16] {
            let mut t = [AffinePoint::IDENTITY; 16];
            t[1] = *b1;
            let s = affine_double_slope(b1, P, A, true);
            sl.push(s);
            t[2] = affine_double_hint(b1, P, A, true, s).unwrap();
            t[3] = push_add(&t[2], b1, sl);
            t[4] = *b2;
            let s = affine_double_slope(b2, P, A, true);
            sl.push(s);
            t[8] = affine_double_hint(b2, P, A, true, s).unwrap();
            t[12] = push_add(&t[8], b2, sl);
            for jb in 1..4 {
                for ja in 1..4 {
                    t[ja | (jb << 2)] = push_add(&t[ja], &t[jb << 2], sl);
                }
            }
            t
        };
        let tq = build_tbl(&q1, &q2, &mut slopes);

        let mut acc = AffinePoint::IDENTITY;
        for w in (0..65).rev() {
            if !acc.infinity {
                for _ in 0..2 {
                    let s = affine_double_slope(&acc, P, A, true);
                    slopes.push(s);
                    acc = affine_double_hint(&acc, P, A, true, s).unwrap();
                }
            }
            let ig = get_2bit(k1, w) | (get_2bit(k2, w) << 2);
            let iq = get_2bit(k3, w) | (get_2bit(k4, w) << 2);
            if ig != 0 {
                let pt_g = if n1 { tg[ig].neg(P) } else { tg[ig] };
                acc = push_add(&acc, &pt_g, &mut slopes);
            }
            if iq != 0 {
                acc = push_add(&acc, &tq[iq], &mut slopes);
            }
        }
        slopes
    }

    /// Ultra-fast sound ECDSA verification using prover-supplied `s^-1` + affine slopes (`~920` modmuls).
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
        if pubkey.infinity || !pubkey.is_on_curve(P, A, B) {
            return false;
        }
        let r = from_be_bytes(r_bytes);
        let s = from_be_bytes(s_bytes);
        if u256_is_zero(r) || !u256_lt(r, N) || u256_is_zero(s) || !u256_lt(s, N) {
            return false;
        }
        let z = reduce_mod(from_be_bytes(msg_hash), N);
        let w = next_slope();
        if u256_is_zero(w) || !u256_lt(w, N) || mul_mod(s, w, N) != U256_ONE {
            return false;
        }
        let u1 = mul_mod(z, w, N);
        let u2 = mul_mod(r, w, N);
        let pt = match msm2_glv_affine_hint(pubkey, u1, u2, next_slope) {
            Some(pt) => pt,
            None => return false,
        };
        if pt.infinity {
            return false;
        }
        reduce_mod(pt.x, N) == r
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
    pub const TG_P256: [AffinePoint; 16] = [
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

    /// Generate exact affine slope hints (first entry = `s^-1 mod N`) for [`ecdsa_verify_prehashed_with_hints`].
    pub fn generate_ecdsa_slope_hints(
        msg_hash: &[u8; 32],
        r_bytes: &[u8; 32],
        s_bytes: &[u8; 32],
        pubkey: &AffinePoint,
    ) -> alloc::vec::Vec<U256> {
        let mut slopes = alloc::vec::Vec::with_capacity(420);
        let r = from_be_bytes(r_bytes);
        let s = from_be_bytes(s_bytes);
        if pubkey.infinity || !pubkey.is_on_curve(P, A, B) || u256_is_zero(r) || !u256_lt(r, N) || u256_is_zero(s) || !u256_lt(s, N) {
            return slopes;
        }
        let z = reduce_mod(from_be_bytes(msg_hash), N);
        let w = match inv_mod_prime(s, N) {
            Some(w) => w,
            None => return slopes,
        };
        slopes.push(w);
        let u1 = mul_mod(z, w, N);
        let u2 = mul_mod(r, w, N);
        gen_msm2_window4_slopes(&TG_P256, pubkey, u1, u2, P, A, false, &mut slopes);
        slopes
    }

    /// Ultra-fast sound P-256 ECDSA verification using prover-supplied `s^-1` + affine slopes.
    pub fn ecdsa_verify_prehashed_with_hints(
        msg_hash: &[u8; 32],
        r_bytes: &[u8; 32],
        s_bytes: &[u8; 32],
        pubkey: &AffinePoint,
        next_slope: &mut (impl FnMut() -> U256 + ?Sized),
    ) -> bool {
        if pubkey.infinity || !pubkey.is_on_curve(P, A, B) {
            return false;
        }
        let r = from_be_bytes(r_bytes);
        let s = from_be_bytes(s_bytes);
        if u256_is_zero(r) || !u256_lt(r, N) || u256_is_zero(s) || !u256_lt(s, N) {
            return false;
        }
        let z = reduce_mod(from_be_bytes(msg_hash), N);
        let w = next_slope();
        if u256_is_zero(w) || !u256_lt(w, N) || mul_mod(s, w, N) != U256_ONE {
            return false;
        }
        let u1 = mul_mod(z, w, N);
        let u2 = mul_mod(r, w, N);
        let pt = match msm2_window4_affine_hint(&TG_P256, pubkey, u1, u2, P, A, false, next_slope) {
            Some(pt) => pt,
            None => return false,
        };
        if pt.infinity {
            return false;
        }
        reduce_mod(pt.x, N) == r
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
