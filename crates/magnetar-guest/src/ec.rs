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

#[inline]
pub fn u256_ge(a: U256, b: U256) -> bool {
    let mut i = 3usize;
    loop {
        if a[i] != b[i] {
            return a[i] > b[i];
        }
        if i == 0 {
            return true;
        }
        i -= 1;
    }
}

#[inline]
pub fn u256_lt(a: U256, b: U256) -> bool {
    !u256_ge(a, b)
}

#[inline]
fn u256_add_carry(a: U256, b: U256) -> (U256, bool) {
    let mut out = [0u64; 4];
    let mut carry = 0u128;
    for i in 0..4 {
        let s = (a[i] as u128) + (b[i] as u128) + carry;
        out[i] = s as u64;
        carry = s >> 64;
    }
    (out, carry != 0)
}

#[inline]
fn u256_sub_borrow(a: U256, b: U256) -> (U256, bool) {
    let mut out = [0u64; 4];
    let mut borrow = 0u128;
    for i in 0..4 {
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
    (out, borrow != 0)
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

/// Modular inverse `a^(-1) mod p` for prime `p > 2` via Fermat's Little Theorem `a^(p-2) mod p`.
/// Returns `None` if `a mod p == 0`.
pub fn inv_mod_prime(a: U256, p: U256) -> Option<U256> {
    let a = reduce_mod(a, p);
    if u256_is_zero(a) {
        return None;
    }
    let exp = u256_sub_borrow(p, [2, 0, 0, 0]).0;
    Some(pow_mod(a, exp, p))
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

/// Jacobian projective point `(X, Y, Z)` representing `(X / Z^2, Y / Z^3)`; `Z == 0` is infinity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShortWeierstrassJacobian {
    pub x: U256,
    pub y: U256,
    pub z: U256,
}

impl ShortWeierstrassJacobian {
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

fn ecdsa_verify_short_weierstrass(
    p: U256,
    n: U256,
    a: U256,
    b: U256,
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
    let p1 = g.to_jacobian().scalar_mul(u1, p, a);
    let p2 = pubkey.to_jacobian().scalar_mul(u2, p, a);
    let pt = p1.add(&p2, p, a).to_affine(p);
    if pt.infinity {
        return false;
    }
    reduce_mod(pt.x, n) == r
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

    #[inline]
    pub fn ecdsa_verify_prehashed(
        msg_hash: &[u8; 32],
        r: &[u8; 32],
        s: &[u8; 32],
        pubkey: &AffinePoint,
    ) -> bool {
        ecdsa_verify_short_weierstrass(P, N, A, B, generator(), msg_hash, r, s, pubkey)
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

    #[inline]
    pub fn ecdsa_verify_prehashed(
        msg_hash: &[u8; 32],
        r: &[u8; 32],
        s: &[u8; 32],
        pubkey: &AffinePoint,
    ) -> bool {
        ecdsa_verify_short_weierstrass(P, N, A, B, generator(), msg_hash, r, s, pubkey)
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
        let mut bad_s = s_b;
        bad_s[31] ^= 1;
        assert!(!p256::ecdsa_verify_prehashed(&msg_hash, &r_b, &bad_s, &pk));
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
