use core::fmt::{Debug, Display};
use core::ops::{
    Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Rem, RemAssign, Sub, SubAssign,
};

use serde::{Deserialize, Serialize};

use super::{ComplexConjugate, FieldExpOps};
use crate::core::fields::m31::M31;
use crate::{impl_extension_field, impl_field};
pub const P2: u64 = 4611686014132420609; // (2 ** 31 - 1) ** 2

/// Complex extension field of M31.
/// Equivalent to M31\[x\] over (x^2 + 1) as the irreducible polynomial.
/// Represented as (a, b) of a + bi.
#[derive(Copy, Clone, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Deserialize, Serialize)]
pub struct CM31(pub M31, pub M31);

impl_field!(CM31, P2);
impl_extension_field!(CM31, M31);

impl CM31 {
    pub const fn from_u32_unchecked(a: u32, b: u32) -> CM31 {
        Self(M31::from_u32_unchecked(a), M31::from_u32_unchecked(b))
    }

    pub const fn from_m31(a: M31, b: M31) -> CM31 {
        Self(a, b)
    }
}

impl Display for CM31 {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{} + {}i", self.0, self.1)
    }
}

impl Debug for CM31 {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{} + {}i", self.0, self.1)
    }
}

impl Mul for CM31 {
    type Output = Self;

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self::Output {
        // (a + bi) * (c + di) = (ac - bd) + (ad + bc)i.
        #[cfg(target_arch = "riscv64")]
        {
            let a0 = self.0 .0 as u64;
            let a1 = self.1 .0 as u64;
            let b0 = rhs.0 .0 as u64;
            let b1 = rhs.1 .0 as u64;
            let a_w = [a0 | (a1 << 32), a0 | (a1 << 32), 0, 0];
            let b_w = [b0 | (b1 << 32), b1 | (b0 << 32), 0, 0];
            let mut o_w = [0u64; 4];
            crate::core::fields::m31::sys_m31_mul8_words(&mut o_w, &a_w, &b_w);
            let p0 = M31::from_u32_unchecked(o_w[0] as u32);
            let p1 = M31::from_u32_unchecked((o_w[0] >> 32) as u32);
            let p2 = M31::from_u32_unchecked(o_w[1] as u32);
            let p3 = M31::from_u32_unchecked((o_w[1] >> 32) as u32);
            Self(p0 - p1, p2 + p3)
        }
        #[cfg(not(target_arch = "riscv64"))]
        {
            Self(
                self.0 * rhs.0 - self.1 * rhs.1,
                self.0 * rhs.1 + self.1 * rhs.0,
            )
        }
    }
}

impl Mul<M31> for CM31 {
    type Output = Self;

    #[inline(always)]
    fn mul(self, rhs: M31) -> Self::Output {
        #[cfg(target_arch = "riscv64")]
        {
            let a_w = [(self.0 .0 as u64) | ((self.1 .0 as u64) << 32), 0, 0, 0];
            let s = rhs.0 as u64;
            let b_w = [s | (s << 32), 0, 0, 0];
            let mut o_w = [0u64; 4];
            crate::core::fields::m31::sys_m31_mul8_words(&mut o_w, &a_w, &b_w);
            Self(
                M31::from_u32_unchecked(o_w[0] as u32),
                M31::from_u32_unchecked((o_w[0] >> 32) as u32),
            )
        }
        #[cfg(not(target_arch = "riscv64"))]
        {
            Self(self.0 * rhs, self.1 * rhs)
        }
    }
}

impl TryInto<M31> for CM31 {
    type Error = ();

    fn try_into(self) -> Result<M31, Self::Error> {
        if self.1 != M31::zero() {
            return Err(());
        }
        Ok(self.0)
    }
}

impl FieldExpOps for CM31 {
    fn inverse(&self) -> Self {
        assert!(!self.is_zero(), "0 has no inverse");
        // 1 / (a + bi) = (a - bi) / (a^2 + b^2).
        Self(self.0, -self.1) * (self.0.square() + self.1.square()).inverse()
    }
}

#[cfg(test)]
#[macro_export]
macro_rules! cm31 {
    ($m0:expr, $m1:expr) => {
        CM31::from_u32_unchecked($m0, $m1)
    };
}

#[cfg(test)]
mod tests {
    use super::CM31;
    use crate::core::fields::m31::P;
    use crate::core::fields::FieldExpOps;
    use crate::m31;

    #[test]
    fn test_inverse() {
        let cm = cm31!(1, 2);
        let cm_inv = cm.inverse();
        assert_eq!(cm * cm_inv, cm31!(1, 0));
    }

    #[test]
    fn test_ops() {
        let cm0 = cm31!(1, 2);
        let cm1 = cm31!(4, 5);
        let m = m31!(8);
        let cm = CM31::from(m);
        let cm0_x_cm1 = cm31!(P - 6, 13);

        assert_eq!(cm0 + cm1, cm31!(5, 7));
        assert_eq!(cm1 + m, cm1 + cm);
        assert_eq!(cm0 * cm1, cm0_x_cm1);
        assert_eq!(cm1 * m, cm1 * cm);
        assert_eq!(-cm0, cm31!(P - 1, P - 2));
        assert_eq!(cm0 - cm1, cm31!(P - 3, P - 3));
        assert_eq!(cm1 - m, cm1 - cm);
        assert_eq!(cm0_x_cm1 / cm1, cm31!(1, 2));
        assert_eq!(cm1 / m, cm1 / cm);
    }
}
