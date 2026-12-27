// SPDX-License-Identifier: MIT OR Apache-2.0
pragma solidity ^0.8.24;

/// @title GF128Lib
/// @notice Pure binary-field arithmetic over `GF(2^128) = F_2[X]/(X^128 + X^7 + X^2 + X + 1)` (`0x87`)
///         and its quadratic tower `GF(2^256) = GF(2^128)[Y]/(Y^2 + Y + X^127)` in EVM Yul.
/// @dev Canonical EVM `uint256` / `bytes32` encoding of `z = lo + hi * Y in GF(2^256)`:
///      `z = (uint256(hi) << 128) | uint256(lo)`. Zero elliptic curves, zero prime-field moduli.
library GF128Lib {
    uint256 internal constant MASK_128 = 0xffffffffffffffffffffffffffffffff;

    /// @notice Exact 16-bit carryless polynomial multiplication `a(X) * b(X)` (`31`-bit output)
    ///         via stride-5 Kronecker substitution into a single 256-bit integer `mul` opcode.
    /// @dev Each 5-bit slot holds `<= 16 < 2^5`, guaranteeing zero carry spillover across slots
    ///      (formally machine-checked in `formal/MagnetarFormal/Field.lean`: `kronecker16_stride5_mul_eq_clmul`).
    function clmul16Stride5(uint256 a, uint256 b) internal pure returns (uint256 out) {
        assembly ("memory-safe") {
            a := and(a, 0xffff)
            b := and(b, 0xffff)

            // Spread 16 bits -> 76 bits at stride 5 (`0, 5, 10, ..., 75`)
            a := and(or(a, shl(32, a)), 0x0000ff00000000ff)
            a := and(or(a, shl(16, a)), 0xf0000f0000f0000f)
            a := and(or(a, shl(8, a)), 0x00c0300c0300c0300c03)
            a := and(or(a, shl(4, a)), 0x08421084210842108421)

            b := and(or(b, shl(32, b)), 0x0000ff00000000ff)
            b := and(or(b, shl(16, b)), 0xf0000f0000f0000f)
            b := and(or(b, shl(8, b)), 0x00c0300c0300c0300c03)
            b := and(or(b, shl(4, b)), 0x08421084210842108421)

            // Single integer `mul` + parity mask at bits `0, 5, 10, ..., 150`
            let p := and(mul(a, b), 0x0842108421084210842108421084210842108421)

            // Compact 31 parity bits back to bits `0..30`
            p := and(or(p, shr(4, p)), 0x00c0300c0300c0300c0300c0300c0300c0300c03)
            p := and(or(p, shr(8, p)), 0x0000f0000f0000f0000f0000f0000f0000f0000f)
            p := and(or(p, shr(16, p)), 0x00000000ff00000000ff00000000ff00000000ff)
            p := and(or(p, shr(32, p)), 0xffff0000000000000000ffff)
            out := and(or(p, shr(64, p)), 0x7fffffff)
        }
    }

    /// @notice Reference 128-bit `GF(2^128)` multiplication built purely from `clmul16Stride5`
    ///         (8x8 stride-5 Kronecker accumulation + `X^128 = 0x87` reduction).
    function gf128MulStride5(uint128 a, uint128 b) internal pure returns (uint128 c) {
        assembly ("memory-safe") {
            function spread16(v) -> s {
                s := and(v, 0xffff)
                s := and(or(s, shl(32, s)), 0x0000ff00000000ff)
                s := and(or(s, shl(16, s)), 0xf0000f0000f0000f)
                s := and(or(s, shl(8, s)), 0x00c0300c0300c0300c03)
                s := and(or(s, shl(4, s)), 0x08421084210842108421)
            }
            function compact31(p) -> r {
                p := and(or(p, shr(4, p)), 0x00c0300c0300c0300c0300c0300c0300c0300c03)
                p := and(or(p, shr(8, p)), 0x0000f0000f0000f0000f0000f0000f0000f0000f)
                p := and(or(p, shr(16, p)), 0x00000000ff00000000ff00000000ff00000000ff)
                p := and(or(p, shr(32, p)), 0xffff0000000000000000ffff)
                r := and(or(p, shr(64, p)), 0x7fffffff)
            }

            let m5 := 0x0842108421084210842108421084210842108421
            let m128 := 0xffffffffffffffffffffffffffffffff
            let av := and(a, m128)
            let bv := and(b, m128)

            // Store `sa[0..7]` and `sb[0..7]` in scratch space (save & restore free memory pointer safe: use `mload(0x40)`)
            let mem := mload(0x40)
            for { let i := 0 } lt(i, 8) { i := add(i, 1) } {
                mstore(add(mem, shl(5, i)), spread16(shr(shl(4, i), av)))
                mstore(add(mem, add(0x100, shl(5, i))), spread16(shr(shl(4, i), bv)))
            }

            let prod := 0
            for { let d := 0 } lt(d, 15) { d := add(d, 1) } {
                let acc := 0
                let iStart := 0
                if gt(d, 7) { iStart := sub(d, 7) }
                let iEnd := d
                if gt(iEnd, 7) { iEnd := 7 }
                for { let i := iStart } lt(i, add(iEnd, 1)) { i := add(i, 1) } {
                    let j := sub(d, i)
                    let sa := mload(add(mem, shl(5, i)))
                    let sb := mload(add(mem, add(0x100, shl(5, j))))
                    acc := xor(acc, and(mul(sa, sb), m5))
                }
                prod := xor(prod, shl(shl(4, d), compact31(acc)))
            }

            // Reduce 255-bit `prod` modulo `X^128 + X^7 + X^2 + X + 1` (`0x87`)
            let lo := and(prod, m128)
            let hi := shr(128, prod)
            let hiTop := shr(121, hi) // top 7 bits (`121..127`) that overflow 128 bits when shifted by 7
            let hiLo := and(hi, 0x01ffffffffffffffffffffffffffffff)
            let red1 := xor(xor(hiLo, shl(1, hiLo)), xor(shl(2, hiLo), shl(7, hiLo)))
            let topShift := shl(121, hiTop)
            let redTopLo := and(
                xor(xor(topShift, shl(1, topShift)), xor(shl(2, topShift), shl(7, topShift))),
                m128
            )
            // Overflow bits `>= 128` from `hiTop * 0x87` at bit `121`:
            let ov := shr(7, xor(xor(hiTop, shl(1, hiTop)), xor(shl(2, hiTop), shl(7, hiTop))))
            let redOv := xor(xor(ov, shl(1, ov)), xor(shl(2, ov), shl(7, ov)))
            c := and(xor(xor(lo, red1), xor(redTopLo, redOv)), m128)
        }
    }

    /// @notice High-speed 4-bit windowed `GF(2^128)` multiplication (`~650 gas`, bit-exact with `gf128MulStride5`).
    function gf128Mul(uint128 a, uint128 b) internal pure returns (uint128 c) {
        assembly ("memory-safe") {
            let m := 0xffffffffffffffffffffffffffffffff
            let av := and(a, m)
            let bv := and(b, m)
            if and(iszero(iszero(av)), iszero(iszero(bv))) {
                let scratch := mload(0x40)
                let b1 := bv
                let b2 := and(xor(shl(1, b1), mul(shr(127, b1), 0x87)), m)
                let b4 := and(xor(shl(1, b2), mul(shr(127, b2), 0x87)), m)
                let b8 := and(xor(shl(1, b4), mul(shr(127, b4), 0x87)), m)
                let b3 := xor(b1, b2)
                let b5 := xor(b1, b4)
                let b6 := xor(b2, b4)
                let b7 := xor(b3, b4)

                mstore(scratch, 0)
                mstore(add(scratch, 0x20), b1)
                mstore(add(scratch, 0x40), b2)
                mstore(add(scratch, 0x60), b3)
                mstore(add(scratch, 0x80), b4)
                mstore(add(scratch, 0xa0), b5)
                mstore(add(scratch, 0xc0), b6)
                mstore(add(scratch, 0xe0), b7)
                mstore(add(scratch, 0x100), b8)
                mstore(add(scratch, 0x120), xor(b1, b8))
                mstore(add(scratch, 0x140), xor(b2, b8))
                mstore(add(scratch, 0x160), xor(b3, b8))
                mstore(add(scratch, 0x180), xor(b4, b8))
                mstore(add(scratch, 0x1a0), xor(b5, b8))
                mstore(add(scratch, 0x1c0), xor(b6, b8))
                mstore(add(scratch, 0x1e0), xor(b7, b8))

                let accHi := mload(add(scratch, and(shr(119, av), 0x1e0)))
                accHi := xor(shl(4, accHi), mload(add(scratch, and(shr(115, av), 0x1e0))))
                accHi := xor(shl(4, accHi), mload(add(scratch, and(shr(111, av), 0x1e0))))
                accHi := xor(shl(4, accHi), mload(add(scratch, and(shr(107, av), 0x1e0))))
                accHi := xor(shl(4, accHi), mload(add(scratch, and(shr(103, av), 0x1e0))))
                accHi := xor(shl(4, accHi), mload(add(scratch, and(shr(99, av), 0x1e0))))
                accHi := xor(shl(4, accHi), mload(add(scratch, and(shr(95, av), 0x1e0))))
                accHi := xor(shl(4, accHi), mload(add(scratch, and(shr(91, av), 0x1e0))))
                accHi := xor(shl(4, accHi), mload(add(scratch, and(shr(87, av), 0x1e0))))
                accHi := xor(shl(4, accHi), mload(add(scratch, and(shr(83, av), 0x1e0))))
                accHi := xor(shl(4, accHi), mload(add(scratch, and(shr(79, av), 0x1e0))))
                accHi := xor(shl(4, accHi), mload(add(scratch, and(shr(75, av), 0x1e0))))
                accHi := xor(shl(4, accHi), mload(add(scratch, and(shr(71, av), 0x1e0))))
                accHi := xor(shl(4, accHi), mload(add(scratch, and(shr(67, av), 0x1e0))))
                accHi := xor(shl(4, accHi), mload(add(scratch, and(shr(63, av), 0x1e0))))
                accHi := xor(shl(4, accHi), mload(add(scratch, and(shr(59, av), 0x1e0))))

                let accLo := mload(add(scratch, and(shr(55, av), 0x1e0)))
                accLo := xor(shl(4, accLo), mload(add(scratch, and(shr(51, av), 0x1e0))))
                accLo := xor(shl(4, accLo), mload(add(scratch, and(shr(47, av), 0x1e0))))
                accLo := xor(shl(4, accLo), mload(add(scratch, and(shr(43, av), 0x1e0))))
                accLo := xor(shl(4, accLo), mload(add(scratch, and(shr(39, av), 0x1e0))))
                accLo := xor(shl(4, accLo), mload(add(scratch, and(shr(35, av), 0x1e0))))
                accLo := xor(shl(4, accLo), mload(add(scratch, and(shr(31, av), 0x1e0))))
                accLo := xor(shl(4, accLo), mload(add(scratch, and(shr(27, av), 0x1e0))))
                accLo := xor(shl(4, accLo), mload(add(scratch, and(shr(23, av), 0x1e0))))
                accLo := xor(shl(4, accLo), mload(add(scratch, and(shr(19, av), 0x1e0))))
                accLo := xor(shl(4, accLo), mload(add(scratch, and(shr(15, av), 0x1e0))))
                accLo := xor(shl(4, accLo), mload(add(scratch, and(shr(11, av), 0x1e0))))
                accLo := xor(shl(4, accLo), mload(add(scratch, and(shr(7, av), 0x1e0))))
                accLo := xor(shl(4, accLo), mload(add(scratch, and(shr(3, av), 0x1e0))))
                accLo := xor(shl(4, accLo), mload(add(scratch, and(shl(1, av), 0x1e0))))
                accLo := xor(shl(4, accLo), mload(add(scratch, shl(5, and(av, 0xf)))))

                let prod := xor(shl(64, accHi), accLo)
                let hi := shr(128, prod)
                let hiTop := shr(121, hi)
                let hiLo := and(hi, 0x01ffffffffffffffffffffffffffffff)
                let red1 := xor(xor(hiLo, shl(1, hiLo)), xor(shl(2, hiLo), shl(7, hiLo)))
                let p := xor(xor(hiTop, shl(1, hiTop)), xor(shl(2, hiTop), shl(7, hiTop)))
                let t := shr(7, p)
                let tRed := xor(xor(t, shl(1, t)), xor(shl(2, t), shl(7, t)))
                c := and(xor(xor(and(prod, m), red1), xor(shl(121, and(p, 0x7f)), tRed)), m)
            }
        }
    }

    /// @notice Carry-free shift-and-XOR multiplication by `X^127` in `GF(2^128)` (`gf256.rs::mul_x127`).
    function mulX127(uint128 u) internal pure returns (uint128 r) {
        assembly ("memory-safe") {
            let raw := and(u, 0xffffffffffffffffffffffffffffffff)
            let b0Term := shl(127, and(raw, 1))
            let q := shr(1, raw)
            let qLo := and(q, 0x01ffffffffffffffffffffffffffffff)
            let qHi := shr(121, q)
            let loProd := xor(xor(qLo, shl(1, qLo)), xor(shl(2, qLo), shl(7, qLo)))
            let p := xor(xor(qHi, shl(1, qHi)), xor(shl(2, qHi), shl(7, qHi)))
            let pIn := shl(121, and(p, 0x7f))
            let t := shr(7, p)
            let tRed := xor(xor(t, shl(1, t)), xor(shl(2, t), shl(7, t)))
            r := xor(xor(b0Term, loProd), xor(pIn, tRed))
        }
    }

    /// @notice 7-stage 256-bit parallel bit-interleaved squaring in `GF(2^128)` (`~110 gas`).
    function gf128Square(uint128 a) internal pure returns (uint128 r) {
        assembly ("memory-safe") {
            let x := and(a, 0xffffffffffffffffffffffffffffffff)
            x := and(or(x, shl(64, x)), 0x0000000000000000ffffffffffffffff0000000000000000ffffffffffffffff)
            x := and(or(x, shl(32, x)), 0x00000000ffffffff00000000ffffffff00000000ffffffff00000000ffffffff)
            x := and(or(x, shl(16, x)), 0x0000ffff0000ffff0000ffff0000ffff0000ffff0000ffff0000ffff0000ffff)
            x := and(or(x, shl(8, x)), 0x00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff)
            x := and(or(x, shl(4, x)), 0x0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f)
            x := and(or(x, shl(2, x)), 0x3333333333333333333333333333333333333333333333333333333333333333)
            x := and(or(x, shl(1, x)), 0x5555555555555555555555555555555555555555555555555555555555555555)

            let m128 := 0xffffffffffffffffffffffffffffffff
            let lo := and(x, m128)
            let hi := shr(128, x) // even bits `0..126` only (`max_bit = 126`)
            let hiTop := shr(121, hi)
            let hiLo := and(hi, 0x01ffffffffffffffffffffffffffffff)
            let red1 := xor(xor(hiLo, shl(1, hiLo)), xor(shl(2, hiLo), shl(7, hiLo)))
            let topShift := shl(121, hiTop)
            let redTopLo := and(
                xor(xor(topShift, shl(1, topShift)), xor(shl(2, topShift), shl(7, topShift))),
                m128
            )
            let ov := shr(7, xor(xor(hiTop, shl(1, hiTop)), xor(shl(2, hiTop), shl(7, hiTop))))
            let redOv := xor(xor(ov, shl(1, ov)), xor(shl(2, ov), shl(7, ov)))
            r := and(xor(xor(lo, red1), xor(redTopLo, redOv)), m128)
        }
    }

    /// @notice Multiplicative inverse `a^(2^128 - 2)` in `GF(2^128)` via Itoh–Tsujii addition chain.
    function gf128Inv(uint128 a) internal pure returns (uint128) {
        if (a == 0) return 0;
        uint128 x1 = a;
        uint128 x2 = gf128Mul(gf128Square(x1), x1);
        uint128 x3 = gf128Mul(gf128Square(x2), x1);
        uint128 x6 = gf128Mul(_pow2k128(x3, 3), x3);
        uint128 x7 = gf128Mul(gf128Square(x6), x1);
        uint128 x14 = gf128Mul(_pow2k128(x7, 7), x7);
        uint128 x15 = gf128Mul(gf128Square(x14), x1);
        uint128 x30 = gf128Mul(_pow2k128(x15, 15), x15);
        uint128 x31 = gf128Mul(gf128Square(x30), x1);
        uint128 x62 = gf128Mul(_pow2k128(x31, 31), x31);
        uint128 x63 = gf128Mul(gf128Square(x62), x1);
        uint128 x126 = gf128Mul(_pow2k128(x63, 63), x63);
        uint128 x127 = gf128Mul(gf128Square(x126), x1);
        return gf128Square(x127);
    }

    function _pow2k128(uint128 x, uint256 k) private pure returns (uint128) {
        for (uint256 i = 0; i < k; ++i) {
            x = gf128Square(x);
        }
        return x;
    }

    // ========================================================================
    // Quadratic Extension Tower `GF(2^256) = GF(2^128)[Y] / (Y^2 + Y + X^127)`
    // ========================================================================

    /// @notice Pack `(lo, hi)` into canonical `uint256` `(uint256(hi) << 128) | uint256(lo)`.
    function pack256(uint128 lo, uint128 hi) internal pure returns (uint256) {
        return (uint256(hi) << 128) | uint256(lo);
    }

    /// @notice Multiply two `GF(2^256)` elements using 3-`GF(2^128)` Karatsuba + `mulX127`.
    function gf256Mul(uint256 a, uint256 b) internal pure returns (uint256 out) {
        if (a == 0 || b == 0) return 0;
        uint256 tbl = initGf256MulTable(b);
        out = gf256MulPrecomputed(a, tbl);
        assembly ("memory-safe") {
            mstore(0x40, tbl)
        }
    }

    /// @notice Multiply `a in GF(2^256)` by a base-field scalar `s in GF(2^128)` building ONE shared 4-bit table for `s`.
    function gf256MulGf128(uint256 a, uint128 s) internal pure returns (uint256 c) {
        if (a == 0 || s == 0) return 0;
        uint256 tbl = initGf128MulTable(s);
        c = gf256MulGf128Precomputed(a, tbl);
        assembly ("memory-safe") {
            mstore(0x40, tbl)
        }
    }

    /// @notice Pure-register Frobenius squaring `(lo + hi * Y)^2 = (lo^2 + X^127 * hi^2) + hi^2 * Y` (`~190 gas`).
    function gf256Square(uint256 a) internal pure returns (uint256 out) {
        assembly ("memory-safe") {
            function sq128(v) -> r {
                v := and(or(v, shl(64, v)), 0x0000000000000000ffffffffffffffff0000000000000000ffffffffffffffff)
                v := and(or(v, shl(32, v)), 0x00000000ffffffff00000000ffffffff00000000ffffffff00000000ffffffff)
                v := and(or(v, shl(16, v)), 0x0000ffff0000ffff0000ffff0000ffff0000ffff0000ffff0000ffff0000ffff)
                v := and(or(v, shl(8, v)), 0x00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff)
                v := and(or(v, shl(4, v)), 0x0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f)
                v := and(or(v, shl(2, v)), 0x3333333333333333333333333333333333333333333333333333333333333333)
                v := and(or(v, shl(1, v)), 0x5555555555555555555555555555555555555555555555555555555555555555)
                let m := 0xffffffffffffffffffffffffffffffff
                let hi := shr(128, v)
                let hiTop := shr(121, hi)
                let hiLo := and(hi, 0x01ffffffffffffffffffffffffffffff)
                let red1 := xor(xor(hiLo, shl(1, hiLo)), xor(shl(2, hiLo), shl(7, hiLo)))
                let p := xor(xor(hiTop, shl(1, hiTop)), xor(shl(2, hiTop), shl(7, hiTop)))
                let t := shr(7, p)
                let tRed := xor(xor(t, shl(1, t)), xor(shl(2, t), shl(7, t)))
                r := and(xor(xor(and(v, m), red1), xor(shl(121, and(p, 0x7f)), tRed)), m)
            }

            let m128 := 0xffffffffffffffffffffffffffffffff
            let loSq := sq128(and(a, m128))
            let hiSq := sq128(shr(128, a))

            let q := shr(1, hiSq)
            let qLo := and(q, 0x01ffffffffffffffffffffffffffffff)
            let qHi := shr(121, q)
            let p := xor(xor(qHi, shl(1, qHi)), xor(shl(2, qHi), shl(7, qHi)))
            let t := shr(7, p)
            let hiX127 := xor(
                xor(shl(127, and(hiSq, 1)), xor(xor(qLo, shl(1, qLo)), xor(shl(2, qLo), shl(7, qLo)))),
                xor(shl(121, and(p, 0x7f)), xor(xor(t, shl(1, t)), xor(shl(2, t), shl(7, t))))
            )
            out := or(shl(128, hiSq), and(xor(loSq, hiX127), m128))
        }
    }

    /// @notice Galois-norm multiplicative inverse in `GF(2^256)` using 1 `gf128Inv`.
    function gf256Inv(uint256 a) internal pure returns (uint256) {
        if (a == 0) return 0;
        uint128 lo = uint128(a);
        uint128 hi = uint128(a >> 128);
        uint128 conjLo = lo ^ hi;
        uint128 norm = gf128Mul(lo, conjLo) ^ mulX127(gf128Square(hi));
        uint128 normInv = gf128Inv(norm);
        return (uint256(gf128Mul(hi, normInv)) << 128) | uint256(gf128Mul(conjLo, normInv));
    }

    /// @notice Precompute three 16-entry 4-bit Karatsuba tables `(bLo, bHi, bLo ^ bHi)` (`48` words = `0x600` bytes)
    ///         at `tblPtr` for repeated `GF(2^256)` multiplications by a fixed `b`.
    function initGf256MulTable(uint256 b) internal pure returns (uint256 tblPtr) {
        assembly ("memory-safe") {
            tblPtr := mload(0x40)
            mstore(0x40, add(tblPtr, 0x600))

            function build16(bv, dst) {
                let m := 0xffffffffffffffffffffffffffffffff
                let b1 := and(bv, m)
                let b2 := and(xor(shl(1, b1), mul(shr(127, b1), 0x87)), m)
                let b4 := and(xor(shl(1, b2), mul(shr(127, b2), 0x87)), m)
                let b8 := and(xor(shl(1, b4), mul(shr(127, b4), 0x87)), m)
                let b3 := xor(b1, b2)
                let b5 := xor(b1, b4)
                let b6 := xor(b2, b4)
                let b7 := xor(b3, b4)
                mstore(dst, 0)
                mstore(add(dst, 0x20), b1)
                mstore(add(dst, 0x40), b2)
                mstore(add(dst, 0x60), b3)
                mstore(add(dst, 0x80), b4)
                mstore(add(dst, 0xa0), b5)
                mstore(add(dst, 0xc0), b6)
                mstore(add(dst, 0xe0), b7)
                mstore(add(dst, 0x100), b8)
                mstore(add(dst, 0x120), xor(b1, b8))
                mstore(add(dst, 0x140), xor(b2, b8))
                mstore(add(dst, 0x160), xor(b3, b8))
                mstore(add(dst, 0x180), xor(b4, b8))
                mstore(add(dst, 0x1a0), xor(b5, b8))
                mstore(add(dst, 0x1c0), xor(b6, b8))
                mstore(add(dst, 0x1e0), xor(b7, b8))
            }

            let m128 := 0xffffffffffffffffffffffffffffffff
            let bLo := and(b, m128)
            let bHi := shr(128, b)
            build16(bLo, tblPtr)
            build16(bHi, add(tblPtr, 0x200))
            build16(xor(bLo, bHi), add(tblPtr, 0x400))
        }
    }

    /// @notice Multiply `a in GF(2^256)` by the fixed `GF(2^256)` element stored in `tblPtr` (`initGf256MulTable`).
    function gf256MulPrecomputed(uint256 a, uint256 tblPtr) internal pure returns (uint256 out) {
        assembly ("memory-safe") {
            if iszero(iszero(a)) {
                function eval16(av, tbl) -> c {
                    if iszero(iszero(av)) {
                        let m := 0xffffffffffffffffffffffffffffffff
                        let accHi := mload(add(tbl, and(shr(119, av), 0x1e0)))
                        accHi := xor(shl(4, accHi), mload(add(tbl, and(shr(115, av), 0x1e0))))
                        accHi := xor(shl(4, accHi), mload(add(tbl, and(shr(111, av), 0x1e0))))
                        accHi := xor(shl(4, accHi), mload(add(tbl, and(shr(107, av), 0x1e0))))
                        accHi := xor(shl(4, accHi), mload(add(tbl, and(shr(103, av), 0x1e0))))
                        accHi := xor(shl(4, accHi), mload(add(tbl, and(shr(99, av), 0x1e0))))
                        accHi := xor(shl(4, accHi), mload(add(tbl, and(shr(95, av), 0x1e0))))
                        accHi := xor(shl(4, accHi), mload(add(tbl, and(shr(91, av), 0x1e0))))
                        accHi := xor(shl(4, accHi), mload(add(tbl, and(shr(87, av), 0x1e0))))
                        accHi := xor(shl(4, accHi), mload(add(tbl, and(shr(83, av), 0x1e0))))
                        accHi := xor(shl(4, accHi), mload(add(tbl, and(shr(79, av), 0x1e0))))
                        accHi := xor(shl(4, accHi), mload(add(tbl, and(shr(75, av), 0x1e0))))
                        accHi := xor(shl(4, accHi), mload(add(tbl, and(shr(71, av), 0x1e0))))
                        accHi := xor(shl(4, accHi), mload(add(tbl, and(shr(67, av), 0x1e0))))
                        accHi := xor(shl(4, accHi), mload(add(tbl, and(shr(63, av), 0x1e0))))
                        accHi := xor(shl(4, accHi), mload(add(tbl, and(shr(59, av), 0x1e0))))

                        let accLo := mload(add(tbl, and(shr(55, av), 0x1e0)))
                        accLo := xor(shl(4, accLo), mload(add(tbl, and(shr(51, av), 0x1e0))))
                        accLo := xor(shl(4, accLo), mload(add(tbl, and(shr(47, av), 0x1e0))))
                        accLo := xor(shl(4, accLo), mload(add(tbl, and(shr(43, av), 0x1e0))))
                        accLo := xor(shl(4, accLo), mload(add(tbl, and(shr(39, av), 0x1e0))))
                        accLo := xor(shl(4, accLo), mload(add(tbl, and(shr(35, av), 0x1e0))))
                        accLo := xor(shl(4, accLo), mload(add(tbl, and(shr(31, av), 0x1e0))))
                        accLo := xor(shl(4, accLo), mload(add(tbl, and(shr(27, av), 0x1e0))))
                        accLo := xor(shl(4, accLo), mload(add(tbl, and(shr(23, av), 0x1e0))))
                        accLo := xor(shl(4, accLo), mload(add(tbl, and(shr(19, av), 0x1e0))))
                        accLo := xor(shl(4, accLo), mload(add(tbl, and(shr(15, av), 0x1e0))))
                        accLo := xor(shl(4, accLo), mload(add(tbl, and(shr(11, av), 0x1e0))))
                        accLo := xor(shl(4, accLo), mload(add(tbl, and(shr(7, av), 0x1e0))))
                        accLo := xor(shl(4, accLo), mload(add(tbl, and(shr(3, av), 0x1e0))))
                        accLo := xor(shl(4, accLo), mload(add(tbl, and(shl(1, av), 0x1e0))))
                        accLo := xor(shl(4, accLo), mload(add(tbl, shl(5, and(av, 0xf)))))

                        let prod := xor(shl(64, accHi), accLo)
                        let hi := shr(128, prod)
                        let hiTop := shr(121, hi)
                        let hiLo := and(hi, 0x01ffffffffffffffffffffffffffffff)
                        let red1 := xor(xor(hiLo, shl(1, hiLo)), xor(shl(2, hiLo), shl(7, hiLo)))
                        let p := xor(xor(hiTop, shl(1, hiTop)), xor(shl(2, hiTop), shl(7, hiTop)))
                        let t := shr(7, p)
                        let tRed := xor(xor(t, shl(1, t)), xor(shl(2, t), shl(7, t)))
                        c := and(xor(xor(and(prod, m), red1), xor(shl(121, and(p, 0x7f)), tRed)), m)
                    }
                }

                let m128 := 0xffffffffffffffffffffffffffffffff
                let aLo := and(a, m128)
                let aHi := shr(128, a)
                let p0 := eval16(aLo, tblPtr)
                let p1 := eval16(aHi, add(tblPtr, 0x200))
                let p01 := eval16(xor(aLo, aHi), add(tblPtr, 0x400))

                let q := shr(1, p1)
                let qLo := and(q, 0x01ffffffffffffffffffffffffffffff)
                let qHi := shr(121, q)
                let p := xor(xor(qHi, shl(1, qHi)), xor(shl(2, qHi), shl(7, qHi)))
                let t := shr(7, p)
                let p1x127 := xor(
                    xor(shl(127, and(p1, 1)), xor(xor(qLo, shl(1, qLo)), xor(shl(2, qLo), shl(7, qLo)))),
                    xor(shl(121, and(p, 0x7f)), xor(xor(t, shl(1, t)), xor(shl(2, t), shl(7, t))))
                )
                out := or(shl(128, xor(p01, p0)), and(xor(p0, p1x127), m128))
            }
        }
    }

    /// @notice Precompute one 16-entry 4-bit table (`0x200` bytes) for a fixed `s in GF(2^128)`.
    function initGf128MulTable(uint128 s) internal pure returns (uint256 tblPtr) {
        assembly ("memory-safe") {
            tblPtr := mload(0x40)
            mstore(0x40, add(tblPtr, 0x200))
            let m := 0xffffffffffffffffffffffffffffffff
            let b1 := and(s, m)
            let b2 := and(xor(shl(1, b1), mul(shr(127, b1), 0x87)), m)
            let b4 := and(xor(shl(1, b2), mul(shr(127, b2), 0x87)), m)
            let b8 := and(xor(shl(1, b4), mul(shr(127, b4), 0x87)), m)
            let b3 := xor(b1, b2)
            let b5 := xor(b1, b4)
            let b6 := xor(b2, b4)
            let b7 := xor(b3, b4)
            mstore(tblPtr, 0)
            mstore(add(tblPtr, 0x20), b1)
            mstore(add(tblPtr, 0x40), b2)
            mstore(add(tblPtr, 0x60), b3)
            mstore(add(tblPtr, 0x80), b4)
            mstore(add(tblPtr, 0xa0), b5)
            mstore(add(tblPtr, 0xc0), b6)
            mstore(add(tblPtr, 0xe0), b7)
            mstore(add(tblPtr, 0x100), b8)
            mstore(add(tblPtr, 0x120), xor(b1, b8))
            mstore(add(tblPtr, 0x140), xor(b2, b8))
            mstore(add(tblPtr, 0x160), xor(b3, b8))
            mstore(add(tblPtr, 0x180), xor(b4, b8))
            mstore(add(tblPtr, 0x1a0), xor(b5, b8))
            mstore(add(tblPtr, 0x1c0), xor(b6, b8))
            mstore(add(tblPtr, 0x1e0), xor(b7, b8))
        }
    }

    /// @notice Multiply `a in GF(2^256)` by `s in GF(2^128)` using a prebuilt `initGf128MulTable` (`0x200` bytes).
    function gf256MulGf128Precomputed(uint256 a, uint256 tblPtr) internal pure returns (uint256 c) {
        assembly ("memory-safe") {
            if iszero(iszero(a)) {
                function eval16(av, tbl) -> res {
                    if iszero(iszero(av)) {
                        let m128 := 0xffffffffffffffffffffffffffffffff
                        let accHi := mload(add(tbl, and(shr(119, av), 0x1e0)))
                        accHi := xor(shl(4, accHi), mload(add(tbl, and(shr(115, av), 0x1e0))))
                        accHi := xor(shl(4, accHi), mload(add(tbl, and(shr(111, av), 0x1e0))))
                        accHi := xor(shl(4, accHi), mload(add(tbl, and(shr(107, av), 0x1e0))))
                        accHi := xor(shl(4, accHi), mload(add(tbl, and(shr(103, av), 0x1e0))))
                        accHi := xor(shl(4, accHi), mload(add(tbl, and(shr(99, av), 0x1e0))))
                        accHi := xor(shl(4, accHi), mload(add(tbl, and(shr(95, av), 0x1e0))))
                        accHi := xor(shl(4, accHi), mload(add(tbl, and(shr(91, av), 0x1e0))))
                        accHi := xor(shl(4, accHi), mload(add(tbl, and(shr(87, av), 0x1e0))))
                        accHi := xor(shl(4, accHi), mload(add(tbl, and(shr(83, av), 0x1e0))))
                        accHi := xor(shl(4, accHi), mload(add(tbl, and(shr(79, av), 0x1e0))))
                        accHi := xor(shl(4, accHi), mload(add(tbl, and(shr(75, av), 0x1e0))))
                        accHi := xor(shl(4, accHi), mload(add(tbl, and(shr(71, av), 0x1e0))))
                        accHi := xor(shl(4, accHi), mload(add(tbl, and(shr(67, av), 0x1e0))))
                        accHi := xor(shl(4, accHi), mload(add(tbl, and(shr(63, av), 0x1e0))))
                        accHi := xor(shl(4, accHi), mload(add(tbl, and(shr(59, av), 0x1e0))))

                        let accLo := mload(add(tbl, and(shr(55, av), 0x1e0)))
                        accLo := xor(shl(4, accLo), mload(add(tbl, and(shr(51, av), 0x1e0))))
                        accLo := xor(shl(4, accLo), mload(add(tbl, and(shr(47, av), 0x1e0))))
                        accLo := xor(shl(4, accLo), mload(add(tbl, and(shr(43, av), 0x1e0))))
                        accLo := xor(shl(4, accLo), mload(add(tbl, and(shr(39, av), 0x1e0))))
                        accLo := xor(shl(4, accLo), mload(add(tbl, and(shr(35, av), 0x1e0))))
                        accLo := xor(shl(4, accLo), mload(add(tbl, and(shr(31, av), 0x1e0))))
                        accLo := xor(shl(4, accLo), mload(add(tbl, and(shr(27, av), 0x1e0))))
                        accLo := xor(shl(4, accLo), mload(add(tbl, and(shr(23, av), 0x1e0))))
                        accLo := xor(shl(4, accLo), mload(add(tbl, and(shr(19, av), 0x1e0))))
                        accLo := xor(shl(4, accLo), mload(add(tbl, and(shr(15, av), 0x1e0))))
                        accLo := xor(shl(4, accLo), mload(add(tbl, and(shr(11, av), 0x1e0))))
                        accLo := xor(shl(4, accLo), mload(add(tbl, and(shr(7, av), 0x1e0))))
                        accLo := xor(shl(4, accLo), mload(add(tbl, and(shr(3, av), 0x1e0))))
                        accLo := xor(shl(4, accLo), mload(add(tbl, and(shl(1, av), 0x1e0))))
                        accLo := xor(shl(4, accLo), mload(add(tbl, shl(5, and(av, 0xf)))))

                        let prod := xor(shl(64, accHi), accLo)
                        let hi := shr(128, prod)
                        let hiTop := shr(121, hi)
                        let hiLo := and(hi, 0x01ffffffffffffffffffffffffffffff)
                        let red1 := xor(xor(hiLo, shl(1, hiLo)), xor(shl(2, hiLo), shl(7, hiLo)))
                        let p := xor(xor(hiTop, shl(1, hiTop)), xor(shl(2, hiTop), shl(7, hiTop)))
                        let t := shr(7, p)
                        let tRed := xor(xor(t, shl(1, t)), xor(shl(2, t), shl(7, t)))
                        res := and(xor(xor(and(prod, m128), red1), xor(shl(121, and(p, 0x7f)), tRed)), m128)
                    }
                }
                let m := 0xffffffffffffffffffffffffffffffff
                let cLo := eval16(and(a, m), tblPtr)
                let cHi := eval16(shr(128, a), tblPtr)
                c := or(shl(128, cHi), cLo)
            }
        }
    }

    /// @notice Characteristic-2 multilinear equality kernel `eq(a, b) = prod_i (1 ^ a_i ^ b_i)` over `GF(2^256)`.
    function eqEvalGf256(uint256[] memory a, uint256[] memory b) internal pure returns (uint256 acc) {
        uint256 n = a.length;
        if (n == 0) return 1;
        acc = 1 ^ a[0] ^ b[0];
        for (uint256 i = 1; i < n; ) {
            acc = gf256Mul(acc, 1 ^ a[i] ^ b[i]);
            unchecked {
                ++i;
            }
        }
    }

    /// @notice Expand `2^k` equality table `out[mask] = eq(r, bits(mask))` (`r[0]` = LSB variable)
    ///         using `v * (1 ^ ri) = v ^ (v * ri)` (`2^k - 1` multiplications instead of `2^(k+1) - 2`!).
    function eqTableGf256(uint256[] memory r) internal pure returns (uint256[] memory tbl) {
        uint256 k = r.length;
        uint256 n = uint256(1) << k;
        tbl = new uint256[](n);
        tbl[0] = 1;
        for (uint256 i = 0; i < k; ) {
            uint256 ri = r[i];
            uint256 riTbl = initGf256MulTable(ri);
            uint256 step = uint256(1) << i;
            for (uint256 j = 0; j < step; ) {
                uint256 v = tbl[j];
                uint256 vRi = gf256MulPrecomputed(v, riTbl);
                tbl[j + step] = vRi;
                tbl[j] = v ^ vRi;
                unchecked {
                    ++j;
                }
            }
            assembly ("memory-safe") {
                mstore(0x40, riTbl)
            }
            unchecked {
                ++i;
            }
        }
    }
}
