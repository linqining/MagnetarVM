//! Native `GF(2^254) = GF(2^127)[u] / (1 + u + u^2)` (`GF(2^127) = GF(2)[z] / (1 + z^63 + z^127)`)
//! binary extension field multiplication precompile (`SYS_GFB254_MUL = 0x010C`).
//!
//! Designed for prime-order characteristic-2 elliptic curves (`GLS-254` / Pornin ePrint 2022/1325).
//!
//! ## Zero-`s1` R1CS Algebraic Specification over `GF(2^128)`
//! - **`GFB254_MUL_ROW_LOG_BITS = 11`** (`2,048` witness bits = `32` `u64` words/call — **`128x` smaller**
//!   than `SYS_UINT256_MODMUL`, with **`0` `s1` quadratic `F_2` rows** and **`15` `s2` rows**, `s2_log_rows = 4`):
//!   - `word 0`: `W_COPROC_CTRL` (bit 0 = `en`)
//!   - `word 1`: `W_COPROC_CID` (`call_id`)
//!   - `words 2..6`: `a = [a0_lo, a0_hi, a1_lo, a1_hi]` (`8` input DMA beats `0..4` for `a`, `4..8` for `b`;
//!     top bit 63 of `a0_hi` and `a1_hi` is masked so `SYS_GFB254_MUL` is a total function on all `[u64; 4]`)
//!   - `words 6..10`: `b = [b0_lo, b0_hi, b1_lo, b1_hi]`
//!   - `words 10..14`: `c = [c0_lo, c0_hi, c1_lo, c1_hi]` (`4` output DMA beats `0..4`, canonical `< 2^127` limbs)
//!   - `words 14..32`: `9` exact `64 x 64 -> 127`-bit carry-less Karatsuba products `p[0..9]` (`deg <= 126 < 128`,
//!     so `Pack64(u) * Pack64(v) = Pack128(p[k])` in `GF(2^128)` is **exact with zero `X^128` wraparound**!),
//!     followed by 2 `F_2`-linear trinomial-reduction + `u^2 = u + 1` Karatsuba `s2` constraints and
//!     4 inactive-row (`en = 0`) input-zeroing `s2` constraints.

use crate::bus::TAG_GFB254_MUL;
use crate::field::Gf128;
use crate::precompile::{
    check_coproc_r1cs, CoprocSpec, PrecompileKind, BIT_COPROC_EN, W_COPROC_CID, W_COPROC_CTRL,
};
use crate::rv64i::SparseRow;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

pub const GFB254_MUL_ROW_LOG_BITS: usize = 11; // 2,048 bits = 32 x u64
pub const GFB254_MUL_ROW_WORDS: usize = 32;

const MASK63: u64 = (1u64 << 63) - 1;
const MASK127: u128 = (1u128 << 127) - 1;

/// Exact carry-less `64 x 64 -> 128`-bit polynomial product over `F_2` (`deg <= 126 < 128`).
#[inline(always)]
pub fn clmul64_exact(x: u64, y: u64) -> u128 {
    (Gf128(x as u128) * Gf128(y as u128)).0
}

/// Exact `F_2`-linear Karatsuba reconstruction + reduction modulo `z^127 + z^63 + 1`.
#[inline(always)]
pub const fn reduce_karatsuba_127(p_lo: u128, p_hi: u128, p_mid: u128) -> u128 {
    let mid = p_mid ^ p_lo ^ p_hi;
    let w_lo = p_lo ^ (mid << 64);
    let w_hi = p_hi ^ (mid >> 64);
    let h = (w_hi << 1) | (w_lo >> 127);
    let t0 = (w_lo & MASK127) ^ h ^ ((h << 63) & MASK127);
    let h2 = h >> 64;
    (t0 ^ h2 ^ (h2 << 63)) & MASK127
}

#[inline(always)]
pub const fn trinomial_bit_coeff(which: usize, bit: usize) -> u128 {
    let b = 1u128 << bit;
    match which {
        0 => reduce_karatsuba_127(b, 0, 0),
        1 => reduce_karatsuba_127(0, b, 0),
        _ => reduce_karatsuba_127(0, 0, b),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Gfb254MulEvent {
    pub call_id: u64,
    pub a: [u64; 4],
    pub b: [u64; 4],
    pub c: [u64; 4],
    pub p: [[u64; 2]; 9],
}

impl Gfb254MulEvent {
    pub fn eval(call_id: u64, a: [u64; 4], b: [u64; 4]) -> Self {
        let a0_0 = a[0];
        let a0_1 = a[1] & MASK63;
        let a1_0 = a[2];
        let a1_1 = a[3] & MASK63;

        let b0_0 = b[0];
        let b0_1 = b[1] & MASK63;
        let b1_0 = b[2];
        let b1_1 = b[3] & MASK63;

        let p0 = clmul64_exact(a0_0, b0_0);
        let p1 = clmul64_exact(a0_1, b0_1);
        let p2 = clmul64_exact(a0_0 ^ a0_1, b0_0 ^ b0_1);

        let p3 = clmul64_exact(a1_0, b1_0);
        let p4 = clmul64_exact(a1_1, b1_1);
        let p5 = clmul64_exact(a1_0 ^ a1_1, b1_0 ^ b1_1);

        let a01_0 = a0_0 ^ a1_0;
        let a01_1 = a0_1 ^ a1_1;
        let b01_0 = b0_0 ^ b1_0;
        let b01_1 = b0_1 ^ b1_1;
        let p6 = clmul64_exact(a01_0, b01_0);
        let p7 = clmul64_exact(a01_1, b01_1);
        let p8 = clmul64_exact(a01_0 ^ a01_1, b01_0 ^ b01_1);

        let t0 = reduce_karatsuba_127(p0, p1, p2);
        let t1 = reduce_karatsuba_127(p3, p4, p5);
        let t2 = reduce_karatsuba_127(p6, p7, p8);

        let c0 = t0 ^ t1;
        let c1 = t2 ^ t0;

        let to_pair = |v: u128| -> [u64; 2] { [v as u64, (v >> 64) as u64] };
        Self {
            call_id,
            a,
            b,
            c: [c0 as u64, (c0 >> 64) as u64, c1 as u64, (c1 >> 64) as u64],
            p: [
                to_pair(p0),
                to_pair(p1),
                to_pair(p2),
                to_pair(p3),
                to_pair(p4),
                to_pair(p5),
                to_pair(p6),
                to_pair(p7),
                to_pair(p8),
            ],
        }
    }

    /// Evaluate directly from 8 raw 64-bit DMA input words: `[a[0..4], b[0..4]]`.
    #[inline]
    pub fn from_dma_words(call_id: u64, words: &[u64; 66]) -> Self {
        let a = [words[0], words[1], words[2], words[3]];
        let b = [words[4], words[5], words[6], words[7]];
        Self::eval(call_id, a, b)
    }
}

/// Cached static `CoprocSpec` for `SYS_GFB254_MUL`.
pub fn gfb254_mul_coproc_spec_cached() -> &'static CoprocSpec {
    static CACHE: std::sync::OnceLock<CoprocSpec> = std::sync::OnceLock::new();
    CACHE.get_or_init(gfb254_mul_coproc_spec)
}

/// Build the static `CoprocSpec` for `SYS_GFB254_MUL`.
pub fn gfb254_mul_coproc_spec() -> CoprocSpec {
    let col_const_one = (1usize << GFB254_MUL_ROW_LOG_BITS) as u16;
    let col_en = (W_COPROC_CTRL * 64 + BIT_COPROC_EN) as u16;
    let one = Gf128::ONE;

    let pack_bits = |start_word: usize, n_bits: usize| -> Vec<(u16, Gf128)> {
        let base = start_word * 64;
        (0..n_bits)
            .map(|i| ((base + i) as u16, Gf128(1u128 << i)))
            .collect()
    };

    let concat2 = |x: &[(u16, Gf128)], y: &[(u16, Gf128)]| -> Vec<(u16, Gf128)> {
        let mut out = Vec::with_capacity(x.len() + y.len());
        out.extend_from_slice(x);
        out.extend_from_slice(y);
        out
    };

    let tri_terms = |p_start_word: usize| -> Vec<(u16, Gf128)> {
        let mut out = Vec::with_capacity(384);
        for which in 0..3 {
            let base = (p_start_word + 2 * which) * 64;
            for bit in 0..128 {
                let coeff = trinomial_bit_coeff(which, bit);
                if coeff != 0 {
                    out.push(((base + bit) as u16, Gf128(coeff)));
                }
            }
        }
        out
    };

    let a0_lo = pack_bits(2, 64);
    let a0_hi = pack_bits(3, 63);
    let a1_lo = pack_bits(4, 64);
    let a1_hi = pack_bits(5, 63);

    let b0_lo = pack_bits(6, 64);
    let b0_hi = pack_bits(7, 63);
    let b1_lo = pack_bits(8, 64);
    let b1_hi = pack_bits(9, 63);

    let a01_lo = concat2(&a0_lo, &a1_lo);
    let a01_hi = concat2(&a0_hi, &a1_hi);
    let b01_lo = concat2(&b0_lo, &b1_lo);
    let b01_hi = concat2(&b0_hi, &b1_hi);

    let mut s2_rows = Vec::with_capacity(15);
    // Rows 0..2: t0 = a0 * b0 Karatsuba sub-products
    s2_rows.push(SparseRow {
        a: a0_lo.clone(),
        b: b0_lo.clone(),
        c: pack_bits(14, 128),
    });
    s2_rows.push(SparseRow {
        a: a0_hi.clone(),
        b: b0_hi.clone(),
        c: pack_bits(16, 128),
    });
    s2_rows.push(SparseRow {
        a: concat2(&a0_lo, &a0_hi),
        b: concat2(&b0_lo, &b0_hi),
        c: pack_bits(18, 128),
    });

    // Rows 3..5: t1 = a1 * b1 Karatsuba sub-products
    s2_rows.push(SparseRow {
        a: a1_lo.clone(),
        b: b1_lo.clone(),
        c: pack_bits(20, 128),
    });
    s2_rows.push(SparseRow {
        a: a1_hi.clone(),
        b: b1_hi.clone(),
        c: pack_bits(22, 128),
    });
    s2_rows.push(SparseRow {
        a: concat2(&a1_lo, &a1_hi),
        b: concat2(&b1_lo, &b1_hi),
        c: pack_bits(24, 128),
    });

    // Rows 6..8: t2 = (a0 + a1) * (b0 + b1) Karatsuba sub-products
    s2_rows.push(SparseRow {
        a: a01_lo.clone(),
        b: b01_lo.clone(),
        c: pack_bits(26, 128),
    });
    s2_rows.push(SparseRow {
        a: a01_hi.clone(),
        b: b01_hi.clone(),
        c: pack_bits(28, 128),
    });
    s2_rows.push(SparseRow {
        a: concat2(&a01_lo, &a01_hi),
        b: concat2(&b01_lo, &b01_hi),
        c: pack_bits(30, 128),
    });

    // Rows 9..10: c0 = en * (t0 + t1), c1 = en * (t2 + t0)
    let t0_tri = tri_terms(14);
    let t1_tri = tri_terms(20);
    let t2_tri = tri_terms(26);
    let en_term = vec![(col_en, one)];
    s2_rows.push(SparseRow {
        a: en_term.clone(),
        b: concat2(&t0_tri, &t1_tri),
        c: pack_bits(10, 128),
    });
    s2_rows.push(SparseRow {
        a: en_term,
        b: concat2(&t2_tri, &t0_tri),
        c: pack_bits(12, 128),
    });

    // Rows 11..14: inactive rows (`en = 0`) zero all 8 input words (including bit 127)
    let inactive = vec![(col_const_one, one), (col_en, one)];
    for w_pair in [2usize, 4, 6, 8] {
        s2_rows.push(SparseRow {
            a: inactive.clone(),
            b: pack_bits(w_pair, 128),
            c: Vec::new(),
        });
    }
    debug_assert_eq!(s2_rows.len(), 15);

    CoprocSpec {
        kind: PrecompileKind::Gfb254Mul,
        tag: TAG_GFB254_MUL,
        row_log_bits: GFB254_MUL_ROW_LOG_BITS,
        bus_col_log_bits: GFB254_MUL_ROW_LOG_BITS,
        s1_log_rows: 0,
        s2_log_rows: 4, // 15 <= 16
        s1_rows: Vec::new(),
        s2_rows,
        s1_wide: Vec::new(),
        s2_wide: Vec::new(),
        in_log_beats: 3, // 8 input words
        in_beat_valid: vec![1u8; 8],
        in_beat_word_cols: (0..8).map(|b| Some(2 + b)).collect(),
        out_log_beats: 2, // 4 output words
        out_beat_valid: vec![1u8; 4],
        out_beat_word_cols: (0..4).map(|b| Some(10 + b)).collect(),
        flat_s1: std::sync::Arc::new(std::sync::OnceLock::new()),
        flat_s2: std::sync::Arc::new(std::sync::OnceLock::new()),
    }
}

/// Pack `events` into a power-of-two `flat_rows` buffer (`2^log_rows * 32` `u64` words).
pub fn pack_gfb254_mul_rows(events: &[Gfb254MulEvent], log_rows: usize) -> Vec<u64> {
    let t_m = 1usize << log_rows;
    assert!(events.len() <= t_m);
    let mut flat = vec![0u64; t_m * GFB254_MUL_ROW_WORDS];
    flat.par_chunks_exact_mut(GFB254_MUL_ROW_WORDS)
        .enumerate()
        .for_each(|(i, row)| {
            if let Some(ev) = events.get(i) {
                row[W_COPROC_CTRL] = 1u64 << BIT_COPROC_EN;
                row[W_COPROC_CID] = ev.call_id;
                row[2..6].copy_from_slice(&ev.a);
                row[6..10].copy_from_slice(&ev.b);
                row[10..14].copy_from_slice(&ev.c);
                for k in 0..9 {
                    row[14 + 2 * k] = ev.p[k][0];
                    row[15 + 2 * k] = ev.p[k][1];
                }
            }
        });
    let _ = check_coproc_r1cs;
    flat
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mosaic::{commit_mosaic, open_mosaic, verify_mosaic, MosaicLayout};
    use crate::precompile::{pack_coproc_component, prove_coproc_bus, verify_coproc_bus};
    use crate::transcript::Transcript;

    /// Independent schoolbook `GF(2)[z]/(1 + z^63 + z^127)` reference multiply.
    fn ref_gfb127_mul(a: u128, b: u128) -> u128 {
        let mut acc = 0u128;
        let mut cur = a & MASK127;
        let bb = b & MASK127;
        for i in 0..127 {
            if ((bb >> i) & 1) != 0 {
                acc ^= cur;
            }
            let top = (cur >> 126) & 1;
            cur = (cur << 1) & MASK127;
            if top != 0 {
                cur ^= (1u128 << 63) ^ 1;
            }
        }
        acc
    }

    fn ref_gfb254_mul(a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
        let a0 = (a[0] as u128) | (((a[1] & MASK63) as u128) << 64);
        let a1 = (a[2] as u128) | (((a[3] & MASK63) as u128) << 64);
        let b0 = (b[0] as u128) | (((b[1] & MASK63) as u128) << 64);
        let b1 = (b[2] as u128) | (((b[3] & MASK63) as u128) << 64);
        let t0 = ref_gfb127_mul(a0, b0);
        let t1 = ref_gfb127_mul(a1, b1);
        let c0 = t0 ^ t1;
        let c1 = ref_gfb127_mul(a0 ^ a1, b0 ^ b1) ^ t0;
        [c0 as u64, (c0 >> 64) as u64, c1 as u64, (c1 >> 64) as u64]
    }

    #[test]
    fn gfb254_mul_r1cs_and_mosaic_end_to_end() {
        let spec = gfb254_mul_coproc_spec();
        let mut events = Vec::new();
        for c in 0..11u64 {
            let a = [
                0xB641_2F20_326B_8675u64.wrapping_mul(c + 1),
                0xE57C_B9F7_9AE2_9894u64 ^ (c << 41), // intentionally tests high bit 63 masking!
                0x3932_450F_F66D_D010u64.wrapping_add(c * 37),
                0x94C6_F62C_B2E3_915Eu64 ^ c,
            ];
            let b = [
                0x5FAD_CA04_023D_C896u64 ^ (c * 19),
                0x7635_22AD_A043_00F1u64.wrapping_add(c),
                0x206E_4C1E_9E07_345Au64.wrapping_mul(2 * c + 3),
                0xCF69_A66A_2381_CA6Du64,
            ];
            let ev = Gfb254MulEvent::eval(c + 1, a, b);
            assert_eq!(ev.c, ref_gfb254_mul(a, b));
            assert_eq!((ev.c[1] >> 63) | (ev.c[3] >> 63), 0);
            events.push(ev);
        }

        let log_rows = 4;
        let flat = pack_gfb254_mul_rows(&events, log_rows);
        check_coproc_r1cs(&spec, &flat).unwrap();

        let layout = MosaicLayout::from_log_bits(&[log_rows + spec.row_log_bits]).unwrap();
        let mut packed = vec![Gf128::ZERO; layout.packed_len()];
        pack_coproc_component(&spec, &flat, log_rows, &mut packed);
        let committed = commit_mosaic(layout.clone(), packed).unwrap();

        let mut tp = Transcript::new(b"gfb254-mul-test");
        tp.absorb_bytes(b"root", &committed.commitment().root);
        let r_in_bit = tp.challenge_vec(6);
        let beta_in: [Gf128; 4] = tp.challenge_vec(4).try_into().unwrap();
        let gamma_in = tp.challenge_gf128();
        let r_out_bit = tp.challenge_vec(6);
        let beta_out: [Gf128; 4] = tp.challenge_vec(4).try_into().unwrap();
        let gamma_out = tp.challenge_gf128();
        let (proof, p_claims) = prove_coproc_bus(
            &spec,
            0,
            &flat,
            log_rows,
            &r_in_bit,
            &beta_in,
            gamma_in,
            &r_out_bit,
            &beta_out,
            gamma_out,
            &mut tp,
        );
        let mosaic_proof = open_mosaic(committed, &p_claims, &mut tp).unwrap();

        let mut packed2 = vec![Gf128::ZERO; layout.packed_len()];
        pack_coproc_component(&spec, &flat, log_rows, &mut packed2);
        let cm2 = commit_mosaic(layout.clone(), packed2)
            .unwrap()
            .commitment()
            .clone();
        let mut tv = Transcript::new(b"gfb254-mul-test");
        tv.absorb_bytes(b"root", &cm2.root);
        let rv_in = tv.challenge_vec(6);
        let bv_in: [Gf128; 4] = tv.challenge_vec(4).try_into().unwrap();
        let gv_in = tv.challenge_gf128();
        let rv_out = tv.challenge_vec(6);
        let bv_out: [Gf128; 4] = tv.challenge_vec(4).try_into().unwrap();
        let gv_out = tv.challenge_gf128();
        let (_, _, v_claims) = verify_coproc_bus(
            &spec, 0, &rv_in, &bv_in, gv_in, &rv_out, &bv_out, gv_out, &proof, &mut tv,
        )
        .unwrap();
        verify_mosaic(&layout, &cm2, &v_claims, &mosaic_proof, &mut tv).unwrap();

        // Tampering any output bit (including top bit 63 of c0_hi) or inactive row MUST fail R1CS!
        for bad_idx in [10usize, 11, 12, 13, 14, 15 * GFB254_MUL_ROW_WORDS + 2] {
            let mut bad_flat = flat.clone();
            bad_flat[bad_idx] ^= 1u64 << 63;
            assert!(check_coproc_r1cs(&spec, &bad_flat).is_err());
        }
    }
}
