//! Native `GF(2^128)` multiplication precompile (`SYS_GF128_MUL = 0x0103`).
//!
//! Uses only `512` witness bits/call (`8` `u64` words) and **4 `s2` constraints**
//! over `GF(2^128)` (`0` carries, `0` `s1` gates!):
//!   Row 0: `A_pack * B_pack = C_pack` in `F_2[X] / (X^128 + X^7 + X^2 + X + 1)`
//!   Rows 1..3: `(1 + en) * A_pack = 0`, `(1 + en) * B_pack = 0`, `(1 + en) * C_pack = 0`.

use crate::bus::{TAG_GF128, TAG_GF128_DOT, TAG_GF128_MUL16};
use crate::field::Gf128;
use crate::precompile::{
    check_coproc_r1cs, CoprocSpec, PrecompileKind, BIT_COPROC_EN, W_COPROC_CID, W_COPROC_CTRL,
};
use crate::rv64i::SparseRow;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

pub const GF128_ROW_LOG_BITS: usize = 9; // 512 bits = 8 x u64
pub const GF128_ROW_WORDS: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Gf128Event {
    pub call_id: u64,
    pub a_lo: u64,
    pub a_hi: u64,
    pub b_lo: u64,
    pub b_hi: u64,
    pub c_lo: u64,
    pub c_hi: u64,
}

impl Gf128Event {
    #[inline]
    pub fn eval(call_id: u64, a_lo: u64, a_hi: u64, b_lo: u64, b_hi: u64) -> Self {
        let a = Gf128((a_lo as u128) | ((a_hi as u128) << 64));
        let b = Gf128((b_lo as u128) | ((b_hi as u128) << 64));
        let c = a * b;
        Self {
            call_id,
            a_lo,
            a_hi,
            b_lo,
            b_hi,
            c_lo: c.0 as u64,
            c_hi: (c.0 >> 64) as u64,
        }
    }
}

/// Cached static `CoprocSpec` for `SYS_GF128_MUL`.
pub fn gf128_coproc_spec_cached() -> &'static CoprocSpec {
    static CACHE: std::sync::OnceLock<CoprocSpec> = std::sync::OnceLock::new();
    CACHE.get_or_init(gf128_coproc_spec)
}

/// Build the static `CoprocSpec` for `SYS_GF128_MUL`.
pub fn gf128_coproc_spec() -> CoprocSpec {
    let col_const_one = 1usize << GF128_ROW_LOG_BITS;
    let c1 = col_const_one as u16;
    let col_en = (W_COPROC_CTRL * 64 + BIT_COPROC_EN) as u16;
    let one = Gf128::ONE;

    let pack_128 = |start_word: usize| -> Vec<(u16, Gf128)> {
        let mut terms = Vec::with_capacity(128);
        let base = start_word * 64;
        for i in 0..128 {
            terms.push(((base + i) as u16, Gf128(1u128 << i)));
        }
        terms
    };

    let a_terms = pack_128(2);
    let b_terms = pack_128(4);
    let c_terms = pack_128(6);

    let inactive = vec![(c1, one), (col_en, one)];
    let s2_rows = vec![
        SparseRow {
            a: a_terms.clone(),
            b: b_terms.clone(),
            c: c_terms.clone(),
        },
        SparseRow {
            a: inactive.clone(),
            b: a_terms,
            c: Vec::new(),
        },
        SparseRow {
            a: inactive.clone(),
            b: b_terms,
            c: Vec::new(),
        },
        SparseRow {
            a: inactive,
            b: c_terms,
            c: Vec::new(),
        },
    ];

    CoprocSpec {
        kind: PrecompileKind::Gf128,
        tag: TAG_GF128,
        row_log_bits: GF128_ROW_LOG_BITS,
        bus_col_log_bits: GF128_ROW_LOG_BITS,
        s1_log_rows: 0,
        s2_log_rows: 2,
        s1_rows: Vec::new(),
        s2_rows,
        s1_wide: Vec::new(),
        s2_wide: Vec::new(),
        in_log_beats: 2,
        in_beat_valid: vec![1, 1, 1, 1],
        in_beat_word_cols: vec![Some(2), Some(3), Some(4), Some(5)],
        out_log_beats: 1,
        out_beat_valid: vec![1, 1],
        out_beat_word_cols: vec![Some(6), Some(7)],
        flat_s1: std::sync::Arc::new(std::sync::OnceLock::new()),
        flat_s2: std::sync::Arc::new(std::sync::OnceLock::new()),
    }
}

/// Pack `events` into a power-of-two `flat_rows` buffer (`2^log_rows * 8` u64 words).
pub fn pack_gf128_rows(events: &[Gf128Event], log_rows: usize) -> Vec<u64> {
    let t_m = 1usize << log_rows;
    assert!(events.len() <= t_m);
    let mut flat = vec![0u64; t_m * GF128_ROW_WORDS];
    flat.par_chunks_exact_mut(GF128_ROW_WORDS)
        .enumerate()
        .for_each(|(i, row)| {
            if let Some(ev) = events.get(i) {
                row[W_COPROC_CTRL] = 1u64 << BIT_COPROC_EN;
                row[W_COPROC_CID] = ev.call_id;
                row[2] = ev.a_lo;
                row[3] = ev.a_hi;
                row[4] = ev.b_lo;
                row[5] = ev.b_hi;
                row[6] = ev.c_lo;
                row[7] = ev.c_hi;
            }
        });
    let _ = check_coproc_r1cs;
    flat
}

// =============================================================================
// Vector Dot-Product Precompile (`SYS_GF128_DOT16 = 0x0104`)
// =============================================================================

pub const GF128_DOT_ROW_LOG_BITS: usize = 13; // 8,192 bits = 128 x u64
pub const GF128_DOT_ROW_WORDS: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Gf128DotEvent {
    pub call_id: u64,
    pub acc_in: [u64; 2],
    pub a: [[u64; 2]; 16],
    pub b: [[u64; 2]; 16],
    pub prod: [[u64; 2]; 16],
    pub acc_out: [u64; 2],
}

impl Gf128DotEvent {
    #[inline]
    fn from_raw_128(limbs: [u64; 2]) -> Gf128 {
        Gf128((limbs[0] as u128) | ((limbs[1] as u128) << 64))
    }

    #[inline]
    fn to_raw_128(v: Gf128) -> [u64; 2] {
        [v.0 as u64, (v.0 >> 64) as u64]
    }

    pub fn eval(call_id: u64, acc_in: [u64; 2], a: [[u64; 2]; 16], b: [[u64; 2]; 16]) -> Self {
        let mut acc = Self::from_raw_128(acc_in);
        let mut prod = [[0u64; 2]; 16];
        for i in 0..16 {
            let p = Self::from_raw_128(a[i]) * Self::from_raw_128(b[i]);
            prod[i] = Self::to_raw_128(p);
            acc += p;
        }
        Self {
            call_id,
            acc_in,
            a,
            b,
            prod,
            acc_out: Self::to_raw_128(acc),
        }
    }

    /// Evaluate directly from 66 raw 64-bit DMA input words:
    /// `[acc_in (2), a[0..16] (32), b[0..16] (32)]`.
    pub fn from_dma_words(call_id: u64, words: &[u64; 66]) -> Self {
        let acc_in = [words[0], words[1]];
        let mut a = [[0u64; 2]; 16];
        let mut b = [[0u64; 2]; 16];
        for i in 0..16 {
            a[i] = [words[2 + 2 * i], words[2 + 2 * i + 1]];
            b[i] = [words[34 + 2 * i], words[34 + 2 * i + 1]];
        }
        Self::eval(call_id, acc_in, a, b)
    }
}

/// Build static `CoprocSpec` for `SYS_GF128_DOT16`:
/// - `16` rows: `A_i * B_i = P_i`
/// - `1` row: `en * (Acc_in + sum_{i=0..15} P_i) = Acc_out`
/// - `2` rows: `(1 + en) * Acc_in = 0`, `(1 + en) * Acc_out = 0`
/// Cached static `CoprocSpec` for `SYS_GF128_DOT16`.
pub fn gf128_dot_coproc_spec_cached() -> &'static CoprocSpec {
    static CACHE: std::sync::OnceLock<CoprocSpec> = std::sync::OnceLock::new();
    CACHE.get_or_init(gf128_dot_coproc_spec)
}

pub fn gf128_dot_coproc_spec() -> CoprocSpec {
    let col_const_one = 1usize << GF128_DOT_ROW_LOG_BITS;
    let c1 = col_const_one as u16;
    let col_en = (W_COPROC_CTRL * 64 + BIT_COPROC_EN) as u16;
    let one = Gf128::ONE;

    let pack_128 = |start_word: usize| -> Vec<(u16, Gf128)> {
        let mut terms = Vec::with_capacity(128);
        let base = start_word * 64;
        for i in 0..128 {
            terms.push(((base + i) as u16, Gf128(1u128 << i)));
        }
        terms
    };

    let mut s2_rows = Vec::with_capacity(20);
    let mut acc_rhs = pack_128(2); // acc_in
    for i in 0..16 {
        let a_t = pack_128(4 + 2 * i);
        let b_t = pack_128(36 + 2 * i);
        let p_t = pack_128(68 + 2 * i);
        acc_rhs.extend_from_slice(&p_t);
        s2_rows.push(SparseRow {
            a: a_t,
            b: b_t,
            c: p_t,
        });
    }
    let acc_out_t = pack_128(100);
    s2_rows.push(SparseRow {
        a: vec![(col_en, one)],
        b: acc_rhs,
        c: acc_out_t.clone(),
    });
    let inactive = vec![(c1, one), (col_en, one)];
    s2_rows.push(SparseRow {
        a: inactive.clone(),
        b: pack_128(2),
        c: Vec::new(),
    });
    s2_rows.push(SparseRow {
        a: inactive,
        b: acc_out_t,
        c: Vec::new(),
    });

    // `in`: 66 beats (acc_in 2 + a 32 + b 32) padded to 2^7 = 128; `out`: 2 beats (acc_out)
    let mut in_beat_valid = vec![0u8; 128];
    let mut in_beat_word_cols = vec![None; 128];
    for b in 0..66 {
        in_beat_valid[b] = 1;
        in_beat_word_cols[b] = Some(2 + b);
    }

    CoprocSpec {
        kind: PrecompileKind::Gf128Dot,
        tag: TAG_GF128_DOT,
        row_log_bits: GF128_DOT_ROW_LOG_BITS,
        bus_col_log_bits: GF128_DOT_ROW_LOG_BITS,
        s1_log_rows: 0,
        s2_log_rows: 5, // 32 rows >= 19 constraints
        s1_rows: Vec::new(),
        s2_rows,
        s1_wide: Vec::new(),
        s2_wide: Vec::new(),
        in_log_beats: 7,
        in_beat_valid,
        in_beat_word_cols,
        out_log_beats: 1,
        out_beat_valid: vec![1, 1],
        out_beat_word_cols: vec![Some(100), Some(101)],
        flat_s1: std::sync::Arc::new(std::sync::OnceLock::new()),
        flat_s2: std::sync::Arc::new(std::sync::OnceLock::new()),
    }
}

pub fn pack_gf128_dot_rows(events: &[Gf128DotEvent], log_rows: usize) -> Vec<u64> {
    let t_m = 1usize << log_rows;
    assert!(events.len() <= t_m);
    let mut flat = vec![0u64; t_m * GF128_DOT_ROW_WORDS];
    flat.par_chunks_exact_mut(GF128_DOT_ROW_WORDS)
        .enumerate()
        .for_each(|(i, row)| {
            if let Some(ev) = events.get(i) {
                row[W_COPROC_CTRL] = 1u64 << BIT_COPROC_EN;
                row[W_COPROC_CID] = ev.call_id;
                row[2..4].copy_from_slice(&ev.acc_in);
                for k in 0..16 {
                    row[4 + 2 * k..6 + 2 * k].copy_from_slice(&ev.a[k]);
                    row[36 + 2 * k..38 + 2 * k].copy_from_slice(&ev.b[k]);
                    row[68 + 2 * k..70 + 2 * k].copy_from_slice(&ev.prod[k]);
                }
                row[100..102].copy_from_slice(&ev.acc_out);
            }
        });
    flat
}

// =============================================================================
// 16-Lane Elementwise GF(2^128) Multiply Precompile (`SYS_GF128_MUL16 = 0x0107`)
// =============================================================================

pub const GF128_MUL16_ROW_LOG_BITS: usize = 13; // 8,192 bits = 128 x u64
pub const GF128_MUL16_ROW_WORDS: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Gf128Mul16Event {
    pub call_id: u64,
    pub a: [[u64; 2]; 16],
    pub b: [[u64; 2]; 16],
    pub c: [[u64; 2]; 16],
}

impl Gf128Mul16Event {
    #[inline]
    fn from_raw_128(limbs: [u64; 2]) -> Gf128 {
        Gf128((limbs[0] as u128) | ((limbs[1] as u128) << 64))
    }

    #[inline]
    fn to_raw_128(v: Gf128) -> [u64; 2] {
        [v.0 as u64, (v.0 >> 64) as u64]
    }

    pub fn eval(call_id: u64, a: [[u64; 2]; 16], b: [[u64; 2]; 16]) -> Self {
        let mut c = [[0u64; 2]; 16];
        for i in 0..16 {
            let p = Self::from_raw_128(a[i]) * Self::from_raw_128(b[i]);
            c[i] = Self::to_raw_128(p);
        }
        Self { call_id, a, b, c }
    }

    /// Evaluate directly from 64 raw 64-bit DMA input words: `[a[0..16] (32), b[0..16] (32)]`.
    pub fn from_dma_words(call_id: u64, words: &[u64; 66]) -> Self {
        let mut a = [[0u64; 2]; 16];
        let mut b = [[0u64; 2]; 16];
        for i in 0..16 {
            a[i] = [words[2 * i], words[2 * i + 1]];
            b[i] = [words[32 + 2 * i], words[32 + 2 * i + 1]];
        }
        Self::eval(call_id, a, b)
    }
}

/// Build static `CoprocSpec` for `SYS_GF128_MUL16`:
/// - `16` `s2` rows (`s2_log_rows = 4`, `0` `s1` rows): `A_i * B_i = C_i` for `i = 0..16`.
/// - `in`: 64 beats (`a` words `2..34`, `b` words `34..66`, `in_log_beats = 6`).
/// - `out`: 32 beats (`c` words `66..98`, `out_log_beats = 5`).
/// Cached static `CoprocSpec` for `SYS_GF128_MUL16`.
pub fn gf128_mul16_coproc_spec_cached() -> &'static CoprocSpec {
    static CACHE: std::sync::OnceLock<CoprocSpec> = std::sync::OnceLock::new();
    CACHE.get_or_init(gf128_mul16_coproc_spec)
}

pub fn gf128_mul16_coproc_spec() -> CoprocSpec {
    let pack_128 = |start_word: usize| -> Vec<(u16, Gf128)> {
        let mut terms = Vec::with_capacity(128);
        let base = start_word * 64;
        for i in 0..128 {
            terms.push(((base + i) as u16, Gf128(1u128 << i)));
        }
        terms
    };

    let mut s2_rows = Vec::with_capacity(16);
    for i in 0..16 {
        s2_rows.push(SparseRow {
            a: pack_128(2 + 2 * i),
            b: pack_128(34 + 2 * i),
            c: pack_128(66 + 2 * i),
        });
    }

    let in_beat_valid = vec![1u8; 64];
    let in_beat_word_cols = (0..64).map(|b| Some(2 + b)).collect();
    let out_beat_valid = vec![1u8; 32];
    let out_beat_word_cols = (0..32).map(|b| Some(66 + b)).collect();

    CoprocSpec {
        kind: PrecompileKind::Gf128Mul16,
        tag: TAG_GF128_MUL16,
        row_log_bits: GF128_MUL16_ROW_LOG_BITS,
        bus_col_log_bits: GF128_MUL16_ROW_LOG_BITS,
        s1_log_rows: 0,
        s2_log_rows: 4,
        s1_rows: Vec::new(),
        s2_rows,
        s1_wide: Vec::new(),
        s2_wide: Vec::new(),
        in_log_beats: 6,
        in_beat_valid,
        in_beat_word_cols,
        out_log_beats: 5,
        out_beat_valid,
        out_beat_word_cols,
        flat_s1: std::sync::Arc::new(std::sync::OnceLock::new()),
        flat_s2: std::sync::Arc::new(std::sync::OnceLock::new()),
    }
}

pub fn pack_gf128_mul16_rows(events: &[Gf128Mul16Event], log_rows: usize) -> Vec<u64> {
    let t_m = 1usize << log_rows;
    assert!(events.len() <= t_m);
    let mut flat = vec![0u64; t_m * GF128_MUL16_ROW_WORDS];
    flat.par_chunks_exact_mut(GF128_MUL16_ROW_WORDS)
        .enumerate()
        .for_each(|(i, row)| {
            if let Some(ev) = events.get(i) {
                row[W_COPROC_CTRL] = 1u64 << BIT_COPROC_EN;
                row[W_COPROC_CID] = ev.call_id;
                for k in 0..16 {
                    row[2 + 2 * k..4 + 2 * k].copy_from_slice(&ev.a[k]);
                    row[34 + 2 * k..36 + 2 * k].copy_from_slice(&ev.b[k]);
                    row[66 + 2 * k..68 + 2 * k].copy_from_slice(&ev.c[k]);
                }
            }
        });
    flat
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mosaic::{commit_mosaic, open_mosaic, verify_mosaic, MosaicLayout};
    use crate::precompile::{pack_coproc_component, prove_coproc_bus, verify_coproc_bus};
    use crate::transcript::Transcript;

    #[test]
    fn gf128_precompile_r1cs_and_mosaic_end_to_end() {
        let spec = gf128_coproc_spec();
        let mut events = Vec::new();
        for i in 0..9u64 {
            let a_lo = 0x1234_5678_9abc_def0u64.wrapping_mul(i + 1);
            let a_hi = 0xfedc_ba98_7654_3210u64 ^ (i << 40);
            let b_lo = 0x0f1e_2d3c_4b5a_6978u64.wrapping_add(i * 17);
            let b_hi = 0x8000_0000_0000_0001u64 ^ (i << 12);
            events.push(Gf128Event::eval(i + 1, a_lo, a_hi, b_lo, b_hi));
        }
        let log_rows = 4;
        let flat = pack_gf128_rows(&events, log_rows);
        check_coproc_r1cs(&spec, &flat).unwrap();

        let layout = MosaicLayout::from_log_bits(&[log_rows + spec.row_log_bits]).unwrap();
        let mut packed = vec![Gf128::ZERO; layout.packed_len()];
        pack_coproc_component(&spec, &flat, log_rows, &mut packed);
        let committed = commit_mosaic(layout.clone(), packed).unwrap();

        let mut tp = Transcript::new(b"gf128-test");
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

        // Clean full verify
        let mut packed2 = vec![Gf128::ZERO; layout.packed_len()];
        pack_coproc_component(&spec, &flat, log_rows, &mut packed2);
        let cm2 = commit_mosaic(layout.clone(), packed2).unwrap().commitment().clone();
        let mut tv = Transcript::new(b"gf128-test");
        tv.absorb_bytes(b"root", &cm2.root);
        let rv_in = tv.challenge_vec(6);
        let bv_in: [Gf128; 4] = tv.challenge_vec(4).try_into().unwrap();
        let gv_in = tv.challenge_gf128();
        let rv_out = tv.challenge_vec(6);
        let bv_out: [Gf128; 4] = tv.challenge_vec(4).try_into().unwrap();
        let gv_out = tv.challenge_gf128();
        let (v_in, v_out, v_claims) = verify_coproc_bus(
            &spec, 0, &rv_in, &bv_in, gv_in, &rv_out, &bv_out, gv_out, &proof, &mut tv,
        )
        .unwrap();
        assert_eq!(v_in, proof.in_bus.gp_proof.root_prod);
        assert_eq!(v_out, proof.out_bus.gp_proof.root_prod);
        verify_mosaic(&layout, &cm2, &v_claims, &mosaic_proof, &mut tv).unwrap();

        // Tamper output bit in flat MUST fail R1CS!
        let mut bad_flat = flat.clone();
        bad_flat[6] ^= 1;
        assert!(check_coproc_r1cs(&spec, &bad_flat).is_err());

        // Tampering proof claim MUST fail verifier!
        let mut bad_proof = proof;
        bad_proof.row_w_eval += Gf128::ONE;
        let mut tv_bad = Transcript::new(b"gf128-test");
        tv_bad.absorb_bytes(b"root", &cm2.root);
        let rv_in2 = tv_bad.challenge_vec(6);
        let bv_in2: [Gf128; 4] = tv_bad.challenge_vec(4).try_into().unwrap();
        let gv_in2 = tv_bad.challenge_gf128();
        let rv_out2 = tv_bad.challenge_vec(6);
        let bv_out2: [Gf128; 4] = tv_bad.challenge_vec(4).try_into().unwrap();
        let gv_out2 = tv_bad.challenge_gf128();
        assert!(verify_coproc_bus(
            &spec, 0, &rv_in2, &bv_in2, gv_in2, &rv_out2, &bv_out2, gv_out2, &bad_proof, &mut tv_bad
        )
        .is_err());
    }

    #[test]
    fn gf128_dot16_r1cs_and_mosaic_end_to_end() {
        let spec = gf128_dot_coproc_spec();
        let mut events = Vec::new();
        for c in 0..5u64 {
            let acc_in = [0x1234_5678_9abc_def0 ^ c, 0xfedc_ba98_7654_3210 + c];
            let mut a = [[0u64; 2]; 16];
            let mut b = [[0u64; 2]; 16];
            for i in 0..16 {
                a[i] = [(i as u64 + 1) * 0x0102_0304 + c, 0x8000_0000_0000_0000u64 ^ (i as u64)];
                b[i] = [0xdead_beef_0000_0000u64 + (i as u64) * 19, 0x0011_2233_4455_6677 ^ c];
            }
            let ev = Gf128DotEvent::eval(c + 1, acc_in, a, b);
            let mut expected = Gf128((acc_in[0] as u128) | ((acc_in[1] as u128) << 64));
            let va: Vec<Gf128> = a.iter().map(|x| Gf128((x[0] as u128) | ((x[1] as u128) << 64))).collect();
            let vb: Vec<Gf128> = b.iter().map(|x| Gf128((x[0] as u128) | ((x[1] as u128) << 64))).collect();
            expected += Gf128::dot(&va, &vb);
            assert_eq!(Gf128((ev.acc_out[0] as u128) | ((ev.acc_out[1] as u128) << 64)), expected);
            events.push(ev);
        }

        let log_rows = 4;
        let flat = pack_gf128_dot_rows(&events, log_rows);
        check_coproc_r1cs(&spec, &flat).unwrap();

        let layout = MosaicLayout::from_log_bits(&[log_rows + spec.row_log_bits]).unwrap();
        let mut packed = vec![Gf128::ZERO; layout.packed_len()];
        pack_coproc_component(&spec, &flat, log_rows, &mut packed);
        let committed = commit_mosaic(layout.clone(), packed).unwrap();

        let mut tp = Transcript::new(b"gf128-dot-test");
        tp.absorb_bytes(b"root", &committed.commitment().root);
        let r_in_bit = tp.challenge_vec(6);
        let beta_in: [Gf128; 4] = tp.challenge_vec(4).try_into().unwrap();
        let gamma_in = tp.challenge_gf128();
        let r_out_bit = tp.challenge_vec(6);
        let beta_out: [Gf128; 4] = tp.challenge_vec(4).try_into().unwrap();
        let gamma_out = tp.challenge_gf128();
        let (proof, p_claims) = prove_coproc_bus(
            &spec, 0, &flat, log_rows, &r_in_bit, &beta_in, gamma_in, &r_out_bit, &beta_out, gamma_out, &mut tp,
        );
        let mosaic_proof = open_mosaic(committed, &p_claims, &mut tp).unwrap();

        let mut packed2 = vec![Gf128::ZERO; layout.packed_len()];
        pack_coproc_component(&spec, &flat, log_rows, &mut packed2);
        let cm2 = commit_mosaic(layout.clone(), packed2).unwrap().commitment().clone();
        let mut tv = Transcript::new(b"gf128-dot-test");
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

        // Tamper `acc_out` MUST fail R1CS!
        let mut bad_flat = flat.clone();
        bad_flat[100] ^= 1;
        assert!(check_coproc_r1cs(&spec, &bad_flat).is_err());
    }

    #[test]
    fn gf128_mul16_r1cs_and_mosaic_end_to_end() {
        let spec = gf128_mul16_coproc_spec();
        let mut events = Vec::new();
        for c in 0..5u64 {
            let mut a = [[0u64; 2]; 16];
            let mut b = [[0u64; 2]; 16];
            for i in 0..16 {
                a[i] = [(i as u64 + 1) * 0x0102_0304 + c, 0x8000_0000_0000_0000u64 ^ (i as u64)];
                b[i] = [0xdead_beef_0000_0000u64 + (i as u64) * 19, 0x0011_2233_4455_6677 ^ c];
            }
            events.push(Gf128Mul16Event::eval(c + 1, a, b));
        }

        let log_rows = 4;
        let flat = pack_gf128_mul16_rows(&events, log_rows);
        check_coproc_r1cs(&spec, &flat).unwrap();

        let layout = MosaicLayout::from_log_bits(&[log_rows + spec.row_log_bits]).unwrap();
        let mut packed = vec![Gf128::ZERO; layout.packed_len()];
        pack_coproc_component(&spec, &flat, log_rows, &mut packed);
        let committed = commit_mosaic(layout.clone(), packed).unwrap();

        let mut tp = Transcript::new(b"gf128-mul16-test");
        tp.absorb_bytes(b"root", &committed.commitment().root);
        let r_in_bit = tp.challenge_vec(6);
        let beta_in: [Gf128; 4] = tp.challenge_vec(4).try_into().unwrap();
        let gamma_in = tp.challenge_gf128();
        let r_out_bit = tp.challenge_vec(6);
        let beta_out: [Gf128; 4] = tp.challenge_vec(4).try_into().unwrap();
        let gamma_out = tp.challenge_gf128();
        let (proof, p_claims) = prove_coproc_bus(
            &spec, 0, &flat, log_rows, &r_in_bit, &beta_in, gamma_in, &r_out_bit, &beta_out, gamma_out, &mut tp,
        );
        let mosaic_proof = open_mosaic(committed, &p_claims, &mut tp).unwrap();

        let mut packed2 = vec![Gf128::ZERO; layout.packed_len()];
        pack_coproc_component(&spec, &flat, log_rows, &mut packed2);
        let cm2 = commit_mosaic(layout.clone(), packed2).unwrap().commitment().clone();
        let mut tv = Transcript::new(b"gf128-mul16-test");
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

        let mut bad_flat = flat.clone();
        bad_flat[66] ^= 1;
        assert!(check_coproc_r1cs(&spec, &bad_flat).is_err());
    }
}
