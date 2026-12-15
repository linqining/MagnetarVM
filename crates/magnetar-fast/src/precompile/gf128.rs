//! Native `GF(2^128)` multiplication precompile (`SYS_GF128_MUL = 0x0103`).
//!
//! Uses only `512` witness bits/call (`8` `u64` words) and **4 `s2` constraints**
//! over `GF(2^128)` (`0` carries, `0` `s1` gates!):
//!   Row 0: `A_pack * B_pack = C_pack` in `F_2[X] / (X^128 + X^7 + X^2 + X + 1)`
//!   Rows 1..3: `(1 + en) * A_pack = 0`, `(1 + en) * B_pack = 0`, `(1 + en) * C_pack = 0`.

use crate::bus::TAG_GF128;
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
        in_log_beats: 2,
        in_beat_valid: vec![1, 1, 1, 1],
        in_beat_word_cols: vec![Some(2), Some(3), Some(4), Some(5)],
        out_log_beats: 1,
        out_beat_valid: vec![1, 1],
        out_beat_word_cols: vec![Some(6), Some(7)],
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
}
