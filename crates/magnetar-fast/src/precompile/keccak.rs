//! Native Keccak-f[1600] permutation precompile (`SYS_KECCAK_PERMUTE = 0x0102`).
//!
//! Algebraic degree-2 binary circuit exploiting `Theta/Rho/Pi/Iota` linearity over `F_2`:
//! stores ONLY `state_in` (`1,600b`), `23` intermediate round states, and `state_out` (`1,600b`)
//! = **`40,128 <= 65,536` (`2^16`) witness bits/call**, `38,400 <= 65,536` `s1` (`F_2`) rows, `0` `s2` rows!

use crate::bus::TAG_KECCAK;
use crate::field::Gf128;
use crate::precompile::{
    check_coproc_r1cs, CoprocSpec, PrecompileKind, WideSparseRow, BIT_COPROC_EN, W_COPROC_CID,
    W_COPROC_CTRL,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

pub const KECCAK_ROW_LOG_BITS: usize = 16; // 65,536 bits = 1,024 x u64
pub const KECCAK_ROW_WORDS: usize = 1024;

const KECCAK_RC: [u64; 24] = [
    0x0000_0000_0000_0001,
    0x0000_0000_0000_8082,
    0x8000_0000_0000_808a,
    0x8000_0000_8000_8000,
    0x0000_0000_0000_808b,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8009,
    0x0000_0000_0000_008a,
    0x0000_0000_0000_0088,
    0x0000_0000_8000_8009,
    0x0000_0000_8000_000a,
    0x0000_0000_8000_808b,
    0x8000_0000_0000_008b,
    0x8000_0000_0000_8089,
    0x8000_0000_0000_8003,
    0x8000_0000_0000_8002,
    0x8000_0000_0000_0080,
    0x0000_0000_0000_800a,
    0x8000_0000_8000_000a,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8080,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8008,
];

const RHO_OFFSETS: [u32; 25] = [
    0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14,
];

/// Standard FIPS 202 Keccak-f[1600] permutation on 25 x `u64` lanes (`idx = x + 5*y`).
pub fn keccak_f1600(state: &mut [u64; 25]) {
    for &rc in &KECCAK_RC {
        let mut c = [0u64; 5];
        for x in 0..5 {
            c[x] = state[x] ^ state[x + 5] ^ state[x + 10] ^ state[x + 15] ^ state[x + 20];
        }
        let mut d = [0u64; 5];
        for x in 0..5 {
            d[x] = c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1);
        }
        let mut b = [0u64; 25];
        for y in 0..5 {
            for x in 0..5 {
                let idx = x + 5 * y;
                let nx = y;
                let ny = (2 * x + 3 * y) % 5;
                b[nx + 5 * ny] = (state[idx] ^ d[x]).rotate_left(RHO_OFFSETS[idx]);
            }
        }
        for y in 0..5 {
            for x in 0..5 {
                let row = 5 * y;
                state[row + x] = b[row + x] ^ ((!b[row + (x + 1) % 5]) & b[row + (x + 2) % 5]);
            }
        }
        state[0] ^= rc;
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeccakEvent {
    pub call_id: u64,
    pub state_in: [u64; 25],
    pub state_out: [u64; 25],
}

impl KeccakEvent {
    pub fn eval(call_id: u64, state_in: [u64; 25]) -> Self {
        let mut state_out = state_in;
        keccak_f1600(&mut state_out);
        Self {
            call_id,
            state_in,
            state_out,
        }
    }
}

fn xor_terms_f2(a: &[u16], b: &[u16]) -> Vec<u16> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    out.extend_from_slice(a);
    out.extend_from_slice(b);
    out.sort_unstable();
    let mut res = Vec::with_capacity(out.len());
    for v in out {
        if res.last() == Some(&v) {
            res.pop();
        } else {
            res.push(v);
        }
    }
    res
}

#[inline]
fn round_word_base(rnd: usize) -> usize {
    if rnd < 23 {
        52 + rnd * 25
    } else {
        27 // Final round (`rnd == 23`) outputs directly to `state_out` at words 27..52!
    }
}

/// Cached static `CoprocSpec` for `SYS_KECCAK_PERMUTE`.
pub fn keccak_coproc_spec_cached() -> &'static CoprocSpec {
    static CACHE: std::sync::OnceLock<CoprocSpec> = std::sync::OnceLock::new();
    CACHE.get_or_init(keccak_coproc_spec)
}

/// Build the static `CoprocSpec` for `SYS_KECCAK_PERMUTE`.
pub fn keccak_coproc_spec() -> CoprocSpec {
    let col_const_one = 1u32 << KECCAK_ROW_LOG_BITS;
    let col_en = (W_COPROC_CTRL * 64 + BIT_COPROC_EN) as u32;
    let mut s1_wide = Vec::with_capacity(24 * 1600);

    let state_cols = |base_word: usize| -> [[u16; 64]; 25] {
        core::array::from_fn(|lane| {
            let start = (base_word + lane) * 64;
            core::array::from_fn(|z| (start + z) as u16)
        })
    };

    let mut cur_in: [[[u16; 1]; 64]; 25] = core::array::from_fn(|lane| {
        let cols = state_cols(2)[lane];
        core::array::from_fn(|z| [cols[z]])
    });

    for rnd in 0..24 {
        // Theta C[x][z] = XOR_{y=0..5} in[x + 5*y][z]
        let c: [[Vec<u16>; 64]; 5] = core::array::from_fn(|x| {
            core::array::from_fn(|z| {
                vec![
                    cur_in[x][z][0],
                    cur_in[x + 5][z][0],
                    cur_in[x + 10][z][0],
                    cur_in[x + 15][z][0],
                    cur_in[x + 20][z][0],
                ]
            })
        });
        let d: [[Vec<u16>; 64]; 5] = core::array::from_fn(|x| {
            core::array::from_fn(|z| {
                let p = (x + 4) % 5;
                let n = (x + 1) % 5;
                let rz = (z + 63) & 63;
                xor_terms_f2(&c[p][z], &c[n][rz])
            })
        });

        // Rho + Pi -> B[lane][z] (<= 11 terms each)
        let mut b: Vec<[Vec<u16>; 64]> = vec![core::array::from_fn(|_| Vec::new()); 25];
        for y in 0..5 {
            for x in 0..5 {
                let idx = x + 5 * y;
                let r = RHO_OFFSETS[idx] as usize;
                let nx = y;
                let ny = (2 * x + 3 * y) % 5;
                let nidx = nx + 5 * ny;
                for z in 0..64 {
                    let nz = (z + r) & 63;
                    b[nidx][nz] = xor_terms_f2(&[cur_in[idx][z][0]], &d[x][z]);
                }
            }
        }

        // Chi + Iota into `out_base`
        let out_base = round_word_base(rnd);
        let out_cols = state_cols(out_base);
        let rc = KECCAK_RC[rnd];
        for y in 0..5 {
            for x in 0..5 {
                let idx = x + 5 * y;
                let idx1 = ((x + 1) % 5) + 5 * y;
                let idx2 = ((x + 2) % 5) + 5 * y;
                for z in 0..64 {
                    let out_col = out_cols[idx][z];
                    let b0 = &b[idx][z];
                    let b1 = &b[idx1][z];
                    let b2 = &b[idx2][z];

                    // (1 ^ b1) * b2 = out ^ b0 ^ (rc_bit * en)
                    let mut a_terms = Vec::with_capacity(1 + b1.len());
                    a_terms.push((col_const_one, Gf128::ONE));
                    for &col in b1 {
                        a_terms.push((col as u32, Gf128::ONE));
                    }
                    let b_terms: Vec<(u32, Gf128)> =
                        b2.iter().map(|&col| (col as u32, Gf128::ONE)).collect();
                    let mut c_cols = xor_terms_f2(b0, &[out_col]);
                    if x == 0 && y == 0 && ((rc >> z) & 1) != 0 {
                        c_cols = xor_terms_f2(&c_cols, &[col_en as u16]);
                    }
                    let c_terms: Vec<(u32, Gf128)> =
                        c_cols.into_iter().map(|col| (col as u32, Gf128::ONE)).collect();
                    s1_wide.push(WideSparseRow {
                        a: a_terms,
                        b: b_terms,
                        c: c_terms,
                    });
                }
            }
        }

        cur_in = core::array::from_fn(|lane| {
            let cols = out_cols[lane];
            core::array::from_fn(|z| [cols[z]])
        });
    }

    debug_assert_eq!(s1_wide.len(), 24 * 1600);

    let mut in_beat_valid = vec![0u8; 32];
    let mut in_beat_word_cols = vec![None; 32];
    let mut out_beat_valid = vec![0u8; 32];
    let mut out_beat_word_cols = vec![None; 32];
    for i in 0..25 {
        in_beat_valid[i] = 1;
        in_beat_word_cols[i] = Some(2 + i);
        out_beat_valid[i] = 1;
        out_beat_word_cols[i] = Some(27 + i);
    }

    CoprocSpec {
        kind: PrecompileKind::Keccak,
        tag: TAG_KECCAK,
        row_log_bits: KECCAK_ROW_LOG_BITS,
        bus_col_log_bits: 12, // words 0..52 < 64 words = 4096 bits
        s1_log_rows: 16,      // 65,536 (>= 38,400)
        s2_log_rows: 0,
        s1_rows: Vec::new(),
        s2_rows: Vec::new(),
        s1_wide,
        s2_wide: Vec::new(),
        in_log_beats: 5,
        in_beat_valid,
        in_beat_word_cols,
        out_log_beats: 5,
        out_beat_valid,
        out_beat_word_cols,
        flat_s1: std::sync::Arc::new(std::sync::OnceLock::new()),
        flat_s2: std::sync::Arc::new(std::sync::OnceLock::new()),
    }
}

fn fill_keccak_row(row: &mut [u64], ev: &KeccakEvent) {
    row[W_COPROC_CTRL] = 1u64 << BIT_COPROC_EN;
    row[W_COPROC_CID] = ev.call_id;
    row[2..27].copy_from_slice(&ev.state_in);

    let mut state = ev.state_in;
    for (rnd, &rc) in KECCAK_RC.iter().enumerate() {
        let mut c = [0u64; 5];
        for x in 0..5 {
            c[x] = state[x] ^ state[x + 5] ^ state[x + 10] ^ state[x + 15] ^ state[x + 20];
        }
        let mut d = [0u64; 5];
        for x in 0..5 {
            d[x] = c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1);
        }
        let mut b = [0u64; 25];
        for y in 0..5 {
            for x in 0..5 {
                let idx = x + 5 * y;
                let nx = y;
                let ny = (2 * x + 3 * y) % 5;
                b[nx + 5 * ny] = (state[idx] ^ d[x]).rotate_left(RHO_OFFSETS[idx]);
            }
        }
        for y in 0..5 {
            for x in 0..5 {
                let r = 5 * y;
                state[r + x] = b[r + x] ^ ((!b[r + (x + 1) % 5]) & b[r + (x + 2) % 5]);
            }
        }
        state[0] ^= rc;
        let out_base = round_word_base(rnd);
        row[out_base..out_base + 25].copy_from_slice(&state);
    }
    debug_assert_eq!(row[27..52], ev.state_out);
    let _ = check_coproc_r1cs;
}

/// Pack `events` into power-of-two `flat_rows` (`2^log_rows * 1024` u64s).
pub fn pack_keccak_rows(events: &[KeccakEvent], log_rows: usize) -> Vec<u64> {
    let t_m = 1usize << log_rows;
    assert!(events.len() <= t_m);
    let mut flat = vec![0u64; t_m * KECCAK_ROW_WORDS];
    flat.par_chunks_exact_mut(KECCAK_ROW_WORDS)
        .enumerate()
        .for_each(|(i, row)| {
            if let Some(ev) = events.get(i) {
                fill_keccak_row(row, ev);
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
    fn keccak_precompile_nist_zero_vector_and_mosaic_end_to_end() {
        let spec = keccak_coproc_spec();
        assert_eq!(spec.s1_wide.len(), 38_400);

        // NIST Keccak-f[1600] vector on all-zero state (first two lanes verified against FIPS 202)
        let ev0 = KeccakEvent::eval(1, [0u64; 25]);
        assert_eq!(ev0.state_out[0], 0xf125_8f79_40e1_dde7u64);
        assert_eq!(ev0.state_out[1], 0x84d5_ccf9_33c0_478au64);
        assert_eq!(ev0.state_out[2], 0xd598_261e_a65a_a9eeu64);

        let ev1 = KeccakEvent::eval(2, ev0.state_out);
        let ev2 = KeccakEvent::eval(3, ev1.state_out);
        let events = [ev0, ev1, ev2];
        let log_rows = 4; // 16 rows (3 active + 13 zero padding)
        let flat = pack_keccak_rows(&events, log_rows);
        check_coproc_r1cs(&spec, &flat).unwrap();

        let layout = MosaicLayout::from_log_bits(&[log_rows + spec.row_log_bits]).unwrap();
        let mut packed = vec![Gf128::ZERO; layout.packed_len()];
        pack_coproc_component(&spec, &flat, log_rows, &mut packed);
        let committed = commit_mosaic(layout.clone(), packed).unwrap();
        let root = committed.commitment().clone();

        let mut tp = Transcript::new(b"keccak-test");
        tp.absorb_bytes(b"root", &root.root);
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

        let mut tv = Transcript::new(b"keccak-test");
        tv.absorb_bytes(b"root", &root.root);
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
        verify_mosaic(&layout, &root, &v_claims, &mosaic_proof, &mut tv).unwrap();

        // Tamper output lane bit MUST fail R1CS!
        let mut bad_flat = flat.clone();
        bad_flat[27] ^= 1;
        assert!(check_coproc_r1cs(&spec, &bad_flat).is_err());

        // Regression test: col_const_one = 65536 (not truncated to 0 == col_en!),
        // so setting en = 0 with non-zero b2 input and zero rounds/output MUST fail Chi `(!b1) & b2`!
        let mut forged_zero_en = vec![0u64; KECCAK_ROW_WORDS];
        forged_zero_en[2 + 2] = 1; // lane x=2, y=0 bit 0 -> b2 = 1 while b1 = 0, en = 0
        assert!(check_coproc_r1cs(&spec, &forged_zero_en).is_err());
    }
}
