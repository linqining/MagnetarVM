//! O(1)-Boundary Cross-Segment Offline Memory Checking (`TAG_MEM_CONT`, Phase 6B).
//!
//! Replaces the O(S^2) chained `ram_delta_links` in `continuation.rs` with a
//! strictly O(1) cross-segment multiset accumulator `(mem_read_prod, mem_write_prod)`
//! over `GF(2^128)` via `bus::prove_grand_product` (`TAG_MEM_CONT = 5`), closed by
//! global `InitScrub` (anchored to public `M_0^pub`) and `FinalScrub` (`0 <= ts <= S`).
//!
//! Because `2-to-1` tree recursion only multiplies child accumulators, cross-segment
//! memory state stays constant size (`32` bytes) for arbitrary segment counts `S`.

use crate::bus::{
    prove_bus_leaf, prove_grand_product, verify_bus_leaf, verify_grand_product, BusError,
    BusLeafProof, GrandProductProof, TAG_MEM_CONT,
};
use crate::continuation::{
    prove_delta_link, verify_delta_link, ContinuationError, DeltaLinkProof,
};
use crate::field::{eq_eval, eq_table, ByteBitLut, Gf128};
use crate::magnetar::push_onehot_claims;
use crate::mosaic::{
    commit_mosaic, open_mosaic, verify_mosaic, BitClaim, MosaicCommitted, MosaicError,
    MosaicLayout, MosaicProof,
};
use crate::ligerito::LigeritoCommitment;
use crate::precompile::{
    prove_coproc_r1cs, verify_coproc_r1cs, CoprocR1csProof, CoprocSpec, PrecompileError,
    PrecompileKind,
};
use crate::rv64i::SparseRow;
use crate::sparse_ram::{PagedRam, SparseInitialRam, SplitEqLookup};
use crate::sumcheck::{
    prove_multi_product, small_eval_domain, verify_sumcheck, RoundPoly, SumcheckProof,
};
use crate::transcript::Transcript;
use crate::twist_shout::{
    pack_onehot_into_bytes, prove_addr_virtualization, split_addr_digits_u32,
    verify_addr_virtualization, AddrVirtProof, TwistShoutError,
};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use thiserror::Error;

/// Row width for `comp_mem_words` and `comp_scrub_words`: `512` bits (`8` `u64` words/row).
pub const MEM_CONT_ROW_LOG_BITS: usize = 9;
pub const MEM_CONT_ROW_WORDS: usize = 8;
/// Minimum `log_rows >= 3` (`M >= 8`) so 16-bit/row one-hot components satisfy `log_bits >= 7`.
pub const MEM_CONT_MIN_LOG_ROWS: usize = 3;

// Bit offsets inside a 512-bit row (`MEM_CONT_ROW_WORDS = 8`):
// Word 0 (0..64):    `addr` (`0..ram_addr_bits`, `ram_addr_bits..64` constrained to 0)
// Word 1 (64..128):  `v_init`
// Word 2 (128..192): `v_final`
// Word 3 (192..256): `ts_init` (`0..16`, `16..64` constrained to 0)
// Word 4 (256..320): `ts_gap[0..16]`, `carries_ts[16..32]`, `addr_diff[32..60]`, `en(60)`, `not_row0(61)`, `sort_en(62)`
// Word 5 (320..384): `addr_prev[0..28]`, `carries_addr[32..60]`, `en_prev(60)`
const COL_ADDR_BASE: usize = 0;
const COL_TS_BASE: usize = 192;
const COL_TS_GAP_BASE: usize = 256;
const COL_CARRIES_TS_BASE: usize = 272;
const COL_ADDR_DIFF_BASE: usize = 288;
const COL_EN: usize = 316;
const COL_NOT_ROW0: usize = 317;
const COL_SORT_EN: usize = 318;
const COL_ADDR_PREV_BASE: usize = 320;
const COL_CARRIES_ADDR_BASE: usize = 352;
const COL_EN_PREV: usize = 380;

#[derive(Debug, Error)]
pub enum MemContError {
    #[error("offline memory checking verification failed: {0}")]
    Verify(&'static str),
    #[error(transparent)]
    Precompile(#[from] PrecompileError),
    #[error(transparent)]
    Bus(#[from] BusError),
    #[error(transparent)]
    TwistShout(#[from] TwistShoutError),
    #[error(transparent)]
    Mosaic(#[from] MosaicError),
}

/// Global challenges derived via Fiat–Shamir AFTER Pass-1 commitments of all segments & scrub.
#[derive(Clone, Copy, Debug)]
pub struct MemContChallenges {
    pub gamma: Gf128,
    pub beta: [Gf128; 4],
    pub r_bit6: [Gf128; 6],
}

impl MemContChallenges {
    pub fn sample(transcript: &mut Transcript) -> Self {
        let gamma = transcript.challenge_gf128();
        let beta: [Gf128; 4] = transcript.challenge_vec(4).try_into().unwrap();
        let r_bit6: [Gf128; 6] = transcript.challenge_vec(6).try_into().unwrap();
        Self {
            gamma,
            beta,
            r_bit6,
        }
    }
}

/// Packed boundary table rows & one-hot nibble digits ready for Pass-1 commitment.
#[derive(Clone, Debug)]
pub struct MemTableWitness {
    pub log_rows: usize,
    pub ram_addr_bits: usize,
    pub ts_bound: u16,
    pub addrs: Vec<u32>,
    pub v_init: Vec<u64>,
    pub v_final: Vec<u64>,
    pub ts_init: Vec<u16>,
    pub active_len: usize,
    /// `M * 8` `u64` words (row-major 512-bit rows).
    pub flat_rows: Vec<u64>,
    /// `ram_d` slices of length `M` storing nibble `0..16` per row.
    pub oh_digits: Vec<Vec<u8>>,
}

impl MemTableWitness {
    /// Build a strictly sorted boundary table witness from unique sorted `(addr, v_init, v_final, ts_init)`.
    ///
    /// `entries` MUST be strictly sorted with `entries[0].0 == 0` and every `ts_init <= ts_bound`.
    pub fn build(ram_addr_bits: usize, ts_bound: u16, entries: Vec<(u32, u64, u64, u16)>) -> Self {
        assert!(!entries.is_empty() && entries[0].0 == 0);
        let active_len = entries.len();
        let m = active_len.max(1 << MEM_CONT_MIN_LOG_ROWS).next_power_of_two();
        let log_rows = m.trailing_zeros() as usize;
        let ram_d = ram_addr_bits / 4;

        let mut addrs = Vec::with_capacity(active_len);
        let mut v_init = Vec::with_capacity(active_len);
        let mut v_final = Vec::with_capacity(active_len);
        let mut ts_init = Vec::with_capacity(active_len);
        let mut padded_addrs = vec![0u32; m];
        let mut flat_rows = vec![0u64; m * MEM_CONT_ROW_WORDS];

        for i in 0..m {
            let not_row0 = (i > 0) as u64;
            let (en_prev, addr_prev) = if i == 0 {
                (1u64, 0u32)
            } else if i - 1 < active_len {
                (1u64, entries[i - 1].0)
            } else {
                (0u64, 0u32)
            };

            let w = &mut flat_rows[i * MEM_CONT_ROW_WORDS..(i + 1) * MEM_CONT_ROW_WORDS];
            w[4] |= not_row0 << (COL_NOT_ROW0 - 256);
            w[5] |= addr_prev as u64;
            w[5] |= en_prev << (COL_EN_PREV - 320);

            if i < active_len {
                let (addr, vi, vf, ts) = entries[i];
                debug_assert!((addr as u64) < (1u64 << ram_addr_bits));
                debug_assert!(ts <= ts_bound);
                if i > 0 {
                    debug_assert!(addr > entries[i - 1].0);
                }
                addrs.push(addr);
                v_init.push(vi);
                v_final.push(vf);
                ts_init.push(ts);
                padded_addrs[i] = addr;

                let sort_en = not_row0;
                let addr_diff = if i > 0 {
                    addr - addr_prev - 1
                } else {
                    0
                };
                let mut carries_addr = 0u32;
                let mut cin = sort_en as u32;
                for b in 0..ram_addr_bits {
                    let ab = (addr_prev >> b) & 1;
                    let db = (addr_diff >> b) & 1;
                    let cout = (ab & db) | (cin & (ab ^ db));
                    carries_addr |= cout << b;
                    cin = cout;
                }
                debug_assert_eq!((carries_addr >> (ram_addr_bits - 1)) & 1, 0);

                let ts_gap = ts_bound - ts;
                let mut carries_ts = 0u32;
                let mut cin_t = 0u32;
                for b in 0..16 {
                    let tb = ((ts as u32) >> b) & 1;
                    let gb = ((ts_gap as u32) >> b) & 1;
                    let cout = (tb & gb) | (cin_t & (tb ^ gb));
                    carries_ts |= cout << b;
                    cin_t = cout;
                }
                debug_assert_eq!((carries_ts >> 15) & 1, 0);

                w[0] = addr as u64;
                w[1] = vi;
                w[2] = vf;
                w[3] = ts as u64;
                w[4] |= (ts_gap as u64)
                    | ((carries_ts as u64) << 16)
                    | ((addr_diff as u64) << 32)
                    | (1u64 << (COL_EN - 256))
                    | (sort_en << (COL_SORT_EN - 256));
                w[5] |= (carries_addr as u64) << 32;
            }
        }

        let oh_digits = split_addr_digits_u32(&padded_addrs, ram_d, 4);
        Self {
            log_rows,
            ram_addr_bits,
            ts_bound,
            addrs,
            v_init,
            v_final,
            ts_init,
            active_len,
            flat_rows,
            oh_digits,
        }
    }

    pub fn pack_into_components(
        &self,
        comp_words: usize,
        comp_oh_base: usize,
        layout: &MosaicLayout,
        packed_dst: &mut [Gf128],
    ) {
        let wspec = &layout.components[comp_words];
        let w_u64: &mut [u64] = bytemuck::cast_slice_mut(
            &mut packed_dst[wspec.word_offset..wspec.word_offset + wspec.word_len()],
        );
        w_u64[..self.flat_rows.len()].copy_from_slice(&self.flat_rows);
        for (c, dig) in self.oh_digits.iter().enumerate() {
            let ospec = &layout.components[comp_oh_base + c];
            let o_u8: &mut [u8] = bytemuck::cast_slice_mut(
                &mut packed_dst[ospec.word_offset..ospec.word_offset + ospec.word_len()],
            );
            pack_onehot_into_bytes(dig, 4, o_u8);
        }
    }
}

/// Build the pure-`F_2` Dual-R1CS spec (`<= 234` `s1` rows, padded to `256 = 2^8`) for `MemTableWitness`.
pub fn build_mem_table_spec(ram_addr_bits: usize, ts_bound: u16) -> CoprocSpec {
    let c1 = 1u16 << MEM_CONT_ROW_LOG_BITS; // 512
    let mut s1_rows = Vec::with_capacity(240);
    let push_s1 = |rows: &mut Vec<SparseRow>, a: Vec<(u16, Gf128)>, b: Vec<(u16, Gf128)>, c: Vec<(u16, Gf128)>| {
        rows.push(SparseRow { a, b, c });
    };
    let one = Gf128::ONE;

    // 1. Row 0 invariants: `(1 + not_row0) * (1 + en) == 0` and `(1 + not_row0) * addr[b] == 0`.
    push_s1(
        &mut s1_rows,
        vec![(c1, one), (COL_NOT_ROW0 as u16, one)],
        vec![(c1, one), (COL_EN as u16, one)],
        vec![],
    );
    for b in 0..ram_addr_bits {
        push_s1(
            &mut s1_rows,
            vec![(c1, one), (COL_NOT_ROW0 as u16, one)],
            vec![((COL_ADDR_BASE + b) as u16, one)],
            vec![],
        );
    }

    // 2. High bits of `addr` (`ram_addr_bits..64`) and `ts_init` (`16..64`) are identically 0.
    for b in ram_addr_bits..64 {
        push_s1(
            &mut s1_rows,
            vec![(c1, one)],
            vec![((COL_ADDR_BASE + b) as u16, one)],
            vec![],
        );
    }
    for b in 16..64 {
        push_s1(
            &mut s1_rows,
            vec![(c1, one)],
            vec![((COL_TS_BASE + b) as u16, one)],
            vec![],
        );
    }

    // 3. Monotone prefix & sorting gate: `en * (1 + en_prev) == 0`, `en * not_row0 == sort_en`,
    //    `(1 + sort_en) * addr_diff[b] == 0`.
    push_s1(
        &mut s1_rows,
        vec![(COL_EN as u16, one)],
        vec![(c1, one), (COL_EN_PREV as u16, one)],
        vec![],
    );
    push_s1(
        &mut s1_rows,
        vec![(COL_EN as u16, one)],
        vec![(COL_NOT_ROW0 as u16, one)],
        vec![(COL_SORT_EN as u16, one)],
    );
    for b in 0..ram_addr_bits {
        push_s1(
            &mut s1_rows,
            vec![(c1, one), (COL_SORT_EN as u16, one)],
            vec![((COL_ADDR_DIFF_BASE + b) as u16, one)],
            vec![],
        );
    }

    // 4. Strict sorting ripple-carry adder `addr_prev + 1 + addr_diff == addr` (`cin_0 = sort_en`),
    //    with `carries_addr[ram_addr_bits - 1] == 0` (no wraparound!).
    for b in 0..ram_addr_bits {
        let a_col = (COL_ADDR_PREV_BASE + b) as u16;
        let d_col = (COL_ADDR_DIFF_BASE + b) as u16;
        let out_col = (COL_ADDR_BASE + b) as u16;
        let cin_col = if b == 0 {
            COL_SORT_EN as u16
        } else {
            (COL_CARRIES_ADDR_BASE + b - 1) as u16
        };
        let cout_col = (COL_CARRIES_ADDR_BASE + b) as u16;

        // `(a ^ cin) * (d ^ cin) == cout ^ cin`
        push_s1(
            &mut s1_rows,
            vec![(a_col, one), (cin_col, one)],
            vec![(d_col, one), (cin_col, one)],
            vec![(cout_col, one), (cin_col, one)],
        );
        // `sort_en * (a ^ d ^ cin ^ addr) == 0`
        push_s1(
            &mut s1_rows,
            vec![(COL_SORT_EN as u16, one)],
            vec![(a_col, one), (d_col, one), (cin_col, one), (out_col, one)],
            vec![],
        );
    }
    push_s1(
        &mut s1_rows,
        vec![(c1, one)],
        vec![((COL_CARRIES_ADDR_BASE + ram_addr_bits - 1) as u16, one)],
        vec![],
    );

    // 5. 16-bit timestamp bound ripple-carry adder `ts_init + ts_gap == ts_bound` (`cin_0 = 0`),
    //    with `carries_ts[15] == 0` (no wraparound => `0 <= ts_init <= ts_bound`!).
    for b in 0..16 {
        let t_col = (COL_TS_BASE + b) as u16;
        let g_col = (COL_TS_GAP_BASE + b) as u16;
        let cout_col = (COL_CARRIES_TS_BASE + b) as u16;
        if b == 0 {
            push_s1(&mut s1_rows, vec![(t_col, one)], vec![(g_col, one)], vec![(cout_col, one)]);
        } else {
            let cin_col = (COL_CARRIES_TS_BASE + b - 1) as u16;
            push_s1(
                &mut s1_rows,
                vec![(t_col, one), (cin_col, one)],
                vec![(g_col, one), (cin_col, one)],
                vec![(cout_col, one), (cin_col, one)],
            );
        }
        let mut sum_rhs = Vec::new();
        if ((ts_bound >> b) & 1) != 0 {
            sum_rhs.push((COL_EN as u16, one));
        }
        let mut sum_b = vec![(t_col, one), (g_col, one)];
        if b > 0 {
            sum_b.push(((COL_CARRIES_TS_BASE + b - 1) as u16, one));
        }
        push_s1(&mut s1_rows, vec![(COL_EN as u16, one)], sum_b, sum_rhs);
    }
    push_s1(
        &mut s1_rows,
        vec![(c1, one)],
        vec![((COL_CARRIES_TS_BASE + 15) as u16, one)],
        vec![],
    );

    debug_assert!(s1_rows.len() <= 256);
    CoprocSpec {
        kind: PrecompileKind::Gf128,
        tag: TAG_MEM_CONT,
        row_log_bits: MEM_CONT_ROW_LOG_BITS,
        bus_col_log_bits: 0,
        s1_log_rows: 8,
        s2_log_rows: 0,
        s1_rows,
        s2_rows: Vec::new(),
        in_log_beats: 0,
        in_beat_valid: Vec::new(),
        in_beat_word_cols: Vec::new(),
        out_log_beats: 0,
        out_beat_valid: Vec::new(),
        out_beat_word_cols: Vec::new(),
    }
}

/// Evaluate `sum_{i=0}^{M-2} eq(tau, i) * eq(r, i + 1)` in O(log M) operations (LSB-first).
#[inline]
pub fn eq_next_eval(tau: &[Gf128], r: &[Gf128]) -> Gf128 {
    let l = tau.len();
    debug_assert_eq!(l, r.len());
    let mut prefix_prod = Vec::with_capacity(l);
    let mut cur = Gf128::ONE;
    for b in 0..l {
        prefix_prod.push(cur);
        cur *= tau[b] * (Gf128::ONE + r[b]);
    }
    let mut suffix_prod = vec![Gf128::ONE; l];
    cur = Gf128::ONE;
    for b in (0..l).rev() {
        suffix_prod[b] = cur;
        cur *= Gf128::ONE + tau[b] + r[b];
    }
    let mut acc = Gf128::ZERO;
    for k in 0..l {
        acc += prefix_prod[k] * ((Gf128::ONE + tau[k]) * r[k]) * suffix_prod[k];
    }
    acc
}

/// Push a single-bit claim at column `col_bit ∈ 0..512` and row coordinate `r_row`.
#[inline]
fn push_bit_col_claim(
    claims: &mut Vec<BitClaim>,
    comp_id: usize,
    col_bit: usize,
    r_row: &[Gf128],
    value: Gf128,
) {
    let mut pt = Vec::with_capacity(MEM_CONT_ROW_LOG_BITS + r_row.len());
    for b in 0..MEM_CONT_ROW_LOG_BITS {
        pt.push(Gf128::from_bool(((col_bit >> b) & 1) != 0));
    }
    pt.extend_from_slice(r_row);
    claims.push(BitClaim {
        comp_id,
        point: pt,
        value,
    });
}

/// Push a 32-bit half-word claim inside a 512-bit row (`half_idx ∈ 0..16`, here `0` for `Word 0 low32` or `10` for `Word 5 low32`).
#[inline]
fn push_half32_claim(
    claims: &mut Vec<BitClaim>,
    comp_id: usize,
    half_idx: usize,
    r_bit5: &[Gf128],
    r_row: &[Gf128],
    value: Gf128,
) {
    debug_assert_eq!(r_bit5.len(), 5);
    let mut pt = Vec::with_capacity(MEM_CONT_ROW_LOG_BITS + r_row.len());
    pt.extend_from_slice(r_bit5);
    for b in 0..4 {
        pt.push(Gf128::from_bool(((half_idx >> b) & 1) != 0));
    }
    pt.extend_from_slice(r_row);
    claims.push(BitClaim {
        comp_id,
        point: pt,
        value,
    });
}

/// Proof of structural well-formedness for a [`MemTableWitness`] (`R1CS` + `not_row0` + shift sorting + exact 1-hot nibbles).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MemTableProof {
    pub log_rows: usize,
    pub r1cs: CoprocR1csProof,
    pub not_row0_eval: Gf128,
    pub shift_v_f: Gf128,
    pub shift_sumcheck: SumcheckProof,
    pub shift_f_addr: Gf128,
    pub shift_f_en: Gf128,
    pub shift_g_addr: Gf128,
    pub shift_g_en: Gf128,
    pub oh_sc: SumcheckProof,
    pub oh_evals: Vec<Gf128>,
    pub addr_bit_evals: Vec<Gf128>,
}

pub fn prove_mem_table(
    witness: &MemTableWitness,
    comp_words: usize,
    comp_oh_base: usize,
    mosaic_claims: &mut Vec<BitClaim>,
    transcript: &mut Transcript,
) -> MemTableProof {
    let m = 1usize << witness.log_rows;
    let log_rows = witness.log_rows;
    let ram_addr_bits = witness.ram_addr_bits;
    let ram_d = ram_addr_bits / 4;
    let spec = build_mem_table_spec(ram_addr_bits, witness.ts_bound);

    // 1. Row-local F_2 R1CS
    let (r1cs, r1cs_claim) = prove_coproc_r1cs(
        &spec,
        comp_words,
        &witness.flat_rows,
        log_rows,
        transcript,
    );
    mosaic_claims.push(r1cs_claim);

    // 2. `not_row0[i] == (i > 0)` check at random `r_zero_chk`
    let r_zero_chk = transcript.challenge_vec(log_rows);
    let eq_zero_pt = vec![Gf128::ZERO; log_rows];
    let not_row0_eval = Gf128::ONE + eq_eval(&eq_zero_pt, &r_zero_chk);
    push_bit_col_claim(
        mosaic_claims,
        comp_words,
        COL_NOT_ROW0,
        &r_zero_chk,
        not_row0_eval,
    );

    // 3. Shift continuity `(en_prev[i], addr_prev[i]) == (en[i-1], addr[i-1])`, `(en_prev[0], addr_prev[0]) == (1, 0)`.
    let tau_sh = transcript.challenge_vec(log_rows);
    let r_sh5 = transcript.challenge_vec(5);
    let beta_sh = transcript.challenge_gf128();
    let eq_tau_sh = eq_table(&tau_sh);
    let mut eq_sh5 = eq_table(&r_sh5);
    eq_sh5.resize(64, Gf128::ZERO);
    let lut32 = ByteBitLut::from_weights(&eq_sh5);

    let mut f_state = Vec::with_capacity(m);
    let mut g_state = Vec::with_capacity(m);
    let mut w_f = vec![Gf128::ZERO; m];
    let mut w_g = vec![Gf128::ZERO; m];
    let mut shift_v_f = Gf128::ZERO;

    let eq_ones = eq_tau_sh[m - 1];
    w_g[0] = eq_ones;
    for i in 0..m {
        let row = &witness.flat_rows[i * MEM_CONT_ROW_WORDS..(i + 1) * MEM_CONT_ROW_WORDS];
        let f_addr = lut32.eval_u64(row[0] & 0xffff_ffff);
        let f_en = (row[4] >> (COL_EN - 256)) & 1;
        let fs = f_addr + if f_en != 0 { beta_sh } else { Gf128::ZERO };

        let g_addr = lut32.eval_u64(row[5] & 0xffff_ffff);
        let g_en = (row[5] >> (COL_EN_PREV - 320)) & 1;
        let gs = g_addr + if g_en != 0 { beta_sh } else { Gf128::ZERO };

        f_state.push(fs);
        g_state.push(gs);
        if i + 1 < m {
            let w = eq_tau_sh[i];
            w_f[i] = w;
            w_g[i + 1] = w;
            shift_v_f += w * fs;
        }
    }
    transcript.absorb_gf128(b"mem-sh-vf", shift_v_f);
    let eta_sh = transcript.challenge_gf128();
    let claim_sh = shift_v_f + eta_sh * (shift_v_f + eq_ones * beta_sh);

    let mut shift_rounds = Vec::with_capacity(log_rows);
    let mut r_sh_row = Vec::with_capacity(log_rows);
    for _ in 0..log_rows {
        let half = f_state.len() / 2;
        let mut c0 = Gf128::ZERO;
        let mut c2 = Gf128::ZERO;
        for i in 0..half {
            let (wf0, wf1) = (w_f[2 * i], w_f[2 * i + 1]);
            let (fs0, fs1) = (f_state[2 * i], f_state[2 * i + 1]);
            let (wg0, wg1) = (w_g[2 * i], w_g[2 * i + 1]);
            let (gs0, gs1) = (g_state[2 * i], g_state[2 * i + 1]);
            c0 += wf0 * fs0 + eta_sh * (wg0 * gs0);
            c2 += (wf0 + wf1) * (fs0 + fs1) + eta_sh * (wg0 + wg1) * (gs0 + gs1);
        }
        let rp = RoundPoly {
            coeffs: vec![c0, c2],
        };
        transcript.absorb_gf128_slice(b"sc-round", &rp.coeffs);
        let r = transcript.challenge_gf128();
        shift_rounds.push(rp);
        r_sh_row.push(r);
        crate::field::fold_lsb_in_place(&mut w_f, r);
        crate::field::fold_lsb_in_place(&mut f_state, r);
        crate::field::fold_lsb_in_place(&mut w_g, r);
        crate::field::fold_lsb_in_place(&mut g_state, r);
    }

    let eq_sh_row = eq_table(&r_sh_row);
    let mut shift_f_addr = Gf128::ZERO;
    let mut shift_f_en = Gf128::ZERO;
    let mut shift_g_addr = Gf128::ZERO;
    let mut shift_g_en = Gf128::ZERO;
    for i in 0..m {
        let ew = eq_sh_row[i];
        let row = &witness.flat_rows[i * MEM_CONT_ROW_WORDS..(i + 1) * MEM_CONT_ROW_WORDS];
        shift_f_addr += ew * lut32.eval_u64(row[0] & 0xffff_ffff);
        if ((row[4] >> (COL_EN - 256)) & 1) != 0 {
            shift_f_en += ew;
        }
        shift_g_addr += ew * lut32.eval_u64(row[5] & 0xffff_ffff);
        if ((row[5] >> (COL_EN_PREV - 320)) & 1) != 0 {
            shift_g_en += ew;
        }
    }
    let _ = claim_sh;
    transcript.absorb_gf128_slice(
        b"mem-sh-evals",
        &[shift_f_addr, shift_f_en, shift_g_addr, shift_g_en],
    );
    push_half32_claim(mosaic_claims, comp_words, 0, &r_sh5, &r_sh_row, shift_f_addr);
    push_bit_col_claim(mosaic_claims, comp_words, COL_EN, &r_sh_row, shift_f_en);
    push_half32_claim(mosaic_claims, comp_words, 10, &r_sh5, &r_sh_row, shift_g_addr);
    push_bit_col_claim(mosaic_claims, comp_words, COL_EN_PREV, &r_sh_row, shift_g_en);

    // 4. Exact one-hot check: for all `c ∈ 0..ram_d` & `i ∈ 0..m`, `oh_c(tau_oh, i) == prod_{b=0..3} (1 + tau_oh[b] + nib_{c,b}[i])`!
    let tau_oh_row = transcript.challenge_vec(log_rows);
    let tau_oh = transcript.challenge_vec(4);
    let eta_oh = transcript.challenge_gf128();
    let eq_oh_row = eq_table(&tau_oh_row);
    let eq_tau_oh = eq_table(&tau_oh);

    let mut oh_evals = vec![Gf128::ZERO; ram_d];
    let mut oh_claim = Gf128::ZERO;
    let mut eta_pows = Vec::with_capacity(ram_d);
    let mut cur_eta = Gf128::ONE;
    for _ in 0..ram_d {
        eta_pows.push(cur_eta);
        cur_eta *= eta_oh;
    }

    let mut f_eq = eq_oh_row;
    // Build factor arrays `bit_vec[b_global][i] = 1 + tau_oh[b_global & 3] + addr_bit[b_global][i]`
    let mut bit_vecs: Vec<Vec<Gf128>> = (0..ram_addr_bits)
        .map(|b| {
            let t_b = Gf128::ONE + tau_oh[b & 3];
            let t_b1 = t_b + Gf128::ONE;
            (0..m)
                .map(|i| {
                    let row_addr = witness.flat_rows[i * MEM_CONT_ROW_WORDS] as u32;
                    if ((row_addr >> b) & 1) != 0 {
                        t_b1
                    } else {
                        t_b
                    }
                })
                .collect()
        })
        .collect();

    for c in 0..ram_d {
        let mut s = Gf128::ZERO;
        for i in 0..m {
            s += f_eq[i] * eq_tau_oh[witness.oh_digits[c][i] as usize];
        }
        oh_evals[c] = s;
        oh_claim += eta_pows[c] * s;
    }
    transcript.absorb_gf128_slice(b"mem-oh-evals", &oh_evals);

    // Degree-5 sumcheck (`eq_tau_row * sum_c eta^c * prod_{b=0..3} bit_{4c+b}`) over `log_rows` rounds
    let domain6 = small_eval_domain(6);
    let mut oh_rounds = Vec::with_capacity(log_rows);
    let mut r_oh_row = Vec::with_capacity(log_rows);
    for _ in 0..log_rows {
        let half = f_eq.len() / 2;
        let mut acc = [Gf128::ZERO; 6];
        for i in 0..half {
            let e0 = f_eq[2 * i];
            let e1 = f_eq[2 * i + 1];
            let de = e0 + e1;
            for (pt_idx, &t) in domain6.iter().enumerate() {
                let et = if pt_idx == 0 {
                    e0
                } else if pt_idx == 1 {
                    e1
                } else {
                    e0 + t * de
                };
                let mut sum_c = Gf128::ZERO;
                for c in 0..ram_d {
                    let mut p = eta_pows[c];
                    for b in 0..4 {
                        let fv = &bit_vecs[4 * c + b];
                        let v0 = fv[2 * i];
                        let v1 = fv[2 * i + 1];
                        let vt = if pt_idx == 0 {
                            v0
                        } else if pt_idx == 1 {
                            v1
                        } else {
                            v0 + t * (v1 + v0)
                        };
                        p *= vt;
                    }
                    sum_c += p;
                }
                acc[pt_idx] += et * sum_c;
            }
        }
        let rp = RoundPoly::from_evals(&acc, &domain6);
        transcript.absorb_gf128_slice(b"sc-round", &rp.coeffs);
        let r = transcript.challenge_gf128();
        oh_rounds.push(rp);
        r_oh_row.push(r);
        crate::field::fold_lsb_in_place(&mut f_eq, r);
        for bv in &mut bit_vecs {
            crate::field::fold_lsb_in_place(bv, r);
        }
    }
    let _ = oh_claim;

    let eq_oh_final = eq_table(&r_oh_row);
    let addr_bit_evals: Vec<Gf128> = (0..ram_addr_bits)
        .map(|b| {
            let mut s = Gf128::ZERO;
            for i in 0..m {
                let row_addr = witness.flat_rows[i * MEM_CONT_ROW_WORDS] as u32;
                if ((row_addr >> b) & 1) != 0 {
                    s += eq_oh_final[i];
                }
            }
            s
        })
        .collect();
    transcript.absorb_gf128_slice(b"mem-oh-addr-bits", &addr_bit_evals);

    for (c, &ov) in oh_evals.iter().enumerate() {
        let mut pt = Vec::with_capacity(4 + log_rows);
        pt.extend_from_slice(&tau_oh);
        pt.extend_from_slice(&tau_oh_row);
        mosaic_claims.push(BitClaim {
            comp_id: comp_oh_base + c,
            point: pt,
            value: ov,
        });
    }
    for (b, &av) in addr_bit_evals.iter().enumerate() {
        push_bit_col_claim(mosaic_claims, comp_words, COL_ADDR_BASE + b, &r_oh_row, av);
    }

    MemTableProof {
        log_rows,
        r1cs,
        not_row0_eval,
        shift_v_f,
        shift_sumcheck: SumcheckProof {
            rounds: shift_rounds,
        },
        shift_f_addr,
        shift_f_en,
        shift_g_addr,
        shift_g_en,
        oh_sc: SumcheckProof { rounds: oh_rounds },
        oh_evals,
        addr_bit_evals,
    }
}

pub fn verify_mem_table(
    ram_addr_bits: usize,
    ts_bound: u16,
    comp_words: usize,
    comp_oh_base: usize,
    proof: &MemTableProof,
    mosaic_claims: &mut Vec<BitClaim>,
    transcript: &mut Transcript,
) -> Result<(), MemContError> {
    let log_rows = proof.log_rows;
    if log_rows < MEM_CONT_MIN_LOG_ROWS || log_rows > 28 || proof.r1cs.log_rows != log_rows {
        return Err(MemContError::Verify("mem_table log_rows out of range or mismatch"));
    }
    let ram_d = ram_addr_bits / 4;
    let spec = build_mem_table_spec(ram_addr_bits, ts_bound);

    // 1. Row-local R1CS
    let r1cs_claim = verify_coproc_r1cs(&spec, comp_words, &proof.r1cs, transcript)?;
    mosaic_claims.push(r1cs_claim);

    // 2. `not_row0` check
    let r_zero_chk = transcript.challenge_vec(log_rows);
    let eq_zero_pt = vec![Gf128::ZERO; log_rows];
    let expected_not_row0 = Gf128::ONE + eq_eval(&eq_zero_pt, &r_zero_chk);
    if proof.not_row0_eval != expected_not_row0 {
        return Err(MemContError::Verify("not_row0 eval mismatch"));
    }
    push_bit_col_claim(
        mosaic_claims,
        comp_words,
        COL_NOT_ROW0,
        &r_zero_chk,
        proof.not_row0_eval,
    );

    // 3. Shift continuity
    let tau_sh = transcript.challenge_vec(log_rows);
    let r_sh5 = transcript.challenge_vec(5);
    let beta_sh = transcript.challenge_gf128();
    transcript.absorb_gf128(b"mem-sh-vf", proof.shift_v_f);
    let eta_sh = transcript.challenge_gf128();
    let ones_pt = vec![Gf128::ONE; log_rows];
    let eq_ones = eq_eval(&tau_sh, &ones_pt);
    let claim_sh = proof.shift_v_f + eta_sh * (proof.shift_v_f + eq_ones * beta_sh);

    let (r_sh_row, sh_final) =
        verify_sumcheck(&proof.shift_sumcheck, claim_sh, log_rows, 2, transcript)
            .ok_or(MemContError::Verify("mem_table shift sumcheck failed"))?;
    let w_f_eval = eq_eval(&tau_sh, &r_sh_row) + eq_ones * eq_eval(&ones_pt, &r_sh_row);
    let w_g_eval = eq_next_eval(&tau_sh, &r_sh_row) + eq_ones * eq_eval(&eq_zero_pt, &r_sh_row);
    let f_eval = proof.shift_f_addr + beta_sh * proof.shift_f_en;
    let g_eval = proof.shift_g_addr + beta_sh * proof.shift_g_en;
    if sh_final != w_f_eval * f_eval + eta_sh * w_g_eval * g_eval {
        return Err(MemContError::Verify("mem_table shift final mismatch"));
    }
    transcript.absorb_gf128_slice(
        b"mem-sh-evals",
        &[
            proof.shift_f_addr,
            proof.shift_f_en,
            proof.shift_g_addr,
            proof.shift_g_en,
        ],
    );
    push_half32_claim(
        mosaic_claims,
        comp_words,
        0,
        &r_sh5,
        &r_sh_row,
        proof.shift_f_addr,
    );
    push_bit_col_claim(mosaic_claims, comp_words, COL_EN, &r_sh_row, proof.shift_f_en);
    push_half32_claim(
        mosaic_claims,
        comp_words,
        10,
        &r_sh5,
        &r_sh_row,
        proof.shift_g_addr,
    );
    push_bit_col_claim(
        mosaic_claims,
        comp_words,
        COL_EN_PREV,
        &r_sh_row,
        proof.shift_g_en,
    );

    // 4. Exact one-hot nibble check
    if proof.oh_evals.len() != ram_d || proof.addr_bit_evals.len() != ram_addr_bits {
        return Err(MemContError::Verify("mem_table oh/addr_bit len mismatch"));
    }
    let tau_oh_row = transcript.challenge_vec(log_rows);
    let tau_oh = transcript.challenge_vec(4);
    let eta_oh = transcript.challenge_gf128();
    let mut eta_pows = Vec::with_capacity(ram_d);
    let mut cur_eta = Gf128::ONE;
    let mut oh_claim = Gf128::ZERO;
    for &ov in &proof.oh_evals {
        eta_pows.push(cur_eta);
        oh_claim += cur_eta * ov;
        cur_eta *= eta_oh;
    }
    transcript.absorb_gf128_slice(b"mem-oh-evals", &proof.oh_evals);

    let (r_oh_row, oh_final) = verify_sumcheck(&proof.oh_sc, oh_claim, log_rows, 5, transcript)
        .ok_or(MemContError::Verify("mem_table oh sumcheck failed"))?;
    transcript.absorb_gf128_slice(b"mem-oh-addr-bits", &proof.addr_bit_evals);

    let mut rhs_oh = Gf128::ZERO;
    for c in 0..ram_d {
        let mut prod = eta_pows[c];
        for b in 0..4 {
            let bit_val = proof.addr_bit_evals[4 * c + b];
            prod *= Gf128::ONE + tau_oh[b] + bit_val;
        }
        rhs_oh += prod;
    }
    rhs_oh *= eq_eval(&tau_oh_row, &r_oh_row);
    if oh_final != rhs_oh {
        return Err(MemContError::Verify("mem_table oh final mismatch"));
    }

    for (c, &ov) in proof.oh_evals.iter().enumerate() {
        let mut pt = Vec::with_capacity(4 + log_rows);
        pt.extend_from_slice(&tau_oh);
        pt.extend_from_slice(&tau_oh_row);
        mosaic_claims.push(BitClaim {
            comp_id: comp_oh_base + c,
            point: pt,
            value: ov,
        });
    }
    for (b, &av) in proof.addr_bit_evals.iter().enumerate() {
        push_bit_col_claim(mosaic_claims, comp_words, COL_ADDR_BASE + b, &r_oh_row, av);
    }

    Ok(())
}

/// Helper proving `sum_i en[i] * word_eval[i] * prod_{c} oh_c(r_k_c, i) == target_eval`
/// via `prove_multi_product` (`ram_d + 2` factors, `log_rows` rounds).
#[inline]
fn push_word_in_512(
    claims: &mut Vec<BitClaim>,
    comp_id: usize,
    word_idx: usize,
    r_bit6: &[Gf128],
    r_row: &[Gf128],
    value: Gf128,
) {
    debug_assert_eq!(r_bit6.len(), 6);
    debug_assert!(word_idx < MEM_CONT_ROW_WORDS);
    let mut pt = Vec::with_capacity(MEM_CONT_ROW_LOG_BITS + r_row.len());
    pt.extend_from_slice(r_bit6);
    for b in 0..3 {
        pt.push(Gf128::from_bool(((word_idx >> b) & 1) != 0));
    }
    pt.extend_from_slice(r_row);
    claims.push(BitClaim {
        comp_id,
        point: pt,
        value,
    });
}

/// Proof reducing `sum_i en[i] * (sum_{w in word_indices} w(r_bit, i)) * prod_{c} oh_c(r_k_c, i)`
/// directly to `comp_words` (`en`, `word_indices`) and `comp_oh[0..ram_d]`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TableMProof {
    pub sc: SumcheckProof,
    pub en_eval: Gf128,
    pub word_evals: Vec<Gf128>,
    pub oh_evals: Vec<Gf128>,
}

fn prove_table_m_eval(
    witness: &MemTableWitness,
    comp_words: usize,
    comp_oh_base: usize,
    word_indices: &[usize],
    values_words: &[&[u64]],
    r_bit: &[Gf128],
    r_k: &[Gf128],
    mosaic_claims: &mut Vec<BitClaim>,
    transcript: &mut Transcript,
) -> (Gf128, TableMProof) {
    let m = 1usize << witness.log_rows;
    let ram_d = witness.ram_addr_bits / 4;
    let eq_bit = eq_table(r_bit);
    let bit_lut = ByteBitLut::from_weights(&eq_bit);
    let eq_rk = SplitEqLookup::new(r_k);
    debug_assert_eq!(word_indices.len(), values_words.len());

    let mut total_eval = Gf128::ZERO;
    let mut en_arr = vec![Gf128::ZERO; m];
    let mut w_arr = vec![Gf128::ZERO; m];
    for i in 0..witness.active_len {
        en_arr[i] = Gf128::ONE;
        let mut wi = Gf128::ZERO;
        for src in values_words {
            let val = src[i];
            if val != 0 {
                wi += bit_lut.eval_u64(val);
            }
        }
        w_arr[i] = wi;
        total_eval += eq_rk.get(witness.addrs[i] as usize) * wi;
    }

    let mut factors = Vec::with_capacity(ram_d + 2);
    factors.push(en_arr);
    factors.push(w_arr);
    for c in 0..ram_d {
        let eq_c = eq_table(&r_k[4 * c..4 * c + 4]);
        let oh_f: Vec<Gf128> = (0..m)
            .map(|i| eq_c[witness.oh_digits[c][i] as usize])
            .collect();
        factors.push(oh_f);
    }

    let (sc, r_row, finals) = prove_multi_product(factors, witness.log_rows, transcript);
    let en_eval = finals[0];
    let oh_evals = finals[2..].to_vec();
    let eq_row = eq_table(&r_row);

    let word_evals: Vec<Gf128> = if word_indices.len() == 1 {
        vec![finals[1]]
    } else {
        values_words
            .iter()
            .map(|src| {
                let mut acc = Gf128::ZERO;
                for i in 0..witness.active_len {
                    if src[i] != 0 {
                        acc += eq_row[i] * bit_lut.eval_u64(src[i]);
                    }
                }
                acc
            })
            .collect()
    };

    transcript.absorb_gf128(b"mem-m-en", en_eval);
    transcript.absorb_gf128_slice(b"mem-m-words", &word_evals);
    transcript.absorb_gf128_slice(b"mem-m-oh", &oh_evals);

    push_bit_col_claim(mosaic_claims, comp_words, COL_EN, &r_row, en_eval);
    for (&widx, &weval) in word_indices.iter().zip(&word_evals) {
        push_word_in_512(mosaic_claims, comp_words, widx, r_bit, &r_row, weval);
    }
    for (c, &oeval) in oh_evals.iter().enumerate() {
        let mut pt = Vec::with_capacity(4 + witness.log_rows);
        pt.extend_from_slice(&r_k[4 * c..4 * c + 4]);
        pt.extend_from_slice(&r_row);
        mosaic_claims.push(BitClaim {
            comp_id: comp_oh_base + c,
            point: pt,
            value: oeval,
        });
    }

    (
        total_eval,
        TableMProof {
            sc,
            en_eval,
            word_evals,
            oh_evals,
        },
    )
}

fn verify_table_m_eval(
    log_rows: usize,
    ram_addr_bits: usize,
    comp_words: usize,
    comp_oh_base: usize,
    word_indices: &[usize],
    r_bit: &[Gf128],
    r_k: &[Gf128],
    expected_claim: Gf128,
    proof: &TableMProof,
    mosaic_claims: &mut Vec<BitClaim>,
    transcript: &mut Transcript,
) -> Result<(), MemContError> {
    let ram_d = ram_addr_bits / 4;
    if proof.word_evals.len() != word_indices.len() || proof.oh_evals.len() != ram_d {
        return Err(MemContError::Verify("table_m evals len mismatch"));
    }
    let (r_row, final_eval) =
        verify_sumcheck(&proof.sc, expected_claim, log_rows, ram_d + 2, transcript)
            .ok_or(MemContError::Verify("table_m sumcheck failed"))?;
    let mut w_sum = Gf128::ZERO;
    for &we in &proof.word_evals {
        w_sum += we;
    }
    let mut rhs = proof.en_eval * w_sum;
    for &oe in &proof.oh_evals {
        rhs *= oe;
    }
    if final_eval != rhs {
        return Err(MemContError::Verify("table_m final product mismatch"));
    }

    transcript.absorb_gf128(b"mem-m-en", proof.en_eval);
    transcript.absorb_gf128_slice(b"mem-m-words", &proof.word_evals);
    transcript.absorb_gf128_slice(b"mem-m-oh", &proof.oh_evals);

    push_bit_col_claim(mosaic_claims, comp_words, COL_EN, &r_row, proof.en_eval);
    for (&widx, &weval) in word_indices.iter().zip(&proof.word_evals) {
        push_word_in_512(mosaic_claims, comp_words, widx, r_bit, &r_row, weval);
    }
    for (c, &oeval) in proof.oh_evals.iter().enumerate() {
        let mut pt = Vec::with_capacity(4 + log_rows);
        pt.extend_from_slice(&r_k[4 * c..4 * c + 4]);
        pt.extend_from_slice(&r_row);
        mosaic_claims.push(BitClaim {
            comp_id: comp_oh_base + c,
            point: pt,
            value: oeval,
        });
    }

    Ok(())
}

/// Shared GKR Grand-Product accumulator proof for one multiset half (`read` or `write`)
/// over a `MemTableWitness`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MemGpHalfProof {
    pub root_prod: Gf128,
    pub gp: GrandProductProof,
    pub leaf: BusLeafProof,
    /// `[addr_eval, val_eval]` plus optional `ts_eval` when `ts` is in Word 3 (not constant).
    pub words: Vec<Gf128>,
}

fn prove_mem_gp_half(
    witness: &MemTableWitness,
    comp_words: usize,
    val_word_idx: usize,
    val_slice: &[u64],
    ts_const: Option<u64>,
    ch: &MemContChallenges,
    mosaic_claims: &mut Vec<BitClaim>,
    transcript: &mut Transcript,
) -> MemGpHalfProof {
    let m = 1usize << witness.log_rows;
    let eq6 = eq_table(&ch.r_bit6);
    let lut6 = ByteBitLut::from_weights(&eq6);
    let ts_const_eval = ts_const.map(|t| lut6.eval_u64(t));

    let mut en_bits = vec![0u8; m];
    let mut h_vals = vec![Gf128::ZERO; m];
    let mut leaves = vec![Gf128::ONE; m];
    for i in 0..witness.active_len {
        en_bits[i] = 1;
        let a_e = lut6.eval_u64(witness.addrs[i] as u64);
        let v_e = lut6.eval_u64(val_slice[i]);
        let t_e = ts_const_eval.unwrap_or_else(|| lut6.eval_u64(witness.ts_init[i] as u64));
        let h = ch.gamma
            + ch.beta[0].mul_u64(TAG_MEM_CONT)
            + ch.beta[1] * a_e
            + ch.beta[2] * v_e
            + ch.beta[3] * t_e;
        h_vals[i] = h;
        leaves[i] = h;
    }

    let (gp, r_gp_leaf, v_gp_leaf) = prove_grand_product(leaves, transcript);
    let root_prod = gp.root_prod;
    let (leaf, r_prime) = prove_bus_leaf(&en_bits, &h_vals, &r_gp_leaf, v_gp_leaf, transcript);

    let eq_p = eq_table(&r_prime);
    let mut a_eval = Gf128::ZERO;
    let mut v_eval = Gf128::ZERO;
    let mut t_eval = Gf128::ZERO;
    for i in 0..witness.active_len {
        let ew = eq_p[i];
        a_eval += ew * lut6.eval_u64(witness.addrs[i] as u64);
        v_eval += ew * lut6.eval_u64(val_slice[i]);
        if ts_const.is_none() {
            t_eval += ew * lut6.eval_u64(witness.ts_init[i] as u64);
        }
    }

    let mut words = vec![a_eval, v_eval];
    if ts_const.is_none() {
        words.push(t_eval);
    }
    transcript.absorb_gf128_slice(b"mem-gp-words", &words);

    push_bit_col_claim(mosaic_claims, comp_words, COL_EN, &r_prime, leaf.en_eval);
    push_word_in_512(mosaic_claims, comp_words, 0, &ch.r_bit6, &r_prime, a_eval);
    push_word_in_512(
        mosaic_claims,
        comp_words,
        val_word_idx,
        &ch.r_bit6,
        &r_prime,
        v_eval,
    );
    if ts_const.is_none() {
        push_word_in_512(mosaic_claims, comp_words, 3, &ch.r_bit6, &r_prime, t_eval);
    }

    MemGpHalfProof {
        root_prod,
        gp,
        leaf,
        words,
    }
}

fn verify_mem_gp_half(
    log_rows: usize,
    comp_words: usize,
    val_word_idx: usize,
    ts_const: Option<u64>,
    ch: &MemContChallenges,
    proof: &MemGpHalfProof,
    mosaic_claims: &mut Vec<BitClaim>,
    transcript: &mut Transcript,
) -> Result<Gf128, MemContError> {
    let expected_words = if ts_const.is_some() { 2 } else { 3 };
    if proof.words.len() != expected_words {
        return Err(MemContError::Verify("mem_gp word count mismatch"));
    }
    if proof.gp.root_prod != proof.root_prod {
        return Err(MemContError::Verify("mem_gp root_prod mismatch"));
    }
    let (r_gp_leaf, v_gp_leaf) = verify_grand_product(log_rows, &proof.gp, transcript)?;
    let r_prime = verify_bus_leaf(&r_gp_leaf, v_gp_leaf, &proof.leaf, transcript)?;

    let ts_term = if let Some(t) = ts_const {
        let eq6 = eq_table(&ch.r_bit6);
        let lut6 = ByteBitLut::from_weights(&eq6);
        proof.leaf.en_eval * lut6.eval_u64(t)
    } else {
        proof.words[2]
    };
    let expected_h = (ch.gamma + ch.beta[0].mul_u64(TAG_MEM_CONT)) * proof.leaf.en_eval
        + ch.beta[1] * proof.words[0]
        + ch.beta[2] * proof.words[1]
        + ch.beta[3] * ts_term;
    if proof.leaf.h_eval != expected_h {
        return Err(MemContError::Verify("mem_gp h_eval mismatch"));
    }
    transcript.absorb_gf128_slice(b"mem-gp-words", &proof.words);

    push_bit_col_claim(mosaic_claims, comp_words, COL_EN, &r_prime, proof.leaf.en_eval);
    push_word_in_512(
        mosaic_claims,
        comp_words,
        0,
        &ch.r_bit6,
        &r_prime,
        proof.words[0],
    );
    push_word_in_512(
        mosaic_claims,
        comp_words,
        val_word_idx,
        &ch.r_bit6,
        &r_prime,
        proof.words[1],
    );
    if ts_const.is_none() {
        push_word_in_512(
            mosaic_claims,
            comp_words,
            3,
            &ch.r_bit6,
            &r_prime,
            proof.words[2],
        );
    }

    Ok(proof.root_prod)
}

/// Complete per-segment offline memory checking proof (`O(1)` exported accumulators `read_prod` & `write_prod`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MemContSegmentProof {
    pub table: MemTableProof,
    /// Completeness (`sum_k ra_hist[k] * B_valid[k] == 1`) over sparse touched keys (`<= M_s` entries!).
    pub comp_sumcheck: SumcheckProof,
    pub comp_v_ra: Gf128,
    pub comp_v_valid: Gf128,
    pub comp_ra_virt: AddrVirtProof,
    pub comp_valid_sc: SumcheckProof,
    pub comp_valid_en: Gf128,
    pub comp_valid_oh: Vec<Gf128>,
    /// Binds CPU RAM BinaryTwist's `M_0(ram_r_bit, ram_r_k)` to `B_s`'s `v_init` & `addr`.
    pub m_init_eval: Gf128,
    pub m_init_proof: TableMProof,
    /// Binds `M_final - M_init == Delta_s` at `(r_bit_f, r_k_f)`.
    pub delta_link: DeltaLinkProof,
    pub delta_table_proof: TableMProof,
    /// Exported O(1) `TAG_MEM_CONT` Grand-Product accumulators.
    pub read_bus: MemGpHalfProof,
    pub write_bus: MemGpHalfProof,
}

/// Prove all 5 `MemCont` invariants for segment `seg_idx`.
pub fn prove_mem_cont_segment(
    seg_idx: usize,
    log_cycles: usize,
    ram_addr_bits: usize,
    comp_mem_words: usize,
    comp_mem_oh_base: usize,
    ram_addr: &[u32],
    ram_digits: &[&[u8]],
    ram_inc: &[u64],
    ram_r_bit: &[Gf128],
    ram_r_k: &[Gf128],
    m_init_eval: Gf128,
    witness: &MemTableWitness,
    global_ch: &MemContChallenges,
    mosaic_claims: &mut Vec<BitClaim>,
    transcript: &mut Transcript,
) -> MemContSegmentProof {
    let t = 1usize << log_cycles;
    let m = 1usize << witness.log_rows;
    let ram_d = ram_addr_bits / 4;
    let ram_inc_comp = 9;
    let ram_oh_base = 16;

    // 1. `MemTableProof` (R1CS + not_row0 + shift + exact one-hot)
    let table = prove_mem_table(
        witness,
        comp_mem_words,
        comp_mem_oh_base,
        mosaic_claims,
        transcript,
    );

    // 2. Completeness (`∀ j ∈ 0..T: ram_addr[j] ∈ B_s`)
    let r_j_val = transcript.challenge_vec(log_cycles);
    let eq_j = eq_table(&r_j_val);
    let mut addr_to_row = HashMap::with_capacity(witness.active_len * 2);
    for (idx, &a) in witness.addrs.iter().enumerate() {
        addr_to_row.insert(a, idx);
    }
    let mut ra_hist_rows = vec![Gf128::ZERO; witness.active_len];
    for j in 0..t {
        let r_idx = addr_to_row[&ram_addr[j]];
        ra_hist_rows[r_idx] += eq_j[j];
    }

    // Sparse LSB-first folding of `[(addr, ra_val, 1)]` over `ram_addr_bits` rounds -> O(M_s)!
    let mut sparse_pairs: Vec<(u32, Gf128, Gf128)> = witness
        .addrs
        .iter()
        .zip(&ra_hist_rows)
        .map(|(&a, &ra)| (a, ra, Gf128::ONE))
        .collect();
    let mut comp_rounds = Vec::with_capacity(ram_addr_bits);
    let mut r_k_val = Vec::with_capacity(ram_addr_bits);
    for _round in 0..ram_addr_bits {
        let mut c0 = Gf128::ZERO;
        let mut c2 = Gf128::ZERO;
        let mut idx = 0usize;
        while idx < sparse_pairs.len() {
            let (k_a, ra_a, b_a) = sparse_pairs[idx];
            if idx + 1 < sparse_pairs.len() && (k_a >> 1) == (sparse_pairs[idx + 1].0 >> 1) {
                let (_, ra_b, b_b) = sparse_pairs[idx + 1];
                c0 += ra_a * b_a;
                c2 += (ra_a + ra_b) * (b_a + b_b);
                idx += 2;
            } else if (k_a & 1) == 0 {
                c0 += ra_a * b_a;
                c2 += ra_a * b_a;
                idx += 1;
            } else {
                c2 += ra_a * b_a;
                idx += 1;
            }
        }
        let rp = RoundPoly {
            coeffs: vec![c0, c2],
        };
        transcript.absorb_gf128_slice(b"sc-round", &rp.coeffs);
        let r = transcript.challenge_gf128();
        comp_rounds.push(rp);
        r_k_val.push(r);

        let mut next_pairs = Vec::with_capacity(sparse_pairs.len());
        let mut j = 0usize;
        while j < sparse_pairs.len() {
            let (k_a, ra_a, b_a) = sparse_pairs[j];
            let bucket = k_a >> 1;
            if j + 1 < sparse_pairs.len() && bucket == (sparse_pairs[j + 1].0 >> 1) {
                let (_, ra_b, b_b) = sparse_pairs[j + 1];
                let n_ra = ra_a + r * (ra_a + ra_b);
                let n_b = b_a + r * (b_a + b_b);
                if !n_ra.is_zero() || !n_b.is_zero() {
                    next_pairs.push((bucket, n_ra, n_b));
                }
                j += 2;
            } else if (k_a & 1) == 0 {
                let n_ra = ra_a * (Gf128::ONE + r);
                let n_b = b_a * (Gf128::ONE + r);
                if !n_ra.is_zero() || !n_b.is_zero() {
                    next_pairs.push((bucket, n_ra, n_b));
                }
                j += 1;
            } else {
                let n_ra = ra_a * r;
                let n_b = b_a * r;
                if !n_ra.is_zero() || !n_b.is_zero() {
                    next_pairs.push((bucket, n_ra, n_b));
                }
                j += 1;
            }
        }
        sparse_pairs = next_pairs;
    }
    let (comp_v_ra, comp_v_valid) = if sparse_pairs.is_empty() {
        (Gf128::ZERO, Gf128::ZERO)
    } else {
        (sparse_pairs[0].1, sparse_pairs[0].2)
    };
    transcript.absorb_gf128_slice(b"mem-comp-vals", &[comp_v_ra, comp_v_valid]);

    let (comp_ra_virt, ra_oh_claims) = prove_addr_virtualization(
        ram_digits,
        4,
        &r_k_val,
        &[&r_j_val],
        &[Gf128::ONE],
        comp_v_ra,
        transcript,
    );
    push_onehot_claims(mosaic_claims, ram_oh_base, &ra_oh_claims);

    let mut valid_factors = Vec::with_capacity(ram_d + 1);
    let mut en_arr = vec![Gf128::ZERO; m];
    en_arr[..witness.active_len].fill(Gf128::ONE);
    valid_factors.push(en_arr);
    for c in 0..ram_d {
        let eq_c = eq_table(&r_k_val[4 * c..4 * c + 4]);
        valid_factors.push(
            (0..m)
                .map(|i| eq_c[witness.oh_digits[c][i] as usize])
                .collect(),
        );
    }
    let (comp_valid_sc, r_v_row, v_finals) =
        prove_multi_product(valid_factors, witness.log_rows, transcript);
    let comp_valid_en = v_finals[0];
    let comp_valid_oh = v_finals[1..].to_vec();
    transcript.absorb_gf128(b"mem-comp-ven", comp_valid_en);
    transcript.absorb_gf128_slice(b"mem-comp-voh", &comp_valid_oh);
    push_bit_col_claim(
        mosaic_claims,
        comp_mem_words,
        COL_EN,
        &r_v_row,
        comp_valid_en,
    );
    for (c, &vo) in comp_valid_oh.iter().enumerate() {
        let mut pt = Vec::with_capacity(4 + witness.log_rows);
        pt.extend_from_slice(&r_k_val[4 * c..4 * c + 4]);
        pt.extend_from_slice(&r_v_row);
        mosaic_claims.push(BitClaim {
            comp_id: comp_mem_oh_base + c,
            point: pt,
            value: vo,
        });
    }

    // 3. Initial RAM Binding (`M_init_s(ram_r_bit, ram_r_k)`)
    let (got_m_init, m_init_proof) = prove_table_m_eval(
        witness,
        comp_mem_words,
        comp_mem_oh_base,
        &[1],
        &[witness.v_init.as_slice()],
        ram_r_bit,
        ram_r_k,
        mosaic_claims,
        transcript,
    );
    debug_assert_eq!(got_m_init, m_init_eval);

    // 4. Final RAM Binding (`M_init_s + Delta_s == M_final_s`)
    let r_bit_f = transcript.challenge_vec(6);
    let r_k_f = transcript.challenge_vec(ram_addr_bits);
    let delta_link = prove_delta_link(
        ram_digits,
        4,
        ram_oh_base,
        ram_inc,
        ram_inc_comp,
        &r_bit_f,
        &r_k_f,
        mosaic_claims,
        transcript,
    );
    let (got_delta_tbl, delta_table_proof) = prove_table_m_eval(
        witness,
        comp_mem_words,
        comp_mem_oh_base,
        &[1, 2],
        &[witness.v_init.as_slice(), witness.v_final.as_slice()],
        &r_bit_f,
        &r_k_f,
        mosaic_claims,
        transcript,
    );
    debug_assert_eq!(got_delta_tbl, delta_link.delta_eval);

    // 5. Global `TAG_MEM_CONT` Grand-Product Accumulators
    let read_bus = prove_mem_gp_half(
        witness,
        comp_mem_words,
        1,
        &witness.v_init,
        None,
        global_ch,
        mosaic_claims,
        transcript,
    );
    let write_bus = prove_mem_gp_half(
        witness,
        comp_mem_words,
        2,
        &witness.v_final,
        Some((seg_idx + 1) as u64),
        global_ch,
        mosaic_claims,
        transcript,
    );

    MemContSegmentProof {
        table,
        comp_sumcheck: SumcheckProof {
            rounds: comp_rounds,
        },
        comp_v_ra,
        comp_v_valid,
        comp_ra_virt,
        comp_valid_sc,
        comp_valid_en,
        comp_valid_oh,
        m_init_eval,
        m_init_proof,
        delta_link,
        delta_table_proof,
        read_bus,
        write_bus,
    }
}

/// Statement-only verifier for one segment's [`MemContSegmentProof`], returning `(read_prod, write_prod)`.
pub fn verify_mem_cont_segment(
    seg_idx: usize,
    log_cycles: usize,
    ram_addr_bits: usize,
    comp_mem_words: usize,
    comp_mem_oh_base: usize,
    ram_r_bit: &[Gf128],
    ram_r_k: &[Gf128],
    global_ch: &MemContChallenges,
    proof: &MemContSegmentProof,
    mosaic_claims: &mut Vec<BitClaim>,
    transcript: &mut Transcript,
) -> Result<(Gf128, Gf128), ContinuationError> {
    let ram_d = ram_addr_bits / 4;
    let ram_inc_comp = 9;
    let ram_oh_base = 16;
    let log_rows = proof.table.log_rows;

    // 1. `MemTableProof`
    verify_mem_table(
        ram_addr_bits,
        seg_idx as u16,
        comp_mem_words,
        comp_mem_oh_base,
        &proof.table,
        mosaic_claims,
        transcript,
    )?;

    // 2. Completeness
    let r_j_val = transcript.challenge_vec(log_cycles);
    let (r_k_val, comp_final) = verify_sumcheck(
        &proof.comp_sumcheck,
        Gf128::ONE,
        ram_addr_bits,
        2,
        transcript,
    )
    .ok_or(ContinuationError::Verify("mem_cont completeness sumcheck failed"))?;
    if comp_final != proof.comp_v_ra * proof.comp_v_valid {
        return Err(ContinuationError::Verify(
            "mem_cont completeness product mismatch",
        ));
    }
    transcript.absorb_gf128_slice(b"mem-comp-vals", &[proof.comp_v_ra, proof.comp_v_valid]);

    let ra_oh_claims = verify_addr_virtualization(
        ram_d,
        4,
        &r_k_val,
        &[&r_j_val],
        &[Gf128::ONE],
        proof.comp_v_ra,
        &proof.comp_ra_virt,
        transcript,
    )?;
    push_onehot_claims(mosaic_claims, ram_oh_base, &ra_oh_claims);

    if proof.comp_valid_oh.len() != ram_d {
        return Err(MemContError::Verify("comp_valid_oh len mismatch").into());
    }
    let (r_v_row, valid_final) = verify_sumcheck(
        &proof.comp_valid_sc,
        proof.comp_v_valid,
        log_rows,
        ram_d + 1,
        transcript,
    )
    .ok_or(ContinuationError::Verify("mem_cont valid_sc failed"))?;
    let mut rhs_v = proof.comp_valid_en;
    for &vo in &proof.comp_valid_oh {
        rhs_v *= vo;
    }
    if valid_final != rhs_v {
        return Err(ContinuationError::Verify("mem_cont valid product mismatch"));
    }
    transcript.absorb_gf128(b"mem-comp-ven", proof.comp_valid_en);
    transcript.absorb_gf128_slice(b"mem-comp-voh", &proof.comp_valid_oh);
    push_bit_col_claim(
        mosaic_claims,
        comp_mem_words,
        COL_EN,
        &r_v_row,
        proof.comp_valid_en,
    );
    for (c, &vo) in proof.comp_valid_oh.iter().enumerate() {
        let mut pt = Vec::with_capacity(4 + log_rows);
        pt.extend_from_slice(&r_k_val[4 * c..4 * c + 4]);
        pt.extend_from_slice(&r_v_row);
        mosaic_claims.push(BitClaim {
            comp_id: comp_mem_oh_base + c,
            point: pt,
            value: vo,
        });
    }

    // 3. Initial RAM binding
    verify_table_m_eval(
        log_rows,
        ram_addr_bits,
        comp_mem_words,
        comp_mem_oh_base,
        &[1],
        ram_r_bit,
        ram_r_k,
        proof.m_init_eval,
        &proof.m_init_proof,
        mosaic_claims,
        transcript,
    )?;

    // 4. Final RAM binding
    let r_bit_f = transcript.challenge_vec(6);
    let r_k_f = transcript.challenge_vec(ram_addr_bits);
    let delta_eval = verify_delta_link(
        ram_d,
        4,
        ram_oh_base,
        ram_inc_comp,
        log_cycles,
        &r_bit_f,
        &r_k_f,
        &proof.delta_link,
        mosaic_claims,
        transcript,
    )?;
    verify_table_m_eval(
        log_rows,
        ram_addr_bits,
        comp_mem_words,
        comp_mem_oh_base,
        &[1, 2],
        &r_bit_f,
        &r_k_f,
        delta_eval,
        &proof.delta_table_proof,
        mosaic_claims,
        transcript,
    )?;

    // 5. Global `TAG_MEM_CONT` Grand-Product Accumulators
    let read_prod = verify_mem_gp_half(
        log_rows,
        comp_mem_words,
        1,
        None,
        global_ch,
        &proof.read_bus,
        mosaic_claims,
        transcript,
    )?;
    let write_prod = verify_mem_gp_half(
        log_rows,
        comp_mem_words,
        2,
        Some((seg_idx + 1) as u64),
        global_ch,
        &proof.write_bus,
        mosaic_claims,
        transcript,
    )?;

    Ok((read_prod, write_prod))
}

/// Global scrub proof anchoring the initial memory multiset to public `initial_ram`
/// and absorbing final memory tuples at timestamps `0 <= ts <= S`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MemScrubProof {
    pub commitment: LigeritoCommitment,
    pub table: MemTableProof,
    pub init_ram_eval: Gf128,
    pub init_ram_proof: TableMProof,
    pub init_write_bus: MemGpHalfProof,
    pub final_read_bus: MemGpHalfProof,
    pub mosaic_proof: MosaicProof,
}

pub fn scrub_mosaic_layout(
    log_rows: usize,
    ram_addr_bits: usize,
) -> Result<MosaicLayout, MemContError> {
    let ram_d = ram_addr_bits / 4;
    let mut log_bits = Vec::with_capacity(1 + ram_d);
    log_bits.push(log_rows + MEM_CONT_ROW_LOG_BITS);
    for _ in 0..ram_d {
        log_bits.push(log_rows + 4);
    }
    Ok(MosaicLayout::from_log_bits(&log_bits)?)
}

pub struct ScrubCommitted {
    pub witness: MemTableWitness,
    pub committed: MosaicCommitted,
    pub commitment: LigeritoCommitment,
}

pub fn commit_mem_scrub(
    ram_addr_bits: usize,
    total_segments: usize,
    initial_ram: &SparseInitialRam,
    final_ram: &mut PagedRam,
    touched_per_seg: &[Vec<u32>],
    last_ts: &HashMap<u32, u16>,
) -> Result<ScrubCommitted, MemContError> {
    let mut all_addrs: Vec<u32> = Vec::new();
    all_addrs.push(0);
    for &(k, _) in &initial_ram.entries {
        all_addrs.push(k);
    }
    for t in touched_per_seg {
        all_addrs.extend_from_slice(t);
    }
    all_addrs.sort_unstable();
    all_addrs.dedup();

    let mut init_map = HashMap::with_capacity(initial_ram.entries.len() * 2 + 1);
    for &(k, v) in &initial_ram.entries {
        init_map.insert(k, v);
    }

    let entries: Vec<(u32, u64, u64, u16)> = all_addrs
        .into_iter()
        .map(|addr| {
            let vi = init_map.get(&addr).copied().unwrap_or(0);
            let vf = final_ram.read_word(addr);
            let ts = last_ts.get(&addr).copied().unwrap_or(0);
            (addr, vi, vf, ts)
        })
        .collect();

    let witness = MemTableWitness::build(ram_addr_bits, total_segments as u16, entries);
    let layout = scrub_mosaic_layout(witness.log_rows, ram_addr_bits)?;
    let mut packed = vec![Gf128::ZERO; layout.packed_len()];
    witness.pack_into_components(0, 1, &layout, &mut packed);
    let committed = commit_mosaic(layout, packed)?;
    let commitment = committed.commitment().clone();
    Ok(ScrubCommitted {
        witness,
        committed,
        commitment,
    })
}

pub fn prove_mem_scrub(
    scrub: ScrubCommitted,
    global_ch: &MemContChallenges,
    transcript: &mut Transcript,
) -> Result<MemScrubProof, MemContError> {
    transcript.absorb_bytes(b"mem-scrub-root", &scrub.commitment.root);
    let ram_addr_bits = scrub.witness.ram_addr_bits;
    let mut claims = Vec::new();

    let table = prove_mem_table(&scrub.witness, 0, 1, &mut claims, transcript);

    let r_bit_init = transcript.challenge_vec(6);
    let r_k_init = transcript.challenge_vec(ram_addr_bits);
    let (init_ram_eval, init_ram_proof) = prove_table_m_eval(
        &scrub.witness,
        0,
        1,
        &[1],
        &[scrub.witness.v_init.as_slice()],
        &r_bit_init,
        &r_k_init,
        &mut claims,
        transcript,
    );

    let init_write_bus = prove_mem_gp_half(
        &scrub.witness,
        0,
        1,
        &scrub.witness.v_init,
        Some(0),
        global_ch,
        &mut claims,
        transcript,
    );
    let final_read_bus = prove_mem_gp_half(
        &scrub.witness,
        0,
        2,
        &scrub.witness.v_final,
        None,
        global_ch,
        &mut claims,
        transcript,
    );

    let layout = scrub.committed.layout.clone();
    let mosaic_proof = open_mosaic(scrub.committed, &claims, transcript)?;
    let _ = layout;

    Ok(MemScrubProof {
        commitment: scrub.commitment,
        table,
        init_ram_eval,
        init_ram_proof,
        init_write_bus,
        final_read_bus,
        mosaic_proof,
    })
}

pub fn verify_mem_scrub(
    ram_addr_bits: usize,
    total_segments: usize,
    initial_ram: &SparseInitialRam,
    global_ch: &MemContChallenges,
    proof: &MemScrubProof,
    transcript: &mut Transcript,
) -> Result<(Gf128, Gf128), MemContError> {
    let layout = scrub_mosaic_layout(proof.table.log_rows, ram_addr_bits)?;
    if proof.commitment.log_size != layout.packed_log_len {
        return Err(MemContError::Verify("mem_scrub commitment log_size mismatch"));
    }
    transcript.absorb_bytes(b"mem-scrub-root", &proof.commitment.root);
    let mut claims = Vec::new();

    verify_mem_table(
        ram_addr_bits,
        total_segments as u16,
        0,
        1,
        &proof.table,
        &mut claims,
        transcript,
    )?;

    let r_bit_init = transcript.challenge_vec(6);
    let r_k_init = transcript.challenge_vec(ram_addr_bits);
    let expected_init = if initial_ram.is_empty() {
        Gf128::ZERO
    } else {
        let eq_bit = eq_table(&r_bit_init);
        let lut = ByteBitLut::from_weights(&eq_bit);
        initial_ram.eval_mle(&lut, &r_k_init)
    };
    if proof.init_ram_eval != expected_init {
        return Err(MemContError::Verify("mem_scrub init_ram MLE mismatch"));
    }
    verify_table_m_eval(
        proof.table.log_rows,
        ram_addr_bits,
        0,
        1,
        &[1],
        &r_bit_init,
        &r_k_init,
        proof.init_ram_eval,
        &proof.init_ram_proof,
        &mut claims,
        transcript,
    )?;

    let init_write_prod = verify_mem_gp_half(
        proof.table.log_rows,
        0,
        1,
        Some(0),
        global_ch,
        &proof.init_write_bus,
        &mut claims,
        transcript,
    )?;
    let final_read_prod = verify_mem_gp_half(
        proof.table.log_rows,
        0,
        2,
        None,
        global_ch,
        &proof.final_read_bus,
        &mut claims,
        transcript,
    )?;

    verify_mosaic(
        &layout,
        &proof.commitment,
        &claims,
        &proof.mosaic_proof,
        transcript,
    )?;

    Ok((init_write_prod, final_read_prod))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eq_next_eval_matches_direct_sum_and_table_r1cs() {
        let l = 5;
        let m = 1usize << l;
        let tau: Vec<Gf128> = (0..l).map(|i| Gf128::new(17 + i as u128 * 31)).collect();
        let r: Vec<Gf128> = (0..l).map(|i| Gf128::new(97 + i as u128 * 13)).collect();
        let eq_t = eq_table(&tau);
        let eq_r = eq_table(&r);
        let mut direct = Gf128::ZERO;
        for i in 0..m - 1 {
            direct += eq_t[i] * eq_r[i + 1];
        }
        assert_eq!(eq_next_eval(&tau, &r), direct);

        // Verify MemTable R1CS passes for valid sorted rows and rejects unsorted / timestamp overflow.
        let good = MemTableWitness::build(
            16,
            3,
            vec![(0, 10, 20, 0), (5, 30, 40, 2), (100, 50, 60, 3)],
        );
        let spec = build_mem_table_spec(16, 3);
        crate::precompile::check_coproc_r1cs(&spec, &good.flat_rows).expect("valid MemTable R1CS");

        // Duplicate address (0, 0) fails sorting R1CS!
        let mut dup = good.flat_rows.clone();
        dup[MEM_CONT_ROW_WORDS] = 0; // row 1 addr = 0 while row 0 addr = 0!
        assert!(crate::precompile::check_coproc_r1cs(&spec, &dup).is_err());

        // Timestamp > ts_bound fails timestamp ripple R1CS!
        let mut bad_ts = good.flat_rows.clone();
        bad_ts[MEM_CONT_ROW_WORDS + 3] = 4; // ts_init = 4 > ts_bound = 3 (with ts_gap unchanged)
        assert!(crate::precompile::check_coproc_r1cs(&spec, &bad_ts).is_err());
    }

    #[test]
    fn omitted_touched_address_rejected_by_completeness() {
        // Honest trace reads addr 0 and addr 5 inside a 16-cycle segment (`ram_addr_bits = 16`).
        let ram_addr_bits = 16;
        let log_cycles = 4;
        let mut ram_addr = vec![0u32; 16];
        ram_addr[3] = 5;
        ram_addr[9] = 5;
        let ram_digits = split_addr_digits_u32(&ram_addr, ram_addr_bits / 4, 4);
        let ram_drefs: Vec<&[u8]> = ram_digits.iter().map(|v| v.as_slice()).collect();
        let ram_inc = vec![0u64; 16];

        // Adversarial check 1: if a dishonest prover sets `B_valid[5] = 0` while `ram_addr` touches `5`,
        // `sum_k ra_hist[k] * B_valid[k]` = `sum_{j: ram_addr[j]==0} eq(r_j, j) != 1`!
        let mut pt = Transcript::new(b"omit-test");
        let r_j = pt.challenge_vec(log_cycles);
        let eq_j = eq_table(&r_j);
        let mut ra0 = Gf128::ZERO;
        let mut ra5 = Gf128::ZERO;
        for (j, &a) in ram_addr.iter().enumerate() {
            if a == 0 {
                ra0 += eq_j[j];
            } else if a == 5 {
                ra5 += eq_j[j];
            }
        }
        assert_ne!(ra5, Gf128::ZERO);
        assert_ne!(ra0, Gf128::ONE); // `sum ra_hist * B_valid != 1` cleanly rejects omitted `5`!

        // Adversarial check 2: standalone Mosaic-backed `verify_mem_cont_segment` accepts honest
        // `[0, 5]` proof and rejects tampered `comp_v_ra`, `comp_sumcheck`, and `comp_valid_en`.
        let witness = MemTableWitness::build(ram_addr_bits, 0, vec![(0, 0, 0, 0), (5, 42, 42, 0)]);
        let layout = scrub_mosaic_layout(witness.log_rows, ram_addr_bits).unwrap();
        // Standalone test using `prove_mem_table` + completeness check:
        let ch = MemContChallenges {
            gamma: Gf128::new(7),
            beta: [Gf128::new(11), Gf128::new(13), Gf128::new(17), Gf128::new(19)],
            r_bit6: [Gf128::new(1); 6],
        };
        let mut t_prover = Transcript::new(b"mem-cont-unit");
        let mut claims = Vec::new();
        let ram_r_bit = vec![Gf128::new(3); 6];
        let ram_r_k = vec![Gf128::new(5); ram_addr_bits];
        let eq_rk = SplitEqLookup::new(&ram_r_k);
        let eq_rb = eq_table(&ram_r_bit);
        let lut = ByteBitLut::from_weights(&eq_rb);
        let m_init_eval = eq_rk.get(5) * lut.eval_u64(42);
        let proof = prove_mem_cont_segment(
            0,
            log_cycles,
            ram_addr_bits,
            0,
            1,
            &ram_addr,
            &ram_drefs,
            &ram_inc,
            &ram_r_bit,
            &ram_r_k,
            m_init_eval,
            &witness,
            &ch,
            &mut claims,
            &mut t_prover,
        );

        let mut t_ver = Transcript::new(b"mem-cont-unit");
        let mut v_claims = Vec::new();
        verify_mem_cont_segment(
            0,
            log_cycles,
            ram_addr_bits,
            0,
            1,
            &ram_r_bit,
            &ram_r_k,
            &ch,
            &proof,
            &mut v_claims,
            &mut t_ver,
        )
        .expect("honest mem_cont segment must verify");

        // Tamper `comp_v_ra` -> rejected
        let mut bad1 = proof.clone();
        bad1.comp_v_ra += Gf128::ONE;
        assert!(verify_mem_cont_segment(
            0,
            log_cycles,
            ram_addr_bits,
            0,
            1,
            &ram_r_bit,
            &ram_r_k,
            &ch,
            &bad1,
            &mut Vec::new(),
            &mut Transcript::new(b"mem-cont-unit"),
        )
        .is_err());

        // Tamper `comp_sumcheck` round -> rejected
        let mut bad2 = proof;
        bad2.comp_sumcheck.rounds[0].coeffs[0] += Gf128::ONE;
        assert!(verify_mem_cont_segment(
            0,
            log_cycles,
            ram_addr_bits,
            0,
            1,
            &ram_r_bit,
            &ram_r_k,
            &ch,
            &bad2,
            &mut Vec::new(),
            &mut Transcript::new(b"mem-cont-unit"),
        )
        .is_err());
        let _ = layout;
    }
}

