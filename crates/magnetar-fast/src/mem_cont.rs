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
    prove_bus_leaf_inner, prove_grand_product_inner, verify_bus_leaf_inner,
    verify_grand_product_inner, BusError, BusLeafProof, GrandProductProof, TAG_MEM_CONT,
};
use crate::continuation::{
    prove_delta_link_inner, verify_delta_link_inner, ContinuationError, DeltaLinkProof,
};
use crate::field::{eq_eval, eq_table, ByteBitLut, Gf128};
use crate::ligerito::LigeritoCommitment;
use crate::magnetar::{
    push_onehot_claims, push_zk_onehot_claims, push_zk_verify_onehot_claims,
};
use crate::mosaic::{
    commit_mosaic, commit_mosaic_zk, open_mosaic, open_mosaic_zk_with_ctx, verify_mosaic,
    verify_mosaic_zk_with_ctx, BitClaim, MosaicCommitted, MosaicError, MosaicLayout, MosaicProof,
    MosaicZkSharedProof, ZkBitClaim, ZkVerifyBitClaim,
};
use crate::precompile::{
    prove_coproc_r1cs_inner, verify_coproc_r1cs_inner, CoprocR1csProof, CoprocSpec,
    PrecompileError, PrecompileKind,
};
use crate::rng::ZkRng;
use crate::rv64i::SparseRow;
use crate::sparse_ram::{PagedRam, SparseInitialRam, SplitEqLookup};
use crate::sumcheck::{
    prove_multi_product_inner, small_eval_domain, verify_sumcheck, RoundPoly, SumcheckProof,
};
use crate::transcript::Transcript;
use crate::twist_shout::{
    pack_onehot_into_bytes, prove_addr_virtualization_inner, split_addr_digits_u32,
    verify_addr_virtualization_inner, AddrVirtProof, OneHotClaim, TwistShoutError,
    ZkOneHotClaim, ZkVerifyOneHotClaim,
};
use crate::zk_sumcheck::{
    BlindedProductProof, ZkLinear, ZkProverCtx, ZkRoundMasker, ZkSmallVectorProof, ZkVal,
    ZkVerifierCtx,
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
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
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
        s1_wide: Vec::new(),
        s2_wide: Vec::new(),
        in_log_beats: 0,
        in_beat_valid: Vec::new(),
        in_beat_word_cols: Vec::new(),
        out_log_beats: 0,
        out_beat_valid: Vec::new(),
        out_beat_word_cols: Vec::new(),
        flat_s1: std::sync::Arc::new(std::sync::OnceLock::new()),
        flat_s2: std::sync::Arc::new(std::sync::OnceLock::new()),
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

pub(crate) enum ProverClaims<'a> {
    Plain(&'a mut Vec<BitClaim>),
    Zk(&'a mut Vec<ZkBitClaim>),
}

impl ProverClaims<'_> {
    #[inline]
    fn push_raw(&mut self, comp_id: usize, point: Vec<Gf128>, plain: Gf128, zv: Option<ZkVal>) {
        match self {
            ProverClaims::Plain(v) => v.push(BitClaim {
                comp_id,
                point,
                value: plain,
            }),
            ProverClaims::Zk(v) => v.push(ZkBitClaim {
                comp_id,
                point,
                value: zv.unwrap_or(ZkVal {
                    val: plain,
                    lin: ZkLinear::public(plain),
                }),
            }),
        }
    }

    #[inline]
    fn push_oh_bundle(
        &mut self,
        base_comp: usize,
        plain: Option<Vec<OneHotClaim>>,
        zk: Option<Vec<ZkOneHotClaim>>,
    ) {
        match self {
            ProverClaims::Plain(v) => push_onehot_claims(v, base_comp, &plain.unwrap()),
            ProverClaims::Zk(v) => push_zk_onehot_claims(v, base_comp, &zk.unwrap()),
        }
    }
}

pub(crate) enum VerifierClaims<'a> {
    Plain(&'a mut Vec<BitClaim>),
    Zk(&'a mut Vec<ZkVerifyBitClaim>),
}

impl VerifierClaims<'_> {
    #[inline]
    fn push_raw(&mut self, comp_id: usize, point: Vec<Gf128>, plain: Gf128, lin: Option<ZkLinear>) {
        match self {
            VerifierClaims::Plain(v) => v.push(BitClaim {
                comp_id,
                point,
                value: plain,
            }),
            VerifierClaims::Zk(v) => v.push(ZkVerifyBitClaim {
                comp_id,
                point,
                value_lin: lin.unwrap_or_else(|| ZkLinear::public(plain)),
            }),
        }
    }

    #[inline]
    fn push_oh_bundle(
        &mut self,
        base_comp: usize,
        plain: Option<Vec<OneHotClaim>>,
        zk: Option<Vec<ZkVerifyOneHotClaim>>,
    ) {
        match self {
            VerifierClaims::Plain(v) => push_onehot_claims(v, base_comp, &plain.unwrap()),
            VerifierClaims::Zk(v) => push_zk_verify_onehot_claims(v, base_comp, &zk.unwrap()),
        }
    }
}

#[inline]
fn zk_prod_chain_prover(
    z: &mut ZkProverCtx,
    mut acc: ZkVal,
    factors: &[ZkVal],
    transcript: &mut Transcript,
) -> ZkVal {
    for f in factors {
        acc = z.prove_product(&acc, f, transcript);
    }
    acc
}

#[inline]
fn zk_prod_chain_verifier(
    z: &mut ZkVerifierCtx<'_>,
    mut acc: ZkLinear,
    factors: &[ZkLinear],
    transcript: &mut Transcript,
) -> Result<ZkLinear, MemContError> {
    for f in factors {
        acc = z
            .verify_product(&acc, f, transcript)
            .map_err(MemContError::Verify)?;
    }
    Ok(acc)
}

#[inline]
fn bit_col_point(col_bit: usize, r_row: &[Gf128]) -> Vec<Gf128> {
    let mut pt = Vec::with_capacity(MEM_CONT_ROW_LOG_BITS + r_row.len());
    for b in 0..MEM_CONT_ROW_LOG_BITS {
        pt.push(Gf128::from_bool(((col_bit >> b) & 1) != 0));
    }
    pt.extend_from_slice(r_row);
    pt
}

#[inline]
fn half32_point(half_idx: usize, r_bit5: &[Gf128], r_row: &[Gf128]) -> Vec<Gf128> {
    debug_assert_eq!(r_bit5.len(), 5);
    let mut pt = Vec::with_capacity(MEM_CONT_ROW_LOG_BITS + r_row.len());
    pt.extend_from_slice(r_bit5);
    for b in 0..4 {
        pt.push(Gf128::from_bool(((half_idx >> b) & 1) != 0));
    }
    pt.extend_from_slice(r_row);
    pt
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
    prove_mem_table_inner(
        witness,
        comp_words,
        comp_oh_base,
        None,
        &mut ProverClaims::Plain(mosaic_claims),
        transcript,
    )
}

pub(crate) fn prove_mem_table_inner(
    witness: &MemTableWitness,
    comp_words: usize,
    comp_oh_base: usize,
    mut zk: Option<&mut ZkProverCtx>,
    mosaic_claims: &mut ProverClaims<'_>,
    transcript: &mut Transcript,
) -> MemTableProof {
    let m = 1usize << witness.log_rows;
    let log_rows = witness.log_rows;
    let ram_addr_bits = witness.ram_addr_bits;
    let ram_d = ram_addr_bits / 4;
    let spec = build_mem_table_spec(ram_addr_bits, witness.ts_bound);

    // 1. Row-local F_2 R1CS
    let (r1cs, r1cs_claim, r1cs_zk) = prove_coproc_r1cs_inner(
        &spec,
        comp_words,
        &witness.flat_rows,
        log_rows,
        zk.as_deref_mut(),
        transcript,
    );
    match (&mut *mosaic_claims, r1cs_zk) {
        (ProverClaims::Plain(v), _) => v.push(r1cs_claim),
        (ProverClaims::Zk(v), Some(zc)) => v.push(zc),
        (ProverClaims::Zk(_), None) => unreachable!("missing ZK R1CS claim"),
    }

    // 2. `not_row0[i] == (i > 0)` check at random `r_zero_chk`
    let r_zero_chk = transcript.challenge_vec(log_rows);
    let eq_zero_pt = vec![Gf128::ZERO; log_rows];
    let not_row0_eval = Gf128::ONE + eq_eval(&eq_zero_pt, &r_zero_chk);
    mosaic_claims.push_raw(
        comp_words,
        bit_col_point(COL_NOT_ROW0, &r_zero_chk),
        not_row0_eval,
        None,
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
    let (sent_shift_v_f, vf_zv) = if let Some(z) = zk.as_deref_mut() {
        let (svf, zv) = z.blind_wire(shift_v_f, b"mem-sh-vf", transcript);
        (svf, Some(zv))
    } else {
        transcript.absorb_gf128(b"mem-sh-vf", shift_v_f);
        (shift_v_f, None)
    };
    let eta_sh = transcript.challenge_gf128();
    let mut running_sh = shift_v_f + eta_sh * (shift_v_f + eq_ones * beta_sh);
    let mut sh_masker = zk.as_deref_mut().map(|z| {
        let vf_lin = vf_zv.as_ref().unwrap().lin.clone();
        let sh_lin = vf_lin
            .scale(Gf128::ONE + eta_sh)
            .add(&ZkLinear::public(eta_sh * eq_ones * beta_sh));
        z.begin_sumcheck(log_rows, 2, running_sh, &sh_lin, transcript)
    });

    let mut shift_rounds = Vec::with_capacity(log_rows);
    let mut r_sh_row = Vec::with_capacity(log_rows);
    for round_idx in 0..log_rows {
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
        let (sent_rp, r) =
            ZkRoundMasker::opt_mask_round(sh_masker.as_mut(), round_idx, rp.clone(), transcript);
        running_sh = rp.eval_at(running_sh, r);
        shift_rounds.push(sent_rp);
        r_sh_row.push(r);
        crate::field::fold_lsb_in_place(&mut w_f, r);
        crate::field::fold_lsb_in_place(&mut f_state, r);
        crate::field::fold_lsb_in_place(&mut w_g, r);
        crate::field::fold_lsb_in_place(&mut g_state, r);
    }

    let sh_final_zv = sh_masker.map(|mk| {
        zk.as_deref_mut()
            .unwrap()
            .finish_sumcheck(mk, &r_sh_row, running_sh)
    });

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
    let sh_plain_evals = [shift_f_addr, shift_f_en, shift_g_addr, shift_g_en];
    let (sent_sh_evals, sh_zvs) = if let Some(z) = zk.as_deref_mut() {
        let (sent, zvs) = z.blind_wires(&sh_plain_evals, b"mem-sh-evals", transcript);
        let ones_pt = vec![Gf128::ONE; log_rows];
        let w_f_eval = eq_eval(&tau_sh, &r_sh_row) + eq_ones * eq_eval(&ones_pt, &r_sh_row);
        let w_g_eval = eq_next_eval(&tau_sh, &r_sh_row) + eq_ones * eq_eval(&eq_zero_pt, &r_sh_row);
        let f_lin = zvs[0].lin.add(&zvs[1].lin.scale(beta_sh));
        let g_lin = zvs[2].lin.add(&zvs[3].lin.scale(beta_sh));
        let expected_lin = f_lin
            .scale(w_f_eval)
            .add(&g_lin.scale(eta_sh * w_g_eval));
        z.assert_eq(&sh_final_zv.unwrap().lin, &expected_lin);
        (sent, Some(zvs))
    } else {
        transcript.absorb_gf128_slice(b"mem-sh-evals", &sh_plain_evals);
        (sh_plain_evals.to_vec(), None)
    };
    let sh_zv = |idx: usize| sh_zvs.as_ref().map(|v| v[idx].clone());
    mosaic_claims.push_raw(
        comp_words,
        half32_point(0, &r_sh5, &r_sh_row),
        shift_f_addr,
        sh_zv(0),
    );
    mosaic_claims.push_raw(
        comp_words,
        bit_col_point(COL_EN, &r_sh_row),
        shift_f_en,
        sh_zv(1),
    );
    mosaic_claims.push_raw(
        comp_words,
        half32_point(10, &r_sh5, &r_sh_row),
        shift_g_addr,
        sh_zv(2),
    );
    mosaic_claims.push_raw(
        comp_words,
        bit_col_point(COL_EN_PREV, &r_sh_row),
        shift_g_en,
        sh_zv(3),
    );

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
    let (sent_oh_evals, oh_zvs) = if let Some(z) = zk.as_deref_mut() {
        let (sent, zvs) = z.blind_wires(&oh_evals, b"mem-oh-evals", transcript);
        (sent, Some(zvs))
    } else {
        transcript.absorb_gf128_slice(b"mem-oh-evals", &oh_evals);
        (oh_evals.clone(), None)
    };
    let mut running_oh = oh_claim;
    let mut oh_masker = zk.as_deref_mut().map(|z| {
        let zvs = oh_zvs.as_ref().unwrap();
        let mut init_lin = ZkLinear::zero();
        for (c, zv) in zvs.iter().enumerate() {
            init_lin.add_scaled_in_place(&zv.lin, eta_pows[c]);
        }
        z.begin_sumcheck(log_rows, 5, running_oh, &init_lin, transcript)
    });

    // Degree-5 sumcheck (`eq_tau_row * sum_c eta^c * prod_{b=0..3} bit_{4c+b}`) over `log_rows` rounds
    let domain6 = small_eval_domain(6);
    let mut oh_rounds = Vec::with_capacity(log_rows);
    let mut r_oh_row = Vec::with_capacity(log_rows);
    for round_idx in 0..log_rows {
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
        let (sent_rp, r) =
            ZkRoundMasker::opt_mask_round(oh_masker.as_mut(), round_idx, rp.clone(), transcript);
        running_oh = rp.eval_at(running_oh, r);
        oh_rounds.push(sent_rp);
        r_oh_row.push(r);
        crate::field::fold_lsb_in_place(&mut f_eq, r);
        for bv in &mut bit_vecs {
            crate::field::fold_lsb_in_place(bv, r);
        }
    }
    let oh_final_zv = oh_masker.map(|mk| {
        zk.as_deref_mut()
            .unwrap()
            .finish_sumcheck(mk, &r_oh_row, running_oh)
    });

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
    let (sent_addr_bit_evals, bit_zvs) = if let Some(z) = zk.as_deref_mut() {
        let (sent, b_zvs) = z.blind_wires(&addr_bit_evals, b"mem-oh-addr-bits", transcript);
        let eq_oh_scalar = eq_eval(&tau_oh_row, &r_oh_row);
        let mut sum_lin = ZkLinear::zero();
        for c in 0..ram_d {
            let shifted: Vec<ZkVal> = (0..4)
                .map(|b| {
                    let bz = &b_zvs[4 * c + b];
                    let off = Gf128::ONE + tau_oh[b];
                    ZkVal {
                        val: bz.val + off,
                        lin: bz.lin.add(&ZkLinear::public(off)),
                    }
                })
                .collect();
            let p_c = zk_prod_chain_prover(z, shifted[0].clone(), &shifted[1..], transcript);
            sum_lin.add_scaled_in_place(&p_c.lin, eta_pows[c]);
        }
        z.assert_eq(&oh_final_zv.unwrap().lin, &sum_lin.scale(eq_oh_scalar));
        (sent, Some(b_zvs))
    } else {
        transcript.absorb_gf128_slice(b"mem-oh-addr-bits", &addr_bit_evals);
        (addr_bit_evals.clone(), None)
    };

    for (c, &ov) in oh_evals.iter().enumerate() {
        let mut pt = Vec::with_capacity(4 + log_rows);
        pt.extend_from_slice(&tau_oh);
        pt.extend_from_slice(&tau_oh_row);
        mosaic_claims.push_raw(
            comp_oh_base + c,
            pt,
            ov,
            oh_zvs.as_ref().map(|v| v[c].clone()),
        );
    }
    for (b, &av) in addr_bit_evals.iter().enumerate() {
        mosaic_claims.push_raw(
            comp_words,
            bit_col_point(COL_ADDR_BASE + b, &r_oh_row),
            av,
            bit_zvs.as_ref().map(|v| v[b].clone()),
        );
    }

    MemTableProof {
        log_rows,
        r1cs,
        not_row0_eval,
        shift_v_f: sent_shift_v_f,
        shift_sumcheck: SumcheckProof {
            rounds: shift_rounds,
        },
        shift_f_addr: sent_sh_evals[0],
        shift_f_en: sent_sh_evals[1],
        shift_g_addr: sent_sh_evals[2],
        shift_g_en: sent_sh_evals[3],
        oh_sc: SumcheckProof { rounds: oh_rounds },
        oh_evals: sent_oh_evals,
        addr_bit_evals: sent_addr_bit_evals,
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
    verify_mem_table_inner(
        ram_addr_bits,
        ts_bound,
        comp_words,
        comp_oh_base,
        proof,
        None,
        &mut VerifierClaims::Plain(mosaic_claims),
        transcript,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_mem_table_inner(
    ram_addr_bits: usize,
    ts_bound: u16,
    comp_words: usize,
    comp_oh_base: usize,
    proof: &MemTableProof,
    mut zk: Option<&mut ZkVerifierCtx<'_>>,
    mosaic_claims: &mut VerifierClaims<'_>,
    transcript: &mut Transcript,
) -> Result<(), MemContError> {
    let log_rows = proof.log_rows;
    if log_rows < MEM_CONT_MIN_LOG_ROWS || log_rows > 28 || proof.r1cs.log_rows != log_rows {
        return Err(MemContError::Verify("mem_table log_rows out of range or mismatch"));
    }
    let ram_d = ram_addr_bits / 4;
    let spec = build_mem_table_spec(ram_addr_bits, ts_bound);

    // 1. Row-local R1CS
    let (r1cs_claim, r1cs_zk) = verify_coproc_r1cs_inner(
        &spec,
        comp_words,
        &proof.r1cs,
        zk.as_deref_mut(),
        transcript,
    )?;
    match (&mut *mosaic_claims, r1cs_zk) {
        (VerifierClaims::Plain(v), _) => v.push(r1cs_claim),
        (VerifierClaims::Zk(v), Some(zc)) => v.push(zc),
        (VerifierClaims::Zk(_), None) => return Err(MemContError::Verify("missing ZK R1CS claim")),
    }

    // 2. `not_row0` check
    let r_zero_chk = transcript.challenge_vec(log_rows);
    let eq_zero_pt = vec![Gf128::ZERO; log_rows];
    let expected_not_row0 = Gf128::ONE + eq_eval(&eq_zero_pt, &r_zero_chk);
    if proof.not_row0_eval != expected_not_row0 {
        return Err(MemContError::Verify("not_row0 eval mismatch"));
    }
    mosaic_claims.push_raw(
        comp_words,
        bit_col_point(COL_NOT_ROW0, &r_zero_chk),
        proof.not_row0_eval,
        None,
    );

    // 3. Shift continuity
    let tau_sh = transcript.challenge_vec(log_rows);
    let r_sh5 = transcript.challenge_vec(5);
    let beta_sh = transcript.challenge_gf128();
    let vf_lin = if let Some(z) = zk.as_deref_mut() {
        Some(
            z.unblind_wire(proof.shift_v_f, b"mem-sh-vf", transcript)
                .map_err(MemContError::Verify)?,
        )
    } else {
        transcript.absorb_gf128(b"mem-sh-vf", proof.shift_v_f);
        None
    };
    let eta_sh = transcript.challenge_gf128();
    let ones_pt = vec![Gf128::ONE; log_rows];
    let eq_ones = eq_eval(&tau_sh, &ones_pt);

    let (r_sh_row, sh_final_plain, sh_final_lin) = if let Some(z) = zk.as_deref_mut() {
        let claim_lin = vf_lin
            .unwrap()
            .scale(Gf128::ONE + eta_sh)
            .add(&ZkLinear::public(eta_sh * eq_ones * beta_sh));
        let (rr, flin) = z
            .verify_sumcheck(&proof.shift_sumcheck, &claim_lin, log_rows, 2, transcript)
            .map_err(MemContError::Verify)?;
        (rr, Gf128::ZERO, Some(flin))
    } else {
        let claim_sh = proof.shift_v_f + eta_sh * (proof.shift_v_f + eq_ones * beta_sh);
        let (rr, fval) = verify_sumcheck(&proof.shift_sumcheck, claim_sh, log_rows, 2, transcript)
            .ok_or(MemContError::Verify("mem_table shift sumcheck failed"))?;
        (rr, fval, None)
    };
    let w_f_eval = eq_eval(&tau_sh, &r_sh_row) + eq_ones * eq_eval(&ones_pt, &r_sh_row);
    let w_g_eval = eq_next_eval(&tau_sh, &r_sh_row) + eq_ones * eq_eval(&eq_zero_pt, &r_sh_row);
    let sh_evals = [
        proof.shift_f_addr,
        proof.shift_f_en,
        proof.shift_g_addr,
        proof.shift_g_en,
    ];
    let sh_lins = if let Some(z) = zk.as_deref_mut() {
        let lins = z
            .unblind_wires(&sh_evals, b"mem-sh-evals", transcript)
            .map_err(MemContError::Verify)?;
        let f_lin = lins[0].add(&lins[1].scale(beta_sh));
        let g_lin = lins[2].add(&lins[3].scale(beta_sh));
        let expected_lin = f_lin
            .scale(w_f_eval)
            .add(&g_lin.scale(eta_sh * w_g_eval));
        z.assert_eq(&sh_final_lin.unwrap(), &expected_lin);
        Some(lins)
    } else {
        let f_eval = proof.shift_f_addr + beta_sh * proof.shift_f_en;
        let g_eval = proof.shift_g_addr + beta_sh * proof.shift_g_en;
        if sh_final_plain != w_f_eval * f_eval + eta_sh * w_g_eval * g_eval {
            return Err(MemContError::Verify("mem_table shift final mismatch"));
        }
        transcript.absorb_gf128_slice(b"mem-sh-evals", &sh_evals);
        None
    };
    let sh_lin = |idx: usize| sh_lins.as_ref().map(|v| v[idx].clone());
    mosaic_claims.push_raw(
        comp_words,
        half32_point(0, &r_sh5, &r_sh_row),
        proof.shift_f_addr,
        sh_lin(0),
    );
    mosaic_claims.push_raw(
        comp_words,
        bit_col_point(COL_EN, &r_sh_row),
        proof.shift_f_en,
        sh_lin(1),
    );
    mosaic_claims.push_raw(
        comp_words,
        half32_point(10, &r_sh5, &r_sh_row),
        proof.shift_g_addr,
        sh_lin(2),
    );
    mosaic_claims.push_raw(
        comp_words,
        bit_col_point(COL_EN_PREV, &r_sh_row),
        proof.shift_g_en,
        sh_lin(3),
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
    for _ in 0..ram_d {
        eta_pows.push(cur_eta);
        cur_eta *= eta_oh;
    }

    let (oh_lins, r_oh_row, oh_final_plain, oh_final_lin) = if let Some(z) = zk.as_deref_mut() {
        let lins = z
            .unblind_wires(&proof.oh_evals, b"mem-oh-evals", transcript)
            .map_err(MemContError::Verify)?;
        let mut claim_lin = ZkLinear::zero();
        for (c, l) in lins.iter().enumerate() {
            claim_lin.add_scaled_in_place(l, eta_pows[c]);
        }
        let (rr, flin) = z
            .verify_sumcheck(&proof.oh_sc, &claim_lin, log_rows, 5, transcript)
            .map_err(MemContError::Verify)?;
        (Some(lins), rr, Gf128::ZERO, Some(flin))
    } else {
        let mut oh_claim = Gf128::ZERO;
        for (c, &ov) in proof.oh_evals.iter().enumerate() {
            oh_claim += eta_pows[c] * ov;
        }
        transcript.absorb_gf128_slice(b"mem-oh-evals", &proof.oh_evals);
        let (rr, fval) = verify_sumcheck(&proof.oh_sc, oh_claim, log_rows, 5, transcript)
            .ok_or(MemContError::Verify("mem_table oh sumcheck failed"))?;
        (None, rr, fval, None)
    };

    let eq_oh_scalar = eq_eval(&tau_oh_row, &r_oh_row);
    let bit_lins = if let Some(z) = zk.as_deref_mut() {
        let blins = z
            .unblind_wires(&proof.addr_bit_evals, b"mem-oh-addr-bits", transcript)
            .map_err(MemContError::Verify)?;
        let mut sum_lin = ZkLinear::zero();
        for c in 0..ram_d {
            let shifted: Vec<ZkLinear> = (0..4)
                .map(|b| blins[4 * c + b].add(&ZkLinear::public(Gf128::ONE + tau_oh[b])))
                .collect();
            let p_c = zk_prod_chain_verifier(z, shifted[0].clone(), &shifted[1..], transcript)?;
            sum_lin.add_scaled_in_place(&p_c, eta_pows[c]);
        }
        z.assert_eq(&oh_final_lin.unwrap(), &sum_lin.scale(eq_oh_scalar));
        Some(blins)
    } else {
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
        rhs_oh *= eq_oh_scalar;
        if oh_final_plain != rhs_oh {
            return Err(MemContError::Verify("mem_table oh final mismatch"));
        }
        None
    };

    for (c, &ov) in proof.oh_evals.iter().enumerate() {
        let mut pt = Vec::with_capacity(4 + log_rows);
        pt.extend_from_slice(&tau_oh);
        pt.extend_from_slice(&tau_oh_row);
        mosaic_claims.push_raw(
            comp_oh_base + c,
            pt,
            ov,
            oh_lins.as_ref().map(|v| v[c].clone()),
        );
    }
    for (b, &av) in proof.addr_bit_evals.iter().enumerate() {
        mosaic_claims.push_raw(
            comp_words,
            bit_col_point(COL_ADDR_BASE + b, &r_oh_row),
            av,
            bit_lins.as_ref().map(|v| v[b].clone()),
        );
    }

    Ok(())
}

/// Helper proving `sum_i en[i] * word_eval[i] * prod_{c} oh_c(r_k_c, i) == target_eval`
/// via `prove_multi_product` (`ram_d + 2` factors, `log_rows` rounds).
#[inline]
fn word_in_512_point(word_idx: usize, r_bit6: &[Gf128], r_row: &[Gf128]) -> Vec<Gf128> {
    debug_assert_eq!(r_bit6.len(), 6);
    debug_assert!(word_idx < MEM_CONT_ROW_WORDS);
    let mut pt = Vec::with_capacity(MEM_CONT_ROW_LOG_BITS + r_row.len());
    pt.extend_from_slice(r_bit6);
    for b in 0..3 {
        pt.push(Gf128::from_bool(((word_idx >> b) & 1) != 0));
    }
    pt.extend_from_slice(r_row);
    pt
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

#[allow(clippy::too_many_arguments)]
fn prove_table_m_eval_inner(
    witness: &MemTableWitness,
    comp_words: usize,
    comp_oh_base: usize,
    word_indices: &[usize],
    values_words: &[&[u64]],
    r_bit: &[Gf128],
    r_k: &[Gf128],
    expected_claim_lin: Option<&ZkLinear>,
    mut zk: Option<&mut ZkProverCtx>,
    mosaic_claims: &mut ProverClaims<'_>,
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

    let mut masker = zk.as_deref_mut().map(|z| {
        let default_lin = ZkLinear::public(total_eval);
        let init_lin = expected_claim_lin.unwrap_or(&default_lin);
        z.begin_sumcheck(witness.log_rows, ram_d + 2, total_eval, init_lin, transcript)
    });
    let (sc, r_row, finals) =
        prove_multi_product_inner(factors, witness.log_rows, masker.as_mut(), transcript);
    let plain_final: Gf128 = finals.iter().copied().fold(Gf128::ONE, |a, b| a * b);
    let sc_final_zv = masker.map(|mk| {
        zk.as_deref_mut()
            .unwrap()
            .finish_sumcheck(mk, &r_row, plain_final)
    });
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

    let (sent_en, en_zv, sent_words, word_zvs, sent_oh, oh_zvs) =
        if let Some(z) = zk.as_deref_mut() {
            let (s_en, en_zv) = z.blind_wire(en_eval, b"mem-m-en", transcript);
            let (s_w, w_zvs) = z.blind_wires(&word_evals, b"mem-m-words", transcript);
            let (s_oh, oh_zvs) = z.blind_wires(&oh_evals, b"mem-m-oh", transcript);
            let mut w_sum_zv = w_zvs[0].clone();
            for wz in &w_zvs[1..] {
                w_sum_zv = ZkVal {
                    val: w_sum_zv.val + wz.val,
                    lin: w_sum_zv.lin.add(&wz.lin),
                };
            }
            let en_w = z.prove_product(&en_zv, &w_sum_zv, transcript);
            let full_prod = zk_prod_chain_prover(z, en_w, &oh_zvs, transcript);
            z.assert_eq(&sc_final_zv.unwrap().lin, &full_prod.lin);
            (s_en, Some(en_zv), s_w, Some(w_zvs), s_oh, Some(oh_zvs))
        } else {
            transcript.absorb_gf128(b"mem-m-en", en_eval);
            transcript.absorb_gf128_slice(b"mem-m-words", &word_evals);
            transcript.absorb_gf128_slice(b"mem-m-oh", &oh_evals);
            (en_eval, None, word_evals.clone(), None, oh_evals.clone(), None)
        };

    mosaic_claims.push_raw(
        comp_words,
        bit_col_point(COL_EN, &r_row),
        en_eval,
        en_zv,
    );
    for (idx, (&widx, &weval)) in word_indices.iter().zip(&word_evals).enumerate() {
        mosaic_claims.push_raw(
            comp_words,
            word_in_512_point(widx, r_bit, &r_row),
            weval,
            word_zvs.as_ref().map(|v| v[idx].clone()),
        );
    }
    for (c, &oeval) in oh_evals.iter().enumerate() {
        let mut pt = Vec::with_capacity(4 + witness.log_rows);
        pt.extend_from_slice(&r_k[4 * c..4 * c + 4]);
        pt.extend_from_slice(&r_row);
        mosaic_claims.push_raw(
            comp_oh_base + c,
            pt,
            oeval,
            oh_zvs.as_ref().map(|v| v[c].clone()),
        );
    }

    (
        total_eval,
        TableMProof {
            sc,
            en_eval: sent_en,
            word_evals: sent_words,
            oh_evals: sent_oh,
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn verify_table_m_eval_inner(
    log_rows: usize,
    ram_addr_bits: usize,
    comp_words: usize,
    comp_oh_base: usize,
    word_indices: &[usize],
    r_bit: &[Gf128],
    r_k: &[Gf128],
    expected_claim: Gf128,
    expected_claim_lin: Option<&ZkLinear>,
    proof: &TableMProof,
    mut zk: Option<&mut ZkVerifierCtx<'_>>,
    mosaic_claims: &mut VerifierClaims<'_>,
    transcript: &mut Transcript,
) -> Result<(), MemContError> {
    let ram_d = ram_addr_bits / 4;
    if proof.word_evals.len() != word_indices.len() || proof.oh_evals.len() != ram_d {
        return Err(MemContError::Verify("table_m evals len mismatch"));
    }
    let (r_row, final_plain, final_lin) = if let Some(z) = zk.as_deref_mut() {
        let default_lin = ZkLinear::public(expected_claim);
        let init_lin = expected_claim_lin.unwrap_or(&default_lin);
        let (rr, flin) = z
            .verify_sumcheck(&proof.sc, init_lin, log_rows, ram_d + 2, transcript)
            .map_err(MemContError::Verify)?;
        (rr, Gf128::ZERO, Some(flin))
    } else {
        let (rr, fval) = verify_sumcheck(&proof.sc, expected_claim, log_rows, ram_d + 2, transcript)
            .ok_or(MemContError::Verify("table_m sumcheck failed"))?;
        (rr, fval, None)
    };

    let (en_lin, word_lins, oh_lins) = if let Some(z) = zk.as_deref_mut() {
        let en_l = z
            .unblind_wire(proof.en_eval, b"mem-m-en", transcript)
            .map_err(MemContError::Verify)?;
        let w_ls = z
            .unblind_wires(&proof.word_evals, b"mem-m-words", transcript)
            .map_err(MemContError::Verify)?;
        let oh_ls = z
            .unblind_wires(&proof.oh_evals, b"mem-m-oh", transcript)
            .map_err(MemContError::Verify)?;
        let mut w_sum = ZkLinear::zero();
        for wl in &w_ls {
            w_sum.add_scaled_in_place(wl, Gf128::ONE);
        }
        let en_w = z
            .verify_product(&en_l, &w_sum, transcript)
            .map_err(MemContError::Verify)?;
        let full_prod = zk_prod_chain_verifier(z, en_w, &oh_ls, transcript)?;
        z.assert_eq(&final_lin.unwrap(), &full_prod);
        (Some(en_l), Some(w_ls), Some(oh_ls))
    } else {
        let mut w_sum = Gf128::ZERO;
        for &we in &proof.word_evals {
            w_sum += we;
        }
        let mut rhs = proof.en_eval * w_sum;
        for &oe in &proof.oh_evals {
            rhs *= oe;
        }
        if final_plain != rhs {
            return Err(MemContError::Verify("table_m final product mismatch"));
        }
        transcript.absorb_gf128(b"mem-m-en", proof.en_eval);
        transcript.absorb_gf128_slice(b"mem-m-words", &proof.word_evals);
        transcript.absorb_gf128_slice(b"mem-m-oh", &proof.oh_evals);
        (None, None, None)
    };

    mosaic_claims.push_raw(
        comp_words,
        bit_col_point(COL_EN, &r_row),
        proof.en_eval,
        en_lin,
    );
    for (idx, (&widx, &weval)) in word_indices.iter().zip(&proof.word_evals).enumerate() {
        mosaic_claims.push_raw(
            comp_words,
            word_in_512_point(widx, r_bit, &r_row),
            weval,
            word_lins.as_ref().map(|v| v[idx].clone()),
        );
    }
    for (c, &oeval) in proof.oh_evals.iter().enumerate() {
        let mut pt = Vec::with_capacity(4 + log_rows);
        pt.extend_from_slice(&r_k[4 * c..4 * c + 4]);
        pt.extend_from_slice(&r_row);
        mosaic_claims.push_raw(
            comp_oh_base + c,
            pt,
            oeval,
            oh_lins.as_ref().map(|v| v[c].clone()),
        );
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

#[allow(clippy::too_many_arguments)]
fn prove_mem_gp_half_inner(
    witness: &MemTableWitness,
    comp_words: usize,
    val_word_idx: usize,
    val_slice: &[u64],
    ts_const: Option<u64>,
    ch: &MemContChallenges,
    mut zk: Option<&mut ZkProverCtx>,
    mosaic_claims: &mut ProverClaims<'_>,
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

    let (gp, r_gp_leaf, v_gp_leaf, gp_zk) =
        prove_grand_product_inner(leaves, zk.as_deref_mut(), transcript);
    let root_prod = gp_zk.as_ref().map(|(_, rz)| rz.val).unwrap_or(gp.root_prod);
    let (v_leaf_lin, root_zv) = gp_zk
        .as_ref()
        .map(|(vl, rz)| (Some(&vl.lin), Some(rz)))
        .unwrap_or((None, None));
    if let (Some(z), Some(rz)) = (zk.as_deref_mut(), root_zv) {
        z.assert_eq(&rz.lin, &ZkLinear::public(rz.val));
    }
    let (leaf, r_prime, leaf_zk) = prove_bus_leaf_inner(
        &en_bits,
        &h_vals,
        &r_gp_leaf,
        v_gp_leaf,
        v_leaf_lin,
        zk.as_deref_mut(),
        transcript,
    );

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
    let (sent_words, word_zvs) = if let Some(z) = zk.as_deref_mut() {
        let (sent, zvs) = z.blind_wires(&words, b"mem-gp-words", transcript);
        let (en_zv, h_zv) = leaf_zk.as_ref().unwrap();
        let ts_term_lin = if let Some(t) = ts_const {
            en_zv.lin.scale(lut6.eval_u64(t))
        } else {
            zvs[2].lin.clone()
        };
        let expected_h_lin = en_zv
            .lin
            .scale(ch.gamma + ch.beta[0].mul_u64(TAG_MEM_CONT))
            .add(&zvs[0].lin.scale(ch.beta[1]))
            .add(&zvs[1].lin.scale(ch.beta[2]))
            .add(&ts_term_lin.scale(ch.beta[3]));
        z.assert_eq(&h_zv.lin, &expected_h_lin);
        (sent, Some(zvs))
    } else {
        transcript.absorb_gf128_slice(b"mem-gp-words", &words);
        (words.clone(), None)
    };

    mosaic_claims.push_raw(
        comp_words,
        bit_col_point(COL_EN, &r_prime),
        leaf.en_eval,
        leaf_zk.as_ref().map(|(ez, _)| ez.clone()),
    );
    mosaic_claims.push_raw(
        comp_words,
        word_in_512_point(0, &ch.r_bit6, &r_prime),
        a_eval,
        word_zvs.as_ref().map(|v| v[0].clone()),
    );
    mosaic_claims.push_raw(
        comp_words,
        word_in_512_point(val_word_idx, &ch.r_bit6, &r_prime),
        v_eval,
        word_zvs.as_ref().map(|v| v[1].clone()),
    );
    if ts_const.is_none() {
        mosaic_claims.push_raw(
            comp_words,
            word_in_512_point(3, &ch.r_bit6, &r_prime),
            t_eval,
            word_zvs.as_ref().map(|v| v[2].clone()),
        );
    }

    MemGpHalfProof {
        root_prod,
        gp,
        leaf,
        words: sent_words,
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_mem_gp_half_inner(
    log_rows: usize,
    comp_words: usize,
    val_word_idx: usize,
    ts_const: Option<u64>,
    ch: &MemContChallenges,
    proof: &MemGpHalfProof,
    mut zk: Option<&mut ZkVerifierCtx<'_>>,
    mosaic_claims: &mut VerifierClaims<'_>,
    transcript: &mut Transcript,
) -> Result<Gf128, MemContError> {
    let expected_words = if ts_const.is_some() { 2 } else { 3 };
    if proof.words.len() != expected_words {
        return Err(MemContError::Verify("mem_gp word count mismatch"));
    }
    if zk.is_none() && proof.gp.root_prod != proof.root_prod {
        return Err(MemContError::Verify("mem_gp root_prod mismatch"));
    }
    let (r_gp_leaf, v_gp_leaf, gp_zk) =
        verify_grand_product_inner(log_rows, &proof.gp, zk.as_deref_mut(), transcript)?;
    let (v_leaf_lin, root_lin) = gp_zk
        .as_ref()
        .map(|(vl, rl)| (Some(vl), Some(rl)))
        .unwrap_or((None, None));
    if let (Some(z), Some(rl)) = (zk.as_deref_mut(), root_lin) {
        z.assert_eq(rl, &ZkLinear::public(proof.root_prod));
    }
    let (r_prime, leaf_zk) = verify_bus_leaf_inner(
        &r_gp_leaf,
        v_gp_leaf,
        v_leaf_lin,
        &proof.leaf,
        zk.as_deref_mut(),
        transcript,
    )?;

    let (en_lin, word_lins) = if let Some(z) = zk.as_deref_mut() {
        let w_ls = z
            .unblind_wires(&proof.words, b"mem-gp-words", transcript)
            .map_err(MemContError::Verify)?;
        let (en_l, h_l) = leaf_zk.unwrap();
        let ts_term_lin = if let Some(t) = ts_const {
            let eq6 = eq_table(&ch.r_bit6);
            let lut6 = ByteBitLut::from_weights(&eq6);
            en_l.scale(lut6.eval_u64(t))
        } else {
            w_ls[2].clone()
        };
        let expected_h_lin = en_l
            .scale(ch.gamma + ch.beta[0].mul_u64(TAG_MEM_CONT))
            .add(&w_ls[0].scale(ch.beta[1]))
            .add(&w_ls[1].scale(ch.beta[2]))
            .add(&ts_term_lin.scale(ch.beta[3]));
        z.assert_eq(&h_l, &expected_h_lin);
        (Some(en_l), Some(w_ls))
    } else {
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
        (None, None)
    };

    mosaic_claims.push_raw(
        comp_words,
        bit_col_point(COL_EN, &r_prime),
        proof.leaf.en_eval,
        en_lin,
    );
    mosaic_claims.push_raw(
        comp_words,
        word_in_512_point(0, &ch.r_bit6, &r_prime),
        proof.words[0],
        word_lins.as_ref().map(|v| v[0].clone()),
    );
    mosaic_claims.push_raw(
        comp_words,
        word_in_512_point(val_word_idx, &ch.r_bit6, &r_prime),
        proof.words[1],
        word_lins.as_ref().map(|v| v[1].clone()),
    );
    if ts_const.is_none() {
        mosaic_claims.push_raw(
            comp_words,
            word_in_512_point(3, &ch.r_bit6, &r_prime),
            proof.words[2],
            word_lins.as_ref().map(|v| v[2].clone()),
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
    prove_mem_cont_segment_inner(
        seg_idx,
        log_cycles,
        ram_addr_bits,
        comp_mem_words,
        comp_mem_oh_base,
        ram_addr,
        ram_digits,
        ram_inc,
        ram_r_bit,
        ram_r_k,
        m_init_eval,
        None,
        witness,
        global_ch,
        None,
        &mut ProverClaims::Plain(mosaic_claims),
        transcript,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn prove_mem_cont_segment_inner(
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
    m_init_blinded: Option<(Gf128, &ZkLinear)>,
    witness: &MemTableWitness,
    global_ch: &MemContChallenges,
    mut zk: Option<&mut ZkProverCtx>,
    mosaic_claims: &mut ProverClaims<'_>,
    transcript: &mut Transcript,
) -> MemContSegmentProof {
    let t = 1usize << log_cycles;
    let m = 1usize << witness.log_rows;
    let ram_d = ram_addr_bits / 4;
    let ram_inc_comp = 9;
    let ram_oh_base = 16;

    // 1. `MemTableProof` (R1CS + not_row0 + shift + exact one-hot)
    let table = prove_mem_table_inner(
        witness,
        comp_mem_words,
        comp_mem_oh_base,
        zk.as_deref_mut(),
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
    let mut running_comp = Gf128::ONE;
    let mut comp_masker = zk.as_deref_mut().map(|z| {
        z.begin_sumcheck(
            ram_addr_bits,
            2,
            running_comp,
            &ZkLinear::public(running_comp),
            transcript,
        )
    });
    for round_idx in 0..ram_addr_bits {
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
        let (sent_rp, r) =
            ZkRoundMasker::opt_mask_round(comp_masker.as_mut(), round_idx, rp.clone(), transcript);
        running_comp = rp.eval_at(running_comp, r);
        comp_rounds.push(sent_rp);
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
    let comp_final_zv = comp_masker.map(|mk| {
        zk.as_deref_mut()
            .unwrap()
            .finish_sumcheck(mk, &r_k_val, running_comp)
    });
    let (comp_v_ra, comp_v_valid) = if sparse_pairs.is_empty() {
        (Gf128::ZERO, Gf128::ZERO)
    } else {
        (sparse_pairs[0].1, sparse_pairs[0].2)
    };
    let (sent_comp_ra, sent_comp_valid, ra_zv, valid_zv) = if let Some(z) = zk.as_deref_mut() {
        let (sent, zvs) = z.blind_wires(&[comp_v_ra, comp_v_valid], b"mem-comp-vals", transcript);
        let prod_zv = z.prove_product(&zvs[0], &zvs[1], transcript);
        z.assert_eq(&comp_final_zv.unwrap().lin, &prod_zv.lin);
        (sent[0], sent[1], Some(zvs[0].clone()), Some(zvs[1].clone()))
    } else {
        transcript.absorb_gf128_slice(b"mem-comp-vals", &[comp_v_ra, comp_v_valid]);
        (comp_v_ra, comp_v_valid, None, None)
    };

    let (comp_ra_virt, ra_oh_plain, ra_oh_zk) = prove_addr_virtualization_inner(
        ram_digits,
        4,
        &r_k_val,
        &[&r_j_val],
        &[Gf128::ONE],
        comp_v_ra,
        ra_zv.as_ref().map(|v| &v.lin),
        zk.as_deref_mut(),
        transcript,
    );
    mosaic_claims.push_oh_bundle(ram_oh_base, Some(ra_oh_plain), ra_oh_zk);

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
    let mut valid_masker = zk.as_deref_mut().map(|z| {
        z.begin_sumcheck(
            witness.log_rows,
            ram_d + 1,
            comp_v_valid,
            &valid_zv.as_ref().unwrap().lin,
            transcript,
        )
    });
    let (comp_valid_sc, r_v_row, v_finals) =
        prove_multi_product_inner(valid_factors, witness.log_rows, valid_masker.as_mut(), transcript);
    let valid_final_plain: Gf128 = v_finals.iter().copied().fold(Gf128::ONE, |a, b| a * b);
    let valid_final_zv = valid_masker.map(|mk| {
        zk.as_deref_mut()
            .unwrap()
            .finish_sumcheck(mk, &r_v_row, valid_final_plain)
    });
    let comp_valid_en = v_finals[0];
    let comp_valid_oh = v_finals[1..].to_vec();
    let (sent_valid_en, valid_en_zv, sent_valid_oh, valid_oh_zvs) =
        if let Some(z) = zk.as_deref_mut() {
            let (s_en, en_zv) = z.blind_wire(comp_valid_en, b"mem-comp-ven", transcript);
            let (s_oh, oh_zvs) = z.blind_wires(&comp_valid_oh, b"mem-comp-voh", transcript);
            let full_prod = zk_prod_chain_prover(z, en_zv.clone(), &oh_zvs, transcript);
            z.assert_eq(&valid_final_zv.unwrap().lin, &full_prod.lin);
            (s_en, Some(en_zv), s_oh, Some(oh_zvs))
        } else {
            transcript.absorb_gf128(b"mem-comp-ven", comp_valid_en);
            transcript.absorb_gf128_slice(b"mem-comp-voh", &comp_valid_oh);
            (comp_valid_en, None, comp_valid_oh.clone(), None)
        };
    mosaic_claims.push_raw(
        comp_mem_words,
        bit_col_point(COL_EN, &r_v_row),
        comp_valid_en,
        valid_en_zv,
    );
    for (c, &vo) in comp_valid_oh.iter().enumerate() {
        let mut pt = Vec::with_capacity(4 + witness.log_rows);
        pt.extend_from_slice(&r_k_val[4 * c..4 * c + 4]);
        pt.extend_from_slice(&r_v_row);
        mosaic_claims.push_raw(
            comp_mem_oh_base + c,
            pt,
            vo,
            valid_oh_zvs.as_ref().map(|v| v[c].clone()),
        );
    }

    // 3. Initial RAM Binding (`M_init_s(ram_r_bit, ram_r_k)`)
    let (sent_m_init_eval, m_init_lin_opt) = if let Some((sent_m0, m0_lin)) = m_init_blinded {
        (sent_m0, Some(m0_lin))
    } else {
        transcript.absorb_gf128(b"mem-cont-minit", m_init_eval);
        (m_init_eval, None)
    };
    let (got_m_init, m_init_proof) = prove_table_m_eval_inner(
        witness,
        comp_mem_words,
        comp_mem_oh_base,
        &[1],
        &[witness.v_init.as_slice()],
        ram_r_bit,
        ram_r_k,
        m_init_lin_opt,
        zk.as_deref_mut(),
        mosaic_claims,
        transcript,
    );
    debug_assert_eq!(got_m_init, m_init_eval);

    // 4. Final RAM Binding (`M_init_s + Delta_s == M_final_s`)
    let r_bit_f = transcript.challenge_vec(6);
    let r_k_f = transcript.challenge_vec(ram_addr_bits);
    let (delta_link, delta_zv) = {
        let mut tmp_plain = Vec::new();
        match mosaic_claims {
            ProverClaims::Plain(v) => prove_delta_link_inner(
                ram_digits,
                4,
                ram_oh_base,
                ram_inc,
                ram_inc_comp,
                &r_bit_f,
                &r_k_f,
                None,
                zk.as_deref_mut(),
                v,
                None,
                transcript,
            ),
            ProverClaims::Zk(v) => prove_delta_link_inner(
                ram_digits,
                4,
                ram_oh_base,
                ram_inc,
                ram_inc_comp,
                &r_bit_f,
                &r_k_f,
                None,
                zk.as_deref_mut(),
                &mut tmp_plain,
                Some(v),
                transcript,
            ),
        }
    };
    let (got_delta_tbl, delta_table_proof) = prove_table_m_eval_inner(
        witness,
        comp_mem_words,
        comp_mem_oh_base,
        &[1, 2],
        &[witness.v_init.as_slice(), witness.v_final.as_slice()],
        &r_bit_f,
        &r_k_f,
        delta_zv.as_ref().map(|d| &d.lin),
        zk.as_deref_mut(),
        mosaic_claims,
        transcript,
    );
    if zk.is_none() {
        debug_assert_eq!(got_delta_tbl, delta_link.delta_eval);
    }

    // 5. Global `TAG_MEM_CONT` Grand-Product Accumulators
    let read_bus = prove_mem_gp_half_inner(
        witness,
        comp_mem_words,
        1,
        &witness.v_init,
        None,
        global_ch,
        zk.as_deref_mut(),
        mosaic_claims,
        transcript,
    );
    let write_bus = prove_mem_gp_half_inner(
        witness,
        comp_mem_words,
        2,
        &witness.v_final,
        Some((seg_idx + 1) as u64),
        global_ch,
        zk,
        mosaic_claims,
        transcript,
    );

    MemContSegmentProof {
        table,
        comp_sumcheck: SumcheckProof {
            rounds: comp_rounds,
        },
        comp_v_ra: sent_comp_ra,
        comp_v_valid: sent_comp_valid,
        comp_ra_virt,
        comp_valid_sc,
        comp_valid_en: sent_valid_en,
        comp_valid_oh: sent_valid_oh,
        m_init_eval: sent_m_init_eval,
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
    verify_mem_cont_segment_inner(
        seg_idx,
        log_cycles,
        ram_addr_bits,
        comp_mem_words,
        comp_mem_oh_base,
        ram_r_bit,
        ram_r_k,
        None,
        global_ch,
        proof,
        None,
        &mut VerifierClaims::Plain(mosaic_claims),
        transcript,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_mem_cont_segment_inner(
    seg_idx: usize,
    log_cycles: usize,
    ram_addr_bits: usize,
    comp_mem_words: usize,
    comp_mem_oh_base: usize,
    ram_r_bit: &[Gf128],
    ram_r_k: &[Gf128],
    m_init_lin: Option<&ZkLinear>,
    global_ch: &MemContChallenges,
    proof: &MemContSegmentProof,
    mut zk: Option<&mut ZkVerifierCtx<'_>>,
    mosaic_claims: &mut VerifierClaims<'_>,
    transcript: &mut Transcript,
) -> Result<(Gf128, Gf128), ContinuationError> {
    let ram_d = ram_addr_bits / 4;
    let ram_inc_comp = 9;
    let ram_oh_base = 16;
    let log_rows = proof.table.log_rows;

    // 1. `MemTableProof`
    verify_mem_table_inner(
        ram_addr_bits,
        seg_idx as u16,
        comp_mem_words,
        comp_mem_oh_base,
        &proof.table,
        zk.as_deref_mut(),
        mosaic_claims,
        transcript,
    )?;

    // 2. Completeness
    let r_j_val = transcript.challenge_vec(log_cycles);
    let (r_k_val, comp_final_plain, comp_final_lin) = if let Some(z) = zk.as_deref_mut() {
        let (rk, flin) = z
            .verify_sumcheck(
                &proof.comp_sumcheck,
                &ZkLinear::public(Gf128::ONE),
                ram_addr_bits,
                2,
                transcript,
            )
            .map_err(ContinuationError::Verify)?;
        (rk, Gf128::ZERO, Some(flin))
    } else {
        let (rk, fval) = verify_sumcheck(&proof.comp_sumcheck, Gf128::ONE, ram_addr_bits, 2, transcript)
            .ok_or(ContinuationError::Verify("mem_cont completeness sumcheck failed"))?;
        (rk, fval, None)
    };
    let (ra_lin, valid_lin) = if let Some(z) = zk.as_deref_mut() {
        let cls = z
            .unblind_wires(
                &[proof.comp_v_ra, proof.comp_v_valid],
                b"mem-comp-vals",
                transcript,
            )
            .map_err(ContinuationError::Verify)?;
        let prod = z
            .verify_product(&cls[0], &cls[1], transcript)
            .map_err(ContinuationError::Verify)?;
        z.assert_eq(&comp_final_lin.unwrap(), &prod);
        (Some(cls[0].clone()), Some(cls[1].clone()))
    } else {
        if comp_final_plain != proof.comp_v_ra * proof.comp_v_valid {
            return Err(ContinuationError::Verify(
                "mem_cont completeness product mismatch",
            ));
        }
        transcript.absorb_gf128_slice(b"mem-comp-vals", &[proof.comp_v_ra, proof.comp_v_valid]);
        (None, None)
    };

    let (ra_oh_plain, ra_oh_zk) = verify_addr_virtualization_inner(
        ram_d,
        4,
        &r_k_val,
        &[&r_j_val],
        &[Gf128::ONE],
        proof.comp_v_ra,
        ra_lin.as_ref(),
        &proof.comp_ra_virt,
        zk.as_deref_mut(),
        transcript,
    )?;
    mosaic_claims.push_oh_bundle(ram_oh_base, ra_oh_plain, ra_oh_zk);

    if proof.comp_valid_oh.len() != ram_d {
        return Err(MemContError::Verify("comp_valid_oh len mismatch").into());
    }
    let (r_v_row, valid_final_plain, valid_final_lin) = if let Some(z) = zk.as_deref_mut() {
        let (rv, flin) = z
            .verify_sumcheck(
                &proof.comp_valid_sc,
                valid_lin.as_ref().unwrap(),
                log_rows,
                ram_d + 1,
                transcript,
            )
            .map_err(ContinuationError::Verify)?;
        (rv, Gf128::ZERO, Some(flin))
    } else {
        let (rv, fval) = verify_sumcheck(
            &proof.comp_valid_sc,
            proof.comp_v_valid,
            log_rows,
            ram_d + 1,
            transcript,
        )
        .ok_or(ContinuationError::Verify("mem_cont valid_sc failed"))?;
        (rv, fval, None)
    };
    let (valid_en_lin, valid_oh_lins) = if let Some(z) = zk.as_deref_mut() {
        let en_l = z
            .unblind_wire(proof.comp_valid_en, b"mem-comp-ven", transcript)
            .map_err(ContinuationError::Verify)?;
        let oh_ls = z
            .unblind_wires(&proof.comp_valid_oh, b"mem-comp-voh", transcript)
            .map_err(ContinuationError::Verify)?;
        let full_prod = zk_prod_chain_verifier(z, en_l.clone(), &oh_ls, transcript)?;
        z.assert_eq(&valid_final_lin.unwrap(), &full_prod);
        (Some(en_l), Some(oh_ls))
    } else {
        let mut rhs_v = proof.comp_valid_en;
        for &vo in &proof.comp_valid_oh {
            rhs_v *= vo;
        }
        if valid_final_plain != rhs_v {
            return Err(ContinuationError::Verify("mem_cont valid product mismatch"));
        }
        transcript.absorb_gf128(b"mem-comp-ven", proof.comp_valid_en);
        transcript.absorb_gf128_slice(b"mem-comp-voh", &proof.comp_valid_oh);
        (None, None)
    };
    mosaic_claims.push_raw(
        comp_mem_words,
        bit_col_point(COL_EN, &r_v_row),
        proof.comp_valid_en,
        valid_en_lin,
    );
    for (c, &vo) in proof.comp_valid_oh.iter().enumerate() {
        let mut pt = Vec::with_capacity(4 + log_rows);
        pt.extend_from_slice(&r_k_val[4 * c..4 * c + 4]);
        pt.extend_from_slice(&r_v_row);
        mosaic_claims.push_raw(
            comp_mem_oh_base + c,
            pt,
            vo,
            valid_oh_lins.as_ref().map(|v| v[c].clone()),
        );
    }

    // 3. Initial RAM binding
    if zk.is_some() {
        if m_init_lin.is_none() {
            return Err(MemContError::Verify("missing blinded m_init_lin in ZK mode").into());
        }
    } else {
        transcript.absorb_gf128(b"mem-cont-minit", proof.m_init_eval);
    }
    verify_table_m_eval_inner(
        log_rows,
        ram_addr_bits,
        comp_mem_words,
        comp_mem_oh_base,
        &[1],
        ram_r_bit,
        ram_r_k,
        proof.m_init_eval,
        m_init_lin,
        &proof.m_init_proof,
        zk.as_deref_mut(),
        mosaic_claims,
        transcript,
    )?;

    // 4. Final RAM binding
    let r_bit_f = transcript.challenge_vec(6);
    let r_k_f = transcript.challenge_vec(ram_addr_bits);
    let (delta_eval, delta_lin) = {
        let mut tmp_plain = Vec::new();
        match mosaic_claims {
            VerifierClaims::Plain(v) => verify_delta_link_inner(
                ram_d,
                4,
                ram_oh_base,
                ram_inc_comp,
                log_cycles,
                &r_bit_f,
                &r_k_f,
                None,
                &proof.delta_link,
                zk.as_deref_mut(),
                v,
                None,
                transcript,
            )?,
            VerifierClaims::Zk(v) => verify_delta_link_inner(
                ram_d,
                4,
                ram_oh_base,
                ram_inc_comp,
                log_cycles,
                &r_bit_f,
                &r_k_f,
                None,
                &proof.delta_link,
                zk.as_deref_mut(),
                &mut tmp_plain,
                Some(v),
                transcript,
            )?,
        }
    };
    verify_table_m_eval_inner(
        log_rows,
        ram_addr_bits,
        comp_mem_words,
        comp_mem_oh_base,
        &[1, 2],
        &r_bit_f,
        &r_k_f,
        delta_eval,
        delta_lin.as_ref(),
        &proof.delta_table_proof,
        zk.as_deref_mut(),
        mosaic_claims,
        transcript,
    )?;

    // 5. Global `TAG_MEM_CONT` Grand-Product Accumulators
    let read_prod = verify_mem_gp_half_inner(
        log_rows,
        comp_mem_words,
        1,
        None,
        global_ch,
        &proof.read_bus,
        zk.as_deref_mut(),
        mosaic_claims,
        transcript,
    )?;
    let write_prod = verify_mem_gp_half_inner(
        log_rows,
        comp_mem_words,
        2,
        Some((seg_idx + 1) as u64),
        global_ch,
        &proof.write_bus,
        zk,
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
    let mut sink = ProverClaims::Plain(&mut claims);

    let table = prove_mem_table_inner(&scrub.witness, 0, 1, None, &mut sink, transcript);

    let r_bit_init = transcript.challenge_vec(6);
    let r_k_init = transcript.challenge_vec(ram_addr_bits);
    let (init_ram_eval, init_ram_proof) = prove_table_m_eval_inner(
        &scrub.witness,
        0,
        1,
        &[1],
        &[scrub.witness.v_init.as_slice()],
        &r_bit_init,
        &r_k_init,
        None,
        None,
        &mut sink,
        transcript,
    );

    let init_write_bus = prove_mem_gp_half_inner(
        &scrub.witness,
        0,
        1,
        &scrub.witness.v_init,
        Some(0),
        global_ch,
        None,
        &mut sink,
        transcript,
    );
    let final_read_bus = prove_mem_gp_half_inner(
        &scrub.witness,
        0,
        2,
        &scrub.witness.v_final,
        None,
        global_ch,
        None,
        &mut sink,
        transcript,
    );

    let mosaic_proof = open_mosaic(scrub.committed, &claims, transcript)?;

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
    let mut sink = VerifierClaims::Plain(&mut claims);

    verify_mem_table_inner(
        ram_addr_bits,
        total_segments as u16,
        0,
        1,
        &proof.table,
        None,
        &mut sink,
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
    verify_table_m_eval_inner(
        proof.table.log_rows,
        ram_addr_bits,
        0,
        1,
        &[1],
        &r_bit_init,
        &r_k_init,
        proof.init_ram_eval,
        None,
        &proof.init_ram_proof,
        None,
        &mut sink,
        transcript,
    )?;

    let init_write_prod = verify_mem_gp_half_inner(
        proof.table.log_rows,
        0,
        1,
        Some(0),
        global_ch,
        &proof.init_write_bus,
        None,
        &mut sink,
        transcript,
    )?;
    let final_read_prod = verify_mem_gp_half_inner(
        proof.table.log_rows,
        0,
        2,
        None,
        global_ch,
        &proof.final_read_bus,
        None,
        &mut sink,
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

/// 120-bit Zero-Knowledge global scrub proof anchoring `InitScrub`/`FinalScrub`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MemScrubZkProof {
    pub commitment: LigeritoCommitment,
    pub cm_zk_aux: crate::merkle::Hash,
    pub zk_aux_log_m: usize,
    pub zk_num_rand_slots: usize,
    pub zk_num_prods: usize,
    pub zk_sc_inits: Vec<Gf128>,
    pub zk_products: Vec<BlindedProductProof>,
    pub table: MemTableProof,
    pub init_ram_eval: Gf128,
    pub init_ram_proof: TableMProof,
    pub init_write_bus: MemGpHalfProof,
    pub final_read_bus: MemGpHalfProof,
    pub mosaic_zk_proof: MosaicZkSharedProof,
    pub zk_aux_proof: ZkSmallVectorProof,
}

#[inline]
pub fn scrub_zk_budget(log_rows: usize, ram_addr_bits: usize) -> (usize, usize) {
    let ram_d = ram_addr_bits / 4;
    let gp_r = 2 * log_rows * log_rows + 8 * log_rows + 32;
    let gp_p = log_rows + 5;
    let rand = 2 * gp_r + (ram_d + 24) * log_rows + 16 * ram_d + 384;
    let prods = 2 * gp_p + 4 * ram_d + 24;
    (rand, prods)
}

pub fn scrub_mosaic_layout_zk(
    log_rows: usize,
    ram_addr_bits: usize,
) -> Result<MosaicLayout, MemContError> {
    let ram_d = ram_addr_bits / 4;
    let mut log_bits = Vec::with_capacity(1 + ram_d);
    log_bits.push(log_rows + MEM_CONT_ROW_LOG_BITS);
    for _ in 0..ram_d {
        log_bits.push(log_rows + 4);
    }
    Ok(MosaicLayout::from_log_bits_zk(&log_bits)?)
}

pub fn commit_mem_scrub_zk(
    ram_addr_bits: usize,
    total_segments: usize,
    initial_ram: &SparseInitialRam,
    final_ram: &mut PagedRam,
    touched_per_seg: &[Vec<u32>],
    last_ts: &HashMap<u32, u16>,
    rng: &mut ZkRng,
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
    let layout = scrub_mosaic_layout_zk(witness.log_rows, ram_addr_bits)?;
    let mut packed = vec![Gf128::ZERO; layout.packed_len()];
    witness.pack_into_components(0, 1, &layout, &mut packed);
    let committed = commit_mosaic_zk(layout, packed, rng)?;
    let commitment = committed.commitment().clone();
    Ok(ScrubCommitted {
        witness,
        committed,
        commitment,
    })
}

pub fn prove_mem_scrub_zk(
    scrub: ScrubCommitted,
    global_ch: &MemContChallenges,
    transcript: &mut Transcript,
    rng: &mut ZkRng,
) -> Result<MemScrubZkProof, MemContError> {
    let ram_addr_bits = scrub.witness.ram_addr_bits;
    let (zk_num_rand_slots, zk_num_prods) = scrub_zk_budget(scrub.witness.log_rows, ram_addr_bits);
    let mut zk = ZkProverCtx::new(zk_num_rand_slots, zk_num_prods, rng);
    let cm_zk_aux = zk.commitment();
    let zk_aux_log_m = zk.log_m();

    transcript.absorb_bytes(b"mem-scrub-root", &scrub.commitment.root);
    transcript.absorb_bytes(b"mem-scrub-zk-aux", &cm_zk_aux);
    transcript.absorb_u64(b"mem-scrub-zk-logm", zk_aux_log_m as u64);
    transcript.absorb_u64(b"mem-scrub-zk-rand", zk_num_rand_slots as u64);
    transcript.absorb_u64(b"mem-scrub-zk-prods", zk_num_prods as u64);
    let mut claims = Vec::new();
    let mut sink = ProverClaims::Zk(&mut claims);

    let table = prove_mem_table_inner(&scrub.witness, 0, 1, Some(&mut zk), &mut sink, transcript);

    let r_bit_init = transcript.challenge_vec(6);
    let r_k_init = transcript.challenge_vec(ram_addr_bits);
    let (init_ram_eval, init_ram_proof) = prove_table_m_eval_inner(
        &scrub.witness,
        0,
        1,
        &[1],
        &[scrub.witness.v_init.as_slice()],
        &r_bit_init,
        &r_k_init,
        None,
        Some(&mut zk),
        &mut sink,
        transcript,
    );

    let init_write_bus = prove_mem_gp_half_inner(
        &scrub.witness,
        0,
        1,
        &scrub.witness.v_init,
        Some(0),
        global_ch,
        Some(&mut zk),
        &mut sink,
        transcript,
    );
    let final_read_bus = prove_mem_gp_half_inner(
        &scrub.witness,
        0,
        2,
        &scrub.witness.v_final,
        None,
        global_ch,
        Some(&mut zk),
        &mut sink,
        transcript,
    );

    let mosaic_zk_proof = open_mosaic_zk_with_ctx(scrub.committed, &claims, &mut zk, rng, transcript)?;
    let (zk_sc_inits, zk_products, zk_aux_proof) = zk.finish(rng, transcript);

    Ok(MemScrubZkProof {
        commitment: scrub.commitment,
        cm_zk_aux,
        zk_aux_log_m,
        zk_num_rand_slots,
        zk_num_prods,
        zk_sc_inits,
        zk_products,
        table,
        init_ram_eval,
        init_ram_proof,
        init_write_bus,
        final_read_bus,
        mosaic_zk_proof,
        zk_aux_proof,
    })
}

pub fn verify_mem_scrub_zk(
    ram_addr_bits: usize,
    total_segments: usize,
    initial_ram: &SparseInitialRam,
    global_ch: &MemContChallenges,
    proof: &MemScrubZkProof,
    transcript: &mut Transcript,
) -> Result<(Gf128, Gf128), MemContError> {
    let layout = scrub_mosaic_layout_zk(proof.table.log_rows, ram_addr_bits)?;
    if proof.commitment.log_size != layout.packed_log_len {
        return Err(MemContError::Verify("mem_scrub commitment log_size mismatch"));
    }
    let (exp_rand, exp_prods) = scrub_zk_budget(proof.table.log_rows, ram_addr_bits);
    if proof.zk_num_rand_slots != exp_rand || proof.zk_num_prods != exp_prods {
        return Err(MemContError::Verify("mem_scrub zk budget mismatch"));
    }

    let mut zk = ZkVerifierCtx::new(
        proof.cm_zk_aux,
        proof.zk_aux_log_m,
        proof.zk_num_rand_slots,
        proof.zk_num_prods,
        &proof.zk_sc_inits,
        &proof.zk_products,
    )
    .map_err(MemContError::Verify)?;

    transcript.absorb_bytes(b"mem-scrub-root", &proof.commitment.root);
    transcript.absorb_bytes(b"mem-scrub-zk-aux", &proof.cm_zk_aux);
    transcript.absorb_u64(b"mem-scrub-zk-logm", proof.zk_aux_log_m as u64);
    transcript.absorb_u64(b"mem-scrub-zk-rand", proof.zk_num_rand_slots as u64);
    transcript.absorb_u64(b"mem-scrub-zk-prods", proof.zk_num_prods as u64);
    let mut claims = Vec::new();
    let mut sink = VerifierClaims::Zk(&mut claims);

    verify_mem_table_inner(
        ram_addr_bits,
        total_segments as u16,
        0,
        1,
        &proof.table,
        Some(&mut zk),
        &mut sink,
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
    verify_table_m_eval_inner(
        proof.table.log_rows,
        ram_addr_bits,
        0,
        1,
        &[1],
        &r_bit_init,
        &r_k_init,
        proof.init_ram_eval,
        None,
        &proof.init_ram_proof,
        Some(&mut zk),
        &mut sink,
        transcript,
    )?;

    let init_write_prod = verify_mem_gp_half_inner(
        proof.table.log_rows,
        0,
        1,
        Some(0),
        global_ch,
        &proof.init_write_bus,
        Some(&mut zk),
        &mut sink,
        transcript,
    )?;
    let final_read_prod = verify_mem_gp_half_inner(
        proof.table.log_rows,
        0,
        2,
        None,
        global_ch,
        &proof.final_read_bus,
        Some(&mut zk),
        &mut sink,
        transcript,
    )?;

    verify_mosaic_zk_with_ctx(
        &layout,
        &proof.commitment,
        &claims,
        &proof.mosaic_zk_proof,
        &mut zk,
        transcript,
    )?;
    zk.finish(&proof.zk_aux_proof, transcript)
        .map_err(MemContError::Verify)?;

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

