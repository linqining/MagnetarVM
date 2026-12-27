//! `#![no_std]` Unified Structured CCS (R1CS + Plonkish + AIR) verifier for MagnetarVM recursion.
//!
//! Mirrors `magnetar_fast::ccs` byte-for-byte in schema validation, SHA-256 `spec_digest()`,
//! `ccs_registry_digest()`, ZK auxiliary budget arithmetic, Gruen `eq`-factored arbitrary-degree
//! sum-check verification, optional `inc(r_inst, y)` AIR shift sum-check, and split IN/OUT GKR
//! Grand-Product bus binding (including `BIT_COPROC_OUT_EN = 1` for multi-row AIR blocks).

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::bus::{verify_bus_leaf, verify_grand_product};
use crate::field::{eq_eval, eq_table, fold_lsb_in_place, inc_eval};
#[cfg(feature = "nonzk")]
use crate::mosaic::GuestBitClaim;
use crate::proof_types::{
    read_bus_leaf, read_grand_product, read_sumcheck, GuestCoprocBusHalfProof, WireReader,
};
use crate::r1cs::{BIT_COPROC_EN, W_COPROC_CID};
use crate::transcript::{verify_sumcheck, GuestSumcheckProof};
#[cfg(feature = "zk")]
use crate::zk::{
    verify_bus_leaf_zk, verify_grand_product_zk, GuestZkVerifierCtx, ZkLin, ZkMosaicClaims,
};
use crate::{GuestGf128, GuestSha256, GuestTranscript};

pub const MAX_CCS_DEGREE: usize = 8;
pub const CCS_NUM_VIRT_COLS: usize = 4;
pub const VIRT_OFF_ONE: usize = 0;
pub const VIRT_OFF_IS_FIRST: usize = 1;
pub const VIRT_OFF_IS_LAST: usize = 2;
pub const VIRT_OFF_IS_TRANS: usize = 3;

pub const TAG_CUSTOM_CCS_BASE: u64 = 16;
pub const MAX_CUSTOM_CCS_SLOTS: usize = 16;
pub const BIT_COPROC_OUT_EN: usize = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum GuestCcsRowAccess {
    Current = 0,
    Next = 1,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GuestCcsF2Matrix {
    pub access: GuestCcsRowAccess,
    pub rows: Vec<Vec<u32>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GuestCcsGf128Matrix {
    pub access: GuestCcsRowAccess,
    pub rows: Vec<Vec<(u32, GuestGf128)>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GuestCcsMultisetTerm {
    pub coeff: GuestGf128,
    pub matrices: Vec<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GuestDualCcsSpec {
    pub name: String,
    pub tag: u64,
    pub row_log_bits: usize,
    pub bus_col_log_bits: usize,
    pub log_rows_per_call: usize,

    pub s1_log_rows: usize,
    pub s1_matrices: Vec<GuestCcsF2Matrix>,
    pub s1_terms: Vec<Vec<usize>>,

    pub s2_log_rows: usize,
    pub s2_matrices: Vec<GuestCcsGf128Matrix>,
    pub s2_terms: Vec<GuestCcsMultisetTerm>,

    pub in_log_beats: usize,
    pub in_beat_valid: Vec<u8>,
    pub in_beat_word_cols: Vec<Option<usize>>,

    pub out_log_beats: usize,
    pub out_beat_valid: Vec<u8>,
    pub out_beat_word_cols: Vec<Option<usize>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GuestCcsNextShiftProof {
    pub inc_sc: GuestSumcheckProof,
    pub next_comb_eval: GuestGf128,
    pub next_col_proof: GuestSumcheckProof,
    pub next_w_eval: GuestGf128,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GuestCcsRelationProof {
    pub log_rows: usize,
    pub s1_row_proof: Option<GuestSumcheckProof>,
    pub s2_row_proof: Option<GuestSumcheckProof>,
    pub inst_proof: GuestSumcheckProof,
    pub s1_matrix_evals: Vec<GuestGf128>,
    pub s2_matrix_evals: Vec<GuestGf128>,
    pub cur_col_proof: GuestSumcheckProof,
    pub cur_w_eval: GuestGf128,
    pub next_shift_proof: Option<GuestCcsNextShiftProof>,
}

#[derive(Clone, Debug)]
pub struct GuestCcsCoprocProof {
    pub ccs_proof: GuestCcsRelationProof,
    pub in_bus: GuestCoprocBusHalfProof,
    pub out_bus: GuestCoprocBusHalfProof,
}

impl GuestDualCcsSpec {
    #[inline]
    pub fn row_bits(&self) -> usize {
        1usize << self.row_log_bits
    }

    #[inline]
    pub fn row_u64_words(&self) -> usize {
        self.row_bits() / 64
    }

    #[inline]
    pub fn has_s1(&self) -> bool {
        !self.s1_matrices.is_empty() && !self.s1_terms.is_empty()
    }

    #[inline]
    pub fn has_s2(&self) -> bool {
        !self.s2_matrices.is_empty() && !self.s2_terms.is_empty()
    }

    #[inline]
    pub fn has_next(&self) -> bool {
        self.s1_matrices
            .iter()
            .any(|m| m.access == GuestCcsRowAccess::Next)
            || self
                .s2_matrices
                .iter()
                .any(|m| m.access == GuestCcsRowAccess::Next)
    }

    #[inline]
    pub fn s1_degree(&self) -> usize {
        self.s1_terms.iter().map(|t| t.len()).max().unwrap_or(0)
    }

    #[inline]
    pub fn s2_degree(&self) -> usize {
        self.s2_terms
            .iter()
            .map(|t| t.matrices.len())
            .max()
            .unwrap_or(0)
    }

    #[inline]
    pub fn effective_block_bits(&self, log_rows: usize) -> usize {
        if self.log_rows_per_call > 0 {
            self.log_rows_per_call.min(log_rows)
        } else {
            log_rows
        }
    }

    #[inline]
    pub fn num_in_words(&self) -> usize {
        self.in_beat_word_cols.iter().filter(|w| w.is_some()).count()
    }

    #[inline]
    pub fn num_out_words(&self) -> usize {
        self.out_beat_word_cols
            .iter()
            .filter(|w| w.is_some())
            .count()
    }

    pub fn validate(&self) -> Result<(), &'static str> {
        if self.row_log_bits < 7 || self.row_log_bits > 20 {
            return Err("row_log_bits must be in 7..=20");
        }
        if self.bus_col_log_bits > self.row_log_bits {
            return Err("bus_col_log_bits > row_log_bits");
        }
        if self.log_rows_per_call > 20 {
            return Err("log_rows_per_call must be <= 20");
        }
        let max_col = self.row_bits() + CCS_NUM_VIRT_COLS;
        if !self.has_s1() && !self.has_s2() {
            return Err("DualCcsSpec must define s1 or s2 constraints");
        }
        if self.has_s1() {
            let num_rows = 1usize << self.s1_log_rows;
            if self.s1_log_rows > 16 {
                return Err("s1_log_rows must be <= 16");
            }
            for m in &self.s1_matrices {
                if m.rows.len() > num_rows {
                    return Err("s1 matrix exceeds 2^s1_log_rows");
                }
                for row in &m.rows {
                    for &c in row {
                        if (c as usize) >= max_col {
                            return Err("s1 column index out of bounds");
                        }
                    }
                }
            }
            let d = self.s1_degree();
            if d == 0 || d > MAX_CCS_DEGREE {
                return Err("s1 degree must be in 1..=MAX_CCS_DEGREE");
            }
            for term in &self.s1_terms {
                if term.is_empty() || term.len() > MAX_CCS_DEGREE {
                    return Err("s1 term arity invalid");
                }
                for &mid in term {
                    if mid >= self.s1_matrices.len() {
                        return Err("s1 term matrix index out of bounds");
                    }
                }
            }
        }
        if self.has_s2() {
            let num_rows = 1usize << self.s2_log_rows;
            if self.s2_log_rows > 16 {
                return Err("s2_log_rows must be <= 16");
            }
            for m in &self.s2_matrices {
                if m.rows.len() > num_rows {
                    return Err("s2 matrix exceeds 2^s2_log_rows");
                }
                for row in &m.rows {
                    for &(c, _) in row {
                        if (c as usize) >= max_col {
                            return Err("s2 column index out of bounds");
                        }
                    }
                }
            }
            let d = self.s2_degree();
            if d == 0 || d > MAX_CCS_DEGREE {
                return Err("s2 degree must be in 1..=MAX_CCS_DEGREE");
            }
            for term in &self.s2_terms {
                if term.matrices.is_empty() || term.matrices.len() > MAX_CCS_DEGREE {
                    return Err("s2 term arity invalid");
                }
                for &mid in &term.matrices {
                    if mid >= self.s2_matrices.len() {
                        return Err("s2 term matrix index out of bounds");
                    }
                }
            }
        }
        let in_len = 1usize << self.in_log_beats;
        if self.in_beat_valid.len() != in_len || self.in_beat_word_cols.len() != in_len {
            return Err("in_beat array length mismatch");
        }
        let out_len = 1usize << self.out_log_beats;
        if self.out_beat_valid.len() != out_len || self.out_beat_word_cols.len() != out_len {
            return Err("out_beat array length mismatch");
        }
        let row_words = self.row_u64_words();
        if self.tag != 0 {
            if self.bus_col_log_bits < 7 {
                return Err("bus_col_log_bits must be >= 7 for DMA mode");
            }
            if self.num_in_words() > 66 {
                return Err("num_in_words exceeds DMA buffer (66)");
            }
            if self.num_out_words() > 32 {
                return Err("num_out_words exceeds DMA buffer (32)");
            }
        }
        for (valid, wopt) in self
            .in_beat_valid
            .iter()
            .zip(&self.in_beat_word_cols)
            .chain(self.out_beat_valid.iter().zip(&self.out_beat_word_cols))
        {
            if *valid > 1 {
                return Err("beat_valid must be 0 or 1");
            }
            if let Some(w) = *wopt {
                if w >= row_words {
                    return Err("DMA beat word col out of bounds");
                }
                if (w + 1) * 64 > (1usize << self.bus_col_log_bits) {
                    return Err("DMA beat word exceeds bus_col_log_bits");
                }
            } else if *valid != 0 {
                return Err("valid DMA beat missing word column");
            }
        }
        Ok(())
    }

    /// Exact byte-for-byte mirror of `magnetar_fast::ccs::DualCcsSpec::spec_digest`.
    pub fn spec_digest(&self) -> [u8; 32] {
        let mut h = GuestSha256::new();
        h.update(b"magnetar-ccs-spec-v1");
        h.update(&self.tag.to_le_bytes());
        h.update(&(self.row_log_bits as u32).to_le_bytes());
        h.update(&(self.bus_col_log_bits as u32).to_le_bytes());
        h.update(&(self.log_rows_per_call as u32).to_le_bytes());

        h.update(&(self.s1_log_rows as u32).to_le_bytes());
        h.update(&(self.s1_matrices.len() as u32).to_le_bytes());
        for m in &self.s1_matrices {
            h.update(&[m.access as u8]);
            h.update(&(m.rows.len() as u32).to_le_bytes());
            for row in &m.rows {
                h.update(&(row.len() as u32).to_le_bytes());
                for &c in row {
                    h.update(&c.to_le_bytes());
                }
            }
        }
        h.update(&(self.s1_terms.len() as u32).to_le_bytes());
        for term in &self.s1_terms {
            h.update(&(term.len() as u32).to_le_bytes());
            for &mid in term {
                h.update(&(mid as u32).to_le_bytes());
            }
        }

        h.update(&(self.s2_log_rows as u32).to_le_bytes());
        h.update(&(self.s2_matrices.len() as u32).to_le_bytes());
        for m in &self.s2_matrices {
            h.update(&[m.access as u8]);
            h.update(&(m.rows.len() as u32).to_le_bytes());
            for row in &m.rows {
                h.update(&(row.len() as u32).to_le_bytes());
                for &(c, v) in row {
                    h.update(&c.to_le_bytes());
                    h.update(&v.0[0].to_le_bytes());
                    h.update(&v.0[1].to_le_bytes());
                }
            }
        }
        h.update(&(self.s2_terms.len() as u32).to_le_bytes());
        for term in &self.s2_terms {
            h.update(&term.coeff.0[0].to_le_bytes());
            h.update(&term.coeff.0[1].to_le_bytes());
            h.update(&(term.matrices.len() as u32).to_le_bytes());
            for &mid in &term.matrices {
                h.update(&(mid as u32).to_le_bytes());
            }
        }

        h.update(&(self.in_log_beats as u32).to_le_bytes());
        for (&v, &w) in self.in_beat_valid.iter().zip(&self.in_beat_word_cols) {
            h.update(&[v]);
            h.update(&(w.map(|x| x as u32).unwrap_or(u32::MAX)).to_le_bytes());
        }

        h.update(&(self.out_log_beats as u32).to_le_bytes());
        for (&v, &w) in self.out_beat_valid.iter().zip(&self.out_beat_word_cols) {
            h.update(&[v]);
            h.update(&(w.map(|x| x as u32).unwrap_or(u32::MAX)).to_le_bytes());
        }
        h.finalize()
    }
}

/// Exact byte-for-byte mirror of `magnetar_fast::ccs::CcsPluginRegistry::digest_for_specs`.
pub fn ccs_registry_digest(mask: u16, specs: &[GuestDualCcsSpec]) -> [u8; 32] {
    if mask == 0 || specs.is_empty() {
        return [0u8; 32];
    }
    let mut h = GuestSha256::new();
    h.update(b"magnetar-ccs-registry-v1");
    h.update(&mask.to_le_bytes());
    for spec in specs {
        let slot = spec.tag.saturating_sub(TAG_CUSTOM_CCS_BASE) as u8;
        h.update(&[slot]);
        h.update(&spec.spec_digest());
    }
    h.finalize()
}

/// Exact mirror of `magnetar_fast::ccs::ccs_relation_zk_budget`.
pub fn ccs_relation_zk_budget(spec: &GuestDualCcsSpec, log_rows: usize) -> (usize, usize) {
    let d1 = spec.s1_degree();
    let d2 = spec.s2_degree();
    let d_max = d1.max(d2);
    let mut rand = 0usize;
    let mut prods = 0usize;
    if spec.has_s1() && spec.s1_log_rows > 0 {
        rand += spec.s1_log_rows * (d1 + 2);
    }
    if spec.has_s2() && spec.s2_log_rows > 0 {
        rand += spec.s2_log_rows * (d2 + 2);
    }
    rand += log_rows * (d_max + 2);
    rand += spec.s1_matrices.len() + spec.s2_matrices.len();
    for t in &spec.s1_terms {
        prods += t.len().saturating_sub(1);
    }
    for t in &spec.s2_terms {
        prods += t.matrices.len().saturating_sub(1);
    }
    rand += spec.row_log_bits * 3 + 1;
    if spec.has_next() {
        rand += log_rows * 3 + 1 + spec.row_log_bits * 3 + 1;
    }
    (rand + 32, prods + 4)
}

/// Exact mirror of `magnetar_fast::ccs::ccs_coproc_zk_budget`.
pub fn ccs_coproc_zk_budget(spec: &GuestDualCcsSpec, log_rows: usize) -> (usize, usize) {
    let (mut rand, mut prods) = ccs_relation_zk_budget(spec, log_rows);
    let gp_cost = |l: usize| -> (usize, usize) { (2 * l * l + 4 * l + 24, l + 4) };
    let (r_in, p_in) = gp_cost(log_rows + spec.in_log_beats);
    let (r_out, p_out) = gp_cost(log_rows + spec.out_log_beats);
    rand += r_in + r_out + 4 * log_rows + 192;
    prods += p_in + p_out + 8;
    (rand, prods)
}

// ============================================================================
// Wire Decoders
// ============================================================================

pub(crate) fn read_dual_ccs_spec(r: &mut WireReader<'_>) -> GuestDualCcsSpec {
    let name_len = r.read_usize();
    let mut name_bytes = Vec::with_capacity(name_len);
    for _ in 0..name_len {
        name_bytes.push(r.read_u8());
    }
    let name = String::from_utf8(name_bytes).unwrap_or_default();
    let tag = r.read_u64();
    let row_log_bits = r.read_usize();
    let bus_col_log_bits = r.read_usize();
    let log_rows_per_call = r.read_usize();

    let s1_log_rows = r.read_usize();
    let n_s1_mats = r.read_usize();
    let mut s1_matrices = Vec::with_capacity(n_s1_mats);
    for _ in 0..n_s1_mats {
        let access = match r.read_u8() {
            0 => GuestCcsRowAccess::Current,
            1 => GuestCcsRowAccess::Next,
            _ => {
                r.set_err("invalid s1 CcsRowAccess");
                GuestCcsRowAccess::Current
            }
        };
        let n_rows = r.read_usize();
        let mut rows = Vec::with_capacity(n_rows);
        for _ in 0..n_rows {
            let n_cols = r.read_usize();
            let mut cols = Vec::with_capacity(n_cols);
            for _ in 0..n_cols {
                cols.push(r.read_u32());
            }
            rows.push(cols);
        }
        s1_matrices.push(GuestCcsF2Matrix { access, rows });
    }
    let n_s1_terms = r.read_usize();
    let mut s1_terms = Vec::with_capacity(n_s1_terms);
    for _ in 0..n_s1_terms {
        let n_m = r.read_usize();
        let mut ms = Vec::with_capacity(n_m);
        for _ in 0..n_m {
            ms.push(r.read_usize());
        }
        s1_terms.push(ms);
    }

    let s2_log_rows = r.read_usize();
    let n_s2_mats = r.read_usize();
    let mut s2_matrices = Vec::with_capacity(n_s2_mats);
    for _ in 0..n_s2_mats {
        let access = match r.read_u8() {
            0 => GuestCcsRowAccess::Current,
            1 => GuestCcsRowAccess::Next,
            _ => {
                r.set_err("invalid s2 CcsRowAccess");
                GuestCcsRowAccess::Current
            }
        };
        let n_rows = r.read_usize();
        let mut rows = Vec::with_capacity(n_rows);
        for _ in 0..n_rows {
            let n_cols = r.read_usize();
            let mut cols = Vec::with_capacity(n_cols);
            for _ in 0..n_cols {
                let c = r.read_u32();
                let v = r.read_gf128();
                cols.push((c, v));
            }
            rows.push(cols);
        }
        s2_matrices.push(GuestCcsGf128Matrix { access, rows });
    }
    let n_s2_terms = r.read_usize();
    let mut s2_terms = Vec::with_capacity(n_s2_terms);
    for _ in 0..n_s2_terms {
        let coeff = r.read_gf128();
        let n_m = r.read_usize();
        let mut matrices = Vec::with_capacity(n_m);
        for _ in 0..n_m {
            matrices.push(r.read_usize());
        }
        s2_terms.push(GuestCcsMultisetTerm { coeff, matrices });
    }

    let in_log_beats = r.read_usize();
    let in_len = r.read_usize();
    let mut in_beat_valid = Vec::with_capacity(in_len);
    for _ in 0..in_len {
        in_beat_valid.push(r.read_u8());
    }
    let in_w_len = r.read_usize();
    let mut in_beat_word_cols = Vec::with_capacity(in_w_len);
    for _ in 0..in_w_len {
        if r.read_bool() {
            in_beat_word_cols.push(Some(r.read_usize()));
        } else {
            in_beat_word_cols.push(None);
        }
    }

    let out_log_beats = r.read_usize();
    let out_len = r.read_usize();
    let mut out_beat_valid = Vec::with_capacity(out_len);
    for _ in 0..out_len {
        out_beat_valid.push(r.read_u8());
    }
    let out_w_len = r.read_usize();
    let mut out_beat_word_cols = Vec::with_capacity(out_w_len);
    for _ in 0..out_w_len {
        if r.read_bool() {
            out_beat_word_cols.push(Some(r.read_usize()));
        } else {
            out_beat_word_cols.push(None);
        }
    }

    GuestDualCcsSpec {
        name,
        tag,
        row_log_bits,
        bus_col_log_bits,
        log_rows_per_call,
        s1_log_rows,
        s1_matrices,
        s1_terms,
        s2_log_rows,
        s2_matrices,
        s2_terms,
        in_log_beats,
        in_beat_valid,
        in_beat_word_cols,
        out_log_beats,
        out_beat_valid,
        out_beat_word_cols,
    }
}

pub(crate) fn read_ccs_coproc_proof(r: &mut WireReader<'_>) -> GuestCcsCoprocProof {
    let log_rows = r.read_usize();
    let s1_row_proof = if r.read_bool() {
        Some(read_sumcheck(r))
    } else {
        None
    };
    let s2_row_proof = if r.read_bool() {
        Some(read_sumcheck(r))
    } else {
        None
    };
    let inst_proof = read_sumcheck(r);
    let s1_matrix_evals = r.read_gf128_vec();
    let s2_matrix_evals = r.read_gf128_vec();
    let cur_col_proof = read_sumcheck(r);
    let cur_w_eval = r.read_gf128();
    let next_shift_proof = if r.read_bool() {
        Some(GuestCcsNextShiftProof {
            inc_sc: read_sumcheck(r),
            next_comb_eval: r.read_gf128(),
            next_col_proof: read_sumcheck(r),
            next_w_eval: r.read_gf128(),
        })
    } else {
        None
    };
    let in_bus = GuestCoprocBusHalfProof {
        gp_proof: read_grand_product(r),
        leaf_proof: read_bus_leaf(r),
        bus_col_proof: read_sumcheck(r),
        bus_col_eval: r.read_gf128(),
    };
    let out_bus = GuestCoprocBusHalfProof {
        gp_proof: read_grand_product(r),
        leaf_proof: read_bus_leaf(r),
        bus_col_proof: read_sumcheck(r),
        bus_col_eval: r.read_gf128(),
    };
    GuestCcsCoprocProof {
        ccs_proof: GuestCcsRelationProof {
            log_rows,
            s1_row_proof,
            s2_row_proof,
            inst_proof,
            s1_matrix_evals,
            s2_matrix_evals,
            cur_col_proof,
            cur_w_eval,
            next_shift_proof,
        },
        in_bus,
        out_bus,
    }
}

// ============================================================================
// Verification Math Helpers
// ============================================================================

#[inline]
fn eval_virtual_cols(r_inst: &[GuestGf128], block_bits: usize) -> [GuestGf128; CCS_NUM_VIRT_COLS] {
    let bb = block_bits.min(r_inst.len());
    let mut is_first = GuestGf128::ONE;
    let mut is_last = GuestGf128::ONE;
    for &ri in &r_inst[..bb] {
        is_first = is_first * (GuestGf128::ONE + ri);
        is_last = is_last * ri;
    }
    let is_trans = GuestGf128::ONE + is_last;
    [GuestGf128::ONE, is_first, is_last, is_trans]
}

fn eval_ccs_poly_plain(terms: &[(GuestGf128, &[usize])], vals: &[GuestGf128]) -> GuestGf128 {
    let mut acc = GuestGf128::ZERO;
    for &(coeff, mats) in terms {
        let mut prod = coeff;
        for &m in mats {
            prod = prod * vals[m];
        }
        acc = acc + prod;
    }
    acc
}

fn combine_ccs_col_weights(
    spec: &GuestDualCcsSpec,
    r_row1: &[GuestGf128],
    alpha1: &[GuestGf128],
    r_row2: &[GuestGf128],
    alpha2: &[GuestGf128],
) -> (Vec<GuestGf128>, Vec<GuestGf128>) {
    let total_cols = spec.row_bits() + CCS_NUM_VIRT_COLS;
    let mut m_cur = vec![GuestGf128::ZERO; total_cols];
    let mut m_next = if spec.has_next() {
        vec![GuestGf128::ZERO; total_cols]
    } else {
        Vec::new()
    };

    if spec.has_s1() {
        let eq1 = eq_table(r_row1);
        for (mid, mat) in spec.s1_matrices.iter().enumerate() {
            let a = alpha1[mid];
            if a.is_zero() {
                continue;
            }
            let target = match mat.access {
                GuestCcsRowAccess::Current => &mut m_cur,
                GuestCcsRowAccess::Next => &mut m_next,
            };
            for (r, row) in mat.rows.iter().enumerate() {
                let w = a * eq1[r];
                if w.is_zero() {
                    continue;
                }
                for &c in row {
                    target[c as usize] = target[c as usize] + w;
                }
            }
        }
    }

    if spec.has_s2() {
        let eq2 = eq_table(r_row2);
        for (mid, mat) in spec.s2_matrices.iter().enumerate() {
            let a = alpha2[mid];
            if a.is_zero() {
                continue;
            }
            let target = match mat.access {
                GuestCcsRowAccess::Current => &mut m_cur,
                GuestCcsRowAccess::Next => &mut m_next,
            };
            for (r, row) in mat.rows.iter().enumerate() {
                let w = a * eq2[r];
                if w.is_zero() {
                    continue;
                }
                for &(c, coeff) in row {
                    target[c as usize] = target[c as usize] + w * coeff;
                }
            }
        }
    }

    (m_cur, m_next)
}

fn build_ccs_half_bus_weights(
    tag: u64,
    log_beats: usize,
    beat_valid: &[u8],
    beat_word_cols: &[Option<usize>],
    bus_col_log_bits: usize,
    r_bus_bit: &[GuestGf128],
    r_beat: &[GuestGf128],
    beta_bus: &[GuestGf128; 4],
    gamma_bus: GuestGf128,
) -> (Vec<GuestGf128>, GuestGf128, GuestGf128) {
    let eq_b = eq_table(r_beat);
    let eq_bus = eq_table(r_bus_bit);
    let b_len = 1usize << log_beats;
    let mut bv = GuestGf128::ZERO;
    let mut beat_idx_mix = GuestGf128::ZERO;
    for b in 0..b_len {
        if beat_valid[b] != 0 {
            bv = bv + eq_b[b];
            if b != 0 {
                beat_idx_mix = beat_idx_mix + eq_b[b].mul_u64(b as u64);
            }
        }
    }
    let mut w = vec![GuestGf128::ZERO; 1usize << bus_col_log_bits];
    let cid_scale = bv * beta_bus[2];
    for (k, &eb) in eq_bus.iter().enumerate() {
        w[W_COPROC_CID * 64 + k] = w[W_COPROC_CID * 64 + k] + cid_scale * eb;
    }
    for b in 0..b_len {
        if let Some(word_idx) = beat_word_cols[b] {
            let scale = beta_bus[3] * eq_b[b];
            if !scale.is_zero() {
                let base = word_idx * 64;
                for (k, &eb) in eq_bus.iter().enumerate() {
                    w[base + k] = w[base + k] + scale * eb;
                }
            }
        }
    }
    let const_term = bv * (gamma_bus + beta_bus[0].mul_u64(tag)) + beta_bus[1] * beat_idx_mix;
    (w, const_term, bv)
}

// ============================================================================
// Non-ZK Guest Verifier
// ============================================================================

#[cfg(feature = "nonzk")]
pub(crate) fn verify_ccs_relations_guest(
    spec: &GuestDualCcsSpec,
    comp_id: usize,
    proof: &GuestCcsRelationProof,
    transcript: &mut GuestTranscript,
) -> Result<Vec<GuestBitClaim>, &'static str> {
    spec.validate()?;
    let log_rows = proof.log_rows;
    let w_bits = spec.row_bits();
    let block_bits = spec.effective_block_bits(log_rows);
    let has_s1 = spec.has_s1();
    let has_s2 = spec.has_s2();
    let d1 = spec.s1_degree();
    let d2 = spec.s2_degree();
    let d_max = d1.max(d2);
    let t1 = spec.s1_matrices.len();
    let t2 = spec.s2_matrices.len();

    if proof.s1_matrix_evals.len() != t1 || proof.s2_matrix_evals.len() != t2 {
        return Err("CCS matrix eval count mismatch");
    }

    let tau_r1 = if has_s1 {
        transcript.challenge_vec(spec.s1_log_rows)
    } else {
        Vec::new()
    };
    let tau_r2 = if has_s2 {
        transcript.challenge_vec(spec.s2_log_rows)
    } else {
        Vec::new()
    };
    let tau_inst = transcript.challenge_vec(log_rows);

    let s1_terms_ref: Vec<(GuestGf128, &[usize])> = spec
        .s1_terms
        .iter()
        .map(|m| (GuestGf128::ONE, m.as_slice()))
        .collect();
    let s2_terms_ref: Vec<(GuestGf128, &[usize])> = spec
        .s2_terms
        .iter()
        .map(|m| (m.coeff, m.matrices.as_slice()))
        .collect();

    let (r_row1, s1_claim) = if has_s1 && spec.s1_log_rows > 0 {
        let sc = proof.s1_row_proof.as_ref().ok_or("missing s1_row_proof")?;
        let (r, final_c) = verify_sumcheck(sc, GuestGf128::ZERO, spec.s1_log_rows, d1 + 1, transcript)
            .ok_or("s1 row sumcheck failed")?;
        let eq_inv = eq_eval(&tau_r1, &r)
            .inv()
            .ok_or("zero eq(tau_r1, r_row1)")?;
        (r, final_c * eq_inv)
    } else {
        if proof.s1_row_proof.is_some() {
            return Err("unexpected s1_row_proof");
        }
        (Vec::new(), GuestGf128::ZERO)
    };

    let (r_row2, s2_claim) = if has_s2 && spec.s2_log_rows > 0 {
        let sc = proof.s2_row_proof.as_ref().ok_or("missing s2_row_proof")?;
        let (r, final_c) = verify_sumcheck(sc, GuestGf128::ZERO, spec.s2_log_rows, d2 + 1, transcript)
            .ok_or("s2 row sumcheck failed")?;
        let eq_inv = eq_eval(&tau_r2, &r)
            .inv()
            .ok_or("zero eq(tau_r2, r_row2)")?;
        (r, final_c * eq_inv)
    } else {
        if proof.s2_row_proof.is_some() {
            return Err("unexpected s2_row_proof");
        }
        (Vec::new(), GuestGf128::ZERO)
    };

    let gamma = transcript.challenge_gf128();
    let init_c = s1_claim + gamma * s2_claim;
    let (r_inst, final_c) =
        verify_sumcheck(&proof.inst_proof, init_c, log_rows, d_max + 1, transcript)
            .ok_or("CCS instance sumcheck failed")?;
    if has_s1 {
        transcript.absorb_gf128_slice(b"ccs-s1-ev", &proof.s1_matrix_evals);
    }
    if has_s2 {
        transcript.absorb_gf128_slice(b"ccs-s2-ev", &proof.s2_matrix_evals);
    }
    let mut p = GuestGf128::ZERO;
    if has_s1 {
        p = p + eval_ccs_poly_plain(&s1_terms_ref, &proof.s1_matrix_evals);
    }
    if has_s2 {
        p = p + gamma * eval_ccs_poly_plain(&s2_terms_ref, &proof.s2_matrix_evals);
    }
    if final_c != eq_eval(&tau_inst, &r_inst) * p {
        return Err("CCS instance evaluation mismatch");
    }

    let alpha1 = if has_s1 {
        transcript.challenge_vec(t1)
    } else {
        Vec::new()
    };
    let alpha2 = if has_s2 {
        transcript.challenge_vec(t2)
    } else {
        Vec::new()
    };
    let (m_cur, m_next) = combine_ccs_col_weights(spec, &r_row1, &alpha1, &r_row2, &alpha2);

    let mut cur_comb_val = GuestGf128::ZERO;
    let mut next_comb_val = GuestGf128::ZERO;
    for (mid, mat) in spec.s1_matrices.iter().enumerate() {
        let a = alpha1[mid];
        match mat.access {
            GuestCcsRowAccess::Current => cur_comb_val = cur_comb_val + a * proof.s1_matrix_evals[mid],
            GuestCcsRowAccess::Next => next_comb_val = next_comb_val + a * proof.s1_matrix_evals[mid],
        }
    }
    for (mid, mat) in spec.s2_matrices.iter().enumerate() {
        let a = alpha2[mid];
        match mat.access {
            GuestCcsRowAccess::Current => cur_comb_val = cur_comb_val + a * proof.s2_matrix_evals[mid],
            GuestCcsRowAccess::Next => next_comb_val = next_comb_val + a * proof.s2_matrix_evals[mid],
        }
    }

    let virt_cur = eval_virtual_cols(&r_inst, block_bits);
    let mut virt_cur_scalar = GuestGf128::ZERO;
    for v in 0..CCS_NUM_VIRT_COLS {
        virt_cur_scalar = virt_cur_scalar + m_cur[w_bits + v] * virt_cur[v];
    }
    let mut m_cur_bits = m_cur[..w_bits].to_vec();
    let (r_col_cur, col_final_c) = verify_sumcheck(
        &proof.cur_col_proof,
        cur_comb_val + virt_cur_scalar,
        spec.row_log_bits,
        2,
        transcript,
    )
    .ok_or("current column sumcheck failed")?;
    for &ri in &r_col_cur {
        fold_lsb_in_place(&mut m_cur_bits, ri);
    }
    transcript.absorb_gf128(b"ccs-cur-w", proof.cur_w_eval);
    if col_final_c != m_cur_bits[0] * proof.cur_w_eval {
        return Err("current column eval mismatch");
    }
    let mut pt_cur = r_col_cur;
    pt_cur.extend_from_slice(&r_inst);
    let mut claims = vec![GuestBitClaim {
        comp_id,
        point: pt_cur,
        value: proof.cur_w_eval,
    }];

    if spec.has_next() {
        let nsp = proof
            .next_shift_proof
            .as_ref()
            .ok_or("missing next_shift_proof")?;
        let (r_next, inc_final_c) =
            verify_sumcheck(&nsp.inc_sc, next_comb_val, log_rows, 2, transcript)
                .ok_or("next shift sumcheck failed")?;
        transcript.absorb_gf128(b"ccs-nxt-comb", nsp.next_comb_eval);
        if inc_final_c != inc_eval(&r_inst, &r_next) * nsp.next_comb_eval {
            return Err("next shift eval mismatch");
        }
        let virt_next = eval_virtual_cols(&r_next, block_bits);
        let mut virt_next_scalar = GuestGf128::ZERO;
        for v in 0..CCS_NUM_VIRT_COLS {
            virt_next_scalar = virt_next_scalar + m_next[w_bits + v] * virt_next[v];
        }
        let mut m_next_bits = m_next[..w_bits].to_vec();
        let (r_col_next, col_final_c) = verify_sumcheck(
            &nsp.next_col_proof,
            nsp.next_comb_eval + virt_next_scalar,
            spec.row_log_bits,
            2,
            transcript,
        )
        .ok_or("next column sumcheck failed")?;
        for &ri in &r_col_next {
            fold_lsb_in_place(&mut m_next_bits, ri);
        }
        transcript.absorb_gf128(b"ccs-nxt-w", nsp.next_w_eval);
        if col_final_c != m_next_bits[0] * nsp.next_w_eval {
            return Err("next column eval mismatch");
        }
        let mut pt_next = r_col_next;
        pt_next.extend_from_slice(&r_next);
        claims.push(GuestBitClaim {
            comp_id,
            point: pt_next,
            value: nsp.next_w_eval,
        });
    } else if proof.next_shift_proof.is_some() {
        return Err("unexpected next_shift_proof");
    }

    Ok(claims)
}

#[cfg(feature = "nonzk")]
#[allow(clippy::too_many_arguments)]
fn verify_ccs_half_bus_guest(
    spec: &GuestDualCcsSpec,
    comp_id: usize,
    log_rows: usize,
    log_beats: usize,
    beat_valid: &[u8],
    beat_word_cols: &[Option<usize>],
    en_bit: usize,
    r_bus_bit: &[GuestGf128],
    beta_bus: &[GuestGf128; 4],
    gamma_bus: GuestGf128,
    half: &GuestCoprocBusHalfProof,
    transcript: &mut GuestTranscript,
) -> Result<(GuestGf128, [GuestBitClaim; 2]), &'static str> {
    let (r_gp_leaf, v_gp_leaf) =
        verify_grand_product(log_beats + log_rows, &half.gp_proof, transcript)?;
    let r_leaf_prime = verify_bus_leaf(&r_gp_leaf, v_gp_leaf, &half.leaf_proof, transcript)?;
    let r_beat = &r_leaf_prime[..log_beats];
    let r_row = &r_leaf_prime[log_beats..];
    let (mut w_col_bus, const_term, bv) = build_ccs_half_bus_weights(
        spec.tag,
        log_beats,
        beat_valid,
        beat_word_cols,
        spec.bus_col_log_bits,
        r_bus_bit,
        r_beat,
        beta_bus,
        gamma_bus,
    );
    let bv_inv = bv.inv().ok_or("zero CCS beat_valid_mle")?;
    let en_row_eval = half.leaf_proof.en_eval * bv_inv;
    let (r_col_bus, bus_final_c) = verify_sumcheck(
        &half.bus_col_proof,
        half.leaf_proof.h_eval + const_term,
        spec.bus_col_log_bits,
        2,
        transcript,
    )
    .ok_or("CCS bus column sumcheck failed")?;
    for &r in &r_col_bus {
        fold_lsb_in_place(&mut w_col_bus, r);
    }
    transcript.absorb_gf128(b"ccs-bus-col", half.bus_col_eval);
    if bus_final_c != w_col_bus[0] * half.bus_col_eval {
        return Err("CCS bus column eval mismatch");
    }
    let mut pt_en = vec![GuestGf128::ZERO; spec.row_log_bits];
    if en_bit == BIT_COPROC_OUT_EN {
        pt_en[0] = GuestGf128::ONE;
    }
    pt_en.extend_from_slice(r_row);
    let mut pt_col = Vec::with_capacity(spec.row_log_bits + log_rows);
    pt_col.extend_from_slice(&r_col_bus);
    pt_col.resize(spec.row_log_bits, GuestGf128::ZERO);
    pt_col.extend_from_slice(r_row);
    Ok((
        half.gp_proof.root_prod,
        [
            GuestBitClaim {
                comp_id,
                point: pt_en,
                value: en_row_eval,
            },
            GuestBitClaim {
                comp_id,
                point: pt_col,
                value: half.bus_col_eval,
            },
        ],
    ))
}

#[cfg(feature = "nonzk")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_ccs_coproc_bus_guest(
    spec: &GuestDualCcsSpec,
    comp_id: usize,
    log_rows: usize,
    r_in_bit: &[GuestGf128],
    beta_in: &[GuestGf128; 4],
    gamma_in: GuestGf128,
    r_out_bit: &[GuestGf128],
    beta_out: &[GuestGf128; 4],
    gamma_out: GuestGf128,
    proof: &GuestCcsCoprocProof,
    transcript: &mut GuestTranscript,
) -> Result<(GuestGf128, GuestGf128, Vec<GuestBitClaim>), &'static str> {
    transcript.absorb_u64(b"ccs-coproc-tag", spec.tag);
    transcript.absorb_u64(b"ccs-coproc-log-rows", log_rows as u64);
    let mut claims = verify_ccs_relations_guest(spec, comp_id, &proof.ccs_proof, transcript)?;
    let out_en_bit = if spec.log_rows_per_call > 0 {
        BIT_COPROC_OUT_EN
    } else {
        BIT_COPROC_EN
    };
    let (in_root, in_claims) = verify_ccs_half_bus_guest(
        spec,
        comp_id,
        log_rows,
        spec.in_log_beats,
        &spec.in_beat_valid,
        &spec.in_beat_word_cols,
        BIT_COPROC_EN,
        r_in_bit,
        beta_in,
        gamma_in,
        &proof.in_bus,
        transcript,
    )?;
    let (out_root, out_claims) = verify_ccs_half_bus_guest(
        spec,
        comp_id,
        log_rows,
        spec.out_log_beats,
        &spec.out_beat_valid,
        &spec.out_beat_word_cols,
        out_en_bit,
        r_out_bit,
        beta_out,
        gamma_out,
        &proof.out_bus,
        transcript,
    )?;
    claims.extend_from_slice(&in_claims);
    claims.extend_from_slice(&out_claims);
    Ok((in_root, out_root, claims))
}

// ============================================================================
// 120-Bit HVZK Guest Verifier
// ============================================================================

#[cfg(feature = "zk")]
fn verify_ccs_poly_zk_guest(
    terms: &[(GuestGf128, &[usize])],
    v_lins: &[ZkLin],
    zk: &mut GuestZkVerifierCtx<'_>,
    transcript: &mut GuestTranscript,
) -> Result<ZkLin, &'static str> {
    let mut pairs = Vec::with_capacity(terms.len());
    for &(coeff, mats) in terms {
        if coeff.is_zero() || mats.is_empty() {
            continue;
        }
        let mut cur = v_lins[mats[0]];
        for &mid in &mats[1..] {
            cur = zk.verify_product(cur, v_lins[mid], transcript)?;
        }
        pairs.push((cur, coeff));
    }
    Ok(zk.lin_comb(GuestGf128::ZERO, &pairs))
}

#[cfg(feature = "zk")]
pub(crate) fn verify_ccs_relations_zk_guest(
    spec: &GuestDualCcsSpec,
    comp_id: usize,
    proof: &GuestCcsRelationProof,
    zk: &mut GuestZkVerifierCtx<'_>,
    mosaic_claims: &mut ZkMosaicClaims,
    transcript: &mut GuestTranscript,
) -> Result<(), &'static str> {
    spec.validate()?;
    let log_rows = proof.log_rows;
    let w_bits = spec.row_bits();
    let block_bits = spec.effective_block_bits(log_rows);
    let has_s1 = spec.has_s1();
    let has_s2 = spec.has_s2();
    let d1 = spec.s1_degree();
    let d2 = spec.s2_degree();
    let d_max = d1.max(d2);
    let t1 = spec.s1_matrices.len();
    let t2 = spec.s2_matrices.len();

    if proof.s1_matrix_evals.len() != t1 || proof.s2_matrix_evals.len() != t2 {
        return Err("CCS matrix eval count mismatch");
    }

    let tau_r1 = if has_s1 {
        transcript.challenge_vec(spec.s1_log_rows)
    } else {
        Vec::new()
    };
    let tau_r2 = if has_s2 {
        transcript.challenge_vec(spec.s2_log_rows)
    } else {
        Vec::new()
    };
    let tau_inst = transcript.challenge_vec(log_rows);

    let s1_terms_ref: Vec<(GuestGf128, &[usize])> = spec
        .s1_terms
        .iter()
        .map(|m| (GuestGf128::ONE, m.as_slice()))
        .collect();
    let s2_terms_ref: Vec<(GuestGf128, &[usize])> = spec
        .s2_terms
        .iter()
        .map(|m| (m.coeff, m.matrices.as_slice()))
        .collect();

    let mut r_row1 = Vec::new();
    let s1_lin = if has_s1 && spec.s1_log_rows > 0 {
        let sc = proof.s1_row_proof.as_ref().ok_or("missing s1_row_proof")?;
        let final_lin =
            zk.verify_sumcheck_into(sc, ZkLin::ZERO, spec.s1_log_rows, d1 + 1, &mut r_row1, transcript)?;
        let eq_inv = eq_eval(&tau_r1, &r_row1)
            .inv()
            .ok_or("zero eq(tau_r1, r_row1)")?;
        Some(zk.lin_scale(final_lin, eq_inv))
    } else {
        if proof.s1_row_proof.is_some() {
            return Err("unexpected s1_row_proof");
        }
        None
    };

    let mut r_row2 = Vec::new();
    let s2_lin = if has_s2 && spec.s2_log_rows > 0 {
        let sc = proof.s2_row_proof.as_ref().ok_or("missing s2_row_proof")?;
        let final_lin =
            zk.verify_sumcheck_into(sc, ZkLin::ZERO, spec.s2_log_rows, d2 + 1, &mut r_row2, transcript)?;
        let eq_inv = eq_eval(&tau_r2, &r_row2)
            .inv()
            .ok_or("zero eq(tau_r2, r_row2)")?;
        Some(zk.lin_scale(final_lin, eq_inv))
    } else {
        if proof.s2_row_proof.is_some() {
            return Err("unexpected s2_row_proof");
        }
        None
    };

    let gamma = transcript.challenge_gf128();
    let init_lin = match (s1_lin, s2_lin) {
        (Some(l1), Some(l2)) => zk.lin_comb(GuestGf128::ZERO, &[(l1, GuestGf128::ONE), (l2, gamma)]),
        (Some(l1), None) => l1,
        (None, Some(l2)) => zk.lin_scale(l2, gamma),
        (None, None) => ZkLin::ZERO,
    };
    let mut r_inst = Vec::new();
    let inst_final_lin = zk.verify_sumcheck_into(
        &proof.inst_proof,
        init_lin,
        log_rows,
        d_max + 1,
        &mut r_inst,
        transcript,
    )?;

    let mut z1 = vec![ZkLin::ZERO; t1];
    if has_s1 {
        zk.unblind_into(&mut z1, &proof.s1_matrix_evals, b"ccs-s1-ev", transcript)?;
    }
    let mut z2 = vec![ZkLin::ZERO; t2];
    if has_s2 {
        zk.unblind_into(&mut z2, &proof.s2_matrix_evals, b"ccs-s2-ev", transcript)?;
    }
    let mut p_pairs = Vec::with_capacity(2);
    if has_s1 {
        let p1 = verify_ccs_poly_zk_guest(&s1_terms_ref, &z1, zk, transcript)?;
        p_pairs.push((p1, GuestGf128::ONE));
    }
    if has_s2 {
        let p2 = verify_ccs_poly_zk_guest(&s2_terms_ref, &z2, zk, transcript)?;
        p_pairs.push((p2, gamma));
    }
    let p_lin = zk.lin_comb(GuestGf128::ZERO, &p_pairs);
    let eq_inst_final = eq_eval(&tau_inst, &r_inst);
    zk.assert_eq_scaled(inst_final_lin, p_lin, eq_inst_final);

    let alpha1 = if has_s1 {
        transcript.challenge_vec(t1)
    } else {
        Vec::new()
    };
    let alpha2 = if has_s2 {
        transcript.challenge_vec(t2)
    } else {
        Vec::new()
    };
    let (m_cur, m_next) = combine_ccs_col_weights(spec, &r_row1, &alpha1, &r_row2, &alpha2);

    let mut cur_pairs = Vec::new();
    let mut next_pairs = Vec::new();
    for (mid, mat) in spec.s1_matrices.iter().enumerate() {
        match mat.access {
            GuestCcsRowAccess::Current => cur_pairs.push((z1[mid], alpha1[mid])),
            GuestCcsRowAccess::Next => next_pairs.push((z1[mid], alpha1[mid])),
        }
    }
    for (mid, mat) in spec.s2_matrices.iter().enumerate() {
        match mat.access {
            GuestCcsRowAccess::Current => cur_pairs.push((z2[mid], alpha2[mid])),
            GuestCcsRowAccess::Next => next_pairs.push((z2[mid], alpha2[mid])),
        }
    }

    let virt_cur = eval_virtual_cols(&r_inst, block_bits);
    let mut virt_cur_scalar = GuestGf128::ZERO;
    for v in 0..CCS_NUM_VIRT_COLS {
        virt_cur_scalar = virt_cur_scalar + m_cur[w_bits + v] * virt_cur[v];
    }
    let cur_init_lin = zk.lin_comb(virt_cur_scalar, &cur_pairs);
    let mut m_cur_bits = m_cur[..w_bits].to_vec();
    let mut r_col_cur = Vec::new();
    let col_final_lin = zk.verify_sumcheck_into(
        &proof.cur_col_proof,
        cur_init_lin,
        spec.row_log_bits,
        2,
        &mut r_col_cur,
        transcript,
    )?;
    for &ri in &r_col_cur {
        fold_lsb_in_place(&mut m_cur_bits, ri);
    }
    let w_lin = zk.unblind_wire(proof.cur_w_eval, b"ccs-cur-w", transcript)?;
    zk.assert_eq_scaled(col_final_lin, w_lin, m_cur_bits[0]);
    mosaic_claims.push_pair(comp_id, &r_col_cur, &r_inst, w_lin);

    if spec.has_next() {
        let nsp = proof
            .next_shift_proof
            .as_ref()
            .ok_or("missing next_shift_proof")?;
        let next_comb_lin = zk.lin_comb(GuestGf128::ZERO, &next_pairs);
        let mut r_next = Vec::new();
        let inc_final_lin =
            zk.verify_sumcheck_into(&nsp.inc_sc, next_comb_lin, log_rows, 2, &mut r_next, transcript)?;
        let next_lin = zk.unblind_wire(nsp.next_comb_eval, b"ccs-nxt-comb", transcript)?;
        zk.assert_eq_scaled(inc_final_lin, next_lin, inc_eval(&r_inst, &r_next));

        let virt_next = eval_virtual_cols(&r_next, block_bits);
        let mut virt_next_scalar = GuestGf128::ZERO;
        for v in 0..CCS_NUM_VIRT_COLS {
            virt_next_scalar = virt_next_scalar + m_next[w_bits + v] * virt_next[v];
        }
        let next_col_init = next_lin.add_pub(virt_next_scalar);
        let mut m_next_bits = m_next[..w_bits].to_vec();
        let mut r_col_next = Vec::new();
        let next_col_final = zk.verify_sumcheck_into(
            &nsp.next_col_proof,
            next_col_init,
            spec.row_log_bits,
            2,
            &mut r_col_next,
            transcript,
        )?;
        for &ri in &r_col_next {
            fold_lsb_in_place(&mut m_next_bits, ri);
        }
        let next_w_lin = zk.unblind_wire(nsp.next_w_eval, b"ccs-nxt-w", transcript)?;
        zk.assert_eq_scaled(next_col_final, next_w_lin, m_next_bits[0]);
        mosaic_claims.push_pair(comp_id, &r_col_next, &r_next, next_w_lin);
    } else if proof.next_shift_proof.is_some() {
        return Err("unexpected next_shift_proof");
    }

    Ok(())
}

#[cfg(feature = "zk")]
#[allow(clippy::too_many_arguments)]
fn verify_ccs_half_bus_zk_guest(
    spec: &GuestDualCcsSpec,
    comp_id: usize,
    log_rows: usize,
    log_beats: usize,
    beat_valid: &[u8],
    beat_word_cols: &[Option<usize>],
    en_bit: usize,
    r_bus_bit: &[GuestGf128],
    beta_bus: &[GuestGf128; 4],
    gamma_bus: GuestGf128,
    half: &GuestCoprocBusHalfProof,
    zk: &mut GuestZkVerifierCtx<'_>,
    mosaic_claims: &mut ZkMosaicClaims,
    transcript: &mut GuestTranscript,
) -> Result<ZkLin, &'static str> {
    let total_gp_bits = log_beats + log_rows;
    let mut r_gp_leaf = vec![GuestGf128::ZERO; total_gp_bits];
    let (v_gp_leaf_lin, gp_root_lin) = verify_grand_product_zk(
        total_gp_bits,
        &half.gp_proof,
        zk,
        &mut r_gp_leaf,
        transcript,
    )?;
    let mut r_leaf_prime = vec![GuestGf128::ZERO; total_gp_bits];
    let (en_lin, h_lin) = verify_bus_leaf_zk(
        &r_gp_leaf,
        v_gp_leaf_lin,
        &half.leaf_proof,
        zk,
        &mut r_leaf_prime,
        transcript,
    )?;
    let r_beat = &r_leaf_prime[..log_beats];
    let r_row = &r_leaf_prime[log_beats..];
    let (mut w_col_bus, const_term, bv) = build_ccs_half_bus_weights(
        spec.tag,
        log_beats,
        beat_valid,
        beat_word_cols,
        spec.bus_col_log_bits,
        r_bus_bit,
        r_beat,
        beta_bus,
        gamma_bus,
    );
    let bv_inv = bv.inv().ok_or("zero CCS beat_valid_mle")?;
    let en_row_lin = zk.lin_scale(en_lin, bv_inv);
    let bus_lin = h_lin.add_pub(const_term);
    let mut r_col_bus = Vec::new();
    let bus_final_lin = zk.verify_sumcheck_into(
        &half.bus_col_proof,
        bus_lin,
        spec.bus_col_log_bits,
        2,
        &mut r_col_bus,
        transcript,
    )?;
    for &r in &r_col_bus {
        fold_lsb_in_place(&mut w_col_bus, r);
    }
    let bus_col_lin = zk.unblind_wire(half.bus_col_eval, b"ccs-bus-col", transcript)?;
    zk.assert_eq_scaled(bus_final_lin, bus_col_lin, w_col_bus[0]);

    let mut pt_en = vec![GuestGf128::ZERO; spec.row_log_bits];
    if en_bit == BIT_COPROC_OUT_EN {
        pt_en[0] = GuestGf128::ONE;
    }
    mosaic_claims.push_pair(comp_id, &pt_en, r_row, en_row_lin);

    let mut pt_col = Vec::with_capacity(spec.row_log_bits);
    pt_col.extend_from_slice(&r_col_bus);
    pt_col.resize(spec.row_log_bits, GuestGf128::ZERO);
    mosaic_claims.push_pair(comp_id, &pt_col, r_row, bus_col_lin);

    Ok(gp_root_lin)
}

#[cfg(feature = "zk")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_ccs_coproc_bus_zk_guest(
    spec: &GuestDualCcsSpec,
    comp_id: usize,
    log_rows: usize,
    r_in_bit: &[GuestGf128],
    beta_in: &[GuestGf128; 4],
    gamma_in: GuestGf128,
    r_out_bit: &[GuestGf128],
    beta_out: &[GuestGf128; 4],
    gamma_out: GuestGf128,
    proof: &GuestCcsCoprocProof,
    zk: &mut GuestZkVerifierCtx<'_>,
    mosaic_claims: &mut ZkMosaicClaims,
    transcript: &mut GuestTranscript,
) -> Result<(ZkLin, ZkLin), &'static str> {
    transcript.absorb_u64(b"ccs-coproc-tag", spec.tag);
    transcript.absorb_u64(b"ccs-coproc-log-rows", log_rows as u64);
    verify_ccs_relations_zk_guest(spec, comp_id, &proof.ccs_proof, zk, mosaic_claims, transcript)?;
    let out_en_bit = if spec.log_rows_per_call > 0 {
        BIT_COPROC_OUT_EN
    } else {
        BIT_COPROC_EN
    };
    let in_root = verify_ccs_half_bus_zk_guest(
        spec,
        comp_id,
        log_rows,
        spec.in_log_beats,
        &spec.in_beat_valid,
        &spec.in_beat_word_cols,
        BIT_COPROC_EN,
        r_in_bit,
        beta_in,
        gamma_in,
        &proof.in_bus,
        zk,
        mosaic_claims,
        transcript,
    )?;
    let out_root = verify_ccs_half_bus_zk_guest(
        spec,
        comp_id,
        log_rows,
        spec.out_log_beats,
        &spec.out_beat_valid,
        &spec.out_beat_word_cols,
        out_en_bit,
        r_out_bit,
        beta_out,
        gamma_out,
        &proof.out_bus,
        zk,
        mosaic_claims,
        transcript,
    )?;
    Ok((in_root, out_root))
}
