//! Unified Structured Customizable Constraint Systems (CCS, Setty–Thaler–Wahby ePrint 2023/552)
//! over binary fields `GF(2)` and `GF(2^128)`.
//!
//! Unifies **R1CS**, **Plonkish** (arbitrary degree + `Current`/`Next` row rotations), and **AIR**
//! (boundary + transition constraints with zero-commitment virtual selectors) inside ONE schema
//! [`DualCcsSpec`], proved via Gruen `eq`-factored SuperSpartan-for-CCS sum-checks with optional
//! 120-bit statistical HVZK (`Char2MaskPoly` + Beaver blinded product trees) and ONE `MosaicPCS`
//! commitment.
//!
//! Supports two pluggable execution modes:
//! - **Mode A (RV64IMAC Hybrid Coprocessor Plugin)**: implement [`CcsCoprocessorPlugin`] and
//!   register in [`CcsPluginRegistry`] (slots `0..16`, `ecall 0x0200..=0x020F`, DMA tags `16..=31`).
//! - **Mode B (Zero-CPU Standalone Pure-CCS)**: prove/verify arbitrary `DualCcsSpec` instances
//!   directly via [`prove_ccs_standalone`] / [`prove_ccs_standalone_zk`] without RV64I CPU,
//!   register/RAM `BinaryTwist`, or `Bytecode Shout` overhead.

use std::sync::Arc;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

use crate::bus::{
    prove_bus_leaf_inner, prove_grand_product_inner, verify_bus_leaf_inner,
    verify_grand_product_inner, BusError, MAX_CUSTOM_CCS_SLOTS, TAG_CUSTOM_CCS_BASE,
};
use crate::field::{eq_eval, eq_table, fold_lsb_in_place, inc_eval, ByteBitLut, Gf128};
use crate::ligerito::LigeritoCommitment;
use crate::mosaic::{
    commit_mosaic, commit_mosaic_zk, open_mosaic, open_mosaic_zk_with_ctx, verify_mosaic,
    verify_mosaic_zk_with_ctx, BitClaim, MosaicError, MosaicLayout, MosaicProof,
    MosaicZkSharedProof, ZkBitClaim, ZkVerifyBitClaim,
};
use crate::precompile::{CoprocBusHalfProof, BIT_COPROC_EN, W_COPROC_CID, W_COPROC_CTRL};
use crate::rng::ZkRng;
use crate::rv64i::SparseRow;
#[cfg(feature = "cuda")]
use crate::sumcheck::gruen_deg3_round;
use crate::sumcheck::{interpolate_monomial, verify_sumcheck, RoundPoly, SumcheckProof};
use crate::transcript::Transcript;
use crate::zk_sumcheck::{
    prove_product2_rounds_opt, BlindedProductProof, ZkLinear, ZkProverCtx, ZkRoundMasker,
    ZkSmallVectorProof, ZkVal, ZkVerifierCtx,
};

/// Maximum supported CCS multiset product degree (`|S_i| <= 8`).
/// Covers R1CS (`d=2`), Plonkish (`d=3..5`), and zero-intermediate-column Frobenius S-boxes
/// up to `x^255` (`d=8`) over `GF(2^128)`.
pub const MAX_CCS_DEGREE: usize = 8;

/// Number of zero-commitment virtual boundary columns appended after witness columns `0..W`.
/// - `W + 0`: `COL_CONST_ONE` (`1` everywhere)
/// - `W + 1`: `COL_IS_FIRST` (`1` on `sub_row == 0` of each call block)
/// - `W + 2`: `COL_IS_LAST` (`1` on `sub_row == 2^b - 1` of each call block)
/// - `W + 3`: `COL_IS_TRANS` (`1` on `sub_row < 2^b - 1` of each call block)
pub const CCS_NUM_VIRT_COLS: usize = 4;

pub const VIRT_OFF_ONE: usize = 0;
pub const VIRT_OFF_IS_FIRST: usize = 1;
pub const VIRT_OFF_IS_LAST: usize = 2;
pub const VIRT_OFF_IS_TRANS: usize = 3;

/// Enable bit for `OUT` GKR bus rows when `log_rows_per_call > 0` (multi-row AIR block).
/// When `log_rows_per_call == 0`, both `IN` and `OUT` buses share `BIT_COPROC_EN` (`0`).
pub const BIT_COPROC_OUT_EN: usize = 1;

#[derive(Debug, Error)]
pub enum CcsError {
    #[error("invalid CCS specification: {0}")]
    InvalidSpec(&'static str),
    #[error("CCS witness check failed: {0}")]
    Unsatisfied(&'static str),
    #[error("CCS verification failed: {0}")]
    Verify(&'static str),
    #[error("CCS serialization error: {0}")]
    Serde(#[from] bincode::Error),
    #[error(transparent)]
    Mosaic(#[from] MosaicError),
    #[error(transparent)]
    Bus(#[from] BusError),
}

/// Structured row-access operator for a CCS matrix `M_j` (Setty–Thaler–Wahby ePrint 2023/552 §2).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum CcsRowAccess {
    /// Block-diagonal `I_T ⊗ L_j`: reads columns of the current row `k`.
    Current = 0,
    /// Shifted `S_T ⊗ L_j`: reads columns of the next row `k + 1` (and `0` at `k = T - 1`).
    Next = 1,
}

/// Sparse `F_2` matrix `M_j` for boolean/bit-sliced CCS constraints (`s1`).
/// Column indices lie in `0 .. W + 4` (`W = 1 << row_log_bits`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CcsF2Matrix {
    pub access: CcsRowAccess,
    pub rows: Vec<Vec<u32>>,
}

/// Sparse `GF(2^128)` matrix `M_j` for algebraic/packed/Frobenius CCS constraints (`s2`).
/// Column indices lie in `0 .. W + 4` (`W = 1 << row_log_bits`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CcsGf128Matrix {
    pub access: CcsRowAccess,
    pub rows: Vec<Vec<(u32, Gf128)>>,
}

/// One multiset product term `coeff * ∏_{j ∈ matrices} (M_j · z)` in a CCS polynomial.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CcsMultisetTerm {
    pub coeff: Gf128,
    pub matrices: Vec<usize>,
}

/// One Plonkish custom gate over `GF(2^128)` (arbitrary degree, optional `Current`/`Next` rotation).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlonkishGate {
    /// Selector linear combinations (e.g., `vec![(col, coeff)]`, empty means always-on `1`).
    pub selector_row_terms: Vec<(u32, Gf128)>,
    /// Product terms `coeff * ∏_k (L_k · z)` evaluated on the gate row.
    pub terms: Vec<(Gf128, Vec<(CcsRowAccess, Vec<(u32, Gf128)>)>)>,
}

/// Unified Structured Dual-CCS schema (`s1` over `GF(2)` + `s2` over `GF(2^128)`).
///
/// Unifies R1CS, Plonkish (`Current`/`Next` rotations), and AIR (boundary + transition constraints)
/// inside a single serializable specification.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DualCcsSpec {
    pub name: String,
    /// DMA bus tag (`16..=31` when registered as an RV64IMAC plugin; `0` in standalone mode).
    pub tag: u64,
    /// `log2(W)`: number of committed witness bits per row (`>= 7`, divisible by 1 -> `>= 128` bits).
    pub row_log_bits: usize,
    /// `log2` width of the prefix containing `[ctrl, cid, dma_words...]` for GKR bus binding.
    pub bus_col_log_bits: usize,
    /// `0` = 1 row per call (SIMD data-parallel); `b > 0` = `2^b` rows per call (AIR block).
    pub log_rows_per_call: usize,

    pub s1_log_rows: usize,
    pub s1_matrices: Vec<CcsF2Matrix>,
    pub s1_terms: Vec<Vec<usize>>,

    pub s2_log_rows: usize,
    pub s2_matrices: Vec<CcsGf128Matrix>,
    pub s2_terms: Vec<CcsMultisetTerm>,

    pub in_log_beats: usize,
    pub in_beat_valid: Vec<u8>,
    pub in_beat_word_cols: Vec<Option<usize>>,

    pub out_log_beats: usize,
    pub out_beat_valid: Vec<u8>,
    pub out_beat_word_cols: Vec<Option<usize>>,
}

impl DualCcsSpec {
    #[inline]
    pub fn row_bits(&self) -> usize {
        1usize << self.row_log_bits
    }

    #[inline]
    pub fn row_u64_words(&self) -> usize {
        self.row_bits() / 64
    }

    #[inline]
    pub fn rows_per_call(&self) -> usize {
        1usize << self.log_rows_per_call
    }

    #[inline]
    pub fn col_const_one(&self) -> usize {
        self.row_bits() + VIRT_OFF_ONE
    }

    #[inline]
    pub fn col_is_first(&self) -> usize {
        self.row_bits() + VIRT_OFF_IS_FIRST
    }

    #[inline]
    pub fn col_is_last(&self) -> usize {
        self.row_bits() + VIRT_OFF_IS_LAST
    }

    #[inline]
    pub fn col_is_trans(&self) -> usize {
        self.row_bits() + VIRT_OFF_IS_TRANS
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
        self.s1_matrices.iter().any(|m| m.access == CcsRowAccess::Next)
            || self.s2_matrices.iter().any(|m| m.access == CcsRowAccess::Next)
    }

    #[inline]
    pub fn s1_degree(&self) -> usize {
        self.s1_terms.iter().map(|t| t.len()).max().unwrap_or(0)
    }

    #[inline]
    pub fn s2_degree(&self) -> usize {
        self.s2_terms.iter().map(|t| t.matrices.len()).max().unwrap_or(0)
    }

    #[inline]
    pub fn num_in_words(&self) -> usize {
        self.in_beat_word_cols.iter().filter(|w| w.is_some()).count()
    }

    #[inline]
    pub fn num_out_words(&self) -> usize {
        self.out_beat_word_cols.iter().filter(|w| w.is_some()).count()
    }

    /// Validate structural invariants, column bounds, degree limits, and DMA beat consistency.
    pub fn validate(&self) -> Result<(), CcsError> {
        if self.row_log_bits < 7 || self.row_log_bits > 20 {
            return Err(CcsError::InvalidSpec("row_log_bits must be in 7..=20"));
        }
        if self.bus_col_log_bits > self.row_log_bits {
            return Err(CcsError::InvalidSpec("bus_col_log_bits > row_log_bits"));
        }
        if self.log_rows_per_call > 20 {
            return Err(CcsError::InvalidSpec("log_rows_per_call must be <= 20"));
        }
        let max_col = self.row_bits() + CCS_NUM_VIRT_COLS;
        if !self.has_s1() && !self.has_s2() {
            return Err(CcsError::InvalidSpec("DualCcsSpec must define s1 or s2 constraints"));
        }

        if self.has_s1() {
            let num_rows = 1usize << self.s1_log_rows;
            if self.s1_log_rows > 16 {
                return Err(CcsError::InvalidSpec("s1_log_rows must be <= 16"));
            }
            for m in &self.s1_matrices {
                if m.rows.len() > num_rows {
                    return Err(CcsError::InvalidSpec("s1 matrix exceeds 2^s1_log_rows"));
                }
                for row in &m.rows {
                    for &c in row {
                        if (c as usize) >= max_col {
                            return Err(CcsError::InvalidSpec("s1 column index out of bounds"));
                        }
                    }
                }
            }
            let d = self.s1_degree();
            if d == 0 || d > MAX_CCS_DEGREE {
                return Err(CcsError::InvalidSpec("s1 degree must be in 1..=MAX_CCS_DEGREE"));
            }
            for term in &self.s1_terms {
                if term.is_empty() || term.len() > MAX_CCS_DEGREE {
                    return Err(CcsError::InvalidSpec("s1 term arity invalid"));
                }
                for &mid in term {
                    if mid >= self.s1_matrices.len() {
                        return Err(CcsError::InvalidSpec("s1 term matrix index out of bounds"));
                    }
                }
            }
        }

        if self.has_s2() {
            let num_rows = 1usize << self.s2_log_rows;
            if self.s2_log_rows > 16 {
                return Err(CcsError::InvalidSpec("s2_log_rows must be <= 16"));
            }
            for m in &self.s2_matrices {
                if m.rows.len() > num_rows {
                    return Err(CcsError::InvalidSpec("s2 matrix exceeds 2^s2_log_rows"));
                }
                for row in &m.rows {
                    for &(c, _) in row {
                        if (c as usize) >= max_col {
                            return Err(CcsError::InvalidSpec("s2 column index out of bounds"));
                        }
                    }
                }
            }
            let d = self.s2_degree();
            if d == 0 || d > MAX_CCS_DEGREE {
                return Err(CcsError::InvalidSpec("s2 degree must be in 1..=MAX_CCS_DEGREE"));
            }
            for term in &self.s2_terms {
                if term.matrices.is_empty() || term.matrices.len() > MAX_CCS_DEGREE {
                    return Err(CcsError::InvalidSpec("s2 term arity invalid"));
                }
                for &mid in &term.matrices {
                    if mid >= self.s2_matrices.len() {
                        return Err(CcsError::InvalidSpec("s2 term matrix index out of bounds"));
                    }
                }
            }
        }

        let in_len = 1usize << self.in_log_beats;
        if self.in_beat_valid.len() != in_len || self.in_beat_word_cols.len() != in_len {
            return Err(CcsError::InvalidSpec("in_beat array length mismatch"));
        }
        let out_len = 1usize << self.out_log_beats;
        if self.out_beat_valid.len() != out_len || self.out_beat_word_cols.len() != out_len {
            return Err(CcsError::InvalidSpec("out_beat array length mismatch"));
        }
        let row_words = self.row_u64_words();
        if self.tag != 0 {
            if self.bus_col_log_bits < 7 {
                return Err(CcsError::InvalidSpec("bus_col_log_bits must be >= 7 for DMA mode"));
            }
            if self.num_in_words() > 66 {
                return Err(CcsError::InvalidSpec("num_in_words exceeds DMA buffer (66)"));
            }
            if self.num_out_words() > 32 {
                return Err(CcsError::InvalidSpec("num_out_words exceeds DMA buffer (32)"));
            }
        }
        for (valid, wopt) in self
            .in_beat_valid
            .iter()
            .zip(&self.in_beat_word_cols)
            .chain(self.out_beat_valid.iter().zip(&self.out_beat_word_cols))
        {
            if *valid > 1 {
                return Err(CcsError::InvalidSpec("beat_valid must be 0 or 1"));
            }
            if let Some(w) = *wopt {
                if w >= row_words {
                    return Err(CcsError::InvalidSpec("DMA beat word col out of bounds"));
                }
                if (w + 1) * 64 > (1usize << self.bus_col_log_bits) {
                    return Err(CcsError::InvalidSpec("DMA beat word exceeds bus_col_log_bits"));
                }
            } else if *valid != 0 {
                return Err(CcsError::InvalidSpec("valid DMA beat missing word column"));
            }
        }
        Ok(())
    }

    /// Canonical domain-separated SHA-256 digest binding the entire CCS schema.
    /// Matches `magnetar_verifier_guest::ccs::GuestCcsSpec::spec_digest` byte-for-byte.
    pub fn spec_digest(&self) -> [u8; 32] {
        struct BufSha256 {
            h: Sha256,
            buf: [u8; 4096],
            len: usize,
        }
        impl BufSha256 {
            #[inline]
            fn new() -> Self {
                Self {
                    h: Sha256::new(),
                    buf: [0u8; 4096],
                    len: 0,
                }
            }
            #[inline]
            fn update(&mut self, data: &[u8]) {
                if self.len + data.len() <= self.buf.len() {
                    self.buf[self.len..self.len + data.len()].copy_from_slice(data);
                    self.len += data.len();
                } else {
                    if self.len > 0 {
                        self.h.update(&self.buf[..self.len]);
                        self.len = 0;
                    }
                    if data.len() >= self.buf.len() {
                        self.h.update(data);
                    } else {
                        self.buf[..data.len()].copy_from_slice(data);
                        self.len = data.len();
                    }
                }
            }
            #[inline]
            fn finalize(mut self) -> [u8; 32] {
                if self.len > 0 {
                    self.h.update(&self.buf[..self.len]);
                }
                self.h.finalize().into()
            }
        }

        let mut h = BufSha256::new();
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
                for &(c, coeff) in row {
                    h.update(&c.to_le_bytes());
                    h.update(&coeff.0.to_le_bytes());
                }
            }
        }
        h.update(&(self.s2_terms.len() as u32).to_le_bytes());
        for term in &self.s2_terms {
            h.update(&term.coeff.0.to_le_bytes());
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

    /// Serialize this CCS specification to canonical binary bytes (`bincode`).
    pub fn to_bytes(&self) -> Result<Vec<u8>, CcsError> {
        Ok(bincode::serialize(self)?)
    }

    /// Deserialize and validate a `DualCcsSpec` from binary bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, CcsError> {
        let spec: Self = bincode::deserialize(bytes)?;
        spec.validate()?;
        Ok(spec)
    }

    /// Directly verify every `s1` and `s2` constraint row across all `2^log_rows` rows.
    pub fn check_witness(&self, flat_rows: &[u64], log_rows: usize) -> Result<(), CcsError> {
        self.validate()?;
        let t = 1usize << log_rows;
        let row_words = self.row_u64_words();
        if flat_rows.len() != t * row_words {
            return Err(CcsError::Unsatisfied("witness buffer size mismatch"));
        }
        let block_bits = self.effective_block_bits(log_rows);
        let block_mask = (1usize << block_bits) - 1;
        let w_bits = self.row_bits();

        let eval_f2_row = |row_idx: usize, cols: &[u32]| -> u8 {
            let w = &flat_rows[row_idx * row_words..(row_idx + 1) * row_words];
            let sub = row_idx & block_mask;
            let mut acc = 0u8;
            for &c in cols {
                let c = c as usize;
                let bit = if c < w_bits {
                    ((w[c >> 6] >> (c & 63)) & 1) as u8
                } else {
                    match c - w_bits {
                        VIRT_OFF_ONE => 1,
                        VIRT_OFF_IS_FIRST => (sub == 0) as u8,
                        VIRT_OFF_IS_LAST => (sub == block_mask) as u8,
                        VIRT_OFF_IS_TRANS => (sub != block_mask) as u8,
                        _ => 0,
                    }
                };
                acc ^= bit;
            }
            acc
        };

        let eval_gf_row = |row_idx: usize, terms: &[(u32, Gf128)]| -> Gf128 {
            let w = &flat_rows[row_idx * row_words..(row_idx + 1) * row_words];
            let sub = row_idx & block_mask;
            let mut acc = Gf128::ZERO;
            for &(c, coeff) in terms {
                let c = c as usize;
                let bit = if c < w_bits {
                    ((w[c >> 6] >> (c & 63)) & 1) as u8
                } else {
                    match c - w_bits {
                        VIRT_OFF_ONE => 1,
                        VIRT_OFF_IS_FIRST => (sub == 0) as u8,
                        VIRT_OFF_IS_LAST => (sub == block_mask) as u8,
                        VIRT_OFF_IS_TRANS => (sub != block_mask) as u8,
                        _ => 0,
                    }
                };
                if bit != 0 {
                    acc += coeff;
                }
            }
            acc
        };

        if self.has_s1() {
            let n_r = 1usize << self.s1_log_rows;
            for k in 0..t {
                for r in 0..n_r {
                    let mut sum = 0u8;
                    for term in &self.s1_terms {
                        let mut prod = 1u8;
                        for &mid in term {
                            let m = &self.s1_matrices[mid];
                            let v = match m.access {
                                CcsRowAccess::Current => m
                                    .rows
                                    .get(r)
                                    .map(|cols| eval_f2_row(k, cols))
                                    .unwrap_or(0),
                                CcsRowAccess::Next => {
                                    if k + 1 < t {
                                        m.rows
                                            .get(r)
                                            .map(|cols| eval_f2_row(k + 1, cols))
                                            .unwrap_or(0)
                                    } else {
                                        0
                                    }
                                }
                            };
                            prod &= v;
                            if prod == 0 {
                                break;
                            }
                        }
                        sum ^= prod;
                    }
                    if sum != 0 {
                        return Err(CcsError::Unsatisfied("s1 constraint violated"));
                    }
                }
            }
        }

        if self.has_s2() {
            let n_r = 1usize << self.s2_log_rows;
            for k in 0..t {
                for r in 0..n_r {
                    let mut sum = Gf128::ZERO;
                    for term in &self.s2_terms {
                        let mut prod = term.coeff;
                        for &mid in &term.matrices {
                            let m = &self.s2_matrices[mid];
                            let v = match m.access {
                                CcsRowAccess::Current => m
                                    .rows
                                    .get(r)
                                    .map(|ts| eval_gf_row(k, ts))
                                    .unwrap_or(Gf128::ZERO),
                                CcsRowAccess::Next => {
                                    if k + 1 < t {
                                        m.rows
                                            .get(r)
                                            .map(|ts| eval_gf_row(k + 1, ts))
                                            .unwrap_or(Gf128::ZERO)
                                    } else {
                                        Gf128::ZERO
                                    }
                                }
                            };
                            prod *= v;
                            if prod.is_zero() {
                                break;
                            }
                        }
                        sum += prod;
                    }
                    if !sum.is_zero() {
                        return Err(CcsError::Unsatisfied("s2 constraint violated"));
                    }
                }
            }
        }
        Ok(())
    }

    #[inline]
    pub fn effective_block_bits(&self, log_rows: usize) -> usize {
        if self.log_rows_per_call > 0 {
            self.log_rows_per_call.min(log_rows)
        } else {
            log_rows
        }
    }
}

/// Evaluate the 4 virtual columns `[1, is_first, is_last, is_trans]` at multilinear point `r_inst`.
#[inline]
pub fn eval_virtual_cols(r_inst: &[Gf128], block_bits: usize) -> [Gf128; CCS_NUM_VIRT_COLS] {
    let bb = block_bits.min(r_inst.len());
    let mut is_first = Gf128::ONE;
    let mut is_last = Gf128::ONE;
    for &ri in &r_inst[..bb] {
        is_first *= Gf128::ONE + ri;
        is_last *= ri;
    }
    let is_trans = Gf128::ONE + is_last;
    [Gf128::ONE, is_first, is_last, is_trans]
}

// ============================================================================
// Ergonomic `CcsBuilder` + R1CS / Plonkish / AIR Converters
// ============================================================================

/// Builder for constructing unified [`DualCcsSpec`] definitions covering R1CS, Plonkish, and AIR.
#[derive(Clone, Debug)]
pub struct CcsBuilder {
    spec: DualCcsSpec,
}

impl CcsBuilder {
    pub fn new(name: impl Into<String>, row_log_bits: usize) -> Self {
        Self {
            spec: DualCcsSpec {
                name: name.into(),
                tag: 0,
                row_log_bits,
                bus_col_log_bits: row_log_bits,
                log_rows_per_call: 0,
                s1_log_rows: 0,
                s1_matrices: Vec::new(),
                s1_terms: Vec::new(),
                s2_log_rows: 0,
                s2_matrices: Vec::new(),
                s2_terms: Vec::new(),
                in_log_beats: 0,
                in_beat_valid: vec![0],
                in_beat_word_cols: vec![None],
                out_log_beats: 0,
                out_beat_valid: vec![0],
                out_beat_word_cols: vec![None],
            },
        }
    }

    pub fn with_log_rows_per_call(mut self, log_rows_per_call: usize) -> Self {
        self.spec.log_rows_per_call = log_rows_per_call;
        self
    }

    pub fn with_dma_io(
        mut self,
        tag: u64,
        in_word_cols: &[usize],
        out_word_cols: &[usize],
    ) -> Self {
        let in_log = in_word_cols.len().max(1).next_power_of_two().trailing_zeros() as usize;
        let in_len = 1usize << in_log;
        let mut in_valid = vec![0u8; in_len];
        let mut in_cols = vec![None; in_len];
        for (i, &w) in in_word_cols.iter().enumerate() {
            in_valid[i] = 1;
            in_cols[i] = Some(w);
        }

        let out_log = out_word_cols.len().max(1).next_power_of_two().trailing_zeros() as usize;
        let out_len = 1usize << out_log;
        let mut out_valid = vec![0u8; out_len];
        let mut out_cols = vec![None; out_len];
        for (i, &w) in out_word_cols.iter().enumerate() {
            out_valid[i] = 1;
            out_cols[i] = Some(w);
        }

        let max_w = in_word_cols
            .iter()
            .chain(out_word_cols.iter())
            .copied()
            .max()
            .unwrap_or(1)
            .max(W_COPROC_CID);
        let needed_bits = (max_w + 1) * 64;
        let bus_log = needed_bits
            .next_power_of_two()
            .trailing_zeros()
            .max(7) as usize;

        self.spec.tag = tag;
        self.spec.bus_col_log_bits = bus_log.min(self.spec.row_log_bits);
        self.spec.in_log_beats = in_log;
        self.spec.in_beat_valid = in_valid;
        self.spec.in_beat_word_cols = in_cols;
        self.spec.out_log_beats = out_log;
        self.spec.out_beat_valid = out_valid;
        self.spec.out_beat_word_cols = out_cols;
        self
    }

    #[inline]
    pub fn col_const_one(&self) -> u32 {
        self.spec.col_const_one() as u32
    }

    #[inline]
    pub fn col_is_first(&self) -> u32 {
        self.spec.col_is_first() as u32
    }

    #[inline]
    pub fn col_is_last(&self) -> u32 {
        self.spec.col_is_last() as u32
    }

    #[inline]
    pub fn col_is_trans(&self) -> u32 {
        self.spec.col_is_trans() as u32
    }

    /// Pack 128 consecutive bits starting at `start_word * 64` as a `GF(2^128)` element `X`.
    pub fn pack_gf128_terms(start_word: usize) -> Vec<(u32, Gf128)> {
        let base = (start_word * 64) as u32;
        (0..128)
            .map(|b| (base + b as u32, Gf128(1u128 << b)))
            .collect()
    }

    /// **Zero-Cost Characteristic-2 Frobenius Power Linear Combination**:
    /// Because `x -> x^(2^k)` is strictly `F_2`-linear over `GF(2^128)`, this emits a single linear
    /// matrix row computing `X^(2^k)` directly from the 128 bits of `start_word` with **zero
    /// auxiliary witness columns**.
    pub fn pack_gf128_frobenius_terms(start_word: usize, frob_k: usize) -> Vec<(u32, Gf128)> {
        let base = (start_word * 64) as u32;
        (0..128)
            .map(|b| (base + b as u32, Gf128(1u128 << b).pow2k(frob_k)))
            .collect()
    }

    pub fn add_s1_matrix(&mut self, access: CcsRowAccess, rows: Vec<Vec<u32>>) -> usize {
        if !rows.is_empty() {
            let need = rows.len().next_power_of_two().trailing_zeros() as usize;
            if need > self.spec.s1_log_rows {
                self.spec.s1_log_rows = need;
            }
        }
        let id = self.spec.s1_matrices.len();
        self.spec.s1_matrices.push(CcsF2Matrix { access, rows });
        id
    }

    pub fn add_s1_term(&mut self, matrices: Vec<usize>) {
        self.spec.s1_terms.push(matrices);
    }

    pub fn add_s2_matrix(
        &mut self,
        access: CcsRowAccess,
        rows: Vec<Vec<(u32, Gf128)>>,
    ) -> usize {
        if !rows.is_empty() {
            let need = rows.len().next_power_of_two().trailing_zeros() as usize;
            if need > self.spec.s2_log_rows {
                self.spec.s2_log_rows = need;
            }
        }
        let id = self.spec.s2_matrices.len();
        self.spec.s2_matrices.push(CcsGf128Matrix { access, rows });
        id
    }

    pub fn add_s2_term(&mut self, coeff: Gf128, matrices: Vec<usize>) {
        self.spec.s2_terms.push(CcsMultisetTerm { coeff, matrices });
    }

    pub fn build(self) -> Result<DualCcsSpec, CcsError> {
        self.spec.validate()?;
        Ok(self.spec)
    }

    /// Lossless R1CS `(A z) ∘ (B z) + (C z) = 0` -> Structured CCS (`t = 3, q = 2, d = 2`).
    pub fn from_r1cs(
        name: impl Into<String>,
        row_log_bits: usize,
        s1_rows: &[SparseRow],
        s2_rows: &[SparseRow],
    ) -> Result<DualCcsSpec, CcsError> {
        let mut b = Self::new(name, row_log_bits);
        if !s1_rows.is_empty() {
            let ma = b.add_s1_matrix(
                CcsRowAccess::Current,
                s1_rows
                    .iter()
                    .map(|r| r.a.iter().map(|&(c, _)| c as u32).collect())
                    .collect(),
            );
            let mb = b.add_s1_matrix(
                CcsRowAccess::Current,
                s1_rows
                    .iter()
                    .map(|r| r.b.iter().map(|&(c, _)| c as u32).collect())
                    .collect(),
            );
            let mc = b.add_s1_matrix(
                CcsRowAccess::Current,
                s1_rows
                    .iter()
                    .map(|r| r.c.iter().map(|&(c, _)| c as u32).collect())
                    .collect(),
            );
            b.add_s1_term(vec![ma, mb]);
            b.add_s1_term(vec![mc]);
        }
        if !s2_rows.is_empty() {
            let ma = b.add_s2_matrix(
                CcsRowAccess::Current,
                s2_rows
                    .iter()
                    .map(|r| r.a.iter().map(|&(c, v)| (c as u32, v)).collect())
                    .collect(),
            );
            let mb = b.add_s2_matrix(
                CcsRowAccess::Current,
                s2_rows
                    .iter()
                    .map(|r| r.b.iter().map(|&(c, v)| (c as u32, v)).collect())
                    .collect(),
            );
            let mc = b.add_s2_matrix(
                CcsRowAccess::Current,
                s2_rows
                    .iter()
                    .map(|r| r.c.iter().map(|&(c, v)| (c as u32, v)).collect())
                    .collect(),
            );
            b.add_s2_term(Gf128::ONE, vec![ma, mb]);
            b.add_s2_term(Gf128::ONE, vec![mc]);
        }
        b.build()
    }

    /// Lossless Plonkish custom gates (arbitrary degree, `Current`/`Next` rotations) -> CCS.
    ///
    /// Groups product terms across gates by their exact row-access signature
    /// `Vec<CcsRowAccess>` so mixed `Current`/`Next` gates compile cleanly with zero degree blowup.
    pub fn from_plonkish(
        name: impl Into<String>,
        row_log_bits: usize,
        gates: &[PlonkishGate],
    ) -> Result<DualCcsSpec, CcsError> {
        let mut b = Self::new(name, row_log_bits);
        let c1 = b.col_const_one();
        let n_rows = gates.len();
        if n_rows == 0 {
            return Err(CcsError::InvalidSpec("plonkish gate list cannot be empty"));
        }
        // Collect all `(row, coeff, factors)` grouped by exact access signature.
        let mut sigs: Vec<Vec<CcsRowAccess>> = Vec::new();
        let mut buckets: Vec<Vec<(usize, Gf128, &[(CcsRowAccess, Vec<(u32, Gf128)>)])>> = Vec::new();
        for (r, g) in gates.iter().enumerate() {
            for (coeff, factors) in &g.terms {
                if coeff.is_zero() || factors.is_empty() {
                    continue;
                }
                let sig: Vec<CcsRowAccess> = factors.iter().map(|(a, _)| *a).collect();
                if let Some(pos) = sigs.iter().position(|s| s == &sig) {
                    buckets[pos].push((r, *coeff, factors.as_slice()));
                } else {
                    sigs.push(sig);
                    buckets.push(vec![(r, *coeff, factors.as_slice())]);
                }
            }
        }
        for (sig, items) in sigs.into_iter().zip(buckets.into_iter()) {
            let mut factor_mids = Vec::with_capacity(sig.len() + 1);
            // Put selector rows into a dedicated matrix; if a single gate contributes multiple terms
            // with the same signature, give each occurrence its own row slot? No, group non-overlapping
            // rows into a single pass, splitting into multiple CCS terms only on same-row collisions.
            let mut layers: Vec<Vec<(usize, Gf128, &[(CcsRowAccess, Vec<(u32, Gf128)>)])>> =
                Vec::new();
            for item in items {
                if let Some(layer) = layers
                    .iter_mut()
                    .find(|l| l.iter().all(|(rr, _, _)| *rr != item.0))
                {
                    layer.push(item);
                } else {
                    layers.push(vec![item]);
                }
            }
            for layer in layers {
                factor_mids.clear();
                let mut sel_rows = vec![Vec::new(); n_rows];
                for &(r, coeff, _) in &layer {
                    let g = &gates[r];
                    if g.selector_row_terms.is_empty() {
                        sel_rows[r] = vec![(c1, coeff)];
                    } else {
                        sel_rows[r] = g
                            .selector_row_terms
                            .iter()
                            .map(|&(c, v)| (c, v * coeff))
                            .collect();
                    }
                }
                factor_mids.push(b.add_s2_matrix(CcsRowAccess::Current, sel_rows));
                for (fi, &access) in sig.iter().enumerate() {
                    let mut rows = vec![Vec::new(); n_rows];
                    for &(r, _, factors) in &layer {
                        rows[r] = factors[fi].1.clone();
                    }
                    factor_mids.push(b.add_s2_matrix(access, rows));
                }
                b.add_s2_term(Gf128::ONE, factor_mids.clone());
            }
        }
        b.build()
    }

    /// Standard AIR (Setty–Thaler–Wahby ePrint 2023/552 §2.3) -> Unified Structured CCS.
    ///
    /// Automatically guards:
    /// - `init_terms` with zero-commitment virtual `COL_IS_FIRST` (`sub_row == 0`),
    /// - `trans_terms` with zero-commitment virtual `COL_IS_TRANS` (`sub_row < 2^b - 1`),
    /// - `final_terms` with zero-commitment virtual `COL_IS_LAST` (`sub_row == 2^b - 1`).
    pub fn from_air(
        name: impl Into<String>,
        row_log_bits: usize,
        log_rows_per_call: usize,
        init_constraints: &[Vec<(Gf128, Vec<(CcsRowAccess, Vec<(u32, Gf128)>)>)>],
        trans_constraints: &[Vec<(Gf128, Vec<(CcsRowAccess, Vec<(u32, Gf128)>)>)>],
        final_constraints: &[Vec<(Gf128, Vec<(CcsRowAccess, Vec<(u32, Gf128)>)>)>],
    ) -> Result<DualCcsSpec, CcsError> {
        let b = Self::new(name, row_log_bits).with_log_rows_per_call(log_rows_per_call);
        let is_first = b.col_is_first();
        let is_trans = b.col_is_trans();
        let is_last = b.col_is_last();

        let mut gates = Vec::new();
        for terms in init_constraints {
            gates.push(PlonkishGate {
                selector_row_terms: vec![(is_first, Gf128::ONE)],
                terms: terms.clone(),
            });
        }
        for terms in trans_constraints {
            gates.push(PlonkishGate {
                selector_row_terms: vec![(is_trans, Gf128::ONE)],
                terms: terms.clone(),
            });
        }
        for terms in final_constraints {
            gates.push(PlonkishGate {
                selector_row_terms: vec![(is_last, Gf128::ONE)],
                terms: terms.clone(),
            });
        }

        let mut built = Self::from_plonkish(b.spec.name, row_log_bits, &gates)?;
        built.log_rows_per_call = log_rows_per_call;
        built.validate()?;
        Ok(built)
    }
}

// ============================================================================
// Gruen Characteristic-2 Arbitrary-Degree `(d + 1)` Sum-Check Helpers
// ============================================================================

/// Construct a degree-`(d + 1)` compact [`RoundPoly`] from evaluations of the factor
/// polynomial `q(X)` (`deg(q) <= d`) where the true round polynomial is
/// `p(X) = eq_prefix * ((1 + tau_i) + X) * q(X)`.
///
/// Exploits the free zero `p(1 + tau_i) = 0` in characteristic 2 whenever `1 + tau_i`
/// is distinct from `{0, 1, 2, ..., d - 1}`.
pub(crate) fn gruen_extra_points(tau_i: Gf128, q_deg: usize) -> (bool, Vec<Gf128>) {
    if q_deg <= 1 {
        return (false, Vec::new());
    }
    let need_extra = q_deg - 1;
    let free_zero = Gf128::ONE + tau_i;
    let use_free_zero = free_zero != Gf128::ZERO && free_zero != Gf128::ONE;
    let need_eval = if use_free_zero {
        need_extra.saturating_sub(1)
    } else {
        need_extra
    };
    let mut pts = Vec::with_capacity(need_eval);
    let mut cand = 2u128;
    while pts.len() < need_eval {
        let pt = Gf128(cand);
        cand += 1;
        if pt == Gf128::ZERO || pt == Gf128::ONE || (use_free_zero && pt == free_zero) {
            continue;
        }
        pts.push(pt);
    }
    (use_free_zero, pts)
}

pub(crate) fn gruen_deg_d_round_from_evals(
    tau_i: Gf128,
    claim: Gf128,
    eq_prefix: Gf128,
    q_deg: usize,
    q0: Gf128,
    use_free_zero: bool,
    extra_pts: &[Gf128],
    extra_q_evals: &[Gf128],
    q_inf: Gf128,
) -> RoundPoly {
    let one_plus_tau = Gf128::ONE + tau_i;
    if q_deg == 0 {
        let p0 = eq_prefix * one_plus_tau * q_inf;
        return RoundPoly { coeffs: vec![p0] };
    }
    let p0 = eq_prefix * one_plus_tau * q0;
    let lead = eq_prefix * q_inf;
    if q_deg == 1 {
        return RoundPoly {
            coeffs: vec![p0, lead],
        };
    }

    let need_extra = q_deg - 1;
    let mut xs = Vec::with_capacity(need_extra);
    let mut ys = Vec::with_capacity(need_extra);
    if use_free_zero {
        xs.push(one_plus_tau);
        ys.push(Gf128::ZERO);
    }
    for (&pt, &qv) in extra_pts.iter().zip(extra_q_evals.iter()) {
        xs.push(pt);
        ys.push(eq_prefix * (one_plus_tau + pt) * qv);
    }

    let _ = interpolate_monomial;
    RoundPoly::from_claim_evals_and_inf(claim, p0, &xs, &ys, lead)
}

pub(crate) fn gruen_deg_d_round(
    tau_i: Gf128,
    claim: Gf128,
    eq_prefix: Gf128,
    q_deg: usize,
    eval_q: impl Fn(Gf128) -> Gf128,
    q_inf: Gf128,
) -> RoundPoly {
    if q_deg == 0 {
        let one_plus_tau = Gf128::ONE + tau_i;
        return RoundPoly {
            coeffs: vec![eq_prefix * one_plus_tau * q_inf],
        };
    }
    let q0 = eval_q(Gf128::ZERO);
    let (use_free_zero, extra_pts) = gruen_extra_points(tau_i, q_deg);
    let extra_vals: Vec<Gf128> = extra_pts.iter().map(|&pt| eval_q(pt)).collect();
    gruen_deg_d_round_from_evals(
        tau_i,
        claim,
        eq_prefix,
        q_deg,
        q0,
        use_free_zero,
        &extra_pts,
        &extra_vals,
        q_inf,
    )
}

/// Evaluate the multilinear factor product polynomial `P(x)` at `t` using pairs `(a, b)` for
/// variable `0`, where `eval_at_t(a, b, t) = a + t * (a + b)` and `leading(a, b) = a + b`.
#[inline(always)]
fn eval_lin_factor(a: Gf128, b: Gf128, t: Gf128) -> Gf128 {
    a + t * (a + b)
}

/// Evaluate a general CCS matrix-row polynomial `sum_term coeff * prod_{j in term} V_j(x)`
/// along one paired slice `(v_even, v_odd)` at point `t` (or leading coeff when `is_inf`).
#[inline]
fn eval_ccs_poly_at(
    terms: &[(Gf128, &[usize])],
    mat_vals: &[Gf128],
    mat_diffs: &[Gf128],
    t: Gf128,
    is_inf: bool,
    target_deg: usize,
) -> Gf128 {
    let mut acc = Gf128::ZERO;
    for &(coeff, mats) in terms {
        if is_inf {
            if mats.len() == target_deg {
                let mut prod = coeff;
                for &m in mats {
                    prod *= mat_diffs[m];
                }
                acc += prod;
            }
        } else {
            let mut prod = coeff;
            for &m in mats {
                prod *= mat_vals[m] + t * mat_diffs[m];
            }
            acc += prod;
        }
    }
    acc
}

/// Compute witness evaluation of an `F_2` row over `flat_rows[row_idx]`.
#[inline]
fn eval_f2_matrix_entry(
    row_cols: &[u32],
    w: &[u64],
    w_bits: usize,
    sub: usize,
    block_mask: usize,
) -> u8 {
    let mut acc = 0u8;
    for &c in row_cols {
        let c = c as usize;
        let bit = if c < w_bits {
            ((w[c >> 6] >> (c & 63)) & 1) as u8
        } else {
            match c - w_bits {
                VIRT_OFF_ONE => 1,
                VIRT_OFF_IS_FIRST => (sub == 0) as u8,
                VIRT_OFF_IS_LAST => (sub == block_mask) as u8,
                VIRT_OFF_IS_TRANS => (sub != block_mask) as u8,
                _ => 0,
            }
        };
        acc ^= bit;
    }
    acc
}

/// Compute witness evaluation of a `GF(2^128)` row over `flat_rows[row_idx]`.
#[inline]
fn eval_gf_matrix_entry(
    row_terms: &[(u32, Gf128)],
    w: &[u64],
    w_bits: usize,
    sub: usize,
    block_mask: usize,
) -> Gf128 {
    let mut acc = Gf128::ZERO;
    for &(c, coeff) in row_terms {
        let c = c as usize;
        let bit = if c < w_bits {
            ((w[c >> 6] >> (c & 63)) & 1) as u8
        } else {
            match c - w_bits {
                VIRT_OFF_ONE => 1,
                VIRT_OFF_IS_FIRST => (sub == 0) as u8,
                VIRT_OFF_IS_LAST => (sub == block_mask) as u8,
                VIRT_OFF_IS_TRANS => (sub != block_mask) as u8,
                _ => 0,
            }
        };
        if bit != 0 {
            acc += coeff;
        }
    }
    acc
}

/// Combine all `t` matrices at `(r_row1, r_row2)` with weights `alpha1, alpha2` into
/// `(cur_col_weights[0..W+4], next_col_weights[0..W+4])`.
pub(crate) fn combine_ccs_col_weights(
    spec: &DualCcsSpec,
    r_row1: &[Gf128],
    alpha1: &[Gf128],
    r_row2: &[Gf128],
    alpha2: &[Gf128],
) -> (Vec<Gf128>, Vec<Gf128>) {
    let total_cols = spec.row_bits() + CCS_NUM_VIRT_COLS;
    let mut m_cur = vec![Gf128::ZERO; total_cols];
    let mut m_next = vec![Gf128::ZERO; total_cols];

    if spec.has_s1() {
        let eq_r1 = eq_table(r_row1);
        for (mid, mat) in spec.s1_matrices.iter().enumerate() {
            let a = alpha1[mid];
            if a.is_zero() {
                continue;
            }
            let dst = match mat.access {
                CcsRowAccess::Current => &mut m_cur,
                CcsRowAccess::Next => &mut m_next,
            };
            for (r, cols) in mat.rows.iter().enumerate() {
                let er = a * eq_r1[r];
                if er.is_zero() {
                    continue;
                }
                for &c in cols {
                    dst[c as usize] += er;
                }
            }
        }
    }

    if spec.has_s2() {
        let eq_r2 = eq_table(r_row2);
        for (mid, mat) in spec.s2_matrices.iter().enumerate() {
            let a = alpha2[mid];
            if a.is_zero() {
                continue;
            }
            let dst = match mat.access {
                CcsRowAccess::Current => &mut m_cur,
                CcsRowAccess::Next => &mut m_next,
            };
            for (r, terms) in mat.rows.iter().enumerate() {
                let er = a * eq_r2[r];
                if er.is_zero() {
                    continue;
                }
                for &(c, coeff) in terms {
                    dst[c as usize] += er * coeff;
                }
            }
        }
    }

    (m_cur, m_next)
}

/// Evaluate `sum_i coeff_i * prod_{j in term_i} v[j]` in ZK mode using Beaver product gates.
fn prove_ccs_poly_zk(
    terms: &[(Gf128, &[usize])],
    v_zvs: &[ZkVal],
    zk: &mut ZkProverCtx,
    transcript: &mut Transcript,
) -> ZkVal {
    let mut sum_val = Gf128::ZERO;
    let mut sum_lin = ZkLinear::zero();
    for &(coeff, mats) in terms {
        if coeff.is_zero() || mats.is_empty() {
            continue;
        }
        let mut cur = v_zvs[mats[0]].clone();
        for &mid in &mats[1..] {
            cur = zk.prove_product(&cur, &v_zvs[mid], transcript);
        }
        sum_val += coeff * cur.val;
        sum_lin.add_scaled_in_place(&cur.lin, coeff);
    }
    ZkVal {
        val: sum_val,
        lin: sum_lin,
    }
}

/// Verify `sum_i coeff_i * prod_{j in term_i} v_lin[j]` in ZK mode using Beaver product gates.
pub(crate) fn verify_ccs_poly_zk(
    terms: &[(Gf128, &[usize])],
    v_lins: &[ZkLinear],
    zk: &mut ZkVerifierCtx<'_>,
    transcript: &mut Transcript,
) -> Result<ZkLinear, &'static str> {
    let mut sum_lin = ZkLinear::zero();
    for &(coeff, mats) in terms {
        if coeff.is_zero() || mats.is_empty() {
            continue;
        }
        let mut cur = v_lins[mats[0]].clone();
        for &mid in &mats[1..] {
            cur = zk.verify_product(&cur, &v_lins[mid], transcript)?;
        }
        sum_lin.add_scaled_in_place(&cur, coeff);
    }
    Ok(sum_lin)
}

/// Upper-bound `(rand_slots, prods)` required by [`prove_ccs_relations_inner`] in ZK mode.
pub fn ccs_relation_zk_budget(spec: &DualCcsSpec, log_rows: usize) -> (usize, usize) {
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
    // Phase 2 instance sumcheck
    rand += log_rows * (d_max + 2);
    // Blinded matrix evaluations
    rand += spec.s1_matrices.len() + spec.s2_matrices.len();
    for t in &spec.s1_terms {
        prods += t.len().saturating_sub(1);
    }
    for t in &spec.s2_terms {
        prods += t.matrices.len().saturating_sub(1);
    }
    // Phase 3A current column sumcheck + blinded cur_w_eval
    rand += spec.row_log_bits * 3 + 1;
    // Phase 3B optional Next shift sumcheck + blinded next_comb_eval + next_col_sc + next_w_eval
    if spec.has_next() {
        rand += log_rows * 3 + 1 + spec.row_log_bits * 3 + 1;
    }
    // Safety headroom
    (rand + 32, prods + 4)
}

/// Upper-bound `(rand_slots, prods)` for a full Mode A CCS coprocessor (relations + GKR IN/OUT bus).
pub fn ccs_coproc_zk_budget(spec: &DualCcsSpec, log_rows: usize) -> (usize, usize) {
    let (mut rand, mut prods) = ccs_relation_zk_budget(spec, log_rows);
    let gp_cost = |l: usize| -> (usize, usize) { (2 * l * l + 4 * l + 24, l + 4) };
    let (r_in, p_in) = gp_cost(log_rows + spec.in_log_beats);
    let (r_out, p_out) = gp_cost(log_rows + spec.out_log_beats);
    rand += r_in + r_out + 4 * log_rows + 192;
    prods += p_in + p_out + 8;
    (rand, prods)
}

// ============================================================================
// Proof Structures
// ============================================================================

/// Optional `inc(r_inst, y)` shift-binding proof for `CcsRowAccess::Next` matrices.
/// Omitted (`None`) with **zero bytes and zero rounds** when `!spec.has_next()`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CcsNextShiftProof {
    pub inc_sc: SumcheckProof,
    pub next_comb_eval: Gf128,
    pub next_col_proof: SumcheckProof,
    pub next_w_eval: Gf128,
}

/// Unified SuperSpartan-for-CCS relation proof (R1CS / Plonkish / AIR).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CcsRelationProof {
    pub log_rows: usize,
    pub s1_row_proof: Option<SumcheckProof>,
    pub s2_row_proof: Option<SumcheckProof>,
    pub inst_proof: SumcheckProof,
    pub s1_matrix_evals: Vec<Gf128>,
    pub s2_matrix_evals: Vec<Gf128>,
    pub cur_col_proof: SumcheckProof,
    pub cur_w_eval: Gf128,
    pub next_shift_proof: Option<CcsNextShiftProof>,
}

/// Complete Mode A pluggable RV64IMAC CCS coprocessor proof (relations + IN/OUT GKR bus).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CcsCoprocProof {
    pub ccs_proof: CcsRelationProof,
    pub in_bus: CoprocBusHalfProof,
    pub out_bus: CoprocBusHalfProof,
}

/// Fold committed witness bits `flat_rows` at row weights `weights` (`len = 2^log_rows`)
/// across committed columns `0..W` (zero-copy nibble-bucket accumulation, zero `Gf128` muls).
fn fold_bits_weighted(flat_rows: &[u64], row_words: usize, weights: &[Gf128]) -> Vec<Gf128> {
    let t_m = weights.len();
    let row_bits = row_words * 64;
    let mut out = vec![Gf128::ZERO; row_bits];
    const TILE_WORDS: usize = 32;
    if t_m <= 64 {
        out.par_chunks_mut(TILE_WORDS * 64)
            .enumerate()
            .for_each(|(tile_idx, out_tile)| {
                let w_start = tile_idx * TILE_WORDS;
                let w_len = out_tile.len() / 64;
                for j in 0..t_m {
                    let ew = weights[j];
                    if ew.is_zero() {
                        continue;
                    }
                    let row = &flat_rows[j * row_words + w_start..j * row_words + w_start + w_len];
                    for (local_w, &word) in row.iter().enumerate() {
                        let mut x = word;
                        let base = local_w * 64;
                        while x != 0 {
                            let b = x.trailing_zeros() as usize;
                            out_tile[base + b] += ew;
                            x &= x - 1;
                        }
                    }
                }
            });
    } else {
        out.par_chunks_mut(TILE_WORDS * 64)
            .enumerate()
            .for_each(|(tile_idx, out_tile)| {
                let w_start = tile_idx * TILE_WORDS;
                let w_len = out_tile.len() / 64;
                let mut buckets = vec![[Gf128::ZERO; 16]; w_len * 16];
                for j in 0..t_m {
                    let ew = weights[j];
                    if ew.is_zero() {
                        continue;
                    }
                    let row = &flat_rows[j * row_words + w_start..j * row_words + w_start + w_len];
                    for (seg, &word) in row.iter().enumerate() {
                        if word == 0 {
                            continue;
                        }
                        let base = seg * 16;
                        for n in 0..16 {
                            let nib = ((word >> (n * 4)) & 0xf) as usize;
                            if nib != 0 {
                                buckets[base + n][nib] += ew;
                            }
                        }
                    }
                }
                for seg in 0..w_len {
                    for n in 0..16 {
                        let b = &buckets[seg * 16 + n];
                        for bit in 0..4 {
                            let mask = 1usize << bit;
                            let mut acc = Gf128::ZERO;
                            for nib in 1..16 {
                                if (nib & mask) != 0 {
                                    acc += b[nib];
                                }
                            }
                            out_tile[seg * 64 + n * 4 + bit] = acc;
                        }
                    }
                }
            });
    }
    out
}

/// Prove the unified Structured CCS relations (`s1` + `s2` + optional `Next` AIR shift sumcheck).
pub(crate) fn prove_ccs_relations_inner(
    spec: &DualCcsSpec,
    comp_id: usize,
    flat_rows: &[u64],
    log_rows: usize,
    #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
    gpu_commit: Option<&crate::gpu::GpuCommit>,
    mut zk: Option<&mut ZkProverCtx>,
    transcript: &mut Transcript,
) -> (CcsRelationProof, Vec<BitClaim>, Option<Vec<ZkBitClaim>>) {
    let t = 1usize << log_rows;
    let row_words = spec.row_u64_words();
    let w_bits = spec.row_bits();
    let block_bits = spec.effective_block_bits(log_rows);
    let block_mask = (1usize << block_bits) - 1;
    debug_assert_eq!(flat_rows.len(), t * row_words);

    let has_s1 = spec.has_s1();
    let has_s2 = spec.has_s2();
    let d1 = spec.s1_degree();
    let d2 = spec.s2_degree();
    let t1 = spec.s1_matrices.len();
    let t2 = spec.s2_matrices.len();
    let n_r1 = if has_s1 { 1usize << spec.s1_log_rows } else { 0 };
    let n_r2 = if has_s2 { 1usize << spec.s2_log_rows } else { 0 };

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
    let mut eq_inst = eq_table(&tau_inst);

    let profile_ccs = std::env::var_os("MAGNETAR_PROFILE_CCS").is_some();
    let t_rel_start = std::time::Instant::now();

    // Upload/transpose `flat_rows` ONCE into a shared GPU `GpuFlatWitness` (zero PCIe H2D when
    // reusing resident `gpu_commit.d_poly`!), shared across `s1`, `s2`, and Phase 3!
    #[cfg(feature = "cuda")]
    let gpu_flat = if crate::gpu::device_name().is_some()
        && ((has_s1 && t.saturating_mul(n_r1 / 8) >= 8_192)
            || (has_s2 && t2.saturating_mul(n_r2).saturating_mul(t) >= 16_384)
            || t.saturating_mul(row_words) >= 2_048)
    {
        crate::gpu::GpuFlatWitness::from_commit_or_host(gpu_commit, flat_rows, t, row_words)
    } else {
        None
    };

    let s1_terms_ref: Vec<(Gf128, &[usize])> = spec
        .s1_terms
        .iter()
        .map(|m| (Gf128::ONE, m.as_slice()))
        .collect();
    let s2_terms_ref: Vec<(Gf128, &[usize])> = spec
        .s2_terms
        .iter()
        .map(|m| (m.coeff, m.matrices.as_slice()))
        .collect();

    #[cfg(feature = "cuda")]
    let pack_s1_csr = |mats: &[CcsF2Matrix], n_r: usize| -> (Vec<u32>, Vec<u8>, Vec<u32>) {
        let mut row_off = Vec::with_capacity(mats.len() * n_r + 1);
        let mut mat_acc = Vec::with_capacity(mats.len());
        let mut cols = Vec::new();
        row_off.push(0u32);
        for m in mats {
            mat_acc.push(match m.access {
                CcsRowAccess::Current => 0u8,
                CcsRowAccess::Next => 1u8,
            });
            for r in 0..n_r {
                if r < m.rows.len() {
                    cols.extend_from_slice(&m.rows[r]);
                }
                row_off.push(cols.len() as u32);
            }
        }
        (row_off, mat_acc, cols)
    };

    #[cfg(feature = "cuda")]
    let pack_s2_csr = |mats: &[CcsGf128Matrix], n_r: usize| -> (Vec<u32>, Vec<u8>, Vec<u32>, Vec<Gf128>) {
        let mut row_off = Vec::with_capacity(mats.len() * n_r + 1);
        let mut mat_acc = Vec::with_capacity(mats.len());
        let mut cols = Vec::new();
        let mut coeffs = Vec::new();
        row_off.push(0u32);
        for m in mats {
            mat_acc.push(match m.access {
                CcsRowAccess::Current => 0u8,
                CcsRowAccess::Next => 1u8,
            });
            for r in 0..n_r {
                if r < m.rows.len() {
                    for &(c, v) in &m.rows[r] {
                        cols.push(c);
                        coeffs.push(v);
                    }
                }
                row_off.push(cols.len() as u32);
            }
        }
        (row_off, mat_acc, cols, coeffs)
    };

    // Helper: run `num_row_vars`-round Gruen deg-`(d + 1)` row sumcheck with `eq(tau_inst, k)` outside.
    let run_row_sc = |vals: &mut [Vec<Gf128>],
                      terms: &[(Gf128, &[usize])],
                      num_row_vars: usize,
                      deg: usize,
                      tau_r: &[Gf128],
                      zk_opt: &mut Option<&mut ZkProverCtx>,
                      tr: &mut Transcript|
     -> (Option<SumcheckProof>, Vec<Gf128>, Gf128, Option<ZkVal>) {
        if num_row_vars == 0 {
            return (None, Vec::new(), Gf128::ZERO, None);
        }
        let n_mat = vals.len();
        let mut claim = Gf128::ZERO;
        let mut eq_prefix = Gf128::ONE;
        let mut rounds = Vec::with_capacity(num_row_vars);
        let mut r_out = Vec::with_capacity(num_row_vars);
        let mut masker = zk_opt.as_deref_mut().map(|z| {
            let zero_lin = ZkLinear::zero();
            z.begin_sumcheck(num_row_vars, deg + 1, Gf128::ZERO, &zero_lin, tr)
        });

        let mut cur_r_len = 1usize << num_row_vars;
        for round in 0..num_row_vars {
            let half_r = cur_r_len / 2;
            let tau_i = tau_r[round];
            let rem_eq = eq_table(&tau_r[round + 1..]);

            let eval_q = |pt: Gf128, is_inf: bool| -> Gf128 {
                let mut total = Gf128::ZERO;
                let mut mv = vec![Gf128::ZERO; n_mat];
                let mut md = vec![Gf128::ZERO; n_mat];
                for p in 0..half_r {
                    let er = rem_eq[p];
                    if er.is_zero() {
                        continue;
                    }
                    let mut k_sum = Gf128::ZERO;
                    for k in 0..t {
                        let ek = eq_inst[k];
                        if ek.is_zero() {
                            continue;
                        }
                        let i0 = (2 * p) * t + k;
                        let i1 = i0 + t;
                        for m in 0..n_mat {
                            let a = vals[m][i0];
                            let b = vals[m][i1];
                            mv[m] = a;
                            md[m] = a + b;
                        }
                        k_sum += ek * eval_ccs_poly_at(terms, &mv, &md, pt, is_inf, deg);
                    }
                    total += er * k_sum;
                }
                total
            };

            let q_inf = eval_q(Gf128::ZERO, true);
            let rp = gruen_deg_d_round(
                tau_i,
                claim,
                eq_prefix,
                deg,
                |pt| eval_q(pt, false),
                q_inf,
            );
            let (sent_rp, rc) =
                ZkRoundMasker::opt_mask_round(masker.as_mut(), round, rp.clone(), tr);
            claim = rp.eval_at(claim, rc);
            eq_prefix *= Gf128::ONE + tau_i + rc;
            rounds.push(sent_rp);
            r_out.push(rc);

            // Fold LSB row variable (`(2*p)*t + k` and `(2*p+1)*t + k`).
            for v in vals.iter_mut() {
                let mut next = vec![Gf128::ZERO; half_r * t];
                for p in 0..half_r {
                    let dst = p * t;
                    let s0 = (2 * p) * t;
                    let s1 = s0 + t;
                    for k in 0..t {
                        next[dst + k] = eval_lin_factor(v[s0 + k], v[s1 + k], rc);
                    }
                }
                *v = next;
            }
            cur_r_len = half_r;
        }

        // Divide out `eq(tau_r, r_out)` to obtain the pure inner claim at `r_out`.
        let eq_row_final = eq_eval(tau_r, &r_out);
        let eq_inv = eq_row_final.inv().expect("non-zero eq(tau_r, r_out)");
        let inner_claim = claim * eq_inv;
        let inner_zv = masker.map(|m_sk| {
            let zv = zk_opt
                .as_deref_mut()
                .unwrap()
                .finish_sumcheck(m_sk, &r_out, claim);
            ZkVal {
                val: inner_claim,
                lin: zv.lin.scale(eq_inv),
            }
        });
        (Some(SumcheckProof { rounds }), r_out, inner_claim, inner_zv)
    };

    // Phase 1A: `s1` row sumcheck (GPU-resident fast-path avoids 768 MiB CPU alloc!)
    let mut s1_used_gpu = false;
    let t_s1_start = std::time::Instant::now();
    let (s1_row_proof, r_row1, s1_claim, s1_zv, mut s1_vals): (
        Option<SumcheckProof>,
        Vec<Gf128>,
        Gf128,
        Option<ZkVal>,
        Vec<Vec<Gf128>>,
    ) = if has_s1 {
        #[cfg(feature = "cuda")]
        let gpu_s1 = if spec.s1_log_rows > 0 && crate::gpu::device_name().is_some() {
            let is_r1cs_cur = t1 == 3
                && spec.s1_terms.len() == 2
                && spec.s1_terms[0].as_slice() == [0, 1]
                && spec.s1_terms[1].as_slice() == [2]
                && spec
                    .s1_matrices
                    .iter()
                    .all(|m| m.access == CcsRowAccess::Current);
            let active_r1 = spec
                .s1_matrices
                .iter()
                .map(|m| m.rows.len())
                .max()
                .unwrap_or(1)
                .max(1);
            let can_r1cs = is_r1cs_cur
                && t.saturating_mul(n_r1 / 8) >= 8_192
                && (3..=20).contains(&spec.s1_log_rows)
                && t.is_power_of_two()
                && t > 0;
            let can_gen = !is_r1cs_cur
                && d1 >= 1
                && d1 <= 7
                && s1_terms_ref.len() <= 64
                && t1 <= 255
                && t1.saturating_mul(active_r1).saturating_mul(t) >= 16_384
                && n_r1 <= 65_535
                && t.is_power_of_two()
                && t > 0
                && s1_terms_ref
                    .iter()
                    .all(|(_, ms)| ms.len() <= 8 && ms.iter().all(|&m| m < t1));
            let res = if can_r1cs || can_gen {
                let make_state = || {
                    let mut t_clone = transcript.clone();
                    let masker_opt = zk.as_deref_mut().map(|z| {
                        let zero_lin = ZkLinear::zero();
                        z.begin_sumcheck(
                            spec.s1_log_rows,
                            d1 + 1,
                            Gf128::ZERO,
                            &zero_lin,
                            &mut t_clone,
                        )
                    });
                    (
                        t_clone,
                        masker_opt,
                        Gf128::ZERO,
                        Gf128::ONE,
                        Vec::with_capacity(spec.s1_log_rows),
                        Vec::with_capacity(spec.s1_log_rows),
                    )
                };
                let out = if can_r1cs {
                    let (csr_off, _, csr_cols) = pack_s1_csr(&spec.s1_matrices, n_r1);
                    crate::gpu::prove_ccs_s1_r1cs_gpu_cuda(
                        gpu_flat.as_ref(),
                        flat_rows,
                        row_words,
                        w_bits,
                        block_mask,
                        &csr_off,
                        &csr_cols,
                        &eq_inst,
                        &tau_r1,
                        t,
                        spec.s1_log_rows,
                        make_state,
                        |(t_loc, m_loc, c_loc, eq_loc, rv, cv), round_idx, q0, q1, q2| {
                            let tau_i = tau_r1[round_idx];
                            let rp = gruen_deg3_round(tau_i, *c_loc, *eq_loc, q0, q2, q1);
                            let (sent_rp, rc) = ZkRoundMasker::opt_mask_round(
                                m_loc.as_mut(),
                                round_idx,
                                rp.clone(),
                                t_loc,
                            );
                            *c_loc = rp.eval_at(*c_loc, rc);
                            *eq_loc *= Gf128::ONE + tau_i + rc;
                            rv.push(sent_rp);
                            cv.push(rc);
                            rc
                        },
                    )
                    .map(|(st_out, [va, vb, vc])| (st_out, vec![va, vb, vc]))
                } else {
                    let (csr_off, csr_acc, csr_cols) = pack_s1_csr(&spec.s1_matrices, n_r1);
                    crate::gpu::prove_ccs_general_row_sc_cuda(
                        gpu_flat.as_ref(),
                        flat_rows,
                        row_words,
                        w_bits,
                        block_mask,
                        false,
                        &csr_off,
                        &csr_acc,
                        &csr_cols,
                        None,
                        &s1_terms_ref,
                        t1,
                        spec.s1_log_rows,
                        active_r1,
                        d1,
                        &eq_inst,
                        &tau_r1,
                        t,
                        make_state,
                        |(t_loc, m_loc, c_loc, eq_loc, rv, cv),
                         round_idx,
                         q0,
                         extra_pts,
                         extra_evals,
                         q_inf| {
                            let tau_i = tau_r1[round_idx];
                            let free_zero = Gf128::ONE + tau_i;
                            let use_fz = free_zero != Gf128::ZERO && free_zero != Gf128::ONE;
                            let rp = gruen_deg_d_round_from_evals(
                                tau_i,
                                *c_loc,
                                *eq_loc,
                                d1,
                                q0,
                                use_fz,
                                extra_pts,
                                extra_evals,
                                q_inf,
                            );
                            let (sent_rp, rc) = ZkRoundMasker::opt_mask_round(
                                m_loc.as_mut(),
                                round_idx,
                                rp.clone(),
                                t_loc,
                            );
                            *c_loc = rp.eval_at(*c_loc, rc);
                            *eq_loc *= Gf128::ONE + tau_i + rc;
                            rv.push(sent_rp);
                            cv.push(rc);
                            rc
                        },
                    )
                };
                out.map(|(st_after, vals)| {
                    let m_after = st_after.1.clone();
                    (st_after, m_after, vals)
                })
            } else {
                None
            };
            if let Some(((t_after, _, claim, _eq_p, rounds, r_out), masker_opt, vals)) = res {
                *transcript = t_after;
                let eq_row_final = eq_eval(&tau_r1, &r_out);
                let eq_inv = eq_row_final.inv().expect("non-zero eq(tau_r1, r_out)");
                let inner_claim = claim * eq_inv;
                let inner_zv = masker_opt.map(|m_sk| {
                    let zv = zk
                        .as_deref_mut()
                        .unwrap()
                        .finish_sumcheck(m_sk, &r_out, claim);
                    ZkVal {
                        val: inner_claim,
                        lin: zv.lin.scale(eq_inv),
                    }
                });
                Some((Some(SumcheckProof { rounds }), r_out, inner_claim, inner_zv, vals))
            } else {
                None
            }
        } else {
            None
        };
        #[cfg(not(feature = "cuda"))]
        let gpu_s1: Option<(
            Option<SumcheckProof>,
            Vec<Gf128>,
            Gf128,
            Option<ZkVal>,
            Vec<Vec<Gf128>>,
        )> = None;

        if let Some(done) = gpu_s1 {
            s1_used_gpu = true;
            done
        } else {
            let mut vals: Vec<Vec<Gf128>> = (0..t1)
                .into_par_iter()
                .map(|mid| {
                    let m = &spec.s1_matrices[mid];
                    let mut v = vec![Gf128::ZERO; n_r1 * t];
                    for r in 0..m.rows.len() {
                        let cols = &m.rows[r];
                        if cols.is_empty() {
                            continue;
                        }
                        let base = r * t;
                        for k in 0..t {
                            let bit = match m.access {
                                CcsRowAccess::Current => {
                                    let w = &flat_rows[k * row_words..(k + 1) * row_words];
                                    eval_f2_matrix_entry(cols, w, w_bits, k & block_mask, block_mask)
                                }
                                CcsRowAccess::Next => {
                                    if k + 1 < t {
                                        let kn = k + 1;
                                        let w = &flat_rows[kn * row_words..(kn + 1) * row_words];
                                        eval_f2_matrix_entry(
                                            cols,
                                            w,
                                            w_bits,
                                            kn & block_mask,
                                            block_mask,
                                        )
                                    } else {
                                        0
                                    }
                                }
                            };
                            if bit != 0 {
                                v[base + k] = Gf128::ONE;
                            }
                        }
                    }
                    v
                })
                .collect();
            let (p, r, c, z) = run_row_sc(
                &mut vals,
                &s1_terms_ref,
                spec.s1_log_rows,
                d1,
                &tau_r1,
                &mut zk,
                transcript,
            );
            (p, r, c, z, vals)
        }
    } else {
        (None, Vec::new(), Gf128::ZERO, None, Vec::new())
    };
    let s1_ms = t_s1_start.elapsed().as_secs_f64() * 1e3;

    // Phase 1B: `s2` row sumcheck (GPU-resident fast-path avoids 416 MiB CPU alloc!)
    let mut s2_used_gpu = false;
    let t_s2_start = std::time::Instant::now();
    let (s2_row_proof, r_row2, s2_claim, s2_zv, mut s2_vals): (
        Option<SumcheckProof>,
        Vec<Gf128>,
        Gf128,
        Option<ZkVal>,
        Vec<Vec<Gf128>>,
    ) = if has_s2 {
        #[cfg(feature = "cuda")]
        let gpu_s2 = {
            let active_r2 = spec
                .s2_matrices
                .iter()
                .map(|m| m.rows.len())
                .max()
                .unwrap_or(1)
                .max(1);
            if spec.s2_log_rows > 0
                && crate::gpu::device_name().is_some()
                && d2 >= 1
                && d2 <= 7
                && s2_terms_ref.len() <= 64
                && t2 <= 255
                && t2.saturating_mul(active_r2).saturating_mul(t) >= 16_384
                && n_r2 <= 65_535
                && s2_terms_ref
                    .iter()
                    .all(|(_, ms)| ms.len() <= 8 && ms.iter().all(|&m| m < t2))
            {
                let (csr_off, csr_acc, csr_cols, csr_coeffs) = pack_s2_csr(&spec.s2_matrices, n_r2);
                let make_state = || {
                    let mut t_clone = transcript.clone();
                    let masker_opt = zk.as_deref_mut().map(|z| {
                        let zero_lin = ZkLinear::zero();
                        z.begin_sumcheck(
                            spec.s2_log_rows,
                            d2 + 1,
                            Gf128::ZERO,
                            &zero_lin,
                            &mut t_clone,
                        )
                    });
                    (
                        t_clone,
                        masker_opt,
                        Gf128::ZERO,
                        Gf128::ONE,
                        Vec::with_capacity(spec.s2_log_rows),
                        Vec::with_capacity(spec.s2_log_rows),
                    )
                };
                let res = crate::gpu::prove_ccs_general_row_sc_cuda(
                    gpu_flat.as_ref(),
                    flat_rows,
                    row_words,
                    w_bits,
                    block_mask,
                    true,
                    &csr_off,
                    &csr_acc,
                    &csr_cols,
                    Some(&csr_coeffs),
                    &s2_terms_ref,
                    t2,
                    spec.s2_log_rows,
                    active_r2,
                    d2,
                    &eq_inst,
                    &tau_r2,
                    t,
                    make_state,
                    |(t_loc, m_loc, c_loc, eq_loc, rv, cv),
                     round_idx,
                     q0,
                     extra_pts,
                     extra_evals,
                     q_inf| {
                        let tau_i = tau_r2[round_idx];
                        let free_zero = Gf128::ONE + tau_i;
                        let use_fz = free_zero != Gf128::ZERO && free_zero != Gf128::ONE;
                        let rp = gruen_deg_d_round_from_evals(
                            tau_i,
                            *c_loc,
                            *eq_loc,
                            d2,
                            q0,
                            use_fz,
                            extra_pts,
                            extra_evals,
                            q_inf,
                        );
                        let (sent_rp, rc) = ZkRoundMasker::opt_mask_round(
                            m_loc.as_mut(),
                            round_idx,
                            rp.clone(),
                            t_loc,
                        );
                        *c_loc = rp.eval_at(*c_loc, rc);
                        *eq_loc *= Gf128::ONE + tau_i + rc;
                        rv.push(sent_rp);
                        cv.push(rc);
                        rc
                    },
                );
                if let Some(((t_after, m_after, claim, _eq_p, rounds, r_out), vals)) = res {
                    *transcript = t_after;
                    let eq_row_final = eq_eval(&tau_r2, &r_out);
                    let eq_inv = eq_row_final.inv().expect("non-zero eq(tau_r2, r_out)");
                    let inner_claim = claim * eq_inv;
                    let inner_zv = m_after.map(|m_sk| {
                        let zv = zk
                            .as_deref_mut()
                            .unwrap()
                            .finish_sumcheck(m_sk, &r_out, claim);
                        ZkVal {
                            val: inner_claim,
                            lin: zv.lin.scale(eq_inv),
                        }
                    });
                    Some((Some(SumcheckProof { rounds }), r_out, inner_claim, inner_zv, vals))
                } else {
                    None
                }
            } else {
                None
            }
        };
        #[cfg(not(feature = "cuda"))]
        let gpu_s2: Option<(
            Option<SumcheckProof>,
            Vec<Gf128>,
            Gf128,
            Option<ZkVal>,
            Vec<Vec<Gf128>>,
        )> = None;

        if let Some(done) = gpu_s2 {
            s2_used_gpu = true;
            done
        } else {
            let mut vals: Vec<Vec<Gf128>> = (0..t2)
                .into_par_iter()
                .map(|mid| {
                    let m = &spec.s2_matrices[mid];
                    let mut v = vec![Gf128::ZERO; n_r2 * t];
                    for r in 0..m.rows.len() {
                        let terms = &m.rows[r];
                        if terms.is_empty() {
                            continue;
                        }
                        let base = r * t;
                        for k in 0..t {
                            let val = match m.access {
                                CcsRowAccess::Current => {
                                    let w = &flat_rows[k * row_words..(k + 1) * row_words];
                                    eval_gf_matrix_entry(terms, w, w_bits, k & block_mask, block_mask)
                                }
                                CcsRowAccess::Next => {
                                    if k + 1 < t {
                                        let kn = k + 1;
                                        let w = &flat_rows[kn * row_words..(kn + 1) * row_words];
                                        eval_gf_matrix_entry(
                                            terms,
                                            w,
                                            w_bits,
                                            kn & block_mask,
                                            block_mask,
                                        )
                                    } else {
                                        Gf128::ZERO
                                    }
                                }
                            };
                            v[base + k] = val;
                        }
                    }
                    v
                })
                .collect();
            let (p, r, c, z) = run_row_sc(
                &mut vals,
                &s2_terms_ref,
                spec.s2_log_rows,
                d2,
                &tau_r2,
                &mut zk,
                transcript,
            );
            (p, r, c, z, vals)
        }
    } else {
        (None, Vec::new(), Gf128::ZERO, None, Vec::new())
    };
    let s2_ms = t_s2_start.elapsed().as_secs_f64() * 1e3;
    let t_p2_start = std::time::Instant::now();

    // Phase 2: Combined `log_rows`-round instance sumcheck (`s1 + gamma * s2`).
    let gamma = transcript.challenge_gf128();
    let d_max = d1.max(d2);
    let mut inst_claim = s1_claim + gamma * s2_claim;
    let inst_init_lin = zk.as_ref().map(|_| {
        let mut l = s1_zv.as_ref().map(|z| z.lin.clone()).unwrap_or_else(ZkLinear::zero);
        if let Some(z2) = s2_zv.as_ref() {
            l.add_scaled_in_place(&z2.lin, gamma);
        }
        l
    });
    let mut inst_masker = zk.as_deref_mut().map(|z| {
        z.begin_sumcheck(
            log_rows,
            d_max + 1,
            inst_claim,
            inst_init_lin.as_ref().unwrap(),
            transcript,
        )
    });

    let mut eq_inst_prefix = Gf128::ONE;
    let mut inst_rounds = Vec::with_capacity(log_rows);
    let mut r_inst = Vec::with_capacity(log_rows);
    let mut cur_t = t;
    for round in 0..log_rows {
        let half_t = cur_t / 2;
        let tau_i = tau_inst[round];
        let rem_eq = eq_table(&tau_inst[round + 1..]);

        let (use_fz, extra_pts) = gruen_extra_points(tau_i, d_max);
        let num_extra = extra_pts.len();
        let num_slots = 2 + num_extra; // 0: q(0), 1..=num_extra: q(extra), last: q_inf

        // Parallel single-pass evaluation across all points
        let chunk_sz = if half_t >= 512 { 128 } else { half_t.max(1) };
        let num_chunks = half_t.div_ceil(chunk_sz);
        let sums = (0..num_chunks)
            .into_par_iter()
            .fold(
                || (vec![Gf128::ZERO; num_slots], vec![Gf128::ZERO; t1], vec![Gf128::ZERO; t1], vec![Gf128::ZERO; t2], vec![Gf128::ZERO; t2]),
                |(mut acc, mut mv1, mut md1, mut mv2, mut md2), ci| {
                    let start = ci * chunk_sz;
                    let end = (start + chunk_sz).min(half_t);
                    for p in start..end {
                        let ek = rem_eq[p];
                        if ek.is_zero() {
                            continue;
                        }
                        if has_s1 {
                            for m in 0..t1 {
                                let a = s1_vals[m][2 * p];
                                let b = s1_vals[m][2 * p + 1];
                                mv1[m] = a;
                                md1[m] = a + b;
                            }
                            acc[0] += ek * eval_ccs_poly_at(&s1_terms_ref, &mv1, &md1, Gf128::ZERO, false, d_max);
                            for (ei, &pt) in extra_pts.iter().enumerate() {
                                acc[1 + ei] += ek * eval_ccs_poly_at(&s1_terms_ref, &mv1, &md1, pt, false, d_max);
                            }
                            acc[1 + num_extra] += ek * eval_ccs_poly_at(&s1_terms_ref, &mv1, &md1, Gf128::ZERO, true, d_max);
                        }
                        if has_s2 {
                            for m in 0..t2 {
                                let a = s2_vals[m][2 * p];
                                let b = s2_vals[m][2 * p + 1];
                                mv2[m] = a;
                                md2[m] = a + b;
                            }
                            let gek = gamma * ek;
                            acc[0] += gek * eval_ccs_poly_at(&s2_terms_ref, &mv2, &md2, Gf128::ZERO, false, d_max);
                            for (ei, &pt) in extra_pts.iter().enumerate() {
                                acc[1 + ei] += gek * eval_ccs_poly_at(&s2_terms_ref, &mv2, &md2, pt, false, d_max);
                            }
                            acc[1 + num_extra] += gek * eval_ccs_poly_at(&s2_terms_ref, &mv2, &md2, Gf128::ZERO, true, d_max);
                        }
                    }
                    (acc, mv1, md1, mv2, md2)
                },
            )
            .map(|(acc, _, _, _, _)| acc)
            .reduce(
                || vec![Gf128::ZERO; num_slots],
                |mut a, b| {
                    for s in 0..num_slots {
                        a[s] += b[s];
                    }
                    a
                },
            );

        let rp = gruen_deg_d_round_from_evals(
            tau_i,
            inst_claim,
            eq_inst_prefix,
            d_max,
            sums[0],
            use_fz,
            &extra_pts,
            &sums[1..1 + num_extra],
            sums[1 + num_extra],
        );
        let (sent_rp, rc) =
            ZkRoundMasker::opt_mask_round(inst_masker.as_mut(), round, rp.clone(), transcript);
        inst_claim = rp.eval_at(inst_claim, rc);
        eq_inst_prefix *= Gf128::ONE + tau_i + rc;
        inst_rounds.push(sent_rp);
        r_inst.push(rc);

        if cur_t >= 4096 {
            s1_vals.par_iter_mut().for_each(|v| fold_lsb_in_place(v, rc));
            s2_vals.par_iter_mut().for_each(|v| fold_lsb_in_place(v, rc));
        } else {
            for v in s1_vals.iter_mut() {
                fold_lsb_in_place(v, rc);
            }
            for v in s2_vals.iter_mut() {
                fold_lsb_in_place(v, rc);
            }
        }
        cur_t = half_t;
    }
    let p2_ms = t_p2_start.elapsed().as_secs_f64() * 1e3;
    let t_p3_start = std::time::Instant::now();

    let s1_evals: Vec<Gf128> = s1_vals.iter().map(|v| v[0]).collect();
    let s2_evals: Vec<Gf128> = s2_vals.iter().map(|v| v[0]).collect();
    let eq_inst_final = eq_eval(&tau_inst, &r_inst);
    let inst_final_zv = inst_masker.map(|m_sk| {
        zk.as_deref_mut()
            .unwrap()
            .finish_sumcheck(m_sk, &r_inst, inst_claim)
    });

    let (sent_s1_evals, sent_s2_evals, s1_zvs, s2_zvs) = if let Some(z) = zk.as_deref_mut() {
        let (ss1, z1) = if has_s1 {
            z.blind_wires(&s1_evals, b"ccs-s1-ev", transcript)
        } else {
            (Vec::new(), Vec::new())
        };
        let (ss2, z2) = if has_s2 {
            z.blind_wires(&s2_evals, b"ccs-s2-ev", transcript)
        } else {
            (Vec::new(), Vec::new())
        };
        let mut p_lin = ZkLinear::zero();
        if has_s1 {
            let p1 = prove_ccs_poly_zk(&s1_terms_ref, &z1, z, transcript);
            p_lin.add_in_place(&p1.lin);
        }
        if has_s2 {
            let p2 = prove_ccs_poly_zk(&s2_terms_ref, &z2, z, transcript);
            p_lin.add_scaled_in_place(&p2.lin, gamma);
        }
        z.assert_eq(&inst_final_zv.unwrap().lin, &p_lin.scale(eq_inst_final));
        (ss1, ss2, Some(z1), Some(z2))
    } else {
        if has_s1 {
            transcript.absorb_gf128_slice(b"ccs-s1-ev", &s1_evals);
        }
        if has_s2 {
            transcript.absorb_gf128_slice(b"ccs-s2-ev", &s2_evals);
        }
        (s1_evals.clone(), s2_evals.clone(), None, None)
    };

    // Phase 3: Batch matrix evaluations into `Current` (and optional `Next`) column sumchecks.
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
    let mut cur_comb_val = Gf128::ZERO;
    let mut cur_comb_lin = zk.as_ref().map(|_| ZkLinear::zero());
    let mut next_comb_val = Gf128::ZERO;
    let mut next_comb_lin = zk.as_ref().map(|_| ZkLinear::zero());

    for (mid, mat) in spec.s1_matrices.iter().enumerate() {
        let a = alpha1[mid];
        match mat.access {
            CcsRowAccess::Current => {
                cur_comb_val += a * s1_evals[mid];
                if let (Some(l), Some(zs)) = (cur_comb_lin.as_mut(), s1_zvs.as_ref()) {
                    l.add_scaled_in_place(&zs[mid].lin, a);
                }
            }
            CcsRowAccess::Next => {
                next_comb_val += a * s1_evals[mid];
                if let (Some(l), Some(zs)) = (next_comb_lin.as_mut(), s1_zvs.as_ref()) {
                    l.add_scaled_in_place(&zs[mid].lin, a);
                }
            }
        }
    }
    for (mid, mat) in spec.s2_matrices.iter().enumerate() {
        let a = alpha2[mid];
        match mat.access {
            CcsRowAccess::Current => {
                cur_comb_val += a * s2_evals[mid];
                if let (Some(l), Some(zs)) = (cur_comb_lin.as_mut(), s2_zvs.as_ref()) {
                    l.add_scaled_in_place(&zs[mid].lin, a);
                }
            }
            CcsRowAccess::Next => {
                next_comb_val += a * s2_evals[mid];
                if let (Some(l), Some(zs)) = (next_comb_lin.as_mut(), s2_zvs.as_ref()) {
                    l.add_scaled_in_place(&zs[mid].lin, a);
                }
            }
        }
    }

    // Phase 3A: Inner column sumcheck over committed columns `0..W` at `r_inst`.
    let virt_cur = eval_virtual_cols(&r_inst, block_bits);
    let mut virt_cur_scalar = Gf128::ZERO;
    for v in 0..CCS_NUM_VIRT_COLS {
        virt_cur_scalar += m_cur[w_bits + v] * virt_cur[v];
    }
    let cur_col_claim = cur_comb_val + virt_cur_scalar;
    let cur_col_lin = cur_comb_lin.map(|l| l.add_public(virt_cur_scalar));

    eq_inst = eq_table(&r_inst);
    let mut cur_row_w = {
        #[cfg(feature = "cuda")]
        let gpu_w = gpu_flat
            .as_ref()
            .and_then(|gf| crate::gpu::ccs_fold_bits_weighted_cuda(gf, &eq_inst));
        #[cfg(not(feature = "cuda"))]
        let gpu_w: Option<Vec<Gf128>> = None;
        gpu_w.unwrap_or_else(|| fold_bits_weighted(flat_rows, row_words, &eq_inst))
    };
    let mut m_cur_bits = m_cur[..w_bits].to_vec();
    let (cur_col_rounds, r_col_cur, cur_col_final_zv) = prove_product2_rounds_opt(
        &mut m_cur_bits,
        &mut cur_row_w,
        spec.row_log_bits,
        Some(cur_col_claim),
        cur_col_lin.as_ref(),
        zk.as_deref_mut(),
        transcript,
    );
    let cur_w_eval = cur_row_w[0];
    let (sent_cur_w, cur_w_zv) = if let Some(z) = zk.as_deref_mut() {
        let (sw, wz) = z.blind_wire(cur_w_eval, b"ccs-cur-w", transcript);
        z.assert_eq(&cur_col_final_zv.unwrap().lin, &wz.lin.scale(m_cur_bits[0]));
        (sw, Some(wz))
    } else {
        transcript.absorb_gf128(b"ccs-cur-w", cur_w_eval);
        (cur_w_eval, None)
    };

    let mut pt_cur = r_col_cur;
    pt_cur.extend_from_slice(&r_inst);
    let mut bit_claims = vec![BitClaim {
        comp_id,
        point: pt_cur.clone(),
        value: cur_w_eval,
    }];
    let mut zk_claims = cur_w_zv.map(|wz| {
        vec![ZkBitClaim {
            comp_id,
            point: pt_cur,
            value: wz,
        }]
    });

    // Phase 3B (zero overhead when `!spec.has_next()`): `inc(r_inst, y)` shift sumcheck.
    let next_shift_proof = if spec.has_next() {
        let mut inc_vec = vec![Gf128::ZERO; t];
        for y in 1..t {
            inc_vec[y] = eq_inst[y - 1];
        }
        let mut nz_cols: Vec<u32> = Vec::new();
        let mut nz_weights: Vec<Gf128> = Vec::new();
        for (c, &wt) in m_next[..w_bits].iter().enumerate() {
            if !wt.is_zero() {
                nz_cols.push(c as u32);
                nz_weights.push(wt);
            }
        }
        let virt_w = [
            m_next[w_bits + VIRT_OFF_ONE],
            m_next[w_bits + VIRT_OFF_IS_FIRST],
            m_next[w_bits + VIRT_OFF_IS_LAST],
            m_next[w_bits + VIRT_OFF_IS_TRANS],
        ];
        let mut next_row_lin = {
            #[cfg(feature = "cuda")]
            let gpu_n = gpu_flat.as_ref().and_then(|gf| {
                crate::gpu::ccs_next_row_lin_cuda(gf, &nz_cols, &nz_weights, virt_w, block_mask)
            });
            #[cfg(not(feature = "cuda"))]
            let gpu_n: Option<Vec<Gf128>> = None;
            gpu_n.unwrap_or_else(|| {
                let mut out = vec![Gf128::ZERO; t];
                out.par_iter_mut().enumerate().for_each(|(y, slot)| {
                    let w = &flat_rows[y * row_words..(y + 1) * row_words];
                    let sub = y & block_mask;
                    let mut acc = virt_w[0];
                    if sub == 0 {
                        acc += virt_w[1];
                    }
                    if sub == block_mask {
                        acc += virt_w[2];
                    } else {
                        acc += virt_w[3];
                    }
                    for (&c, &wt) in nz_cols.iter().zip(&nz_weights) {
                        let cu = c as usize;
                        if ((w[cu >> 6] >> (cu & 63)) & 1) != 0 {
                            acc += wt;
                        }
                    }
                    *slot = acc;
                });
                out
            })
        };

        let (inc_rounds, r_next, inc_final_zv) = prove_product2_rounds_opt(
            &mut inc_vec,
            &mut next_row_lin,
            log_rows,
            Some(next_comb_val),
            next_comb_lin.as_ref(),
            zk.as_deref_mut(),
            transcript,
        );
        let inc_val = inc_eval(&r_inst, &r_next);
        let next_at_rnext = next_row_lin[0];
        let (sent_next_comb, next_at_rnext_lin) = if let Some(z) = zk.as_deref_mut() {
            let (sn, nz) = z.blind_wire(next_at_rnext, b"ccs-nxt-comb", transcript);
            z.assert_eq(&inc_final_zv.unwrap().lin, &nz.lin.scale(inc_val));
            (sn, Some(nz.lin))
        } else {
            transcript.absorb_gf128(b"ccs-nxt-comb", next_at_rnext);
            (next_at_rnext, None)
        };

        let virt_next = eval_virtual_cols(&r_next, block_bits);
        let mut virt_next_scalar = Gf128::ZERO;
        for v in 0..CCS_NUM_VIRT_COLS {
            virt_next_scalar += m_next[w_bits + v] * virt_next[v];
        }
        let next_col_claim = next_at_rnext + virt_next_scalar;
        let next_col_lin = next_at_rnext_lin.map(|l| l.add_public(virt_next_scalar));

        let eq_next = eq_table(&r_next);
        let mut next_row_w = {
            #[cfg(feature = "cuda")]
            let gpu_w = gpu_flat
                .as_ref()
                .and_then(|gf| crate::gpu::ccs_fold_bits_weighted_cuda(gf, &eq_next));
            #[cfg(not(feature = "cuda"))]
            let gpu_w: Option<Vec<Gf128>> = None;
            gpu_w.unwrap_or_else(|| fold_bits_weighted(flat_rows, row_words, &eq_next))
        };
        let mut m_next_bits = m_next[..w_bits].to_vec();
        let (next_col_rounds, r_col_next, next_col_final_zv) = prove_product2_rounds_opt(
            &mut m_next_bits,
            &mut next_row_w,
            spec.row_log_bits,
            Some(next_col_claim),
            next_col_lin.as_ref(),
            zk.as_deref_mut(),
            transcript,
        );
        let next_w_eval = next_row_w[0];
        let (sent_next_w, next_w_zv) = if let Some(z) = zk.as_deref_mut() {
            let (sw, wz) = z.blind_wire(next_w_eval, b"ccs-nxt-w", transcript);
            z.assert_eq(
                &next_col_final_zv.unwrap().lin,
                &wz.lin.scale(m_next_bits[0]),
            );
            (sw, Some(wz))
        } else {
            transcript.absorb_gf128(b"ccs-nxt-w", next_w_eval);
            (next_w_eval, None)
        };

        let mut pt_next = r_col_next;
        pt_next.extend_from_slice(&r_next);
        bit_claims.push(BitClaim {
            comp_id,
            point: pt_next.clone(),
            value: next_w_eval,
        });
        if let (Some(zc), Some(wz)) = (zk_claims.as_mut(), next_w_zv) {
            zc.push(ZkBitClaim {
                comp_id,
                point: pt_next,
                value: wz,
            });
        }
        Some(CcsNextShiftProof {
            inc_sc: SumcheckProof { rounds: inc_rounds },
            next_comb_eval: sent_next_comb,
            next_col_proof: SumcheckProof {
                rounds: next_col_rounds,
            },
            next_w_eval: sent_next_w,
        })
    } else {
        None
    };

    if profile_ccs {
        let p3_ms = t_p3_start.elapsed().as_secs_f64() * 1e3;
        let tot_ms = t_rel_start.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "  [CCS-REL {} log_rows={log_rows}] s1={s1_ms:.1}ms(gpu={s1_used_gpu}) s2={s2_ms:.1}ms(gpu={s2_used_gpu}) p2={p2_ms:.1}ms p3={p3_ms:.1}ms total={tot_ms:.1}ms",
            spec.name
        );
    }
    let proof = CcsRelationProof {
        log_rows,
        s1_row_proof,
        s2_row_proof,
        inst_proof: SumcheckProof {
            rounds: inst_rounds,
        },
        s1_matrix_evals: sent_s1_evals,
        s2_matrix_evals: sent_s2_evals,
        cur_col_proof: SumcheckProof {
            rounds: cur_col_rounds,
        },
        cur_w_eval: sent_cur_w,
        next_shift_proof,
    };
    (proof, bit_claims, zk_claims)
}

/// Verify the unified Structured CCS relations (`s1` + `s2` + optional `Next` AIR shift sumcheck).
pub(crate) fn verify_ccs_relations_inner(
    spec: &DualCcsSpec,
    comp_id: usize,
    proof: &CcsRelationProof,
    mut zk: Option<&mut ZkVerifierCtx<'_>>,
    transcript: &mut Transcript,
) -> Result<(Vec<BitClaim>, Option<Vec<ZkVerifyBitClaim>>), CcsError> {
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
        return Err(CcsError::Verify("CCS matrix eval count mismatch"));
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

    let s1_terms_ref: Vec<(Gf128, &[usize])> = spec
        .s1_terms
        .iter()
        .map(|m| (Gf128::ONE, m.as_slice()))
        .collect();
    let s2_terms_ref: Vec<(Gf128, &[usize])> = spec
        .s2_terms
        .iter()
        .map(|m| (m.coeff, m.matrices.as_slice()))
        .collect();

    // Phase 1A: `s1` row sumcheck
    let (r_row1, s1_claim, s1_lin) = if has_s1 && spec.s1_log_rows > 0 {
        let sc = proof
            .s1_row_proof
            .as_ref()
            .ok_or(CcsError::Verify("missing s1_row_proof"))?;
        if let Some(z) = zk.as_deref_mut() {
            let (r, final_lin) = z
                .verify_sumcheck(sc, &ZkLinear::zero(), spec.s1_log_rows, d1 + 1, transcript)
                .map_err(CcsError::Verify)?;
            let eq_inv = eq_eval(&tau_r1, &r)
                .inv()
                .ok_or(CcsError::Verify("zero eq(tau_r1, r_row1)"))?;
            (r, Gf128::ZERO, Some(final_lin.scale(eq_inv)))
        } else {
            let (r, final_c) = verify_sumcheck(sc, Gf128::ZERO, spec.s1_log_rows, d1 + 1, transcript)
                .ok_or(CcsError::Verify("s1 row sumcheck failed"))?;
            let eq_inv = eq_eval(&tau_r1, &r)
                .inv()
                .ok_or(CcsError::Verify("zero eq(tau_r1, r_row1)"))?;
            (r, final_c * eq_inv, None)
        }
    } else {
        if proof.s1_row_proof.is_some() {
            return Err(CcsError::Verify("unexpected s1_row_proof"));
        }
        (Vec::new(), Gf128::ZERO, None)
    };

    // Phase 1B: `s2` row sumcheck
    let (r_row2, s2_claim, s2_lin) = if has_s2 && spec.s2_log_rows > 0 {
        let sc = proof
            .s2_row_proof
            .as_ref()
            .ok_or(CcsError::Verify("missing s2_row_proof"))?;
        if let Some(z) = zk.as_deref_mut() {
            let (r, final_lin) = z
                .verify_sumcheck(sc, &ZkLinear::zero(), spec.s2_log_rows, d2 + 1, transcript)
                .map_err(CcsError::Verify)?;
            let eq_inv = eq_eval(&tau_r2, &r)
                .inv()
                .ok_or(CcsError::Verify("zero eq(tau_r2, r_row2)"))?;
            (r, Gf128::ZERO, Some(final_lin.scale(eq_inv)))
        } else {
            let (r, final_c) = verify_sumcheck(sc, Gf128::ZERO, spec.s2_log_rows, d2 + 1, transcript)
                .ok_or(CcsError::Verify("s2 row sumcheck failed"))?;
            let eq_inv = eq_eval(&tau_r2, &r)
                .inv()
                .ok_or(CcsError::Verify("zero eq(tau_r2, r_row2)"))?;
            (r, final_c * eq_inv, None)
        }
    } else {
        if proof.s2_row_proof.is_some() {
            return Err(CcsError::Verify("unexpected s2_row_proof"));
        }
        (Vec::new(), Gf128::ZERO, None)
    };

    // Phase 2: Combined instance sumcheck
    let gamma = transcript.challenge_gf128();
    let (r_inst, inst_final_c, inst_final_lin, s1_lins, s2_lins) = if let Some(z) = zk.as_deref_mut()
    {
        let mut init_lin = s1_lin.unwrap_or_else(ZkLinear::zero);
        if let Some(l2) = s2_lin {
            init_lin.add_scaled_in_place(&l2, gamma);
        }
        let (r, final_lin) = z
            .verify_sumcheck(&proof.inst_proof, &init_lin, log_rows, d_max + 1, transcript)
            .map_err(CcsError::Verify)?;
        let z1 = if has_s1 {
            z.unblind_wires(&proof.s1_matrix_evals, b"ccs-s1-ev", transcript)
                .map_err(CcsError::Verify)?
        } else {
            Vec::new()
        };
        let z2 = if has_s2 {
            z.unblind_wires(&proof.s2_matrix_evals, b"ccs-s2-ev", transcript)
                .map_err(CcsError::Verify)?
        } else {
            Vec::new()
        };
        let mut p_lin = ZkLinear::zero();
        if has_s1 {
            let p1 = verify_ccs_poly_zk(&s1_terms_ref, &z1, z, transcript)
                .map_err(CcsError::Verify)?;
            p_lin.add_in_place(&p1);
        }
        if has_s2 {
            let p2 = verify_ccs_poly_zk(&s2_terms_ref, &z2, z, transcript)
                .map_err(CcsError::Verify)?;
            p_lin.add_scaled_in_place(&p2, gamma);
        }
        let eq_inst_final = eq_eval(&tau_inst, &r);
        z.assert_eq(&final_lin, &p_lin.scale(eq_inst_final));
        (r, Gf128::ZERO, Some(final_lin), Some(z1), Some(z2))
    } else {
        let init_c = s1_claim + gamma * s2_claim;
        let (r, final_c) = verify_sumcheck(&proof.inst_proof, init_c, log_rows, d_max + 1, transcript)
            .ok_or(CcsError::Verify("instance sumcheck failed"))?;
        if has_s1 {
            transcript.absorb_gf128_slice(b"ccs-s1-ev", &proof.s1_matrix_evals);
        }
        if has_s2 {
            transcript.absorb_gf128_slice(b"ccs-s2-ev", &proof.s2_matrix_evals);
        }
        let zero_d1 = vec![Gf128::ZERO; t1];
        let zero_d2 = vec![Gf128::ZERO; t2];
        let mut p = Gf128::ZERO;
        if has_s1 {
            p += eval_ccs_poly_at(
                &s1_terms_ref,
                &proof.s1_matrix_evals,
                &zero_d1,
                Gf128::ZERO,
                false,
                d_max,
            );
        }
        if has_s2 {
            p += gamma
                * eval_ccs_poly_at(
                    &s2_terms_ref,
                    &proof.s2_matrix_evals,
                    &zero_d2,
                    Gf128::ZERO,
                    false,
                    d_max,
                );
        }
        if final_c != eq_eval(&tau_inst, &r) * p {
            return Err(CcsError::Verify("CCS instance evaluation mismatch"));
        }
        (r, final_c, None, None, None)
    };
    let _ = (inst_final_c, inst_final_lin);

    // Phase 3: Batch matrix evaluations into Current (and optional Next) column sumchecks.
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

    let mut cur_comb_val = Gf128::ZERO;
    let mut cur_comb_lin = zk.as_ref().map(|_| ZkLinear::zero());
    let mut next_comb_val = Gf128::ZERO;
    let mut next_comb_lin = zk.as_ref().map(|_| ZkLinear::zero());

    for (mid, mat) in spec.s1_matrices.iter().enumerate() {
        let a = alpha1[mid];
        match mat.access {
            CcsRowAccess::Current => {
                cur_comb_val += a * proof.s1_matrix_evals[mid];
                if let (Some(l), Some(zs)) = (cur_comb_lin.as_mut(), s1_lins.as_ref()) {
                    l.add_scaled_in_place(&zs[mid], a);
                }
            }
            CcsRowAccess::Next => {
                next_comb_val += a * proof.s1_matrix_evals[mid];
                if let (Some(l), Some(zs)) = (next_comb_lin.as_mut(), s1_lins.as_ref()) {
                    l.add_scaled_in_place(&zs[mid], a);
                }
            }
        }
    }
    for (mid, mat) in spec.s2_matrices.iter().enumerate() {
        let a = alpha2[mid];
        match mat.access {
            CcsRowAccess::Current => {
                cur_comb_val += a * proof.s2_matrix_evals[mid];
                if let (Some(l), Some(zs)) = (cur_comb_lin.as_mut(), s2_lins.as_ref()) {
                    l.add_scaled_in_place(&zs[mid], a);
                }
            }
            CcsRowAccess::Next => {
                next_comb_val += a * proof.s2_matrix_evals[mid];
                if let (Some(l), Some(zs)) = (next_comb_lin.as_mut(), s2_lins.as_ref()) {
                    l.add_scaled_in_place(&zs[mid], a);
                }
            }
        }
    }

    // Phase 3A: Current column sumcheck
    let virt_cur = eval_virtual_cols(&r_inst, block_bits);
    let mut virt_cur_scalar = Gf128::ZERO;
    for v in 0..CCS_NUM_VIRT_COLS {
        virt_cur_scalar += m_cur[w_bits + v] * virt_cur[v];
    }
    let mut m_cur_bits = m_cur[..w_bits].to_vec();

    let (r_col_cur, cur_w_lin_opt) = if let Some(z) = zk.as_deref_mut() {
        let init_lin = cur_comb_lin.unwrap().add_public(virt_cur_scalar);
        let (r, final_lin) = z
            .verify_sumcheck(
                &proof.cur_col_proof,
                &init_lin,
                spec.row_log_bits,
                2,
                transcript,
            )
            .map_err(CcsError::Verify)?;
        for &ri in &r {
            fold_lsb_in_place(&mut m_cur_bits, ri);
        }
        let w_lin = z
            .unblind_wire(proof.cur_w_eval, b"ccs-cur-w", transcript)
            .map_err(CcsError::Verify)?;
        z.assert_eq(&final_lin, &w_lin.scale(m_cur_bits[0]));
        (r, Some(w_lin))
    } else {
        let (r, final_c) = verify_sumcheck(
            &proof.cur_col_proof,
            cur_comb_val + virt_cur_scalar,
            spec.row_log_bits,
            2,
            transcript,
        )
        .ok_or(CcsError::Verify("current column sumcheck failed"))?;
        for &ri in &r {
            fold_lsb_in_place(&mut m_cur_bits, ri);
        }
        transcript.absorb_gf128(b"ccs-cur-w", proof.cur_w_eval);
        if final_c != m_cur_bits[0] * proof.cur_w_eval {
            return Err(CcsError::Verify("current column eval mismatch"));
        }
        (r, None)
    };

    let mut pt_cur = r_col_cur;
    pt_cur.extend_from_slice(&r_inst);
    let mut bit_claims = vec![BitClaim {
        comp_id,
        point: pt_cur.clone(),
        value: proof.cur_w_eval,
    }];
    let mut zk_claims = cur_w_lin_opt.map(|wl| {
        vec![ZkVerifyBitClaim {
            comp_id,
            point: pt_cur,
            value_lin: wl,
        }]
    });

    // Phase 3B: Optional Next shift sumcheck
    if spec.has_next() {
        let nsp = proof
            .next_shift_proof
            .as_ref()
            .ok_or(CcsError::Verify("missing next_shift_proof"))?;
        let mut m_next_bits = m_next[..w_bits].to_vec();

        if let Some(z) = zk.as_deref_mut() {
            let (r_next, inc_final_lin) = z
                .verify_sumcheck(
                    &nsp.inc_sc,
                    next_comb_lin.as_ref().unwrap(),
                    log_rows,
                    2,
                    transcript,
                )
                .map_err(CcsError::Verify)?;
            let next_lin = z
                .unblind_wire(nsp.next_comb_eval, b"ccs-nxt-comb", transcript)
                .map_err(CcsError::Verify)?;
            let inc_val = inc_eval(&r_inst, &r_next);
            z.assert_eq(&inc_final_lin, &next_lin.scale(inc_val));

            let virt_next = eval_virtual_cols(&r_next, block_bits);
            let mut virt_next_scalar = Gf128::ZERO;
            for v in 0..CCS_NUM_VIRT_COLS {
                virt_next_scalar += m_next[w_bits + v] * virt_next[v];
            }
            let (r_col_next, col_final_lin) = z
                .verify_sumcheck(
                    &nsp.next_col_proof,
                    &next_lin.add_public(virt_next_scalar),
                    spec.row_log_bits,
                    2,
                    transcript,
                )
                .map_err(CcsError::Verify)?;
            for &ri in &r_col_next {
                fold_lsb_in_place(&mut m_next_bits, ri);
            }
            let w_lin = z
                .unblind_wire(nsp.next_w_eval, b"ccs-nxt-w", transcript)
                .map_err(CcsError::Verify)?;
            z.assert_eq(&col_final_lin, &w_lin.scale(m_next_bits[0]));

            let mut pt_next = r_col_next;
            pt_next.extend_from_slice(&r_next);
            bit_claims.push(BitClaim {
                comp_id,
                point: pt_next.clone(),
                value: nsp.next_w_eval,
            });
            zk_claims.as_mut().unwrap().push(ZkVerifyBitClaim {
                comp_id,
                point: pt_next,
                value_lin: w_lin,
            });
        } else {
            let (r_next, inc_final_c) =
                verify_sumcheck(&nsp.inc_sc, next_comb_val, log_rows, 2, transcript)
                    .ok_or(CcsError::Verify("next shift sumcheck failed"))?;
            transcript.absorb_gf128(b"ccs-nxt-comb", nsp.next_comb_eval);
            if inc_final_c != inc_eval(&r_inst, &r_next) * nsp.next_comb_eval {
                return Err(CcsError::Verify("next shift eval mismatch"));
            }

            let virt_next = eval_virtual_cols(&r_next, block_bits);
            let mut virt_next_scalar = Gf128::ZERO;
            for v in 0..CCS_NUM_VIRT_COLS {
                virt_next_scalar += m_next[w_bits + v] * virt_next[v];
            }
            let (r_col_next, col_final_c) = verify_sumcheck(
                &nsp.next_col_proof,
                nsp.next_comb_eval + virt_next_scalar,
                spec.row_log_bits,
                2,
                transcript,
            )
            .ok_or(CcsError::Verify("next column sumcheck failed"))?;
            for &ri in &r_col_next {
                fold_lsb_in_place(&mut m_next_bits, ri);
            }
            transcript.absorb_gf128(b"ccs-nxt-w", nsp.next_w_eval);
            if col_final_c != m_next_bits[0] * nsp.next_w_eval {
                return Err(CcsError::Verify("next column eval mismatch"));
            }

            let mut pt_next = r_col_next;
            pt_next.extend_from_slice(&r_next);
            bit_claims.push(BitClaim {
                comp_id,
                point: pt_next,
                value: nsp.next_w_eval,
            });
        }
    } else if proof.next_shift_proof.is_some() {
        return Err(CcsError::Verify("unexpected next_shift_proof"));
    }

    Ok((bit_claims, zk_claims))
}

// ============================================================================
// Mode A: GKR-Bus Binding + `CcsCoprocessorPlugin` & `CcsPluginRegistry`
// ============================================================================

fn build_ccs_half_bus_weights(
    tag: u64,
    log_beats: usize,
    beat_valid: &[u8],
    beat_word_cols: &[Option<usize>],
    bus_col_log_bits: usize,
    r_bus_bit: &[Gf128],
    r_beat: &[Gf128],
    beta_bus: &[Gf128; 4],
    gamma_bus: Gf128,
) -> (Vec<Gf128>, Gf128, Gf128) {
    let eq_b = eq_table(r_beat);
    let eq_bus = eq_table(r_bus_bit);
    let b_len = 1usize << log_beats;
    let mut bv = Gf128::ZERO;
    let mut beat_idx_mix = Gf128::ZERO;
    for b in 0..b_len {
        if beat_valid[b] != 0 {
            bv += eq_b[b];
            if b != 0 {
                beat_idx_mix += eq_b[b].mul_u64(b as u64);
            }
        }
    }
    let mut w = vec![Gf128::ZERO; 1usize << bus_col_log_bits];
    let cid_scale = bv * beta_bus[2];
    for (k, &eb) in eq_bus.iter().enumerate() {
        w[W_COPROC_CID * 64 + k] += cid_scale * eb;
    }
    for b in 0..b_len {
        if let Some(word_idx) = beat_word_cols[b] {
            let scale = beta_bus[3] * eq_b[b];
            if !scale.is_zero() {
                let base = word_idx * 64;
                for (k, &eb) in eq_bus.iter().enumerate() {
                    w[base + k] += scale * eb;
                }
            }
        }
    }
    let const_term = bv * (gamma_bus + beta_bus[0].mul_u64(tag)) + beta_bus[1] * beat_idx_mix;
    (w, const_term, bv)
}

fn eval_ccs_bus_cols_at_rj(spec: &DualCcsSpec, flat_rows: &[u64], r_row: &[Gf128]) -> Vec<Gf128> {
    let row_words = spec.row_u64_words();
    let bus_words = (1usize << spec.bus_col_log_bits) / 64;
    let eq_j = eq_table(r_row);
    let n_buckets = bus_words * 16;
    let mut buckets = vec![[Gf128::ZERO; 16]; n_buckets];
    for (j, &ew) in eq_j.iter().enumerate() {
        if ew.is_zero() {
            continue;
        }
        let w = &flat_rows[j * row_words..j * row_words + bus_words];
        for seg in 0..bus_words {
            let word = w[seg];
            if word == 0 {
                continue;
            }
            let base = seg * 16;
            for n in 0..16 {
                let nib = ((word >> (n * 4)) & 0xf) as usize;
                if nib != 0 {
                    buckets[base + n][nib] += ew;
                }
            }
        }
    }
    let mut out = vec![Gf128::ZERO; bus_words * 64];
    for seg in 0..bus_words {
        for n in 0..16 {
            let b = &buckets[seg * 16 + n];
            for bit in 0..4 {
                let mask = 1usize << bit;
                let mut acc = Gf128::ZERO;
                for nib in 1..16 {
                    if (nib & mask) != 0 {
                        acc += b[nib];
                    }
                }
                out[seg * 64 + n * 4 + bit] = acc;
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn prove_ccs_half_bus_inner(
    spec: &DualCcsSpec,
    comp_id: usize,
    flat_rows: &[u64],
    log_rows: usize,
    log_beats: usize,
    beat_valid: &[u8],
    beat_word_cols: &[Option<usize>],
    en_bit: usize,
    r_bus_bit: &[Gf128],
    beta_bus: &[Gf128; 4],
    gamma_bus: Gf128,
    mut zk: Option<&mut ZkProverCtx>,
    transcript: &mut Transcript,
) -> (
    CoprocBusHalfProof,
    [BitClaim; 2],
    Option<(ZkVal, [ZkBitClaim; 2])>,
) {
    let t_m = 1usize << log_rows;
    let row_words = spec.row_u64_words();
    let n_beats = 1usize << log_beats;
    let eq_bus = eq_table(r_bus_bit);
    let bus_lut = ByteBitLut::from_weights(&eq_bus);

    let mut en_bits = Vec::with_capacity(n_beats * t_m);
    let mut h_vals = Vec::with_capacity(n_beats * t_m);
    let mut leaves = Vec::with_capacity(n_beats * t_m);
    for r_idx in 0..t_m {
        let w = &flat_rows[r_idx * row_words..(r_idx + 1) * row_words];
        let en = ((w[W_COPROC_CTRL] >> en_bit) & 1) as u8;
        let cid_eval = bus_lut.eval_u64(w[W_COPROC_CID]);
        for b in 0..n_beats {
            let active = en & beat_valid[b];
            let h = if let Some(w_idx) = beat_word_cols[b] {
                gamma_bus
                    + beta_bus[0].mul_u64(spec.tag)
                    + beta_bus[1].mul_u64(b as u64)
                    + beta_bus[2] * cid_eval
                    + beta_bus[3] * bus_lut.eval_u64(w[w_idx])
            } else {
                Gf128::ZERO
            };
            en_bits.push(active);
            h_vals.push(h);
            leaves.push(if active != 0 { h } else { Gf128::ONE });
        }
    }

    let (gp_proof, r_gp_leaf, v_gp_leaf, gp_zk) =
        prove_grand_product_inner(leaves, zk.as_deref_mut(), transcript);
    let (v_gp_leaf_lin, gp_root_zv) = match gp_zk {
        Some((vl, r)) => (Some(vl.lin), Some(r)),
        None => (None, None),
    };
    let (leaf_proof, r_leaf_prime, leaf_zk) = prove_bus_leaf_inner(
        &en_bits,
        &h_vals,
        &r_gp_leaf,
        v_gp_leaf,
        v_gp_leaf_lin.as_ref(),
        zk.as_deref_mut(),
        transcript,
    );
    let (en_zv, h_zv) = match leaf_zk {
        Some((ez, hz)) => (Some(ez), Some(hz)),
        None => (None, None),
    };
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
    let bus_claim_plain = h_zv.as_ref().map(|hz| hz.val + const_term);
    let bus_claim_lin = h_zv
        .as_ref()
        .map(|hz| hz.lin.add(&ZkLinear::public(const_term)));
    let mut row_bus_eval = eval_ccs_bus_cols_at_rj(spec, flat_rows, r_row);
    let (bus_rounds, r_col_bus, bus_final_zv) = prove_product2_rounds_opt(
        &mut w_col_bus,
        &mut row_bus_eval,
        spec.bus_col_log_bits,
        bus_claim_plain,
        bus_claim_lin.as_ref(),
        zk.as_deref_mut(),
        transcript,
    );
    let bus_col_eval = row_bus_eval[0];
    let (sent_bus_col_eval, bus_col_zv) = if let Some(z) = zk.as_deref_mut() {
        let (sent_bc, bc_zv) = z.blind_wire(bus_col_eval, b"ccs-bus-col", transcript);
        z.assert_eq(&bus_final_zv.unwrap().lin, &bc_zv.lin.scale(w_col_bus[0]));
        (sent_bc, Some(bc_zv))
    } else {
        transcript.absorb_gf128(b"ccs-bus-col", bus_col_eval);
        (bus_col_eval, None)
    };

    let bv_inv = bv.inv().unwrap();
    let en_row_eval = leaf_proof.en_eval * bv_inv;
    let mut pt_en = vec![Gf128::ZERO; spec.row_log_bits];
    if en_bit == BIT_COPROC_OUT_EN {
        pt_en[0] = Gf128::ONE;
    }
    pt_en.extend_from_slice(r_row);
    let mut pt_col = Vec::with_capacity(spec.row_log_bits + log_rows);
    pt_col.extend_from_slice(&r_col_bus);
    pt_col.resize(spec.row_log_bits, Gf128::ZERO);
    pt_col.extend_from_slice(r_row);

    let zk_out = gp_root_zv.map(|root_zv| {
        let ez = en_zv.unwrap();
        let en_row_zv = ZkVal {
            val: ez.val * bv_inv,
            lin: ez.lin.scale(bv_inv),
        };
        (
            root_zv,
            [
                ZkBitClaim {
                    comp_id,
                    point: pt_en.clone(),
                    value: en_row_zv,
                },
                ZkBitClaim {
                    comp_id,
                    point: pt_col.clone(),
                    value: bus_col_zv.unwrap(),
                },
            ],
        )
    });

    (
        CoprocBusHalfProof {
            gp_proof,
            leaf_proof,
            bus_col_proof: SumcheckProof { rounds: bus_rounds },
            bus_col_eval: sent_bus_col_eval,
        },
        [
            BitClaim {
                comp_id,
                point: pt_en,
                value: en_row_eval,
            },
            BitClaim {
                comp_id,
                point: pt_col,
                value: bus_col_eval,
            },
        ],
        zk_out,
    )
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn verify_ccs_half_bus_inner(
    spec: &DualCcsSpec,
    comp_id: usize,
    log_rows: usize,
    log_beats: usize,
    beat_valid: &[u8],
    beat_word_cols: &[Option<usize>],
    en_bit: usize,
    r_bus_bit: &[Gf128],
    beta_bus: &[Gf128; 4],
    gamma_bus: Gf128,
    half: &CoprocBusHalfProof,
    mut zk: Option<&mut ZkVerifierCtx<'_>>,
    transcript: &mut Transcript,
) -> Result<(Gf128, [BitClaim; 2], Option<(ZkLinear, [ZkVerifyBitClaim; 2])>), CcsError> {
    if let Some(z) = zk.as_deref_mut() {
        let (r_gp_leaf, _, gp_zk) =
            verify_grand_product_inner(log_beats + log_rows, &half.gp_proof, Some(z), transcript)?;
        let (v_gp_leaf_lin, gp_root_lin) = gp_zk.unwrap();
        let (r_leaf_prime, leaf_zk) = verify_bus_leaf_inner(
            &r_gp_leaf,
            Gf128::ZERO,
            Some(&v_gp_leaf_lin),
            &half.leaf_proof,
            Some(z),
            transcript,
        )?;
        let (en_lin, h_lin) = leaf_zk.unwrap();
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
        let bv_inv = bv
            .inv()
            .ok_or(CcsError::Verify("zero CCS beat_valid_mle"))?;
        let en_row_lin = en_lin.scale(bv_inv);
        let bus_lin = h_lin.add(&ZkLinear::public(const_term));
        let (r_col_bus, bus_final_lin) = z
            .verify_sumcheck(
                &half.bus_col_proof,
                &bus_lin,
                spec.bus_col_log_bits,
                2,
                transcript,
            )
            .map_err(CcsError::Verify)?;
        for &r in &r_col_bus {
            fold_lsb_in_place(&mut w_col_bus, r);
        }
        let bus_col_lin = z
            .unblind_wire(half.bus_col_eval, b"ccs-bus-col", transcript)
            .map_err(CcsError::Verify)?;
        z.assert_eq(&bus_final_lin, &bus_col_lin.scale(w_col_bus[0]));

        let mut pt_en = vec![Gf128::ZERO; spec.row_log_bits];
        if en_bit == BIT_COPROC_OUT_EN {
            pt_en[0] = Gf128::ONE;
        }
        pt_en.extend_from_slice(r_row);
        let mut pt_col = Vec::with_capacity(spec.row_log_bits + log_rows);
        pt_col.extend_from_slice(&r_col_bus);
        pt_col.resize(spec.row_log_bits, Gf128::ZERO);
        pt_col.extend_from_slice(r_row);

        let zk_claims = [
            ZkVerifyBitClaim {
                comp_id,
                point: pt_en.clone(),
                value_lin: en_row_lin,
            },
            ZkVerifyBitClaim {
                comp_id,
                point: pt_col.clone(),
                value_lin: bus_col_lin,
            },
        ];
        let dummy = [
            BitClaim {
                comp_id,
                point: pt_en,
                value: Gf128::ZERO,
            },
            BitClaim {
                comp_id,
                point: pt_col,
                value: Gf128::ZERO,
            },
        ];
        Ok((Gf128::ZERO, dummy, Some((gp_root_lin, zk_claims))))
    } else {
        let (r_gp_leaf, v_gp_leaf, _) =
            verify_grand_product_inner(log_beats + log_rows, &half.gp_proof, None, transcript)?;
        let (r_leaf_prime, _) =
            verify_bus_leaf_inner(&r_gp_leaf, v_gp_leaf, None, &half.leaf_proof, None, transcript)?;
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
        let bv_inv = bv
            .inv()
            .ok_or(CcsError::Verify("zero CCS beat_valid_mle"))?;
        let en_row_eval = half.leaf_proof.en_eval * bv_inv;
        let (r_col_bus, bus_final_c) = verify_sumcheck(
            &half.bus_col_proof,
            half.leaf_proof.h_eval + const_term,
            spec.bus_col_log_bits,
            2,
            transcript,
        )
        .ok_or(CcsError::Verify("CCS bus column sumcheck failed"))?;
        for &r in &r_col_bus {
            fold_lsb_in_place(&mut w_col_bus, r);
        }
        transcript.absorb_gf128(b"ccs-bus-col", half.bus_col_eval);
        if bus_final_c != w_col_bus[0] * half.bus_col_eval {
            return Err(CcsError::Verify("CCS bus column eval mismatch"));
        }
        let mut pt_en = vec![Gf128::ZERO; spec.row_log_bits];
        if en_bit == BIT_COPROC_OUT_EN {
            pt_en[0] = Gf128::ONE;
        }
        pt_en.extend_from_slice(r_row);
        let mut pt_col = Vec::with_capacity(spec.row_log_bits + log_rows);
        pt_col.extend_from_slice(&r_col_bus);
        pt_col.resize(spec.row_log_bits, Gf128::ZERO);
        pt_col.extend_from_slice(r_row);
        Ok((
            half.gp_proof.root_prod,
            [
                BitClaim {
                    comp_id,
                    point: pt_en,
                    value: en_row_eval,
                },
                BitClaim {
                    comp_id,
                    point: pt_col,
                    value: half.bus_col_eval,
                },
            ],
            None,
        ))
    }
}

/// Prove a Mode A custom CCS coprocessor (relations + split IN/OUT GKR bus).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn prove_ccs_coproc_bus_inner(
    spec: &DualCcsSpec,
    comp_id: usize,
    flat_rows: &[u64],
    log_rows: usize,
    r_in_bit: &[Gf128],
    beta_in: &[Gf128; 4],
    gamma_in: Gf128,
    r_out_bit: &[Gf128],
    beta_out: &[Gf128; 4],
    gamma_out: Gf128,
    mut zk: Option<&mut ZkProverCtx>,
    transcript: &mut Transcript,
) -> (
    CcsCoprocProof,
    Vec<BitClaim>,
    Option<(ZkVal, ZkVal, Vec<ZkBitClaim>)>,
) {
    transcript.absorb_u64(b"ccs-coproc-tag", spec.tag);
    transcript.absorb_u64(b"ccs-coproc-log-rows", log_rows as u64);
    let (ccs_proof, mut claims, mut zk_claims) =
        prove_ccs_relations_inner(spec, comp_id, flat_rows, log_rows, None, zk.as_deref_mut(), transcript);
    let out_en_bit = if spec.log_rows_per_call > 0 {
        BIT_COPROC_OUT_EN
    } else {
        BIT_COPROC_EN
    };
    let (in_bus, in_claims, in_zk) = prove_ccs_half_bus_inner(
        spec,
        comp_id,
        flat_rows,
        log_rows,
        spec.in_log_beats,
        &spec.in_beat_valid,
        &spec.in_beat_word_cols,
        BIT_COPROC_EN,
        r_in_bit,
        beta_in,
        gamma_in,
        zk.as_deref_mut(),
        transcript,
    );
    let (out_bus, out_claims, out_zk) = prove_ccs_half_bus_inner(
        spec,
        comp_id,
        flat_rows,
        log_rows,
        spec.out_log_beats,
        &spec.out_beat_valid,
        &spec.out_beat_word_cols,
        out_en_bit,
        r_out_bit,
        beta_out,
        gamma_out,
        zk,
        transcript,
    );
    claims.extend_from_slice(&in_claims);
    claims.extend_from_slice(&out_claims);
    let zk_out = match (in_zk, out_zk) {
        (Some((in_root, in_zc)), Some((out_root, out_zc))) => {
            let mut zc = zk_claims.take().unwrap_or_default();
            zc.extend_from_slice(&in_zc);
            zc.extend_from_slice(&out_zc);
            Some((in_root, out_root, zc))
        }
        _ => None,
    };
    (
        CcsCoprocProof {
            ccs_proof,
            in_bus,
            out_bus,
        },
        claims,
        zk_out,
    )
}

/// Verify a Mode A custom CCS coprocessor (relations + split IN/OUT GKR bus).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn verify_ccs_coproc_bus_inner(
    spec: &DualCcsSpec,
    comp_id: usize,
    log_rows: usize,
    r_in_bit: &[Gf128],
    beta_in: &[Gf128; 4],
    gamma_in: Gf128,
    r_out_bit: &[Gf128],
    beta_out: &[Gf128; 4],
    gamma_out: Gf128,
    proof: &CcsCoprocProof,
    mut zk: Option<&mut ZkVerifierCtx<'_>>,
    transcript: &mut Transcript,
) -> Result<(Gf128, Gf128, Vec<BitClaim>, Option<(ZkLinear, ZkLinear, Vec<ZkVerifyBitClaim>)>), CcsError>
{
    transcript.absorb_u64(b"ccs-coproc-tag", spec.tag);
    transcript.absorb_u64(b"ccs-coproc-log-rows", log_rows as u64);
    let (mut claims, mut zk_claims) =
        verify_ccs_relations_inner(spec, comp_id, &proof.ccs_proof, zk.as_deref_mut(), transcript)?;
    let out_en_bit = if spec.log_rows_per_call > 0 {
        BIT_COPROC_OUT_EN
    } else {
        BIT_COPROC_EN
    };
    let (in_root, in_claims, in_zk) = verify_ccs_half_bus_inner(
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
        zk.as_deref_mut(),
        transcript,
    )?;
    let (out_root, out_claims, out_zk) = verify_ccs_half_bus_inner(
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
        transcript,
    )?;
    claims.extend_from_slice(&in_claims);
    claims.extend_from_slice(&out_claims);
    let zk_out = match (in_zk, out_zk) {
        (Some((in_rl, in_zc)), Some((out_rl, out_zc))) => {
            let mut zc = zk_claims.take().unwrap_or_default();
            zc.extend_from_slice(&in_zc);
            zc.extend_from_slice(&out_zc);
            Some((in_rl, out_rl, zc))
        }
        _ => None,
    };
    Ok((in_root, out_root, claims, zk_out))
}

/// Pluggable custom Structured CCS coprocessor for RV64IMAC (`ecall 0x0200 + slot`).
pub trait CcsCoprocessorPlugin: Send + Sync {
    /// Slot index in `0..16` (syscall `0x0200 + slot`, DMA tag `16 + slot`).
    fn slot_id(&self) -> u8;

    /// Canonical [`DualCcsSpec`] defining the constraints and DMA beat mapping.
    fn spec(&self) -> &DualCcsSpec;

    /// Deterministically compute the output words and the `2^log_rows_per_call` witness rows
    /// for one `ecall` invocation.
    ///
    /// Returned `(outputs, rows)` must satisfy:
    /// - `outputs.len() == self.spec().num_out_words()`
    /// - `rows.len() == self.spec().rows_per_call() * self.spec().row_u64_words()`
    fn execute_call(&self, call_id: u64, inputs: &[u64]) -> (Vec<u64>, Vec<u64>);
}

/// Registry holding up to 16 user-defined [`CcsCoprocessorPlugin`] slots.
#[derive(Clone, Default)]
pub struct CcsPluginRegistry {
    slots: [Option<Arc<dyn CcsCoprocessorPlugin>>; MAX_CUSTOM_CCS_SLOTS],
}

impl CcsPluginRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.iter().all(|s| s.is_none())
    }

    /// Register a plugin into its declared `slot_id` (`0..16`).
    pub fn register(&mut self, plugin: Arc<dyn CcsCoprocessorPlugin>) -> Result<(), CcsError> {
        let slot = plugin.slot_id() as usize;
        if slot >= MAX_CUSTOM_CCS_SLOTS {
            return Err(CcsError::InvalidSpec("plugin slot_id must be in 0..16"));
        }
        if self.slots[slot].is_some() {
            return Err(CcsError::InvalidSpec("plugin slot_id already registered"));
        }
        let spec = plugin.spec();
        spec.validate()?;
        if spec.tag != TAG_CUSTOM_CCS_BASE + slot as u64 {
            return Err(CcsError::InvalidSpec(
                "plugin spec.tag must equal TAG_CUSTOM_CCS_BASE + slot_id",
            ));
        }
        self.slots[slot] = Some(plugin);
        Ok(())
    }

    pub fn get(&self, slot: u8) -> Option<&Arc<dyn CcsCoprocessorPlugin>> {
        self.slots.get(slot as usize)?.as_ref()
    }

    pub fn custom_ccs_mask(&self) -> u16 {
        let mut mask = 0u16;
        for (i, s) in self.slots.iter().enumerate() {
            if s.is_some() {
                mask |= 1u16 << i;
            }
        }
        mask
    }

    /// Return specs for active bits in `mask`, sorted by ascending `slot_id`.
    pub fn specs_for_mask(&self, mask: u16) -> Result<Vec<DualCcsSpec>, CcsError> {
        let mut out = Vec::new();
        for i in 0..MAX_CUSTOM_CCS_SLOTS {
            if (mask & (1u16 << i)) != 0 {
                let p = self.slots[i]
                    .as_ref()
                    .ok_or(CcsError::InvalidSpec("missing registered plugin for mask bit"))?;
                out.push(p.spec().clone());
            }
        }
        Ok(out)
    }

    /// Canonical VK digest over all active `(slot_id, spec.spec_digest())` pairs.
    /// Returns `[0u8; 32]` when `mask == 0` (preserving 100% parity with non-CCS ROM digests).
    pub fn digest_for_specs(mask: u16, specs: &[DualCcsSpec]) -> [u8; 32] {
        if mask == 0 || specs.is_empty() {
            return [0u8; 32];
        }
        let mut h = Sha256::new();
        h.update(b"magnetar-ccs-registry-v1");
        h.update(mask.to_le_bytes());
        for spec in specs {
            let slot = spec.tag.saturating_sub(TAG_CUSTOM_CCS_BASE) as u8;
            h.update([slot]);
            h.update(spec.spec_digest());
        }
        h.finalize().into()
    }
}

/// Pack `flat_rows` (`u64` words) zero-copy into `Gf128` words for `MosaicPCS`, padded to `total_len`.
pub fn pack_ccs_component_padded(flat_rows: &[u64], total_len: usize) -> Vec<Gf128> {
    assert!(flat_rows.len().is_multiple_of(2));
    let n = flat_rows.len() / 2;
    assert!(total_len >= n);
    let mut out = vec![Gf128::ZERO; total_len];
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `Gf128` is `#[repr(transparent)]` over `u128` (`16` bytes, little-endian),
        // identical byte layout to `[u64; 2]`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                flat_rows.as_ptr() as *const u8,
                out.as_mut_ptr() as *mut u8,
                flat_rows.len() * 8,
            );
        }
    }
    #[cfg(not(target_endian = "little"))]
    {
        for (dst, p) in out[..n].iter_mut().zip(flat_rows.chunks_exact(2)) {
            *dst = Gf128((p[0] as u128) | ((p[1] as u128) << 64));
        }
    }
    out
}

/// Pack `flat_rows` (`u64` words) zero-copy into `Gf128` words for `MosaicPCS`.
pub fn pack_ccs_component(flat_rows: &[u64]) -> Vec<Gf128> {
    pack_ccs_component_padded(flat_rows, flat_rows.len() / 2)
}

// ============================================================================
// Mode B: Zero-CPU Standalone Pure-CCS Prover & Verifier (Plain + 120-bit HVZK)
// ============================================================================

/// Standalone pure-CCS proof bypassing RV64I CPU, `BinaryTwist`, and `Bytecode Shout`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CcsStandaloneProof {
    pub spec_digest: [u8; 32],
    pub commitment: LigeritoCommitment,
    pub ccs_proof: CcsRelationProof,
    pub mosaic_proof: MosaicProof,
}

/// Standalone 120-bit HVZK pure-CCS proof over `MosaicPCS` + `Char2MaskPoly`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CcsStandaloneZkProof {
    pub spec_digest: [u8; 32],
    pub commitment: LigeritoCommitment,
    pub zk_commitment: [u8; 32],
    pub zk_log_m: usize,
    pub ccs_proof: CcsRelationProof,
    pub mosaic_proof: MosaicZkSharedProof,
    pub sc_masked_inits: Vec<Gf128>,
    pub zk_products: Vec<BlindedProductProof>,
    pub zk_aux_proof: ZkSmallVectorProof,
}

/// Prove a standalone pure-CCS witness (zero RV64I CPU overhead).
pub fn prove_ccs_standalone(
    spec: &DualCcsSpec,
    flat_rows: &[u64],
    log_rows: usize,
    public_context: &[u8],
) -> Result<CcsStandaloneProof, CcsError> {
    spec.validate()?;
    let spec_digest = spec.spec_digest();
    let log_bits = log_rows + spec.row_log_bits;
    let layout = MosaicLayout::from_log_bits(&[log_bits])?;
    let packed = pack_ccs_component_padded(flat_rows, layout.packed_len());
    let committed = commit_mosaic(layout, packed)?;
    let commitment = committed.commitment();

    let mut tr = Transcript::new(b"magnetar-ccs-standalone-v1");
    tr.absorb_hash(b"ccs-spec", &spec_digest);
    tr.absorb_hash(b"ccs-ctx", &Sha256::digest(public_context).into());
    tr.absorb_hash(b"ccs-cm", &commitment.root);
    tr.absorb_u64(b"ccs-log-rows", log_rows as u64);

    #[cfg(feature = "cuda")]
    let gpu_cm = committed.ligerito.gpu_commit.as_deref();
    #[cfg(not(feature = "cuda"))]
    let gpu_cm: Option<&crate::gpu::GpuCommit> = None;

    let (ccs_proof, claims, _) =
        prove_ccs_relations_inner(spec, 0, flat_rows, log_rows, gpu_cm, None, &mut tr);
    let mosaic_proof = open_mosaic(committed, &claims, &mut tr)?;
    Ok(CcsStandaloneProof {
        spec_digest,
        commitment,
        ccs_proof,
        mosaic_proof,
    })
}

/// Verify a standalone pure-CCS proof.
pub fn verify_ccs_standalone(
    spec: &DualCcsSpec,
    public_context: &[u8],
    proof: &CcsStandaloneProof,
) -> Result<(), CcsError> {
    spec.validate()?;
    let expected_digest = spec.spec_digest();
    if proof.spec_digest != expected_digest {
        return Err(CcsError::Verify("spec_digest mismatch"));
    }
    let log_bits = proof.ccs_proof.log_rows + spec.row_log_bits;
    let layout = MosaicLayout::from_log_bits(&[log_bits])?;

    let mut tr = Transcript::new(b"magnetar-ccs-standalone-v1");
    tr.absorb_hash(b"ccs-spec", &expected_digest);
    tr.absorb_hash(b"ccs-ctx", &Sha256::digest(public_context).into());
    tr.absorb_hash(b"ccs-cm", &proof.commitment.root);
    tr.absorb_u64(b"ccs-log-rows", proof.ccs_proof.log_rows as u64);

    let (claims, _) = verify_ccs_relations_inner(spec, 0, &proof.ccs_proof, None, &mut tr)?;
    verify_mosaic(&layout, &proof.commitment, &claims, &proof.mosaic_proof, &mut tr)?;
    Ok(())
}

/// Prove a standalone pure-CCS witness with full 120-bit statistical HVZK.
pub fn prove_ccs_standalone_zk(
    spec: &DualCcsSpec,
    flat_rows: &[u64],
    log_rows: usize,
    public_context: &[u8],
    rng: &mut ZkRng,
) -> Result<CcsStandaloneZkProof, CcsError> {
    spec.validate()?;
    let spec_digest = spec.spec_digest();
    let log_bits = log_rows + spec.row_log_bits;
    let layout = MosaicLayout::from_log_bits_zk(&[log_bits])?;
    let packed = pack_ccs_component_padded(flat_rows, layout.packed_len());
    let profile_ccs = std::env::var_os("MAGNETAR_PROFILE_CCS").is_some();
    let t0 = std::time::Instant::now();
    let committed = commit_mosaic_zk(layout.clone(), packed, rng)?;
    let t_cm = t0.elapsed().as_secs_f64() * 1e3;
    let commitment = committed.commitment();

    let (rel_rand, rel_prods) = ccs_relation_zk_budget(spec, log_rows);
    let total_rand = rel_rand + 3 * (layout.total_log_bits + 2 * layout.packed_log_len) + 128;
    let total_prods = rel_prods + 16;
    let mut zk = ZkProverCtx::new(total_rand, total_prods, rng);
    let zk_commitment = zk.commitment();

    let mut tr = Transcript::new(b"magnetar-ccs-standalone-zk-v1");
    tr.absorb_hash(b"ccs-spec", &spec_digest);
    tr.absorb_hash(b"ccs-ctx", &Sha256::digest(public_context).into());
    tr.absorb_hash(b"ccs-cm", &commitment.root);
    tr.absorb_hash(b"ccs-zk-cm", &zk_commitment);
    tr.absorb_u64(b"ccs-log-rows", log_rows as u64);

    #[cfg(feature = "cuda")]
    let gpu_cm = committed.ligerito.gpu_commit.as_deref();
    #[cfg(not(feature = "cuda"))]
    let gpu_cm: Option<&crate::gpu::GpuCommit> = None;

    let t1 = std::time::Instant::now();
    let (ccs_proof, _, zk_claims) =
        prove_ccs_relations_inner(spec, 0, flat_rows, log_rows, gpu_cm, Some(&mut zk), &mut tr);
    let t_rel = t1.elapsed().as_secs_f64() * 1e3;
    let t2 = std::time::Instant::now();
    let mosaic_proof = open_mosaic_zk_with_ctx(
        committed,
        &zk_claims.unwrap(),
        &mut zk,
        rng,
        &mut tr,
    )?;
    let t_open = t2.elapsed().as_secs_f64() * 1e3;
    let t3 = std::time::Instant::now();
    let zk_log_m = zk.log_m();
    let (sc_masked_inits, zk_products, zk_aux_proof) = zk.finish(rng, &mut tr);
    let t_fin = t3.elapsed().as_secs_f64() * 1e3;
    if profile_ccs {
        eprintln!(
            "[CCS-ZK {} log_rows={log_rows}] commit={t_cm:.1}ms rel={t_rel:.1}ms open={t_open:.1}ms zk_fin={t_fin:.1}ms sum={:.1}ms",
            spec.name,
            t_cm + t_rel + t_open + t_fin
        );
    }
    Ok(CcsStandaloneZkProof {
        spec_digest,
        commitment,
        zk_commitment,
        zk_log_m,
        ccs_proof,
        mosaic_proof,
        sc_masked_inits,
        zk_products,
        zk_aux_proof,
    })
}

/// Verify a standalone 120-bit HVZK pure-CCS proof.
pub fn verify_ccs_standalone_zk(
    spec: &DualCcsSpec,
    public_context: &[u8],
    proof: &CcsStandaloneZkProof,
) -> Result<(), CcsError> {
    spec.validate()?;
    let expected_digest = spec.spec_digest();
    if proof.spec_digest != expected_digest {
        return Err(CcsError::Verify("spec_digest mismatch"));
    }
    let log_bits = proof.ccs_proof.log_rows + spec.row_log_bits;
    let layout = MosaicLayout::from_log_bits_zk(&[log_bits])?;

    let (rel_rand, rel_prods) = ccs_relation_zk_budget(spec, proof.ccs_proof.log_rows);
    let total_rand = rel_rand + 3 * (layout.total_log_bits + 2 * layout.packed_log_len) + 128;
    let total_prods = rel_prods + 16;

    let mut tr = Transcript::new(b"magnetar-ccs-standalone-zk-v1");
    tr.absorb_hash(b"ccs-spec", &expected_digest);
    tr.absorb_hash(b"ccs-ctx", &Sha256::digest(public_context).into());
    tr.absorb_hash(b"ccs-cm", &proof.commitment.root);
    tr.absorb_hash(b"ccs-zk-cm", &proof.zk_commitment);
    tr.absorb_u64(b"ccs-log-rows", proof.ccs_proof.log_rows as u64);

    let mut zk = ZkVerifierCtx::new(
        proof.zk_commitment,
        proof.zk_log_m,
        total_rand,
        total_prods,
        &proof.sc_masked_inits,
        &proof.zk_products,
    )
    .map_err(CcsError::Verify)?;
    let (_, zk_claims) =
        verify_ccs_relations_inner(spec, 0, &proof.ccs_proof, Some(&mut zk), &mut tr)?;
    verify_mosaic_zk_with_ctx(
        &layout,
        &proof.commitment,
        &zk_claims.unwrap(),
        &proof.mosaic_proof,
        &mut zk,
        &mut tr,
    )?;
    zk.finish(&proof.zk_aux_proof, &mut tr)
        .map_err(CcsError::Verify)?;
    Ok(())
}

// ============================================================================
// Unit Tests: R1CS, High-Degree Boolean, Frobenius x^7/x^15 S-Box, & AIR
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a zero-auxiliary-column degree-3 `x^7 = x * x^2 * x^4` S-Box CCS over `GF(2^128)`.
    fn build_frob_x7_spec() -> DualCcsSpec {
        let mut b = CcsBuilder::new("frob-x7-sbox", 8); // 256 bits = 4 u64s (a_lo, a_hi, out_lo, out_hi)
        let m_x1 = b.add_s2_matrix(
            CcsRowAccess::Current,
            vec![CcsBuilder::pack_gf128_frobenius_terms(0, 0)],
        );
        let m_x2 = b.add_s2_matrix(
            CcsRowAccess::Current,
            vec![CcsBuilder::pack_gf128_frobenius_terms(0, 1)],
        );
        let m_x4 = b.add_s2_matrix(
            CcsRowAccess::Current,
            vec![CcsBuilder::pack_gf128_frobenius_terms(0, 2)],
        );
        let m_y = b.add_s2_matrix(
            CcsRowAccess::Current,
            vec![CcsBuilder::pack_gf128_terms(2)],
        );
        b.add_s2_term(Gf128::ONE, vec![m_x1, m_x2, m_x4]);
        b.add_s2_term(Gf128::ONE, vec![m_y]);
        b.build().unwrap()
    }

    #[test]
    fn ccs_frob_x7_deg3_standalone_plain_and_zk_and_tamper() {
        let spec = build_frob_x7_spec();
        assert_eq!(spec.s2_degree(), 3);
        assert!(!spec.has_next());

        let log_rows = 4;
        let n = 1usize << log_rows;
        let mut rows = vec![0u64; n * 4];
        for i in 0..n {
            let x = Gf128(0x1234_5678_9abc_def0_0001_0002_0003_0000u128 + (i as u128) * 17);
            let x2 = x.square();
            let x4 = x2.square();
            let y = x * x2 * x4; // x^7!
            rows[i * 4] = x.0 as u64;
            rows[i * 4 + 1] = (x.0 >> 64) as u64;
            rows[i * 4 + 2] = y.0 as u64;
            rows[i * 4 + 3] = (y.0 >> 64) as u64;
        }
        spec.check_witness(&rows, log_rows).unwrap();

        let proof = prove_ccs_standalone(&spec, &rows, log_rows, b"ctx").unwrap();
        assert!(proof.ccs_proof.next_shift_proof.is_none());
        verify_ccs_standalone(&spec, b"ctx", &proof).unwrap();
        assert!(verify_ccs_standalone(&spec, b"bad", &proof).is_err());

        // 120-bit HVZK standalone proof
        let mut rng = ZkRng::from_seed([0x42; 32]);
        let zk_proof = prove_ccs_standalone_zk(&spec, &rows, log_rows, b"zk-ctx", &mut rng).unwrap();
        verify_ccs_standalone_zk(&spec, b"zk-ctx", &zk_proof).unwrap();
        assert!(verify_ccs_standalone_zk(&spec, b"bad", &zk_proof).is_err());

        // Reject unsatisfied witness
        let mut bad_rows = rows.clone();
        bad_rows[2] ^= 1;
        assert!(spec.check_witness(&bad_rows, log_rows).is_err());
    }

    #[test]
    fn ccs_air_fibonacci_with_current_next_and_virtual_boundaries() {
        // Row layout: 256 bits = 4 u64s: word 0..1 = a_i (Gf128), word 2..3 = b_i (Gf128)
        // Init:   is_first * (a_0 + 1) = 0,  is_first * (b_0 + X) = 0
        // Trans:  is_trans * (a_{i+1} + b_i) = 0,  is_trans * (b_{i+1} + a_i + b_i^2) = 0
        // Final:  is_last * (b_{T-1} + expected_b) = 0
        let log_rows = 3usize;
        let t = 1usize << log_rows;
        let mut a = Gf128::ONE;
        let mut b = Gf128(2);
        let mut rows = vec![0u64; t * 4];
        for i in 0..t {
            rows[i * 4] = a.0 as u64;
            rows[i * 4 + 1] = (a.0 >> 64) as u64;
            rows[i * 4 + 2] = b.0 as u64;
            rows[i * 4 + 3] = (b.0 >> 64) as u64;
            let next_a = b;
            let next_b = a + b.square();
            a = next_a;
            b = next_b;
        }
        let final_b = Gf128((rows[(t - 1) * 4 + 2] as u128) | ((rows[(t - 1) * 4 + 3] as u128) << 64));

        let c1 = (1usize << 8) as u32;
        let mut init_a = CcsBuilder::pack_gf128_terms(0);
        init_a.push((c1, Gf128::ONE));
        let mut init_b = CcsBuilder::pack_gf128_terms(2);
        init_b.push((c1, Gf128(2)));
        let mut fin_b = CcsBuilder::pack_gf128_terms(2);
        fin_b.push((c1, final_b));

        let spec = CcsBuilder::from_air(
            "gf128-sq-fib-air",
            8,
            log_rows,
            &[
                vec![(Gf128::ONE, vec![(CcsRowAccess::Current, init_a)])],
                vec![(Gf128::ONE, vec![(CcsRowAccess::Current, init_b)])],
            ],
            &[
                vec![
                    (Gf128::ONE, vec![(CcsRowAccess::Next, CcsBuilder::pack_gf128_terms(0))]),
                    (Gf128::ONE, vec![(CcsRowAccess::Current, CcsBuilder::pack_gf128_terms(2))]),
                ],
                vec![
                    (Gf128::ONE, vec![(CcsRowAccess::Next, CcsBuilder::pack_gf128_terms(2))]),
                    (Gf128::ONE, vec![(CcsRowAccess::Current, CcsBuilder::pack_gf128_terms(0))]),
                    (
                        Gf128::ONE,
                        vec![(
                            CcsRowAccess::Current,
                            CcsBuilder::pack_gf128_frobenius_terms(2, 1),
                        )],
                    ),
                ],
            ],
            &[vec![(Gf128::ONE, vec![(CcsRowAccess::Current, fin_b)])]],
        )
        .unwrap();
        assert!(spec.has_next());
        spec.check_witness(&rows, log_rows).unwrap();

        // Round-trip canonical serde
        let bytes = spec.to_bytes().unwrap();
        let decoded = DualCcsSpec::from_bytes(&bytes).unwrap();
        assert_eq!(spec.spec_digest(), decoded.spec_digest());

        let proof = prove_ccs_standalone(&spec, &rows, log_rows, b"air").unwrap();
        assert!(proof.ccs_proof.next_shift_proof.is_some());
        verify_ccs_standalone(&spec, b"air", &proof).unwrap();

        let mut rng = ZkRng::from_seed([0x77; 32]);
        let zk_proof = prove_ccs_standalone_zk(&spec, &rows, log_rows, b"air-zk", &mut rng).unwrap();
        verify_ccs_standalone_zk(&spec, b"air-zk", &zk_proof).unwrap();

        // Tampering any intermediate transition row breaks witness check
        let mut bad = rows.clone();
        bad[2 * 4] ^= 1;
        assert!(spec.check_witness(&bad, log_rows).is_err());
    }

    #[test]
    fn ccs_r1cs_adapter_and_deg4_f2_boolean_gate() {
        // Degree-3 F_2 Boolean gate: w0 & w1 & w2 == w3 across all 64 bits of word 0..3
        let mut b = CcsBuilder::new("bool-and3", 8);
        let rows_w0: Vec<Vec<u32>> = (0..64).map(|i| vec![i as u32]).collect();
        let rows_w1: Vec<Vec<u32>> = (0..64).map(|i| vec![(64 + i) as u32]).collect();
        let rows_w2: Vec<Vec<u32>> = (0..64).map(|i| vec![(128 + i) as u32]).collect();
        let rows_w3: Vec<Vec<u32>> = (0..64).map(|i| vec![(192 + i) as u32]).collect();
        let m0 = b.add_s1_matrix(CcsRowAccess::Current, rows_w0);
        let m1 = b.add_s1_matrix(CcsRowAccess::Current, rows_w1);
        let m2 = b.add_s1_matrix(CcsRowAccess::Current, rows_w2);
        let m3 = b.add_s1_matrix(CcsRowAccess::Current, rows_w3);
        b.add_s1_term(vec![m0, m1, m2]);
        b.add_s1_term(vec![m3]);
        let spec = b.build().unwrap();
        assert_eq!(spec.s1_degree(), 3);

        let log_rows = 3;
        let t = 1usize << log_rows;
        let mut rows = vec![0u64; t * 4];
        for i in 0..t {
            let w0 = 0xdead_beef_cafe_babeu64.wrapping_add(i as u64);
            let w1 = 0x0f0f_f0f0_5555_aaaau64 ^ (i as u64 * 0x12345);
            let w2 = 0x1357_9bdf_2468_ace0u64;
            rows[i * 4] = w0;
            rows[i * 4 + 1] = w1;
            rows[i * 4 + 2] = w2;
            rows[i * 4 + 3] = w0 & w1 & w2;
        }
        spec.check_witness(&rows, log_rows).unwrap();
        let proof = prove_ccs_standalone(&spec, &rows, log_rows, b"s1-deg3").unwrap();
        verify_ccs_standalone(&spec, b"s1-deg3", &proof).unwrap();

        let mut rng = ZkRng::from_seed([0x99; 32]);
        let zk_proof = prove_ccs_standalone_zk(&spec, &rows, log_rows, b"s1-deg3-zk", &mut rng).unwrap();
        verify_ccs_standalone_zk(&spec, b"s1-deg3-zk", &zk_proof).unwrap();

        // Also test lossless R1CS -> CCS adapter
        let c1 = (1usize << 7) as u16;
        let r1cs_spec = CcsBuilder::from_r1cs(
            "r1cs-pair",
            7,
            &[SparseRow {
                a: vec![(0, Gf128::ONE)],
                b: vec![(1, Gf128::ONE)],
                c: vec![(2, Gf128::ONE)],
            }],
            &[SparseRow {
                a: vec![(0, Gf128::ONE), (c1, Gf128::ONE)],
                b: vec![(1, Gf128::ONE)],
                c: vec![(3, Gf128::ONE)],
            }],
        )
        .unwrap();
        let mut rrows = vec![0u64; 8 * 2];
        for i in 0..8 {
            rrows[i * 2] = 0b0111; // bit 0=1, bit 1=1, bit 2=1, bit 3=0 ((1+1)*1=0 in char 2)
        }
        r1cs_spec.check_witness(&rrows, 3).unwrap();
        let rproof = prove_ccs_standalone(&r1cs_spec, &rrows, 3, b"r1cs").unwrap();
        verify_ccs_standalone(&r1cs_spec, b"r1cs", &rproof).unwrap();
    }
}
