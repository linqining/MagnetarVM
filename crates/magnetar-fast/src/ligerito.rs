//! Multilinear Ligerito Polynomial Commitment Scheme over `Gf128`.
//!
//! Configured for **128-bit classical and post-quantum (Grover-adjusted) query soundness**
//! under unique-decoding radius (`inv_rate = 8`, `Q = 145`, `pow_bits = 22`:
//! classical `145 * log2(16/9) + 22 = 142.36` bits/level; Grover PQ `145 * log2(16/9) + 11 = 131.36`
//! bits/level, `> 128.78` bits even union-bounded across 6 levels at `log_size = 34`).
//! Note: Under BCIKS20 proximity gaps over `GF(2^128)`, the additive field-size term `O(N_0) / 2^128`
//! gives ~104–110 bits of provable UDR soundness at `log_size = 20..25`.
//! Uses SHA-256 Merkle trees.
//!
//! Supports direct multilinear point evaluations `P_tilde(r) = v` for arbitrary
//! `r in K^log_size` via rank-1 tensor reduction:
//! 1. Commit `P` as an `m_0 x n_0` row-contiguous matrix (columns RS-encoded at rate 1/8,
//!    rows SHA-256 Merkle-committed).
//! 2. Given `(r_col, r_row)` and `v`, compute `u[col] = sum_row P[row, col] * eq(r_row, row)`
//!    and run `log(n_0)` sumcheck rounds on `<u, eq(r_col)> = v` to obtain fresh
//!    random column-folding challenges `rho_0` and residual claim `<v_1, eq(r_row)> = u_tilde(rho_0)`.
//! 3. Fold `P` into `v_1[row] = sum_col P[row, col] * eq(rho_0, col)`, glue the
//!    residual claim with the Level-0 Ligero query claim, and recurse down to small `yr`.

use crate::field::{eq_eval, eq_table, Gf128};
use crate::merkle::{
    hash_leaf_batch, hash_leaf_bytes, sha256_stream_finalize_batch, sha256_stream_init,
    sha256_stream_update_batch, verify_pruned, Hash, MerkleTree, PrunedMerkleProof,
};
use crate::ntt::BinaryRsCode;
use crate::rng::ZkRng;
use crate::sumcheck::{
    prove_product2, prove_product2_rounds, verify_sumcheck, RoundPoly, SumcheckProof,
};
use crate::transcript::Transcript;
use crate::zk_sumcheck::{
    prove_masked_product2_rounds, verify_masked_sumcheck, verify_small_linear_claims,
    Char2MaskPoly, ZkSmallLinearClaim, ZkSmallVectorPcs, ZkSmallVectorProof, ZkSumcheckProof,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Rate `1/8` (`log_inv_rate = 3`) => unique-decoding radius `delta/2 = 7/16` (accept `9/16`).
/// With `LIGERITO_POW_BITS = 22` Fiat-Shamir PoW grinding and `Q = 145` queries:
/// - Classical query soundness: `145 * log2(16/9) + 22 = 142.36` bits/level (`> 139.7` across 6 levels).
/// - Post-quantum (Grover) query soundness: `145 * log2(16/9) + 22/2 = 131.36` bits/level
///   (`129.36` across 4 levels, `128.78 > 128` across 6 levels at `log_size = 34`).
/// Note: Under BCIKS20 over `GF(2^128)`, the additive field-size term `O(N_0) / 2^128` caps
/// strict provable UDR soundness to ~104–110 bits for `log_size = 20..25`.
pub const LIGERITO_LOG_INV_RATE: usize = 3;
pub const LIGERITO_POW_BITS: u32 = 22;
pub const LIGERITO_QUERIES_120BIT: usize = 145;
pub const LIGERITO_QUERIES_128BIT: usize = 145;
pub const LIGERITO_MIN_LOG_SIZE: usize = 6;
pub const LIGERITO_MAX_LOG_SIZE: usize = 34;
/// Number of independent uniform random rows prepended in low-degree basis positions
/// (`0..256 > Q = 145`) in ZK-Ligerito for information-theoretic query blinding.
pub const LIGERITO_ZK_BLIND_ROWS: usize = 256;
/// Minimum `log_size` (`11` => `n_0 >= 4` columns => `1024` blind `Gf128` words = `131,072` bits)
/// so `(256 - 145) * n_0 = 444 > 130` spare `Gf128` words remain even when `MosaicZkProof` sends
/// 128 unblinded ring-switching bit-plane sums (`rs_partials`).
pub const LIGERITO_ZK_MIN_LOG_SIZE: usize = 11;

#[derive(Debug, Error)]
pub enum LigeritoError {
    #[error("polynomial length {actual} does not match 2^{expected_log}")]
    LengthMismatch { actual: usize, expected_log: usize },
    #[error("evaluation point length {actual} does not match {expected}")]
    PointMismatch { actual: usize, expected: usize },
    #[error("Ligerito verification failed: {0}")]
    Verify(&'static str),
}

/// Public shape parameters for a Ligerito instance of `2^log_size` `Gf128` elements.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LigeritoConfig {
    pub log_size: usize,
    /// Level 0 matrix: `2^initial_log_m` rows x `2^initial_k` columns.
    pub initial_log_m: usize,
    pub initial_k: usize,
    /// Recursive levels `t = 0..recursive_steps`: `2^log_dims[t]` rows x `2^ks[t]` columns.
    pub log_dims: Vec<usize>,
    pub ks: Vec<usize>,
    pub num_queries: usize,
}

impl LigeritoConfig {
    /// Plan balanced dimensions for any `log_size` (typically 8..=28) with
    /// 120-bit provable UDR security.
    pub fn for_log_size(log_size: usize) -> Self {
        Self::for_log_size_with_queries(log_size, LIGERITO_QUERIES_120BIT)
    }

    pub fn for_log_size_with_queries(log_size: usize, num_queries: usize) -> Self {
        assert!(log_size >= 6, "Ligerito log_size must be >= 6");
        assert!(
            log_size <= LIGERITO_MAX_LOG_SIZE,
            "Ligerito log_size {log_size} exceeds LIGERITO_MAX_LOG_SIZE ({LIGERITO_MAX_LOG_SIZE})"
        );
        // Choose `initial_k` so Level-0 Merkle tree memory, NTT coset size, and proof size
        // stay balanced across scales: avoid 8x Merkle leaf blowup at `log_size = 22..=23` under rate 1/8.
        let initial_k = if log_size >= 24 {
            6 // 64 Gf128s = 1024 B/row
        } else if log_size >= 22 {
            5 // 32 Gf128s = 512 B/row
        } else if log_size >= 14 {
            3 // 8 Gf128s = 128 B/row (optimal proof-size sweet spot for M2 <= 300 KiB)
        } else {
            3.min(log_size - 3)
        };
        let initial_log_m = log_size - initial_k;

        // Recursively fold by 4 variables per step (`16` columns = 256 B/row)
        // until the remaining vector `yr` has length <= 16 (`log <= 4`).
        let mut log_dims = Vec::new();
        let mut ks = Vec::new();
        let mut cur = initial_log_m;
        loop {
            if cur <= 4 {
                let k = (cur / 2).max(1);
                let next_m = cur - k;
                log_dims.push(next_m);
                ks.push(k);
                break;
            }
            let k = 4.min(cur - 4);
            let next_m = cur - k;
            log_dims.push(next_m);
            ks.push(k);
            cur = next_m;
            if cur <= 4 {
                break;
            }
        }

        Self {
            log_size,
            initial_log_m,
            initial_k,
            log_dims,
            ks,
            num_queries,
        }
    }

    /// Plan balanced ZK-Ligerito dimensions for `log_size >= LIGERITO_ZK_MIN_LOG_SIZE` with `m_0 >= 512`
    /// (`>= 2 * LIGERITO_ZK_BLIND_ROWS`) and `m_last > recursive_steps * Q` for full 120-bit ZK.
    pub fn for_log_size_zk(log_size: usize) -> Self {
        Self::for_log_size_zk_with_queries(log_size, LIGERITO_QUERIES_120BIT)
    }

    pub fn for_log_size_zk_with_queries(log_size: usize, num_queries: usize) -> Self {
        assert!(
            log_size >= LIGERITO_ZK_MIN_LOG_SIZE,
            "ZK-Ligerito log_size must be >= {LIGERITO_ZK_MIN_LOG_SIZE}"
        );
        assert!(
            log_size <= LIGERITO_MAX_LOG_SIZE,
            "ZK-Ligerito log_size {log_size} exceeds LIGERITO_MAX_LOG_SIZE ({LIGERITO_MAX_LOG_SIZE})"
        );
        // DP-optimal `(initial_k, target_last, ks)` for rate 1/8 + Grover PQ 128-bit (`Q = 146`):
        // - Keep `initial_k = 6, target_last = 10` for `log_size >= 24` to protect streaming RAM.
        // - Keep `initial_k = 5` for `log_size == 22..=23` to avoid 8x Merkle leaf blowup.
        // - For `log_size <= 21`, pick `k0` and balanced 3/4-bit folds down to `target_last = 8`
        //   (saves 4.5–15 KiB and drops 1 recursive level at `log_size == 16`).
        let initial_k = if log_size >= 24 {
            6
        } else if log_size >= 22 {
            5
        } else if log_size >= 18 || log_size == 15 || log_size == 16 {
            4
        } else if log_size == 17 || log_size == 14 || log_size == 13 {
            3
        } else {
            2
        };
        let initial_log_m = log_size - initial_k; // always >= 9
        let target_last = if log_size <= 23 { 8 } else { 10 };

        let rem = initial_log_m - target_last;
        let steps = (rem + 3) / 4;
        let base = rem / steps;
        let extra = rem % steps;
        let mut log_dims = Vec::with_capacity(steps);
        let mut ks = Vec::with_capacity(steps);
        let mut cur = initial_log_m;
        for s in 0..steps {
            let k = base + usize::from(s < extra);
            let next_m = cur - k;
            log_dims.push(next_m);
            ks.push(k);
            cur = next_m;
        }

        Self {
            log_size,
            initial_log_m,
            initial_k,
            log_dims,
            ks,
            num_queries,
        }
    }

    pub fn recursive_steps(&self) -> usize {
        self.log_dims.len()
    }

    pub fn is_valid(&self) -> bool {
        if self.log_size < LIGERITO_MIN_LOG_SIZE
            || self.log_size > LIGERITO_MAX_LOG_SIZE
            || self.initial_k == 0
        {
            return false;
        }
        if self.initial_log_m.checked_add(self.initial_k) != Some(self.log_size) {
            return false;
        }
        if self
            .initial_log_m
            .checked_add(LIGERITO_LOG_INV_RATE)
            .map_or(true, |b| b > 30)
        {
            return false;
        }
        if self.log_dims.is_empty() || self.log_dims.len() != self.ks.len() {
            return false;
        }
        let mut expected = self.initial_log_m;
        for (&lm, &k) in self.log_dims.iter().zip(&self.ks) {
            if k == 0 || lm.checked_add(k) != Some(expected) {
                return false;
            }
            expected = lm;
        }
        self.num_queries > 0
    }

    /// Bind all Ligerito shape and security parameters into the Fiat–Shamir transcript.
    pub fn absorb_into(&self, transcript: &mut Transcript) {
        transcript.absorb_u64(b"ligerito-cfg-log-size", self.log_size as u64);
        transcript.absorb_u64(b"ligerito-cfg-init-m", self.initial_log_m as u64);
        transcript.absorb_u64(b"ligerito-cfg-init-k", self.initial_k as u64);
        transcript.absorb_u64(b"ligerito-cfg-queries", self.num_queries as u64);
        transcript.absorb_u64(b"ligerito-cfg-inv-rate", LIGERITO_LOG_INV_RATE as u64);
        transcript.absorb_u64(b"ligerito-cfg-pow-bits", LIGERITO_POW_BITS as u64);
        transcript.absorb_u64(b"ligerito-cfg-steps", self.log_dims.len() as u64);
        for (&lm, &k) in self.log_dims.iter().zip(&self.ks) {
            transcript.absorb_u64(b"ligerito-cfg-step", ((lm as u64) << 32) | (k as u64));
        }
    }
}

/// Public commitment root (32-byte SHA-256 Merkle root).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LigeritoCommitment {
    pub root: Hash,
    pub log_size: usize,
}

/// Codeword size threshold (in `Gf128` elements) above which Level 0 uses streaming
/// column-group NTT + incremental SHA-256 leaf hashing and drops the 8x codeword buffer
/// immediately after committing (`1 << 25` elems = 512 MiB codeword, active for `log_size >= 23`).
const LIGERITO_STREAMING_THRESHOLD_ELEMS: usize = 1usize << 25;

/// Prover state retained between Step 1 (Commit) and Step 7 (Open).
///
/// When codeword size is `<= LIGERITO_STREAMING_THRESHOLD_ELEMS` (2 GiB), retains the Level-0
/// encoded codeword column-major (`cols = Some(...)`). Above the threshold, `cols` is `None`
/// and the `Q` queried rows are recomputed directly from `poly` in parallel during opening.
#[derive(Clone)]
pub struct LigeritoProverState {
    pub config: LigeritoConfig,
    pub rs0: BinaryRsCode,
    /// Optional column-major encoded codeword: `n_0` columns of `8 * m_0` elements.
    cols: Option<Vec<Gf128>>,
    num_rows: usize,
    num_cols: usize,
    flip_rows: bool,
    tree: Option<MerkleTree>,
    #[cfg(feature = "cuda")]
    pub(crate) gpu_commit: Option<std::sync::Arc<crate::gpu::GpuCommit>>,
}

impl LigeritoProverState {
    #[inline]
    pub fn commitment(&self) -> LigeritoCommitment {
        LigeritoCommitment {
            root: self.root(),
            log_size: self.config.log_size,
        }
    }

    #[inline]
    fn root(&self) -> Hash {
        #[cfg(feature = "cuda")]
        if let Some(ref gpu) = self.gpu_commit {
            return gpu.root();
        }
        self.tree
            .as_ref()
            .expect("tree or gpu_commit present")
            .root()
    }

    fn prove_merkle(&self, queries: &[usize]) -> PrunedMerkleProof {
        #[cfg(feature = "cuda")]
        if let Some(ref gpu) = self.gpu_commit {
            return gpu.prove_merkle(queries);
        }
        self.tree
            .as_ref()
            .expect("tree or gpu_commit present")
            .prove(queries)
    }

    fn extract_rows(&self, poly: &[Gf128], queries: &[usize]) -> Vec<Vec<Gf128>> {
        #[cfg(feature = "cuda")]
        if let Some(ref gpu) = self.gpu_commit {
            return gpu.extract_rows(&self.rs0, queries);
        }
        if let Some(ref cols) = self.cols {
            return queries
                .iter()
                .map(|&q| {
                    let mut out = Vec::with_capacity(self.num_cols);
                    for c in 0..self.num_cols {
                        out.push(cols[c * self.num_rows + q]);
                    }
                    out
                })
                .collect();
        }
        extract_queried_rows_streaming(
            poly,
            self.rs0.msg_len(),
            self.num_cols,
            &self.rs0,
            self.flip_rows,
            queries,
        )
    }
}

/// Recompute ONLY the `queries.len()` queried codeword rows from `poly` (`m x n` row-major)
/// without materializing the `4 * m * n` encoded codeword in RAM!
///
/// Uses tiled sequential column-group transposes (`G = 4`, all `num_cosets` in parallel = 16
/// parallel NTTs) to avoid strided cache/TLB thrashing while keeping transient RAM at `<= 0.25 * poly`.
fn extract_queried_rows_streaming(
    poly: &[Gf128],
    m: usize,
    n: usize,
    rs: &BinaryRsCode,
    flip_rows: bool,
    queries: &[usize],
) -> Vec<Vec<Gf128>> {
    let block = rs.block_len();
    let num_cosets = block / m;
    let row_mask = if flip_rows { m - 1 } else { 0 };
    let num_q = queries.len();

    let group_cols = if n % 4 == 0 { 4 } else { n };
    let mut work_buf: Vec<Gf128> = Vec::with_capacity(group_cols * block);
    unsafe {
        work_buf.set_len(group_cols * block);
    }

    struct BufPtr(*mut Gf128);
    unsafe impl Send for BufPtr {}
    unsafe impl Sync for BufPtr {}

    // Partition queries by coset and sort ascending once so each coset runs a query-pruned NTT!
    let mut coset_queries: Vec<Vec<usize>> = vec![Vec::new(); num_cosets];
    for &q in queries {
        coset_queries[q / m].push(q % m);
    }
    for cq in &mut coset_queries {
        cq.sort_unstable();
        cq.dedup();
    }

    let mut rows = vec![vec![Gf128::ZERO; n]; num_q];
    for c0 in (0..n).step_by(group_cols) {
        // 1. Tiled sequential transpose of `poly[r, c0..c0+group_cols]` into coset 0.
        const TILE_ROWS: usize = 1024;
        let dst_ptr = BufPtr(work_buf.as_mut_ptr());
        poly.par_chunks(TILE_ROWS * n)
            .enumerate()
            .for_each(|(tile_idx, tile)| {
                let r0 = tile_idx * TILE_ROWS;
                let base_ptr = (&dst_ptr).0;
                for (i, row) in tile.chunks_exact(n).enumerate() {
                    let dst_row = (r0 + i) ^ row_mask;
                    let src = &row[c0..c0 + group_cols];
                    for (g, &v) in src.iter().enumerate() {
                        // SAFETY: unique index `g * block + dst_row` per (tile, i, g).
                        unsafe {
                            *base_ptr.add(g * block + dst_row) = v;
                        }
                    }
                }
            });

        // 2. Replicate coset 0 into cosets 1..num_cosets in parallel per column (skipping empty cosets!).
        work_buf.par_chunks_mut(block).for_each(|col| {
            for coset in 1..num_cosets {
                if !coset_queries[coset].is_empty() {
                    col.copy_within(0..m, coset * m);
                }
            }
        });

        // 3. Query-pruned encode across all `group_cols * num_cosets` (16) cosets in parallel!
        work_buf
            .par_chunks_mut(m)
            .enumerate()
            .for_each(|(idx, coset_buf)| {
                let coset_idx = idx % num_cosets;
                rs.ntt_coset_pruned_queries(coset_buf, coset_idx, &coset_queries[coset_idx]);
            });

        // 4. Extract queried codeword rows for columns `c0..c0+group_cols`.
        for (qi, &q) in queries.iter().enumerate() {
            for g in 0..group_cols {
                rows[qi][c0 + g] = work_buf[g * block + q];
            }
        }
    }
    rows
}

/// Streaming low-RAM Level-0 commit: processes `group_cols = 4` columns across all 4 cosets
/// simultaneously (`4 * 4 = 16` parallel NTTs saturating multi-core CPUs!) and feeds each
/// 64-byte column chunk into each leaf's incremental SHA-256 state directly inside `MerkleTree`.
///
/// Peak extra RAM: `4 * block * 16 B` (`0.25 * poly` for `n = 64`), and `0 B` retained!
fn commit_matrix_streaming(
    poly: &[Gf128],
    m: usize,
    n: usize,
    rs: &BinaryRsCode,
    flip_rows: bool,
) -> MerkleTree {
    let block = rs.block_len();
    let num_cosets = block / m;
    debug_assert_eq!(poly.len(), m * n);
    debug_assert_eq!(rs.msg_len(), m);
    debug_assert!(n >= 4 && n % 4 == 0);

    #[cfg(feature = "cuda")]
    if let Some(tree) = crate::gpu::commit_matrix_streaming_cuda(poly, m, n, rs, flip_rows) {
        return tree;
    }

    let t0 = std::time::Instant::now();
    let row_mask = if flip_rows { m - 1 } else { 0 };
    const GROUP_COLS: usize = 4;
    let chunk_bytes = GROUP_COLS * 16; // 64 bytes = exact 1 SHA-256 block!
    let total_row_bytes = n * 16;

    struct BufPtr(*mut Gf128);
    unsafe impl Send for BufPtr {}
    unsafe impl Sync for BufPtr {}

    MerkleTree::build_with_leaf_buf(block, |all_leaves| {
        all_leaves.par_chunks_mut(4096).for_each(sha256_stream_init);

        let mut work_buf: Vec<Gf128> = Vec::with_capacity(GROUP_COLS * block);
        unsafe {
            work_buf.set_len(GROUP_COLS * block);
        }

        for c0 in (0..n).step_by(GROUP_COLS) {
            // 1. Tiled sequential transpose of `poly[r, c0..c0+4]` into coset 0 of `work_buf`.
            const TILE_ROWS: usize = 1024;
            let dst_ptr = BufPtr(work_buf.as_mut_ptr());
            poly.par_chunks(TILE_ROWS * n)
                .enumerate()
                .for_each(|(tile_idx, tile)| {
                    let r0 = tile_idx * TILE_ROWS;
                    let base_ptr = (&dst_ptr).0;
                    for (i, row) in tile.chunks_exact(n).enumerate() {
                        let dst_row = (r0 + i) ^ row_mask;
                        let src = &row[c0..c0 + GROUP_COLS];
                        unsafe {
                            *base_ptr.add(0 * block + dst_row) = src[0];
                            *base_ptr.add(1 * block + dst_row) = src[1];
                            *base_ptr.add(2 * block + dst_row) = src[2];
                            *base_ptr.add(3 * block + dst_row) = src[3];
                        }
                    }
                });

            // 2. Replicate coset 0 into cosets 1..num_cosets in parallel per column.
            work_buf.par_chunks_mut(block).for_each(|col| {
                for coset in 1..num_cosets {
                    col.copy_within(0..m, coset * m);
                }
            });

            // 3. Encode ALL `GROUP_COLS * num_cosets` (16) cosets in parallel!
            work_buf
                .par_chunks_mut(m)
                .enumerate()
                .for_each(|(idx, coset_buf)| {
                    rs.ntt_coset_slice(coset_buf, idx % num_cosets);
                });

            // 4. Stream-compress 64 bytes per leaf across ALL `block` leaves in stack-buffered tiles!
            const TILE_H: usize = 256;
            all_leaves
                .par_chunks_mut(TILE_H)
                .enumerate()
                .for_each(|(ti, st_chunk)| {
                    let r0 = ti * TILE_H;
                    let rows = st_chunk.len();
                    let mut row_tile = [Gf128::ZERO; TILE_H * GROUP_COLS];
                    let s0 = &work_buf[0 * block + r0..0 * block + r0 + rows];
                    let s1 = &work_buf[1 * block + r0..1 * block + r0 + rows];
                    let s2 = &work_buf[2 * block + r0..2 * block + r0 + rows];
                    let s3 = &work_buf[3 * block + r0..3 * block + r0 + rows];
                    for i in 0..rows {
                        row_tile[i * 4] = s0[i];
                        row_tile[i * 4 + 1] = s1[i];
                        row_tile[i * 4 + 2] = s2[i];
                        row_tile[i * 4 + 3] = s3[i];
                    }
                    sha256_stream_update_batch(
                        st_chunk,
                        bytemuck::cast_slice(&row_tile[..rows * GROUP_COLS]),
                        chunk_bytes,
                    );
                });
        }

        // 5. Finalize SHA-256 padding block in-place for all `block` leaves.
        all_leaves
            .par_chunks_mut(2048)
            .for_each(|st_chunk| sha256_stream_finalize_batch(st_chunk, total_row_bytes));

        drop(work_buf);
    })
    .tap_profile(m, n, GROUP_COLS * num_cosets, t0)
}

trait MerkleProfileExt: Sized {
    fn tap_profile(self, m: usize, n: usize, group_cols: usize, t0: std::time::Instant) -> Self {
        if std::env::var_os("MAGNETAR_PROFILE_LIGERITO").is_some() && m >= 16384 {
            eprintln!(
                "  ligerito streaming commit ({m}x{n}, buf={} MiB): {:.1}ms",
                (group_cols * m * 16) / (1024 * 1024),
                t0.elapsed().as_secs_f64() * 1000.0,
            );
        }
        self
    }
}
impl MerkleProfileExt for MerkleTree {}

#[derive(Clone, Debug)]
pub struct LevelProof {
    pub pow_nonce: u64,
    pub opened_rows: Vec<Vec<Gf128>>,
    pub merkle_proof: PrunedMerkleProof,
}

impl Serialize for LevelProof {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeTuple;
        let num_rows = u16::try_from(self.opened_rows.len())
            .map_err(|_| serde::ser::Error::custom("LevelProof num_rows exceeds u16::MAX"))?;
        let row_len_usize = self.opened_rows.first().map_or(0, Vec::len);
        let row_len = u16::try_from(row_len_usize)
            .map_err(|_| serde::ser::Error::custom("LevelProof row_len exceeds u16::MAX"))?;
        for r in &self.opened_rows {
            if r.len() != row_len_usize {
                return Err(serde::ser::Error::custom(
                    "LevelProof opened_rows must be rectangular",
                ));
            }
        }
        let flat_len = self.opened_rows.len() * row_len_usize;
        let mut tup = serializer.serialize_tuple(4 + flat_len)?;
        tup.serialize_element(&self.pow_nonce)?;
        tup.serialize_element(&num_rows)?;
        tup.serialize_element(&row_len)?;
        for r in &self.opened_rows {
            for elem in r {
                tup.serialize_element(elem)?;
            }
        }
        tup.serialize_element(&self.merkle_proof)?;
        tup.end()
    }
}

impl<'de> Deserialize<'de> for LevelProof {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct LevelProofVisitor;
        impl<'de> serde::de::Visitor<'de> for LevelProofVisitor {
            type Value = LevelProof;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a compact LevelProof")
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                let pow_nonce: u64 = seq
                    .next_element()?
                    .ok_or_else(|| serde::de::Error::invalid_length(0, &self))?;
                let num_rows: u16 = seq
                    .next_element()?
                    .ok_or_else(|| serde::de::Error::invalid_length(1, &self))?;
                let row_len: u16 = seq
                    .next_element()?
                    .ok_or_else(|| serde::de::Error::invalid_length(2, &self))?;
                let nr = num_rows as usize;
                let rl = row_len as usize;
                if nr > 4096 {
                    return Err(serde::de::Error::custom("LevelProof num_rows exceeds 4096"));
                }
                let mut opened_rows = Vec::with_capacity(nr);
                for r in 0..nr {
                    let mut row = Vec::with_capacity(rl);
                    for c in 0..rl {
                        let elem: Gf128 = seq.next_element()?.ok_or_else(|| {
                            serde::de::Error::invalid_length(3 + r * rl + c, &self)
                        })?;
                        row.push(elem);
                    }
                    opened_rows.push(row);
                }
                let merkle_proof: PrunedMerkleProof = seq
                    .next_element()?
                    .ok_or_else(|| serde::de::Error::invalid_length(3 + nr * rl, &self))?;
                Ok(LevelProof {
                    pow_nonce,
                    opened_rows,
                    merkle_proof,
                })
            }
        }
        deserializer.deserialize_tuple(usize::MAX, LevelProofVisitor)
    }
}

/// Complete multilinear evaluation proof for `P_tilde(point) = value`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LigeritoProof {
    pub config: LigeritoConfig,
    /// `initial_k` rounds of rank-1 column sumcheck binding `r_col` -> `rho_0`.
    pub col_eval_rounds: Vec<RoundPoly>,
    /// Recursive commitments `cm_1 .. cm_{steps}`.
    pub recursive_commitments: Vec<Hash>,
    /// Level 0 Ligero query proof.
    pub initial_proof: LevelProof,
    /// Claimed inner product `s_0` for Level 0 queries.
    pub initial_s: Gf128,
    /// Recursive level query proofs (`steps - 1` of them).
    pub recursive_proofs: Vec<LevelProof>,
    /// Claimed inner products `s_t` for recursive levels (`steps - 1`).
    pub recursive_s: Vec<Gf128>,
    /// All recursive sumcheck rounds concatenated across `steps` levels.
    pub sumcheck_rounds: Vec<RoundPoly>,
    /// Final small folded message `yr`.
    pub yr: Vec<Gf128>,
    /// Final Ligero query proof on the last committed level.
    pub final_proof: LevelProof,
}

/// Commit a row-contiguous matrix `poly` (`m * n` elements) by RS-encoding its
/// `n` columns to length `8 * m` and Merkle-committing the `8 * m` rows.
/// Uses GPU-resident `GpuCommit` when available to avoid multi-MiB D2H transfers
/// on recursive Ligerito levels!
enum CommittedLevel {
    #[cfg(feature = "cuda")]
    Gpu(crate::gpu::GpuCommit),
    Cpu {
        cols: Vec<Gf128>,
        rows: usize,
        tree: MerkleTree,
    },
}

impl CommittedLevel {
    #[inline]
    fn commit(poly: &[Gf128], m: usize, n: usize, rs: &BinaryRsCode) -> Self {
        #[cfg(feature = "cuda")]
        if let Some(gpu) = crate::gpu::commit_matrix_resident_cuda(poly, m, n, rs, false, false) {
            return Self::Gpu(gpu);
        }
        let (cols, rows, tree) = commit_matrix(poly, m, n, rs);
        Self::Cpu { cols, rows, tree }
    }

    #[inline]
    fn root(&self) -> Hash {
        match self {
            #[cfg(feature = "cuda")]
            Self::Gpu(g) => g.root(),
            Self::Cpu { tree, .. } => tree.root(),
        }
    }

    #[inline]
    fn num_rows(&self) -> usize {
        match self {
            #[cfg(feature = "cuda")]
            Self::Gpu(g) => g.num_leaves(),
            Self::Cpu { rows, .. } => *rows,
        }
    }

    fn extract_rows(
        &self,
        #[cfg_attr(not(feature = "cuda"), allow(unused_variables))] rs: &BinaryRsCode,
        n_cols: usize,
        queries: &[usize],
    ) -> Vec<Vec<Gf128>> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Gpu(g) => g.extract_rows(rs, queries),
            Self::Cpu { cols, rows, .. } => queries
                .iter()
                .map(|&q| (0..n_cols).map(|c| cols[c * (*rows) + q]).collect())
                .collect(),
        }
    }

    fn prove_merkle(&self, queries: &[usize]) -> PrunedMerkleProof {
        match self {
            #[cfg(feature = "cuda")]
            Self::Gpu(g) => g.prove_merkle(queries),
            Self::Cpu { tree, .. } => tree.prove(queries),
        }
    }
}

/// Commit a row-contiguous matrix `poly` (`m * n` elements) by RS-encoding its
/// `n` columns to length `4 * m` and Merkle-committing the `4 * m` rows.
/// When `flip_rows == true`, physical row `r` comes from logical row `(m - 1) ^ r`.
fn commit_matrix(
    poly: &[Gf128],
    m: usize,
    n: usize,
    rs: &BinaryRsCode,
) -> (Vec<Gf128>, usize, MerkleTree) {
    commit_matrix_opt(poly, m, n, rs, false)
}

fn commit_matrix_opt(
    poly: &[Gf128],
    m: usize,
    n: usize,
    rs: &BinaryRsCode,
    flip_rows: bool,
) -> (Vec<Gf128>, usize, MerkleTree) {
    let block = rs.block_len();
    debug_assert_eq!(poly.len(), m * n);
    debug_assert_eq!(rs.msg_len(), m);
    let row_mask = if flip_rows { m - 1 } else { 0 };

    #[cfg(feature = "cuda")]
    if let Some(res) = crate::gpu::commit_matrix_opt_cuda(poly, m, n, rs, flip_rows) {
        return res;
    }

    let t_alloc = std::time::Instant::now();
    // Allocate uninitialized column-major encoded buffer (every element is overwritten
    // in steps 1 & 2 below in parallel before any read — avoids single-threaded 2 GiB memset!).
    let total_elems = n * block;
    let mut cols: Vec<Gf128> = Vec::with_capacity(total_elems);
    unsafe {
        cols.set_len(total_elems);
    }
    let alloc_ms = t_alloc.elapsed().as_secs_f64() * 1000.0;

    let t_ntt = std::time::Instant::now();
    // 1. Tiled transpose `poly` (m x n row-major) into coset 0 of each column (sequential reads!).
    const TILE_ROWS: usize = 1024;
    struct ColsPtr(*mut Gf128);
    unsafe impl Send for ColsPtr {}
    unsafe impl Sync for ColsPtr {}
    let dst_ptr = ColsPtr(cols.as_mut_ptr());
    poly.par_chunks(TILE_ROWS * n)
        .enumerate()
        .for_each(|(tile_idx, tile)| {
            let r0 = tile_idx * TILE_ROWS;
            let p = &dst_ptr;
            let base_ptr = p.0;
            for (i, row) in tile.chunks_exact(n).enumerate() {
                let dst_row = (r0 + i) ^ row_mask;
                for (c, &v) in row.iter().enumerate() {
                    // SAFETY: each (tile, i, c) writes a unique index `c * block + dst_row`.
                    unsafe {
                        *base_ptr.add(c * block + dst_row) = v;
                    }
                }
            }
        });

    // 2. Replicate coset 0 into cosets 1..4 in parallel per column.
    let num_cosets = block / m;
    cols.par_chunks_mut(block).for_each(|col| {
        for coset in 1..num_cosets {
            col.copy_within(0..m, coset * m);
        }
    });

    // 3. Encode ALL `n * num_cosets` cosets in parallel (4x finer work-stealing granularity,
    //    eliminating E-core tail latency on heterogeneous Apple Silicon!).
    cols.par_chunks_mut(m)
        .enumerate()
        .for_each(|(idx, coset_buf)| {
            let coset_idx = idx % num_cosets;
            rs.ntt_coset_slice(coset_buf, coset_idx);
        });
    let ntt_ms = t_ntt.elapsed().as_secs_f64() * 1000.0;

    let t_merkle = std::time::Instant::now();
    // Hash rows in cache-friendly tiles of 256 rows directly into the Merkle tree leaves!
    let tree = MerkleTree::build_with(block, |r0, out_hashes| {
        let rows = out_hashes.len();
        let mut tile_buf: Vec<Gf128> = Vec::with_capacity(rows * n);
        // SAFETY: Every `[i * n + c]` slot is overwritten immediately below before `hash_leaf_batch`.
        unsafe {
            tile_buf.set_len(rows * n);
        }
        for c in 0..n {
            let src = &cols[c * block + r0..c * block + r0 + rows];
            for (i, &v) in src.iter().enumerate() {
                tile_buf[i * n + c] = v;
            }
        }
        hash_leaf_batch(bytemuck::cast_slice(&tile_buf), n * 16, out_hashes);
    });
    let merkle_ms = t_merkle.elapsed().as_secs_f64() * 1000.0;
    if std::env::var_os("MAGNETAR_PROFILE_LIGERITO").is_some() && m >= 16384 {
        eprintln!(
            "  ligerito commit ({m}x{n}, cw={} MiB): alloc={alloc_ms:.1}ms ntt={ntt_ms:.1}ms merkle={merkle_ms:.1}ms",
            (n * block * 16) / (1024 * 1024)
        );
    }

    (cols, block, tree)
}

/// Commit to a multilinear polynomial `poly` of `2^log_size` `Gf128` elements.
pub fn commit(poly: &[Gf128]) -> Result<LigeritoProverState, LigeritoError> {
    assert!(poly.len().is_power_of_two());
    let log_size = poly.len().trailing_zeros() as usize;
    let config = LigeritoConfig::for_log_size(log_size);
    commit_with_config(poly, config)
}

pub fn commit_with_config(
    poly: &[Gf128],
    config: LigeritoConfig,
) -> Result<LigeritoProverState, LigeritoError> {
    commit_with_config_and_threshold(poly, config, LIGERITO_STREAMING_THRESHOLD_ELEMS)
}

fn commit_with_config_and_threshold(
    poly: &[Gf128],
    config: LigeritoConfig,
    streaming_threshold_elems: usize,
) -> Result<LigeritoProverState, LigeritoError> {
    if poly.len() != 1usize << config.log_size {
        return Err(LigeritoError::LengthMismatch {
            actual: poly.len(),
            expected_log: config.log_size,
        });
    }
    let m0 = 1usize << config.initial_log_m;
    let n0 = 1usize << config.initial_k;
    let rs0 = BinaryRsCode::new(
        config.initial_log_m,
        config.initial_log_m + LIGERITO_LOG_INV_RATE,
    );
    let block0 = rs0.block_len();
    #[cfg(feature = "cuda")]
    if let Some(gpu) = crate::gpu::commit_matrix_resident_cuda(poly, m0, n0, &rs0, false, true) {
        return Ok(LigeritoProverState {
            config,
            rs0,
            cols: None,
            num_rows: block0,
            num_cols: n0,
            flip_rows: false,
            tree: None,
            gpu_commit: Some(std::sync::Arc::new(gpu)),
        });
    }
    let (cols, tree) = if n0 * block0 > streaming_threshold_elems && n0 >= 4 && n0 % 4 == 0 {
        (None, commit_matrix_streaming(poly, m0, n0, &rs0, false))
    } else {
        let (c, _, t) = commit_matrix(poly, m0, n0, &rs0);
        (Some(c), t)
    };
    Ok(LigeritoProverState {
        config,
        rs0,
        cols,
        num_rows: block0,
        num_cols: n0,
        flip_rows: false,
        tree: Some(tree),
        #[cfg(feature = "cuda")]
        gpu_commit: None,
    })
}

/// Induce the length-`2^log_m` batched generator vector `b` and inner product `s`
/// using independent random query weights `alphas[0..Q]` (error `2^(-128)` per level!):
/// `b[i] = sum_{t=0}^{Q-1} alphas[t] * G[queries[t], i]`,
/// `s    = sum_{t=0}^{Q-1} alphas[t] * <opened_rows[t], eq(rho)>`.
fn induce_sumcheck_poly(
    rs: &BinaryRsCode,
    opened_rows: &[Vec<Gf128>],
    rho: &[Gf128],
    queries: &[usize],
    alphas: &[Gf128],
) -> (Vec<Gf128>, Gf128) {
    let m = rs.msg_len();
    let eq_rho = eq_table(rho);
    debug_assert_eq!(queries.len(), alphas.len());
    debug_assert_eq!(opened_rows.len(), alphas.len());

    // Compute `s = sum_t alphas[t] * <opened_rows[t], eq_rho>`
    let mut s = Gf128::ZERO;
    for (row, &at) in opened_rows.iter().zip(alphas) {
        s += at * Gf128::dot(row, &eq_rho);
    }

    // Compute `b[i] = sum_t alphas[t] * prod_{j=0}^{log_m-1} (1, a_t[j])[i_j]`
    let log_m = rs.log_msg;
    let b = if m >= 4096 {
        // Split each query's `log_m` variables into low `half_b` and high `log_m - half_b`
        // so we parallelize across chunks of `b` with zero contention!
        let lo_bits = log_m / 2;
        let hi_bits = log_m - lo_bits;
        let lo_len = 1usize << lo_bits;
        let hi_len = 1usize << hi_bits;

        let query_factors: Vec<(Vec<Gf128>, Vec<Gf128>)> = queries
            .iter()
            .zip(alphas)
            .map(|(&q, &at)| {
                let a = rs.subspace_evals(q);
                let lo = tensor_1_a(&a[..lo_bits], Gf128::ONE);
                let hi = tensor_1_a(&a[lo_bits..], at);
                (lo, hi)
            })
            .collect();

        let mut b = vec![Gf128::ZERO; m];
        b.par_chunks_mut(lo_len)
            .enumerate()
            .for_each(|(hi_idx, slice)| {
                for (lo_vec, hi_vec) in &query_factors {
                    let h = hi_vec[hi_idx];
                    Gf128::axpy_slice(slice, lo_vec, h);
                }
            });
        let _ = hi_len;
        b
    } else {
        let mut b = vec![Gf128::ZERO; m];
        for (&q, &at) in queries.iter().zip(alphas) {
            let a = rs.subspace_evals(q);
            let row = tensor_1_a(&a, at);
            Gf128::xor_assign_slice(&mut b, &row);
        }
        b
    };

    (b, s)
}

/// Build `scale * bigotimes_{j=0}^{k-1} (1, a[j])` (LSB-first: `a[0]` is bit 0).
fn tensor_1_a(a: &[Gf128], scale: Gf128) -> Vec<Gf128> {
    let mut out = vec![Gf128::ZERO; 1usize << a.len()];
    out[0] = scale;
    for (bit, &aj) in a.iter().enumerate() {
        let half = 1usize << bit;
        for i in 0..half {
            out[i + half] = out[i] * aj;
        }
    }
    out
}

/// Open a committed polynomial `poly` at an arbitrary multilinear point `point`
/// (`point[0]` is LSB, matching `mle_eval`).
///
/// Consumes `state` so the Level-0 Merkle tree/codeword is freed immediately after
/// Level-0 queries are extracted!
pub fn open_multilinear(
    state: LigeritoProverState,
    poly: &[Gf128],
    point: &[Gf128],
    value: Gf128,
    transcript: &mut Transcript,
) -> Result<LigeritoProof, LigeritoError> {
    open_multilinear_inner(Some(state), None, poly, point, value, transcript)
}

/// Borrowed variant of [`open_multilinear`] for reusable commitments (e.g., `CommittedRom`),
/// avoiding cloning `LigeritoProverState`!
pub fn open_multilinear_ref(
    state: &LigeritoProverState,
    poly: &[Gf128],
    point: &[Gf128],
    value: Gf128,
    transcript: &mut Transcript,
) -> Result<LigeritoProof, LigeritoError> {
    open_multilinear_inner(None, Some(state), poly, point, value, transcript)
}

fn open_multilinear_inner(
    mut owned_state: Option<LigeritoProverState>,
    ref_state: Option<&LigeritoProverState>,
    poly: &[Gf128],
    point: &[Gf128],
    value: Gf128,
    transcript: &mut Transcript,
) -> Result<LigeritoProof, LigeritoError> {
    let state_ref = owned_state.as_ref().or(ref_state).unwrap();
    let cfg = state_ref.config.clone();
    if poly.len() != 1usize << cfg.log_size {
        return Err(LigeritoError::LengthMismatch {
            actual: poly.len(),
            expected_log: cfg.log_size,
        });
    }
    if point.len() != cfg.log_size {
        return Err(LigeritoError::PointMismatch {
            actual: point.len(),
            expected: cfg.log_size,
        });
    }

    let m0 = 1usize << cfg.initial_log_m;
    let n0 = 1usize << cfg.initial_k;
    let (r_col, r_row) = point.split_at(cfg.initial_k);

    // Absorb config, commitment, point, and claimed value into transcript.
    cfg.absorb_into(transcript);
    let cm0 = state_ref.root();
    transcript.absorb_hash(b"ligerito-cm0", &cm0);
    transcript.absorb_gf128_slice(b"ligerito-point", point);
    transcript.absorb_gf128(b"ligerito-value", value);

    // Step 1: Compute `u[col] = sum_row poly[row * n0 + col] * eq(r_row, row)`
    // in parallel across rows (O(m0 * n0), zero extra full-size buffers!).
    let eq_r_row = eq_table(r_row);
    let u = {
        #[cfg(feature = "cuda")]
        let gpu_u = state_ref
            .gpu_commit
            .as_deref()
            .and_then(|g| g.fold_rows(&eq_r_row));
        #[cfg(not(feature = "cuda"))]
        let gpu_u: Option<Vec<Gf128>> = None;
        gpu_u.unwrap_or_else(|| compute_row_folded_cols(poly, &eq_r_row, m0, n0))
    };

    // Run `initial_k` product sumcheck rounds on `<u, eq(r_col)> = value`.
    let eq_r_col = eq_table(r_col);
    let (col_sc, rho_0, u_at_rho0, _eq_col_at_rho0) =
        prove_product2(u, eq_r_col, cfg.initial_k, transcript);

    // Step 2: Compute `v_1[row] = sum_col poly[row * n0 + col] * eq(rho_0, col)`.
    let eq_rho0 = eq_table(&rho_0);
    let mut v: Vec<Gf128> = {
        #[cfg(feature = "cuda")]
        let gpu_v = state_ref
            .gpu_commit
            .as_deref()
            .and_then(|g| g.fold_cols(&eq_rho0));
        #[cfg(not(feature = "cuda"))]
        let gpu_v: Option<Vec<Gf128>> = None;
        if let Some(gv) = gpu_v {
            gv
        } else {
            let mut v_cpu: Vec<Gf128> = Vec::with_capacity(m0);
            unsafe {
                v_cpu.set_len(m0);
            }
            if m0 >= 2048 {
                v_cpu
                    .par_chunks_mut(1024)
                    .zip(poly.par_chunks(1024 * n0))
                    .for_each(|(vc, pc)| {
                        for (dst, row) in vc.iter_mut().zip(pc.chunks_exact(n0)) {
                            *dst = Gf128::dot(row, &eq_rho0);
                        }
                    });
            } else {
                for (dst, row) in v_cpu.iter_mut().zip(poly.chunks_exact(n0)) {
                    *dst = Gf128::dot(row, &eq_rho0);
                }
            }
            v_cpu
        }
    };

    // Commit `v_1` as Level 1 (`dims[0]`).
    let mut rs_prev = BinaryRsCode::new(cfg.log_dims[0], cfg.log_dims[0] + LIGERITO_LOG_INV_RATE);
    let m1 = 1usize << cfg.log_dims[0];
    let n1 = 1usize << cfg.ks[0];
    let mut level_prev = CommittedLevel::commit(&v, m1, n1, &rs_prev);
    let cm1 = level_prev.root();
    let mut recursive_commitments = vec![cm1];
    transcript.absorb_hash(b"ligerito-cm", &cm1);

    // Step 3: Level-0 Ligero queries + induce `b_0` and `s_0`, then DROP Level-0 state!
    let pow_nonce0 = transcript.grind_pow(LIGERITO_POW_BITS);
    let queries0 = transcript.challenge_distinct_queries(state_ref.num_rows, cfg.num_queries);
    let alphas0 = transcript.challenge_vec(queries0.len());
    let opened_rows0 = state_ref.extract_rows(poly, &queries0);
    let merkle_proof0 = state_ref.prove_merkle(&queries0);
    let (b0, initial_s) =
        induce_sumcheck_poly(&state_ref.rs0, &opened_rows0, &rho_0, &queries0, &alphas0);
    // Free owned Level-0 codeword and Merkle tree right away!
    drop(owned_state.take());

    transcript.absorb_gf128(b"ligerito-s0", initial_s);
    let initial_proof = LevelProof {
        pow_nonce: pow_nonce0,
        opened_rows: opened_rows0,
        merkle_proof: merkle_proof0,
    };

    // Glue residual evaluation claim `<v_1, eq(r_row)> = u_at_rho0` with
    // Level-0 query claim `<v_1, b0> = initial_s` using random `beta0`.
    let beta0 = transcript.challenge_gf128();
    let mut basis = eq_r_row;
    Gf128::axpy_slice(&mut basis, &b0, beta0);
    let _running_claim = u_at_rho0 + beta0 * initial_s;

    // Step 4: Recursive folding levels.
    let steps = cfg.recursive_steps();
    let mut sumcheck_rounds = Vec::new();
    let mut recursive_proofs = Vec::with_capacity(steps.saturating_sub(1));
    let mut recursive_s = Vec::with_capacity(steps.saturating_sub(1));

    for step in 0..steps {
        let (step_rounds, rs_chal) =
            prove_product2_rounds(&mut v, &mut basis, cfg.ks[step], transcript);
        sumcheck_rounds.extend(step_rounds);

        if step == steps - 1 {
            transcript.absorb_gf128_slice(b"ligerito-yr", &v);
            let pow_nonce = transcript.grind_pow(LIGERITO_POW_BITS);
            let queries =
                transcript.challenge_distinct_queries(level_prev.num_rows(), cfg.num_queries);
            let n_cur = 1usize << cfg.ks[step];
            let opened_rows = level_prev.extract_rows(&rs_prev, n_cur, &queries);
            let merkle_proof = level_prev.prove_merkle(&queries);
            drop(level_prev);
            let final_proof = LevelProof {
                pow_nonce,
                opened_rows,
                merkle_proof,
            };
            return Ok(LigeritoProof {
                config: cfg,
                col_eval_rounds: col_sc.rounds,
                recursive_commitments,
                initial_proof,
                initial_s,
                recursive_proofs,
                recursive_s,
                sumcheck_rounds,
                yr: v,
                final_proof,
            });
        }

        // Commit folded `v` as next level `step + 1`.
        let next_rs = BinaryRsCode::new(
            cfg.log_dims[step + 1],
            cfg.log_dims[step + 1] + LIGERITO_LOG_INV_RATE,
        );
        let m_next = 1usize << cfg.log_dims[step + 1];
        let n_next = 1usize << cfg.ks[step + 1];
        let level_next = CommittedLevel::commit(&v, m_next, n_next, &next_rs);
        let cm_next = level_next.root();
        recursive_commitments.push(cm_next);
        transcript.absorb_hash(b"ligerito-cm", &cm_next);

        // Open previous level (`step`).
        let pow_nonce = transcript.grind_pow(LIGERITO_POW_BITS);
        let queries = transcript.challenge_distinct_queries(level_prev.num_rows(), cfg.num_queries);
        let alphas = transcript.challenge_vec(queries.len());
        let n_cur = 1usize << cfg.ks[step];
        let opened_rows = level_prev.extract_rows(&rs_prev, n_cur, &queries);
        let merkle_proof = level_prev.prove_merkle(&queries);
        let (b_step, s_step) =
            induce_sumcheck_poly(&rs_prev, &opened_rows, &rs_chal, &queries, &alphas);
        transcript.absorb_gf128(b"ligerito-s", s_step);
        recursive_proofs.push(LevelProof {
            pow_nonce,
            opened_rows,
            merkle_proof,
        });
        recursive_s.push(s_step);

        let beta = transcript.challenge_gf128();
        Gf128::axpy_slice(&mut basis, &b_step, beta);

        level_prev = level_next;
        rs_prev = next_rs;
    }

    unreachable!()
}

fn compute_row_folded_cols(poly: &[Gf128], eq_r_row: &[Gf128], m0: usize, n0: usize) -> Vec<Gf128> {
    if m0 >= 2048 {
        poly.par_chunks(1024 * n0)
            .zip(eq_r_row.par_chunks(1024))
            .map(|(p_chunk, eq_chunk)| {
                let mut acc = vec![Gf128::ZERO; n0];
                for (row_slice, &w) in p_chunk.chunks_exact(n0).zip(eq_chunk.iter()) {
                    Gf128::axpy_slice(&mut acc, row_slice, w);
                }
                acc
            })
            .reduce(
                || vec![Gf128::ZERO; n0],
                |mut a, b| {
                    Gf128::xor_assign_slice(&mut a, &b);
                    a
                },
            )
    } else {
        let mut acc = vec![Gf128::ZERO; n0];
        for row in 0..m0 {
            let w = eq_r_row[row];
            let row_slice = &poly[row * n0..(row + 1) * n0];
            Gf128::axpy_slice(&mut acc, row_slice, w);
        }
        acc
    }
}

/// Factored representation of the verifier's running basis `B`:
/// - `eq_term`: `(scale, r_row, offset)` representing `scale * eq(r_row[offset..], ·)`
/// - `rows`: list of `(coeff, a_vec, offset)` representing `coeff * bigotimes_{j>=off} (1, a[j])`
struct VerifierBasis {
    eq_scale: Gf128,
    eq_point: Vec<Gf128>,
    eq_off: usize,
    rows: Vec<(Gf128, Vec<Gf128>, usize)>,
}

impl VerifierBasis {
    fn new(r_row: &[Gf128]) -> Self {
        Self {
            eq_scale: Gf128::ONE,
            eq_point: r_row.to_vec(),
            eq_off: 0,
            rows: Vec::new(),
        }
    }

    fn add_queries(
        &mut self,
        rs: &BinaryRsCode,
        opened_rows: &[Vec<Gf128>],
        queries: &[usize],
        rho: &[Gf128],
        alphas: &[Gf128],
        scale: Gf128,
    ) -> Gf128 {
        let eq_rho = eq_table(rho);
        let mut s = Gf128::ZERO;
        for ((row, &q), &at) in opened_rows.iter().zip(queries).zip(alphas) {
            s += at * Gf128::dot(row, &eq_rho);
            let a = rs.subspace_evals(q);
            self.rows.push((scale * at, a, 0));
        }
        s
    }

    fn fold(&mut self, r: Gf128) {
        // Fold eq term: `(1+r)*(1+p) + r*p = 1 + p + r` in char 2!
        self.eq_scale *= Gf128::ONE + self.eq_point[self.eq_off] + r;
        self.eq_off += 1;
        // Fold each tensor row: `(1+r)*1 + r*a = 1 + r*(a + 1)`
        for (c, a, off) in &mut self.rows {
            *c *= Gf128::ONE + r * (a[*off] + Gf128::ONE);
            *off += 1;
        }
    }

    fn eval_inner(&self, yr: &[Gf128]) -> Gf128 {
        let eq_rem = eq_table(&self.eq_point[self.eq_off..]);
        let mut total = self.eq_scale * Gf128::dot(yr, &eq_rem);
        let row_sum: Gf128 = self
            .rows
            .par_iter()
            .map(|(c, a, off)| *c * tensor_dot_1_a(yr, &a[*off..]))
            .reduce(|| Gf128::ZERO, |x, y| x + y);
        total += row_sum;
        total
    }
}

#[inline]
fn tensor_dot_1_a(yr: &[Gf128], a: &[Gf128]) -> Gf128 {
    debug_assert_eq!(yr.len(), 1usize << a.len());
    if a.is_empty() {
        return yr[0];
    }
    let mut cur = yr.to_vec();
    for &aj in a {
        let half = cur.len() / 2;
        for i in 0..half {
            cur[i] = cur[2 * i] + aj * cur[2 * i + 1];
        }
        cur.truncate(half);
    }
    cur[0]
}

fn verify_level_openings(
    root: &Hash,
    log_rows: usize,
    row_len: usize,
    queries: &[usize],
    level: &LevelProof,
) -> bool {
    if level.opened_rows.len() != queries.len() {
        return false;
    }
    if level.opened_rows.iter().any(|r| r.len() != row_len) {
        return false;
    }
    let leaf_hashes: Vec<Hash> = level
        .opened_rows
        .iter()
        .map(|row| hash_leaf_bytes(bytemuck::cast_slice(row)))
        .collect();
    verify_pruned(root, log_rows, queries, &leaf_hashes, &level.merkle_proof)
}

/// Verify a multilinear Ligerito opening `P_tilde(point) = value` against `commitment`,
/// strictly enforcing the canonical `LigeritoConfig::for_log_size(commitment.log_size)`.
pub fn verify_multilinear(
    commitment: &LigeritoCommitment,
    point: &[Gf128],
    value: Gf128,
    proof: &LigeritoProof,
    transcript: &mut Transcript,
) -> Result<(), LigeritoError> {
    if commitment.log_size < LIGERITO_MIN_LOG_SIZE || commitment.log_size > LIGERITO_MAX_LOG_SIZE {
        return Err(LigeritoError::Verify("commitment log_size out of range"));
    }
    let expected_cfg = LigeritoConfig::for_log_size(commitment.log_size);
    verify_multilinear_with_config(commitment, &expected_cfg, point, value, proof, transcript)
}

/// Verify a multilinear Ligerito opening against an explicit trusted `expected_cfg`.
pub fn verify_multilinear_with_config(
    commitment: &LigeritoCommitment,
    expected_cfg: &LigeritoConfig,
    point: &[Gf128],
    value: Gf128,
    proof: &LigeritoProof,
    transcript: &mut Transcript,
) -> Result<(), LigeritoError> {
    let cfg = &proof.config;
    if !expected_cfg.is_valid()
        || cfg != expected_cfg
        || cfg.log_size != commitment.log_size
        || cfg.num_queries < LIGERITO_QUERIES_120BIT
    {
        return Err(LigeritoError::Verify(
            "invalid or mismatched Ligerito config",
        ));
    }
    if point.len() != cfg.log_size {
        return Err(LigeritoError::Verify("point length mismatch"));
    }
    let steps = cfg.recursive_steps();
    if proof.recursive_commitments.len() != steps
        || proof.recursive_proofs.len() != steps - 1
        || proof.recursive_s.len() != steps - 1
    {
        return Err(LigeritoError::Verify("proof level count mismatch"));
    }

    let (r_col, r_row) = point.split_at(cfg.initial_k);
    cfg.absorb_into(transcript);
    transcript.absorb_hash(b"ligerito-cm0", &commitment.root);
    transcript.absorb_gf128_slice(b"ligerito-point", point);
    transcript.absorb_gf128(b"ligerito-value", value);

    // Step 1: Verify column sumcheck `<u, eq(r_col)> = value`.
    let col_sc = crate::sumcheck::SumcheckProof {
        rounds: proof.col_eval_rounds.clone(),
    };
    let (rho_0, col_final) = verify_sumcheck(&col_sc, value, cfg.initial_k, 2, transcript)
        .ok_or(LigeritoError::Verify("column sumcheck failed"))?;
    let eq_col_val = eq_eval(r_col, &rho_0);
    let inv_eq_col = eq_col_val
        .inv()
        .ok_or(LigeritoError::Verify("degenerate eq(r_col, rho_0)"))?;
    let u_at_rho0 = col_final * inv_eq_col;

    // Absorb `cm_1`.
    transcript.absorb_hash(b"ligerito-cm", &proof.recursive_commitments[0]);

    // Step 2: Verify Level-0 Ligero queries.
    let log_rows0 = cfg.initial_log_m + LIGERITO_LOG_INV_RATE;
    if !transcript.verify_pow(proof.initial_proof.pow_nonce, LIGERITO_POW_BITS) {
        return Err(LigeritoError::Verify("level 0 invalid PoW nonce"));
    }
    let queries0 = transcript.challenge_distinct_queries(1usize << log_rows0, cfg.num_queries);
    let alphas0 = transcript.challenge_vec(queries0.len());
    if !verify_level_openings(
        &commitment.root,
        log_rows0,
        1usize << cfg.initial_k,
        &queries0,
        &proof.initial_proof,
    ) {
        return Err(LigeritoError::Verify("level 0 Merkle check failed"));
    }
    transcript.absorb_gf128(b"ligerito-s0", proof.initial_s);
    let beta0 = transcript.challenge_gf128();

    let rs0 = BinaryRsCode::new(cfg.initial_log_m, log_rows0);
    let mut basis = VerifierBasis::new(r_row);
    let s0_expected = basis.add_queries(
        &rs0,
        &proof.initial_proof.opened_rows,
        &queries0,
        &rho_0,
        &alphas0,
        beta0,
    );
    if s0_expected != proof.initial_s {
        return Err(LigeritoError::Verify("level 0 s0 mismatch"));
    }

    let mut running_claim = u_at_rho0 + beta0 * proof.initial_s;
    let mut sc_cursor = 0usize;

    for step in 0..steps {
        let k = cfg.ks[step];
        if sc_cursor + k > proof.sumcheck_rounds.len() {
            return Err(LigeritoError::Verify("truncated sumcheck rounds"));
        }
        let mut rs_chal = Vec::with_capacity(k);
        for round in &proof.sumcheck_rounds[sc_cursor..sc_cursor + k] {
            if round.coeffs.len() != 2 {
                return Err(LigeritoError::Verify("bad sumcheck round degree"));
            }
            transcript.absorb_gf128_slice(b"sc-round", &round.coeffs);
            let r = transcript.challenge_gf128();
            running_claim = round.eval_at(running_claim, r);
            basis.fold(r);
            rs_chal.push(r);
        }
        sc_cursor += k;

        let log_m_cur = cfg.log_dims[step];
        let log_rows_cur = log_m_cur + LIGERITO_LOG_INV_RATE;
        let rs_cur = BinaryRsCode::new(log_m_cur, log_rows_cur);
        let cm_cur = &proof.recursive_commitments[step];

        if step == steps - 1 {
            if proof.yr.len() != 1usize << log_m_cur {
                return Err(LigeritoError::Verify("yr length mismatch"));
            }
            transcript.absorb_gf128_slice(b"ligerito-yr", &proof.yr);
            if !transcript.verify_pow(proof.final_proof.pow_nonce, LIGERITO_POW_BITS) {
                return Err(LigeritoError::Verify("final invalid PoW nonce"));
            }
            let queries =
                transcript.challenge_distinct_queries(1usize << log_rows_cur, cfg.num_queries);
            if !verify_level_openings(
                cm_cur,
                log_rows_cur,
                1usize << k,
                &queries,
                &proof.final_proof,
            ) {
                return Err(LigeritoError::Verify("final Merkle check failed"));
            }
            // Check 1: `<yr, B> == running_claim`
            let expected_claim = basis.eval_inner(&proof.yr);
            if expected_claim != running_claim {
                return Err(LigeritoError::Verify("final inner product mismatch"));
            }
            // Check 2: For every final query `q`, `<opened_row, eq(rs_chal)> == Enc(yr)[q]`
            let eq_final = eq_table(&rs_chal);
            let mut cw_yr = vec![Gf128::ZERO; rs_cur.block_len()];
            rs_cur.encode_into(&proof.yr, &mut cw_yr);
            for (row, &q) in proof.final_proof.opened_rows.iter().zip(&queries) {
                if Gf128::dot(row, &eq_final) != cw_yr[q] {
                    return Err(LigeritoError::Verify("final Ligero row check failed"));
                }
            }
            if sc_cursor != proof.sumcheck_rounds.len() {
                return Err(LigeritoError::Verify("trailing sumcheck rounds"));
            }
            return Ok(());
        }

        // Intermediate recursive level.
        let cm_next = &proof.recursive_commitments[step + 1];
        transcript.absorb_hash(b"ligerito-cm", cm_next);

        if !transcript.verify_pow(proof.recursive_proofs[step].pow_nonce, LIGERITO_POW_BITS) {
            return Err(LigeritoError::Verify("recursive invalid PoW nonce"));
        }
        let queries =
            transcript.challenge_distinct_queries(1usize << log_rows_cur, cfg.num_queries);
        let alphas = transcript.challenge_vec(queries.len());
        if !verify_level_openings(
            cm_cur,
            log_rows_cur,
            1usize << k,
            &queries,
            &proof.recursive_proofs[step],
        ) {
            return Err(LigeritoError::Verify("recursive Merkle check failed"));
        }
        transcript.absorb_gf128(b"ligerito-s", proof.recursive_s[step]);
        let beta = transcript.challenge_gf128();

        let s_expected = basis.add_queries(
            &rs_cur,
            &proof.recursive_proofs[step].opened_rows,
            &queries,
            &rs_chal,
            &alphas,
            beta,
        );
        if s_expected != proof.recursive_s[step] {
            return Err(LigeritoError::Verify("recursive s mismatch"));
        }
        running_claim += beta * proof.recursive_s[step];
    }

    unreachable!()
}

// ============================================================================
// Standalone Zero-Knowledge Multilinear Ligerito (Phase 8A.3)
// ============================================================================

/// Zero-knowledge multilinear evaluation proof for `P_tilde(point) = value`.
///
/// Assumes the caller placed `LIGERITO_ZK_BLIND_ROWS = 256` independent uniform random rows
/// (`256 * n_0` `Gf128` elements) at the tail of `poly` (`poly[poly.len() - 256 * n_0 ..]`),
/// which `commit_zk` maps onto low-degree basis rows `0..256` of every Level-0 column.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LigeritoZkProof {
    pub config: LigeritoConfig,
    pub cm_sc_mask: Hash,
    pub sc_mask_log_m: usize,
    pub col_eval_sc: ZkSumcheckProof,
    pub recursive_commitments: Vec<Hash>,
    pub initial_proof: LevelProof,
    pub initial_s: Gf128,
    pub recursive_proofs: Vec<LevelProof>,
    pub recursive_s: Vec<Gf128>,
    pub step_sumchecks: Vec<ZkSumcheckProof>,
    pub cm_yr_u: Hash,
    pub yr_s_u: Gf128,
    pub yr_masked: Vec<Gf128>,
    pub yr_u_openings: Vec<Gf128>,
    pub yr_u_merkle: PrunedMerkleProof,
    pub final_proof: LevelProof,
    /// Present only for standalone `open_multilinear_zk`; `None` when sumcheck masks
    /// share the caller's `ZkProverCtx` (`cm_zk_aux`), saving ~52 KiB per proof.
    pub sc_mask_proof: Option<ZkSmallVectorProof>,
}

/// Commit to a zero-knowledge multilinear polynomial `poly` (`2^log_size`, `log_size >= 11`)
/// whose tail `LIGERITO_ZK_BLIND_ROWS * n_0` elements are uniform random blinding words.
pub fn commit_zk(poly: &[Gf128]) -> Result<LigeritoProverState, LigeritoError> {
    commit_zk_with_threshold(poly, LIGERITO_STREAMING_THRESHOLD_ELEMS)
}

fn commit_zk_with_threshold(
    poly: &[Gf128],
    streaming_threshold_elems: usize,
) -> Result<LigeritoProverState, LigeritoError> {
    assert!(poly.len().is_power_of_two());
    let log_size = poly.len().trailing_zeros() as usize;
    if log_size < LIGERITO_ZK_MIN_LOG_SIZE || log_size > LIGERITO_MAX_LOG_SIZE {
        return Err(LigeritoError::LengthMismatch {
            actual: poly.len(),
            expected_log: log_size,
        });
    }
    let config = LigeritoConfig::for_log_size_zk(log_size);
    let m0 = 1usize << config.initial_log_m;
    let n0 = 1usize << config.initial_k;
    let rs0 = BinaryRsCode::new(
        config.initial_log_m,
        config.initial_log_m + LIGERITO_LOG_INV_RATE,
    );
    let block0 = rs0.block_len();
    // Flip rows so tail random rows `m0 - 256 .. m0` sit at low-degree basis rows `0 .. 256`!
    #[cfg(feature = "cuda")]
    if let Some(gpu) = crate::gpu::commit_matrix_resident_cuda(poly, m0, n0, &rs0, true, true) {
        return Ok(LigeritoProverState {
            config,
            rs0,
            cols: None,
            num_rows: block0,
            num_cols: n0,
            flip_rows: true,
            tree: None,
            gpu_commit: Some(std::sync::Arc::new(gpu)),
        });
    }
    let (cols, tree) = if n0 * block0 > streaming_threshold_elems && n0 >= 4 && n0 % 4 == 0 {
        (None, commit_matrix_streaming(poly, m0, n0, &rs0, true))
    } else {
        let (c, _, t) = commit_matrix_opt(poly, m0, n0, &rs0, true);
        (Some(c), t)
    };
    Ok(LigeritoProverState {
        config,
        rs0,
        cols,
        num_rows: block0,
        num_cols: n0,
        flip_rows: true,
        tree: Some(tree),
        #[cfg(feature = "cuda")]
        gpu_commit: None,
    })
}

fn compute_row_folded_cols_flipped(
    poly: &[Gf128],
    eq_r_row_flip: &[Gf128],
    m0: usize,
    n0: usize,
) -> Vec<Gf128> {
    let row_mask = m0 - 1;
    if m0 >= 2048 {
        let nc = m0.div_ceil(1024);
        (0..nc)
            .into_par_iter()
            .map(|ci| {
                let start = ci * 1024;
                let end = (start + 1024).min(m0);
                let mut acc = vec![Gf128::ZERO; n0];
                for row in start..end {
                    let w = eq_r_row_flip[row];
                    let phys_row = row ^ row_mask;
                    let row_slice = &poly[phys_row * n0..(phys_row + 1) * n0];
                    Gf128::axpy_slice(&mut acc, row_slice, w);
                }
                acc
            })
            .reduce(
                || vec![Gf128::ZERO; n0],
                |mut a, b| {
                    Gf128::xor_assign_slice(&mut a, &b);
                    a
                },
            )
    } else {
        let mut acc = vec![Gf128::ZERO; n0];
        for row in 0..m0 {
            let w = eq_r_row_flip[row];
            let phys_row = row ^ row_mask;
            let row_slice = &poly[phys_row * n0..(phys_row + 1) * n0];
            Gf128::axpy_slice(&mut acc, row_slice, w);
        }
        acc
    }
}

fn commit_scalar_codeword(msg: &[Gf128], rs: &BinaryRsCode) -> (Vec<Gf128>, MerkleTree) {
    let block = rs.block_len();
    let mut cw = vec![Gf128::ZERO; block];
    rs.encode_into(msg, &mut cw);
    let tree = MerkleTree::build_with(block, |start, out_hashes| {
        hash_leaf_batch(
            bytemuck::cast_slice(&cw[start..start + out_hashes.len()]),
            16,
            out_hashes,
        );
    });
    (cw, tree)
}

/// Open a committed polynomial `poly` at `point` in strict zero-knowledge.
pub fn open_multilinear_zk(
    state: LigeritoProverState,
    poly: &[Gf128],
    point: &[Gf128],
    value: Gf128,
    rng: &mut ZkRng,
    transcript: &mut Transcript,
) -> Result<LigeritoZkProof, LigeritoError> {
    open_multilinear_zk_with_ctx(state, poly, point, value, None, rng, transcript)
}

/// Open a committed polynomial `poly` at `point` in strict zero-knowledge, optionally
/// allocating all Libra sumcheck masks inside a shared `ZkProverCtx` (`cm_zk_aux`) to
/// eliminate the standalone `sc_mask_proof` (~52 KiB saved).
pub fn open_multilinear_zk_with_ctx(
    state: LigeritoProverState,
    poly: &[Gf128],
    point: &[Gf128],
    value: Gf128,
    mut zk: Option<&mut crate::zk_sumcheck::ZkProverCtx>,
    rng: &mut ZkRng,
    transcript: &mut Transcript,
) -> Result<LigeritoZkProof, LigeritoError> {
    let cfg = state.config.clone();
    if cfg.log_size < LIGERITO_ZK_MIN_LOG_SIZE || poly.len() != (1usize << cfg.log_size) {
        return Err(LigeritoError::LengthMismatch {
            actual: poly.len(),
            expected_log: cfg.log_size,
        });
    }
    if point.len() != cfg.log_size {
        return Err(LigeritoError::PointMismatch {
            actual: point.len(),
            expected: cfg.log_size,
        });
    }

    let m0 = 1usize << cfg.initial_log_m;
    let n0 = 1usize << cfg.initial_k;
    let steps = cfg.recursive_steps();
    let (r_col, r_row) = point.split_at(cfg.initial_k);
    let r_row_flip: Vec<Gf128> = r_row.iter().map(|&r| Gf128::ONE + r).collect();

    cfg.absorb_into(transcript);
    let cm0 = state.root();
    transcript.absorb_hash(b"ligerito-cm0", &cm0);
    transcript.absorb_gf128_slice(b"ligerito-point", point);
    transcript.absorb_gf128(b"ligerito-value", value);

    // Pre-sample Libra sumcheck masks either from the shared `ZkProverCtx` or a standalone PCS.
    let col_len = cfg.initial_k * 3;
    let total_sc_mask_len = col_len + 1 + cfg.ks.iter().map(|&k| k * 3).sum::<usize>();
    let (col_mask, m_u0, step_masks, shared_base, sc_mask_pcs, cm_sc_mask, sc_mask_log_m) =
        if let Some(zk_ctx) = zk.as_deref_mut() {
            let (base, vals) = zk_ctx.alloc_rand_vals(total_sc_mask_len);
            let col_mask = Char2MaskPoly::from_coeffs(cfg.initial_k, 2, vals[..col_len].to_vec());
            let m_u0 = vals[col_len];
            let mut off = col_len + 1;
            let mut step_masks = Vec::with_capacity(steps);
            for &k in &cfg.ks {
                let len = k * 3;
                step_masks.push(Char2MaskPoly::from_coeffs(
                    k,
                    2,
                    vals[off..off + len].to_vec(),
                ));
                off += len;
            }
            (
                col_mask,
                m_u0,
                step_masks,
                Some(base),
                None,
                [0u8; 32],
                0usize,
            )
        } else {
            let col_mask = Char2MaskPoly::random(cfg.initial_k, 2, rng);
            let step_masks: Vec<Char2MaskPoly> = cfg
                .ks
                .iter()
                .map(|&k| Char2MaskPoly::random(k, 2, rng))
                .collect();
            let m_u0 = rng.next_gf128();
            let mut sc_mask_vals = col_mask.coeffs.clone();
            sc_mask_vals.push(m_u0);
            for sm in &step_masks {
                sc_mask_vals.extend_from_slice(&sm.coeffs);
            }
            let sc_mask_pcs = ZkSmallVectorPcs::commit(&sc_mask_vals, rng);
            let cm_sc_mask = sc_mask_pcs.commitment();
            let sc_mask_log_m = sc_mask_pcs.log_m;
            transcript.absorb_hash(b"ligerito-zk-sc-cm", &cm_sc_mask);
            transcript.absorb_u64(b"ligerito-zk-sc-logm", sc_mask_log_m as u64);
            (
                col_mask,
                m_u0,
                step_masks,
                None,
                Some(sc_mask_pcs),
                cm_sc_mask,
                sc_mask_log_m,
            )
        };
    let u0_idx = col_len;
    let mut step_mask_offsets = Vec::with_capacity(steps);
    {
        let mut off = col_len + 1;
        for &k in &cfg.ks {
            step_mask_offsets.push(off);
            off += k * 3;
        }
    }

    // Step 1: Masked column sumcheck `<u, eq(r_col)> = value`, keeping `u(rho_0)` blinded by `m_u0`
    // (`col_eval_sc.mask_eval = u0_blind = u(rho_0) + m_u0`) so even structured `point`s with zero
    // high row coordinates leak zero witness evaluations!
    let eq_r_row = eq_table(&r_row_flip);
    let mut u = {
        #[cfg(feature = "cuda")]
        let gpu_u = state
            .gpu_commit
            .as_deref()
            .and_then(|g| g.fold_rows(&eq_r_row));
        #[cfg(not(feature = "cuda"))]
        let gpu_u: Option<Vec<Gf128>> = None;
        gpu_u.unwrap_or_else(|| compute_row_folded_cols_flipped(poly, &eq_r_row, m0, n0))
    };
    let mut eq_r_col = eq_table(r_col);
    let col_mask_sum = col_mask.total_sum();
    transcript.absorb_gf128(b"zk-sc-mask-sum", col_mask_sum);
    let rho_col = transcript.challenge_nonzero();
    let mut col_rounds = Vec::with_capacity(cfg.initial_k);
    let mut rho_0 = Vec::with_capacity(cfg.initial_k);
    let mut acc_col_mask = Gf128::ZERO;
    crate::zk_sumcheck::prove_masked_product2_with_state(
        &mut u,
        &mut eq_r_col,
        0,
        cfg.initial_k,
        &col_mask,
        rho_col,
        &mut acc_col_mask,
        &mut col_rounds,
        &mut rho_0,
        transcript,
    );
    let u_at_rho0 = u[0];
    let eq_col_val = eq_r_col[0];
    let masked_col_final = u_at_rho0 * eq_col_val + rho_col * acc_col_mask;
    let u0_blind = u_at_rho0 + m_u0;
    transcript.absorb_gf128(b"zk-sc-mask-eval", u0_blind);
    let col_eval_sc = ZkSumcheckProof {
        mask_sum: col_mask_sum,
        masked_rounds: SumcheckProof { rounds: col_rounds },
        mask_eval: u0_blind,
    };

    let mut col_eval_w: Vec<Gf128> = Char2MaskPoly::linear_weights_for_eval(&rho_0, 2)
        .into_iter()
        .map(|w| rho_col * w)
        .collect();
    col_eval_w.push(eq_col_val);
    let mut sc_claims = vec![
        ZkSmallLinearClaim {
            offset: 0,
            weights: Char2MaskPoly::linear_weights_for_sum(cfg.initial_k, 2),
            value: col_mask_sum,
        },
        ZkSmallLinearClaim {
            offset: 0,
            weights: col_eval_w,
            value: masked_col_final + eq_col_val * u0_blind,
        },
    ];

    // Step 2: Fold rows `v1` (flipped order) and prepend `m0` independent random elements!
    let eq_rho0 = eq_table(&rho_0);
    let mut v = rng.next_gf128_vec(m0);
    v.resize(2 * m0, Gf128::ZERO);
    let v1_dst = &mut v[m0..2 * m0];
    #[cfg(feature = "cuda")]
    let gpu_v1 = state
        .gpu_commit
        .as_deref()
        .and_then(|g| g.fold_cols(&eq_rho0));
    #[cfg(not(feature = "cuda"))]
    let gpu_v1: Option<Vec<Gf128>> = None;
    if let Some(gv1) = gpu_v1 {
        v1_dst.copy_from_slice(&gv1);
    } else if m0 >= 2048 {
        v1_dst
            .par_chunks_mut(1024)
            .enumerate()
            .for_each(|(ci, vc)| {
                let base = ci * 1024;
                for (k, dst) in vc.iter_mut().enumerate() {
                    let phys_row = (base + k) ^ (m0 - 1);
                    *dst = Gf128::dot(&poly[phys_row * n0..(phys_row + 1) * n0], &eq_rho0);
                }
            });
    } else {
        for (row, dst) in v1_dst.iter_mut().enumerate() {
            let phys_row = row ^ (m0 - 1);
            *dst = Gf128::dot(&poly[phys_row * n0..(phys_row + 1) * n0], &eq_rho0);
        }
    }

    // Commit Level 1 with doubled height (`2 * m1`) so indices `0..m1` of every column hold `r_blind`!
    let mut rs_prev = BinaryRsCode::new(
        cfg.log_dims[0] + 1,
        cfg.log_dims[0] + 1 + LIGERITO_LOG_INV_RATE,
    );
    let m1 = 1usize << cfg.log_dims[0];
    let n1 = 1usize << cfg.ks[0];
    let mut level_prev = CommittedLevel::commit(&v, 2 * m1, n1, &rs_prev);
    let cm1 = level_prev.root();
    let mut recursive_commitments = vec![cm1];
    transcript.absorb_hash(b"ligerito-cm", &cm1);

    // Step 3: Level-0 queries + induce `(b0, initial_s)`, then DROP Level-0 state!
    let pow_nonce0 = transcript.grind_pow(LIGERITO_POW_BITS);
    let queries0 = transcript.challenge_distinct_queries(state.num_rows, cfg.num_queries);
    let alphas0 = transcript.challenge_vec(queries0.len());
    let opened_rows0 = state.extract_rows(poly, &queries0);
    let merkle_proof0 = state.prove_merkle(&queries0);
    let (b0, initial_s) =
        induce_sumcheck_poly(&state.rs0, &opened_rows0, &rho_0, &queries0, &alphas0);
    drop(state);

    transcript.absorb_gf128(b"ligerito-s0", initial_s);
    let initial_proof = LevelProof {
        pow_nonce: pow_nonce0,
        opened_rows: opened_rows0,
        merkle_proof: merkle_proof0,
    };

    let beta0 = transcript.challenge_gf128();
    let mut basis = vec![Gf128::ZERO; m0];
    basis.extend_from_slice(&eq_r_row);
    Gf128::axpy_slice(&mut basis[m0..], &b0, beta0);
    let _initial_claim = u_at_rho0 + beta0 * initial_s;

    // Step 4: Recursive masked folding levels.
    let mut step_sumchecks = Vec::with_capacity(steps);
    let mut recursive_proofs = Vec::with_capacity(steps.saturating_sub(1));
    let mut recursive_s = Vec::with_capacity(steps.saturating_sub(1));

    for step in 0..steps {
        let k = cfg.ks[step];
        let (step_sc, rs_chal) = if step == 0 {
            let rho_s0 = transcript.challenge_nonzero();
            let s0_masked_sum = m_u0 + rho_s0 * step_masks[0].total_sum();
            transcript.absorb_gf128(b"zk-sc-mask-sum", s0_masked_sum);
            let mut s0_rounds = Vec::with_capacity(k);
            let mut s0_chals = Vec::with_capacity(k);
            let mut acc_s0 = Gf128::ZERO;
            crate::zk_sumcheck::prove_masked_product2_with_state(
                &mut v,
                &mut basis,
                0,
                k,
                &step_masks[0],
                rho_s0,
                &mut acc_s0,
                &mut s0_rounds,
                &mut s0_chals,
                transcript,
            );
            transcript.absorb_gf128(b"zk-sc-mask-eval", acc_s0);
            let mut ws0 = Vec::with_capacity(1 + 3 * k);
            ws0.push(Gf128::ONE);
            for w in Char2MaskPoly::linear_weights_for_sum(k, 2) {
                ws0.push(rho_s0 * w);
            }
            sc_claims.push(ZkSmallLinearClaim {
                offset: u0_idx,
                weights: ws0,
                value: s0_masked_sum,
            });
            sc_claims.push(ZkSmallLinearClaim {
                offset: step_mask_offsets[0],
                weights: Char2MaskPoly::linear_weights_for_eval(&s0_chals, 2),
                value: acc_s0,
            });
            (
                ZkSumcheckProof {
                    mask_sum: s0_masked_sum,
                    masked_rounds: SumcheckProof { rounds: s0_rounds },
                    mask_eval: acc_s0,
                },
                s0_chals,
            )
        } else {
            let (step_sc, rs_chal) =
                prove_masked_product2_rounds(&mut v, &mut basis, k, &step_masks[step], transcript);
            sc_claims.push(ZkSmallLinearClaim {
                offset: step_mask_offsets[step],
                weights: Char2MaskPoly::linear_weights_for_sum(k, 2),
                value: step_sc.mask_sum,
            });
            sc_claims.push(ZkSmallLinearClaim {
                offset: step_mask_offsets[step],
                weights: Char2MaskPoly::linear_weights_for_eval(&rs_chal, 2),
                value: step_sc.mask_eval,
            });
            (step_sc, rs_chal)
        };
        step_sumchecks.push(step_sc);

        if step == steps - 1 {
            // Blind final `v` via 1-step Sigma masking (`yr_u`, `yr_s_u`, `zeta`, `yr_masked = v + zeta * yr_u`)
            let yr_len = v.len();
            let yr_log = yr_len.trailing_zeros() as usize;
            let rs_yr = BinaryRsCode::new(yr_log, yr_log + LIGERITO_LOG_INV_RATE);
            let yr_u = rng.next_gf128_vec(yr_len);
            let (cw_yr_u, tree_yr_u) = commit_scalar_codeword(&yr_u, &rs_yr);
            let cm_yr_u = tree_yr_u.root();
            let yr_s_u = Gf128::dot(&yr_u, &basis);

            transcript.absorb_hash(b"ligerito-zk-yru-cm", &cm_yr_u);
            transcript.absorb_gf128(b"ligerito-zk-yrsu", yr_s_u);
            let zeta = transcript.challenge_nonzero();

            let mut yr_masked = v;
            Gf128::axpy_slice(&mut yr_masked, &yr_u, zeta);
            transcript.absorb_gf128_slice(b"ligerito-zk-yr-masked", &yr_masked);

            let pow_nonce = transcript.grind_pow(LIGERITO_POW_BITS);
            let queries =
                transcript.challenge_distinct_queries(level_prev.num_rows(), cfg.num_queries);
            let n_cur = 1usize << k;
            let opened_rows = level_prev.extract_rows(&rs_prev, n_cur, &queries);
            let merkle_proof = level_prev.prove_merkle(&queries);
            drop(level_prev);
            let final_proof = LevelProof {
                pow_nonce,
                opened_rows,
                merkle_proof,
            };
            let yr_u_openings: Vec<Gf128> = queries.iter().map(|&q| cw_yr_u[q]).collect();
            let yr_u_merkle = tree_yr_u.prove(&queries);
            let sc_mask_proof = if let Some(base) = shared_base {
                let zk_ctx = zk.as_deref_mut().expect("shared_base requires zk_ctx");
                for c in &sc_claims {
                    zk_ctx.push_shifted_linear_claim(base, c);
                }
                None
            } else {
                Some(
                    sc_mask_pcs
                        .expect("standalone requires sc_mask_pcs")
                        .open_linear_claims(&sc_claims, rng, transcript),
                )
            };

            return Ok(LigeritoZkProof {
                config: cfg,
                cm_sc_mask,
                sc_mask_log_m,
                col_eval_sc,
                recursive_commitments,
                initial_proof,
                initial_s,
                recursive_proofs,
                recursive_s,
                step_sumchecks,
                cm_yr_u,
                yr_s_u,
                yr_masked,
                yr_u_openings,
                yr_u_merkle,
                final_proof,
                sc_mask_proof,
            });
        }

        // Commit folded `v` as doubled-height Level `step + 1`.
        let next_rs = BinaryRsCode::new(
            cfg.log_dims[step + 1] + 1,
            cfg.log_dims[step + 1] + 1 + LIGERITO_LOG_INV_RATE,
        );
        let m_next = 1usize << cfg.log_dims[step + 1];
        let n_next = 1usize << cfg.ks[step + 1];
        let level_next = CommittedLevel::commit(&v, 2 * m_next, n_next, &next_rs);
        let cm_next = level_next.root();
        recursive_commitments.push(cm_next);
        transcript.absorb_hash(b"ligerito-cm", &cm_next);

        let pow_nonce = transcript.grind_pow(LIGERITO_POW_BITS);
        let queries = transcript.challenge_distinct_queries(level_prev.num_rows(), cfg.num_queries);
        let alphas = transcript.challenge_vec(queries.len());
        let n_cur = 1usize << k;
        let opened_rows = level_prev.extract_rows(&rs_prev, n_cur, &queries);
        let merkle_proof = level_prev.prove_merkle(&queries);
        let (b_step, s_step) =
            induce_sumcheck_poly(&rs_prev, &opened_rows, &rs_chal, &queries, &alphas);
        transcript.absorb_gf128(b"ligerito-s", s_step);
        recursive_proofs.push(LevelProof {
            pow_nonce,
            opened_rows,
            merkle_proof,
        });
        recursive_s.push(s_step);

        let beta = transcript.challenge_gf128();
        Gf128::axpy_slice(&mut basis, &b_step, beta);

        level_prev = level_next;
        rs_prev = next_rs;
    }

    unreachable!()
}

struct ZkVerifierBasis {
    eq_scale: Gf128,
    eq_point: Vec<Gf128>,
    eq_off: usize,
    rows_hi: Vec<(Gf128, Vec<Gf128>, usize)>,
    rows_full: Vec<(Gf128, Vec<Gf128>, usize)>,
}

impl ZkVerifierBasis {
    fn new(r_row_flip: &[Gf128]) -> Self {
        Self {
            eq_scale: Gf128::ONE,
            eq_point: r_row_flip.to_vec(),
            eq_off: 0,
            rows_hi: Vec::new(),
            rows_full: Vec::new(),
        }
    }

    fn add_queries(
        &mut self,
        rs: &BinaryRsCode,
        opened_rows: &[Vec<Gf128>],
        queries: &[usize],
        rho: &[Gf128],
        alphas: &[Gf128],
        scale: Gf128,
        hi_only: bool,
    ) -> Gf128 {
        let eq_rho = eq_table(rho);
        let mut s = Gf128::ZERO;
        for ((row, &q), &at) in opened_rows.iter().zip(queries).zip(alphas) {
            s += at * Gf128::dot(row, &eq_rho);
            let a = rs.subspace_evals(q);
            if hi_only {
                self.rows_hi.push((scale * at, a, 0));
            } else {
                self.rows_full.push((scale * at, a, 0));
            }
        }
        s
    }

    fn fold(&mut self, r: Gf128) {
        self.eq_scale *= Gf128::ONE + self.eq_point[self.eq_off] + r;
        self.eq_off += 1;
        for (c, a, off) in &mut self.rows_hi {
            *c *= Gf128::ONE + r * (a[*off] + Gf128::ONE);
            *off += 1;
        }
        for (c, a, off) in &mut self.rows_full {
            *c *= Gf128::ONE + r * (a[*off] + Gf128::ONE);
            *off += 1;
        }
    }

    fn eval_inner(&self, yr_full: &[Gf128]) -> Gf128 {
        let half = yr_full.len() / 2;
        let yr_hi = &yr_full[half..];
        let eq_rem = eq_table(&self.eq_point[self.eq_off..]);
        let mut total = self.eq_scale * Gf128::dot(yr_hi, &eq_rem);
        total += self
            .rows_hi
            .par_iter()
            .map(|(c, a, off)| *c * tensor_dot_1_a(yr_hi, &a[*off..]))
            .reduce(|| Gf128::ZERO, |x, y| x + y);
        total += self
            .rows_full
            .par_iter()
            .map(|(c, a, off)| *c * tensor_dot_1_a(yr_full, &a[*off..]))
            .reduce(|| Gf128::ZERO, |x, y| x + y);
        total
    }
}

/// Verify a zero-knowledge multilinear Ligerito opening against `commitment`
/// using the canonical `LigeritoConfig::for_log_size_zk(commitment.log_size)`.
pub fn verify_multilinear_zk(
    commitment: &LigeritoCommitment,
    point: &[Gf128],
    value: Gf128,
    proof: &LigeritoZkProof,
    transcript: &mut Transcript,
) -> Result<(), LigeritoError> {
    verify_multilinear_zk_with_ctx(commitment, point, value, proof, None, transcript)
}

/// Verify a zero-knowledge multilinear Ligerito opening, optionally checking Libra
/// sumcheck masks inside a shared `ZkVerifierCtx` (`cm_zk_aux`).
pub fn verify_multilinear_zk_with_ctx(
    commitment: &LigeritoCommitment,
    point: &[Gf128],
    value: Gf128,
    proof: &LigeritoZkProof,
    mut zk: Option<&mut crate::zk_sumcheck::ZkVerifierCtx<'_>>,
    transcript: &mut Transcript,
) -> Result<(), LigeritoError> {
    if commitment.log_size < LIGERITO_ZK_MIN_LOG_SIZE || commitment.log_size > LIGERITO_MAX_LOG_SIZE
    {
        return Err(LigeritoError::Verify("ZK commitment log_size out of range"));
    }
    let expected_cfg = LigeritoConfig::for_log_size_zk(commitment.log_size);
    let cfg = &proof.config;
    if !expected_cfg.is_valid()
        || cfg != &expected_cfg
        || cfg.log_size != commitment.log_size
        || point.len() != cfg.log_size
    {
        return Err(LigeritoError::Verify("invalid ZK-Ligerito config or point"));
    }
    let steps = cfg.recursive_steps();
    if proof.recursive_commitments.len() != steps
        || proof.recursive_proofs.len() != steps - 1
        || proof.recursive_s.len() != steps - 1
        || proof.step_sumchecks.len() != steps
    {
        return Err(LigeritoError::Verify(
            "ZK-Ligerito proof level count mismatch",
        ));
    }

    let (r_col, r_row) = point.split_at(cfg.initial_k);
    let r_row_flip: Vec<Gf128> = r_row.iter().map(|&r| Gf128::ONE + r).collect();

    cfg.absorb_into(transcript);
    transcript.absorb_hash(b"ligerito-cm0", &commitment.root);
    transcript.absorb_gf128_slice(b"ligerito-point", point);
    transcript.absorb_gf128(b"ligerito-value", value);

    let shared_base = if let Some(zk_ctx) = zk.as_deref_mut() {
        let total_sc_mask_len =
            cfg.initial_k * 3 + 1 + cfg.ks.iter().map(|&k| k * 3).sum::<usize>();
        let base = zk_ctx
            .alloc_rand_slots(total_sc_mask_len)
            .map_err(LigeritoError::Verify)?;
        if proof.sc_mask_proof.is_some() {
            return Err(LigeritoError::Verify(
                "unexpected standalone sc_mask_proof in shared ZK mode",
            ));
        }
        if proof.cm_sc_mask != [0u8; 32] || proof.sc_mask_log_m != 0 {
            return Err(LigeritoError::Verify(
                "non-zero sc_mask metadata in shared ZK mode",
            ));
        }
        Some(base)
    } else {
        transcript.absorb_hash(b"ligerito-zk-sc-cm", &proof.cm_sc_mask);
        transcript.absorb_u64(b"ligerito-zk-sc-logm", proof.sc_mask_log_m as u64);
        None
    };

    // Step 1: Masked column sumcheck `<u, eq(r_col)> = value` with blinded `u0_blind = u(rho_0) + m_u0`.
    transcript.absorb_gf128(b"zk-sc-mask-sum", proof.col_eval_sc.mask_sum);
    let rho_col = transcript.challenge_nonzero();
    let (rho_0, masked_col_final) = crate::sumcheck::verify_sumcheck(
        &proof.col_eval_sc.masked_rounds,
        value + rho_col * proof.col_eval_sc.mask_sum,
        cfg.initial_k,
        2,
        transcript,
    )
    .ok_or(LigeritoError::Verify("ZK column sumcheck failed"))?;
    let u0_blind = proof.col_eval_sc.mask_eval;
    transcript.absorb_gf128(b"zk-sc-mask-eval", u0_blind);
    let eq_col_val = eq_eval(r_col, &rho_0);
    if eq_col_val.is_zero() {
        return Err(LigeritoError::Verify("degenerate eq(r_col, rho_0)"));
    }

    let u0_idx = cfg.initial_k * 3;
    let mut mask_off = u0_idx + 1;
    let mut col_eval_w: Vec<Gf128> = Char2MaskPoly::linear_weights_for_eval(&rho_0, 2)
        .into_iter()
        .map(|w| rho_col * w)
        .collect();
    col_eval_w.push(eq_col_val);
    let mut sc_claims = vec![
        ZkSmallLinearClaim {
            offset: 0,
            weights: Char2MaskPoly::linear_weights_for_sum(cfg.initial_k, 2),
            value: proof.col_eval_sc.mask_sum,
        },
        ZkSmallLinearClaim {
            offset: 0,
            weights: col_eval_w,
            value: masked_col_final + eq_col_val * u0_blind,
        },
    ];

    transcript.absorb_hash(b"ligerito-cm", &proof.recursive_commitments[0]);

    // Step 2: Level-0 Ligero queries.
    let log_rows0 = cfg.initial_log_m + LIGERITO_LOG_INV_RATE;
    if !transcript.verify_pow(proof.initial_proof.pow_nonce, LIGERITO_POW_BITS) {
        return Err(LigeritoError::Verify("ZK level 0 invalid PoW nonce"));
    }
    let queries0 = transcript.challenge_distinct_queries(1usize << log_rows0, cfg.num_queries);
    let alphas0 = transcript.challenge_vec(queries0.len());
    if !verify_level_openings(
        &commitment.root,
        log_rows0,
        1usize << cfg.initial_k,
        &queries0,
        &proof.initial_proof,
    ) {
        return Err(LigeritoError::Verify("ZK level 0 Merkle check failed"));
    }
    transcript.absorb_gf128(b"ligerito-s0", proof.initial_s);
    let beta0 = transcript.challenge_gf128();

    let rs0 = BinaryRsCode::new(cfg.initial_log_m, log_rows0);
    let mut basis = ZkVerifierBasis::new(&r_row_flip);
    let s0_expected = basis.add_queries(
        &rs0,
        &proof.initial_proof.opened_rows,
        &queries0,
        &rho_0,
        &alphas0,
        beta0,
        true,
    );
    if s0_expected != proof.initial_s {
        return Err(LigeritoError::Verify("ZK level 0 s0 mismatch"));
    }

    let mut running_claim = u0_blind + beta0 * proof.initial_s;

    // Step 3: Recursive masked levels.
    for step in 0..steps {
        let k = cfg.ks[step];
        let (rs_chal, step_final) = if step == 0 {
            let s0_sc = &proof.step_sumchecks[0];
            let rho_s0 = transcript.challenge_nonzero();
            transcript.absorb_gf128(b"zk-sc-mask-sum", s0_sc.mask_sum);
            let (ch, masked_s0_final) = crate::sumcheck::verify_sumcheck(
                &s0_sc.masked_rounds,
                running_claim + s0_sc.mask_sum,
                k,
                2,
                transcript,
            )
            .ok_or(LigeritoError::Verify("ZK recursive sumcheck failed"))?;
            transcript.absorb_gf128(b"zk-sc-mask-eval", s0_sc.mask_eval);
            let mut ws0 = Vec::with_capacity(1 + 3 * k);
            ws0.push(Gf128::ONE);
            for w in Char2MaskPoly::linear_weights_for_sum(k, 2) {
                ws0.push(rho_s0 * w);
            }
            sc_claims.push(ZkSmallLinearClaim {
                offset: u0_idx,
                weights: ws0,
                value: s0_sc.mask_sum,
            });
            sc_claims.push(ZkSmallLinearClaim {
                offset: mask_off,
                weights: Char2MaskPoly::linear_weights_for_eval(&ch, 2),
                value: s0_sc.mask_eval,
            });
            mask_off += k * 3;
            (ch, masked_s0_final + rho_s0 * s0_sc.mask_eval)
        } else {
            let (ch, sf, _) = verify_masked_sumcheck(
                &proof.step_sumchecks[step],
                running_claim,
                k,
                2,
                transcript,
            )
            .ok_or(LigeritoError::Verify("ZK recursive sumcheck failed"))?;
            sc_claims.push(ZkSmallLinearClaim {
                offset: mask_off,
                weights: Char2MaskPoly::linear_weights_for_sum(k, 2),
                value: proof.step_sumchecks[step].mask_sum,
            });
            sc_claims.push(ZkSmallLinearClaim {
                offset: mask_off,
                weights: Char2MaskPoly::linear_weights_for_eval(&ch, 2),
                value: proof.step_sumchecks[step].mask_eval,
            });
            mask_off += k * 3;
            (ch, sf)
        };
        for &r in &rs_chal {
            basis.fold(r);
        }
        running_claim = step_final;

        let log_m_cur = cfg.log_dims[step] + 1; // doubled height for blinding!
        let log_rows_cur = log_m_cur + LIGERITO_LOG_INV_RATE;
        let rs_cur = BinaryRsCode::new(log_m_cur, log_rows_cur);
        let cm_cur = &proof.recursive_commitments[step];

        if step == steps - 1 {
            if proof.yr_masked.len() != (1usize << log_m_cur) {
                return Err(LigeritoError::Verify("ZK yr_masked length mismatch"));
            }
            transcript.absorb_hash(b"ligerito-zk-yru-cm", &proof.cm_yr_u);
            transcript.absorb_gf128(b"ligerito-zk-yrsu", proof.yr_s_u);
            let zeta = transcript.challenge_nonzero();
            transcript.absorb_gf128_slice(b"ligerito-zk-yr-masked", &proof.yr_masked);

            if !transcript.verify_pow(proof.final_proof.pow_nonce, LIGERITO_POW_BITS) {
                return Err(LigeritoError::Verify("ZK final invalid PoW nonce"));
            }
            let queries =
                transcript.challenge_distinct_queries(1usize << log_rows_cur, cfg.num_queries);
            if !verify_level_openings(
                cm_cur,
                log_rows_cur,
                1usize << k,
                &queries,
                &proof.final_proof,
            ) {
                return Err(LigeritoError::Verify("ZK final Merkle check failed"));
            }
            if proof.yr_u_openings.len() != queries.len() {
                return Err(LigeritoError::Verify("ZK yr_u openings length mismatch"));
            }
            let u_leaves: Vec<Hash> = proof
                .yr_u_openings
                .iter()
                .map(|v| hash_leaf_bytes(&v.to_le_bytes()))
                .collect();
            if !verify_pruned(
                &proof.cm_yr_u,
                log_rows_cur,
                &queries,
                &u_leaves,
                &proof.yr_u_merkle,
            ) {
                return Err(LigeritoError::Verify("ZK yr_u Merkle check failed"));
            }

            let expected_claim = basis.eval_inner(&proof.yr_masked);
            if expected_claim != running_claim + zeta * proof.yr_s_u {
                return Err(LigeritoError::Verify("ZK final inner product mismatch"));
            }

            let eq_final = eq_table(&rs_chal);
            let mut cw_yr_masked = vec![Gf128::ZERO; rs_cur.block_len()];
            rs_cur.encode_into(&proof.yr_masked, &mut cw_yr_masked);
            for ((row, &q), &uq) in proof
                .final_proof
                .opened_rows
                .iter()
                .zip(&queries)
                .zip(&proof.yr_u_openings)
            {
                if Gf128::dot(row, &eq_final) + zeta * uq != cw_yr_masked[q] {
                    return Err(LigeritoError::Verify("ZK final Ligero row check failed"));
                }
            }

            if let Some(base) = shared_base {
                let zk_ctx = zk.as_deref_mut().expect("shared_base requires zk_ctx");
                for c in &sc_claims {
                    zk_ctx.push_shifted_linear_claim(base, c);
                }
            } else {
                let sm = proof
                    .sc_mask_proof
                    .as_ref()
                    .ok_or(LigeritoError::Verify("missing standalone sc_mask_proof"))?;
                verify_small_linear_claims(
                    &proof.cm_sc_mask,
                    proof.sc_mask_log_m,
                    &sc_claims,
                    sm,
                    transcript,
                )
                .map_err(LigeritoError::Verify)?;
            }

            return Ok(());
        }

        let cm_next = &proof.recursive_commitments[step + 1];
        transcript.absorb_hash(b"ligerito-cm", cm_next);

        if !transcript.verify_pow(proof.recursive_proofs[step].pow_nonce, LIGERITO_POW_BITS) {
            return Err(LigeritoError::Verify("ZK recursive invalid PoW nonce"));
        }
        let queries =
            transcript.challenge_distinct_queries(1usize << log_rows_cur, cfg.num_queries);
        let alphas = transcript.challenge_vec(queries.len());
        if !verify_level_openings(
            cm_cur,
            log_rows_cur,
            1usize << k,
            &queries,
            &proof.recursive_proofs[step],
        ) {
            return Err(LigeritoError::Verify("ZK recursive Merkle check failed"));
        }
        transcript.absorb_gf128(b"ligerito-s", proof.recursive_s[step]);
        let beta = transcript.challenge_gf128();

        let s_expected = basis.add_queries(
            &rs_cur,
            &proof.recursive_proofs[step].opened_rows,
            &queries,
            &rs_chal,
            &alphas,
            beta,
            false,
        );
        if s_expected != proof.recursive_s[step] {
            return Err(LigeritoError::Verify("ZK recursive s mismatch"));
        }
        running_claim += beta * proof.recursive_s[step];
    }

    unreachable!()
}

/// Witness-free honest-verifier zero-knowledge simulator for `LigeritoZkProof`!
///
/// Generates a valid `(commitment, proof)` for `(point, value)` knowing ONLY the public
/// `(log_size, point, value)` (no real witness!), useful for HVZK statistical testing.
pub fn simulate_zk_ligerito_proof(
    log_size: usize,
    point: &[Gf128],
    value: Gf128,
    rng: &mut ZkRng,
    transcript: &mut Transcript,
) -> Result<(LigeritoCommitment, LigeritoZkProof), LigeritoError> {
    if log_size < LIGERITO_ZK_MIN_LOG_SIZE || point.len() != log_size {
        return Err(LigeritoError::PointMismatch {
            actual: point.len(),
            expected: log_size,
        });
    }
    let cfg = LigeritoConfig::for_log_size_zk(log_size);
    let total = 1usize << log_size;
    let n0 = 1usize << cfg.initial_k;
    let blind_elems = LIGERITO_ZK_BLIND_ROWS * n0;
    let mut dummy = vec![Gf128::ZERO; total];
    let tail = rng.next_gf128_vec(blind_elems);
    dummy[total - blind_elems..].copy_from_slice(&tail);

    // Adjust index 0 (never in the blinding tail since `m0 >= 512 > 256`) so `mle_eval(&dummy, point) == value`.
    let w0 = crate::field::eq_eval_bool(point, 0);
    let cur = crate::field::mle_eval(&dummy, point);
    if let Some(inv_w0) = w0.inv() {
        dummy[0] = (value + cur) * inv_w0;
    } else {
        // If `eq(point, 0) == 0` (some `point[b] == 1`), pick index matching point's unit bit mask
        let mut idx = 0usize;
        for (b, &pb) in point.iter().enumerate() {
            if pb == Gf128::ONE {
                idx |= 1usize << b;
            }
        }
        let wi = crate::field::eq_eval_bool(point, idx);
        let cur_i = crate::field::mle_eval(&dummy, point);
        dummy[idx] += (value + cur_i)
            * wi.inv()
                .expect("point must avoid zero weight on chosen vertex");
    }

    let state = commit_zk(&dummy)?;
    let cm = state.commitment();
    let proof = open_multilinear_zk(state, &dummy, point, value, rng, transcript)?;
    Ok((cm, proof))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::mle_eval;

    #[test]
    fn ligerito_multilinear_round_trip_and_tamper() {
        for log_size in [10usize, 14, 16] {
            let n = 1usize << log_size;
            let poly: Vec<Gf128> = (0..n)
                .map(|i| Gf128(((i as u128).wrapping_mul(0x9e37_79b9_7f4a_7c15)) ^ 0x1234_5678))
                .collect();
            let point: Vec<Gf128> = (0..log_size)
                .map(|i| Gf128(0xabc0 + (i as u128) * 0x10101))
                .collect();
            let value = mle_eval(&poly, &point);

            let state = commit(&poly).unwrap();
            let cm = state.commitment();
            let mut pt = Transcript::new(b"test-ligerito");
            let proof = open_multilinear(state, &poly, &point, value, &mut pt).unwrap();

            let mut vt = Transcript::new(b"test-ligerito");
            verify_multilinear(&cm, &point, value, &proof, &mut vt).unwrap();

            // Tamper value -> must reject
            let mut vt_bad = Transcript::new(b"test-ligerito");
            assert!(
                verify_multilinear(&cm, &point, value + Gf128::ONE, &proof, &mut vt_bad).is_err()
            );

            // Tamper yr -> must reject
            let mut bad_proof = proof.clone();
            bad_proof.yr[0] += Gf128::ONE;
            let mut vt_bad2 = Transcript::new(b"test-ligerito");
            assert!(verify_multilinear(&cm, &point, value, &bad_proof, &mut vt_bad2).is_err());

            // Tamper opened row -> must reject
            let mut bad_proof3 = proof.clone();
            bad_proof3.initial_proof.opened_rows[0][0] += Gf128::ONE;
            let mut vt_bad3 = Transcript::new(b"test-ligerito");
            assert!(verify_multilinear(&cm, &point, value, &bad_proof3, &mut vt_bad3).is_err());

            // Adversarial F-1 test: prover forging `num_queries = 1` with matching proof MUST reject!
            let weak_cfg = LigeritoConfig::for_log_size_with_queries(log_size, 1);
            let weak_state = commit_with_config(&poly, weak_cfg).unwrap();
            let weak_cm = weak_state.commitment();
            let mut pt_weak = Transcript::new(b"test-ligerito");
            let weak_proof =
                open_multilinear(weak_state, &poly, &point, value, &mut pt_weak).unwrap();
            let mut vt_weak = Transcript::new(b"test-ligerito");
            assert!(
                verify_multilinear(&weak_cm, &point, value, &weak_proof, &mut vt_weak).is_err(),
                "verify_multilinear MUST reject forged num_queries=1 config!"
            );

            // Adversarial F-1 test: tampering `config.initial_k` / `log_dims` MUST reject!
            let mut bad_cfg_proof = proof.clone();
            bad_cfg_proof.config.num_queries = 1;
            let mut vt_bad4 = Transcript::new(b"test-ligerito");
            assert!(verify_multilinear(&cm, &point, value, &bad_cfg_proof, &mut vt_bad4).is_err());
        }
    }

    #[test]
    fn zk_ligerito_round_trip_tamper_and_hvzk_sim() {
        for log_size in [11usize, 14, 18] {
            let n = 1usize << log_size;
            let cfg = LigeritoConfig::for_log_size_zk(log_size);
            let n0 = 1usize << cfg.initial_k;
            let blind_len = LIGERITO_ZK_BLIND_ROWS * n0;
            let wit_len = n - blind_len;

            let mut rng = ZkRng::from_seed([0x55u8; 32]);
            let mut poly = vec![Gf128::ZERO; n];
            for i in 0..wit_len {
                poly[i] = Gf128(((i as u128).wrapping_mul(0x9e37_79b9_7f4a_7c15)) ^ 0xdead_beef);
            }
            let blind = rng.next_gf128_vec(blind_len);
            poly[wit_len..].copy_from_slice(&blind);

            let point: Vec<Gf128> = (0..log_size)
                .map(|i| Gf128(0x1357_0000 + (i as u128) * 0x20203))
                .collect();
            let value = mle_eval(&poly, &point);

            let state = commit_zk(&poly).unwrap();
            let cm = state.commitment();
            let mut pt = Transcript::new(b"test-zk-ligerito");
            let proof =
                open_multilinear_zk(state, &poly, &point, value, &mut rng, &mut pt).unwrap();

            let mut vt = Transcript::new(b"test-zk-ligerito");
            verify_multilinear_zk(&cm, &point, value, &proof, &mut vt).unwrap();

            // Tamper value -> reject
            let mut vt_b1 = Transcript::new(b"test-zk-ligerito");
            assert!(
                verify_multilinear_zk(&cm, &point, value + Gf128::ONE, &proof, &mut vt_b1).is_err()
            );

            // Tamper yr_masked -> reject
            let mut bad_p = proof.clone();
            bad_p.yr_masked[0] += Gf128::ONE;
            let mut vt_b2 = Transcript::new(b"test-zk-ligerito");
            assert!(verify_multilinear_zk(&cm, &point, value, &bad_p, &mut vt_b2).is_err());

            // Tamper initial opened_rows -> reject
            let mut bad_p3 = proof.clone();
            bad_p3.initial_proof.opened_rows[0][0] += Gf128::ONE;
            let mut vt_b3 = Transcript::new(b"test-zk-ligerito");
            assert!(verify_multilinear_zk(&cm, &point, value, &bad_p3, &mut vt_b3).is_err());

            // Tamper yr_s_u -> reject
            let mut bad_p4 = proof.clone();
            bad_p4.yr_s_u += Gf128::ONE;
            let mut vt_b4 = Transcript::new(b"test-zk-ligerito");
            assert!(verify_multilinear_zk(&cm, &point, value, &bad_p4, &mut vt_b4).is_err());

            // HVZK witness-free simulator produces an independently valid, distinct proof!
            let mut sim_pt = Transcript::new(b"test-zk-ligerito");
            let (sim_cm, sim_proof) =
                simulate_zk_ligerito_proof(log_size, &point, value, &mut rng, &mut sim_pt).unwrap();
            let mut sim_vt = Transcript::new(b"test-zk-ligerito");
            verify_multilinear_zk(&sim_cm, &point, value, &sim_proof, &mut sim_vt).unwrap();
            assert_ne!(sim_proof.yr_masked, proof.yr_masked);
            assert_ne!(
                sim_proof.initial_proof.opened_rows[0],
                proof.initial_proof.opened_rows[0]
            );

            // Regression test (ZK-3 + all-ONE simulator vertex): structured opening points with
            // `point[log_size - 1] == ZERO` (witness half-hypercube) and all-`ONE` point both succeed!
            let mut zero_hi_pt = point.clone();
            zero_hi_pt[log_size - 1] = Gf128::ZERO;
            let val_z = mle_eval(&poly, &zero_hi_pt);
            let st_z = commit_zk(&poly).unwrap();
            let mut pt_z = Transcript::new(b"zk-zero-hi");
            let pr_z =
                open_multilinear_zk(st_z, &poly, &zero_hi_pt, val_z, &mut rng, &mut pt_z).unwrap();
            let mut vt_z = Transcript::new(b"zk-zero-hi");
            verify_multilinear_zk(&cm, &zero_hi_pt, val_z, &pr_z, &mut vt_z).unwrap();

            let ones_pt = vec![Gf128::ONE; log_size];
            let mut sim_ones_pt = Transcript::new(b"zk-ones-sim");
            let (sim_ones_cm, sim_ones_pr) = simulate_zk_ligerito_proof(
                log_size,
                &ones_pt,
                Gf128::ONE,
                &mut rng,
                &mut sim_ones_pt,
            )
            .unwrap();
            let mut sim_ones_vt = Transcript::new(b"zk-ones-sim");
            verify_multilinear_zk(
                &sim_ones_cm,
                &ones_pt,
                Gf128::ONE,
                &sim_ones_pr,
                &mut sim_ones_vt,
            )
            .unwrap();
        }
    }

    #[test]
    fn streaming_commit_and_open_matches_materialized_bit_for_bit() {
        // Test both non-flipped (non-ZK) and flipped (ZK) across `log_size = 14` (direct comparison)
        // and `log_size = 19` (automatically triggers streaming path > LIGERITO_STREAMING_THRESHOLD_ELEMS).
        for flip_rows in [false, true] {
            let log_size = 14usize;
            let cfg = if flip_rows {
                LigeritoConfig::for_log_size_zk(log_size)
            } else {
                LigeritoConfig::for_log_size(log_size)
            };
            let m0 = 1usize << cfg.initial_log_m;
            let n0 = 1usize << cfg.initial_k;
            let rs0 =
                BinaryRsCode::new(cfg.initial_log_m, cfg.initial_log_m + LIGERITO_LOG_INV_RATE);
            let poly: Vec<Gf128> = (0..(1usize << log_size))
                .map(|i| Gf128(((i as u128).wrapping_mul(0x9e37_79b9_7f4a_7c15)) ^ 0x1357_2468))
                .collect();

            let (cols, block, tree_mat) = commit_matrix_opt(&poly, m0, n0, &rs0, flip_rows);
            let tree_stream = commit_matrix_streaming(&poly, m0, n0, &rs0, flip_rows);
            assert_eq!(
                tree_mat.root(),
                tree_stream.root(),
                "streaming Merkle root MUST equal materialized root (flip_rows={flip_rows})"
            );

            let queries = vec![0, 1, 7, m0 - 1, m0, m0 + 5, 2 * m0 + 3, block - 1];
            let rows_stream =
                extract_queried_rows_streaming(&poly, m0, n0, &rs0, flip_rows, &queries);
            for (qi, &q) in queries.iter().enumerate() {
                let row_mat: Vec<Gf128> = (0..n0).map(|c| cols[c * block + q]).collect();
                assert_eq!(rows_stream[qi], row_mat, "row mismatch at query {q}");
            }
        }

        // Full E2E streaming non-ZK + ZK roundtrip at `log_size = 19` (explicitly forcing streaming
        // threshold = 0 AND checking exact Merkle root parity against materialized commit!).
        let log_size = 19usize;
        let poly: Vec<Gf128> = (0..(1usize << log_size))
            .map(|i| Gf128(((i as u128).wrapping_mul(0x517c_c1b7_2722_0a95)) ^ 0xabcd_ef01))
            .collect();
        let point: Vec<Gf128> = (0..log_size)
            .map(|i| Gf128(0x2468_0001 + (i as u128) * 0x10103))
            .collect();
        let val = mle_eval(&poly, &point);

        let st_mat = commit(&poly).unwrap();
        let st = commit_with_config_and_threshold(&poly, LigeritoConfig::for_log_size(log_size), 0)
            .unwrap();
        assert!(st.cols.is_none(), "expected streaming zero-codeword state");
        assert_eq!(st.commitment(), st_mat.commitment());
        let cm = st.commitment();
        let mut pt = Transcript::new(b"stream-nonzk");
        let proof = open_multilinear_ref(&st, &poly, &point, val, &mut pt).unwrap();
        let mut vt = Transcript::new(b"stream-nonzk");
        verify_multilinear(&cm, &point, val, &proof, &mut vt).unwrap();

        let st_zk_mat = commit_zk(&poly).unwrap();
        let st_zk = commit_zk_with_threshold(&poly, 0).unwrap();
        assert!(st_zk.cols.is_none(), "expected streaming ZK state");
        assert_eq!(st_zk.commitment(), st_zk_mat.commitment());
        let cm_zk = st_zk.commitment();
        let mut rng = ZkRng::from_seed([0x33u8; 32]);
        let mut pt_zk = Transcript::new(b"stream-zk");
        let proof_zk =
            open_multilinear_zk(st_zk, &poly, &point, val, &mut rng, &mut pt_zk).unwrap();
        let mut vt_zk = Transcript::new(b"stream-zk");
        verify_multilinear_zk(&cm_zk, &point, val, &proof_zk, &mut vt_zk).unwrap();
    }
}
