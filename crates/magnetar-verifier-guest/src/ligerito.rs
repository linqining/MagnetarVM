//! `#![no_std]` multilinear Ligerito PCS verifier over `GuestGf128` + `SYS_GF128_DOT16`.

use alloc::vec;
use alloc::vec::Vec;

use crate::field::{dot, eq_eval, eq_table};
use crate::merkle::{verify_pruned_owned, GuestPrunedMerkleProof, Hash};
use crate::ntt::GuestBinaryRsCode;
use crate::transcript::{verify_sumcheck, GuestSumcheckProof, GuestSumcheckRound};
use crate::{GuestGf128, GuestSha256, GuestTranscript};

pub const LIGERITO_LOG_INV_RATE: usize = 2;
pub const LIGERITO_QUERIES_120BIT: usize = 182;
pub const LIGERITO_MIN_LOG_SIZE: usize = 6;
pub const LIGERITO_MAX_LOG_SIZE: usize = 34;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GuestLigeritoConfig {
    pub log_size: usize,
    pub initial_log_m: usize,
    pub initial_k: usize,
    pub log_dims: Vec<usize>,
    pub ks: Vec<usize>,
    pub num_queries: usize,
}

impl GuestLigeritoConfig {
    pub fn for_log_size(log_size: usize) -> Self {
        Self::for_log_size_with_queries(log_size, LIGERITO_QUERIES_120BIT)
    }

    pub fn for_log_size_with_queries(log_size: usize, num_queries: usize) -> Self {
        assert!(log_size >= LIGERITO_MIN_LOG_SIZE);
        let initial_k = if log_size >= 24 {
            6
        } else if log_size >= 14 {
            5
        } else {
            3.min(log_size - 3)
        };
        let initial_log_m = log_size - initial_k;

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

    pub fn absorb_into(&self, transcript: &mut GuestTranscript) {
        transcript.absorb_u64(b"ligerito-cfg-log-size", self.log_size as u64);
        transcript.absorb_u64(b"ligerito-cfg-init-m", self.initial_log_m as u64);
        transcript.absorb_u64(b"ligerito-cfg-init-k", self.initial_k as u64);
        transcript.absorb_u64(b"ligerito-cfg-queries", self.num_queries as u64);
        transcript.absorb_u64(b"ligerito-cfg-steps", self.log_dims.len() as u64);
        for (&lm, &k) in self.log_dims.iter().zip(&self.ks) {
            transcript.absorb_u64(b"ligerito-cfg-step", ((lm as u64) << 32) | (k as u64));
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GuestLigeritoCommitment {
    pub root: Hash,
    pub log_size: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GuestLevelProof {
    pub opened_rows: Vec<Vec<GuestGf128>>,
    pub merkle_proof: GuestPrunedMerkleProof,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GuestLigeritoProof {
    pub col_eval_rounds: Vec<GuestSumcheckRound>,
    pub initial_proof: GuestLevelProof,
    pub initial_s: GuestGf128,
    pub recursive_commitments: Vec<Hash>,
    pub sumcheck_rounds: Vec<GuestSumcheckRound>,
    pub recursive_proofs: Vec<GuestLevelProof>,
    pub recursive_s: Vec<GuestGf128>,
    pub yr: Vec<GuestGf128>,
    pub final_proof: GuestLevelProof,
}

struct VerifierBasis {
    eq_scale: GuestGf128,
    eq_point: Vec<GuestGf128>,
    eq_off: usize,
    row_c: Vec<GuestGf128>,
    row_a: Vec<Vec<GuestGf128>>,
    row_off: Vec<usize>,
}

impl VerifierBasis {
    fn new(r_row: &[GuestGf128]) -> Self {
        Self {
            eq_scale: GuestGf128::ONE,
            eq_point: r_row.to_vec(),
            eq_off: 0,
            row_c: Vec::new(),
            row_a: Vec::new(),
            row_off: Vec::new(),
        }
    }

    #[inline(never)]
    fn add_queries(
        &mut self,
        rs: &GuestBinaryRsCode,
        opened_rows: &[Vec<GuestGf128>],
        queries: &[usize],
        rho: &[GuestGf128],
        alphas: &[GuestGf128],
        scale: GuestGf128,
    ) -> GuestGf128 {
        let eq_rho = eq_table(rho);
        let mut s = GuestGf128::ZERO;
        for ((row, &q), &at) in opened_rows.iter().zip(queries).zip(alphas) {
            let mut d = dot(row, &eq_rho);
            crate::sys_gf128_mul(&mut d.0, &at.0);
            s += d;
            let a = rs.subspace_evals(q);
            let mut c = scale;
            crate::sys_gf128_mul(&mut c.0, &at.0);
            self.row_c.push(c);
            self.row_a.push(a);
            self.row_off.push(0);
        }
        s
    }

    #[inline(never)]
    fn fold(&mut self, r: GuestGf128) {
        let eq_f = GuestGf128::ONE + self.eq_point[self.eq_off] + r;
        crate::sys_gf128_mul(&mut self.eq_scale.0, &eq_f.0);
        self.eq_off += 1;
        for ((c, a), off) in self
            .row_c
            .iter_mut()
            .zip(&self.row_a)
            .zip(self.row_off.iter_mut())
        {
            let mut prod = a[*off] + GuestGf128::ONE;
            crate::sys_gf128_mul(&mut prod.0, &r.0);
            let factor = GuestGf128::ONE + prod;
            crate::sys_gf128_mul(&mut c.0, &factor.0);
            *off += 1;
        }
    }

    #[inline(never)]
    fn eval_inner(&self, yr: &[GuestGf128]) -> GuestGf128 {
        let eq_rem = eq_table(&self.eq_point[self.eq_off..]);
        let mut total = self.eq_scale * dot(yr, &eq_rem);
        let n = yr.len();
        if n == 16 {
            let mut w = [GuestGf128::ZERO; 16];
            let mut acc = [0u64; 2];
            let yr_blk = unsafe { &*(yr.as_ptr() as *const [[u64; 2]; 16]) };
            for ((&c, a), &off) in self.row_c.iter().zip(&self.row_a).zip(&self.row_off) {
                w[0] = c;
                let mut len = 1usize;
                for &aj in &a[off..off + 4] {
                    for k in 0..len {
                        let mut prod = w[k].0;
                        crate::sys_gf128_mul(&mut prod, &aj.0);
                        w[len + k] = GuestGf128(prod);
                    }
                    len <<= 1;
                }
                crate::sys_gf128_dot16(
                    &mut acc,
                    yr_blk,
                    unsafe { &*(w.as_ptr() as *const [[u64; 2]; 16]) },
                );
            }
            return total + GuestGf128(acc);
        }
        if n >= 32 && (n & 15) == 0 {
            let hi_len = n >> 4;
            let mut lo_w = [GuestGf128::ZERO; 16];
            let mut hi_w = vec![GuestGf128::ZERO; hi_len];
            let mut tmp = vec![GuestGf128::ZERO; hi_len];
            for ((&c, a), &off) in self.row_c.iter().zip(&self.row_a).zip(&self.row_off) {
                let a_rem = &a[off..];
                lo_w[0] = GuestGf128::ONE;
                let mut len = 1usize;
                for &aj in &a_rem[..4] {
                    for k in 0..len {
                        lo_w[len + k] = lo_w[k] * aj;
                    }
                    len <<= 1;
                }
                hi_w[0] = c;
                let mut hlen = 1usize;
                for &aj in &a_rem[4..] {
                    for k in 0..hlen {
                        hi_w[hlen + k] = hi_w[k] * aj;
                    }
                    hlen <<= 1;
                }
                for hi in 0..hi_len {
                    tmp[hi] = dot(&yr[hi * 16..(hi + 1) * 16], &lo_w);
                }
                total += dot(&tmp, &hi_w);
            }
            return total;
        }
        let mut weights = vec![GuestGf128::ZERO; n];
        for ((&c, a), &off) in self.row_c.iter().zip(&self.row_a).zip(&self.row_off) {
            weights[0] = c;
            let mut len = 1usize;
            for &aj in &a[off..] {
                for k in 0..len {
                    weights[len + k] = weights[k] * aj;
                }
                len <<= 1;
            }
            total += dot(yr, &weights);
        }
        total
    }
}

fn hash_gf128_row_leaf_into(row: &[GuestGf128], out: &mut Hash) {
    #[cfg(target_endian = "little")]
    if row.len() >= 4 && (row.len() & 3) == 0 {
        #[repr(C, align(8))]
        struct AlignedState([u32; 8]);
        #[repr(C, align(8))]
        struct AlignedWords([u64; 8]);

        let mut state = AlignedState(crate::merkle::SHA256_LEAF_IV);
        let num_blocks = row.len() >> 2;
        let mut ptr = row.as_ptr() as *const u8;
        for _ in 0..num_blocks {
            crate::sys_sha256_compress_aligned(&mut state.0, unsafe { &*(ptr as *const [u8; 64]) });
            ptr = unsafe { ptr.add(64) };
        }
        let total_bits = (row.len() as u64) << 7;
        let pad = AlignedWords([0x80u64, 0, 0, 0, 0, 0, 0, total_bits.swap_bytes()]);
        crate::sys_sha256_compress_aligned(&mut state.0, unsafe {
            &*(pad.0.as_ptr() as *const [u8; 64])
        });
        crate::merkle::sha256_state_to_hash_into(&state.0, out);
        return;
    }

    let mut h = GuestSha256::new_with_iv(crate::merkle::SHA256_LEAF_IV);
    #[cfg(target_endian = "little")]
    if !row.is_empty() {
        let raw =
            unsafe { core::slice::from_raw_parts(row.as_ptr() as *const u8, row.len() * 16) };
        h.update(raw);
    }
    #[cfg(not(target_endian = "little"))]
    for &elem in row {
        h.update(&elem.to_le_bytes());
    }
    h.finalize_into(out);
}

#[inline(never)]
pub(crate) fn verify_level_openings(
    root: &Hash,
    log_rows: usize,
    row_len: usize,
    queries: &[usize],
    level: &GuestLevelProof,
) -> bool {
    if level.opened_rows.len() != queries.len() {
        return false;
    }
    if level.opened_rows.iter().any(|r| r.len() != row_len) {
        return false;
    }
    let mut leaf_hashes = vec![[0u8; 32]; queries.len()];
    for (row, out) in level.opened_rows.iter().zip(leaf_hashes.iter_mut()) {
        hash_gf128_row_leaf_into(row, out);
    }
    verify_pruned_owned(root, log_rows, queries, leaf_hashes, &level.merkle_proof)
}

#[inline(never)]
pub fn verify_multilinear(
    commitment: &GuestLigeritoCommitment,
    point: &[GuestGf128],
    value: GuestGf128,
    proof: &GuestLigeritoProof,
    transcript: &mut GuestTranscript,
) -> Result<(), &'static str> {
    let cfg = GuestLigeritoConfig::for_log_size(commitment.log_size);
    verify_multilinear_with_config(&cfg, commitment, point, value, proof, transcript)
}

pub fn verify_multilinear_with_config(
    cfg: &GuestLigeritoConfig,
    commitment: &GuestLigeritoCommitment,
    point: &[GuestGf128],
    value: GuestGf128,
    proof: &GuestLigeritoProof,
    transcript: &mut GuestTranscript,
) -> Result<(), &'static str> {
    if !cfg.is_valid() || commitment.log_size != cfg.log_size || point.len() != cfg.log_size {
        return Err("Ligerito invalid config or point length");
    }
    if cfg.num_queries < LIGERITO_QUERIES_120BIT {
        return Err("num_queries below 120-bit security minimum");
    }
    let steps = cfg.recursive_steps();
    if proof.recursive_commitments.len() != steps
        || proof.recursive_proofs.len() != steps - 1
        || proof.recursive_s.len() != steps - 1
    {
        return Err("Ligerito proof level count mismatch");
    }

    let (r_col, r_row) = point.split_at(cfg.initial_k);
    cfg.absorb_into(transcript);
    transcript.absorb_hash(b"ligerito-cm0", &commitment.root);
    transcript.absorb_gf128_slice(b"ligerito-point", point);
    transcript.absorb_gf128(b"ligerito-value", value);

    let col_sc = GuestSumcheckProof {
        rounds: proof.col_eval_rounds.clone(),
    };
    let (rho_0, col_final) = verify_sumcheck(&col_sc, value, cfg.initial_k, 2, transcript)
        .ok_or("Ligerito column sumcheck failed")?;
    let inv_eq_col = eq_eval(r_col, &rho_0)
        .inv()
        .ok_or("degenerate eq(r_col, rho_0)")?;
    let u_at_rho0 = col_final * inv_eq_col;

    transcript.absorb_hash(b"ligerito-cm", &proof.recursive_commitments[0]);

    let log_rows0 = cfg.initial_log_m + LIGERITO_LOG_INV_RATE;
    let queries0 = transcript.challenge_distinct_queries(1usize << log_rows0, cfg.num_queries);
    let alphas0 = transcript.challenge_vec(queries0.len());
    if !verify_level_openings(
        &commitment.root,
        log_rows0,
        1usize << cfg.initial_k,
        &queries0,
        &proof.initial_proof,
    ) {
        return Err("level 0 Merkle check failed");
    }
    transcript.absorb_gf128(b"ligerito-s0", proof.initial_s);
    let beta0 = transcript.challenge_gf128();

    let rs0 = GuestBinaryRsCode::new(cfg.initial_log_m, log_rows0);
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
        return Err("level 0 s0 mismatch");
    }

    let mut running_claim = u_at_rho0 + beta0 * proof.initial_s;
    let mut sc_cursor = 0usize;

    for step in 0..steps {
        let k = cfg.ks[step];
        if sc_cursor + k > proof.sumcheck_rounds.len() {
            return Err("truncated sumcheck rounds");
        }
        let mut rs_chal = Vec::with_capacity(k);
        for round in &proof.sumcheck_rounds[sc_cursor..sc_cursor + k] {
            if round.coeffs.len() != 2 {
                return Err("bad sumcheck round degree");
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
        let rs_cur = GuestBinaryRsCode::new(log_m_cur, log_rows_cur);
        let cm_cur = &proof.recursive_commitments[step];

        if step == steps - 1 {
            if proof.yr.len() != 1usize << log_m_cur {
                return Err("yr length mismatch");
            }
            transcript.absorb_gf128_slice(b"ligerito-yr", &proof.yr);
            let queries =
                transcript.challenge_distinct_queries(1usize << log_rows_cur, cfg.num_queries);
            if !verify_level_openings(
                cm_cur,
                log_rows_cur,
                1usize << k,
                &queries,
                &proof.final_proof,
            ) {
                return Err("final Merkle check failed");
            }
            let expected_claim = basis.eval_inner(&proof.yr);
            if expected_claim != running_claim {
                return Err("final inner product mismatch");
            }
            let eq_final = eq_table(&rs_chal);
            let mut cw_yr = vec![GuestGf128::ZERO; rs_cur.block_len()];
            rs_cur.encode_into(&proof.yr, &mut cw_yr);
            for (row, &q) in proof.final_proof.opened_rows.iter().zip(&queries) {
                if dot(row, &eq_final) != cw_yr[q] {
                    return Err("final Ligero row check failed");
                }
            }
            if sc_cursor != proof.sumcheck_rounds.len() {
                return Err("trailing sumcheck rounds");
            }
            return Ok(());
        }

        let cm_next = &proof.recursive_commitments[step + 1];
        transcript.absorb_hash(b"ligerito-cm", cm_next);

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
            return Err("recursive Merkle check failed");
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
            return Err("recursive s mismatch");
        }
        running_claim += beta * proof.recursive_s[step];
    }

    unreachable!()
}
