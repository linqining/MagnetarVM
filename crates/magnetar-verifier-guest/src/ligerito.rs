//! `#![no_std]` multilinear Ligerito PCS verifier over `GuestGf128` + `SYS_GF128_DOT16`.

use alloc::vec;
use alloc::vec::Vec;

use crate::field::{dot, eq_eval, eq_table};
use crate::merkle::{verify_pruned_owned, GuestPrunedMerkleProof, Hash};
use crate::ntt::{subspace_evals_for_log_msg, GuestBinaryRsCode};
use crate::transcript::{verify_sumcheck, GuestSumcheckProof, GuestSumcheckRound};
#[cfg(not(target_endian = "little"))]
use crate::GuestSha256;
use crate::{GuestGf128, GuestTranscript};

pub const LIGERITO_LOG_INV_RATE: usize = 3;
pub const LIGERITO_POW_BITS: u32 = 20;
pub const LIGERITO_QUERIES_120BIT: usize = 146;
pub const LIGERITO_QUERIES_128BIT: usize = 146;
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
        assert!(
            (LIGERITO_MIN_LOG_SIZE..=LIGERITO_MAX_LOG_SIZE).contains(&log_size),
            "GuestLigeritoConfig log_size out of range"
        );
        let initial_k = if log_size >= 24 {
            6
        } else if log_size >= 22 {
            5
        } else if log_size >= 14 {
            3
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
        transcript.absorb_u64(b"ligerito-cfg-inv-rate", LIGERITO_LOG_INV_RATE as u64);
        transcript.absorb_u64(b"ligerito-cfg-pow-bits", LIGERITO_POW_BITS as u64);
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
    pub pow_nonce: u64,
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

struct QueryBatch {
    log_msg: usize,
    off: usize,
    hi_only: bool,
    queries: Vec<usize>,
    row_c: Vec<GuestGf128>,
    row_a: Vec<Vec<GuestGf128>>,
}

pub(crate) struct VerifierBasis {
    eq_scale: GuestGf128,
    eq_point: Vec<GuestGf128>,
    eq_off: usize,
    batches: Vec<QueryBatch>,
}

impl VerifierBasis {
    pub(crate) fn new(r_row: &[GuestGf128]) -> Self {
        Self {
            eq_scale: GuestGf128::ONE,
            eq_point: r_row.to_vec(),
            eq_off: 0,
            batches: Vec::new(),
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_queries_ex(
        &mut self,
        log_msg: usize,
        final_log_m: usize,
        opened_rows: &[Vec<GuestGf128>],
        queries: &[usize],
        rho: &[GuestGf128],
        alphas: &[GuestGf128],
        scale: GuestGf128,
        hi_only: bool,
    ) -> GuestGf128 {
        let eq_rho = eq_table(rho);
        let need_a = if final_log_m >= 6 {
            log_msg - final_log_m
        } else {
            log_msg
        };
        let n_q = queries.len();
        let mut row_c = Vec::with_capacity(n_q);
        let mut row_a = Vec::with_capacity(n_q);
        let mut s = GuestGf128::ZERO;
        for ((row, &q), &at) in opened_rows.iter().zip(queries).zip(alphas) {
            let mut d = dot(row, &eq_rho);
            crate::sys_gf128_mul(&mut d.0, &at.0);
            s += d;
            let a = subspace_evals_for_log_msg(need_a, q);
            let mut c = scale;
            crate::sys_gf128_mul(&mut c.0, &at.0);
            row_c.push(c);
            row_a.push(a);
        }
        self.batches.push(QueryBatch {
            log_msg,
            off: 0,
            hi_only,
            queries: queries.to_vec(),
            row_c,
            row_a,
        });
        s
    }

    #[inline(never)]
    pub(crate) fn fold(&mut self, r: GuestGf128) {
        let eq_f = GuestGf128::ONE + self.eq_point[self.eq_off] + r;
        crate::sys_gf128_mul(&mut self.eq_scale.0, &eq_f.0);
        self.eq_off += 1;
        for b in &mut self.batches {
            let off = b.off;
            let n_q = b.row_c.len();
            let mut i = 0usize;
            #[cfg(feature = "zk")]
            {
                let r16 = [r.0; 16];
                let mut tmp = [[0u64; 2]; 16];
                while i + 16 <= n_q {
                    for j in 0..16 {
                        tmp[j] = (b.row_a[i + j][off] + GuestGf128::ONE).0;
                    }
                    unsafe {
                        crate::sys_gf128_mul16_ptr(tmp.as_mut_ptr(), tmp.as_ptr(), r16.as_ptr());
                    }
                    for j in 0..16 {
                        tmp[j][0] ^= 1;
                    }
                    unsafe {
                        let cp = b.row_c.as_mut_ptr().add(i) as *mut [u64; 2];
                        crate::sys_gf128_mul16_ptr(cp, cp, tmp.as_ptr());
                    }
                    i += 16;
                }
            }
            while i < n_q {
                let mut prod = b.row_a[i][off] + GuestGf128::ONE;
                crate::sys_gf128_mul(&mut prod.0, &r.0);
                let factor = GuestGf128::ONE + prod;
                crate::sys_gf128_mul(&mut b.row_c[i].0, &factor.0);
                i += 1;
            }
            b.off = off + 1;
        }
    }

    #[inline(never)]
    fn expand_tensor(dst: &mut [GuestGf128], init: GuestGf128, a: &[GuestGf128]) {
        dst[0] = init;
        let mut len = 1usize;
        for &aj in a {
            for k in 0..len {
                let mut p = dst[k].0;
                crate::sys_gf128_mul(&mut p, &aj.0);
                dst[len + k] = GuestGf128(p);
            }
            len <<= 1;
        }
    }

    #[inline(never)]
    pub(crate) fn eval_inner_split(&self, yr: &[GuestGf128], split_hi: bool) -> GuestGf128 {
        let yr_eq = if split_hi { &yr[yr.len() / 2..] } else { yr };
        let eq_rem = eq_table(&self.eq_point[self.eq_off..]);
        let mut total = self.eq_scale * dot(yr_eq, &eq_rem);
        let mut lo_w = [GuestGf128::ZERO; 32];
        let mut acc16 = [0u64; 2];

        for b in &self.batches {
            let target_yr = if b.hi_only { yr_eq } else { yr };
            let m = target_yr.len();
            if m >= 64 {
                let d = b.log_msg - b.off;
                let n_q = b.queries.len();
                let mut unique_p: Vec<usize> = Vec::with_capacity(n_q);
                let mut merged_c: Vec<GuestGf128> = Vec::with_capacity(n_q);
                for (&q, &c) in b.queries.iter().zip(&b.row_c) {
                    let p = q >> b.off;
                    if let Some(&last_p) = unique_p.last() {
                        if last_p == p {
                            *merged_c.last_mut().unwrap() += c;
                            continue;
                        }
                    }
                    unique_p.push(p);
                    merged_c.push(c);
                }
                let rs = GuestBinaryRsCode::new_shifted(b.off, d, d + LIGERITO_LOG_INV_RATE);
                let evals = rs.eval_at_queries(target_yr, &unique_p);
                total += dot(&evals, &merged_c);
            } else {
                for (&c, a) in b.row_c.iter().zip(&b.row_a) {
                    Self::expand_tensor(&mut lo_w[..m], c, &a[b.off..]);
                    if m == 16 {
                        let y_blk = unsafe { &*(target_yr.as_ptr() as *const [[u64; 2]; 16]) };
                        let l_blk = unsafe { &*(lo_w.as_ptr() as *const [[u64; 2]; 16]) };
                        crate::sys_gf128_dot16(&mut acc16, y_blk, l_blk);
                    } else {
                        total += dot(target_yr, &lo_w[..m]);
                    }
                }
            }
        }
        total + GuestGf128(acc16)
    }
}

pub(crate) fn hash_gf128_row_leaf_into(row: &[GuestGf128], out: &mut Hash) {
    #[cfg(target_endian = "little")]
    {
        #[repr(C, align(8))]
        struct AlignedState([u32; 8]);
        #[repr(C, align(8))]
        struct AlignedWords([u64; 8]);

        let mut state = AlignedState(crate::merkle::SHA256_LEAF_IV);
        let full_blocks = row.len() >> 2;
        let mut ptr = row.as_ptr() as *const u8;
        for _ in 0..full_blocks {
            crate::sys_sha256_compress_aligned(&mut state.0, unsafe { &*(ptr as *const [u8; 64]) });
            ptr = unsafe { ptr.add(64) };
        }
        let rem = row.len() & 3;
        let mut pad = AlignedWords([0u64; 8]);
        for (j, elem) in row[full_blocks << 2..].iter().enumerate() {
            pad.0[2 * j] = elem.0[0];
            pad.0[2 * j + 1] = elem.0[1];
        }
        pad.0[2 * rem] = 0x80u64;
        let total_bits = (row.len() as u64) << 7;
        pad.0[7] = total_bits.swap_bytes();
        crate::sys_sha256_compress_aligned(&mut state.0, unsafe {
            &*(pad.0.as_ptr() as *const [u8; 64])
        });
        crate::merkle::sha256_state_to_hash_into(&state.0, out);
        return;
    }

    #[cfg(not(target_endian = "little"))]
    {
        let mut h = GuestSha256::new_with_iv(crate::merkle::SHA256_LEAF_IV);
        for &elem in row {
            h.update(&elem.to_le_bytes());
        }
        h.finalize_into(out);
    }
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
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_ligerito_queries_step(
    cm_cur: &Hash,
    cm_next: Option<&Hash>,
    log_rows_cur: usize,
    col_len: usize,
    log_msg_cur: usize,
    final_log_m: usize,
    rs_chal: &[GuestGf128],
    level_proof: &GuestLevelProof,
    s_val: GuestGf128,
    basis: &mut VerifierBasis,
    num_queries: usize,
    is_initial: bool,
    hi_only: bool,
    running_claim: &mut GuestGf128,
    transcript: &mut GuestTranscript,
) -> Result<(), &'static str> {
    if let Some(cm) = cm_next {
        transcript.absorb_hash(b"ligerito-cm", cm);
    }
    if !transcript.verify_pow(level_proof.pow_nonce, LIGERITO_POW_BITS) {
        return Err("invalid PoW nonce");
    }
    let queries = transcript.challenge_distinct_queries(1usize << log_rows_cur, num_queries);
    let alphas = transcript.challenge_vec(queries.len());
    if !verify_level_openings(cm_cur, log_rows_cur, col_len, &queries, level_proof) {
        return Err(if is_initial {
            "level 0 Merkle check failed"
        } else {
            "recursive Merkle check failed"
        });
    }
    transcript.absorb_gf128(
        if is_initial { b"ligerito-s0" } else { b"ligerito-s" },
        s_val,
    );
    let beta = transcript.challenge_gf128();
    let s_expected = basis.add_queries_ex(
        log_msg_cur,
        final_log_m,
        &level_proof.opened_rows,
        &queries,
        rs_chal,
        &alphas,
        beta,
        hi_only,
    );
    if s_expected != s_val {
        return Err(if is_initial {
            "level 0 s0 mismatch"
        } else {
            "recursive s mismatch"
        });
    }
    *running_claim += beta * s_val;
    Ok(())
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_ligerito_final_openings(
    cm_cur: &Hash,
    log_rows_cur: usize,
    col_len: usize,
    num_queries: usize,
    rs_cur: &GuestBinaryRsCode,
    rs_chal: &[GuestGf128],
    yr: &[GuestGf128],
    final_proof: &GuestLevelProof,
    basis: &VerifierBasis,
    running_claim: GuestGf128,
    zk_final: Option<(&Hash, GuestGf128, &[GuestGf128], &GuestPrunedMerkleProof)>,
    transcript: &mut GuestTranscript,
) -> Result<(), &'static str> {
    #[cfg(all(feature = "zk", feature = "inline_rom_only", not(feature = "nonzk")))]
    let (zeta, target_claim, yr_u_openings_opt) = {
        let (cm_yr_u, yr_s_u, u_openings, u_merkle) = zk_final.ok_or("missing zk_final")?;
        transcript.absorb_hash(b"ligerito-zk-yru-cm", cm_yr_u);
        transcript.absorb_gf128(b"ligerito-zk-yrsu", yr_s_u);
        let zeta = transcript.challenge_nonzero();
        transcript.absorb_gf128_slice(b"ligerito-zk-yr-masked", yr);
        if !transcript.verify_pow(final_proof.pow_nonce, LIGERITO_POW_BITS) {
            return Err("invalid PoW nonce");
        }
        let queries = transcript.challenge_distinct_queries(1usize << log_rows_cur, num_queries);
        if !verify_level_openings(cm_cur, log_rows_cur, col_len, &queries, final_proof) {
            return Err("ZK final Merkle check failed");
        }
        if u_openings.len() != queries.len() {
            return Err("ZK yr_u openings length mismatch");
        }
        let mut u_leaves = vec![[0u8; 32]; u_openings.len()];
        for (v, dst) in u_openings.iter().zip(u_leaves.iter_mut()) {
            hash_gf128_row_leaf_into(core::slice::from_ref(v), dst);
        }
        if !verify_pruned_owned(cm_yr_u, log_rows_cur, &queries, u_leaves, u_merkle) {
            return Err("ZK yr_u Merkle check failed");
        }
        (zeta, running_claim + zeta * yr_s_u, Some((queries, u_openings)))
    };
    #[cfg(not(all(feature = "zk", feature = "inline_rom_only", not(feature = "nonzk"))))]
    let (zeta, target_claim, yr_u_openings_opt) = if let Some((cm_yr_u, yr_s_u, u_openings, u_merkle)) = zk_final {
        transcript.absorb_hash(b"ligerito-zk-yru-cm", cm_yr_u);
        transcript.absorb_gf128(b"ligerito-zk-yrsu", yr_s_u);
        let zeta = transcript.challenge_nonzero();
        transcript.absorb_gf128_slice(b"ligerito-zk-yr-masked", yr);
        if !transcript.verify_pow(final_proof.pow_nonce, LIGERITO_POW_BITS) {
            return Err("invalid PoW nonce");
        }
        let queries = transcript.challenge_distinct_queries(1usize << log_rows_cur, num_queries);
        if !verify_level_openings(cm_cur, log_rows_cur, col_len, &queries, final_proof) {
            return Err("ZK final Merkle check failed");
        }
        if u_openings.len() != queries.len() {
            return Err("ZK yr_u openings length mismatch");
        }
        let mut u_leaves = vec![[0u8; 32]; u_openings.len()];
        for (v, dst) in u_openings.iter().zip(u_leaves.iter_mut()) {
            hash_gf128_row_leaf_into(core::slice::from_ref(v), dst);
        }
        if !verify_pruned_owned(cm_yr_u, log_rows_cur, &queries, u_leaves, u_merkle) {
            return Err("ZK yr_u Merkle check failed");
        }
        (zeta, running_claim + zeta * yr_s_u, Some((queries, u_openings)))
    } else {
        transcript.absorb_gf128_slice(b"ligerito-yr", yr);
        if !transcript.verify_pow(final_proof.pow_nonce, LIGERITO_POW_BITS) {
            return Err("invalid PoW nonce");
        }
        let queries = transcript.challenge_distinct_queries(1usize << log_rows_cur, num_queries);
        if !verify_level_openings(cm_cur, log_rows_cur, col_len, &queries, final_proof) {
            return Err("final Merkle check failed");
        }
        (GuestGf128::ZERO, running_claim, Some((queries, &[][..])))
    };

    let (queries, u_openings) = yr_u_openings_opt.unwrap();
    #[cfg(all(feature = "zk", feature = "inline_rom_only", not(feature = "nonzk")))]
    let is_zk_final = true;
    #[cfg(not(all(feature = "zk", feature = "inline_rom_only", not(feature = "nonzk"))))]
    let is_zk_final = zk_final.is_some();
    let expected_claim = basis.eval_inner_split(yr, is_zk_final);
    if expected_claim != target_claim {
        return Err("final inner product mismatch");
    }

    let eq_final = eq_table(rs_chal);
    let cw_vals = rs_cur.eval_at_queries(yr, &queries);
    if is_zk_final {
        for ((row, &cw_q), &uq) in final_proof
            .opened_rows
            .iter()
            .zip(&cw_vals)
            .zip(u_openings)
        {
            if dot(row, &eq_final) + zeta * uq != cw_q {
                return Err("ZK final Ligero row check failed");
            }
        }
    } else {
        for (row, &cw_q) in final_proof.opened_rows.iter().zip(&cw_vals) {
            if dot(row, &eq_final) != cw_q {
                return Err("final Ligero row check failed");
            }
        }
    }
    Ok(())
}

#[cfg(not(all(feature = "zk", feature = "inline_rom_only", not(feature = "nonzk"))))]
#[inline(never)]
pub fn verify_multilinear(
    commitment: &GuestLigeritoCommitment,
    point: &[GuestGf128],
    value: GuestGf128,
    proof: &GuestLigeritoProof,
    transcript: &mut GuestTranscript,
) -> Result<(), &'static str> {
    if !(LIGERITO_MIN_LOG_SIZE..=LIGERITO_MAX_LOG_SIZE).contains(&commitment.log_size) {
        return Err("Ligerito commitment log_size out of range");
    }
    let cfg = GuestLigeritoConfig::for_log_size(commitment.log_size);
    verify_multilinear_with_config(&cfg, commitment, point, value, proof, transcript)
}

#[cfg(feature = "zk")]
pub(crate) enum AnyLigeritoProof<'a, 'b> {
    #[cfg(not(all(feature = "inline_rom_only", not(feature = "nonzk"))))]
    Plain(&'a GuestLigeritoProof),
    Zk {
        proof: &'a crate::zk::GuestLigeritoZkProof,
        zk: Option<&'a mut crate::zk::GuestZkVerifierCtx<'b>>,
    },
}

#[cfg(not(feature = "zk"))]
pub(crate) enum AnyLigeritoProof<'a, 'b> {
    Plain(&'a GuestLigeritoProof),
    _Phantom(core::marker::PhantomData<&'b ()>),
}

#[inline(never)]
pub(crate) fn verify_multilinear_impl(
    cfg: &GuestLigeritoConfig,
    commitment: &GuestLigeritoCommitment,
    point: &[GuestGf128],
    value: GuestGf128,
    mut any_proof: AnyLigeritoProof<'_, '_>,
    transcript: &mut GuestTranscript,
) -> Result<(), &'static str> {
    #[cfg(all(feature = "zk", feature = "inline_rom_only", not(feature = "nonzk")))]
    let is_zk = true;
    #[cfg(all(feature = "zk", not(all(feature = "inline_rom_only", not(feature = "nonzk")))))]
    let is_zk = matches!(any_proof, AnyLigeritoProof::Zk { .. });
    #[cfg(not(feature = "zk"))]
    let is_zk = false;

    if !cfg.is_valid() || commitment.log_size != cfg.log_size || point.len() != cfg.log_size {
        return Err("Ligerito invalid config or point length");
    }
    let steps = cfg.recursive_steps();
    let (
        rec_cms,
        rec_proofs,
        rec_s,
        init_proof,
        init_s,
        final_proof,
    ) = match any_proof {
        #[cfg(not(all(feature = "zk", feature = "inline_rom_only", not(feature = "nonzk"))))]
        AnyLigeritoProof::Plain(proof) => {
            if cfg.num_queries < LIGERITO_QUERIES_120BIT {
                return Err("num_queries below 120-bit security minimum");
            }
            if proof.recursive_commitments.len() != steps
                || proof.recursive_proofs.len() != steps - 1
                || proof.recursive_s.len() != steps - 1
            {
                return Err("Ligerito proof level count mismatch");
            }
            (
                &proof.recursive_commitments,
                &proof.recursive_proofs,
                &proof.recursive_s,
                &proof.initial_proof,
                proof.initial_s,
                &proof.final_proof,
            )
        }
        #[cfg(not(feature = "zk"))]
        AnyLigeritoProof::_Phantom(_) => unreachable!(),
        #[cfg(feature = "zk")]
        AnyLigeritoProof::Zk { proof: zp, .. } => {
            if cfg.num_queries < LIGERITO_QUERIES_120BIT {
                return Err("num_queries below 120-bit security minimum");
            }
            if zp.recursive_commitments.len() != steps
                || zp.recursive_proofs.len() != steps - 1
                || zp.recursive_s.len() != steps - 1
                || zp.step_sumchecks.len() != steps
            {
                return Err("ZK-Ligerito proof level count mismatch");
            }
            (
                &zp.recursive_commitments,
                &zp.recursive_proofs,
                &zp.recursive_s,
                &zp.initial_proof,
                zp.initial_s,
                &zp.final_proof,
            )
        }
    };

    let (r_col, r_row) = point.split_at(cfg.initial_k);
    let r_row_eff: Vec<GuestGf128>;
    let r_row_ref = if is_zk {
        r_row_eff = r_row.iter().map(|&r| GuestGf128::ONE + r).collect();
        r_row_eff.as_slice()
    } else {
        r_row
    };

    cfg.absorb_into(transcript);
    transcript.absorb_hash(b"ligerito-cm0", &commitment.root);
    transcript.absorb_gf128_slice(b"ligerito-point", point);
    transcript.absorb_gf128(b"ligerito-value", value);

    #[cfg(feature = "zk")]
    let u0_idx = cfg.initial_k * 3;
    #[cfg(feature = "zk")]
    let mut mask_off = u0_idx + 1;
    #[cfg(feature = "zk")]
    let mut sc_claims = Vec::with_capacity(if is_zk { 2 * (steps + 1) } else { 0 });

    #[cfg(feature = "zk")]
    let mut shared_sc_mask_base: Option<usize> = None;
    #[cfg(feature = "zk")]
    if let AnyLigeritoProof::Zk { proof: zp, ref mut zk } = any_proof {
        if let Some(zk_ctx) = zk.as_deref_mut() {
            let total_sc_mask_len =
                cfg.initial_k * 3 + 1 + cfg.ks.iter().map(|&k| k * 3).sum::<usize>();
            let base = zk_ctx.alloc_rand_slots(total_sc_mask_len)?;
            if zp.sc_mask_proof.is_some() {
                return Err("unexpected standalone sc_mask_proof in shared ZK mode");
            }
            if zp.cm_sc_mask != [0u8; 32] || zp.sc_mask_log_m != 0 {
                return Err("non-zero sc_mask metadata in shared ZK mode");
            }
            shared_sc_mask_base = Some(base);
        } else {
            transcript.absorb_hash(b"ligerito-zk-sc-cm", &zp.cm_sc_mask);
            transcript.absorb_u64(b"ligerito-zk-sc-logm", zp.sc_mask_log_m as u64);
        }
    }

    let (rho_0, mut running_claim) = match any_proof {
        #[cfg(not(all(feature = "zk", feature = "inline_rom_only", not(feature = "nonzk"))))]
        AnyLigeritoProof::Plain(proof) => {
            let col_sc = GuestSumcheckProof {
                rounds: proof.col_eval_rounds.clone(),
            };
            let (rho, col_final) = verify_sumcheck(&col_sc, value, cfg.initial_k, 2, transcript)
                .ok_or("Ligerito column sumcheck failed")?;
            let inv_eq_col = eq_eval(r_col, &rho)
                .inv()
                .ok_or("degenerate eq(r_col, rho_0)")?;
            (rho, col_final * inv_eq_col)
        }
        #[cfg(not(feature = "zk"))]
        AnyLigeritoProof::_Phantom(_) => unreachable!(),
        #[cfg(feature = "zk")]
        AnyLigeritoProof::Zk { proof: zp, .. } => {
            transcript.absorb_gf128(b"zk-sc-mask-sum", zp.col_eval_sc.mask_sum);
            let rho_col = transcript.challenge_nonzero();
            let (rho, masked_col_final) = verify_sumcheck(
                &zp.col_eval_sc.masked_rounds,
                value + rho_col * zp.col_eval_sc.mask_sum,
                cfg.initial_k,
                2,
                transcript,
            )
            .ok_or("ZK column sumcheck failed")?;
            let u0_blind = zp.col_eval_sc.mask_eval;
            transcript.absorb_gf128(b"zk-sc-mask-eval", u0_blind);
            let eq_col_val = eq_eval(r_col, &rho);
            if eq_col_val.is_zero() {
                return Err("degenerate eq(r_col, rho_0)");
            }
            sc_claims.push(crate::zk::GuestZkSmallLinearClaim {
                offset: 0,
                weights: crate::zk::mask_linear_weights_for_sum(cfg.initial_k, 2),
                value: zp.col_eval_sc.mask_sum,
            });
            let mut col_eval_w = crate::zk::mask_linear_weights_for_eval(&rho, 2);
            for w in &mut col_eval_w {
                crate::sys_gf128_mul(&mut w.0, &rho_col.0);
            }
            col_eval_w.push(eq_col_val);
            sc_claims.push(crate::zk::GuestZkSmallLinearClaim {
                offset: 0,
                weights: col_eval_w,
                value: masked_col_final + eq_col_val * u0_blind,
            });
            (rho, u0_blind)
        }
    };

    let last_dim = *cfg.log_dims.last().unwrap();
    let log_rows0 = cfg.initial_log_m + LIGERITO_LOG_INV_RATE;
    let mut basis = VerifierBasis::new(r_row_ref);
    verify_ligerito_queries_step(
        &commitment.root,
        Some(&rec_cms[0]),
        log_rows0,
        1usize << cfg.initial_k,
        cfg.initial_log_m,
        last_dim,
        &rho_0,
        init_proof,
        init_s,
        &mut basis,
        cfg.num_queries,
        true,
        is_zk,
        &mut running_claim,
        transcript,
    )?;

    #[allow(unused_mut, unused_variables)]
    let mut sc_cursor = 0usize;

    for step in 0..steps {
        let k = cfg.ks[step];
        let rs_chal = match any_proof {
            #[cfg(not(all(feature = "zk", feature = "inline_rom_only", not(feature = "nonzk"))))]
            AnyLigeritoProof::Plain(proof) => {
                if sc_cursor + k > proof.sumcheck_rounds.len() {
                    return Err("truncated sumcheck rounds");
                }
                let mut ch = Vec::with_capacity(k);
                for round in &proof.sumcheck_rounds[sc_cursor..sc_cursor + k] {
                    if round.coeffs.len() != 2 {
                        return Err("bad sumcheck round degree");
                    }
                    transcript.absorb_gf128_slice(b"sc-round", &round.coeffs);
                    let r = transcript.challenge_gf128();
                    running_claim = round.eval_at(running_claim, r);
                    basis.fold(r);
                    ch.push(r);
                }
                sc_cursor += k;
                ch
            }
            #[cfg(not(feature = "zk"))]
            AnyLigeritoProof::_Phantom(_) => unreachable!(),
            #[cfg(feature = "zk")]
            AnyLigeritoProof::Zk { proof: zp, .. } => {
                let (ch, step_final) = if step == 0 {
                    let s0_sc = &zp.step_sumchecks[0];
                    let rho_s0 = transcript.challenge_nonzero();
                    transcript.absorb_gf128(b"zk-sc-mask-sum", s0_sc.mask_sum);
                    let (ch0, masked_s0_final) = verify_sumcheck(
                        &s0_sc.masked_rounds,
                        running_claim + s0_sc.mask_sum,
                        k,
                        2,
                        transcript,
                    )
                    .ok_or("ZK recursive sumcheck failed")?;
                    transcript.absorb_gf128(b"zk-sc-mask-eval", s0_sc.mask_eval);
                    let mut ws0 = alloc::vec::Vec::with_capacity(1 + 3 * k);
                    ws0.push(GuestGf128::ONE);
                    for mut w in crate::zk::mask_linear_weights_for_sum(k, 2) {
                        crate::sys_gf128_mul(&mut w.0, &rho_s0.0);
                        ws0.push(w);
                    }
                    sc_claims.push(crate::zk::GuestZkSmallLinearClaim {
                        offset: u0_idx,
                        weights: ws0,
                        value: s0_sc.mask_sum,
                    });
                    sc_claims.push(crate::zk::GuestZkSmallLinearClaim {
                        offset: mask_off,
                        weights: crate::zk::mask_linear_weights_for_eval(&ch0, 2),
                        value: s0_sc.mask_eval,
                    });
                    mask_off += k * 3;
                    (ch0, masked_s0_final + rho_s0 * s0_sc.mask_eval)
                } else {
                    let (ch, sf, _) = crate::zk::verify_masked_sumcheck(
                        &zp.step_sumchecks[step],
                        running_claim,
                        k,
                        2,
                        transcript,
                    )
                    .ok_or("ZK recursive sumcheck failed")?;
                    crate::zk::push_sc_mask_claims(
                        &mut sc_claims,
                        &mut mask_off,
                        &ch,
                        &zp.step_sumchecks[step],
                    );
                    (ch, sf)
                };
                for &r in &ch {
                    basis.fold(r);
                }
                running_claim = step_final;
                ch
            }
        };

        let log_m_cur = cfg.log_dims[step] + usize::from(is_zk);
        let log_rows_cur = log_m_cur + LIGERITO_LOG_INV_RATE;
        let cm_cur = &rec_cms[step];

        if step == steps - 1 {
            let rs_cur = GuestBinaryRsCode::new(log_m_cur, log_rows_cur);
            let (yr_slice, yr_cm_opt) = match any_proof {
                #[cfg(not(all(feature = "zk", feature = "inline_rom_only", not(feature = "nonzk"))))]
                AnyLigeritoProof::Plain(proof) => {
                    if sc_cursor != proof.sumcheck_rounds.len() {
                        return Err("trailing sumcheck rounds");
                    }
                    (proof.yr.as_slice(), None)
                }
                #[cfg(not(feature = "zk"))]
                AnyLigeritoProof::_Phantom(_) => unreachable!(),
                #[cfg(feature = "zk")]
                AnyLigeritoProof::Zk { proof: zp, .. } => (
                    zp.yr_masked.as_slice(),
                    Some((
                        &zp.cm_yr_u,
                        zp.yr_s_u,
                        zp.yr_u_openings.as_slice(),
                        &zp.yr_u_merkle,
                    )),
                ),
            };
            if yr_slice.len() != (1usize << log_m_cur) {
                return Err("yr length mismatch");
            }
            verify_ligerito_final_openings(
                cm_cur,
                log_rows_cur,
                1usize << k,
                cfg.num_queries,
                &rs_cur,
                &rs_chal,
                yr_slice,
                final_proof,
                &basis,
                running_claim,
                yr_cm_opt,
                transcript,
            )?;
            #[cfg(feature = "zk")]
            if let AnyLigeritoProof::Zk { proof: zp, zk } = any_proof {
                if let Some(base) = shared_sc_mask_base {
                    let zk_ctx = zk.ok_or("missing shared zk_ctx")?;
                    for c in &sc_claims {
                        zk_ctx.push_shifted_linear_claim(base, c);
                    }
                    return Ok(());
                }
                let sm = zp
                    .sc_mask_proof
                    .as_ref()
                    .ok_or("missing standalone sc_mask_proof")?;
                return crate::zk::verify_small_linear_claims(
                    &zp.cm_sc_mask,
                    zp.sc_mask_log_m,
                    &sc_claims,
                    sm,
                    transcript,
                );
            }
            return Ok(());
        }

        verify_ligerito_queries_step(
            cm_cur,
            Some(&rec_cms[step + 1]),
            log_rows_cur,
            1usize << k,
            log_m_cur,
            last_dim + usize::from(is_zk),
            &rs_chal,
            &rec_proofs[step],
            rec_s[step],
            &mut basis,
            cfg.num_queries,
            false,
            false,
            &mut running_claim,
            transcript,
        )?;
    }

    unreachable!()
}

#[cfg(not(all(feature = "zk", feature = "inline_rom_only", not(feature = "nonzk"))))]
#[inline(never)]
pub fn verify_multilinear_with_config(
    cfg: &GuestLigeritoConfig,
    commitment: &GuestLigeritoCommitment,
    point: &[GuestGf128],
    value: GuestGf128,
    proof: &GuestLigeritoProof,
    transcript: &mut GuestTranscript,
) -> Result<(), &'static str> {
    verify_multilinear_impl(
        cfg,
        commitment,
        point,
        value,
        AnyLigeritoProof::Plain(proof),
        transcript,
    )
}
