//! Fixed-window Continuations & Cross-Segment State/RAM Linkage (Phase 5A).
//!
//! Splits arbitrarily long RV64IM + Precompiles executions into fixed power-of-two
//! windows (`T_seg = 2^window_log_cycles`), commits and proves all segments in
//! parallel (`rayon`), and cryptographically links across every segment boundary:
//! - Control flow (`start_mpc`, `final_mpc`, `next_mpc`, including `JALR`)
//! - Full virtual register file (`x0..x63`) via `RegEndLink` on `comp 8, 14, 15`
//! - Arbitrary sparse (up to 28-bit / 2 GiB) RAM via chained `RamDeltaLink` on
//!   `comp 9, 16..16+ram_d` (`M_s = M_0^pub + sum_{u < s} Delta_u`), zero extra
//!   per-cycle committed bits (`<= 1024 bits/cycle` preserved!).

use crate::ccs::{CcsPluginRegistry, DualCcsSpec};
use crate::field::{eq_table, ByteBitLut, Gf128};
use crate::magnetar::{
    commit_magnetar_segment, commit_magnetar_segment_zk, committed_rom_digest,
    finish_magnetar_open, finish_magnetar_open_zk, prove_magnetar_committed_with_rom_commitment,
    prove_magnetar_committed_zk_with_rom_commitment, push_onehot_claims, push_word_claim,
    push_zk_onehot_claims, push_zk_verify_onehot_claims, push_zk_verify_word_claim,
    push_zk_word_claim, rom_digest, verify_magnetar_before_open,
    verify_magnetar_before_open_committed_rom_with_ccs, verify_magnetar_zk_before_open,
    verify_magnetar_zk_before_open_committed_rom_with_ccs, CommittedRom, CommittedRomHeader,
    MagnetarError, MagnetarProof, MagnetarTimings, MagnetarZkProof,
};
use crate::mem_cont::{
    commit_mem_scrub, commit_mem_scrub_zk, prove_mem_cont_segment, prove_mem_cont_segment_inner,
    prove_mem_scrub, prove_mem_scrub_zk, verify_mem_cont_segment, verify_mem_cont_segment_inner,
    verify_mem_scrub, verify_mem_scrub_zk, MemContChallenges, MemContError, MemContSegmentProof,
    MemScrubProof, MemScrubZkProof, MemTableWitness, ProverClaims, VerifierClaims,
};
use crate::mosaic::{
    verify_mosaic, verify_mosaic_zk_with_ctx, BitClaim, MosaicError, ZkBitClaim,
    ZkVerifyBitClaim,
};
use crate::rng::ZkRng;
use crate::rv64i::{
    execute_segment_auto_align_with_hints_and_ccs, HintTape, PreprocessedRom, Rv64Error,
    NUM_VIRTUAL_REGS, REG_ADDR_BITS, REG_PUB_IO_0,
};
use crate::sparse_ram::{PagedRam, SparseInitialRam, SplitEqLookup};
use crate::sumcheck::{verify_sumcheck, SumcheckProof};
use crate::transcript::Transcript;
use crate::twist_shout::{
    prove_addr_virtualization_inner, verify_addr_virtualization_inner, AddrVirtProof,
    TwistShoutError,
};
use crate::virtual_spartan::VirtualSpartanBoundaries;
use crate::zk_sumcheck::{
    prove_product2_rounds_opt, ZkLinear, ZkProverCtx, ZkVal, ZkVerifierCtx,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ContinuationError {
    #[error("execution error in segment {0}: {1}")]
    Exec(usize, Rv64Error),
    #[error("segment {0} boundary split inside a precompile DMA stub (adjust window_log_cycles)")]
    CrossSegmentPrecompileStub(usize),
    #[error("invalid continuation parameters: {0}")]
    InvalidParams(&'static str),
    #[error("program did not halt within max_segments={0}")]
    SegmentLimit(usize),
    #[error("continuation verification failed: {0}")]
    Verify(&'static str),
    #[error(transparent)]
    Magnetar(#[from] MagnetarError),
    #[error(transparent)]
    TwistShout(#[from] TwistShoutError),
    #[error(transparent)]
    Mosaic(#[from] MosaicError),
    #[error(transparent)]
    MemCont(#[from] MemContError),
}

mod serde_regs64 {
    use super::NUM_VIRTUAL_REGS;
    use serde::de::{Error, SeqAccess, Visitor};
    use serde::{Deserializer, Serializer};
    use std::fmt;

    pub fn serialize<S: Serializer>(
        regs: &[u64; NUM_VIRTUAL_REGS],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(regs.iter().copied())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<[u64; NUM_VIRTUAL_REGS], D::Error> {
        struct RegsVisitor;
        impl<'de> Visitor<'de> for RegsVisitor {
            type Value = [u64; NUM_VIRTUAL_REGS];
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                write!(f, "a sequence of {} u64 registers", NUM_VIRTUAL_REGS)
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut out = [0u64; NUM_VIRTUAL_REGS];
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = seq
                        .next_element()?
                        .ok_or_else(|| Error::invalid_length(i, &self))?;
                }
                Ok(out)
            }
        }
        deserializer.deserialize_seq(RegsVisitor)
    }
}

/// Public segment execution boundary state (authenticated via `seg_ctx` digest).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SegmentBoundary {
    pub seg_idx: usize,
    pub log_cycles: usize,
    /// Number of active executed cycles in this segment (`1 <= active_cycles <= 2^log_cycles`).
    /// When `active_cycles < 2^log_cycles` (auto-aligned precompile stub boundary), cycles
    /// `active_cycles..2^log_cycles` are deterministically padded with self-looping `halt_mpc`.
    pub active_cycles: usize,
    pub start_mpc: u32,
    pub final_mpc: u32,
    pub next_mpc: u32,
    /// `arch_first_u32()` of ROM entry `next_mpc` (verified directly in inline mode, or opened
    /// cryptographically against `CommittedRom` via `RomOpeningProof` in succinct ROM mode).
    pub next_arch_first_u32: u32,
    #[serde(with = "serde_regs64")]
    pub start_regs: [u64; NUM_VIRTUAL_REGS],
    #[serde(with = "serde_regs64")]
    pub end_regs: [u64; NUM_VIRTUAL_REGS],
}

impl SegmentBoundary {
    pub fn digest(&self) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b"magnetar-seg-boundary-v2");
        h.update((self.seg_idx as u64).to_le_bytes());
        h.update((self.log_cycles as u64).to_le_bytes());
        h.update((self.active_cycles as u64).to_le_bytes());
        h.update(self.start_mpc.to_le_bytes());
        h.update(self.final_mpc.to_le_bytes());
        h.update(self.next_mpc.to_le_bytes());
        h.update(self.next_arch_first_u32.to_le_bytes());
        for &r in &self.start_regs {
            h.update(r.to_le_bytes());
        }
        for &r in &self.end_regs {
            h.update(r.to_le_bytes());
        }
        h.finalize().into()
    }

    /// Salted hiding commitment digest `H("magnetar-salted-seg-boundary-v1" || salt || self.digest())`.
    pub fn salted_digest(&self, salt: &[u8; 32]) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b"magnetar-salted-seg-boundary-v1");
        h.update(salt);
        h.update(self.digest());
        h.finalize().into()
    }
}

/// Cryptographically hiding commitment to a [`SegmentBoundary`] with a 256-bit salt.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SaltedBoundaryCommitment {
    pub digest: [u8; 32],
}

/// Commit a [`SegmentBoundary`] with fresh 256-bit randomness from `rng`, returning
/// `(commitment, salt_opening)`.
pub fn commit_salted_boundary(
    boundary: &SegmentBoundary,
    rng: &mut ZkRng,
) -> (SaltedBoundaryCommitment, [u8; 32]) {
    let mut salt = [0u8; 32];
    rng.fill_bytes(&mut salt);
    let cm = SaltedBoundaryCommitment {
        digest: boundary.salted_digest(&salt),
    };
    (cm, salt)
}

/// Verify that `(boundary, salt)` opens `cm`.
pub fn verify_salted_boundary(
    boundary: &SegmentBoundary,
    salt: &[u8; 32],
    cm: &SaltedBoundaryCommitment,
) -> bool {
    boundary.salted_digest(salt) == cm.digest
}

/// Sum-check proof linking `Delta(r_bit, r_k) = sum_j wa(r_k, j) * inc(r_bit, j)`
/// directly to committed MosaicPCS components (`comp_inc` + `comp_wa_onehot`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DeltaLinkProof {
    pub delta_eval: Gf128,
    pub sumcheck: SumcheckProof,
    pub wa_eval: Gf128,
    pub inc_eval: Gf128,
    pub addr_virt_proof: AddrVirtProof,
}

/// Proof for one fixed execution window + its O(1) outbound register & RAM links.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SegmentProof {
    pub boundary: SegmentBoundary,
    pub proof: MagnetarProof,
    /// Mandatory on ALL segments `0..S` (including the final halted segment `S - 1`,
    /// binding `end_regs` and `SYS_COMMIT` registers `x36..x39` to committed `comp_inc` / `comp_wa_onehot`).
    pub reg_end_link: DeltaLinkProof,
    /// O(1)-boundary cross-segment offline memory checking proof (`TAG_MEM_CONT`).
    pub mem_cont: MemContSegmentProof,
}

/// Complete multi-segment Magnetar continuation proof!
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SegmentedProof {
    pub window_log_cycles: usize,
    pub segments: Vec<SegmentProof>,
    /// Global InitScrub / FinalScrub proof closing all `mem_cont` accumulators.
    pub mem_scrub: MemScrubProof,
    /// Final architectural registers `x0..x31` of the last halted segment.
    pub final_regs: [u64; 32],
    /// Committed 32-byte guest public output digest (`SYS_COMMIT` -> `x36..x39`).
    pub public_io_digest: [u8; 32],
}

/// Pre-compression ZK segment proof + salted boundary witness for [`crate::tree_recursion::ContinuationRecursiveProver`].
///
/// **Privacy note**: `SegmentZkProof` carries `boundary` and `boundary_salt` in cleartext as private
/// `HintTape` inputs for the `WrapContSegZk` bare-metal guest verifier ELF (`ProofBundle::is_zk() == false`,
/// `ProofBundle::has_zk_segments() == true`). Compress via `ContinuationRecursiveProver::compress_continuation_zk`
/// to obtain a standalone 120-bit Zero-Knowledge root proof (`ProofKind::ContinuationRecursiveZk`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SegmentZkProof {
    pub boundary: SegmentBoundary,
    pub boundary_salt: [u8; 32],
    pub boundary_commitment: SaltedBoundaryCommitment,
    /// Telescoping 256-bit ring salt blinding `start_regs_digest` and `(read_prod, write_prod)` in `WrapContSegZk`.
    pub start_link_salt: [u8; 32],
    /// Telescoping 256-bit ring salt (`seg[u].end_link_salt == seg[(u + 1) % S].start_link_salt`).
    pub end_link_salt: [u8; 32],
    pub proof: MagnetarZkProof,
    /// Mandatory on ALL segments `0..S` (including the final halted segment `S - 1`).
    pub reg_end_link: DeltaLinkProof,
    /// O(1)-boundary cross-segment offline memory checking proof (`TAG_MEM_CONT`, ZK-masked).
    pub mem_cont: MemContSegmentProof,
}

/// Pre-compression multi-segment witness bundle of ZK-masked segment proofs ready for
/// `ContinuationRecursiveProver::compress_continuation_zk` (`ProofBundle::is_zk() == false`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SegmentedZkProof {
    pub window_log_cycles: usize,
    pub segments: Vec<SegmentZkProof>,
    /// Zero-Knowledge global InitScrub / FinalScrub proof closing all `mem_cont` accumulators.
    pub mem_scrub: MemScrubZkProof,
    /// Final architectural registers `x0..x31` of the last halted segment.
    pub final_regs: [u64; 32],
    /// Committed 32-byte guest public output digest (`SYS_COMMIT` -> `x36..x39`).
    pub public_io_digest: [u8; 32],
}

#[inline]
pub(crate) fn regs_to_sparse(regs: &[u64; NUM_VIRTUAL_REGS]) -> SparseInitialRam {
    let entries = regs
        .iter()
        .enumerate()
        .filter(|&(_, &v)| v != 0)
        .map(|(i, &v)| (i as u32, v))
        .collect();
    SparseInitialRam { entries }
}

#[inline]
pub(crate) fn eval_reg_array_mle(
    regs: &[u64; NUM_VIRTUAL_REGS],
    r_bit: &[Gf128],
    r_k: &[Gf128],
) -> Gf128 {
    let eq_bit = eq_table(r_bit);
    let lut = ByteBitLut::from_weights(&eq_bit);
    let eq_k = eq_table(r_k);
    let mut acc = Gf128::ZERO;
    for (k, &w) in regs.iter().enumerate() {
        if w != 0 {
            acc += eq_k[k] * lut.eval_u64(w);
        }
    }
    acc
}

#[inline]
pub(crate) fn vs_boundaries_for_parts(
    halt_mpc: u32,
    b: &SegmentBoundary,
) -> VirtualSpartanBoundaries {
    let t = 1usize << b.log_cycles;
    VirtualSpartanBoundaries {
        init_mpc: b.start_mpc,
        final_mpc: b.final_mpc,
        next_after_end: Some((b.next_mpc, b.next_arch_first_u32)),
        active_pad: if b.active_cycles < t {
            Some((b.active_cycles, halt_mpc))
        } else {
            None
        },
    }
}

#[inline]
pub(crate) fn vs_boundaries_for(
    rom: &PreprocessedRom,
    b: &SegmentBoundary,
) -> VirtualSpartanBoundaries {
    vs_boundaries_for_parts(rom.halt_mpc, b)
}

pub(crate) fn prove_delta_link_inner(
    digits: &[&[u8]],
    c_bits: usize,
    base_comp: usize,
    inc: &[u64],
    inc_comp_id: usize,
    r_bit: &[Gf128],
    r_k: &[Gf128],
    init_lin: Option<&ZkLinear>,
    mut zk: Option<&mut ZkProverCtx>,
    plain_claims: &mut Vec<BitClaim>,
    mut zk_claims: Option<&mut Vec<ZkBitClaim>>,
    transcript: &mut Transcript,
) -> (DeltaLinkProof, Option<ZkVal>) {
    let t = inc.len();
    let n = t.trailing_zeros() as usize;
    let d = digits.len();
    let eq_rk = SplitEqLookup::new(r_k);
    let eq_bit = eq_table(r_bit);
    let bit_lut = ByteBitLut::from_weights(&eq_bit);

    let mut wa_arr = vec![Gf128::ZERO; t];
    let mut inc_arr = vec![Gf128::ZERO; t];
    let delta_eval: Gf128 = (
        wa_arr.par_chunks_mut(1024),
        inc_arr.par_chunks_mut(1024),
    )
        .into_par_iter()
        .enumerate()
        .map(|(blk, (wc, ic))| {
            let base = blk * 1024;
            let mut acc = Gf128::ZERO;
            for k in 0..wc.len() {
                let j = base + k;
                let mut addr = 0usize;
                for c in 0..d {
                    addr |= (digits[c][j] as usize) << (c * c_bits);
                }
                let wv = eq_rk.get(addr);
                wc[k] = wv;
                let w_inc = inc[j];
                if w_inc != 0 {
                    let iv = bit_lut.eval_u64(w_inc);
                    ic[k] = iv;
                    acc += wv * iv;
                }
            }
            acc
        })
        .reduce(|| Gf128::ZERO, |a, b| a + b);

    let (sent_delta, delta_zv_opt) = if let Some(zctx) = zk.as_deref_mut() {
        if let Some(lin) = init_lin {
            transcript.absorb_gf128(b"cont-delta", delta_eval);
            (
                delta_eval,
                Some(ZkVal {
                    val: delta_eval,
                    lin: lin.clone(),
                }),
            )
        } else {
            let (d_blind, d_zv) = zctx.blind_wire(delta_eval, b"cont-delta", transcript);
            (d_blind, Some(d_zv))
        }
    } else {
        transcript.absorb_gf128(b"cont-delta", delta_eval);
        (delta_eval, None)
    };

    let (rounds, r_j, sc_final_zv) = prove_product2_rounds_opt(
        &mut wa_arr,
        &mut inc_arr,
        n,
        delta_zv_opt.as_ref().map(|z| z.val),
        delta_zv_opt.as_ref().map(|z| &z.lin),
        zk.as_deref_mut(),
        transcript,
    );
    let sumcheck = SumcheckProof { rounds };
    let wa_plain = wa_arr[0];
    let inc_plain = inc_arr[0];

    let (sent_wa, sent_inc, wa_lin_opt, inc_zv_opt) = if let Some(zctx) = zk.as_deref_mut() {
        let (wa_b, wa_zv) = zctx.blind_wire(wa_plain, b"cont-delta-wa", transcript);
        let (inc_b, inc_zv) = zctx.blind_wire(inc_plain, b"cont-delta-inc", transcript);
        let prod_zv = zctx.prove_product(&wa_zv, &inc_zv, transcript);
        zctx.assert_eq(&sc_final_zv.unwrap().lin, &prod_zv.lin);
        (wa_b, inc_b, Some(wa_zv.lin), Some(inc_zv))
    } else {
        transcript.absorb_gf128(b"cont-delta-wa", wa_plain);
        transcript.absorb_gf128(b"cont-delta-inc", inc_plain);
        (wa_plain, inc_plain, None, None)
    };

    let (addr_virt_proof, oh_claims, oh_zk) = prove_addr_virtualization_inner(
        digits,
        c_bits,
        r_k,
        &[&r_j],
        &[Gf128::ONE],
        wa_plain,
        wa_lin_opt.as_ref(),
        zk.as_deref_mut(),
        transcript,
    );

    if let (Some(zk_cls), Some(ohz), Some(inc_zv)) = (zk_claims.as_deref_mut(), oh_zk, inc_zv_opt) {
        push_zk_onehot_claims(zk_cls, base_comp, &ohz);
        push_zk_word_claim(zk_cls, inc_comp_id, r_bit, &r_j, inc_zv);
    } else {
        push_onehot_claims(plain_claims, base_comp, &oh_claims);
        push_word_claim(plain_claims, inc_comp_id, r_bit, &r_j, sent_inc);
    }

    (
        DeltaLinkProof {
            delta_eval: sent_delta,
            sumcheck,
            wa_eval: sent_wa,
            inc_eval: sent_inc,
            addr_virt_proof,
        },
        delta_zv_opt,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn prove_delta_link(
    digits: &[&[u8]],
    c_bits: usize,
    base_comp: usize,
    inc: &[u64],
    inc_comp_id: usize,
    r_bit: &[Gf128],
    r_k: &[Gf128],
    mosaic_claims: &mut Vec<BitClaim>,
    transcript: &mut Transcript,
) -> DeltaLinkProof {
    prove_delta_link_inner(
        digits,
        c_bits,
        base_comp,
        inc,
        inc_comp_id,
        r_bit,
        r_k,
        None,
        None,
        mosaic_claims,
        None,
        transcript,
    )
    .0
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_delta_link_inner(
    d: usize,
    c_bits: usize,
    base_comp: usize,
    inc_comp_id: usize,
    log_cycles: usize,
    r_bit: &[Gf128],
    r_k: &[Gf128],
    init_lin: Option<&ZkLinear>,
    proof: &DeltaLinkProof,
    mut zk: Option<&mut ZkVerifierCtx<'_>>,
    plain_claims: &mut Vec<BitClaim>,
    zk_claims: Option<&mut Vec<ZkVerifyBitClaim>>,
    transcript: &mut Transcript,
) -> Result<(Gf128, Option<ZkLinear>), ContinuationError> {
    if let Some(zctx) = zk.as_deref_mut() {
        let delta_lin = if let Some(lin) = init_lin {
            transcript.absorb_gf128(b"cont-delta", proof.delta_eval);
            lin.clone()
        } else {
            zctx.unblind_wire(proof.delta_eval, b"cont-delta", transcript)
                .map_err(ContinuationError::Verify)?
        };
        let (r_j, sc_final_lin) = zctx
            .verify_sumcheck(&proof.sumcheck, &delta_lin, log_cycles, 2, transcript)
            .map_err(ContinuationError::Verify)?;
        let wa_lin = zctx
            .unblind_wire(proof.wa_eval, b"cont-delta-wa", transcript)
            .map_err(ContinuationError::Verify)?;
        let inc_lin = zctx
            .unblind_wire(proof.inc_eval, b"cont-delta-inc", transcript)
            .map_err(ContinuationError::Verify)?;
        let prod_lin = zctx
            .verify_product(&wa_lin, &inc_lin, transcript)
            .map_err(ContinuationError::Verify)?;
        zctx.assert_eq(&sc_final_lin, &prod_lin);

        let (_, oh_zk) = verify_addr_virtualization_inner(
            d,
            c_bits,
            r_k,
            &[&r_j],
            &[Gf128::ONE],
            proof.wa_eval,
            Some(&wa_lin),
            &proof.addr_virt_proof,
            Some(zctx),
            transcript,
        )?;
        let zk_cls = zk_claims.ok_or(ContinuationError::Verify("missing zk_claims target"))?;
        push_zk_verify_onehot_claims(zk_cls, base_comp, &oh_zk.unwrap());
        push_zk_verify_word_claim(zk_cls, inc_comp_id, r_bit, &r_j, inc_lin);
        return Ok((proof.delta_eval, Some(delta_lin)));
    }

    transcript.absorb_gf128(b"cont-delta", proof.delta_eval);
    let (r_j, final_eval) =
        verify_sumcheck(&proof.sumcheck, proof.delta_eval, log_cycles, 2, transcript)
            .ok_or(ContinuationError::Verify("delta link sumcheck failed"))?;
    if final_eval != proof.wa_eval * proof.inc_eval {
        return Err(ContinuationError::Verify("delta link product check failed"));
    }
    transcript.absorb_gf128(b"cont-delta-wa", proof.wa_eval);
    transcript.absorb_gf128(b"cont-delta-inc", proof.inc_eval);

    let (oh_claims, _) = verify_addr_virtualization_inner(
        d,
        c_bits,
        r_k,
        &[&r_j],
        &[Gf128::ONE],
        proof.wa_eval,
        None,
        &proof.addr_virt_proof,
        None,
        transcript,
    )?;
    push_onehot_claims(plain_claims, base_comp, &oh_claims.unwrap());
    push_word_claim(plain_claims, inc_comp_id, r_bit, &r_j, proof.inc_eval);

    Ok((proof.delta_eval, None))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_delta_link(
    d: usize,
    c_bits: usize,
    base_comp: usize,
    inc_comp_id: usize,
    log_cycles: usize,
    r_bit: &[Gf128],
    r_k: &[Gf128],
    proof: &DeltaLinkProof,
    mosaic_claims: &mut Vec<BitClaim>,
    transcript: &mut Transcript,
) -> Result<Gf128, ContinuationError> {
    verify_delta_link_inner(
        d,
        c_bits,
        base_comp,
        inc_comp_id,
        log_cycles,
        r_bit,
        r_k,
        None,
        proof,
        None,
        mosaic_claims,
        None,
        transcript,
    )
    .map(|(v, _)| v)
}

/// Domain-separated SHA-256 digest of a 256-bit telescoping ZK ring salt (used at outer endpoints `seg == 0` and `seg == S - 1`).
pub fn hash_zk_ring_salt(salt: &[u8; 32]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"magnetar-zk-ring-v1");
    h.update(salt);
    h.finalize().into()
}

/// Domain-separated SHA-256 commitment to `(mpc, regs, salt)` for interior ZK continuation segment handoffs.
pub fn hash_salted_boundary_state(
    mpc: u32,
    regs: &[u64; NUM_VIRTUAL_REGS],
    salt: &[u8; 32],
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"magnetar-zk-state-v1");
    h.update(mpc.to_le_bytes());
    for &w in regs {
        h.update(w.to_le_bytes());
    }
    h.update(salt);
    h.finalize().into()
}

/// Derive a non-zero `GF(2^128)` multiplicative blinding factor from `(domain, salt)` for telescoping `TAG_MEM_CONT` products.
pub fn zk_gp_prf_factor(domain: &[u8], salt: &[u8; 32]) -> Gf128 {
    let mut h = Sha256::new();
    h.update(b"magnetar-zk-gp-blind-v1");
    h.update(domain);
    h.update(salt);
    let d: [u8; 32] = h.finalize().into();
    let lo = u64::from_le_bytes(d[0..8].try_into().unwrap());
    let hi = u64::from_le_bytes(d[8..16].try_into().unwrap());
    let x = Gf128((lo as u128) | ((hi as u128) << 64));
    if x.is_zero() {
        Gf128::ONE
    } else {
        x
    }
}

/// Leaf commitment for one continuation segment `s` in tree-recursive compression.
pub fn leaf_continuation_cm(
    seg_idx: u64,
    boundary_digest: &[u8; 32],
    seg_root: &[u8; 32],
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"magnetar-cont-leaf-cm-v1");
    h.update(seg_idx.to_le_bytes());
    h.update(boundary_digest);
    h.update(seg_root);
    h.finalize().into()
}

/// Binary tree merge commitment for two contiguous continuation subtrees.
pub fn node_continuation_cm(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"magnetar-cont-node-cm-v1");
    h.update(left);
    h.update(right);
    h.finalize().into()
}

/// Fold `S >= 1` leaf commitments using the deterministic balanced binary tree topology
/// (pair adjacent nodes, carry odd tail up to next layer).
pub fn fold_continuation_cm_tree(leaves: &[[u8; 32]]) -> [u8; 32] {
    assert!(!leaves.is_empty());
    let mut layer: Vec<[u8; 32]> = leaves.to_vec();
    while layer.len() > 1 {
        let mut next = Vec::with_capacity((layer.len() + 1) / 2);
        let mut i = 0;
        while i + 1 < layer.len() {
            next.push(node_continuation_cm(&layer[i], &layer[i + 1]));
            i += 2;
        }
        if i < layer.len() {
            next.push(layer[i]);
        }
        layer = next;
    }
    layer[0]
}

/// Derive global `MemContChallenges` from the binary commitment tree root `cm_root`
/// and `scrub_root` (tree-recursion-friendly Fiat–Shamir binding).
pub fn derive_mem_cont_challenges_tree(
    rom_digest_bytes: &[u8; 32],
    public_ram_digest: &[u8; 32],
    total_segments: u64,
    cm_root: &[u8; 32],
    scrub_root: &[u8; 32],
) -> MemContChallenges {
    let mut t = Transcript::new(b"magnetar-mem-cont-tree-v1");
    t.absorb_bytes(b"rom-digest", rom_digest_bytes);
    t.absorb_bytes(b"init-ram-digest", public_ram_digest);
    t.absorb_u64(b"num-segs", total_segments);
    t.absorb_bytes(b"cm-root", cm_root);
    t.absorb_bytes(b"scrub-root", scrub_root);
    MemContChallenges::sample(&mut t)
}

/// Canonical 32-byte digest of `MemContChallenges` for `ContinuationStatement` binding.
pub fn hash_mem_cont_challenges(ch: &MemContChallenges) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"magnetar-mem-cont-ch-v1");
    h.update(ch.gamma.to_le_bytes());
    for b in &ch.beta {
        h.update(b.to_le_bytes());
    }
    for r in &ch.r_bit6 {
        h.update(r.to_le_bytes());
    }
    h.finalize().into()
}

fn derive_mem_cont_challenges_digests(
    rom: &PreprocessedRom,
    public_ram_digest: &[u8; 32],
    boundary_digests: &[[u8; 32]],
    seg_roots: &[[u8; 32]],
    scrub_root: &[u8; 32],
) -> MemContChallenges {
    let mut t = Transcript::new(b"magnetar-mem-cont-v1");
    t.absorb_bytes(b"rom-digest", &rom_digest(rom));
    t.absorb_bytes(b"init-ram-digest", public_ram_digest);
    t.absorb_u64(b"num-segs", boundary_digests.len() as u64);
    for (bd, root) in boundary_digests.iter().zip(seg_roots.iter()) {
        t.absorb_bytes(b"seg-boundary", bd);
        t.absorb_bytes(b"seg-root", root);
    }
    t.absorb_bytes(b"scrub-root", scrub_root);
    MemContChallenges::sample(&mut t)
}

fn derive_mem_cont_challenges(
    rom: &PreprocessedRom,
    public_ram_digest: &[u8; 32],
    boundaries: &[SegmentBoundary],
    seg_roots: &[[u8; 32]],
    scrub_root: &[u8; 32],
) -> MemContChallenges {
    let digests: Vec<[u8; 32]> = boundaries.iter().map(|b| b.digest()).collect();
    derive_mem_cont_challenges_digests(rom, public_ram_digest, &digests, seg_roots, scrub_root)
}

/// Execute one segment starting at `(cur_mpc, cur_regs)` with fixed `window_log_cycles`.
///
/// If the power-of-two boundary lands inside a multi-uop precompile DMA stub,
/// `execute_segment_auto_align_with_hints` automatically rolls back ONLY the incomplete
/// tail stub (`active_cycles..2^window_log_cycles`) and deterministically pads the tail
/// with `halt_mpc`, keeping `log_cycles == window_log_cycles` fixed! Only fails with
/// `CrossSegmentPrecompileStub` if a single atomic precompile stub exceeds the entire window.
#[allow(clippy::too_many_arguments)]
fn execute_segment_aligned(
    rom: &PreprocessedRom,
    ram: &mut PagedRam,
    hint_tape: &mut HintTape,
    cur_mpc: u32,
    cur_regs: [u64; NUM_VIRTUAL_REGS],
    window_log_cycles: usize,
    seg_idx: usize,
    ccs_registry: Option<&CcsPluginRegistry>,
) -> Result<(crate::rv64i::SegmentExecution, usize), ContinuationError> {
    let seg_cycles = 1usize << window_log_cycles;
    let exec = execute_segment_auto_align_with_hints_and_ccs(
        rom,
        ram,
        SparseInitialRam::new(),
        hint_tape,
        cur_mpc,
        cur_regs,
        seg_cycles,
        ccs_registry,
    )
    .map_err(|e| ContinuationError::Exec(seg_idx, e))?;

    if !exec.halted && rom.is_in_precompile_stub(exec.next_mpc) {
        return Err(ContinuationError::CrossSegmentPrecompileStub(seg_idx));
    }
    Ok((exec, window_log_cycles))
}

/// Execute `rom` across fixed windows of `2^window_log_cycles` virtual cycles, commit &
/// prove all segments in parallel via 2-Pass `TAG_MEM_CONT` O(1) memory checking.
pub fn prove_segmented(
    rom: &PreprocessedRom,
    initial_ram: &SparseInitialRam,
    window_log_cycles: usize,
    max_segments: usize,
) -> Result<(SegmentedProof, Vec<MagnetarTimings>), ContinuationError> {
    let mut hint = HintTape::default();
    prove_segmented_with_hints(rom, initial_ram, &mut hint, window_log_cycles, max_segments)
}

/// Execute & prove segmented RV64IM execution with a private [`HintTape`] (`SYS_HINT` / `SYS_COMMIT`).
pub fn prove_segmented_with_hints(
    rom: &PreprocessedRom,
    initial_ram: &SparseInitialRam,
    hint_tape: &mut HintTape,
    window_log_cycles: usize,
    max_segments: usize,
) -> Result<(SegmentedProof, Vec<MagnetarTimings>), ContinuationError> {
    prove_segmented_with_hints_mode(
        rom,
        None,
        initial_ram,
        hint_tape,
        window_log_cycles,
        max_segments,
        false,
        None,
    )
}

/// Same as [`prove_segmented_with_hints`], enabling registered custom CCS plugins.
pub fn prove_segmented_with_hints_with_ccs(
    rom: &PreprocessedRom,
    initial_ram: &SparseInitialRam,
    hint_tape: &mut HintTape,
    window_log_cycles: usize,
    max_segments: usize,
    ccs_registry: Option<&CcsPluginRegistry>,
) -> Result<(SegmentedProof, Vec<MagnetarTimings>), ContinuationError> {
    prove_segmented_with_hints_mode(
        rom,
        None,
        initial_ram,
        hint_tape,
        window_log_cycles,
        max_segments,
        false,
        ccs_registry,
    )
}

/// Execute & prove segmented RV64IM execution with tree-friendly `MemContChallenges`
/// (`derive_mem_cont_challenges_tree`) ready for 2-to-1 tree recursion compression.
pub fn prove_segmented_tree(
    rom: &PreprocessedRom,
    initial_ram: &SparseInitialRam,
    window_log_cycles: usize,
    max_segments: usize,
) -> Result<(SegmentedProof, Vec<MagnetarTimings>), ContinuationError> {
    let mut hint = HintTape::default();
    prove_segmented_with_hints_mode(
        rom,
        None,
        initial_ram,
        &mut hint,
        window_log_cycles,
        max_segments,
        true,
        None,
    )
}

/// Execute & prove segmented RV64IM execution with private hints and tree-friendly `MemContChallenges`.
pub fn prove_segmented_with_hints_tree(
    rom: &PreprocessedRom,
    initial_ram: &SparseInitialRam,
    hint_tape: &mut HintTape,
    window_log_cycles: usize,
    max_segments: usize,
) -> Result<(SegmentedProof, Vec<MagnetarTimings>), ContinuationError> {
    prove_segmented_with_hints_mode(
        rom,
        None,
        initial_ram,
        hint_tape,
        window_log_cycles,
        max_segments,
        true,
        None,
    )
}

/// Execute & prove segmented execution with a succinct `CommittedRom` (O(1) verifier ROM cost,
/// supports programs up to 16 MiB) and tree-friendly `MemContChallenges`.
pub fn prove_segmented_with_hints_tree_committed_rom(
    rom: &PreprocessedRom,
    committed_rom: &CommittedRom,
    initial_ram: &SparseInitialRam,
    hint_tape: &mut HintTape,
    window_log_cycles: usize,
    max_segments: usize,
) -> Result<(SegmentedProof, Vec<MagnetarTimings>), ContinuationError> {
    prove_segmented_with_hints_mode(
        rom,
        Some(committed_rom),
        initial_ram,
        hint_tape,
        window_log_cycles,
        max_segments,
        true,
        None,
    )
}

/// Same as [`prove_segmented_with_hints_tree_committed_rom`], enabling registered custom CCS plugins.
#[allow(clippy::too_many_arguments)]
pub fn prove_segmented_with_hints_tree_committed_rom_with_ccs(
    rom: &PreprocessedRom,
    committed_rom: &CommittedRom,
    initial_ram: &SparseInitialRam,
    hint_tape: &mut HintTape,
    window_log_cycles: usize,
    max_segments: usize,
    ccs_registry: Option<&CcsPluginRegistry>,
) -> Result<(SegmentedProof, Vec<MagnetarTimings>), ContinuationError> {
    prove_segmented_with_hints_mode(
        rom,
        Some(committed_rom),
        initial_ram,
        hint_tape,
        window_log_cycles,
        max_segments,
        true,
        ccs_registry,
    )
}

#[allow(clippy::too_many_arguments)]
fn prove_segmented_with_hints_mode(
    rom: &PreprocessedRom,
    committed_rom: Option<&CommittedRom>,
    initial_ram: &SparseInitialRam,
    hint_tape: &mut HintTape,
    window_log_cycles: usize,
    max_segments: usize,
    use_tree_challenges: bool,
    ccs_registry: Option<&CcsPluginRegistry>,
) -> Result<(SegmentedProof, Vec<MagnetarTimings>), ContinuationError> {
    if window_log_cycles < 4 || window_log_cycles > 28 {
        return Err(ContinuationError::InvalidParams(
            "window_log_cycles must be in 4..=28",
        ));
    }
    if max_segments == 0 || max_segments > u16::MAX as usize {
        return Err(ContinuationError::InvalidParams(
            "max_segments must be in 1..=65535",
        ));
    }
    if committed_rom.is_some() && !use_tree_challenges {
        return Err(ContinuationError::InvalidParams(
            "CommittedRom continuation requires use_tree_challenges = true",
        ));
    }
    rom.validate()
        .map_err(|e| ContinuationError::Magnetar(MagnetarError::InvalidParams(e)))?;
    initial_ram
        .validate(rom.ram_addr_bits)
        .map_err(|e| ContinuationError::Magnetar(MagnetarError::InvalidParams(e)))?;
    let public_ram_digest = initial_ram.digest(rom.ram_addr_bits);

    // 1. Sequential trace generation & per-segment touched-address boundary extraction
    let mut ram = PagedRam::from_initial(initial_ram);
    let mut cur_mpc = rom.entry_mpc;
    let mut cur_regs = [0u64; NUM_VIRTUAL_REGS];
    let mut ram_last_ts: HashMap<u32, u16> = HashMap::new();

    let mut seg_traces = Vec::new();
    let mut seg_boundaries = Vec::new();
    let mut seg_start_regs_sparse = Vec::new();
    let mut seg_mem_witnesses = Vec::new();
    let mut seg_touched_init_rams = Vec::new();
    let mut touched_per_seg = Vec::new();
    let mut public_io_digest = [0u8; 32];

    for seg_idx in 0..max_segments {
        let start_regs_sparse = regs_to_sparse(&cur_regs);
        let (exec, seg_log) = execute_segment_aligned(
            rom,
            &mut ram,
            hint_tape,
            cur_mpc,
            cur_regs,
            window_log_cycles,
            seg_idx,
            ccs_registry,
        )?;

        let final_mpc = exec.trace.mpc[exec.active_cycles - 1];
        let next_arch_first_u32 = rom.entries[exec.next_mpc as usize].arch_first_u32();
        let boundary = SegmentBoundary {
            seg_idx,
            log_cycles: seg_log,
            active_cycles: exec.active_cycles,
            start_mpc: cur_mpc,
            final_mpc,
            next_mpc: exec.next_mpc,
            next_arch_first_u32,
            start_regs: cur_regs,
            end_regs: exec.end_regs,
        };
        cur_mpc = exec.next_mpc;
        cur_regs = exec.end_regs;
        let halted = exec.halted && final_mpc == rom.halt_mpc;
        public_io_digest = exec.public_io_digest;

        // Determine exact `v_init` (first `ram_old` observed for each `addr`, fallback `ram.read_word(addr)`)
        // and `v_final = ram.read_word(addr)` for each unique sorted `addr ∈ touched_addrs`.
        let mut first_old: HashMap<u32, u64> = HashMap::with_capacity(exec.touched_addrs.len() * 2);
        for (&addr, &old) in exec.trace.ram_addr.iter().zip(exec.trace.ram_old.iter()) {
            first_old.entry(addr).or_insert(old);
        }
        let mut mem_entries = Vec::with_capacity(exec.touched_addrs.len());
        let mut touched_nonzero = Vec::new();
        for &addr in &exec.touched_addrs {
            let vf = ram.read_word(addr);
            let vi = first_old.get(&addr).copied().unwrap_or(vf);
            let ts = ram_last_ts.get(&addr).copied().unwrap_or(0);
            ram_last_ts.insert(addr, (seg_idx + 1) as u16);
            mem_entries.push((addr, vi, vf, ts));
            if vi != 0 {
                touched_nonzero.push((addr, vi));
            }
        }
        let witness = MemTableWitness::build(rom.ram_addr_bits, seg_idx as u16, mem_entries);

        seg_traces.push(exec.trace);
        seg_boundaries.push(boundary);
        seg_start_regs_sparse.push(start_regs_sparse);
        seg_mem_witnesses.push(witness);
        seg_touched_init_rams.push(SparseInitialRam::from_pairs(touched_nonzero));
        touched_per_seg.push(exec.touched_addrs);

        if halted {
            break;
        }
        if seg_idx + 1 == max_segments {
            return Err(ContinuationError::SegmentLimit(max_segments));
        }
    }
    let s_count = seg_traces.len();

    // 2. Pass 1 (Parallel `rayon`): Commit all `S` segment `P_G`s + global `MemScrub`!
    let scrub_committed = commit_mem_scrub(
        rom.ram_addr_bits,
        s_count,
        initial_ram,
        &mut ram,
        &touched_per_seg,
        &ram_last_ts,
    )?;
    drop(ram);
    drop(touched_per_seg);
    drop(ram_last_ts);

    let committed_res: Vec<Result<_, MagnetarError>> = seg_traces
        .into_par_iter()
        .zip(seg_mem_witnesses.par_iter())
        .map(|(trace, mw)| commit_magnetar_segment(rom, trace, Some(mw)))
        .collect();
    let mut committed_segs = Vec::with_capacity(s_count);
    let mut seg_roots = Vec::with_capacity(s_count);
    for res in committed_res {
        let cs = res?;
        seg_roots.push(cs.commitment.root);
        committed_segs.push(cs);
    }

    // 3. Derive global Fiat–Shamir `MemContChallenges` bound to ALL commitments!
    let rom_d = match committed_rom {
        Some(crom) => committed_rom_digest(&crom.header),
        None => rom_digest(rom),
    };
    let global_ch = if use_tree_challenges {
        let leaf_cms: Vec<[u8; 32]> = seg_boundaries
            .iter()
            .zip(seg_roots.iter())
            .enumerate()
            .map(|(s, (b, r))| leaf_continuation_cm(s as u64, &b.digest(), r))
            .collect();
        let cm_root = fold_continuation_cm_tree(&leaf_cms);
        derive_mem_cont_challenges_tree(
            &rom_d,
            &public_ram_digest,
            s_count as u64,
            &cm_root,
            &scrub_committed.commitment.root,
        )
    } else {
        derive_mem_cont_challenges(
            rom,
            &public_ram_digest,
            &seg_boundaries,
            &seg_roots,
            &scrub_committed.commitment.root,
        )
    };
    let r1cs = crate::rv64i::build_dual_cpu_r1cs(rom.rom_base, rom.ram_base);

    // 4. Pass 2 (Parallel `rayon`): Prove CPU/Twist/Shout + `MemCont` + `RegEndLink` + `MosaicPCS` open!
    let mut scrub_transcript = Transcript::new(b"magnetar-mem-scrub-v1");
    scrub_transcript.absorb_bytes(b"rom-digest", &rom_d);
    scrub_transcript.absorb_bytes(b"init-ram-digest", &public_ram_digest);
    scrub_transcript.absorb_u64(b"num-segs", s_count as u64);

    let (finalized_res, mem_scrub) = rayon::join(
        || {
            committed_segs
                .into_par_iter()
                .zip(seg_boundaries.into_par_iter())
                .zip(seg_start_regs_sparse.par_iter())
                .zip(seg_touched_init_rams.par_iter())
                .zip(seg_mem_witnesses.par_iter())
                .enumerate()
                .map(|(u, ((((cs, boundary), s_regs), t_ram), mw))| {
                    let bounds = vs_boundaries_for(rom, &boundary);
                    let ctx = boundary.digest();
                    let mut prep = prove_magnetar_committed_with_rom_commitment(
                        rom,
                        committed_rom,
                        cs,
                        bounds,
                        s_regs,
                        &public_ram_digest,
                        Some(&ctx),
                        Some(t_ram),
                        true,
                        Some(&r1cs),
                    )?;

                    let cw = prep.comp_mem_words.expect("mem_cont enabled");
                    let coh = prep.comp_mem_oh_base.expect("mem_cont enabled");
                    let ram_drefs: Vec<&[u8]> =
                        prep.ram_digits.iter().map(|v| v.as_slice()).collect();
                    let mem_cont = prove_mem_cont_segment(
                        u,
                        boundary.log_cycles,
                        rom.ram_addr_bits,
                        cw,
                        coh,
                        &prep.ram_addr,
                        &ram_drefs,
                        &prep.ram_inc,
                        &prep.ram_r_bit,
                        &prep.ram_r_k,
                        prep.ram_m0_eval,
                        mw,
                        &global_ch,
                        &mut prep.mosaic_claims,
                        &mut prep.transcript,
                    );

                    let r_end_bit = prep.transcript.challenge_vec(6);
                    let r_end_k = prep.transcript.challenge_vec(REG_ADDR_BITS);
                    let wa_refs: Vec<&[u8]> =
                        prep.reg_wa_digits.iter().map(|v| v.as_slice()).collect();
                    let reg_end_link = prove_delta_link(
                        &wa_refs,
                        3,
                        14,
                        &prep.reg_inc,
                        8,
                        &r_end_bit,
                        &r_end_k,
                        &mut prep.mosaic_claims,
                        &mut prep.transcript,
                    );
                    debug_assert_eq!(
                        reg_end_link.delta_eval,
                        eval_reg_array_mle(&boundary.start_regs, &r_end_bit, &r_end_k)
                            + eval_reg_array_mle(&boundary.end_regs, &r_end_bit, &r_end_k)
                    );

                    prep.reg_wa_digits.clear();
                    prep.reg_wa_digits.shrink_to_fit();
                    prep.ram_digits.clear();
                    prep.ram_digits.shrink_to_fit();
                    prep.ram_addr.clear();
                    prep.ram_addr.shrink_to_fit();
                    prep.reg_inc.clear();
                    prep.reg_inc.shrink_to_fit();
                    prep.ram_inc.clear();
                    prep.ram_inc.shrink_to_fit();

                    let (proof, timings) = finish_magnetar_open(prep)?;
                    Ok::<_, MagnetarError>((
                        SegmentProof {
                            boundary,
                            proof,
                            reg_end_link,
                            mem_cont,
                        },
                        timings,
                    ))
                })
                .collect::<Vec<_>>()
        },
        || prove_mem_scrub(scrub_committed, &global_ch, &mut scrub_transcript),
    );

    let mut segments = Vec::with_capacity(s_count);
    let mut timings = Vec::with_capacity(s_count);
    for item in finalized_res {
        let (sp, tm) = item?;
        segments.push(sp);
        timings.push(tm);
    }

    let mut final_regs = [0u64; 32];
    final_regs.copy_from_slice(&segments[s_count - 1].boundary.end_regs[..32]);

    Ok((
        SegmentedProof {
            window_log_cycles,
            segments,
            mem_scrub: mem_scrub?,
            final_regs,
            public_io_digest,
        },
        timings,
    ))
}

/// Statement-only verifier for a multi-segment [`SegmentedProof`].
///
#[derive(Clone, Copy)]
enum ContRomOracle<'a> {
    Inline(&'a PreprocessedRom),
    Committed(&'a CommittedRomHeader),
}

impl<'a> ContRomOracle<'a> {
    fn validate(self) -> Result<(), ContinuationError> {
        match self {
            Self::Inline(r) => r
                .validate()
                .map_err(|e| ContinuationError::Magnetar(MagnetarError::InvalidParams(e))),
            Self::Committed(h) => h
                .validate()
                .map_err(|e| ContinuationError::Magnetar(MagnetarError::InvalidParams(e))),
        }
    }
    fn rom_base(self) -> u64 {
        match self {
            Self::Inline(r) => r.rom_base,
            Self::Committed(h) => h.rom_base,
        }
    }
    fn ram_base(self) -> u64 {
        match self {
            Self::Inline(r) => r.ram_base,
            Self::Committed(h) => h.ram_base,
        }
    }
    fn ram_addr_bits(self) -> usize {
        match self {
            Self::Inline(r) => r.ram_addr_bits,
            Self::Committed(h) => h.ram_addr_bits,
        }
    }
    fn entry_mpc(self) -> u32 {
        match self {
            Self::Inline(r) => r.entry_mpc,
            Self::Committed(h) => h.entry_mpc,
        }
    }
    fn halt_mpc(self) -> u32 {
        match self {
            Self::Inline(r) => r.halt_mpc,
            Self::Committed(h) => h.halt_mpc,
        }
    }
    fn rom_len(self) -> usize {
        match self {
            Self::Inline(r) => r.entries.len(),
            Self::Committed(h) => 1usize << h.rom_addr_bits,
        }
    }
    fn digest(self) -> [u8; 32] {
        match self {
            Self::Inline(r) => rom_digest(r),
            Self::Committed(h) => committed_rom_digest(h),
        }
    }
}

/// Inspects ONLY the public `PreprocessedRom`, public `initial_ram`, and `SegmentedProof`.
pub fn verify_segmented(
    rom: &PreprocessedRom,
    initial_ram: &SparseInitialRam,
    proof: &SegmentedProof,
) -> Result<(), ContinuationError> {
    verify_segmented_mode(ContRomOracle::Inline(rom), &[], initial_ram, proof, false)
}

/// Statement-only verifier for a tree-challenged multi-segment [`SegmentedProof`].
pub fn verify_segmented_tree(
    rom: &PreprocessedRom,
    initial_ram: &SparseInitialRam,
    proof: &SegmentedProof,
) -> Result<(), ContinuationError> {
    verify_segmented_mode(ContRomOracle::Inline(rom), &[], initial_ram, proof, true)
}

/// Statement-only O(1)-ROM verifier for a tree-challenged `CommittedRom` [`SegmentedProof`].
pub fn verify_segmented_tree_committed_rom(
    rom_hdr: &CommittedRomHeader,
    initial_ram: &SparseInitialRam,
    proof: &SegmentedProof,
) -> Result<(), ContinuationError> {
    verify_segmented_mode(
        ContRomOracle::Committed(rom_hdr),
        &[],
        initial_ram,
        proof,
        true,
    )
}

/// Statement-only O(1)-ROM verifier for a tree-challenged `CommittedRom` [`SegmentedProof`] with custom CCS specs.
pub fn verify_segmented_tree_committed_rom_with_ccs(
    rom_hdr: &CommittedRomHeader,
    ccs_specs: &[DualCcsSpec],
    initial_ram: &SparseInitialRam,
    proof: &SegmentedProof,
) -> Result<(), ContinuationError> {
    verify_segmented_mode(
        ContRomOracle::Committed(rom_hdr),
        ccs_specs,
        initial_ram,
        proof,
        true,
    )
}

fn verify_segmented_mode(
    rom: ContRomOracle<'_>,
    ccs_specs: &[DualCcsSpec],
    initial_ram: &SparseInitialRam,
    proof: &SegmentedProof,
    use_tree_challenges: bool,
) -> Result<(), ContinuationError> {
    rom.validate()?;
    let ram_addr_bits = rom.ram_addr_bits();
    let rom_len = rom.rom_len();
    let entry_mpc = rom.entry_mpc();
    let halt_mpc = rom.halt_mpc();
    initial_ram
        .validate(ram_addr_bits)
        .map_err(|e| ContinuationError::Magnetar(MagnetarError::InvalidParams(e)))?;

    let s_count = proof.segments.len();
    if s_count == 0 || s_count > u16::MAX as usize {
        return Err(ContinuationError::Verify(
            "segmented proof segment count out of 1..=65535 range",
        ));
    }
    if proof.window_log_cycles < 4 || proof.window_log_cycles > 28 {
        return Err(ContinuationError::Verify("window_log_cycles out of 4..=28 range"));
    }

    // 1. Validate contiguous control-flow & register boundaries across all segments
    for (s, seg) in proof.segments.iter().enumerate() {
        let b = &seg.boundary;
        if b.seg_idx != s
            || b.log_cycles < 4
            || b.log_cycles > proof.window_log_cycles
            || seg.proof.log_cycles != b.log_cycles
        {
            return Err(ContinuationError::Verify("segment index or log_cycles mismatch"));
        }
        let seg_len = 1usize << b.log_cycles;
        if b.active_cycles == 0 || b.active_cycles > seg_len {
            return Err(ContinuationError::Verify("invalid segment active_cycles"));
        }
        if b.start_regs[0] != 0 || b.end_regs[0] != 0 {
            return Err(ContinuationError::Verify("register x0 must remain zero across boundaries"));
        }
        if (b.start_mpc as usize) >= rom_len
            || (b.final_mpc as usize) >= rom_len
            || (b.next_mpc as usize) >= rom_len
        {
            return Err(ContinuationError::Verify("boundary micro-PC out of ROM range"));
        }
        if let ContRomOracle::Inline(r) = rom {
            if b.next_arch_first_u32 != r.entries[b.next_mpc as usize].arch_first_u32() {
                return Err(ContinuationError::Verify("boundary next_arch_first_u32 mismatch"));
            }
        }
        if s == 0 {
            if b.start_mpc != entry_mpc {
                return Err(ContinuationError::Verify("segment 0 start_mpc != rom.entry_mpc"));
            }
            if b.start_regs.iter().any(|&v| v != 0) {
                return Err(ContinuationError::Verify("segment 0 start_regs must be zero"));
            }
        }
        if s + 1 < s_count {
            let next_b = &proof.segments[s + 1].boundary;
            if b.next_mpc != next_b.start_mpc {
                return Err(ContinuationError::Verify("cross-segment control-flow mismatch"));
            }
            if b.end_regs != next_b.start_regs {
                return Err(ContinuationError::Verify("cross-segment register state mismatch"));
            }
        } else {
            if b.active_cycles != seg_len {
                return Err(ContinuationError::Verify(
                    "final segment active_cycles must equal 2^log_cycles",
                ));
            }
            if b.final_mpc != halt_mpc || b.next_mpc != halt_mpc || b.next_arch_first_u32 != 0 {
                return Err(ContinuationError::Verify("final segment did not halt at halt_mpc"));
            }
            let mut expected_final_32 = [0u64; 32];
            expected_final_32.copy_from_slice(&b.end_regs[..32]);
            if proof.final_regs != expected_final_32 {
                return Err(ContinuationError::Verify("final_regs mismatch with last segment end_regs"));
            }
            let mut expected_pub_io = [0u8; 32];
            for i in 0..4 {
                expected_pub_io[i * 8..(i + 1) * 8]
                    .copy_from_slice(&b.end_regs[REG_PUB_IO_0 as usize + i].to_le_bytes());
            }
            if proof.public_io_digest != expected_pub_io {
                return Err(ContinuationError::Verify(
                    "public_io_digest mismatch with last segment x36..x39",
                ));
            }
        }
    }

    let public_ram_digest = initial_ram.digest(ram_addr_bits);
    let rom_d = rom.digest();
    let boundaries: Vec<SegmentBoundary> =
        proof.segments.iter().map(|s| s.boundary.clone()).collect();
    let seg_roots: Vec<[u8; 32]> = proof
        .segments
        .iter()
        .map(|s| s.proof.commitment.root)
        .collect();
    let global_ch = if use_tree_challenges {
        let leaf_cms: Vec<[u8; 32]> = boundaries
            .iter()
            .zip(seg_roots.iter())
            .enumerate()
            .map(|(s, (b, r))| leaf_continuation_cm(s as u64, &b.digest(), r))
            .collect();
        let cm_root = fold_continuation_cm_tree(&leaf_cms);
        derive_mem_cont_challenges_tree(
            &rom_d,
            &public_ram_digest,
            s_count as u64,
            &cm_root,
            &proof.mem_scrub.commitment.root,
        )
    } else {
        let ContRomOracle::Inline(r) = rom else {
            return Err(ContinuationError::Verify(
                "CommittedRom continuation requires tree challenges",
            ));
        };
        derive_mem_cont_challenges(
            r,
            &public_ram_digest,
            &boundaries,
            &seg_roots,
            &proof.mem_scrub.commitment.root,
        )
    };
    let r1cs = crate::rv64i::build_dual_cpu_r1cs(rom.rom_base(), rom.ram_base());

    // 2. Verify every segment `s` (Steps 2..6 + `MemCont` + `RegEndLink` + single `MosaicPCS` open)
    let mut total_seg_read = Gf128::ONE;
    let mut total_seg_write = Gf128::ONE;

    for (s, seg) in proof.segments.iter().enumerate() {
        let b = &seg.boundary;
        let bounds = vs_boundaries_for_parts(halt_mpc, b);
        let ctx = b.digest();
        let start_regs_sparse = regs_to_sparse(&b.start_regs);

        let mut resolver = |_: &[Gf128], _: &[Gf128]| -> Result<Gf128, TwistShoutError> {
            Ok(seg.mem_cont.m_init_eval)
        };

        let mut prep = match rom {
            ContRomOracle::Inline(r) => verify_magnetar_before_open(
                r,
                &public_ram_digest,
                None,
                Some(&mut resolver),
                &start_regs_sparse,
                bounds,
                Some(&ctx),
                Some(seg.mem_cont.table.log_rows),
                &seg.proof,
                Some(&r1cs),
            )?,
            ContRomOracle::Committed(h) => verify_magnetar_before_open_committed_rom_with_ccs(
                h,
                ccs_specs,
                &public_ram_digest,
                None,
                Some(&mut resolver),
                &start_regs_sparse,
                bounds,
                Some(&ctx),
                Some(seg.mem_cont.table.log_rows),
                &seg.proof,
                Some(&r1cs),
            )?,
        };

        let cw = prep
            .comp_mem_words
            .ok_or(ContinuationError::Verify("missing comp_mem_words"))?;
        let coh = prep
            .comp_mem_oh_base
            .ok_or(ContinuationError::Verify("missing comp_mem_oh_base"))?;

        let (read_prod, write_prod) = verify_mem_cont_segment(
            s,
            b.log_cycles,
            ram_addr_bits,
            cw,
            coh,
            &prep.ram_r_bit,
            &prep.ram_r_k,
            &global_ch,
            &seg.mem_cont,
            &mut prep.mosaic_claims,
            &mut prep.transcript,
        )?;
        total_seg_read *= read_prod;
        total_seg_write *= write_prod;

        let r_end_bit = prep.transcript.challenge_vec(6);
        let r_end_k = prep.transcript.challenge_vec(REG_ADDR_BITS);
        let got = verify_delta_link(
            2,
            3,
            14,
            8,
            b.log_cycles,
            &r_end_bit,
            &r_end_k,
            &seg.reg_end_link,
            &mut prep.mosaic_claims,
            &mut prep.transcript,
        )?;
        let expected = eval_reg_array_mle(&b.start_regs, &r_end_bit, &r_end_k)
            + eval_reg_array_mle(&b.end_regs, &r_end_bit, &r_end_k);
        if got != expected {
            return Err(ContinuationError::Verify("reg_end_link boundary mismatch"));
        }

        verify_mosaic(
            &prep.layout,
            &seg.proof.commitment,
            &prep.mosaic_claims,
            &seg.proof.mosaic_proof,
            &mut prep.transcript,
        )?;
    }

    // 3. Verify global `InitScrub` / `FinalScrub` and check multiset product balance!
    let mut scrub_transcript = Transcript::new(b"magnetar-mem-scrub-v1");
    scrub_transcript.absorb_bytes(b"rom-digest", &rom_d);
    scrub_transcript.absorb_bytes(b"init-ram-digest", &public_ram_digest);
    scrub_transcript.absorb_u64(b"num-segs", s_count as u64);
    let (init_write_prod, final_read_prod) = verify_mem_scrub(
        ram_addr_bits,
        s_count,
        initial_ram,
        &global_ch,
        &proof.mem_scrub,
        &mut scrub_transcript,
    )?;

    if init_write_prod * total_seg_write != total_seg_read * final_read_prod {
        return Err(ContinuationError::Verify(
            "global TAG_MEM_CONT multiset product mismatch",
        ));
    }

    Ok(())
}

/// Execute `rom` across fixed windows of `2^window_log_cycles` virtual cycles, commit &
/// prove all segments in parallel with 120-bit Zero-Knowledge via `TAG_MEM_CONT` + `SaltedBoundaryCommitment`.
pub fn prove_segmented_zk(
    rom: &PreprocessedRom,
    initial_ram: &SparseInitialRam,
    window_log_cycles: usize,
    max_segments: usize,
    rng: &mut ZkRng,
) -> Result<(SegmentedZkProof, Vec<MagnetarTimings>), ContinuationError> {
    let mut hint = HintTape::default();
    prove_segmented_with_hints_zk(
        rom,
        initial_ram,
        &mut hint,
        window_log_cycles,
        max_segments,
        rng,
    )
}

/// Execute & prove segmented RV64IM execution in 120-bit Zero-Knowledge with a private [`HintTape`].
pub fn prove_segmented_with_hints_zk(
    rom: &PreprocessedRom,
    initial_ram: &SparseInitialRam,
    hint_tape: &mut HintTape,
    window_log_cycles: usize,
    max_segments: usize,
    rng: &mut ZkRng,
) -> Result<(SegmentedZkProof, Vec<MagnetarTimings>), ContinuationError> {
    prove_segmented_with_hints_zk_mode(
        rom,
        None,
        initial_ram,
        hint_tape,
        window_log_cycles,
        max_segments,
        rng,
        false,
        None,
    )
}

/// Same as [`prove_segmented_with_hints_zk`], enabling registered custom CCS plugins.
#[allow(clippy::too_many_arguments)]
pub fn prove_segmented_with_hints_zk_with_ccs(
    rom: &PreprocessedRom,
    initial_ram: &SparseInitialRam,
    hint_tape: &mut HintTape,
    window_log_cycles: usize,
    max_segments: usize,
    rng: &mut ZkRng,
    ccs_registry: Option<&CcsPluginRegistry>,
) -> Result<(SegmentedZkProof, Vec<MagnetarTimings>), ContinuationError> {
    prove_segmented_with_hints_zk_mode(
        rom,
        None,
        initial_ram,
        hint_tape,
        window_log_cycles,
        max_segments,
        rng,
        false,
        ccs_registry,
    )
}

/// Execute & prove 120-bit ZK segmented execution with tree-friendly `MemContChallenges`
/// ready for 2-to-1 ZK tree recursion compression.
pub fn prove_segmented_zk_tree(
    rom: &PreprocessedRom,
    initial_ram: &SparseInitialRam,
    window_log_cycles: usize,
    max_segments: usize,
    rng: &mut ZkRng,
) -> Result<(SegmentedZkProof, Vec<MagnetarTimings>), ContinuationError> {
    let mut hint = HintTape::default();
    prove_segmented_with_hints_zk_mode(
        rom,
        None,
        initial_ram,
        &mut hint,
        window_log_cycles,
        max_segments,
        rng,
        true,
        None,
    )
}

/// Execute & prove 120-bit ZK segmented execution with private hints and tree-friendly `MemContChallenges`.
pub fn prove_segmented_with_hints_zk_tree(
    rom: &PreprocessedRom,
    initial_ram: &SparseInitialRam,
    hint_tape: &mut HintTape,
    window_log_cycles: usize,
    max_segments: usize,
    rng: &mut ZkRng,
) -> Result<(SegmentedZkProof, Vec<MagnetarTimings>), ContinuationError> {
    prove_segmented_with_hints_zk_mode(
        rom,
        None,
        initial_ram,
        hint_tape,
        window_log_cycles,
        max_segments,
        rng,
        true,
        None,
    )
}

/// Execute & prove 120-bit ZK segmented execution with a succinct `CommittedRom` (O(1) verifier ROM cost,
/// supports programs up to 16 MiB) and tree-friendly `MemContChallenges`.
pub fn prove_segmented_with_hints_zk_tree_committed_rom(
    rom: &PreprocessedRom,
    committed_rom: &CommittedRom,
    initial_ram: &SparseInitialRam,
    hint_tape: &mut HintTape,
    window_log_cycles: usize,
    max_segments: usize,
    rng: &mut ZkRng,
) -> Result<(SegmentedZkProof, Vec<MagnetarTimings>), ContinuationError> {
    prove_segmented_with_hints_zk_mode(
        rom,
        Some(committed_rom),
        initial_ram,
        hint_tape,
        window_log_cycles,
        max_segments,
        rng,
        true,
        None,
    )
}

/// Same as [`prove_segmented_with_hints_zk_tree_committed_rom`], enabling registered custom CCS plugins.
#[allow(clippy::too_many_arguments)]
pub fn prove_segmented_with_hints_zk_tree_committed_rom_with_ccs(
    rom: &PreprocessedRom,
    committed_rom: &CommittedRom,
    initial_ram: &SparseInitialRam,
    hint_tape: &mut HintTape,
    window_log_cycles: usize,
    max_segments: usize,
    rng: &mut ZkRng,
    ccs_registry: Option<&CcsPluginRegistry>,
) -> Result<(SegmentedZkProof, Vec<MagnetarTimings>), ContinuationError> {
    prove_segmented_with_hints_zk_mode(
        rom,
        Some(committed_rom),
        initial_ram,
        hint_tape,
        window_log_cycles,
        max_segments,
        rng,
        true,
        ccs_registry,
    )
}

#[allow(clippy::too_many_arguments)]
fn prove_segmented_with_hints_zk_mode(
    rom: &PreprocessedRom,
    committed_rom: Option<&CommittedRom>,
    initial_ram: &SparseInitialRam,
    hint_tape: &mut HintTape,
    window_log_cycles: usize,
    max_segments: usize,
    rng: &mut ZkRng,
    use_tree_challenges: bool,
    ccs_registry: Option<&CcsPluginRegistry>,
) -> Result<(SegmentedZkProof, Vec<MagnetarTimings>), ContinuationError> {
    if window_log_cycles < 4 || window_log_cycles > 28 {
        return Err(ContinuationError::InvalidParams(
            "window_log_cycles must be in 4..=28",
        ));
    }
    if max_segments == 0 || max_segments > u16::MAX as usize {
        return Err(ContinuationError::InvalidParams(
            "max_segments must be in 1..=65535",
        ));
    }
    if committed_rom.is_some() && !use_tree_challenges {
        return Err(ContinuationError::InvalidParams(
            "CommittedRom continuation requires use_tree_challenges = true",
        ));
    }
    rom.validate()
        .map_err(|e| ContinuationError::Magnetar(MagnetarError::InvalidParams(e)))?;
    initial_ram
        .validate(rom.ram_addr_bits)
        .map_err(|e| ContinuationError::Magnetar(MagnetarError::InvalidParams(e)))?;
    let public_ram_digest = initial_ram.digest(rom.ram_addr_bits);

    // 1. Sequential trace generation & per-segment touched-address boundary extraction
    let mut ram = PagedRam::from_initial(initial_ram);
    let mut cur_mpc = rom.entry_mpc;
    let mut cur_regs = [0u64; NUM_VIRTUAL_REGS];
    let mut ram_last_ts: HashMap<u32, u16> = HashMap::new();

    let mut seg_traces = Vec::new();
    let mut seg_boundaries = Vec::new();
    let mut seg_salts = Vec::new();
    let mut seg_boundary_cms = Vec::new();
    let mut seg_start_regs_sparse = Vec::new();
    let mut seg_mem_witnesses = Vec::new();
    let mut seg_touched_init_rams = Vec::new();
    let mut touched_per_seg = Vec::new();
    let mut public_io_digest = [0u8; 32];

    for seg_idx in 0..max_segments {
        let start_regs_sparse = regs_to_sparse(&cur_regs);
        let (exec, seg_log) = execute_segment_aligned(
            rom,
            &mut ram,
            hint_tape,
            cur_mpc,
            cur_regs,
            window_log_cycles,
            seg_idx,
            ccs_registry,
        )?;

        let final_mpc = exec.trace.mpc[exec.active_cycles - 1];
        let next_arch_first_u32 = rom.entries[exec.next_mpc as usize].arch_first_u32();
        let boundary = SegmentBoundary {
            seg_idx,
            log_cycles: seg_log,
            active_cycles: exec.active_cycles,
            start_mpc: cur_mpc,
            final_mpc,
            next_mpc: exec.next_mpc,
            next_arch_first_u32,
            start_regs: cur_regs,
            end_regs: exec.end_regs,
        };
        let (b_cm, b_salt) = commit_salted_boundary(&boundary, rng);
        cur_mpc = exec.next_mpc;
        cur_regs = exec.end_regs;
        let halted = exec.halted && final_mpc == rom.halt_mpc;
        public_io_digest = exec.public_io_digest;

        let mut first_old: HashMap<u32, u64> = HashMap::with_capacity(exec.touched_addrs.len() * 2);
        for (&addr, &old) in exec.trace.ram_addr.iter().zip(exec.trace.ram_old.iter()) {
            first_old.entry(addr).or_insert(old);
        }
        let mut mem_entries = Vec::with_capacity(exec.touched_addrs.len());
        let mut touched_nonzero = Vec::new();
        for &addr in &exec.touched_addrs {
            let vf = ram.read_word(addr);
            let vi = first_old.get(&addr).copied().unwrap_or(vf);
            let ts = ram_last_ts.get(&addr).copied().unwrap_or(0);
            ram_last_ts.insert(addr, (seg_idx + 1) as u16);
            mem_entries.push((addr, vi, vf, ts));
            if vi != 0 {
                touched_nonzero.push((addr, vi));
            }
        }
        let witness = MemTableWitness::build(rom.ram_addr_bits, seg_idx as u16, mem_entries);

        seg_traces.push(exec.trace);
        seg_boundaries.push(boundary);
        seg_salts.push(b_salt);
        seg_boundary_cms.push(b_cm);
        seg_start_regs_sparse.push(start_regs_sparse);
        seg_mem_witnesses.push(witness);
        seg_touched_init_rams.push(SparseInitialRam::from_pairs(touched_nonzero));
        touched_per_seg.push(exec.touched_addrs);

        if halted {
            break;
        }
        if seg_idx + 1 == max_segments {
            return Err(ContinuationError::SegmentLimit(max_segments));
        }
    }
    let s_count = seg_traces.len();

    // Derive independent per-segment & scrub ZK RNGs cleanly prior to `rayon` fan-out.
    let mut seg_commit_rngs: Vec<ZkRng> = (0..s_count)
        .map(|_| {
            let mut seed = [0u8; 32];
            rng.fill_bytes(&mut seed);
            ZkRng::from_seed(seed)
        })
        .collect();
    let mut seg_prove_rngs: Vec<ZkRng> = (0..s_count)
        .map(|_| {
            let mut seed = [0u8; 32];
            rng.fill_bytes(&mut seed);
            ZkRng::from_seed(seed)
        })
        .collect();
    let mut scrub_seed = [0u8; 32];
    rng.fill_bytes(&mut scrub_seed);
    let mut scrub_rng = ZkRng::from_seed(scrub_seed);
    let ring_salts: Vec<[u8; 32]> = (0..s_count)
        .map(|_| {
            let mut s = [0u8; 32];
            rng.fill_bytes(&mut s);
            s
        })
        .collect();
    let seg_link_salts: Vec<([u8; 32], [u8; 32])> = (0..s_count)
        .map(|u| (ring_salts[u], ring_salts[(u + 1) % s_count]))
        .collect();

    // 2. Pass 1: Commit all `S` segment ZK `P_G`s + global ZK `MemScrub`!
    let scrub_committed = commit_mem_scrub_zk(
        rom.ram_addr_bits,
        s_count,
        initial_ram,
        &mut ram,
        &touched_per_seg,
        &ram_last_ts,
        &mut scrub_rng,
    )?;
    drop(ram);
    drop(touched_per_seg);
    drop(ram_last_ts);

    let committed_res: Vec<Result<_, MagnetarError>> = seg_traces
        .into_par_iter()
        .zip(seg_mem_witnesses.par_iter())
        .zip(seg_commit_rngs.par_iter_mut())
        .map(|((trace, mw), crng)| commit_magnetar_segment_zk(rom, trace, Some(mw), crng))
        .collect();
    let mut committed_segs = Vec::with_capacity(s_count);
    let mut seg_roots = Vec::with_capacity(s_count);
    for res in committed_res {
        let cs = res?;
        seg_roots.push(cs.commitment.root);
        committed_segs.push(cs);
    }

    // 3. Derive global Fiat–Shamir `MemContChallenges` bound to salted boundary commitments!
    let rom_d = match committed_rom {
        Some(crom) => committed_rom_digest(&crom.header),
        None => rom_digest(rom),
    };
    let boundary_digests: Vec<[u8; 32]> = seg_boundary_cms.iter().map(|c| c.digest).collect();
    let global_ch = if use_tree_challenges {
        let leaf_cms: Vec<[u8; 32]> = boundary_digests
            .iter()
            .zip(seg_roots.iter())
            .enumerate()
            .map(|(s, (bd, r))| leaf_continuation_cm(s as u64, bd, r))
            .collect();
        let cm_root = fold_continuation_cm_tree(&leaf_cms);
        derive_mem_cont_challenges_tree(
            &rom_d,
            &public_ram_digest,
            s_count as u64,
            &cm_root,
            &scrub_committed.commitment.root,
        )
    } else {
        derive_mem_cont_challenges_digests(
            rom,
            &public_ram_digest,
            &boundary_digests,
            &seg_roots,
            &scrub_committed.commitment.root,
        )
    };
    let r1cs = crate::rv64i::build_dual_cpu_r1cs(rom.rom_base, rom.ram_base);

    // 4. Pass 2 (Parallel `rayon`): Prove ZK CPU/Twist/Shout + `MemCont` + `RegEndLink` + `MosaicZK` + `ZkAux`!
    let mut scrub_transcript = Transcript::new(b"magnetar-mem-scrub-v1");
    scrub_transcript.absorb_bytes(b"rom-digest", &rom_d);
    scrub_transcript.absorb_bytes(b"init-ram-digest", &public_ram_digest);
    scrub_transcript.absorb_u64(b"num-segs", s_count as u64);

    let (finalized_res, mem_scrub) = rayon::join(
        || {
            committed_segs
                .into_par_iter()
                .zip(seg_boundaries.into_par_iter())
                .zip(seg_salts.into_par_iter())
                .zip(seg_boundary_cms.into_par_iter())
                .zip(seg_start_regs_sparse.par_iter())
                .zip(seg_touched_init_rams.par_iter())
                .zip(seg_mem_witnesses.par_iter())
                .zip(seg_link_salts.into_par_iter())
                .zip(seg_prove_rngs.par_iter_mut())
                .enumerate()
                .map(
                    |(u, ((((((((cs, boundary), boundary_salt), boundary_commitment), s_regs), t_ram), mw), (start_link_salt, end_link_salt)), prng))| {
                        let bounds = vs_boundaries_for(rom, &boundary);
                        let ctx = boundary_commitment.digest;
                        let mut prep = prove_magnetar_committed_zk_with_rom_commitment(
                            rom,
                            committed_rom,
                            cs,
                            bounds,
                            s_regs,
                            &public_ram_digest,
                            Some(&ctx),
                            Some(t_ram),
                            true,
                            Some(&r1cs),
                            prng,
                        )?;

                        let cw = prep.comp_mem_words.expect("mem_cont enabled");
                        let coh = prep.comp_mem_oh_base.expect("mem_cont enabled");
                        let ram_drefs: Vec<&[u8]> =
                            prep.ram_digits.iter().map(|v| v.as_slice()).collect();
                        let (sent_m0, m0_zv) = prep
                            .ram_m0_blinded
                            .as_ref()
                            .expect("ZK continuation must blind ram_m0_eval");
                        let mem_cont = {
                            let mut sink = ProverClaims::Zk(&mut prep.mosaic_claims);
                            prove_mem_cont_segment_inner(
                                u,
                                boundary.log_cycles,
                                rom.ram_addr_bits,
                                cw,
                                coh,
                                &prep.ram_addr,
                                &ram_drefs,
                                &prep.ram_inc,
                                &prep.ram_r_bit,
                                &prep.ram_r_k,
                                prep.ram_m0_eval,
                                Some((*sent_m0, &m0_zv.lin)),
                                mw,
                                &global_ch,
                                Some(&mut prep.zk),
                                &mut sink,
                                &mut prep.transcript,
                            )
                        };

                        let r_end_bit = prep.transcript.challenge_vec(6);
                        let r_end_k = prep.transcript.challenge_vec(REG_ADDR_BITS);
                        let wa_refs: Vec<&[u8]> =
                            prep.reg_wa_digits.iter().map(|v| v.as_slice()).collect();
                        let expected_delta =
                            eval_reg_array_mle(&boundary.start_regs, &r_end_bit, &r_end_k)
                                + eval_reg_array_mle(&boundary.end_regs, &r_end_bit, &r_end_k);
                        let exp_lin = ZkLinear::public(expected_delta);
                        let mut tmp_plain = Vec::new();
                        let (reg_end_link, _) = prove_delta_link_inner(
                            &wa_refs,
                            3,
                            14,
                            &prep.reg_inc,
                            8,
                            &r_end_bit,
                            &r_end_k,
                            Some(&exp_lin),
                            Some(&mut prep.zk),
                            &mut tmp_plain,
                            Some(&mut prep.mosaic_claims),
                            &mut prep.transcript,
                        );
                        debug_assert_eq!(reg_end_link.delta_eval, expected_delta);

                        prep.reg_wa_digits.clear();
                        prep.reg_wa_digits.shrink_to_fit();
                        prep.ram_digits.clear();
                        prep.ram_digits.shrink_to_fit();
                        prep.ram_addr.clear();
                        prep.ram_addr.shrink_to_fit();
                        prep.reg_inc.clear();
                        prep.reg_inc.shrink_to_fit();
                        prep.ram_inc.clear();
                        prep.ram_inc.shrink_to_fit();

                        let (proof, timings) = finish_magnetar_open_zk(prep)?;
                        Ok::<_, MagnetarError>((
                            SegmentZkProof {
                                boundary,
                                boundary_salt,
                                boundary_commitment,
                                start_link_salt,
                                end_link_salt,
                                proof,
                                reg_end_link,
                                mem_cont,
                            },
                            timings,
                        ))
                    },
                )
                .collect::<Vec<_>>()
        },
        || {
            prove_mem_scrub_zk(
                scrub_committed,
                &global_ch,
                &mut scrub_transcript,
                &mut scrub_rng,
            )
        },
    );

    let mut segments = Vec::with_capacity(s_count);
    let mut timings = Vec::with_capacity(s_count);
    for item in finalized_res {
        let (sp, tm) = item?;
        segments.push(sp);
        timings.push(tm);
    }

    let mut final_regs = [0u64; 32];
    final_regs.copy_from_slice(&segments[s_count - 1].boundary.end_regs[..32]);

    Ok((
        SegmentedZkProof {
            window_log_cycles,
            segments,
            mem_scrub: mem_scrub?,
            final_regs,
            public_io_digest,
        },
        timings,
    ))
}

/// Statement-only 120-bit Zero-Knowledge verifier for a multi-segment [`SegmentedZkProof`].
pub fn verify_segmented_zk(
    rom: &PreprocessedRom,
    initial_ram: &SparseInitialRam,
    proof: &SegmentedZkProof,
) -> Result<(), ContinuationError> {
    verify_segmented_zk_mode(ContRomOracle::Inline(rom), &[], initial_ram, proof, false)
}

/// Statement-only 120-bit Zero-Knowledge verifier for a tree-challenged [`SegmentedZkProof`].
pub fn verify_segmented_zk_tree(
    rom: &PreprocessedRom,
    initial_ram: &SparseInitialRam,
    proof: &SegmentedZkProof,
) -> Result<(), ContinuationError> {
    verify_segmented_zk_mode(ContRomOracle::Inline(rom), &[], initial_ram, proof, true)
}

/// Statement-only 120-bit Zero-Knowledge O(1)-ROM verifier for a tree-challenged `CommittedRom` [`SegmentedZkProof`].
pub fn verify_segmented_zk_tree_committed_rom(
    rom_hdr: &CommittedRomHeader,
    initial_ram: &SparseInitialRam,
    proof: &SegmentedZkProof,
) -> Result<(), ContinuationError> {
    verify_segmented_zk_mode(
        ContRomOracle::Committed(rom_hdr),
        &[],
        initial_ram,
        proof,
        true,
    )
}

/// Statement-only 120-bit Zero-Knowledge O(1)-ROM verifier for a tree-challenged `CommittedRom` [`SegmentedZkProof`] with custom CCS specs.
pub fn verify_segmented_zk_tree_committed_rom_with_ccs(
    rom_hdr: &CommittedRomHeader,
    ccs_specs: &[DualCcsSpec],
    initial_ram: &SparseInitialRam,
    proof: &SegmentedZkProof,
) -> Result<(), ContinuationError> {
    verify_segmented_zk_mode(
        ContRomOracle::Committed(rom_hdr),
        ccs_specs,
        initial_ram,
        proof,
        true,
    )
}

fn verify_segmented_zk_mode(
    rom: ContRomOracle<'_>,
    ccs_specs: &[DualCcsSpec],
    initial_ram: &SparseInitialRam,
    proof: &SegmentedZkProof,
    use_tree_challenges: bool,
) -> Result<(), ContinuationError> {
    rom.validate()?;
    let ram_addr_bits = rom.ram_addr_bits();
    let rom_len = rom.rom_len();
    let entry_mpc = rom.entry_mpc();
    let halt_mpc = rom.halt_mpc();
    initial_ram
        .validate(ram_addr_bits)
        .map_err(|e| ContinuationError::Magnetar(MagnetarError::InvalidParams(e)))?;

    let s_count = proof.segments.len();
    if s_count == 0 || s_count > u16::MAX as usize {
        return Err(ContinuationError::Verify(
            "segmented ZK proof segment count out of 1..=65535 range",
        ));
    }
    if proof.window_log_cycles < 4 || proof.window_log_cycles > 28 {
        return Err(ContinuationError::Verify("window_log_cycles out of 4..=28 range"));
    }

    // 1. Validate contiguous control-flow, salted boundary openings, and register chaining
    for (s, seg) in proof.segments.iter().enumerate() {
        let b = &seg.boundary;
        if !verify_salted_boundary(b, &seg.boundary_salt, &seg.boundary_commitment) {
            return Err(ContinuationError::Verify("salted boundary commitment mismatch"));
        }
        if b.seg_idx != s
            || b.log_cycles < 4
            || b.log_cycles > proof.window_log_cycles
            || seg.proof.log_cycles != b.log_cycles
        {
            return Err(ContinuationError::Verify("segment index or log_cycles mismatch"));
        }
        let seg_len = 1usize << b.log_cycles;
        if b.active_cycles == 0 || b.active_cycles > seg_len {
            return Err(ContinuationError::Verify("invalid segment active_cycles"));
        }
        if b.start_regs[0] != 0 || b.end_regs[0] != 0 {
            return Err(ContinuationError::Verify(
                "register x0 must remain zero across boundaries",
            ));
        }
        if (b.start_mpc as usize) >= rom_len
            || (b.final_mpc as usize) >= rom_len
            || (b.next_mpc as usize) >= rom_len
        {
            return Err(ContinuationError::Verify("boundary micro-PC out of ROM range"));
        }
        if let ContRomOracle::Inline(r) = rom {
            if b.next_arch_first_u32 != r.entries[b.next_mpc as usize].arch_first_u32() {
                return Err(ContinuationError::Verify("boundary next_arch_first_u32 mismatch"));
            }
        }
        if s == 0 {
            if b.start_mpc != entry_mpc {
                return Err(ContinuationError::Verify("segment 0 start_mpc != rom.entry_mpc"));
            }
            if b.start_regs.iter().any(|&v| v != 0) {
                return Err(ContinuationError::Verify("segment 0 start_regs must be zero"));
            }
        }
        if s + 1 < s_count {
            let next_b = &proof.segments[s + 1].boundary;
            if b.next_mpc != next_b.start_mpc {
                return Err(ContinuationError::Verify(
                    "cross-segment control-flow mismatch",
                ));
            }
            if b.end_regs != next_b.start_regs {
                return Err(ContinuationError::Verify(
                    "cross-segment register state mismatch",
                ));
            }
            if seg.end_link_salt != proof.segments[s + 1].start_link_salt {
                return Err(ContinuationError::Verify(
                    "cross-segment ZK ring link salt mismatch",
                ));
            }
        } else {
            if seg.end_link_salt != proof.segments[0].start_link_salt {
                return Err(ContinuationError::Verify(
                    "final segment ZK ring link salt closure mismatch",
                ));
            }
            if b.active_cycles != seg_len {
                return Err(ContinuationError::Verify(
                    "final segment active_cycles must equal 2^log_cycles",
                ));
            }
            if b.final_mpc != halt_mpc || b.next_mpc != halt_mpc || b.next_arch_first_u32 != 0 {
                return Err(ContinuationError::Verify(
                    "final segment did not halt at halt_mpc",
                ));
            }
            let mut expected_final_32 = [0u64; 32];
            expected_final_32.copy_from_slice(&b.end_regs[..32]);
            if proof.final_regs != expected_final_32 {
                return Err(ContinuationError::Verify(
                    "final_regs mismatch with last segment end_regs",
                ));
            }
            let mut expected_pub_io = [0u8; 32];
            for i in 0..4 {
                expected_pub_io[i * 8..(i + 1) * 8]
                    .copy_from_slice(&b.end_regs[REG_PUB_IO_0 as usize + i].to_le_bytes());
            }
            if proof.public_io_digest != expected_pub_io {
                return Err(ContinuationError::Verify(
                    "public_io_digest mismatch with last segment x36..x39",
                ));
            }
        }
    }

    let public_ram_digest = initial_ram.digest(ram_addr_bits);
    let rom_d = rom.digest();
    let boundary_digests: Vec<[u8; 32]> = proof
        .segments
        .iter()
        .map(|s| s.boundary_commitment.digest)
        .collect();
    let seg_roots: Vec<[u8; 32]> = proof
        .segments
        .iter()
        .map(|s| s.proof.commitment.root)
        .collect();
    let global_ch = if use_tree_challenges {
        let leaf_cms: Vec<[u8; 32]> = boundary_digests
            .iter()
            .zip(seg_roots.iter())
            .enumerate()
            .map(|(s, (bd, r))| leaf_continuation_cm(s as u64, bd, r))
            .collect();
        let cm_root = fold_continuation_cm_tree(&leaf_cms);
        derive_mem_cont_challenges_tree(
            &rom_d,
            &public_ram_digest,
            s_count as u64,
            &cm_root,
            &proof.mem_scrub.commitment.root,
        )
    } else {
        let ContRomOracle::Inline(r) = rom else {
            return Err(ContinuationError::Verify(
                "CommittedRom ZK continuation requires tree challenges",
            ));
        };
        derive_mem_cont_challenges_digests(
            r,
            &public_ram_digest,
            &boundary_digests,
            &seg_roots,
            &proof.mem_scrub.commitment.root,
        )
    };
    let r1cs = crate::rv64i::build_dual_cpu_r1cs(rom.rom_base(), rom.ram_base());

    // 2. Verify every ZK segment + `MemCont` + `RegEndLink` + `MosaicZK` + `ZkAux`
    let mut total_seg_read = Gf128::ONE;
    let mut total_seg_write = Gf128::ONE;

    for (s, seg) in proof.segments.iter().enumerate() {
        let b = &seg.boundary;
        let bounds = vs_boundaries_for_parts(halt_mpc, b);
        let ctx = seg.boundary_commitment.digest;
        let start_regs_sparse = regs_to_sparse(&b.start_regs);

        let mut resolver = |_: &[Gf128], _: &[Gf128]| -> Result<Gf128, TwistShoutError> {
            Ok(seg.mem_cont.m_init_eval)
        };

        let mut prep = match rom {
            ContRomOracle::Inline(r) => verify_magnetar_zk_before_open(
                r,
                &public_ram_digest,
                None,
                Some(&mut resolver),
                &start_regs_sparse,
                bounds,
                Some(&ctx),
                Some(seg.mem_cont.table.log_rows),
                &seg.proof,
                Some(&r1cs),
            )?,
            ContRomOracle::Committed(h) => verify_magnetar_zk_before_open_committed_rom_with_ccs(
                h,
                ccs_specs,
                &public_ram_digest,
                None,
                Some(&mut resolver),
                &start_regs_sparse,
                bounds,
                Some(&ctx),
                Some(seg.mem_cont.table.log_rows),
                &seg.proof,
                Some(&r1cs),
            )?,
        };

        let cw = prep
            .comp_mem_words
            .ok_or(ContinuationError::Verify("missing comp_mem_words"))?;
        let coh = prep
            .comp_mem_oh_base
            .ok_or(ContinuationError::Verify("missing comp_mem_oh_base"))?;

        let (read_prod, write_prod) = {
            let mut sink = VerifierClaims::Zk(&mut prep.mosaic_claims);
            verify_mem_cont_segment_inner(
                s,
                b.log_cycles,
                ram_addr_bits,
                cw,
                coh,
                &prep.ram_r_bit,
                &prep.ram_r_k,
                prep.ram_m0_lin.as_ref(),
                &global_ch,
                &seg.mem_cont,
                Some(&mut prep.zk),
                &mut sink,
                &mut prep.transcript,
            )?
        };
        total_seg_read *= read_prod;
        total_seg_write *= write_prod;

        let r_end_bit = prep.transcript.challenge_vec(6);
        let r_end_k = prep.transcript.challenge_vec(REG_ADDR_BITS);
        let expected = eval_reg_array_mle(&b.start_regs, &r_end_bit, &r_end_k)
            + eval_reg_array_mle(&b.end_regs, &r_end_bit, &r_end_k);
        let exp_lin = ZkLinear::public(expected);
        let (got, _) = verify_delta_link_inner(
            2,
            3,
            14,
            8,
            b.log_cycles,
            &r_end_bit,
            &r_end_k,
            Some(&exp_lin),
            &seg.reg_end_link,
            Some(&mut prep.zk),
            &mut Vec::new(),
            Some(&mut prep.mosaic_claims),
            &mut prep.transcript,
        )?;
        if got != expected {
            return Err(ContinuationError::Verify("reg_end_link boundary mismatch"));
        }

        verify_mosaic_zk_with_ctx(
            &prep.layout,
            &seg.proof.commitment,
            &prep.mosaic_claims,
            &seg.proof.mosaic_zk_proof,
            &mut prep.zk,
            &mut prep.transcript,
        )?;
        prep.zk
            .finish(&seg.proof.zk_aux_proof, &mut prep.transcript)
            .map_err(ContinuationError::Verify)?;
    }

    // 3. Verify global ZK `InitScrub` / `FinalScrub` and check multiset product balance!
    let mut scrub_transcript = Transcript::new(b"magnetar-mem-scrub-v1");
    scrub_transcript.absorb_bytes(b"rom-digest", &rom_d);
    scrub_transcript.absorb_bytes(b"init-ram-digest", &public_ram_digest);
    scrub_transcript.absorb_u64(b"num-segs", s_count as u64);
    let (init_write_prod, final_read_prod) = verify_mem_scrub_zk(
        ram_addr_bits,
        s_count,
        initial_ram,
        &global_ch,
        &proof.mem_scrub,
        &mut scrub_transcript,
    )?;

    if init_write_prod * total_seg_write != total_seg_read * final_read_prod {
        return Err(ContinuationError::Verify(
            "global TAG_MEM_CONT multiset product mismatch",
        ));
    }

    Ok(())
}

// ============================================================================
// Distributed Continuation Proving Primitives (Serializable Jobs & Stateless Workers)
// ============================================================================

/// Self-contained, serializable work unit for committing or proving one continuation segment
/// on any independent worker machine (carries ONLY this segment's touched RAM and hint slice).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DistributedSegmentJob {
    pub seg_idx: usize,
    pub total_segments: usize,
    pub window_log_cycles: usize,
    pub zk: bool,
    pub use_tree_challenges: bool,
    pub boundary: SegmentBoundary,
    pub boundary_salt: [u8; 32],
    pub boundary_commitment: SaltedBoundaryCommitment,
    pub start_link_salt: [u8; 32],
    pub end_link_salt: [u8; 32],
    pub public_ram_digest: [u8; 32],
    pub touched_init_ram: SparseInitialRam,
    /// Exact `(addr, vi, vf, prev_ts)` table for this segment's `MemTableWitness`.
    pub mem_entries: Vec<(u32, u64, u64, u16)>,
    /// Hint words consumed by this segment alone, plus remaining tail count for `SYS_HINT_LEN`.
    pub hint_slice: Vec<u64>,
    pub hint_trailing_words: usize,
    pub commit_seed: [u8; 32],
    pub prove_seed: [u8; 32],
}

/// Self-contained, serializable work unit for committing or proving the global `MemScrub` table.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DistributedMemScrubJob {
    pub ram_addr_bits: usize,
    pub num_segments: usize,
    pub zk: bool,
    pub seed: [u8; 32],
    pub initial_ram: SparseInitialRam,
    /// `(addr, final_val, last_ts)` for every address touched across the execution.
    pub final_touched: Vec<(u32, u64, u16)>,
}

/// Complete distributed continuation plan generated once by the coordinator via fast RV64I execution.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DistributedPlan {
    pub rom_digest: [u8; 32],
    pub public_ram_digest: [u8; 32],
    pub window_log_cycles: usize,
    pub zk: bool,
    pub use_tree_challenges: bool,
    pub final_regs: [u64; 32],
    pub public_io_digest: [u8; 32],
    pub segment_jobs: Vec<DistributedSegmentJob>,
    pub scrub_job: DistributedMemScrubJob,
}

/// Pass-1 output from a stateless segment commit worker.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SegmentCommitArtifact {
    pub seg_idx: usize,
    pub commitment_root: [u8; 32],
}

/// Pass-2 output from a stateless segment proof worker.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum SegmentProofArtifact {
    NonZk(Box<SegmentProof>),
    Zk(Box<SegmentZkProof>),
}

/// Pass-2 output from a stateless `MemScrub` proof worker.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum MemScrubArtifact {
    NonZk(Box<MemScrubProof>),
    Zk(Box<MemScrubZkProof>),
}

/// Fast single-pass RV64I execution that partitions an arbitrarily long program into `S`
/// self-contained [`DistributedSegmentJob`]s and one [`DistributedMemScrubJob`].
#[allow(clippy::too_many_arguments)]
pub fn plan_distributed_continuation(
    rom: &PreprocessedRom,
    committed_rom: Option<&CommittedRom>,
    initial_ram: &SparseInitialRam,
    hint_tape: &mut HintTape,
    window_log_cycles: usize,
    max_segments: usize,
    zk: bool,
    use_tree_challenges: bool,
    mut rng: Option<&mut ZkRng>,
) -> Result<DistributedPlan, ContinuationError> {
    if window_log_cycles < 4 || window_log_cycles > 28 {
        return Err(ContinuationError::InvalidParams(
            "window_log_cycles must be in 4..=28",
        ));
    }
    if max_segments == 0 || max_segments > u16::MAX as usize {
        return Err(ContinuationError::InvalidParams(
            "max_segments must be in 1..=65535",
        ));
    }
    if zk && rng.is_none() {
        return Err(ContinuationError::InvalidParams(
            "ZK distributed continuation requires Some(rng)",
        ));
    }
    if committed_rom.is_some() && !use_tree_challenges {
        return Err(ContinuationError::InvalidParams(
            "CommittedRom distributed continuation requires use_tree_challenges = true",
        ));
    }
    rom.validate()
        .map_err(|e| ContinuationError::Magnetar(MagnetarError::InvalidParams(e)))?;
    initial_ram
        .validate(rom.ram_addr_bits)
        .map_err(|e| ContinuationError::Magnetar(MagnetarError::InvalidParams(e)))?;
    let public_ram_digest = initial_ram.digest(rom.ram_addr_bits);
    let rom_d = match committed_rom {
        Some(crom) => committed_rom_digest(&crom.header),
        None => rom_digest(rom),
    };

    let mut ram = PagedRam::from_initial(initial_ram);
    let mut cur_mpc = rom.entry_mpc;
    let mut cur_regs = [0u64; NUM_VIRTUAL_REGS];
    let mut ram_last_ts: HashMap<u32, u16> = HashMap::new();
    let mut all_touched: Vec<u32> = Vec::new();
    let mut segment_jobs = Vec::new();
    let mut final_regs = [0u64; 32];
    let mut public_io_digest = [0u8; 32];
    let total_hints = hint_tape.total_words();

    for seg_idx in 0..max_segments {
        let hint_start = hint_tape.cursor();
        let (exec, seg_log) = execute_segment_aligned(
            rom,
            &mut ram,
            hint_tape,
            cur_mpc,
            cur_regs,
            window_log_cycles,
            seg_idx,
            None,
        )?;
        let hint_end = hint_tape.cursor();
        let hint_slice = hint_tape.slice(hint_start, hint_end);
        let hint_trailing_words = total_hints.saturating_sub(hint_end);

        let final_mpc = exec.trace.mpc[exec.active_cycles - 1];
        let next_arch_first_u32 = rom.entries[exec.next_mpc as usize].arch_first_u32();
        let boundary = SegmentBoundary {
            seg_idx,
            log_cycles: seg_log,
            active_cycles: exec.active_cycles,
            start_mpc: cur_mpc,
            final_mpc,
            next_mpc: exec.next_mpc,
            next_arch_first_u32,
            start_regs: cur_regs,
            end_regs: exec.end_regs,
        };
        let (boundary_commitment, boundary_salt) = if let Some(r) = rng.as_deref_mut() {
            commit_salted_boundary(&boundary, r)
        } else {
            (
                SaltedBoundaryCommitment {
                    digest: boundary.digest(),
                },
                [0u8; 32],
            )
        };

        cur_mpc = exec.next_mpc;
        cur_regs = exec.end_regs;
        final_regs = exec.trace.final_regs;
        public_io_digest = exec.public_io_digest;
        let halted = exec.halted && final_mpc == rom.halt_mpc;

        let mut first_old: HashMap<u32, u64> = HashMap::with_capacity(exec.touched_addrs.len() * 2);
        for (&addr, &old) in exec.trace.ram_addr.iter().zip(exec.trace.ram_old.iter()) {
            first_old.entry(addr).or_insert(old);
        }
        let mut mem_entries = Vec::with_capacity(exec.touched_addrs.len());
        let mut touched_nonzero = Vec::new();
        for &addr in &exec.touched_addrs {
            let vf = ram.read_word(addr);
            let vi = first_old.get(&addr).copied().unwrap_or(vf);
            let ts = ram_last_ts.get(&addr).copied().unwrap_or(0);
            ram_last_ts.insert(addr, (seg_idx + 1) as u16);
            mem_entries.push((addr, vi, vf, ts));
            if vi != 0 {
                touched_nonzero.push((addr, vi));
            }
        }
        all_touched.extend_from_slice(&exec.touched_addrs);

        segment_jobs.push(DistributedSegmentJob {
            seg_idx,
            total_segments: 0, // patched below
            window_log_cycles,
            zk,
            use_tree_challenges,
            boundary,
            boundary_salt,
            boundary_commitment,
            start_link_salt: [0u8; 32],
            end_link_salt: [0u8; 32],
            public_ram_digest,
            touched_init_ram: SparseInitialRam::from_pairs(touched_nonzero),
            mem_entries,
            hint_slice,
            hint_trailing_words,
            commit_seed: [0u8; 32],
            prove_seed: [0u8; 32],
        });

        if halted {
            break;
        }
        if seg_idx + 1 == max_segments {
            return Err(ContinuationError::SegmentLimit(max_segments));
        }
    }

    let s_count = segment_jobs.len();
    let ring_salts: Vec<[u8; 32]> = if let Some(r) = rng.as_deref_mut() {
        (0..s_count)
            .map(|_| {
                let mut s = [0u8; 32];
                r.fill_bytes(&mut s);
                s
            })
            .collect()
    } else {
        vec![[0u8; 32]; s_count]
    };
    for (u, job) in segment_jobs.iter_mut().enumerate() {
        job.total_segments = s_count;
        job.start_link_salt = ring_salts[u];
        job.end_link_salt = ring_salts[(u + 1) % s_count];
        if let Some(r) = rng.as_deref_mut() {
            r.fill_bytes(&mut job.commit_seed);
            r.fill_bytes(&mut job.prove_seed);
        }
    }
    let mut scrub_seed = [0u8; 32];
    if let Some(r) = rng.as_deref_mut() {
        r.fill_bytes(&mut scrub_seed);
    }

    all_touched.push(0);
    for &(k, _) in &initial_ram.entries {
        all_touched.push(k);
    }
    all_touched.sort_unstable();
    all_touched.dedup();
    let final_touched: Vec<(u32, u64, u16)> = all_touched
        .into_iter()
        .map(|addr| {
            let vf = ram.read_word(addr);
            let ts = ram_last_ts.get(&addr).copied().unwrap_or(0);
            (addr, vf, ts)
        })
        .collect();

    Ok(DistributedPlan {
        rom_digest: rom_d,
        public_ram_digest,
        window_log_cycles,
        zk,
        use_tree_challenges,
        final_regs,
        public_io_digest,
        segment_jobs,
        scrub_job: DistributedMemScrubJob {
            ram_addr_bits: rom.ram_addr_bits,
            num_segments: s_count,
            zk,
            seed: scrub_seed,
            initial_ram: initial_ram.clone(),
            final_touched,
        },
    })
}

fn rebuild_scrub_state(
    job: &DistributedMemScrubJob,
) -> (PagedRam, Vec<Vec<u32>>, HashMap<u32, u16>) {
    let mut final_pairs = Vec::new();
    let mut touched = Vec::with_capacity(job.final_touched.len());
    let mut last_ts = HashMap::with_capacity(job.final_touched.len() * 2 + 1);
    for &(addr, vf, ts) in &job.final_touched {
        touched.push(addr);
        if vf != 0 {
            final_pairs.push((addr, vf));
        }
        if ts != 0 {
            last_ts.insert(addr, ts);
        }
    }
    let ram = PagedRam::from_initial(&SparseInitialRam::from_pairs(final_pairs));
    (ram, vec![touched], last_ts)
}

/// Stateless worker Pass-1: commit one segment from its [`DistributedSegmentJob`] and return
/// its 32-byte commitment root.
pub fn worker_commit_segment(
    rom: &PreprocessedRom,
    job: &DistributedSegmentJob,
) -> Result<SegmentCommitArtifact, ContinuationError> {
    let mut seg_ram = PagedRam::from_initial(&job.touched_init_ram);
    let mut seg_hints =
        HintTape::from_slice_with_trailing(job.hint_slice.clone(), job.hint_trailing_words);
    let (exec, _) = execute_segment_aligned(
        rom,
        &mut seg_ram,
        &mut seg_hints,
        job.boundary.start_mpc,
        job.boundary.start_regs,
        job.window_log_cycles,
        job.seg_idx,
        None,
    )?;
    let mw = MemTableWitness::build(
        rom.ram_addr_bits,
        job.seg_idx as u16,
        job.mem_entries.clone(),
    );
    let root = if job.zk {
        let mut crng = ZkRng::from_seed(job.commit_seed);
        let cs = commit_magnetar_segment_zk(rom, exec.trace, Some(&mw), &mut crng)?;
        cs.commitment.root
    } else {
        let cs = commit_magnetar_segment(rom, exec.trace, Some(&mw))?;
        cs.commitment.root
    };
    Ok(SegmentCommitArtifact {
        seg_idx: job.seg_idx,
        commitment_root: root,
    })
}

/// Stateless worker Pass-1: commit the global `MemScrub` table and return its 32-byte root.
pub fn worker_commit_mem_scrub(
    job: &DistributedMemScrubJob,
) -> Result<[u8; 32], ContinuationError> {
    let (mut ram, touched, last_ts) = rebuild_scrub_state(job);
    if job.zk {
        let mut rng = ZkRng::from_seed(job.seed);
        let committed = commit_mem_scrub_zk(
            job.ram_addr_bits,
            job.num_segments,
            &job.initial_ram,
            &mut ram,
            &touched,
            &last_ts,
            &mut rng,
        )?;
        Ok(committed.commitment.root)
    } else {
        let committed = commit_mem_scrub(
            job.ram_addr_bits,
            job.num_segments,
            &job.initial_ram,
            &mut ram,
            &touched,
            &last_ts,
        )?;
        Ok(committed.commitment.root)
    }
}

/// Coordinator Fiat–Shamir step: derive exact global [`MemContChallenges`] from all Pass-1 roots.
pub fn derive_distributed_challenges(
    rom: &PreprocessedRom,
    plan: &DistributedPlan,
    seg_roots: &[[u8; 32]],
    scrub_root: &[u8; 32],
) -> MemContChallenges {
    let boundary_digests: Vec<[u8; 32]> = plan
        .segment_jobs
        .iter()
        .map(|j| {
            if plan.zk {
                j.boundary_commitment.digest
            } else {
                j.boundary.digest()
            }
        })
        .collect();
    if plan.use_tree_challenges {
        let leaf_cms: Vec<[u8; 32]> = boundary_digests
            .iter()
            .zip(seg_roots.iter())
            .enumerate()
            .map(|(s, (bd, r))| leaf_continuation_cm(s as u64, bd, r))
            .collect();
        let cm_root = fold_continuation_cm_tree(&leaf_cms);
        derive_mem_cont_challenges_tree(
            &plan.rom_digest,
            &plan.public_ram_digest,
            plan.segment_jobs.len() as u64,
            &cm_root,
            scrub_root,
        )
    } else {
        derive_mem_cont_challenges_digests(
            rom,
            &plan.public_ram_digest,
            &boundary_digests,
            seg_roots,
            scrub_root,
        )
    }
}

/// Stateless worker Pass-2: prove one segment independently given `(job, global_ch)`.
pub fn worker_prove_segment(
    rom: &PreprocessedRom,
    committed_rom: Option<&CommittedRom>,
    job: &DistributedSegmentJob,
    global_ch: &MemContChallenges,
) -> Result<SegmentProofArtifact, ContinuationError> {
    let mut seg_ram = PagedRam::from_initial(&job.touched_init_ram);
    let mut seg_hints =
        HintTape::from_slice_with_trailing(job.hint_slice.clone(), job.hint_trailing_words);
    let (exec, _) = execute_segment_aligned(
        rom,
        &mut seg_ram,
        &mut seg_hints,
        job.boundary.start_mpc,
        job.boundary.start_regs,
        job.window_log_cycles,
        job.seg_idx,
        None,
    )?;
    let mw = MemTableWitness::build(
        rom.ram_addr_bits,
        job.seg_idx as u16,
        job.mem_entries.clone(),
    );
    let s_regs = regs_to_sparse(&job.boundary.start_regs);
    let bounds = vs_boundaries_for(rom, &job.boundary);
    let r1cs = crate::rv64i::build_dual_cpu_r1cs(rom.rom_base, rom.ram_base);

    if job.zk {
        let mut crng = ZkRng::from_seed(job.commit_seed);
        let cs = commit_magnetar_segment_zk(rom, exec.trace, Some(&mw), &mut crng)?;
        let mut prng = ZkRng::from_seed(job.prove_seed);
        let ctx = job.boundary_commitment.digest;
        let mut prep = prove_magnetar_committed_zk_with_rom_commitment(
            rom,
            committed_rom,
            cs,
            bounds,
            &s_regs,
            &job.public_ram_digest,
            Some(&ctx),
            Some(&job.touched_init_ram),
            true,
            Some(&r1cs),
            &mut prng,
        )?;
        let cw = prep.comp_mem_words.expect("mem_cont enabled");
        let coh = prep.comp_mem_oh_base.expect("mem_cont enabled");
        let ram_drefs: Vec<&[u8]> = prep.ram_digits.iter().map(|v| v.as_slice()).collect();
        let (sent_m0, m0_zv) = prep
            .ram_m0_blinded
            .as_ref()
            .expect("ZK continuation must blind ram_m0_eval");
        let mem_cont = {
            let mut sink = ProverClaims::Zk(&mut prep.mosaic_claims);
            prove_mem_cont_segment_inner(
                job.seg_idx,
                job.boundary.log_cycles,
                rom.ram_addr_bits,
                cw,
                coh,
                &prep.ram_addr,
                &ram_drefs,
                &prep.ram_inc,
                &prep.ram_r_bit,
                &prep.ram_r_k,
                prep.ram_m0_eval,
                Some((*sent_m0, &m0_zv.lin)),
                &mw,
                global_ch,
                Some(&mut prep.zk),
                &mut sink,
                &mut prep.transcript,
            )
        };
        let r_end_bit = prep.transcript.challenge_vec(6);
        let r_end_k = prep.transcript.challenge_vec(REG_ADDR_BITS);
        let wa_refs: Vec<&[u8]> = prep.reg_wa_digits.iter().map(|v| v.as_slice()).collect();
        let expected_delta = eval_reg_array_mle(&job.boundary.start_regs, &r_end_bit, &r_end_k)
            + eval_reg_array_mle(&job.boundary.end_regs, &r_end_bit, &r_end_k);
        let exp_lin = ZkLinear::public(expected_delta);
        let mut tmp_plain = Vec::new();
        let (reg_end_link, _) = prove_delta_link_inner(
            &wa_refs,
            3,
            14,
            &prep.reg_inc,
            8,
            &r_end_bit,
            &r_end_k,
            Some(&exp_lin),
            Some(&mut prep.zk),
            &mut tmp_plain,
            Some(&mut prep.mosaic_claims),
            &mut prep.transcript,
        );
        let (proof, _) = finish_magnetar_open_zk(prep)?;
        Ok(SegmentProofArtifact::Zk(Box::new(SegmentZkProof {
            boundary: job.boundary.clone(),
            boundary_salt: job.boundary_salt,
            boundary_commitment: job.boundary_commitment,
            start_link_salt: job.start_link_salt,
            end_link_salt: job.end_link_salt,
            proof,
            reg_end_link,
            mem_cont,
        })))
    } else {
        let cs = commit_magnetar_segment(rom, exec.trace, Some(&mw))?;
        let ctx = job.boundary.digest();
        let mut prep = prove_magnetar_committed_with_rom_commitment(
            rom,
            committed_rom,
            cs,
            bounds,
            &s_regs,
            &job.public_ram_digest,
            Some(&ctx),
            Some(&job.touched_init_ram),
            true,
            Some(&r1cs),
        )?;
        let cw = prep.comp_mem_words.expect("mem_cont enabled");
        let coh = prep.comp_mem_oh_base.expect("mem_cont enabled");
        let ram_drefs: Vec<&[u8]> = prep.ram_digits.iter().map(|v| v.as_slice()).collect();
        let mem_cont = prove_mem_cont_segment(
            job.seg_idx,
            job.boundary.log_cycles,
            rom.ram_addr_bits,
            cw,
            coh,
            &prep.ram_addr,
            &ram_drefs,
            &prep.ram_inc,
            &prep.ram_r_bit,
            &prep.ram_r_k,
            prep.ram_m0_eval,
            &mw,
            global_ch,
            &mut prep.mosaic_claims,
            &mut prep.transcript,
        );
        let r_end_bit = prep.transcript.challenge_vec(6);
        let r_end_k = prep.transcript.challenge_vec(REG_ADDR_BITS);
        let wa_refs: Vec<&[u8]> = prep.reg_wa_digits.iter().map(|v| v.as_slice()).collect();
        let (reg_end_link, _) = prove_delta_link_inner(
            &wa_refs,
            3,
            14,
            &prep.reg_inc,
            8,
            &r_end_bit,
            &r_end_k,
            None,
            None,
            &mut prep.mosaic_claims,
            None,
            &mut prep.transcript,
        );
        let (proof, _) = finish_magnetar_open(prep)?;
        Ok(SegmentProofArtifact::NonZk(Box::new(SegmentProof {
            boundary: job.boundary.clone(),
            proof,
            reg_end_link,
            mem_cont,
        })))
    }
}

/// Stateless worker Pass-2: prove the global `MemScrub` table given `(job, global_ch)`.
pub fn worker_prove_mem_scrub(
    rom_digest_bytes: &[u8; 32],
    public_ram_digest: &[u8; 32],
    job: &DistributedMemScrubJob,
    global_ch: &MemContChallenges,
) -> Result<MemScrubArtifact, ContinuationError> {
    let (mut ram, touched, last_ts) = rebuild_scrub_state(job);
    let mut scrub_transcript = Transcript::new(b"magnetar-mem-scrub-v1");
    scrub_transcript.absorb_bytes(b"rom-digest", rom_digest_bytes);
    scrub_transcript.absorb_bytes(b"init-ram-digest", public_ram_digest);
    scrub_transcript.absorb_u64(b"num-segs", job.num_segments as u64);
    if job.zk {
        let mut rng = ZkRng::from_seed(job.seed);
        let committed = commit_mem_scrub_zk(
            job.ram_addr_bits,
            job.num_segments,
            &job.initial_ram,
            &mut ram,
            &touched,
            &last_ts,
            &mut rng,
        )?;
        let proof = prove_mem_scrub_zk(committed, global_ch, &mut scrub_transcript, &mut rng)?;
        Ok(MemScrubArtifact::Zk(Box::new(proof)))
    } else {
        let committed = commit_mem_scrub(
            job.ram_addr_bits,
            job.num_segments,
            &job.initial_ram,
            &mut ram,
            &touched,
            &last_ts,
        )?;
        let proof = prove_mem_scrub(committed, global_ch, &mut scrub_transcript)?;
        Ok(MemScrubArtifact::NonZk(Box::new(proof)))
    }
}

/// Assemble completed worker artifacts into a verified-ready [`SegmentedProof`].
pub fn assemble_distributed_nonzk(
    plan: &DistributedPlan,
    segments: Vec<SegmentProof>,
    mem_scrub: MemScrubProof,
) -> Result<SegmentedProof, ContinuationError> {
    if segments.len() != plan.segment_jobs.len() {
        return Err(ContinuationError::InvalidParams("incomplete segment proofs"));
    }
    Ok(SegmentedProof {
        window_log_cycles: plan.window_log_cycles,
        segments,
        mem_scrub,
        final_regs: plan.final_regs,
        public_io_digest: plan.public_io_digest,
    })
}

/// Assemble completed worker artifacts into a verified-ready [`SegmentedZkProof`].
pub fn assemble_distributed_zk(
    plan: &DistributedPlan,
    segments: Vec<SegmentZkProof>,
    mem_scrub: MemScrubZkProof,
) -> Result<SegmentedZkProof, ContinuationError> {
    if segments.len() != plan.segment_jobs.len() {
        return Err(ContinuationError::InvalidParams("incomplete segment proofs"));
    }
    Ok(SegmentedZkProof {
        window_log_cycles: plan.window_log_cycles,
        segments,
        mem_scrub,
        final_regs: plan.final_regs,
        public_io_digest: plan.public_io_digest,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rv64i::preprocess_rv64i;
    use magnetar_spec::syscall::{SYS_GF128_MUL, SYS_SHA256_COMPRESS};
    use magnetar_spec::{Instruction, MachineConfig, Op, ProgramImage};

    fn enc(op: Op, rd: u8, rs1: u8, rs2: u8, imm: i64, shamt: u8) -> u32 {
        Instruction {
            op,
            rd,
            rs1,
            rs2,
            imm,
            shamt,
        }
        .encode()
    }

    #[test]
    fn continuation_multi_segment_rv64im_precompile_and_tamper() {
        let rom_base = 0x1000u64;
        let ram_base = 0x8000_0000u64;
        let ram_addr_bits = 24; // 128 MiB sparse RAM!

        // Loop accumulating hash + GF128 + Mul over > 150 cycles -> 4 windows of 2^6 = 64 cycles!
        const IV: [u32; 8] = [
            0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
            0x5be0cd19,
        ];
        let mut msg = [0u8; 64];
        msg[0..3].copy_from_slice(b"abc");
        msg[3] = 0x80;
        msg[62..64].copy_from_slice(&24u16.to_be_bytes());
        let mut init_pairs = Vec::new();
        for i in 0..4u32 {
            init_pairs.push((
                i,
                (IV[2 * i as usize] as u64) | ((IV[2 * i as usize + 1] as u64) << 32),
            ));
        }
        for i in 0..8u32 {
            init_pairs.push((
                4 + i,
                u64::from_le_bytes(msg[i as usize * 8..i as usize * 8 + 8].try_into().unwrap()),
            ));
        }
        let gf_a = Gf128(0x1122_3344_5566_7788_99aa_bbcc_ddee_ff01u128);
        let gf_b = Gf128(0x0102_0304_0506_0708_090a_0b0c_0d0e_0f10u128);
        init_pairs.push((20, gf_a.0 as u64));
        init_pairs.push((21, (gf_a.0 >> 64) as u64));
        init_pairs.push((22, gf_b.0 as u64));
        init_pairs.push((23, (gf_b.0 >> 64) as u64));
        let init_ram = SparseInitialRam::from_pairs(init_pairs);

        // Program (~180 cycles spanning 3-4 segments of 64 cycles):
        // - Loads ram_base = 0x8000_0000
        // - Runs 1 SHA-256 compression in Seg 0/1
        // - Loops 40 times multiplying + storing words in high RAM (`0x8400_0000`)
        // - Runs 1 GF(2^128) mul near the end
        let prog = vec![
            enc(Op::Lui, 5, 0, 0, -0x8000_0000i64, 0),
            enc(Op::Slli, 5, 5, 0, 0, 32),
            enc(Op::Srli, 5, 5, 0, 0, 32), // x5 = 0x8000_0000
            // 1) SHA-256 compress
            enc(Op::Add, 10, 5, 0, 0, 0),
            enc(Op::Addi, 11, 5, 0, 32, 0),
            enc(Op::Addi, 17, 0, 0, SYS_SHA256_COMPRESS as i64, 0),
            enc(Op::Ecall, 0, 0, 0, 0, 0),
            // 2) Loop counter x6 = 37, acc x7 = 1, factor x8 = 3, write offset x9 = x5 + (1<<26)
            enc(Op::Addi, 6, 0, 0, 37, 0),
            enc(Op::Addi, 7, 0, 0, 1, 0),
            enc(Op::Addi, 8, 0, 0, 3, 0),
            enc(Op::Addi, 9, 0, 0, 1, 0),
            enc(Op::Slli, 9, 9, 0, 0, 26),
            enc(Op::Add, 9, 5, 9, 0, 0),
            // loop (pc offset -12):
            enc(Op::Mul, 7, 7, 8, 0, 0),
            enc(Op::Sd, 0, 9, 7, 0, 0),
            enc(Op::Addi, 6, 6, 0, -1, 0),
            enc(Op::Bne, 0, 6, 0, -12, 0),
            // 3) Read back high-RAM word into x20 & initial SHA-256 output into x21
            enc(Op::Ld, 20, 9, 0, 0, 0),
            enc(Op::Lw, 21, 5, 0, 0, 0),
            // 4) GF(2^128) mul at bytes 160, 176 (words 20..24)
            enc(Op::Addi, 10, 5, 0, 160, 0),
            enc(Op::Addi, 11, 5, 0, 176, 0),
            enc(Op::Addi, 17, 0, 0, SYS_GF128_MUL as i64, 0),
            enc(Op::Ecall, 0, 0, 0, 0, 0),
            enc(Op::Ld, 22, 5, 0, 160, 0),
            enc(Op::Addi, 17, 0, 0, 93, 0),
            enc(Op::Ecall, 0, 0, 0, 0, 0),
        ];

        let cfg = MachineConfig {
            entry: rom_base,
            rom_base,
            ram_base,
            ram_size: 1usize << (ram_addr_bits + 3),
            stack_top: ram_base + (1u64 << (ram_addr_bits + 3)),
            max_cycles: 1024,
        };
        let rom = preprocess_rv64i(&ProgramImage::new(rom_base, prog), &cfg, ram_addr_bits).unwrap();

        let (seg_proof, _timings) = prove_segmented(&rom, &init_ram, 6, 16).unwrap();
        assert!(seg_proof.segments.len() >= 3);
        assert_eq!(seg_proof.final_regs[20], 3u64.pow(37));
        assert_eq!(seg_proof.final_regs[21] as u32, 0xba7816bf);
        assert_eq!(seg_proof.final_regs[22], (gf_a * gf_b).0 as u64);

        verify_segmented(&rom, &init_ram, &seg_proof).expect("multi-segment proof MUST verify!");

        // Adversarial 1: tampering final register across boundary MUST fail!
        let mut bad_reg = seg_proof.clone();
        bad_reg.segments[0].boundary.end_regs[7] ^= 1;
        bad_reg.segments[1].boundary.start_regs[7] ^= 1;
        assert!(verify_segmented(&rom, &init_ram, &bad_reg).is_err());

        // Adversarial 2: tampering `mem_cont` accumulators, `m_init_eval`, or `mem_scrub` MUST fail!
        let mut bad_ram = seg_proof.clone();
        bad_ram.segments[0].mem_cont.write_bus.root_prod += Gf128::ONE;
        assert!(verify_segmented(&rom, &init_ram, &bad_ram).is_err());

        let mut bad_m0 = seg_proof.clone();
        bad_m0.segments[1].mem_cont.m_init_eval += Gf128::ONE;
        assert!(verify_segmented(&rom, &init_ram, &bad_m0).is_err());

        let mut bad_scrub = seg_proof.clone();
        bad_scrub.mem_scrub.init_ram_eval += Gf128::ONE;
        assert!(verify_segmented(&rom, &init_ram, &bad_scrub).is_err());

        // Adversarial 3: tampering completeness product (`comp_v_valid`) MUST fail!
        let mut bad_comp = seg_proof.clone();
        bad_comp.segments[0].mem_cont.comp_v_valid += Gf128::ONE;
        assert!(verify_segmented(&rom, &init_ram, &bad_comp).is_err());

        // Adversarial 4: tampering control-flow `next_mpc`/`start_mpc` MUST fail!
        let mut bad_pc = seg_proof.clone();
        bad_pc.segments[0].boundary.next_mpc ^= 1;
        bad_pc.segments[1].boundary.start_mpc ^= 1;
        assert!(verify_segmented(&rom, &init_ram, &bad_pc).is_err());

        // Adversarial 5: tampering `seg_idx` in boundary MUST fail!
        let mut bad_idx = seg_proof.clone();
        bad_idx.segments[0].boundary.seg_idx = 1;
        assert!(verify_segmented(&rom, &init_ram, &bad_idx).is_err());
    }

    #[test]
    fn continuation_28bit_2gib_jalr_and_stub_guard() {
        let rom_base = 0x100u64;
        let ram_base = 0x1_0000_0000u64; // 1 << 32 (4 GiB aligned for ram_addr_bits = 28 -> 2 GiB)
        let ram_addr_bits = 28;
        let init_ram = SparseInitialRam::from_pairs(vec![
            (0, 0x1111_2222_3333_4444),
            ((1u32 << 27) + 9, 0xdead_beef_cafe_babe), // word at > 1 GiB offset
        ]);

        // Test JALR right across segment boundary (window = 16 cycles) + 28-bit sparse RAM writes & reads.
        // pc indices (4 bytes each):
        // 0: x5 = 0x1_0000_0000 (Addi x5,x0,1; Slli x5,x5,32)
        // 2: x6 = 1 << 30 (+ 72 bytes -> word (1<<27)+9)
        // 6: load word (1<<27)+9 -> x10, store x10 ^ 0xff to word (1<<27)+10, NOPs so JALR sits at cycle 15 -> 16!
        let mut prog = vec![
            enc(Op::Addi, 5, 0, 0, 1, 0),
            enc(Op::Slli, 5, 5, 0, 0, 32), // x5 = ram_base
            enc(Op::Addi, 6, 0, 0, 1, 0),
            enc(Op::Slli, 6, 6, 0, 0, 30), // 1 GiB byte offset
            enc(Op::Add, 6, 5, 6, 0, 0),
            enc(Op::Ld, 10, 6, 0, 72, 0),   // word (1<<27)+9
            enc(Op::Xori, 11, 10, 0, 0xff, 0),
            enc(Op::Sd, 0, 6, 11, 80, 0),   // word (1<<27)+10
            // x12 = target PC after JALR: skip 1 trap instruction right after JALR!
        ];
        // Fill NOPs until cycle index 13 so JALR lands cleanly near window=16 boundary
        while prog.len() < 13 {
            prog.push(enc(Op::Addi, 0, 0, 0, 0, 0));
        }
        let target_pc = (rom_base + (16 * 4) as u64) as i64;
        prog.push(enc(Op::Addi, 12, 0, 0, target_pc, 0)); // idx 13
        prog.push(enc(Op::Jalr, 13, 12, 0, 0, 0));        // idx 14 -> jumps over idx 15!
        prog.push(enc(Op::Addi, 20, 0, 0, 999, 0));       // idx 15 (MUST be skipped!)
        // idx 16 (Segment 1 start): read back high-RAM word (1<<27)+10 + check x13 link!
        prog.push(enc(Op::Ld, 21, 6, 0, 80, 0));
        prog.push(enc(Op::Addi, 17, 0, 0, 93, 0));
        prog.push(enc(Op::Ecall, 0, 0, 0, 0, 0));

        let cfg = MachineConfig {
            entry: rom_base,
            rom_base,
            ram_base,
            ram_size: 1usize << (ram_addr_bits + 3),
            stack_top: ram_base + (1u64 << (ram_addr_bits + 3)),
            max_cycles: 256,
        };
        let rom = preprocess_rv64i(&ProgramImage::new(rom_base, prog), &cfg, ram_addr_bits).unwrap();
        let (proof, _timings) = prove_segmented(&rom, &init_ram, 4, 8).unwrap();
        assert!(proof.segments.len() >= 2);
        assert_eq!(proof.final_regs[20], 0);
        assert_eq!(proof.final_regs[21], 0xdead_beef_cafe_babe ^ 0xff);
        assert_eq!(proof.final_regs[13], rom_base + 15 * 4);
        verify_segmented(&rom, &init_ram, &proof).expect("28-bit JALR continuation MUST verify!");

        // Auto-alignment test: SYS_GF128_MUL starting at cycle 10 with window_log_cycles = 4 (16 cycles)
        // previously failed with CrossSegmentPrecompileStub; now Seg 0 auto-aligns via active_cycles < 16
        // + halt_mpc tail padding, and Seg 1 executes the complete stub!
        let stub_prog = vec![
            enc(Op::Addi, 5, 0, 0, 1, 0),
            enc(Op::Slli, 5, 5, 0, 0, 32),
            enc(Op::Add, 10, 5, 0, 0, 0),
            enc(Op::Add, 11, 5, 0, 0, 0),
            enc(Op::Addi, 0, 0, 0, 0, 0),
            enc(Op::Addi, 0, 0, 0, 0, 0),
            enc(Op::Addi, 0, 0, 0, 0, 0),
            enc(Op::Addi, 0, 0, 0, 0, 0),
            enc(Op::Addi, 0, 0, 0, 0, 0),
            enc(Op::Addi, 0, 0, 0, 0, 0),
            enc(Op::Addi, 17, 0, 0, SYS_GF128_MUL as i64, 0), // cycle 10; stub reaches cycle >= 16!
            enc(Op::Ecall, 0, 0, 0, 0, 0),
            enc(Op::Addi, 17, 0, 0, 93, 0),
            enc(Op::Ecall, 0, 0, 0, 0, 0),
        ];
        let stub_rom =
            preprocess_rv64i(&ProgramImage::new(rom_base, stub_prog), &cfg, ram_addr_bits).unwrap();
        let (aligned_proof, _) = prove_segmented(&stub_rom, &init_ram, 4, 8)
            .expect("auto-aligned precompile stub across window=16 MUST succeed!");
        assert!(
            aligned_proof.segments[0].boundary.active_cycles < 16,
            "expected Seg 0 to auto-align with active_cycles < 16, got {}",
            aligned_proof.segments[0].boundary.active_cycles
        );
        verify_segmented(&stub_rom, &init_ram, &aligned_proof)
            .expect("auto-aligned segment proof MUST verify!");

        // Tamper test: mutating `active_cycles` on auto-aligned segment MUST fail!
        let mut bad_active = aligned_proof.clone();
        bad_active.segments[0].boundary.active_cycles += 1;
        assert!(verify_segmented(&stub_rom, &init_ram, &bad_active).is_err());

        // Also test ZK mode on the same auto-aligned program!
        let mut zk_rng = ZkRng::from_seed([0x77u8; 32]);
        let (aligned_zk, _) = prove_segmented_zk(&stub_rom, &init_ram, 4, 8, &mut zk_rng)
            .expect("auto-aligned ZK precompile stub MUST succeed!");
        assert!(aligned_zk.segments[0].boundary.active_cycles < 16);
        verify_segmented_zk(&stub_rom, &init_ram, &aligned_zk)
            .expect("auto-aligned ZK proof MUST verify!");

        // Still reject if a single atomic precompile stub (Keccak = 77 uops) literally exceeds 2^4 = 16 cycles!
        let kec_prog = vec![
            enc(Op::Addi, 5, 0, 0, 1, 0),
            enc(Op::Slli, 5, 5, 0, 0, 32),
            enc(Op::Add, 10, 5, 0, 0, 0),
            enc(
                Op::Addi,
                17,
                0,
                0,
                magnetar_spec::syscall::SYS_KECCAK_PERMUTE as i64,
                0,
            ),
            enc(Op::Ecall, 0, 0, 0, 0, 0),
            enc(Op::Addi, 17, 0, 0, 93, 0),
            enc(Op::Ecall, 0, 0, 0, 0, 0),
        ];
        let kec_rom =
            preprocess_rv64i(&ProgramImage::new(rom_base, kec_prog), &cfg, ram_addr_bits).unwrap();
        match prove_segmented(&kec_rom, &init_ram, 4, 8) {
            Err(ContinuationError::CrossSegmentPrecompileStub(_)) => {}
            other => panic!(
                "expected CrossSegmentPrecompileStub for 77-uop Keccak in 16-cycle window, got {:?}",
                other.err()
            ),
        }
    }

    #[test]
    fn hint_and_commit_private_witness_end_to_end() {
        use crate::magnetar::{prove_magnetar, verify_magnetar};
        use crate::precompile::sha256::Sha256Event;
        use crate::rv64i::execute_compact_sparse_with_hints;
        use magnetar_spec::syscall::{SYS_COMMIT, SYS_HINT, SYS_HINT_LEN};

        let rom_base = 0x1000u64;
        let ram_base = 0x8000_0000u64;
        let ram_addr_bits = 16;

        // Untouched non-zero words in `initial_ram` verify `InitScrub`/`FinalScrub` preservation too!
        let init_ram = SparseInitialRam::from_pairs(vec![(777, 0xfeed_face_cafebabe)]);

        // Secret witness delivered ONLY via `HintTape` (never in `init_ram`!):
        // Two secret u64s `a`, `b`, hashed via SHA-256 over IV and committed with `SYS_COMMIT`.
        let secret_a = 0x1122_3344_5566_7788u64;
        let secret_b = 0x99aa_bbcc_ddee_ff01u64;
        let iv: [u32; 8] = [
            0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
            0x5be0cd19,
        ];
        let mut msg = [0u8; 64];
        msg[0..8].copy_from_slice(&secret_a.to_le_bytes());
        msg[8..16].copy_from_slice(&secret_b.to_le_bytes());
        let mut expected_hash = iv;
        Sha256Event::compress256_block(&mut expected_hash, &msg);
        let mut expected_digest = [0u8; 32];
        for i in 0..4 {
            let w = (expected_hash[2 * i] as u64) | ((expected_hash[2 * i + 1] as u64) << 32);
            expected_digest[i * 8..(i + 1) * 8].copy_from_slice(&w.to_le_bytes());
        }

        // Program:
        // - Loads x5 = ram_base
        // - Reads SYS_HINT_LEN -> x20 (must be 2), reads SYS_HINT twice -> x21, x22
        // - Stores SHA-256 IV at ram_base[0..4] & secret (x21, x22) at ram_base[4..6]
        // - Invokes SYS_SHA256_COMPRESS -> overwrites ram_base[0..4] with hash
        // - Invokes SYS_COMMIT(a0 = ram_base) -> sets x36..x39 = digest
        // - Loops 25 times multiplying so segmented execution spans >= 2 segments (`window = 64`)
        let mut prog = vec![
            enc(Op::Lui, 5, 0, 0, -0x8000_0000i64, 0),
            enc(Op::Slli, 5, 5, 0, 0, 32),
            enc(Op::Srli, 5, 5, 0, 0, 32), // x5 = ram_base
            enc(Op::Addi, 17, 0, 0, SYS_HINT_LEN as i64, 0),
            enc(Op::Ecall, 0, 0, 0, 0, 0),
            enc(Op::Add, 20, 10, 0, 0, 0), // x20 = 2
            enc(Op::Addi, 17, 0, 0, SYS_HINT as i64, 0),
            enc(Op::Ecall, 0, 0, 0, 0, 0),
            enc(Op::Add, 21, 10, 0, 0, 0), // x21 = secret_a
            enc(Op::Addi, 17, 0, 0, SYS_HINT as i64, 0),
            enc(Op::Ecall, 0, 0, 0, 0, 0),
            enc(Op::Add, 22, 10, 0, 0, 0), // x22 = secret_b
        ];
        // Write SHA-256 IV into x5[0..4] (via Lui/Addi? Pack directly using LuI/Addi or simply write 32-bit pairs with LUI+ADDI):
        for i in 0..4usize {
            let w = (iv[2 * i] as u64) | ((iv[2 * i + 1] as u64) << 32);
            // Put lo 32b in x6, hi 32b in x7 via helper:
            let lo = (w & 0xffff_ffff) as u32;
            let hi = (w >> 32) as u32;
            let hi_lo = (lo.wrapping_add(0x800) & 0xffff_f000) as i32 as i64;
            let lo_lo = ((lo & 0xfff) as i32 as i64) - (((lo & 0x800) as i64) << 1);
            let hi_hi = (hi.wrapping_add(0x800) & 0xffff_f000) as i32 as i64;
            let lo_hi = ((hi & 0xfff) as i32 as i64) - (((hi & 0x800) as i64) << 1);
            prog.push(enc(Op::Lui, 6, 0, 0, hi_lo, 0));
            prog.push(enc(Op::Addi, 6, 6, 0, lo_lo, 0));
            prog.push(enc(Op::Slli, 6, 6, 0, 0, 32));
            prog.push(enc(Op::Srli, 6, 6, 0, 0, 32));
            prog.push(enc(Op::Lui, 7, 0, 0, hi_hi, 0));
            prog.push(enc(Op::Addi, 7, 7, 0, lo_hi, 0));
            prog.push(enc(Op::Slli, 7, 7, 0, 0, 32));
            prog.push(enc(Op::Or, 6, 6, 7, 0, 0));
            prog.push(enc(Op::Sd, 0, 5, 6, (i * 8) as i64, 0));
        }
        prog.push(enc(Op::Sd, 0, 5, 21, 32, 0));
        prog.push(enc(Op::Sd, 0, 5, 22, 40, 0));
        // SHA-256 compress
        prog.push(enc(Op::Add, 10, 5, 0, 0, 0));
        prog.push(enc(Op::Addi, 11, 5, 0, 32, 0));
        prog.push(enc(Op::Addi, 17, 0, 0, SYS_SHA256_COMPRESS as i64, 0));
        prog.push(enc(Op::Ecall, 0, 0, 0, 0, 0));
        // SYS_COMMIT(ram_base)
        prog.push(enc(Op::Add, 10, 5, 0, 0, 0));
        prog.push(enc(Op::Addi, 17, 0, 0, SYS_COMMIT as i64, 0));
        prog.push(enc(Op::Ecall, 0, 0, 0, 0, 0));
        // Small Mul loop to cross segments
        prog.push(enc(Op::Addi, 6, 0, 0, 12, 0));
        prog.push(enc(Op::Addi, 7, 0, 0, 1, 0));
        prog.push(enc(Op::Addi, 8, 0, 0, 7, 0));
        prog.push(enc(Op::Mul, 7, 7, 8, 0, 0));
        prog.push(enc(Op::Addi, 6, 6, 0, -1, 0));
        prog.push(enc(Op::Bne, 0, 6, 0, -8, 0));
        prog.push(enc(Op::Addi, 17, 0, 0, 93, 0));
        prog.push(enc(Op::Ecall, 0, 0, 0, 0, 0));

        let cfg = MachineConfig {
            entry: rom_base,
            rom_base,
            ram_base,
            ram_size: 1usize << (ram_addr_bits + 3),
            stack_top: ram_base + (1u64 << (ram_addr_bits + 3)),
            max_cycles: 2048,
        };
        let rom = preprocess_rv64i(&ProgramImage::new(rom_base, prog), &cfg, ram_addr_bits).unwrap();
        assert!(rom.precompile_cfg.hint);

        // 1. Single-shot `prove_magnetar` + `verify_magnetar` with HintTape
        let mut hint1 = HintTape::new(vec![secret_a, secret_b]);
        let trace1 = execute_compact_sparse_with_hints(&rom, &init_ram, &mut hint1, 256).unwrap();
        assert_eq!(trace1.final_regs[20], 2);
        assert_eq!(trace1.final_regs[21], secret_a);
        assert_eq!(trace1.final_regs[22], secret_b);
        let (single_proof, _) = prove_magnetar(&rom, trace1, None).unwrap();
        verify_magnetar(&rom, &init_ram, &single_proof, None)
            .expect("single-shot hint + commit proof MUST verify!");

        // 2. Multi-segment `prove_segmented_with_hints` + `verify_segmented`
        let mut hint2 = HintTape::new(vec![secret_a, secret_b]);
        let (seg_proof, _) = prove_segmented_with_hints(&rom, &init_ram, &mut hint2, 6, 16).unwrap();
        assert!(seg_proof.segments.len() >= 2);
        assert_eq!(seg_proof.public_io_digest, expected_digest);
        verify_segmented(&rom, &init_ram, &seg_proof)
            .expect("segmented hint + commit proof MUST verify!");

        // Adversarial: tampering public_io_digest fails!
        let mut bad_pub = seg_proof;
        bad_pub.public_io_digest[0] ^= 1;
        assert!(verify_segmented(&rom, &init_ram, &bad_pub).is_err());
    }

    #[test]
    fn salted_boundary_commitment_and_zk_delta_link_roundtrip_and_tamper() {
        let b = SegmentBoundary {
            seg_idx: 1,
            log_cycles: 4,
            active_cycles: 16,
            start_mpc: 2,
            final_mpc: 9,
            next_mpc: 10,
            next_arch_first_u32: 0,
            start_regs: [0x1234u64; NUM_VIRTUAL_REGS],
            end_regs: [0x5678u64; NUM_VIRTUAL_REGS],
        };
        let mut rng1 = ZkRng::from_seed([0x11u8; 32]);
        let mut rng2 = ZkRng::from_seed([0x22u8; 32]);
        let (cm1, salt1) = commit_salted_boundary(&b, &mut rng1);
        let (cm2, salt2) = commit_salted_boundary(&b, &mut rng2);
        assert_ne!(cm1, cm2, "salted boundary commitments must hide identical boundaries");
        assert!(verify_salted_boundary(&b, &salt1, &cm1));
        assert!(verify_salted_boundary(&b, &salt2, &cm2));
        assert!(!verify_salted_boundary(&b, &salt2, &cm1));
        let mut b_bad = b.clone();
        b_bad.end_regs[5] ^= 1;
        assert!(!verify_salted_boundary(&b_bad, &salt1, &cm1));

        // ZK delta link test (d = 2, c_bits = 3, log_cycles = 4)
        let n = 4usize;
        let t = 1usize << n;
        let d0: Vec<u8> = (0..t).map(|j| (j & 7) as u8).collect();
        let d1: Vec<u8> = (0..t).map(|j| ((j >> 3) & 7) as u8).collect();
        let inc: Vec<u64> = (0..t).map(|j| (j as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)).collect();

        let mut zk_rng = ZkRng::from_seed([0x44u8; 32]);
        let num_rand = 256;
        let num_prods = 8;
        let mut p_ctx = ZkProverCtx::new(num_rand, num_prods, &mut zk_rng);
        let cm_zk = p_ctx.commitment();
        let zk_log_m = p_ctx.log_m();
        let mut p_tr = Transcript::new(b"zk-delta-test");
        let r_bit = p_tr.challenge_vec(6);
        let r_k = p_tr.challenge_vec(6);

        let mut p_plain = Vec::new();
        let mut p_zk_claims = Vec::new();
        let (dl_proof, _) = prove_delta_link_inner(
            &[&d0, &d1],
            3,
            14,
            &inc,
            8,
            &r_bit,
            &r_k,
            None,
            Some(&mut p_ctx),
            &mut p_plain,
            Some(&mut p_zk_claims),
            &mut p_tr,
        );
        assert!(p_plain.is_empty());
        let (sc_masked_inits, zk_products, zk_aux_proof) = p_ctx.finish(&mut zk_rng, &mut p_tr);

        let mut v_tr = Transcript::new(b"zk-delta-test");
        let vr_bit = v_tr.challenge_vec(6);
        let vr_k = v_tr.challenge_vec(6);
        let mut v_ctx = ZkVerifierCtx::new(
            cm_zk,
            zk_log_m,
            num_rand,
            num_prods,
            &sc_masked_inits,
            &zk_products,
        )
        .unwrap();
        let mut v_plain = Vec::new();
        let mut v_zk_claims = Vec::new();
        verify_delta_link_inner(
            2,
            3,
            14,
            8,
            n,
            &vr_bit,
            &vr_k,
            None,
            &dl_proof,
            Some(&mut v_ctx),
            &mut v_plain,
            Some(&mut v_zk_claims),
            &mut v_tr,
        )
        .expect("ZK delta link verify failed");
        assert_eq!(p_zk_claims.len(), v_zk_claims.len());
        for (pc, vc) in p_zk_claims.iter().zip(v_zk_claims.iter()) {
            assert_eq!(vc.comp_id, pc.comp_id);
            assert_eq!(vc.point, pc.point);
            assert_eq!(vc.value_lin.pub_offset, pc.value.lin.pub_offset);
            assert_eq!(vc.value_lin.terms, pc.value.lin.terms);
        }
        v_ctx
            .finish(&zk_aux_proof, &mut v_tr)
            .expect("ZK delta link aux verify failed");

        // Tamper test
        let mut bad_dl = dl_proof.clone();
        bad_dl.wa_eval += Gf128::ONE;
        let mut v_tr2 = Transcript::new(b"zk-delta-test");
        let vr_bit2 = v_tr2.challenge_vec(6);
        let vr_k2 = v_tr2.challenge_vec(6);
        let mut v_ctx2 = ZkVerifierCtx::new(
            cm_zk,
            zk_log_m,
            num_rand,
            num_prods,
            &sc_masked_inits,
            &zk_products,
        )
        .unwrap();
        let mut v_zk_claims2 = Vec::new();
        verify_delta_link_inner(
            2,
            3,
            14,
            8,
            n,
            &vr_bit2,
            &vr_k2,
            None,
            &bad_dl,
            Some(&mut v_ctx2),
            &mut Vec::new(),
            Some(&mut v_zk_claims2),
            &mut v_tr2,
        )
        .unwrap();
        assert!(v_ctx2.finish(&zk_aux_proof, &mut v_tr2).is_err());
    }

    #[test]
    fn continuation_zk_multi_segment_hints_and_tamper() {
        let ram_base = 0x1000_0000u64;
        let rom_base = 0x1000u64;
        let ram_addr_bits = 12;

        // Program reads 2 secret HintTape words, writes + reads RAM across multiple segments, commits digest, halts.
        let prog = vec![
            enc(Op::Lui, 10, 0, 0, ram_base as i64, 0),
            enc(Op::Addi, 17, 0, 0, 1000, 0), // SYS_HINT -> secret0 = 17
            enc(Op::Ecall, 0, 0, 0, 0, 0),
            enc(Op::Addi, 5, 10, 0, 0, 0),    // x5 = secret0
            enc(Op::Lui, 10, 0, 0, ram_base as i64, 0),
            enc(Op::Addi, 17, 0, 0, 1000, 0), // SYS_HINT -> secret1 = 25
            enc(Op::Ecall, 0, 0, 0, 0, 0),
            enc(Op::Add, 6, 5, 10, 0, 0),     // x6 = secret0 + secret1 = 42
            enc(Op::Lui, 10, 0, 0, ram_base as i64, 0),
            enc(Op::Sd, 0, 10, 6, 64, 0),     // RAM[base+64] = 42
            // Loop 8 iterations incrementing RAM[base+64] so execution spans multiple 32-cycle segments!
            enc(Op::Addi, 8, 0, 0, 8, 0),
            // loop_head (idx 11):
            enc(Op::Ld, 7, 10, 0, 64, 0),
            enc(Op::Addi, 7, 7, 0, 1, 0),
            enc(Op::Sd, 0, 10, 7, 64, 0),
            enc(Op::Addi, 8, 8, 0, -1, 0),
            enc(Op::Bne, 0, 8, 0, -16, 0),
            enc(Op::Ld, 7, 10, 0, 64, 0),     // x7 = 50
            enc(Op::Sd, 0, 10, 7, 0, 0),
            enc(Op::Addi, 17, 0, 0, 1003, 0), // SYS_COMMIT(a0 = ram_base)
            enc(Op::Ecall, 0, 0, 0, 0, 0),
            enc(Op::Addi, 17, 0, 0, 93, 0),   // SYS_EXIT
            enc(Op::Ecall, 0, 0, 0, 0, 0),
        ];
        let image = ProgramImage::new(rom_base, prog);
        let cfg = MachineConfig {
            entry: rom_base,
            rom_base,
            ram_base,
            ram_size: 1 << (ram_addr_bits + 3),
            stack_top: ram_base + (1 << (ram_addr_bits + 3)),
            max_cycles: 512,
        };
        let rom = preprocess_rv64i(&image, &cfg, ram_addr_bits).unwrap();
        let init_ram = SparseInitialRam::from_pairs(vec![(8, 0x1111_2222)]);
        let mut hint = HintTape::new(vec![17, 25]);

        let mut rng = ZkRng::from_seed([0x42u8; 32]);
        let (zk_proof, _timings) =
            prove_segmented_with_hints_zk(&rom, &init_ram, &mut hint, 5, 16, &mut rng)
                .expect("ZK multi-segment prove failed");
        assert!(zk_proof.segments.len() >= 2, "expected multi-segment execution");
        assert_eq!(zk_proof.final_regs[7], 50);
        verify_segmented_zk(&rom, &init_ram, &zk_proof).expect("ZK multi-segment verify failed");

        // Tamper 1: flip salted boundary commitment digest
        let mut bad_salted = zk_proof.clone();
        bad_salted.segments[0].boundary_commitment.digest[0] ^= 1;
        assert!(verify_segmented_zk(&rom, &init_ram, &bad_salted).is_err());

        // Tamper 2: wrong initial RAM
        let bad_ram = SparseInitialRam::from_pairs(vec![(8, 0x1111_2223)]);
        assert!(verify_segmented_zk(&rom, &bad_ram, &zk_proof).is_err());

        // Tamper 3: flip mem_scrub table eval
        let mut bad_scrub = zk_proof.clone();
        bad_scrub.mem_scrub.init_ram_eval += Gf128::ONE;
        assert!(verify_segmented_zk(&rom, &init_ram, &bad_scrub).is_err());

        // Tamper 4: flip cross-segment register state consistently on both sides without changing proof
        let mut bad_link = zk_proof.clone();
        bad_link.segments[0].boundary.end_regs[7] ^= 1;
        bad_link.segments[1].boundary.start_regs[7] ^= 1;
        assert!(verify_segmented_zk(&rom, &init_ram, &bad_link).is_err());

        // Parameter validation check (`max_segments > u16::MAX` returns InvalidParams)
        let mut rng2 = ZkRng::from_seed([0x43u8; 32]);
        assert!(matches!(
            prove_segmented_zk(&rom, &init_ram, 6, (u16::MAX as usize) + 1, &mut rng2),
            Err(ContinuationError::InvalidParams(_))
        ));
    }
}
