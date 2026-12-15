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

use crate::field::{eq_table, ByteBitLut, Gf128};
use crate::magnetar::{
    finish_magnetar_open, prove_magnetar_before_open, push_onehot_claims, push_word_claim,
    verify_magnetar_before_open, MagnetarError, MagnetarProof, MagnetarTimings,
};
use crate::mosaic::{verify_mosaic, BitClaim, MosaicError};
use crate::rv64i::{
    execute_segment_in_place, PreprocessedRom, Rv64Error, NUM_VIRTUAL_REGS, REG_ADDR_BITS,
};
use crate::sparse_ram::{PagedRam, SparseInitialRam, SplitEqLookup};
use crate::sumcheck::{prove_product2, verify_sumcheck, SumcheckProof};
use crate::transcript::Transcript;
use crate::twist_shout::{
    prove_addr_virtualization, verify_addr_virtualization, AddrVirtProof, TwistShoutError,
};
use crate::virtual_spartan::VirtualSpartanBoundaries;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ContinuationError {
    #[error("execution error in segment {0}: {1}")]
    Exec(usize, Rv64Error),
    #[error("segment {0} boundary split inside a precompile DMA stub (adjust window_log_cycles)")]
    CrossSegmentPrecompileStub(usize),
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
    pub start_mpc: u16,
    pub final_mpc: u16,
    pub next_mpc: u16,
    #[serde(with = "serde_regs64")]
    pub start_regs: [u64; NUM_VIRTUAL_REGS],
    #[serde(with = "serde_regs64")]
    pub end_regs: [u64; NUM_VIRTUAL_REGS],
}

impl SegmentBoundary {
    pub fn digest(&self) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b"magnetar-seg-boundary-v1");
        h.update((self.seg_idx as u64).to_le_bytes());
        h.update((self.log_cycles as u64).to_le_bytes());
        h.update(self.start_mpc.to_le_bytes());
        h.update(self.final_mpc.to_le_bytes());
        h.update(self.next_mpc.to_le_bytes());
        for &r in &self.start_regs {
            h.update(r.to_le_bytes());
        }
        for &r in &self.end_regs {
            h.update(r.to_le_bytes());
        }
        h.finalize().into()
    }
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

/// Proof for one fixed execution window + its outbound register & RAM boundary links.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SegmentProof {
    pub boundary: SegmentBoundary,
    pub proof: MagnetarProof,
    /// Present iff `seg_idx + 1 < total_segments`.
    pub reg_end_link: Option<DeltaLinkProof>,
    /// `ram_delta_links[k]` links `seg_idx` -> `seg_idx + 1 + k` at target `(r_bit, r_k)`.
    pub ram_delta_links: Vec<DeltaLinkProof>,
}

/// Complete multi-segment Magnetar continuation proof!
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SegmentedProof {
    pub window_log_cycles: usize,
    pub segments: Vec<SegmentProof>,
    /// Final architectural registers `x0..x31` of the last halted segment.
    pub final_regs: [u64; 32],
}

#[inline]
fn regs_to_sparse(regs: &[u64; NUM_VIRTUAL_REGS]) -> SparseInitialRam {
    let entries = regs
        .iter()
        .enumerate()
        .filter(|&(_, &v)| v != 0)
        .map(|(i, &v)| (i as u32, v))
        .collect();
    SparseInitialRam { entries }
}

#[inline]
fn eval_reg_array_mle(regs: &[u64; NUM_VIRTUAL_REGS], r_bit: &[Gf128], r_k: &[Gf128]) -> Gf128 {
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
fn vs_boundaries_for(rom: &PreprocessedRom, b: &SegmentBoundary) -> VirtualSpartanBoundaries {
    let e_next = &rom.entries[b.next_mpc as usize];
    let meta = e_next.meta_word();
    VirtualSpartanBoundaries {
        init_mpc: b.start_mpc,
        final_mpc: b.final_mpc,
        next_after_end: Some(((meta & 0xffff) as u16, ((meta >> 48) & 0xffff) as u16)),
    }
}

fn prove_delta_link(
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

    transcript.absorb_gf128(b"cont-delta", delta_eval);
    let (sumcheck, r_j, wa_eval, inc_eval) = prove_product2(wa_arr, inc_arr, n, transcript);
    transcript.absorb_gf128(b"cont-delta-wa", wa_eval);
    transcript.absorb_gf128(b"cont-delta-inc", inc_eval);

    let (addr_virt_proof, oh_claims) = prove_addr_virtualization(
        digits,
        c_bits,
        r_k,
        &[&r_j],
        &[Gf128::ONE],
        wa_eval,
        transcript,
    );
    push_onehot_claims(mosaic_claims, base_comp, &oh_claims);
    push_word_claim(mosaic_claims, inc_comp_id, r_bit, &r_j, inc_eval);

    DeltaLinkProof {
        delta_eval,
        sumcheck,
        wa_eval,
        inc_eval,
        addr_virt_proof,
    }
}

fn verify_delta_link(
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
    transcript.absorb_gf128(b"cont-delta", proof.delta_eval);
    let (r_j, final_eval) = verify_sumcheck(&proof.sumcheck, proof.delta_eval, log_cycles, 2, transcript)
        .ok_or(ContinuationError::Verify("delta link sumcheck failed"))?;
    if final_eval != proof.wa_eval * proof.inc_eval {
        return Err(ContinuationError::Verify("delta link product check failed"));
    }
    transcript.absorb_gf128(b"cont-delta-wa", proof.wa_eval);
    transcript.absorb_gf128(b"cont-delta-inc", proof.inc_eval);

    let oh_claims = verify_addr_virtualization(
        d,
        c_bits,
        r_k,
        &[&r_j],
        &[Gf128::ONE],
        proof.wa_eval,
        &proof.addr_virt_proof,
        transcript,
    )?;
    push_onehot_claims(mosaic_claims, base_comp, &oh_claims);
    push_word_claim(mosaic_claims, inc_comp_id, r_bit, &r_j, proof.inc_eval);

    Ok(proof.delta_eval)
}

/// Execute `rom` across fixed windows of `2^window_log_cycles` virtual cycles, commit &
/// prove all segments in parallel, and emit chained continuation proofs!
pub fn prove_segmented(
    rom: &PreprocessedRom,
    initial_ram: &SparseInitialRam,
    window_log_cycles: usize,
    max_segments: usize,
) -> Result<(SegmentedProof, Vec<MagnetarTimings>), ContinuationError> {
    assert!(window_log_cycles >= 4 && max_segments >= 1);
    let window_cycles = 1usize << window_log_cycles;
    let public_ram_digest = initial_ram.digest(rom.ram_addr_bits);

    // 1. Sequential trace generation & window partitioning (10-100x faster than proving!)
    let mut ram = PagedRam::from_initial(initial_ram);
    let mut cur_mpc = rom.entry_mpc;
    let mut cur_regs = [0u64; NUM_VIRTUAL_REGS];

    let mut seg_traces = Vec::new();
    let mut seg_boundaries = Vec::new();
    let mut seg_start_regs_sparse = Vec::new();

    for seg_idx in 0..max_segments {
        let ram_snap = ram.to_sparse_initial_ram();
        let start_regs_sparse = regs_to_sparse(&cur_regs);
        let exec = execute_segment_in_place(
            rom,
            &mut ram,
            ram_snap,
            cur_mpc,
            cur_regs,
            window_cycles,
            false,
        )
        .map_err(|e| ContinuationError::Exec(seg_idx, e))?;

        let final_mpc = exec.trace.mpc[window_cycles - 1];
        if !exec.halted && rom.is_in_precompile_stub(exec.next_mpc) {
            return Err(ContinuationError::CrossSegmentPrecompileStub(seg_idx));
        }
        let boundary = SegmentBoundary {
            seg_idx,
            log_cycles: window_log_cycles,
            start_mpc: cur_mpc,
            final_mpc,
            next_mpc: exec.next_mpc,
            start_regs: cur_regs,
            end_regs: exec.end_regs,
        };
        cur_mpc = exec.next_mpc;
        cur_regs = exec.end_regs;
        let halted = exec.halted;
        seg_traces.push(exec.trace);
        seg_boundaries.push(boundary);
        seg_start_regs_sparse.push(start_regs_sparse);

        if halted {
            break;
        }
        if seg_idx + 1 == max_segments {
            return Err(ContinuationError::SegmentLimit(max_segments));
        }
    }
    drop(ram);

    let s_count = seg_traces.len();
    let r1cs = crate::rv64i::build_dual_cpu_r1cs(rom.rom_base, rom.ram_base);

    // 2. Parallel pass: Commit P_G & prove Steps 2..6 for ALL `S` segments!
    let prepared_res: Vec<Result<_, MagnetarError>> = seg_traces
        .into_par_iter()
        .zip(seg_boundaries.par_iter())
        .zip(seg_start_regs_sparse.par_iter())
        .map(|((trace, b), s_regs)| {
            let bounds = vs_boundaries_for(rom, b);
            let ctx = b.digest();
            prove_magnetar_before_open(
                rom,
                trace,
                bounds,
                s_regs,
                &public_ram_digest,
                Some(&ctx),
                true,
                Some(&r1cs),
            )
        })
        .collect();
    let mut prepared = Vec::with_capacity(s_count);
    for r in prepared_res {
        prepared.push(r?);
    }

    // Collect every segment's `(ram_r_bit, ram_r_k)` target point for chained RAM deltas!
    let target_ram_pts: Vec<(Vec<Gf128>, Vec<Gf128>)> = prepared
        .iter()
        .map(|p| (p.ram_r_bit.clone(), p.ram_r_k.clone()))
        .collect();

    // 3. Parallel pass: Emit `RegEndLink` + `RamDeltaLink`s + single `MosaicPCS` open per segment!
    let finalized: Vec<Result<(SegmentProof, MagnetarTimings), MagnetarError>> = prepared
        .into_par_iter()
        .zip(seg_boundaries.into_par_iter())
        .enumerate()
        .map(|(u, (mut prep, boundary))| {
            let reg_end_link = if u + 1 < s_count {
                let r_end_bit = prep.transcript.challenge_vec(6);
                let r_end_k = prep.transcript.challenge_vec(REG_ADDR_BITS);
                let wa_refs: Vec<&[u8]> = prep.reg_wa_digits.iter().map(|v| v.as_slice()).collect();
                let link = prove_delta_link(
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
                    link.delta_eval,
                    eval_reg_array_mle(&boundary.start_regs, &r_end_bit, &r_end_k)
                        + eval_reg_array_mle(&boundary.end_regs, &r_end_bit, &r_end_k)
                );
                Some(link)
            } else {
                None
            };

            let ram_drefs: Vec<&[u8]> = prep.ram_digits.iter().map(|v| v.as_slice()).collect();
            let mut ram_delta_links = Vec::with_capacity(s_count.saturating_sub(u + 1));
            for s in (u + 1)..s_count {
                let (ref r_bit_s, ref r_k_s) = target_ram_pts[s];
                let link = prove_delta_link(
                    &ram_drefs,
                    4,
                    16,
                    &prep.ram_inc,
                    9,
                    r_bit_s,
                    r_k_s,
                    &mut prep.mosaic_claims,
                    &mut prep.transcript,
                );
                ram_delta_links.push(link);
            }

            // Free temporary continuation slices BEFORE Ligerito open!
            prep.reg_wa_digits.clear();
            prep.reg_wa_digits.shrink_to_fit();
            prep.ram_digits.clear();
            prep.ram_digits.shrink_to_fit();
            prep.reg_inc.clear();
            prep.reg_inc.shrink_to_fit();
            prep.ram_inc.clear();
            prep.ram_inc.shrink_to_fit();

            let (proof, timings) = finish_magnetar_open(prep)?;
            Ok((
                SegmentProof {
                    boundary,
                    proof,
                    reg_end_link,
                    ram_delta_links,
                },
                timings,
            ))
        })
        .collect();

    let mut segments = Vec::with_capacity(s_count);
    let mut timings = Vec::with_capacity(s_count);
    for item in finalized {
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
            final_regs,
        },
        timings,
    ))
}

/// Statement-only verifier for a multi-segment [`SegmentedProof`].
///
/// Inspects ONLY the public `PreprocessedRom`, public `initial_ram`, and `SegmentedProof`.
pub fn verify_segmented(
    rom: &PreprocessedRom,
    initial_ram: &SparseInitialRam,
    proof: &SegmentedProof,
) -> Result<(), ContinuationError> {
    rom.validate()
        .map_err(|e| ContinuationError::Magnetar(MagnetarError::InvalidParams(e)))?;
    initial_ram
        .validate(rom.ram_addr_bits)
        .map_err(|e| ContinuationError::Magnetar(MagnetarError::InvalidParams(e)))?;

    let s_count = proof.segments.len();
    if s_count == 0 {
        return Err(ContinuationError::Verify("empty segmented proof"));
    }

    // 1. Validate contiguous control-flow & register boundaries across all segments
    for (s, seg) in proof.segments.iter().enumerate() {
        let b = &seg.boundary;
        if b.seg_idx != s || b.log_cycles != proof.window_log_cycles || seg.proof.log_cycles != b.log_cycles {
            return Err(ContinuationError::Verify("segment index or log_cycles mismatch"));
        }
        if b.start_regs[0] != 0 || b.end_regs[0] != 0 {
            return Err(ContinuationError::Verify("register x0 must remain zero across boundaries"));
        }
        if (b.start_mpc as usize) >= rom.entries.len()
            || (b.final_mpc as usize) >= rom.entries.len()
            || (b.next_mpc as usize) >= rom.entries.len()
        {
            return Err(ContinuationError::Verify("boundary micro-PC out of ROM range"));
        }
        if s == 0 {
            if b.start_mpc != rom.entry_mpc {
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
            if seg.reg_end_link.is_none() {
                return Err(ContinuationError::Verify("missing reg_end_link"));
            }
        } else {
            if b.final_mpc != rom.halt_mpc || b.next_mpc != rom.halt_mpc {
                return Err(ContinuationError::Verify("final segment did not halt at halt_mpc"));
            }
            if seg.reg_end_link.is_some() {
                return Err(ContinuationError::Verify("unexpected reg_end_link on final segment"));
            }
            let mut expected_final_32 = [0u64; 32];
            expected_final_32.copy_from_slice(&b.end_regs[..32]);
            if proof.final_regs != expected_final_32 {
                return Err(ContinuationError::Verify("final_regs mismatch with last segment end_regs"));
            }
        }
        if seg.ram_delta_links.len() != s_count - 1 - s {
            return Err(ContinuationError::Verify("ram_delta_links length mismatch"));
        }
    }

    let public_ram_digest = initial_ram.digest(rom.ram_addr_bits);
    let r1cs = crate::rv64i::build_dual_cpu_r1cs(rom.rom_base, rom.ram_base);
    let ram_d = rom.ram_addr_bits / 4;

    // 2. Verify Steps 2..6 of each segment `s`, resolving `M_s(r_bit, r_k) = M_0^pub + sum_{u < s} Delta_u`
    let mut prepared = Vec::with_capacity(s_count);
    for (s, seg) in proof.segments.iter().enumerate() {
        let b = &seg.boundary;
        let bounds = vs_boundaries_for(rom, b);
        let ctx = b.digest();
        let start_regs_sparse = regs_to_sparse(&b.start_regs);

        let mut resolver = |r_bit: &[Gf128], r_k: &[Gf128]| -> Result<Gf128, TwistShoutError> {
            let mut m = if initial_ram.is_empty() {
                Gf128::ZERO
            } else {
                let eq_bit = eq_table(r_bit);
                let lut = ByteBitLut::from_weights(&eq_bit);
                initial_ram.eval_mle(&lut, r_k)
            };
            for u in 0..s {
                m += proof.segments[u].ram_delta_links[s - u - 1].delta_eval;
            }
            Ok(m)
        };

        let prep = verify_magnetar_before_open(
            rom,
            &public_ram_digest,
            if s == 0 { Some(initial_ram) } else { None },
            if s > 0 { Some(&mut resolver) } else { None },
            &start_regs_sparse,
            bounds,
            Some(&ctx),
            &seg.proof,
            Some(&r1cs),
        )?;
        prepared.push(prep);
    }

    // 3. Verify `RegEndLink` + all outbound `RamDeltaLink`s, then verify each segment's single `MosaicPCS` opening!
    let target_ram_pts: Vec<(Vec<Gf128>, Vec<Gf128>)> = prepared
        .iter()
        .map(|p| (p.ram_r_bit.clone(), p.ram_r_k.clone()))
        .collect();

    for (u, (mut prep, seg)) in prepared.into_iter().zip(proof.segments.iter()).enumerate() {
        let b = &seg.boundary;
        if u + 1 < s_count {
            let r_end_bit = prep.transcript.challenge_vec(6);
            let r_end_k = prep.transcript.challenge_vec(REG_ADDR_BITS);
            let link = seg.reg_end_link.as_ref().unwrap();
            let got = verify_delta_link(
                2,
                3,
                14,
                8,
                b.log_cycles,
                &r_end_bit,
                &r_end_k,
                link,
                &mut prep.mosaic_claims,
                &mut prep.transcript,
            )?;
            let expected = eval_reg_array_mle(&b.start_regs, &r_end_bit, &r_end_k)
                + eval_reg_array_mle(&b.end_regs, &r_end_bit, &r_end_k);
            if got != expected {
                return Err(ContinuationError::Verify("reg_end_link boundary mismatch"));
            }
        }
        for s in (u + 1)..s_count {
            let (ref r_bit_s, ref r_k_s) = target_ram_pts[s];
            let link = &seg.ram_delta_links[s - u - 1];
            verify_delta_link(
                ram_d,
                4,
                16,
                9,
                b.log_cycles,
                r_bit_s,
                r_k_s,
                link,
                &mut prep.mosaic_claims,
                &mut prep.transcript,
            )?;
        }

        verify_mosaic(
            &prep.layout,
            &seg.proof.commitment,
            &prep.mosaic_claims,
            &seg.proof.mosaic_proof,
            &mut prep.transcript,
        )?;
    }

    Ok(())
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

        // Adversarial 2: tampering chained RAM delta value MUST fail!
        let mut bad_ram = seg_proof.clone();
        bad_ram.segments[0].ram_delta_links[0].delta_eval += Gf128::ONE;
        assert!(verify_segmented(&rom, &init_ram, &bad_ram).is_err());

        // Adversarial 3: tampering control-flow `next_mpc`/`start_mpc` MUST fail!
        let mut bad_pc = seg_proof.clone();
        bad_pc.segments[0].boundary.next_mpc ^= 1;
        bad_pc.segments[1].boundary.start_mpc ^= 1;
        assert!(verify_segmented(&rom, &init_ram, &bad_pc).is_err());

        // Adversarial 4: tampering `seg_idx` in boundary MUST fail!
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

        // Also check that splitting inside a precompile DMA stub is cleanly rejected (never silently misproved).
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
        match prove_segmented(&stub_rom, &init_ram, 4, 8) {
            Err(ContinuationError::CrossSegmentPrecompileStub(_)) => {}
            other => panic!("expected CrossSegmentPrecompileStub, got {:?}", other.err()),
        }
    }
}
