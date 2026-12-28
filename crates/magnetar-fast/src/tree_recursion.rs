//! Full Self-Referential 2-to-1 Tree Recursion & IVC Orchestrator over the
//! bare-metal `riscv64imac-unknown-none-elf` Magnetar verifier ELF (Phase 7C).

use crate::ccs::{CcsPluginRegistry, DualCcsSpec};
use crate::continuation::{
    derive_mem_cont_challenges_tree, eval_reg_array_mle, fold_continuation_cm_tree,
    hash_mem_cont_challenges, leaf_continuation_cm, node_continuation_cm, prove_delta_link,
    prove_delta_link_inner, verify_delta_link, verify_delta_link_inner, ContinuationError,
    DeltaLinkProof, SegmentProof, SegmentZkProof, SegmentedProof, SegmentedZkProof,
};
use crate::elf::{load_elf64_riscv, ElfError};
use crate::field::{eq_table, ByteBitLut, Gf128};
use crate::guest_wire::{
    encode_finalize_cont_hint, encode_finalize_cont_zk_hint, encode_merge_cont_hint,
    encode_merge_cont_zk_hint, encode_merge_two_hint, encode_merge_two_zk_hint,
    encode_step_ivc_committed_rom_hint, encode_step_ivc_hint,
    encode_step_ivc_zk_committed_rom_hint, encode_step_ivc_zk_hint,
    encode_wrap_cont_seg_committed_rom_hint, encode_wrap_cont_seg_hint,
    encode_wrap_cont_seg_zk_committed_rom_hint, encode_wrap_cont_seg_zk_hint,
    encode_wrap_leaf_committed_rom_hint, encode_wrap_leaf_hint,
    encode_wrap_leaf_zk_committed_rom_hint, encode_wrap_leaf_zk_hint,
};
use crate::magnetar::{
    commit_magnetar_segment, commit_magnetar_segment_zk, committed_rom_digest,
    finish_magnetar_open, finish_magnetar_open_zk, prove_magnetar_committed_with_rom_commitment,
    prove_magnetar_committed_zk_with_rom_commitment, rom_digest, verify_magnetar_before_open,
    verify_magnetar_before_open_committed_rom_with_ccs, verify_magnetar_zk_before_open,
    verify_magnetar_zk_before_open_committed_rom_with_ccs, CommittedRom, CommittedRomHeader,
    MagnetarError, MagnetarProof, MagnetarTimings, MagnetarZkProof,
};
use crate::mem_cont::{MemContChallenges, MemScrubProof, MemScrubZkProof};
use crate::mosaic::{verify_mosaic, verify_mosaic_zk_with_ctx};
use crate::rng::ZkRng;
use crate::rv64i::{
    build_dual_cpu_r1cs, execute_to_halt_auto_pad, execute_to_halt_auto_pad_with_ccs,
    DualCpuR1cs, HintTape, PreprocessedRom, Rv64Error, SegmentExecution, NUM_VIRTUAL_REGS,
    REG_ADDR_BITS, REG_PUB_IO_0,
};
use crate::sparse_ram::SparseInitialRam;
use crate::virtual_spartan::VirtualSpartanBoundaries;
use crate::zk_sumcheck::ZkLinear;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum RecursionError {
    #[error("ELF loading failed: {0}")]
    Elf(#[from] ElfError),
    #[error("guest execution failed: {0}")]
    Exec(#[from] Rv64Error),
    #[error("Magnetar proof/verify error: {0}")]
    Magnetar(#[from] MagnetarError),
    #[error("continuation boundary link error: {0}")]
    Continuation(#[from] ContinuationError),
    #[error("recursive verification failed: {0}")]
    Verify(&'static str),
}

/// Deterministic SHA-256 commitment over all 64 final virtual registers `x0..x63`.
pub fn hash_end_regs(end_regs: &[u64; NUM_VIRTUAL_REGS]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"magnetar-end-regs-v1");
    for &r in end_regs {
        h.update(r.to_le_bytes());
    }
    h.finalize().into()
}

/// A Magnetar proof whose final virtual register file `x0..x63` (including
/// `SYS_COMMIT` public output digest `x36..x39`) is cryptographically bound to
/// `proof.commitment` via a `RegEndLink` `DeltaLinkProof` over `(comp 14, 15, 8)`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CommittedProof {
    pub proof: MagnetarProof,
    #[serde(with = "serde_regs64_rec")]
    pub end_regs: [u64; NUM_VIRTUAL_REGS],
    pub reg_end_link: DeltaLinkProof,
}

mod serde_regs64_rec {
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
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = [u64; NUM_VIRTUAL_REGS];
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                write!(f, "{NUM_VIRTUAL_REGS} u64 registers")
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
        deserializer.deserialize_seq(V)
    }
}

/// Deterministic SHA-256 commitment over ONLY the 4 `SYS_COMMIT` words `x36..x39`.
pub fn hash_pub_out_words(pub_out_words: &[u64; 4]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"magnetar-pub-out-v1");
    for &r in pub_out_words {
        h.update(r.to_le_bytes());
    }
    h.finalize().into()
}

/// Evaluate the MLE of the 4 `SYS_COMMIT` words `x36..x39` at `(r_bit, r_pub)`.
#[inline]
pub fn eval_pub_out_mle(pub_out_words: &[u64; 4], r_bit: &[Gf128], r_pub: &[Gf128]) -> Gf128 {
    let eq_bit = eq_table(r_bit);
    let lut = ByteBitLut::from_weights(&eq_bit);
    let eq_pub = eq_table(r_pub);
    let mut acc = Gf128::ZERO;
    for (i, &w) in pub_out_words.iter().enumerate() {
        if w != 0 {
            acc += eq_pub[i] * lut.eval_u64(w);
        }
    }
    acc
}

/// Zero-Knowledge Magnetar proof binding ONLY `pub_out_words` (`x36..x39` from `SYS_COMMIT`)
/// via a restricted-subcube `DeltaLinkProof` while keeping all other final registers hidden.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CommittedZkProof {
    pub proof: MagnetarZkProof,
    pub pub_out_words: [u64; 4],
    pub reg_end_link: DeltaLinkProof,
}

impl CommittedZkProof {
    pub fn public_io_digest(&self) -> [u8; 32] {
        let mut out = [0u8; 32];
        for (i, &w) in self.pub_out_words.iter().enumerate() {
            out[i * 8..(i + 1) * 8].copy_from_slice(&w.to_le_bytes());
        }
        out
    }
}

/// Prove a single-segment ZK execution binding ONLY `pub_out_words` (`x36..x39`).
pub fn prove_committed_magnetar_zk(
    rom: &PreprocessedRom,
    seg_exec: SegmentExecution,
    r1cs: Option<&DualCpuR1cs>,
    rng: &mut ZkRng,
) -> Result<(CommittedZkProof, MagnetarTimings), MagnetarError> {
    prove_committed_magnetar_zk_with_rom_commitment(rom, None, seg_exec, r1cs, rng)
}

/// Execute a guest program to `SYS_HALT` within `max_cycles` (auto-padded to the minimal
/// power-of-two cycle count) and produce a single-segment 120-bit Zero-Knowledge proof
/// ([`CommittedZkProof`]) cryptographically binding ONLY the 32-byte `SYS_COMMIT` public output
/// digest (`x36..x39`) without multi-segment `mem_cont` / `mem_scrub` overhead.
pub fn prove_single_segment_with_hints_zk(
    rom: &PreprocessedRom,
    initial_ram: &SparseInitialRam,
    hints: &mut HintTape,
    max_cycles: usize,
    r1cs: Option<&DualCpuR1cs>,
    rng: &mut ZkRng,
) -> Result<(CommittedZkProof, MagnetarTimings), RecursionError> {
    let seg_exec = execute_to_halt_auto_pad(rom, initial_ram, hints, max_cycles)?;
    let res = prove_committed_magnetar_zk(rom, seg_exec, r1cs, rng)?;
    Ok(res)
}

/// Same as [`prove_single_segment_with_hints_zk`], enabling registered custom CCS plugins.
pub fn prove_single_segment_with_hints_zk_with_ccs(
    rom: &PreprocessedRom,
    initial_ram: &SparseInitialRam,
    hints: &mut HintTape,
    max_cycles: usize,
    ccs_registry: Option<&CcsPluginRegistry>,
    r1cs: Option<&DualCpuR1cs>,
    rng: &mut ZkRng,
) -> Result<(CommittedZkProof, MagnetarTimings), RecursionError> {
    let seg_exec =
        execute_to_halt_auto_pad_with_ccs(rom, initial_ram, hints, max_cycles, ccs_registry)?;
    let res = prove_committed_magnetar_zk(rom, seg_exec, r1cs, rng)?;
    Ok(res)
}

/// Verify a single-segment 120-bit Zero-Knowledge [`CommittedZkProof`] and check that its
/// cryptographically bound `SYS_COMMIT` `public_io_digest` (`x36..x39`) equals
/// `expected_public_io_digest`.
pub fn verify_single_segment_zk(
    rom: &PreprocessedRom,
    initial_ram: &SparseInitialRam,
    expected_public_io_digest: &[u8; 32],
    committed: &CommittedZkProof,
    r1cs: Option<&DualCpuR1cs>,
) -> Result<(), RecursionError> {
    if committed.public_io_digest() != *expected_public_io_digest {
        return Err(RecursionError::Verify(
            "public_io_digest mismatch with expected public output",
        ));
    }
    verify_committed_magnetar_zk(rom, initial_ram, committed, r1cs)
}

/// Prove a single-segment ZK execution binding ONLY `pub_out_words` (`x36..x39`),
/// optionally using a pre-committed ROM.
pub fn prove_committed_magnetar_zk_with_rom_commitment(
    rom: &PreprocessedRom,
    committed_rom: Option<&CommittedRom>,
    seg_exec: SegmentExecution,
    r1cs: Option<&DualCpuR1cs>,
    rng: &mut ZkRng,
) -> Result<(CommittedZkProof, MagnetarTimings), MagnetarError> {
    let bounds = VirtualSpartanBoundaries {
        init_mpc: rom.entry_mpc,
        final_mpc: rom.halt_mpc,
        next_after_end: None,
        active_pad: None,
    };
    let empty_regs = SparseInitialRam::new();
    let ram_digest = seg_exec.trace.initial_ram.digest(rom.ram_addr_bits);
    let pub_out_words: [u64; 4] = seg_exec.end_regs
        [REG_PUB_IO_0 as usize..REG_PUB_IO_0 as usize + 4]
        .try_into()
        .unwrap();
    let pub_out_hash = hash_pub_out_words(&pub_out_words);

    let committed = commit_magnetar_segment_zk(rom, seg_exec.trace, None, rng)?;
    let mut prep = prove_magnetar_committed_zk_with_rom_commitment(
        rom,
        committed_rom,
        committed,
        bounds,
        &empty_regs,
        &ram_digest,
        Some(&pub_out_hash),
        None,
        true,
        r1cs,
        rng,
    )?;

    let r_end_bit = prep.transcript.challenge_vec(6);
    let r_pub = prep.transcript.challenge_vec(2);
    let r_end_k = [
        r_pub[0],
        r_pub[1],
        Gf128::ONE,
        Gf128::ZERO,
        Gf128::ZERO,
        Gf128::ONE,
    ];
    let expected_pub = eval_pub_out_mle(&pub_out_words, &r_end_bit, &r_pub);
    let expected_lin = ZkLinear::public(expected_pub);

    let reg_wa_refs: Vec<&[u8]> = prep.reg_wa_digits.iter().map(|v| v.as_slice()).collect();
    let (reg_end_link, _) = prove_delta_link_inner(
        &reg_wa_refs,
        3,
        14,
        &prep.reg_inc,
        8,
        &r_end_bit,
        &r_end_k,
        Some(&expected_lin),
        Some(&mut prep.zk),
        &mut Vec::new(),
        Some(&mut prep.mosaic_claims),
        &mut prep.transcript,
    );

    let (proof, timings) = finish_magnetar_open_zk(prep)?;
    Ok((
        CommittedZkProof {
            proof,
            pub_out_words,
            reg_end_link,
        },
        timings,
    ))
}

/// Verify a [`CommittedZkProof`] including its bound `pub_out_words` (`x36..x39`).
pub fn verify_committed_magnetar_zk(
    rom: &PreprocessedRom,
    initial_ram: &SparseInitialRam,
    committed: &CommittedZkProof,
    r1cs: Option<&DualCpuR1cs>,
) -> Result<(), RecursionError> {
    rom.validate().map_err(MagnetarError::InvalidParams)?;
    initial_ram
        .validate(rom.ram_addr_bits)
        .map_err(MagnetarError::InvalidParams)?;
    let init_ram_digest = initial_ram.digest(rom.ram_addr_bits);
    let empty_regs = SparseInitialRam::new();
    let bounds = VirtualSpartanBoundaries {
        init_mpc: rom.entry_mpc,
        final_mpc: rom.halt_mpc,
        next_after_end: None,
        active_pad: None,
    };
    let pub_out_hash = hash_pub_out_words(&committed.pub_out_words);
    let mut prep = verify_magnetar_zk_before_open(
        rom,
        &init_ram_digest,
        Some(initial_ram),
        None,
        &empty_regs,
        bounds,
        Some(&pub_out_hash),
        None,
        &committed.proof,
        r1cs,
    )?;

    let r_end_bit = prep.transcript.challenge_vec(6);
    let r_pub = prep.transcript.challenge_vec(2);
    let r_end_k = [
        r_pub[0],
        r_pub[1],
        Gf128::ONE,
        Gf128::ZERO,
        Gf128::ZERO,
        Gf128::ONE,
    ];
    let expected = eval_pub_out_mle(&committed.pub_out_words, &r_end_bit, &r_pub);
    let expected_lin = ZkLinear::public(expected);
    let (got, _) = verify_delta_link_inner(
        2,
        3,
        14,
        8,
        committed.proof.log_cycles,
        &r_end_bit,
        &r_end_k,
        Some(&expected_lin),
        &committed.reg_end_link,
        Some(&mut prep.zk),
        &mut Vec::new(),
        Some(&mut prep.mosaic_claims),
        &mut prep.transcript,
    )?;
    if got != expected {
        return Err(RecursionError::Verify(
            "committed zk reg_end_link boundary mismatch",
        ));
    }

    verify_mosaic_zk_with_ctx(
        &prep.layout,
        &committed.proof.commitment,
        &prep.mosaic_claims,
        &committed.proof.mosaic_zk_proof,
        &mut prep.zk,
        &mut prep.transcript,
    )
    .map_err(MagnetarError::from)?;
    prep.zk
        .finish(&committed.proof.zk_aux_proof, &mut prep.transcript)
        .map_err(MagnetarError::InvalidParams)?;
    Ok(())
}

/// Verify a [`CommittedZkProof`] against a succinct [`CommittedRomHeader`].
pub fn verify_committed_magnetar_zk_with_rom_header(
    rom_hdr: &CommittedRomHeader,
    initial_ram: &SparseInitialRam,
    committed: &CommittedZkProof,
    r1cs: Option<&DualCpuR1cs>,
) -> Result<(), RecursionError> {
    verify_committed_magnetar_zk_with_rom_header_and_ccs(
        rom_hdr,
        &[],
        initial_ram,
        committed,
        r1cs,
    )
}

/// Verify a [`CommittedZkProof`] against a succinct [`CommittedRomHeader`] and custom CCS specs.
pub fn verify_committed_magnetar_zk_with_rom_header_and_ccs(
    rom_hdr: &CommittedRomHeader,
    ccs_specs: &[DualCcsSpec],
    initial_ram: &SparseInitialRam,
    committed: &CommittedZkProof,
    r1cs: Option<&DualCpuR1cs>,
) -> Result<(), RecursionError> {
    rom_hdr.validate().map_err(MagnetarError::InvalidParams)?;
    initial_ram
        .validate(rom_hdr.ram_addr_bits)
        .map_err(MagnetarError::InvalidParams)?;
    let init_ram_digest = initial_ram.digest(rom_hdr.ram_addr_bits);
    let empty_regs = SparseInitialRam::new();
    let bounds = VirtualSpartanBoundaries {
        init_mpc: rom_hdr.entry_mpc,
        final_mpc: rom_hdr.halt_mpc,
        next_after_end: None,
        active_pad: None,
    };
    let pub_out_hash = hash_pub_out_words(&committed.pub_out_words);
    let mut prep = verify_magnetar_zk_before_open_committed_rom_with_ccs(
        rom_hdr,
        ccs_specs,
        &init_ram_digest,
        Some(initial_ram),
        None,
        &empty_regs,
        bounds,
        Some(&pub_out_hash),
        None,
        &committed.proof,
        r1cs,
    )?;

    let r_end_bit = prep.transcript.challenge_vec(6);
    let r_pub = prep.transcript.challenge_vec(2);
    let r_end_k = [
        r_pub[0],
        r_pub[1],
        Gf128::ONE,
        Gf128::ZERO,
        Gf128::ZERO,
        Gf128::ONE,
    ];
    let expected = eval_pub_out_mle(&committed.pub_out_words, &r_end_bit, &r_pub);
    let expected_lin = ZkLinear::public(expected);
    let (got, _) = verify_delta_link_inner(
        2,
        3,
        14,
        8,
        committed.proof.log_cycles,
        &r_end_bit,
        &r_end_k,
        Some(&expected_lin),
        &committed.reg_end_link,
        Some(&mut prep.zk),
        &mut Vec::new(),
        Some(&mut prep.mosaic_claims),
        &mut prep.transcript,
    )?;
    if got != expected {
        return Err(RecursionError::Verify(
            "committed zk reg_end_link boundary mismatch",
        ));
    }

    verify_mosaic_zk_with_ctx(
        &prep.layout,
        &committed.proof.commitment,
        &prep.mosaic_claims,
        &committed.proof.mosaic_zk_proof,
        &mut prep.zk,
        &mut prep.transcript,
    )
    .map_err(MagnetarError::from)?;
    prep.zk
        .finish(&committed.proof.zk_aux_proof, &mut prep.transcript)
        .map_err(MagnetarError::InvalidParams)?;
    Ok(())
}

impl CommittedProof {
    pub fn public_io_digest(&self) -> [u8; 32] {
        let mut out = [0u8; 32];
        for i in 0..4 {
            out[i * 8..(i + 1) * 8]
                .copy_from_slice(&self.end_regs[REG_PUB_IO_0 as usize + i].to_le_bytes());
        }
        out
    }
}

/// Prove a single-segment execution while cryptographically binding `end_regs[0..64]`
/// (`SYS_COMMIT` outputs in `x36..x39`) to MosaicPCS.
pub fn prove_committed_magnetar(
    rom: &PreprocessedRom,
    seg_exec: SegmentExecution,
    r1cs: Option<&DualCpuR1cs>,
) -> Result<(CommittedProof, MagnetarTimings), MagnetarError> {
    prove_committed_magnetar_with_rom_commitment(rom, None, seg_exec, r1cs)
}

/// Prove a single-segment execution while cryptographically binding `end_regs[0..64]`
/// (`SYS_COMMIT` outputs in `x36..x39`) to MosaicPCS, optionally using a pre-committed ROM.
pub fn prove_committed_magnetar_with_rom_commitment(
    rom: &PreprocessedRom,
    committed_rom: Option<&CommittedRom>,
    seg_exec: SegmentExecution,
    r1cs: Option<&DualCpuR1cs>,
) -> Result<(CommittedProof, MagnetarTimings), MagnetarError> {
    let bounds = VirtualSpartanBoundaries {
        init_mpc: rom.entry_mpc,
        final_mpc: rom.halt_mpc,
        next_after_end: None,
        active_pad: None,
    };
    let empty_regs = SparseInitialRam::new();
    let ram_digest = seg_exec.trace.initial_ram.digest(rom.ram_addr_bits);
    let end_regs = seg_exec.end_regs;
    let end_regs_hash = hash_end_regs(&end_regs);

    let committed = commit_magnetar_segment(rom, seg_exec.trace, None)?;
    let mut prep = prove_magnetar_committed_with_rom_commitment(
        rom,
        committed_rom,
        committed,
        bounds,
        &empty_regs,
        &ram_digest,
        Some(&end_regs_hash),
        None,
        true,
        r1cs,
    )?;

    let r_end_bit = prep.transcript.challenge_vec(6);
    let r_end_k = prep.transcript.challenge_vec(REG_ADDR_BITS);
    let reg_wa_refs: Vec<&[u8]> = prep.reg_wa_digits.iter().map(|v| v.as_slice()).collect();
    let reg_end_link = prove_delta_link(
        &reg_wa_refs,
        3,
        14,
        &prep.reg_inc,
        8,
        &r_end_bit,
        &r_end_k,
        &mut prep.mosaic_claims,
        &mut prep.transcript,
    );

    let (proof, timings) = finish_magnetar_open(prep)?;
    Ok((
        CommittedProof {
            proof,
            end_regs,
            reg_end_link,
        },
        timings,
    ))
}

/// Verify a [`CommittedProof`] including its bound `end_regs[0..64]` / `public_io_digest`.
pub fn verify_committed_magnetar(
    rom: &PreprocessedRom,
    initial_ram: &SparseInitialRam,
    committed: &CommittedProof,
    r1cs: Option<&DualCpuR1cs>,
) -> Result<(), RecursionError> {
    if committed.end_regs[0] != 0 {
        return Err(RecursionError::Verify("x0 must be zero"));
    }
    rom.validate().map_err(MagnetarError::InvalidParams)?;
    initial_ram
        .validate(rom.ram_addr_bits)
        .map_err(MagnetarError::InvalidParams)?;
    let init_ram_digest = initial_ram.digest(rom.ram_addr_bits);
    let empty_regs = SparseInitialRam::new();
    let bounds = VirtualSpartanBoundaries {
        init_mpc: rom.entry_mpc,
        final_mpc: rom.halt_mpc,
        next_after_end: None,
        active_pad: None,
    };
    let end_regs_hash = hash_end_regs(&committed.end_regs);
    let mut prep = verify_magnetar_before_open(
        rom,
        &init_ram_digest,
        Some(initial_ram),
        None,
        &empty_regs,
        bounds,
        Some(&end_regs_hash),
        None,
        &committed.proof,
        r1cs,
    )?;

    let r_end_bit = prep.transcript.challenge_vec(6);
    let r_end_k = prep.transcript.challenge_vec(REG_ADDR_BITS);
    let got = verify_delta_link(
        2,
        3,
        14,
        8,
        committed.proof.log_cycles,
        &r_end_bit,
        &r_end_k,
        &committed.reg_end_link,
        &mut prep.mosaic_claims,
        &mut prep.transcript,
    )?;
    let expected = eval_reg_array_mle(&committed.end_regs, &r_end_bit, &r_end_k);
    if got != expected {
        return Err(RecursionError::Verify(
            "committed reg_end_link boundary mismatch",
        ));
    }

    verify_mosaic(
        &prep.layout,
        &committed.proof.commitment,
        &prep.mosaic_claims,
        &committed.proof.mosaic_proof,
        &mut prep.transcript,
    )
    .map_err(MagnetarError::from)?;
    Ok(())
}

/// Verify a [`CommittedProof`] against a succinct [`CommittedRomHeader`].
pub fn verify_committed_magnetar_with_rom_header(
    rom_hdr: &CommittedRomHeader,
    initial_ram: &SparseInitialRam,
    committed: &CommittedProof,
    r1cs: Option<&DualCpuR1cs>,
) -> Result<(), RecursionError> {
    verify_committed_magnetar_with_rom_header_and_ccs(
        rom_hdr,
        &[],
        initial_ram,
        committed,
        r1cs,
    )
}

/// Verify a [`CommittedProof`] against a succinct [`CommittedRomHeader`] and custom CCS specs.
pub fn verify_committed_magnetar_with_rom_header_and_ccs(
    rom_hdr: &CommittedRomHeader,
    ccs_specs: &[DualCcsSpec],
    initial_ram: &SparseInitialRam,
    committed: &CommittedProof,
    r1cs: Option<&DualCpuR1cs>,
) -> Result<(), RecursionError> {
    if committed.end_regs[0] != 0 {
        return Err(RecursionError::Verify("x0 must be zero"));
    }
    rom_hdr.validate().map_err(MagnetarError::InvalidParams)?;
    initial_ram
        .validate(rom_hdr.ram_addr_bits)
        .map_err(MagnetarError::InvalidParams)?;
    let init_ram_digest = initial_ram.digest(rom_hdr.ram_addr_bits);
    let empty_regs = SparseInitialRam::new();
    let bounds = VirtualSpartanBoundaries {
        init_mpc: rom_hdr.entry_mpc,
        final_mpc: rom_hdr.halt_mpc,
        next_after_end: None,
        active_pad: None,
    };
    let end_regs_hash = hash_end_regs(&committed.end_regs);
    let mut prep = verify_magnetar_before_open_committed_rom_with_ccs(
        rom_hdr,
        ccs_specs,
        &init_ram_digest,
        Some(initial_ram),
        None,
        &empty_regs,
        bounds,
        Some(&end_regs_hash),
        None,
        &committed.proof,
        r1cs,
    )?;

    let r_end_bit = prep.transcript.challenge_vec(6);
    let r_end_k = prep.transcript.challenge_vec(REG_ADDR_BITS);
    let got = verify_delta_link(
        2,
        3,
        14,
        8,
        committed.proof.log_cycles,
        &r_end_bit,
        &r_end_k,
        &committed.reg_end_link,
        &mut prep.mosaic_claims,
        &mut prep.transcript,
    )?;
    let expected = eval_reg_array_mle(&committed.end_regs, &r_end_bit, &r_end_k);
    if got != expected {
        return Err(RecursionError::Verify(
            "committed reg_end_link boundary mismatch",
        ));
    }

    verify_mosaic(
        &prep.layout,
        &committed.proof.commitment,
        &prep.mosaic_claims,
        &committed.proof.mosaic_proof,
        &mut prep.transcript,
    )
    .map_err(MagnetarError::from)?;
    Ok(())
}

/// Public recursive statement matching `magnetar_verifier_guest::proof_types::RecursionStatement`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecursionStatement {
    pub verifier_rom_digest: [u8; 32],
    pub verifier_init_ram_digest: [u8; 32],
    pub app_rom_digest: [u8; 32],
    pub app_init_ram_digest: [u8; 32],
    pub folded_io_digest: [u8; 32],
    pub num_verified_proofs: u64,
    pub recursion_depth: u64,
}

impl RecursionStatement {
    pub fn digest(&self) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b"magnetar-rec-stmt-v1");
        h.update(self.verifier_rom_digest);
        h.update(self.verifier_init_ram_digest);
        h.update(self.app_rom_digest);
        h.update(self.app_init_ram_digest);
        h.update(self.folded_io_digest);
        h.update(self.num_verified_proofs.to_le_bytes());
        h.update(self.recursion_depth.to_le_bytes());
        h.finalize().into()
    }

    pub fn fold_io_digests(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b"magnetar-rec-fold-v1");
        h.update(left);
        h.update(right);
        h.finalize().into()
    }
}

/// Execute `f` over `items` in index order with at most `max_parallel` items executing
/// concurrently.
///
/// Using scoped OS threads rather than submitting outer proving tasks directly onto the global
/// Rayon pool strictly bounds peak RAM to at most `max_parallel` live proving traces, while each
/// active proof still utilizes the shared global Rayon worker pool for its inner parallelism.
fn map_bounded_parallel<T, U, E, F>(
    items: Vec<T>,
    max_parallel: usize,
    f: F,
) -> Result<Vec<U>, E>
where
    T: Send,
    U: Send,
    E: Send,
    F: Fn(T) -> Result<U, E> + Sync,
{
    let n = items.len();
    let workers = max_parallel.max(1).min(n);
    if workers <= 1 {
        let mut out = Vec::with_capacity(n);
        for item in items {
            out.push(f(item)?);
        }
        return Ok(out);
    }

    let queue: Vec<Mutex<Option<T>>> = items.into_iter().map(|x| Mutex::new(Some(x))).collect();
    let results: Vec<Mutex<Option<Result<U, E>>>> = (0..n).map(|_| Mutex::new(None)).collect();
    let next_idx = AtomicUsize::new(0);
    let aborted = AtomicBool::new(false);

    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| loop {
                if aborted.load(Ordering::Acquire) {
                    break;
                }
                let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                if idx >= n {
                    break;
                }
                let item = queue[idx].lock().unwrap().take().unwrap();
                let res = f(item);
                let is_err = res.is_err();
                *results[idx].lock().unwrap() = Some(res);
                if is_err {
                    aborted.store(true, Ordering::Release);
                    break;
                }
            });
        }
    });

    let mut out = Vec::with_capacity(n);
    for slot in results {
        if let Some(res) = slot.into_inner().unwrap() {
            out.push(res?);
        }
    }
    debug_assert_eq!(out.len(), n);
    Ok(out)
}

/// Self-referential 2-to-1 tree recursion & IVC prover backed by a real compiled
/// `riscv64i-unknown-none-elf` verifier binary.
pub struct RecursiveProver {
    pub verifier_rom: PreprocessedRom,
    pub verifier_committed_rom: CommittedRom,
    pub verifier_init_ram: SparseInitialRam,
    pub verifier_r1cs: DualCpuR1cs,
    pub verifier_rom_digest: [u8; 32],
    pub verifier_init_ram_digest: [u8; 32],
    pub max_cycles: usize,
}

/// Default sparse RAM address width for bare-metal RV64I recursion verifier ELFs
/// (`2^24` 64-bit words = `128 MiB` sparse virtual RAM: `126 MiB` heap + `2 MiB` stack),
/// accommodating multi-coprocessor (`Keccak + SHA256 + BLAKE3 + Uint256 + MulDiv`) segment proofs.
pub const RECURSION_ELF_RAM_ADDR_BITS: usize = 24;

impl RecursiveProver {
    /// Load and preprocess the bare-metal RV64IM recursion verifier ELF
    /// (`RECURSION_ELF_RAM_ADDR_BITS = 24` -> `128 MiB` sparse guest RAM).
    pub fn from_elf_bytes(elf_bytes: &[u8], max_cycles: usize) -> Result<Self, RecursionError> {
        Self::from_elf_bytes_with_ram_bits(elf_bytes, RECURSION_ELF_RAM_ADDR_BITS, max_cycles)
    }

    /// Load and preprocess the bare-metal RV64IM recursion verifier ELF with an explicit
    /// `ram_addr_bits` width (`4..=28`, multiple of 4).
    pub fn from_elf_bytes_with_ram_bits(
        elf_bytes: &[u8],
        ram_addr_bits: usize,
        max_cycles: usize,
    ) -> Result<Self, RecursionError> {
        let loaded = load_elf64_riscv(elf_bytes, ram_addr_bits)?;
        let verifier_rom = loaded.preprocess()?;
        let verifier_committed_rom = CommittedRom::from_rom(&verifier_rom)?;
        let verifier_init_ram = loaded.to_sparse_initial_ram()?;
        let verifier_r1cs =
            build_dual_cpu_r1cs(verifier_rom.rom_base, verifier_rom.ram_base);
        let verifier_rom_digest = committed_rom_digest(&verifier_committed_rom.header);
        let verifier_init_ram_digest = verifier_init_ram.digest(verifier_rom.ram_addr_bits);
        Ok(Self {
            verifier_rom,
            verifier_committed_rom,
            verifier_init_ram,
            verifier_r1cs,
            verifier_rom_digest,
            verifier_init_ram_digest,
            max_cycles,
        })
    }

    /// Wrap one base-layer `CommittedProof` inside the RISC-V verifier ELF (depth = 1).
    pub fn wrap_leaf(
        &self,
        app_rom: &PreprocessedRom,
        app_init_ram: &SparseInitialRam,
        leaf_proof: &CommittedProof,
    ) -> Result<(RecursionStatement, CommittedProof, usize), RecursionError> {
        let mut hint = encode_wrap_leaf_hint(
            &self.verifier_rom_digest,
            &self.verifier_init_ram_digest,
            app_rom,
            app_init_ram,
            leaf_proof,
        );
        let seg_exec = execute_to_halt_auto_pad(
            &self.verifier_rom,
            &self.verifier_init_ram,
            &mut hint,
            self.max_cycles,
        )?;
        let executed_cycles = seg_exec.trace.executed_cycles;
        let expected_stmt = RecursionStatement {
            verifier_rom_digest: self.verifier_rom_digest,
            verifier_init_ram_digest: self.verifier_init_ram_digest,
            app_rom_digest: rom_digest(app_rom),
            app_init_ram_digest: app_init_ram.digest(app_rom.ram_addr_bits),
            folded_io_digest: leaf_proof.public_io_digest(),
            num_verified_proofs: 1,
            recursion_depth: 1,
        };
        if seg_exec.public_io_digest != expected_stmt.digest() {
            return Err(RecursionError::Verify(
                "guest SYS_COMMIT digest mismatch in wrap_leaf",
            ));
        }
        let (proof, _) = prove_committed_magnetar_with_rom_commitment(
            &self.verifier_rom,
            Some(&self.verifier_committed_rom),
            seg_exec,
            Some(&self.verifier_r1cs),
        )?;
        Ok((expected_stmt, proof, executed_cycles))
    }

    /// Merge two recursive `(stmt, proof)` nodes into one via the self-referential RISC-V verifier ELF.
    pub fn merge_two(
        &self,
        left_stmt: &RecursionStatement,
        left_proof: &CommittedProof,
        right_stmt: &RecursionStatement,
        right_proof: &CommittedProof,
    ) -> Result<(RecursionStatement, CommittedProof, usize), RecursionError> {
        let mut hint = encode_merge_two_hint(
            &self.verifier_committed_rom.header,
            &self.verifier_init_ram,
            left_stmt,
            left_proof,
            right_stmt,
            right_proof,
        );
        let seg_exec = execute_to_halt_auto_pad(
            &self.verifier_rom,
            &self.verifier_init_ram,
            &mut hint,
            self.max_cycles,
        )?;
        let executed_cycles = seg_exec.trace.executed_cycles;
        let expected_stmt = RecursionStatement {
            verifier_rom_digest: self.verifier_rom_digest,
            verifier_init_ram_digest: self.verifier_init_ram_digest,
            app_rom_digest: left_stmt.app_rom_digest,
            app_init_ram_digest: left_stmt.app_init_ram_digest,
            folded_io_digest: RecursionStatement::fold_io_digests(
                &left_stmt.folded_io_digest,
                &right_stmt.folded_io_digest,
            ),
            num_verified_proofs: left_stmt.num_verified_proofs + right_stmt.num_verified_proofs,
            recursion_depth: left_stmt.recursion_depth.max(right_stmt.recursion_depth) + 1,
        };
        if seg_exec.public_io_digest != expected_stmt.digest() {
            return Err(RecursionError::Verify(
                "guest SYS_COMMIT digest mismatch in merge_two",
            ));
        }
        let (proof, _) = prove_committed_magnetar_with_rom_commitment(
            &self.verifier_rom,
            Some(&self.verifier_committed_rom),
            seg_exec,
            Some(&self.verifier_r1cs),
        )?;
        Ok((expected_stmt, proof, executed_cycles))
    }

    /// Fold one new base-layer `leaf_proof` into a running IVC `(prev_stmt, prev_proof)`.
    pub fn step_ivc(
        &self,
        prev_stmt: &RecursionStatement,
        prev_proof: &CommittedProof,
        app_rom: &PreprocessedRom,
        app_init_ram: &SparseInitialRam,
        leaf_proof: &CommittedProof,
    ) -> Result<(RecursionStatement, CommittedProof, usize), RecursionError> {
        let mut hint = encode_step_ivc_hint(
            &self.verifier_committed_rom.header,
            &self.verifier_init_ram,
            prev_stmt,
            prev_proof,
            app_rom,
            app_init_ram,
            leaf_proof,
        );
        let seg_exec = execute_to_halt_auto_pad(
            &self.verifier_rom,
            &self.verifier_init_ram,
            &mut hint,
            self.max_cycles,
        )?;
        let executed_cycles = seg_exec.trace.executed_cycles;
        let expected_stmt = RecursionStatement {
            verifier_rom_digest: self.verifier_rom_digest,
            verifier_init_ram_digest: self.verifier_init_ram_digest,
            app_rom_digest: rom_digest(app_rom),
            app_init_ram_digest: app_init_ram.digest(app_rom.ram_addr_bits),
            folded_io_digest: RecursionStatement::fold_io_digests(
                &prev_stmt.folded_io_digest,
                &leaf_proof.public_io_digest(),
            ),
            num_verified_proofs: prev_stmt.num_verified_proofs + 1,
            recursion_depth: prev_stmt.recursion_depth + 1,
        };
        if seg_exec.public_io_digest != expected_stmt.digest() {
            return Err(RecursionError::Verify(
                "guest SYS_COMMIT digest mismatch in step_ivc",
            ));
        }
        let (proof, _) = prove_committed_magnetar_with_rom_commitment(
            &self.verifier_rom,
            Some(&self.verifier_committed_rom),
            seg_exec,
            Some(&self.verifier_r1cs),
        )?;
        Ok((expected_stmt, proof, executed_cycles))
    }

    fn default_tree_concurrency() -> (usize, usize) {
        let max_par = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(8)
            .max(1);
        let leaf_par = std::env::var("MAGNETAR_TREE_LEAF_PARALLEL")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(2)
            .clamp(1, max_par);
        let merge_par = std::env::var("MAGNETAR_TREE_MERGE_PARALLEL")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(1)
            .clamp(1, max_par);
        (leaf_par, merge_par)
    }

    /// Reduce a non-empty slice of base-layer `CommittedProof`s via a balanced binary tree,
    /// bounding concurrent proofs per layer (`leaf_parallel` for `wrap_leaf`, `merge_parallel`
    /// for `merge_two`).
    pub fn prove_tree_with_concurrency(
        &self,
        app_rom: &PreprocessedRom,
        app_init_ram: &SparseInitialRam,
        leaves: &[CommittedProof],
        leaf_parallel: usize,
        merge_parallel: usize,
    ) -> Result<(RecursionStatement, CommittedProof), RecursionError> {
        if leaves.is_empty() {
            return Err(RecursionError::Verify("empty leaf list for prove_tree"));
        }
        let leaf_refs: Vec<&CommittedProof> = leaves.iter().collect();
        let mut layer: Vec<(RecursionStatement, CommittedProof)> =
            map_bounded_parallel(leaf_refs, leaf_parallel, |leaf| -> Result<_, RecursionError> {
                let (st, pr, _) = self.wrap_leaf(app_rom, app_init_ram, leaf)?;
                Ok((st, pr))
            })?;
        while layer.len() > 1 {
            let mut pairs = Vec::with_capacity(layer.len() / 2);
            let mut carry = None;
            let mut it = layer.into_iter();
            while let Some(left) = it.next() {
                if let Some(right) = it.next() {
                    pairs.push((left, right));
                } else {
                    carry = Some(left);
                }
            }
            let mut next =
                map_bounded_parallel(pairs, merge_parallel, |(left, right)| -> Result<_, RecursionError> {
                    let (st, pr, _) = self.merge_two(&left.0, &left.1, &right.0, &right.1)?;
                    Ok((st, pr))
                })?;
            if let Some(odd) = carry {
                next.push(odd);
            }
            layer = next;
        }
        Ok(layer.into_iter().next().unwrap())
    }

    /// Reduce a non-empty slice of base-layer `CommittedProof`s via a balanced binary tree.
    ///
    /// Defaults to bounded parallel leaf wrapping (`MAGNETAR_TREE_LEAF_PARALLEL`, default 2) and
    /// serialized internal merges (`MAGNETAR_TREE_MERGE_PARALLEL`, default 1) to balance CPU
    /// utilization and peak memory; call [`Self::prove_tree_with_concurrency`] for explicit control.
    pub fn prove_tree(
        &self,
        app_rom: &PreprocessedRom,
        app_init_ram: &SparseInitialRam,
        leaves: &[CommittedProof],
    ) -> Result<(RecursionStatement, CommittedProof), RecursionError> {
        let (leaf_par, merge_par) = Self::default_tree_concurrency();
        self.prove_tree_with_concurrency(app_rom, app_init_ram, leaves, leaf_par, merge_par)
    }

    /// Wrap one base-layer `CommittedProof` (proved with `CommittedRom`) using a succinct
    /// $O(1)$ [`CommittedRomHeader`] instead of inlining the entire app ROM into the guest.
    pub fn wrap_leaf_committed_rom(
        &self,
        app_rom_hdr: &CommittedRomHeader,
        app_init_ram: &SparseInitialRam,
        leaf_proof: &CommittedProof,
    ) -> Result<(RecursionStatement, CommittedProof, usize), RecursionError> {
        let mut hint = encode_wrap_leaf_committed_rom_hint(
            &self.verifier_rom_digest,
            &self.verifier_init_ram_digest,
            app_rom_hdr,
            app_init_ram,
            leaf_proof,
        );
        let seg_exec = execute_to_halt_auto_pad(
            &self.verifier_rom,
            &self.verifier_init_ram,
            &mut hint,
            self.max_cycles,
        )?;
        let executed_cycles = seg_exec.trace.executed_cycles;
        let expected_stmt = RecursionStatement {
            verifier_rom_digest: self.verifier_rom_digest,
            verifier_init_ram_digest: self.verifier_init_ram_digest,
            app_rom_digest: committed_rom_digest(app_rom_hdr),
            app_init_ram_digest: app_init_ram.digest(app_rom_hdr.ram_addr_bits),
            folded_io_digest: leaf_proof.public_io_digest(),
            num_verified_proofs: 1,
            recursion_depth: 1,
        };
        if seg_exec.public_io_digest != expected_stmt.digest() {
            return Err(RecursionError::Verify(
                "guest SYS_COMMIT digest mismatch in wrap_leaf_committed_rom",
            ));
        }
        let (proof, _) = prove_committed_magnetar_with_rom_commitment(
            &self.verifier_rom,
            Some(&self.verifier_committed_rom),
            seg_exec,
            Some(&self.verifier_r1cs),
        )?;
        Ok((expected_stmt, proof, executed_cycles))
    }

    /// Fold one new `CommittedRom`-backed base-layer `leaf_proof` into a running IVC `(prev_stmt, prev_proof)`.
    pub fn step_ivc_committed_rom(
        &self,
        prev_stmt: &RecursionStatement,
        prev_proof: &CommittedProof,
        app_rom_hdr: &CommittedRomHeader,
        app_init_ram: &SparseInitialRam,
        leaf_proof: &CommittedProof,
    ) -> Result<(RecursionStatement, CommittedProof, usize), RecursionError> {
        let mut hint = encode_step_ivc_committed_rom_hint(
            &self.verifier_committed_rom.header,
            &self.verifier_init_ram,
            prev_stmt,
            prev_proof,
            app_rom_hdr,
            app_init_ram,
            leaf_proof,
        );
        let seg_exec = execute_to_halt_auto_pad(
            &self.verifier_rom,
            &self.verifier_init_ram,
            &mut hint,
            self.max_cycles,
        )?;
        let executed_cycles = seg_exec.trace.executed_cycles;
        let expected_stmt = RecursionStatement {
            verifier_rom_digest: self.verifier_rom_digest,
            verifier_init_ram_digest: self.verifier_init_ram_digest,
            app_rom_digest: committed_rom_digest(app_rom_hdr),
            app_init_ram_digest: app_init_ram.digest(app_rom_hdr.ram_addr_bits),
            folded_io_digest: RecursionStatement::fold_io_digests(
                &prev_stmt.folded_io_digest,
                &leaf_proof.public_io_digest(),
            ),
            num_verified_proofs: prev_stmt.num_verified_proofs + 1,
            recursion_depth: prev_stmt.recursion_depth + 1,
        };
        if seg_exec.public_io_digest != expected_stmt.digest() {
            return Err(RecursionError::Verify(
                "guest SYS_COMMIT digest mismatch in step_ivc_committed_rom",
            ));
        }
        let (proof, _) = prove_committed_magnetar_with_rom_commitment(
            &self.verifier_rom,
            Some(&self.verifier_committed_rom),
            seg_exec,
            Some(&self.verifier_r1cs),
        )?;
        Ok((expected_stmt, proof, executed_cycles))
    }

    /// Reduce `CommittedRom`-backed base leaves via a balanced binary tree with explicit concurrency.
    pub fn prove_tree_committed_rom_with_concurrency(
        &self,
        app_rom_hdr: &CommittedRomHeader,
        app_init_ram: &SparseInitialRam,
        leaves: &[CommittedProof],
        leaf_parallel: usize,
        merge_parallel: usize,
    ) -> Result<(RecursionStatement, CommittedProof), RecursionError> {
        if leaves.is_empty() {
            return Err(RecursionError::Verify(
                "empty leaf list for prove_tree_committed_rom",
            ));
        }
        let leaf_refs: Vec<&CommittedProof> = leaves.iter().collect();
        let mut layer: Vec<(RecursionStatement, CommittedProof)> =
            map_bounded_parallel(leaf_refs, leaf_parallel, |leaf| -> Result<_, RecursionError> {
                let (st, pr, _) =
                    self.wrap_leaf_committed_rom(app_rom_hdr, app_init_ram, leaf)?;
                Ok((st, pr))
            })?;
        while layer.len() > 1 {
            let mut pairs = Vec::with_capacity(layer.len() / 2);
            let mut carry = None;
            let mut it = layer.into_iter();
            while let Some(left) = it.next() {
                if let Some(right) = it.next() {
                    pairs.push((left, right));
                } else {
                    carry = Some(left);
                }
            }
            let mut next = map_bounded_parallel(
                pairs,
                merge_parallel,
                |(left, right)| -> Result<_, RecursionError> {
                    let (st, pr, _) = self.merge_two(&left.0, &left.1, &right.0, &right.1)?;
                    Ok((st, pr))
                },
            )?;
            if let Some(odd) = carry {
                next.push(odd);
            }
            layer = next;
        }
        Ok(layer.into_iter().next().unwrap())
    }

    /// Reduce `CommittedRom`-backed base leaves via a balanced binary tree with default bounded concurrency.
    pub fn prove_tree_committed_rom(
        &self,
        app_rom_hdr: &CommittedRomHeader,
        app_init_ram: &SparseInitialRam,
        leaves: &[CommittedProof],
    ) -> Result<(RecursionStatement, CommittedProof), RecursionError> {
        let (leaf_par, merge_par) = Self::default_tree_concurrency();
        self.prove_tree_committed_rom_with_concurrency(
            app_rom_hdr,
            app_init_ram,
            leaves,
            leaf_par,
            merge_par,
        )
    }

    /// Verify a root recursive proof against `stmt` using the verifier ELF's own VK.
    ///
    /// **Security warning**: This low-level method checks the outer recursion verifier's VK
    /// (`verifier_rom_digest`, `verifier_init_ram_digest`), NOT the inner application's VK.
    /// Production verifiers MUST either call [`Self::verify_recursive_root_for_app`] or
    /// explicitly check `stmt.app_rom_digest` and `stmt.app_init_ram_digest`.
    pub fn verify_recursive_root(
        &self,
        stmt: &RecursionStatement,
        root_proof: &CommittedProof,
    ) -> Result<(), RecursionError> {
        if stmt.num_verified_proofs == 0 {
            return Err(RecursionError::Verify("root statement has zero verified proofs"));
        }
        if stmt.verifier_rom_digest != self.verifier_rom_digest
            || stmt.verifier_init_ram_digest != self.verifier_init_ram_digest
        {
            return Err(RecursionError::Verify(
                "root statement verifier identity mismatch",
            ));
        }
        verify_committed_magnetar_with_rom_header(
            &self.verifier_committed_rom.header,
            &self.verifier_init_ram,
            root_proof,
            Some(&self.verifier_r1cs),
        )?;
        if root_proof.public_io_digest() != stmt.digest() {
            return Err(RecursionError::Verify(
                "root proof committed SYS_COMMIT digest != stmt.digest()",
            ));
        }
        Ok(())
    }

    /// Verify a root recursive proof against BOTH the verifier ELF's VK and the expected
    /// application `(expected_app_rom_digest, expected_app_init_ram_digest)`, returning
    /// the authenticated `stmt.folded_io_digest`.
    pub fn verify_recursive_root_for_app(
        &self,
        expected_app_rom_digest: &[u8; 32],
        expected_app_init_ram_digest: &[u8; 32],
        stmt: &RecursionStatement,
        root_proof: &CommittedProof,
    ) -> Result<[u8; 32], RecursionError> {
        if &stmt.app_rom_digest != expected_app_rom_digest {
            return Err(RecursionError::Verify(
                "root statement app_rom_digest mismatch",
            ));
        }
        if &stmt.app_init_ram_digest != expected_app_init_ram_digest {
            return Err(RecursionError::Verify(
                "root statement app_init_ram_digest mismatch",
            ));
        }
        self.verify_recursive_root(stmt, root_proof)?;
        Ok(stmt.folded_io_digest)
    }

    fn execute_and_prove_zk(
        &self,
        hint: &mut HintTape,
        expected_stmt: RecursionStatement,
        step_name: &'static str,
        rng: &mut ZkRng,
    ) -> Result<(RecursionStatement, CommittedZkProof, usize), RecursionError> {
        let seg_exec = execute_to_halt_auto_pad(
            &self.verifier_rom,
            &self.verifier_init_ram,
            hint,
            self.max_cycles,
        )?;
        let executed_cycles = seg_exec.trace.executed_cycles;
        if seg_exec.public_io_digest != expected_stmt.digest() {
            return Err(match step_name {
                "wrap_leaf_zk" => {
                    RecursionError::Verify("guest SYS_COMMIT digest mismatch in wrap_leaf_zk")
                }
                "wrap_leaf_zk_committed" => RecursionError::Verify(
                    "guest SYS_COMMIT digest mismatch in wrap_leaf_zk_committed",
                ),
                "merge_two_zk" => {
                    RecursionError::Verify("guest SYS_COMMIT digest mismatch in merge_two_zk")
                }
                _ => RecursionError::Verify("guest SYS_COMMIT digest mismatch in step_ivc_zk"),
            });
        }
        let (proof, _) = prove_committed_magnetar_zk_with_rom_commitment(
            &self.verifier_rom,
            Some(&self.verifier_committed_rom),
            seg_exec,
            Some(&self.verifier_r1cs),
            rng,
        )?;
        Ok((expected_stmt, proof, executed_cycles))
    }

    /// Wrap one base-layer `CommittedProof` inside the RISC-V verifier ELF and prove
    /// the outer step with 120-bit zero-knowledge (`CommittedZkProof`), hiding the
    /// inner proof, execution witness, and all non-committed registers.
    pub fn wrap_leaf_zk(
        &self,
        app_rom: &PreprocessedRom,
        app_init_ram: &SparseInitialRam,
        leaf_proof: &CommittedProof,
        rng: &mut ZkRng,
    ) -> Result<(RecursionStatement, CommittedZkProof, usize), RecursionError> {
        let mut hint = encode_wrap_leaf_hint(
            &self.verifier_rom_digest,
            &self.verifier_init_ram_digest,
            app_rom,
            app_init_ram,
            leaf_proof,
        );
        let expected_stmt = RecursionStatement {
            verifier_rom_digest: self.verifier_rom_digest,
            verifier_init_ram_digest: self.verifier_init_ram_digest,
            app_rom_digest: rom_digest(app_rom),
            app_init_ram_digest: app_init_ram.digest(app_rom.ram_addr_bits),
            folded_io_digest: leaf_proof.public_io_digest(),
            num_verified_proofs: 1,
            recursion_depth: 1,
        };
        self.execute_and_prove_zk(&mut hint, expected_stmt, "wrap_leaf_zk", rng)
    }

    /// Wrap one base-layer 120-bit ZK [`CommittedZkProof`] inside the ZK RISC-V verifier ELF
    /// (`magnetar-recursion-zk-guest`) and prove the outer step with 120-bit zero-knowledge.
    pub fn wrap_leaf_zk_committed(
        &self,
        app_rom: &PreprocessedRom,
        app_init_ram: &SparseInitialRam,
        leaf_proof: &CommittedZkProof,
        rng: &mut ZkRng,
    ) -> Result<(RecursionStatement, CommittedZkProof, usize), RecursionError> {
        let mut hint = encode_wrap_leaf_zk_hint(
            &self.verifier_rom_digest,
            &self.verifier_init_ram_digest,
            app_rom,
            app_init_ram,
            leaf_proof,
        );
        let expected_stmt = RecursionStatement {
            verifier_rom_digest: self.verifier_rom_digest,
            verifier_init_ram_digest: self.verifier_init_ram_digest,
            app_rom_digest: rom_digest(app_rom),
            app_init_ram_digest: app_init_ram.digest(app_rom.ram_addr_bits),
            folded_io_digest: leaf_proof.public_io_digest(),
            num_verified_proofs: 1,
            recursion_depth: 1,
        };
        self.execute_and_prove_zk(&mut hint, expected_stmt, "wrap_leaf_zk_committed", rng)
    }

    /// Merge two recursive `(RecursionStatement, CommittedZkProof)` nodes into one
    /// via the self-referential ZK RISC-V verifier ELF (`MergeTwoZk`).
    pub fn merge_two_zk(
        &self,
        left_stmt: &RecursionStatement,
        left_proof: &CommittedZkProof,
        right_stmt: &RecursionStatement,
        right_proof: &CommittedZkProof,
        rng: &mut ZkRng,
    ) -> Result<(RecursionStatement, CommittedZkProof, usize), RecursionError> {
        let mut hint = encode_merge_two_zk_hint(
            &self.verifier_committed_rom.header,
            &self.verifier_init_ram,
            left_stmt,
            left_proof,
            right_stmt,
            right_proof,
        );
        let expected_stmt = RecursionStatement {
            verifier_rom_digest: self.verifier_rom_digest,
            verifier_init_ram_digest: self.verifier_init_ram_digest,
            app_rom_digest: left_stmt.app_rom_digest,
            app_init_ram_digest: left_stmt.app_init_ram_digest,
            folded_io_digest: RecursionStatement::fold_io_digests(
                &left_stmt.folded_io_digest,
                &right_stmt.folded_io_digest,
            ),
            num_verified_proofs: left_stmt.num_verified_proofs + right_stmt.num_verified_proofs,
            recursion_depth: left_stmt.recursion_depth.max(right_stmt.recursion_depth) + 1,
        };
        self.execute_and_prove_zk(&mut hint, expected_stmt, "merge_two_zk", rng)
    }

    /// Fold one new base-layer [`CommittedZkProof`] into a running 120-bit ZK IVC
    /// accumulator `(prev_stmt, prev_proof)` via the self-referential ZK RISC-V verifier ELF (`StepIvcZk`).
    pub fn step_ivc_zk(
        &self,
        prev_stmt: &RecursionStatement,
        prev_proof: &CommittedZkProof,
        app_rom: &PreprocessedRom,
        app_init_ram: &SparseInitialRam,
        leaf_proof: &CommittedZkProof,
        rng: &mut ZkRng,
    ) -> Result<(RecursionStatement, CommittedZkProof, usize), RecursionError> {
        let mut hint = encode_step_ivc_zk_hint(
            &self.verifier_committed_rom.header,
            &self.verifier_init_ram,
            prev_stmt,
            prev_proof,
            app_rom,
            app_init_ram,
            leaf_proof,
        );
        let expected_stmt = RecursionStatement {
            verifier_rom_digest: self.verifier_rom_digest,
            verifier_init_ram_digest: self.verifier_init_ram_digest,
            app_rom_digest: rom_digest(app_rom),
            app_init_ram_digest: app_init_ram.digest(app_rom.ram_addr_bits),
            folded_io_digest: RecursionStatement::fold_io_digests(
                &prev_stmt.folded_io_digest,
                &leaf_proof.public_io_digest(),
            ),
            num_verified_proofs: prev_stmt.num_verified_proofs + 1,
            recursion_depth: prev_stmt.recursion_depth + 1,
        };
        self.execute_and_prove_zk(&mut hint, expected_stmt, "step_ivc_zk", rng)
    }

    /// Reduce a non-empty slice of base-layer [`CommittedZkProof`]s via a balanced binary tree
    /// of 120-bit ZK proofs (`WrapLeafZk` + `MergeTwoZk`), bounding concurrent proofs per layer.
    ///
    /// Independent per-node CSPRNG streams are derived deterministically via `rng.fork_child()`
    /// in index order prior to parallel execution, so the root proof is deterministic and
    /// independent of `leaf_parallel`/`merge_parallel`.
    pub fn prove_tree_zk_with_concurrency(
        &self,
        app_rom: &PreprocessedRom,
        app_init_ram: &SparseInitialRam,
        leaves: &[CommittedZkProof],
        rng: &mut ZkRng,
        leaf_parallel: usize,
        merge_parallel: usize,
    ) -> Result<(RecursionStatement, CommittedZkProof), RecursionError> {
        if leaves.is_empty() {
            return Err(RecursionError::Verify("empty leaf list for prove_tree_zk"));
        }
        let leaf_jobs: Vec<(&CommittedZkProof, ZkRng)> = leaves
            .iter()
            .map(|leaf| (leaf, rng.fork_child()))
            .collect();
        let mut layer: Vec<(RecursionStatement, CommittedZkProof)> =
            map_bounded_parallel(leaf_jobs, leaf_parallel, |(leaf, mut child_rng)| -> Result<_, RecursionError> {
                let (st, pr, _) =
                    self.wrap_leaf_zk_committed(app_rom, app_init_ram, leaf, &mut child_rng)?;
                Ok((st, pr))
            })?;
        while layer.len() > 1 {
            let mut pair_jobs = Vec::with_capacity(layer.len() / 2);
            let mut carry = None;
            let mut it = layer.into_iter();
            while let Some(left) = it.next() {
                if let Some(right) = it.next() {
                    pair_jobs.push((left, right, rng.fork_child()));
                } else {
                    carry = Some(left);
                }
            }
            let mut next = map_bounded_parallel(
                pair_jobs,
                merge_parallel,
                |(left, right, mut child_rng)| -> Result<_, RecursionError> {
                    let (st, pr, _) = self.merge_two_zk(
                        &left.0,
                        &left.1,
                        &right.0,
                        &right.1,
                        &mut child_rng,
                    )?;
                    Ok((st, pr))
                },
            )?;
            if let Some(odd) = carry {
                next.push(odd);
            }
            layer = next;
        }
        Ok(layer.into_iter().next().unwrap())
    }

    /// Reduce a non-empty slice of base-layer [`CommittedZkProof`]s via a balanced binary tree
    /// of 120-bit ZK proofs (`WrapLeafZk` + `MergeTwoZk`).
    ///
    /// Defaults to bounded parallel leaf wrapping (`MAGNETAR_TREE_LEAF_PARALLEL`, default 2) and
    /// serialized internal merges (`MAGNETAR_TREE_MERGE_PARALLEL`, default 1); call
    /// [`Self::prove_tree_zk_with_concurrency`] for explicit control.
    pub fn prove_tree_zk(
        &self,
        app_rom: &PreprocessedRom,
        app_init_ram: &SparseInitialRam,
        leaves: &[CommittedZkProof],
        rng: &mut ZkRng,
    ) -> Result<(RecursionStatement, CommittedZkProof), RecursionError> {
        let (leaf_par, merge_par) = Self::default_tree_concurrency();
        self.prove_tree_zk_with_concurrency(
            app_rom,
            app_init_ram,
            leaves,
            rng,
            leaf_par,
            merge_par,
        )
    }

    /// Wrap one base-layer `CommittedRom`-backed 120-bit ZK [`CommittedZkProof`] using a succinct
    /// $O(1)$ [`CommittedRomHeader`] (`WrapLeafZkCommittedRom`).
    pub fn wrap_leaf_zk_committed_rom(
        &self,
        app_rom_hdr: &CommittedRomHeader,
        app_init_ram: &SparseInitialRam,
        leaf_proof: &CommittedZkProof,
        rng: &mut ZkRng,
    ) -> Result<(RecursionStatement, CommittedZkProof, usize), RecursionError> {
        let mut hint = encode_wrap_leaf_zk_committed_rom_hint(
            &self.verifier_rom_digest,
            &self.verifier_init_ram_digest,
            app_rom_hdr,
            app_init_ram,
            leaf_proof,
        );
        let expected_stmt = RecursionStatement {
            verifier_rom_digest: self.verifier_rom_digest,
            verifier_init_ram_digest: self.verifier_init_ram_digest,
            app_rom_digest: committed_rom_digest(app_rom_hdr),
            app_init_ram_digest: app_init_ram.digest(app_rom_hdr.ram_addr_bits),
            folded_io_digest: leaf_proof.public_io_digest(),
            num_verified_proofs: 1,
            recursion_depth: 1,
        };
        self.execute_and_prove_zk(&mut hint, expected_stmt, "wrap_leaf_zk_committed", rng)
    }

    /// Fold one `CommittedRom`-backed base-layer 120-bit ZK [`CommittedZkProof`] into a running
    /// ZK IVC accumulator (`StepIvcZkCommittedRom`).
    pub fn step_ivc_zk_committed_rom(
        &self,
        prev_stmt: &RecursionStatement,
        prev_proof: &CommittedZkProof,
        app_rom_hdr: &CommittedRomHeader,
        app_init_ram: &SparseInitialRam,
        leaf_proof: &CommittedZkProof,
        rng: &mut ZkRng,
    ) -> Result<(RecursionStatement, CommittedZkProof, usize), RecursionError> {
        let mut hint = encode_step_ivc_zk_committed_rom_hint(
            &self.verifier_committed_rom.header,
            &self.verifier_init_ram,
            prev_stmt,
            prev_proof,
            app_rom_hdr,
            app_init_ram,
            leaf_proof,
        );
        let expected_stmt = RecursionStatement {
            verifier_rom_digest: self.verifier_rom_digest,
            verifier_init_ram_digest: self.verifier_init_ram_digest,
            app_rom_digest: committed_rom_digest(app_rom_hdr),
            app_init_ram_digest: app_init_ram.digest(app_rom_hdr.ram_addr_bits),
            folded_io_digest: RecursionStatement::fold_io_digests(
                &prev_stmt.folded_io_digest,
                &leaf_proof.public_io_digest(),
            ),
            num_verified_proofs: prev_stmt.num_verified_proofs + 1,
            recursion_depth: prev_stmt.recursion_depth + 1,
        };
        self.execute_and_prove_zk(&mut hint, expected_stmt, "step_ivc_zk", rng)
    }

    /// Reduce `CommittedRom`-backed 120-bit ZK base leaves via a balanced binary tree with explicit concurrency.
    pub fn prove_tree_zk_committed_rom_with_concurrency(
        &self,
        app_rom_hdr: &CommittedRomHeader,
        app_init_ram: &SparseInitialRam,
        leaves: &[CommittedZkProof],
        rng: &mut ZkRng,
        leaf_parallel: usize,
        merge_parallel: usize,
    ) -> Result<(RecursionStatement, CommittedZkProof), RecursionError> {
        if leaves.is_empty() {
            return Err(RecursionError::Verify(
                "empty leaf list for prove_tree_zk_committed_rom",
            ));
        }
        let leaf_jobs: Vec<(&CommittedZkProof, ZkRng)> = leaves
            .iter()
            .map(|leaf| (leaf, rng.fork_child()))
            .collect();
        let mut layer: Vec<(RecursionStatement, CommittedZkProof)> = map_bounded_parallel(
            leaf_jobs,
            leaf_parallel,
            |(leaf, mut child_rng)| -> Result<_, RecursionError> {
                let (st, pr, _) = self.wrap_leaf_zk_committed_rom(
                    app_rom_hdr,
                    app_init_ram,
                    leaf,
                    &mut child_rng,
                )?;
                Ok((st, pr))
            },
        )?;
        while layer.len() > 1 {
            let mut pair_jobs = Vec::with_capacity(layer.len() / 2);
            let mut carry = None;
            let mut it = layer.into_iter();
            while let Some(left) = it.next() {
                if let Some(right) = it.next() {
                    pair_jobs.push((left, right, rng.fork_child()));
                } else {
                    carry = Some(left);
                }
            }
            let mut next = map_bounded_parallel(
                pair_jobs,
                merge_parallel,
                |(left, right, mut child_rng)| -> Result<_, RecursionError> {
                    let (st, pr, _) = self.merge_two_zk(
                        &left.0,
                        &left.1,
                        &right.0,
                        &right.1,
                        &mut child_rng,
                    )?;
                    Ok((st, pr))
                },
            )?;
            if let Some(odd) = carry {
                next.push(odd);
            }
            layer = next;
        }
        Ok(layer.into_iter().next().unwrap())
    }

    /// Reduce `CommittedRom`-backed 120-bit ZK base leaves via a balanced binary tree with default concurrency.
    pub fn prove_tree_zk_committed_rom(
        &self,
        app_rom_hdr: &CommittedRomHeader,
        app_init_ram: &SparseInitialRam,
        leaves: &[CommittedZkProof],
        rng: &mut ZkRng,
    ) -> Result<(RecursionStatement, CommittedZkProof), RecursionError> {
        let (leaf_par, merge_par) = Self::default_tree_concurrency();
        self.prove_tree_zk_committed_rom_with_concurrency(
            app_rom_hdr,
            app_init_ram,
            leaves,
            rng,
            leaf_par,
            merge_par,
        )
    }

    /// Verify a root zero-knowledge recursive proof against `stmt`.
    ///
    /// **Security warning**: Checks the outer recursion verifier's VK only; prefer
    /// [`Self::verify_recursive_root_zk_for_app`] to bind the inner application's VK.
    pub fn verify_recursive_root_zk(
        &self,
        stmt: &RecursionStatement,
        root_proof: &CommittedZkProof,
    ) -> Result<(), RecursionError> {
        if stmt.num_verified_proofs == 0 {
            return Err(RecursionError::Verify("root statement has zero verified proofs"));
        }
        if stmt.verifier_rom_digest != self.verifier_rom_digest
            || stmt.verifier_init_ram_digest != self.verifier_init_ram_digest
        {
            return Err(RecursionError::Verify(
                "root statement verifier identity mismatch",
            ));
        }
        verify_committed_magnetar_zk_with_rom_header(
            &self.verifier_committed_rom.header,
            &self.verifier_init_ram,
            root_proof,
            Some(&self.verifier_r1cs),
        )?;
        if root_proof.public_io_digest() != stmt.digest() {
            return Err(RecursionError::Verify(
                "root proof committed SYS_COMMIT digest != stmt.digest()",
            ));
        }
        Ok(())
    }

    /// Verify a root 120-bit ZK recursive proof against BOTH the verifier ELF's VK and the
    /// expected application `(expected_app_rom_digest, expected_app_init_ram_digest)`,
    /// returning the authenticated `stmt.folded_io_digest`.
    pub fn verify_recursive_root_zk_for_app(
        &self,
        expected_app_rom_digest: &[u8; 32],
        expected_app_init_ram_digest: &[u8; 32],
        stmt: &RecursionStatement,
        root_proof: &CommittedZkProof,
    ) -> Result<[u8; 32], RecursionError> {
        if &stmt.app_rom_digest != expected_app_rom_digest {
            return Err(RecursionError::Verify(
                "root ZK statement app_rom_digest mismatch",
            ));
        }
        if &stmt.app_init_ram_digest != expected_app_init_ram_digest {
            return Err(RecursionError::Verify(
                "root ZK statement app_init_ram_digest mismatch",
            ));
        }
        self.verify_recursive_root_zk(stmt, root_proof)?;
        Ok(stmt.folded_io_digest)
    }
}

// ============================================================================
// P1: Continuation-to-Tree-Recursion Statement & Orchestrator
// ============================================================================

#[inline]
fn gf128_to_u64x2(x: Gf128) -> [u64; 2] {
    [x.0 as u64, (x.0 >> 64) as u64]
}

#[inline]
fn u64x2_to_gf128(v: [u64; 2]) -> Gf128 {
    Gf128((v[0] as u128) | ((v[1] as u128) << 64))
}

/// Public continuation recursion statement committed via `SYS_COMMIT` at every
/// `WrapContSeg` (lift), `MergeCont` (join), and `FinalizeCont` (scrub closure) node.
///
/// Mirrors `magnetar_verifier_guest::mem_cont::ContinuationStatement` byte-for-byte.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContinuationStatement {
    pub leaf_verifier_rom_digest: [u8; 32],
    pub leaf_verifier_init_ram_digest: [u8; 32],
    pub verifier_rom_digest: [u8; 32],
    pub verifier_init_ram_digest: [u8; 32],
    pub app_rom_digest: [u8; 32],
    pub app_init_ram_digest: [u8; 32],
    pub window_log_cycles: u64,
    pub total_segments: u64,
    pub start_seg_idx: u64,
    pub end_seg_idx: u64,
    pub start_mpc: u32,
    pub final_mpc: u32,
    pub next_mpc: u32,
    pub is_finalized: u8,
    pub start_regs_digest: [u8; 32],
    pub end_regs_digest: [u8; 32],
    pub cm_root: [u8; 32],
    pub global_ch_digest: [u8; 32],
    pub read_prod: [u64; 2],
    pub write_prod: [u64; 2],
    pub pub_io_digest: [u8; 32],
}

impl ContinuationStatement {
    /// Canonical 32-byte digest matching `magnetar-verifier-guest::mem_cont::ContinuationStatement::digest`.
    pub fn digest(&self) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b"magnetar-cont-stmt-v2");
        h.update(self.leaf_verifier_rom_digest);
        h.update(self.leaf_verifier_init_ram_digest);
        h.update(self.verifier_rom_digest);
        h.update(self.verifier_init_ram_digest);
        h.update(self.app_rom_digest);
        h.update(self.app_init_ram_digest);
        h.update(self.window_log_cycles.to_le_bytes());
        h.update(self.total_segments.to_le_bytes());
        h.update(self.start_seg_idx.to_le_bytes());
        h.update(self.end_seg_idx.to_le_bytes());
        h.update(self.start_mpc.to_le_bytes());
        h.update(self.final_mpc.to_le_bytes());
        h.update(self.next_mpc.to_le_bytes());
        h.update([self.is_finalized]);
        h.update(self.start_regs_digest);
        h.update(self.end_regs_digest);
        h.update(self.cm_root);
        h.update(self.global_ch_digest);
        h.update(self.read_prod[0].to_le_bytes());
        h.update(self.read_prod[1].to_le_bytes());
        h.update(self.write_prod[0].to_le_bytes());
        h.update(self.write_prod[1].to_le_bytes());
        h.update(self.pub_io_digest);
        h.finalize().into()
    }
}

/// Succinct $O(1)$ verifier for a finalized Non-ZK continuation recursive root proof
/// using only the lift verifier digests and join verifier's `CommittedRomHeader` + initial RAM.
///
/// **Security warning**: Callers MUST also verify `stmt.app_rom_digest` and `stmt.app_init_ram_digest`
/// (or call [`verify_continuation_root_with_vk_for_app`]) to bind the target guest application.
pub fn verify_continuation_root_with_vk(
    leaf_verifier_rom_digest: &[u8; 32],
    leaf_verifier_init_ram_digest: &[u8; 32],
    join_verifier_rom_hdr: &CommittedRomHeader,
    join_verifier_init_ram: &SparseInitialRam,
    stmt: &ContinuationStatement,
    root_proof: &CommittedProof,
    r1cs: Option<&DualCpuR1cs>,
) -> Result<(), RecursionError> {
    let join_rom_d = committed_rom_digest(join_verifier_rom_hdr);
    let join_ram_d = join_verifier_init_ram.digest(join_verifier_rom_hdr.ram_addr_bits);
    if stmt.is_finalized != 1
        || stmt.total_segments == 0
        || stmt.total_segments > u16::MAX as u64
        || stmt.start_seg_idx != 0
        || stmt.end_seg_idx != stmt.total_segments
        || stmt.start_mpc != 0
        || stmt.final_mpc != 0
        || stmt.next_mpc != 0
        || stmt.start_regs_digest != [0u8; 32]
        || stmt.end_regs_digest != [0u8; 32]
        || stmt.read_prod != [0, 0]
        || stmt.write_prod != [0, 0]
    {
        return Err(RecursionError::Verify(
            "continuation root statement is not canonically finalized over 0..total_segments",
        ));
    }
    if stmt.leaf_verifier_rom_digest != *leaf_verifier_rom_digest
        || stmt.leaf_verifier_init_ram_digest != *leaf_verifier_init_ram_digest
        || stmt.verifier_rom_digest != join_rom_d
        || stmt.verifier_init_ram_digest != join_ram_d
    {
        return Err(RecursionError::Verify(
            "continuation root statement verifier identity mismatch",
        ));
    }
    verify_committed_magnetar_with_rom_header(
        join_verifier_rom_hdr,
        join_verifier_init_ram,
        root_proof,
        r1cs,
    )?;
    if root_proof.public_io_digest() != stmt.digest() {
        return Err(RecursionError::Verify(
            "continuation root proof SYS_COMMIT digest != stmt.digest()",
        ));
    }
    Ok(())
}

/// App-bound $O(1)$ verifier for a finalized Non-ZK continuation recursive root proof,
/// checking BOTH the lift/join recursion VKs and `(expected_app_rom_digest, expected_app_init_ram_digest)`.
#[allow(clippy::too_many_arguments)]
pub fn verify_continuation_root_with_vk_for_app(
    leaf_verifier_rom_digest: &[u8; 32],
    leaf_verifier_init_ram_digest: &[u8; 32],
    join_verifier_rom_hdr: &CommittedRomHeader,
    join_verifier_init_ram: &SparseInitialRam,
    expected_app_rom_digest: &[u8; 32],
    expected_app_init_ram_digest: &[u8; 32],
    stmt: &ContinuationStatement,
    root_proof: &CommittedProof,
    r1cs: Option<&DualCpuR1cs>,
) -> Result<[u8; 32], RecursionError> {
    if &stmt.app_rom_digest != expected_app_rom_digest {
        return Err(RecursionError::Verify(
            "continuation root statement app_rom_digest mismatch",
        ));
    }
    if &stmt.app_init_ram_digest != expected_app_init_ram_digest {
        return Err(RecursionError::Verify(
            "continuation root statement app_init_ram_digest mismatch",
        ));
    }
    verify_continuation_root_with_vk(
        leaf_verifier_rom_digest,
        leaf_verifier_init_ram_digest,
        join_verifier_rom_hdr,
        join_verifier_init_ram,
        stmt,
        root_proof,
        r1cs,
    )?;
    Ok(stmt.pub_io_digest)
}

/// Succinct $O(1)$ verifier for a finalized 120-bit ZK continuation recursive root proof
/// using only the lift verifier digests and join verifier's `CommittedRomHeader` + initial RAM.
///
/// **Security warning**: Callers MUST also verify `stmt.app_rom_digest` and `stmt.app_init_ram_digest`
/// (or call [`verify_continuation_root_zk_with_vk_for_app`]) to bind the target guest application.
pub fn verify_continuation_root_zk_with_vk(
    leaf_verifier_rom_digest: &[u8; 32],
    leaf_verifier_init_ram_digest: &[u8; 32],
    join_verifier_rom_hdr: &CommittedRomHeader,
    join_verifier_init_ram: &SparseInitialRam,
    stmt: &ContinuationStatement,
    root_proof: &CommittedZkProof,
    r1cs: Option<&DualCpuR1cs>,
) -> Result<(), RecursionError> {
    let join_rom_d = committed_rom_digest(join_verifier_rom_hdr);
    let join_ram_d = join_verifier_init_ram.digest(join_verifier_rom_hdr.ram_addr_bits);
    if stmt.is_finalized != 1
        || stmt.total_segments == 0
        || stmt.total_segments > u16::MAX as u64
        || stmt.start_seg_idx != 0
        || stmt.end_seg_idx != stmt.total_segments
        || stmt.start_mpc != 0
        || stmt.final_mpc != 0
        || stmt.next_mpc != 0
        || stmt.start_regs_digest != [0u8; 32]
        || stmt.end_regs_digest != [0u8; 32]
        || stmt.read_prod != [0, 0]
        || stmt.write_prod != [0, 0]
    {
        return Err(RecursionError::Verify(
            "continuation ZK root statement is not canonically finalized over 0..total_segments",
        ));
    }
    if stmt.leaf_verifier_rom_digest != *leaf_verifier_rom_digest
        || stmt.leaf_verifier_init_ram_digest != *leaf_verifier_init_ram_digest
        || stmt.verifier_rom_digest != join_rom_d
        || stmt.verifier_init_ram_digest != join_ram_d
    {
        return Err(RecursionError::Verify(
            "continuation ZK root statement verifier identity mismatch",
        ));
    }
    verify_committed_magnetar_zk_with_rom_header(
        join_verifier_rom_hdr,
        join_verifier_init_ram,
        root_proof,
        r1cs,
    )?;
    if root_proof.public_io_digest() != stmt.digest() {
        return Err(RecursionError::Verify(
            "continuation ZK root proof SYS_COMMIT digest != stmt.digest()",
        ));
    }
    Ok(())
}

/// App-bound $O(1)$ verifier for a finalized 120-bit ZK continuation recursive root proof,
/// checking BOTH the lift/join recursion VKs and `(expected_app_rom_digest, expected_app_init_ram_digest)`.
#[allow(clippy::too_many_arguments)]
pub fn verify_continuation_root_zk_with_vk_for_app(
    leaf_verifier_rom_digest: &[u8; 32],
    leaf_verifier_init_ram_digest: &[u8; 32],
    join_verifier_rom_hdr: &CommittedRomHeader,
    join_verifier_init_ram: &SparseInitialRam,
    expected_app_rom_digest: &[u8; 32],
    expected_app_init_ram_digest: &[u8; 32],
    stmt: &ContinuationStatement,
    root_proof: &CommittedZkProof,
    r1cs: Option<&DualCpuR1cs>,
) -> Result<[u8; 32], RecursionError> {
    if &stmt.app_rom_digest != expected_app_rom_digest {
        return Err(RecursionError::Verify(
            "continuation ZK root statement app_rom_digest mismatch",
        ));
    }
    if &stmt.app_init_ram_digest != expected_app_init_ram_digest {
        return Err(RecursionError::Verify(
            "continuation ZK root statement app_init_ram_digest mismatch",
        ));
    }
    verify_continuation_root_zk_with_vk(
        leaf_verifier_rom_digest,
        leaf_verifier_init_ram_digest,
        join_verifier_rom_hdr,
        join_verifier_init_ram,
        stmt,
        root_proof,
        r1cs,
    )?;
    Ok(stmt.pub_io_digest)
}

/// Host orchestrator bridging multi-segment continuations (`SegmentedProof` /
/// `SegmentedZkProof` generated with tree challenges) into a single $O(1)$-size,
/// $O(1)$-verify recursive root proof using a pair of bare-metal RV64I verifier ELFs:
/// - `lift` (`magnetar-recursion-cont-lift-[zk-]guest`): verifies one app segment + `MemCont` + `RegEndLink`
/// - `join` (`magnetar-recursion-cont-join-[zk-]guest`): verifies `MergeCont` tree merges & `FinalizeCont` + `MemScrub`
pub struct ContinuationRecursiveProver {
    pub lift: RecursiveProver,
    pub join: RecursiveProver,
}

impl ContinuationRecursiveProver {
    /// Load and preprocess both the `lift` and `join` bare-metal RV64I recursion ELFs.
    pub fn from_elf_bytes(
        lift_elf: &[u8],
        join_elf: &[u8],
        max_cycles: usize,
    ) -> Result<Self, RecursionError> {
        let lift = RecursiveProver::from_elf_bytes(lift_elf, max_cycles)?;
        let join = RecursiveProver::from_elf_bytes(join_elf, max_cycles)?;
        Ok(Self { lift, join })
    }

    /// Default bounded concurrency `(leaf_parallel, merge_parallel)`.
    pub fn default_concurrency() -> (usize, usize) {
        RecursiveProver::default_tree_concurrency()
    }

    fn expected_wrap_stmt(
        &self,
        app_rom_digest: [u8; 32],
        app_init_ram_digest: [u8; 32],
        window_log_cycles: u64,
        total_segments: u64,
        global_ch: &MemContChallenges,
        boundary: &crate::continuation::SegmentBoundary,
        ctx_digest: [u8; 32],
        seg_root: [u8; 32],
        read_prod: Gf128,
        write_prod: Gf128,
    ) -> ContinuationStatement {
        let mut pub_io_digest = [0u8; 32];
        if (boundary.seg_idx as u64) + 1 == total_segments {
            for i in 0..4 {
                pub_io_digest[i * 8..(i + 1) * 8]
                    .copy_from_slice(&boundary.end_regs[REG_PUB_IO_0 as usize + i].to_le_bytes());
            }
        }
        ContinuationStatement {
            leaf_verifier_rom_digest: self.lift.verifier_rom_digest,
            leaf_verifier_init_ram_digest: self.lift.verifier_init_ram_digest,
            verifier_rom_digest: self.join.verifier_rom_digest,
            verifier_init_ram_digest: self.join.verifier_init_ram_digest,
            app_rom_digest,
            app_init_ram_digest,
            window_log_cycles,
            total_segments,
            start_seg_idx: boundary.seg_idx as u64,
            end_seg_idx: boundary.seg_idx as u64 + 1,
            start_mpc: boundary.start_mpc,
            final_mpc: boundary.final_mpc,
            next_mpc: boundary.next_mpc,
            is_finalized: 0,
            start_regs_digest: hash_end_regs(&boundary.start_regs),
            end_regs_digest: hash_end_regs(&boundary.end_regs),
            cm_root: leaf_continuation_cm(boundary.seg_idx as u64, &ctx_digest, &seg_root),
            global_ch_digest: hash_mem_cont_challenges(global_ch),
            read_prod: gf128_to_u64x2(read_prod),
            write_prod: gf128_to_u64x2(write_prod),
            pub_io_digest,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn expected_wrap_zk_stmt(
        &self,
        app_rom_digest: [u8; 32],
        app_init_ram_digest: [u8; 32],
        window_log_cycles: u64,
        total_segments: u64,
        global_ch: &MemContChallenges,
        seg: &SegmentZkProof,
    ) -> ContinuationStatement {
        let boundary = &seg.boundary;
        let mut pub_io_digest = [0u8; 32];
        if (boundary.seg_idx as u64) + 1 == total_segments {
            for i in 0..4 {
                pub_io_digest[i * 8..(i + 1) * 8]
                    .copy_from_slice(&boundary.end_regs[REG_PUB_IO_0 as usize + i].to_le_bytes());
            }
        }
        let r_start = crate::continuation::zk_gp_prf_factor(b"read", &seg.start_link_salt);
        let r_end_inv = crate::continuation::zk_gp_prf_factor(b"read", &seg.end_link_salt)
            .inv()
            .unwrap();
        let blinded_read = (seg.mem_cont.read_bus.root_prod * r_start) * r_end_inv;

        let w_start = crate::continuation::zk_gp_prf_factor(b"write", &seg.start_link_salt);
        let w_end_inv = crate::continuation::zk_gp_prf_factor(b"write", &seg.end_link_salt)
            .inv()
            .unwrap();
        let blinded_write = (seg.mem_cont.write_bus.root_prod * w_start) * w_end_inv;

        let start_regs_digest = if boundary.seg_idx == 0 {
            crate::continuation::hash_zk_ring_salt(&seg.start_link_salt)
        } else {
            crate::continuation::hash_salted_boundary_state(
                boundary.start_mpc,
                &boundary.start_regs,
                &seg.start_link_salt,
            )
        };
        let end_regs_digest = if (boundary.seg_idx as u64) + 1 == total_segments {
            crate::continuation::hash_zk_ring_salt(&seg.end_link_salt)
        } else {
            crate::continuation::hash_salted_boundary_state(
                boundary.next_mpc,
                &boundary.end_regs,
                &seg.end_link_salt,
            )
        };

        ContinuationStatement {
            leaf_verifier_rom_digest: self.lift.verifier_rom_digest,
            leaf_verifier_init_ram_digest: self.lift.verifier_init_ram_digest,
            verifier_rom_digest: self.join.verifier_rom_digest,
            verifier_init_ram_digest: self.join.verifier_init_ram_digest,
            app_rom_digest,
            app_init_ram_digest,
            window_log_cycles,
            total_segments,
            start_seg_idx: boundary.seg_idx as u64,
            end_seg_idx: boundary.seg_idx as u64 + 1,
            start_mpc: 0,
            final_mpc: 0,
            next_mpc: 0,
            is_finalized: 0,
            start_regs_digest,
            end_regs_digest,
            cm_root: leaf_continuation_cm(
                boundary.seg_idx as u64,
                &seg.boundary_commitment.digest,
                &seg.proof.commitment.root,
            ),
            global_ch_digest: hash_mem_cont_challenges(global_ch),
            read_prod: gf128_to_u64x2(blinded_read),
            write_prod: gf128_to_u64x2(blinded_write),
            pub_io_digest,
        }
    }

    fn expected_merge_stmt(
        &self,
        left: &ContinuationStatement,
        right: &ContinuationStatement,
    ) -> ContinuationStatement {
        let rp = u64x2_to_gf128(left.read_prod) * u64x2_to_gf128(right.read_prod);
        let wp = u64x2_to_gf128(left.write_prod) * u64x2_to_gf128(right.write_prod);
        ContinuationStatement {
            leaf_verifier_rom_digest: left.leaf_verifier_rom_digest,
            leaf_verifier_init_ram_digest: left.leaf_verifier_init_ram_digest,
            verifier_rom_digest: self.join.verifier_rom_digest,
            verifier_init_ram_digest: self.join.verifier_init_ram_digest,
            app_rom_digest: left.app_rom_digest,
            app_init_ram_digest: left.app_init_ram_digest,
            window_log_cycles: left.window_log_cycles,
            total_segments: left.total_segments,
            start_seg_idx: left.start_seg_idx,
            end_seg_idx: right.end_seg_idx,
            start_mpc: left.start_mpc,
            final_mpc: right.final_mpc,
            next_mpc: right.next_mpc,
            is_finalized: 0,
            start_regs_digest: left.start_regs_digest,
            end_regs_digest: right.end_regs_digest,
            cm_root: node_continuation_cm(&left.cm_root, &right.cm_root),
            global_ch_digest: left.global_ch_digest,
            read_prod: gf128_to_u64x2(rp),
            write_prod: gf128_to_u64x2(wp),
            pub_io_digest: right.pub_io_digest,
        }
    }

    fn expected_finalize_stmt(&self, acc: &ContinuationStatement) -> ContinuationStatement {
        ContinuationStatement {
            leaf_verifier_rom_digest: acc.leaf_verifier_rom_digest,
            leaf_verifier_init_ram_digest: acc.leaf_verifier_init_ram_digest,
            verifier_rom_digest: self.join.verifier_rom_digest,
            verifier_init_ram_digest: self.join.verifier_init_ram_digest,
            app_rom_digest: acc.app_rom_digest,
            app_init_ram_digest: acc.app_init_ram_digest,
            window_log_cycles: acc.window_log_cycles,
            total_segments: acc.total_segments,
            start_seg_idx: 0,
            end_seg_idx: acc.total_segments,
            start_mpc: 0,
            final_mpc: 0,
            next_mpc: 0,
            is_finalized: 1,
            start_regs_digest: [0u8; 32],
            end_regs_digest: [0u8; 32],
            cm_root: acc.cm_root,
            global_ch_digest: acc.global_ch_digest,
            read_prod: [0, 0],
            write_prod: [0, 0],
            pub_io_digest: acc.pub_io_digest,
        }
    }

    fn opt_leaf_vk(&self, needs_leaf: bool) -> Option<(&CommittedRomHeader, &SparseInitialRam)> {
        if needs_leaf {
            Some((
                &self.lift.verifier_committed_rom.header,
                &self.lift.verifier_init_ram,
            ))
        } else {
            None
        }
    }

    /// Execute (dry-run without proving) `WrapContSeg` (`tag = 0`) inside the bare-metal `lift` ELF.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_wrap_cont_seg(
        &self,
        app_rom: &PreprocessedRom,
        app_init_ram_digest: [u8; 32],
        window_log_cycles: u64,
        total_segments: u64,
        global_ch: &MemContChallenges,
        seg: &SegmentProof,
    ) -> Result<(ContinuationStatement, SegmentExecution), RecursionError> {
        let mut hint = encode_wrap_cont_seg_hint(
            &self.lift.verifier_rom_digest,
            &self.lift.verifier_init_ram_digest,
            &self.join.verifier_rom_digest,
            &self.join.verifier_init_ram_digest,
            app_rom,
            &app_init_ram_digest,
            window_log_cycles,
            total_segments,
            global_ch,
            seg,
        );
        let seg_exec = execute_to_halt_auto_pad(
            &self.lift.verifier_rom,
            &self.lift.verifier_init_ram,
            &mut hint,
            self.lift.max_cycles,
        )?;
        let expected_stmt = self.expected_wrap_stmt(
            rom_digest(app_rom),
            app_init_ram_digest,
            window_log_cycles,
            total_segments,
            global_ch,
            &seg.boundary,
            seg.boundary.digest(),
            seg.proof.commitment.root,
            seg.mem_cont.read_bus.root_prod,
            seg.mem_cont.write_bus.root_prod,
        );
        if seg_exec.public_io_digest != expected_stmt.digest() {
            return Err(RecursionError::Verify(
                "guest SYS_COMMIT digest mismatch in wrap_cont_seg",
            ));
        }
        Ok((expected_stmt, seg_exec))
    }

    /// Lift one Non-ZK continuation segment proof (`tag = 0`) into a recursive [`CommittedProof`].
    #[allow(clippy::too_many_arguments)]
    pub fn wrap_cont_seg(
        &self,
        app_rom: &PreprocessedRom,
        app_init_ram_digest: [u8; 32],
        window_log_cycles: u64,
        total_segments: u64,
        global_ch: &MemContChallenges,
        seg: &SegmentProof,
    ) -> Result<(ContinuationStatement, CommittedProof, usize), RecursionError> {
        let (expected_stmt, seg_exec) = self.execute_wrap_cont_seg(
            app_rom,
            app_init_ram_digest,
            window_log_cycles,
            total_segments,
            global_ch,
            seg,
        )?;
        let executed_cycles = seg_exec.trace.executed_cycles;
        let (proof, _) = prove_committed_magnetar_with_rom_commitment(
            &self.lift.verifier_rom,
            Some(&self.lift.verifier_committed_rom),
            seg_exec,
            Some(&self.lift.verifier_r1cs),
        )?;
        Ok((expected_stmt, proof, executed_cycles))
    }

    /// Execute (dry-run without proving) `WrapContSegCommittedRom` (`tag = 6`) inside the bare-metal `lift` ELF.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_wrap_cont_seg_committed_rom(
        &self,
        app_rom_hdr: &CommittedRomHeader,
        app_init_ram_digest: [u8; 32],
        window_log_cycles: u64,
        total_segments: u64,
        global_ch: &MemContChallenges,
        seg: &SegmentProof,
    ) -> Result<(ContinuationStatement, SegmentExecution), RecursionError> {
        let mut hint = encode_wrap_cont_seg_committed_rom_hint(
            &self.lift.verifier_rom_digest,
            &self.lift.verifier_init_ram_digest,
            &self.join.verifier_rom_digest,
            &self.join.verifier_init_ram_digest,
            app_rom_hdr,
            &app_init_ram_digest,
            window_log_cycles,
            total_segments,
            global_ch,
            seg,
        );
        let seg_exec = execute_to_halt_auto_pad(
            &self.lift.verifier_rom,
            &self.lift.verifier_init_ram,
            &mut hint,
            self.lift.max_cycles,
        )?;
        let expected_stmt = self.expected_wrap_stmt(
            committed_rom_digest(app_rom_hdr),
            app_init_ram_digest,
            window_log_cycles,
            total_segments,
            global_ch,
            &seg.boundary,
            seg.boundary.digest(),
            seg.proof.commitment.root,
            seg.mem_cont.read_bus.root_prod,
            seg.mem_cont.write_bus.root_prod,
        );
        if seg_exec.public_io_digest != expected_stmt.digest() {
            return Err(RecursionError::Verify(
                "guest SYS_COMMIT digest mismatch in wrap_cont_seg_committed_rom",
            ));
        }
        Ok((expected_stmt, seg_exec))
    }

    /// Lift one Non-ZK `CommittedRom` continuation segment proof (`tag = 6`) into a recursive [`CommittedProof`].
    #[allow(clippy::too_many_arguments)]
    pub fn wrap_cont_seg_committed_rom(
        &self,
        app_rom_hdr: &CommittedRomHeader,
        app_init_ram_digest: [u8; 32],
        window_log_cycles: u64,
        total_segments: u64,
        global_ch: &MemContChallenges,
        seg: &SegmentProof,
    ) -> Result<(ContinuationStatement, CommittedProof, usize), RecursionError> {
        let (expected_stmt, seg_exec) = self.execute_wrap_cont_seg_committed_rom(
            app_rom_hdr,
            app_init_ram_digest,
            window_log_cycles,
            total_segments,
            global_ch,
            seg,
        )?;
        let executed_cycles = seg_exec.trace.executed_cycles;
        let (proof, _) = prove_committed_magnetar_with_rom_commitment(
            &self.lift.verifier_rom,
            Some(&self.lift.verifier_committed_rom),
            seg_exec,
            Some(&self.lift.verifier_r1cs),
        )?;
        Ok((expected_stmt, proof, executed_cycles))
    }

    /// Execute (dry-run without proving) `MergeCont` (`tag = 1`) inside the bare-metal `join` ELF.
    pub fn execute_merge_cont(
        &self,
        left_stmt: &ContinuationStatement,
        left_proof: &CommittedProof,
        right_stmt: &ContinuationStatement,
        right_proof: &CommittedProof,
    ) -> Result<(ContinuationStatement, SegmentExecution), RecursionError> {
        let needs_leaf = (left_stmt.end_seg_idx - left_stmt.start_seg_idx == 1)
            || (right_stmt.end_seg_idx - right_stmt.start_seg_idx == 1);
        let mut hint = encode_merge_cont_hint(
            &self.join.verifier_committed_rom.header,
            &self.join.verifier_init_ram,
            self.opt_leaf_vk(needs_leaf),
            left_stmt,
            left_proof,
            right_stmt,
            right_proof,
        );
        let seg_exec = execute_to_halt_auto_pad(
            &self.join.verifier_rom,
            &self.join.verifier_init_ram,
            &mut hint,
            self.join.max_cycles,
        )?;
        let expected_stmt = self.expected_merge_stmt(left_stmt, right_stmt);
        if seg_exec.public_io_digest != expected_stmt.digest() {
            return Err(RecursionError::Verify(
                "guest SYS_COMMIT digest mismatch in merge_cont",
            ));
        }
        Ok((expected_stmt, seg_exec))
    }

    /// Merge two contiguous Non-ZK continuation subtrees (`tag = 1`).
    pub fn merge_cont(
        &self,
        left_stmt: &ContinuationStatement,
        left_proof: &CommittedProof,
        right_stmt: &ContinuationStatement,
        right_proof: &CommittedProof,
    ) -> Result<(ContinuationStatement, CommittedProof, usize), RecursionError> {
        let (expected_stmt, seg_exec) =
            self.execute_merge_cont(left_stmt, left_proof, right_stmt, right_proof)?;
        let executed_cycles = seg_exec.trace.executed_cycles;
        let (proof, _) = prove_committed_magnetar_with_rom_commitment(
            &self.join.verifier_rom,
            Some(&self.join.verifier_committed_rom),
            seg_exec,
            Some(&self.join.verifier_r1cs),
        )?;
        Ok((expected_stmt, proof, executed_cycles))
    }

    /// Execute (dry-run without proving) `FinalizeCont` (`tag = 2`) inside the bare-metal `join` ELF.
    pub fn execute_finalize_cont(
        &self,
        acc_stmt: &ContinuationStatement,
        acc_proof: &CommittedProof,
        app_init_ram: &SparseInitialRam,
        ram_addr_bits: usize,
        mem_scrub: &MemScrubProof,
    ) -> Result<(ContinuationStatement, SegmentExecution), RecursionError> {
        let needs_leaf = acc_stmt.end_seg_idx - acc_stmt.start_seg_idx == 1;
        let mut hint = encode_finalize_cont_hint(
            &self.join.verifier_committed_rom.header,
            &self.join.verifier_init_ram,
            self.opt_leaf_vk(needs_leaf),
            acc_stmt,
            acc_proof,
            app_init_ram,
            ram_addr_bits,
            mem_scrub,
        );
        let seg_exec = execute_to_halt_auto_pad(
            &self.join.verifier_rom,
            &self.join.verifier_init_ram,
            &mut hint,
            self.join.max_cycles,
        )?;
        let expected_stmt = self.expected_finalize_stmt(acc_stmt);
        if seg_exec.public_io_digest != expected_stmt.digest() {
            return Err(RecursionError::Verify(
                "guest SYS_COMMIT digest mismatch in finalize_cont",
            ));
        }
        Ok((expected_stmt, seg_exec))
    }

    /// Finalize a Non-ZK continuation accumulator with `MemScrubProof` (`tag = 2`).
    pub fn finalize_cont(
        &self,
        acc_stmt: &ContinuationStatement,
        acc_proof: &CommittedProof,
        app_init_ram: &SparseInitialRam,
        ram_addr_bits: usize,
        mem_scrub: &MemScrubProof,
    ) -> Result<(ContinuationStatement, CommittedProof, usize), RecursionError> {
        let (expected_stmt, seg_exec) = self.execute_finalize_cont(
            acc_stmt,
            acc_proof,
            app_init_ram,
            ram_addr_bits,
            mem_scrub,
        )?;
        let executed_cycles = seg_exec.trace.executed_cycles;
        let (proof, _) = prove_committed_magnetar_with_rom_commitment(
            &self.join.verifier_rom,
            Some(&self.join.verifier_committed_rom),
            seg_exec,
            Some(&self.join.verifier_r1cs),
        )?;
        Ok((expected_stmt, proof, executed_cycles))
    }

    /// Compress an entire $S$-segment tree-challenge [`SegmentedProof`] into one
    /// constant-size, $O(1)$-verifiable recursive root proof with explicit concurrency.
    pub fn compress_continuation_with_concurrency(
        &self,
        app_rom: &PreprocessedRom,
        app_init_ram: &SparseInitialRam,
        seg_proof: &SegmentedProof,
        leaf_parallel: usize,
        merge_parallel: usize,
    ) -> Result<(ContinuationStatement, CommittedProof), RecursionError> {
        let s_count = seg_proof.segments.len();
        if s_count == 0 || s_count > u16::MAX as usize {
            return Err(RecursionError::Verify(
                "invalid segment count for compress_continuation",
            ));
        }
        let app_rom_d = rom_digest(app_rom);
        let app_ram_d = app_init_ram.digest(app_rom.ram_addr_bits);
        let leaf_cms: Vec<[u8; 32]> = seg_proof
            .segments
            .iter()
            .enumerate()
            .map(|(s, seg)| {
                leaf_continuation_cm(s as u64, &seg.boundary.digest(), &seg.proof.commitment.root)
            })
            .collect();
        let cm_root = fold_continuation_cm_tree(&leaf_cms);
        let global_ch = derive_mem_cont_challenges_tree(
            &app_rom_d,
            &app_ram_d,
            s_count as u64,
            &cm_root,
            &seg_proof.mem_scrub.commitment.root,
        );

        let seg_refs: Vec<&SegmentProof> = seg_proof.segments.iter().collect();
        let mut layer: Vec<(ContinuationStatement, CommittedProof)> =
            map_bounded_parallel(seg_refs, leaf_parallel, |seg| -> Result<_, RecursionError> {
                let (st, pr, _) = self.wrap_cont_seg(
                    app_rom,
                    app_ram_d,
                    seg_proof.window_log_cycles as u64,
                    s_count as u64,
                    &global_ch,
                    seg,
                )?;
                Ok((st, pr))
            })?;

        while layer.len() > 1 {
            let mut pairs = Vec::with_capacity(layer.len() / 2);
            let mut carry = None;
            let mut it = layer.into_iter();
            while let Some(left) = it.next() {
                if let Some(right) = it.next() {
                    pairs.push((left, right));
                } else {
                    carry = Some(left);
                }
            }
            let mut next = map_bounded_parallel(
                pairs,
                merge_parallel,
                |(left, right)| -> Result<_, RecursionError> {
                    let (st, pr, _) = self.merge_cont(&left.0, &left.1, &right.0, &right.1)?;
                    Ok((st, pr))
                },
            )?;
            if let Some(odd) = carry {
                next.push(odd);
            }
            layer = next;
        }

        let (acc_stmt, acc_proof) = layer.into_iter().next().unwrap();
        let (final_stmt, final_proof, _) = self.finalize_cont(
            &acc_stmt,
            &acc_proof,
            app_init_ram,
            app_rom.ram_addr_bits,
            &seg_proof.mem_scrub,
        )?;
        Ok((final_stmt, final_proof))
    }

    /// Compress an entire $S$-segment tree-challenge [`SegmentedProof`] into one
    /// constant-size, $O(1)$-verifiable recursive root proof with default concurrency.
    pub fn compress_continuation(
        &self,
        app_rom: &PreprocessedRom,
        app_init_ram: &SparseInitialRam,
        seg_proof: &SegmentedProof,
    ) -> Result<(ContinuationStatement, CommittedProof), RecursionError> {
        let (leaf_par, merge_par) = Self::default_concurrency();
        self.compress_continuation_with_concurrency(
            app_rom,
            app_init_ram,
            seg_proof,
            leaf_par,
            merge_par,
        )
    }

    /// Compress an entire $S$-segment `CommittedRom` tree-challenge [`SegmentedProof`] into one
    /// constant-size, $O(1)$-verifiable recursive root proof (supports >128 KiB apps with O(1) ROM cost).
    pub fn compress_continuation_committed_rom(
        &self,
        app_rom_hdr: &CommittedRomHeader,
        app_init_ram: &SparseInitialRam,
        seg_proof: &SegmentedProof,
        leaf_parallel: usize,
        merge_parallel: usize,
    ) -> Result<(ContinuationStatement, CommittedProof), RecursionError> {
        let s_count = seg_proof.segments.len();
        if s_count == 0 || s_count > u16::MAX as usize {
            return Err(RecursionError::Verify(
                "invalid segment count for compress_continuation_committed_rom",
            ));
        }
        let app_rom_d = committed_rom_digest(app_rom_hdr);
        let app_ram_d = app_init_ram.digest(app_rom_hdr.ram_addr_bits);
        let leaf_cms: Vec<[u8; 32]> = seg_proof
            .segments
            .iter()
            .enumerate()
            .map(|(s, seg)| {
                leaf_continuation_cm(s as u64, &seg.boundary.digest(), &seg.proof.commitment.root)
            })
            .collect();
        let cm_root = fold_continuation_cm_tree(&leaf_cms);
        let global_ch = derive_mem_cont_challenges_tree(
            &app_rom_d,
            &app_ram_d,
            s_count as u64,
            &cm_root,
            &seg_proof.mem_scrub.commitment.root,
        );

        let seg_refs: Vec<&SegmentProof> = seg_proof.segments.iter().collect();
        let mut layer: Vec<(ContinuationStatement, CommittedProof)> =
            map_bounded_parallel(seg_refs, leaf_parallel, |seg| -> Result<_, RecursionError> {
                let (st, pr, _) = self.wrap_cont_seg_committed_rom(
                    app_rom_hdr,
                    app_ram_d,
                    seg_proof.window_log_cycles as u64,
                    s_count as u64,
                    &global_ch,
                    seg,
                )?;
                Ok((st, pr))
            })?;

        while layer.len() > 1 {
            let mut pairs = Vec::with_capacity(layer.len() / 2);
            let mut carry = None;
            let mut it = layer.into_iter();
            while let Some(left) = it.next() {
                if let Some(right) = it.next() {
                    pairs.push((left, right));
                } else {
                    carry = Some(left);
                }
            }
            let mut next = map_bounded_parallel(
                pairs,
                merge_parallel,
                |(left, right)| -> Result<_, RecursionError> {
                    let (st, pr, _) = self.merge_cont(&left.0, &left.1, &right.0, &right.1)?;
                    Ok((st, pr))
                },
            )?;
            if let Some(odd) = carry {
                next.push(odd);
            }
            layer = next;
        }

        let (acc_stmt, acc_proof) = layer.into_iter().next().unwrap();
        let (final_stmt, final_proof, _) = self.finalize_cont(
            &acc_stmt,
            &acc_proof,
            app_init_ram,
            app_rom_hdr.ram_addr_bits,
            &seg_proof.mem_scrub,
        )?;
        Ok((final_stmt, final_proof))
    }

    /// Verify a finalized Non-ZK continuation recursive root proof in $O(1)$ time.
    ///
    /// **Security warning**: Checks the lift/join recursion VKs only; prefer
    /// [`Self::verify_continuation_root_for_app`] to bind the target guest application.
    pub fn verify_continuation_root(
        &self,
        stmt: &ContinuationStatement,
        root_proof: &CommittedProof,
    ) -> Result<(), RecursionError> {
        verify_continuation_root_with_vk(
            &self.lift.verifier_rom_digest,
            &self.lift.verifier_init_ram_digest,
            &self.join.verifier_committed_rom.header,
            &self.join.verifier_init_ram,
            stmt,
            root_proof,
            Some(&self.join.verifier_r1cs),
        )
    }

    /// Verify a finalized Non-ZK continuation recursive root proof against BOTH the lift/join VKs
    /// and `(expected_app_rom_digest, expected_app_init_ram_digest)`.
    pub fn verify_continuation_root_for_app(
        &self,
        expected_app_rom_digest: &[u8; 32],
        expected_app_init_ram_digest: &[u8; 32],
        stmt: &ContinuationStatement,
        root_proof: &CommittedProof,
    ) -> Result<[u8; 32], RecursionError> {
        verify_continuation_root_with_vk_for_app(
            &self.lift.verifier_rom_digest,
            &self.lift.verifier_init_ram_digest,
            &self.join.verifier_committed_rom.header,
            &self.join.verifier_init_ram,
            expected_app_rom_digest,
            expected_app_init_ram_digest,
            stmt,
            root_proof,
            Some(&self.join.verifier_r1cs),
        )
    }

    /// Execute (dry-run without proving) `WrapContSegZk` (`tag = 3`) inside the bare-metal ZK `lift` ELF.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_wrap_cont_seg_zk(
        &self,
        app_rom: &PreprocessedRom,
        app_init_ram_digest: [u8; 32],
        window_log_cycles: u64,
        total_segments: u64,
        global_ch: &MemContChallenges,
        seg: &SegmentZkProof,
    ) -> Result<(ContinuationStatement, SegmentExecution), RecursionError> {
        let mut hint = encode_wrap_cont_seg_zk_hint(
            &self.lift.verifier_rom_digest,
            &self.lift.verifier_init_ram_digest,
            &self.join.verifier_rom_digest,
            &self.join.verifier_init_ram_digest,
            app_rom,
            &app_init_ram_digest,
            window_log_cycles,
            total_segments,
            global_ch,
            seg,
        );
        let seg_exec = execute_to_halt_auto_pad(
            &self.lift.verifier_rom,
            &self.lift.verifier_init_ram,
            &mut hint,
            self.lift.max_cycles,
        )?;
        let expected_stmt = self.expected_wrap_zk_stmt(
            rom_digest(app_rom),
            app_init_ram_digest,
            window_log_cycles,
            total_segments,
            global_ch,
            seg,
        );
        if seg_exec.public_io_digest != expected_stmt.digest() {
            return Err(RecursionError::Verify(
                "guest SYS_COMMIT digest mismatch in wrap_cont_seg_zk",
            ));
        }
        Ok((expected_stmt, seg_exec))
    }

    /// Lift one 120-bit ZK continuation segment proof (`tag = 3`) into a recursive [`CommittedZkProof`].
    #[allow(clippy::too_many_arguments)]
    pub fn wrap_cont_seg_zk(
        &self,
        app_rom: &PreprocessedRom,
        app_init_ram_digest: [u8; 32],
        window_log_cycles: u64,
        total_segments: u64,
        global_ch: &MemContChallenges,
        seg: &SegmentZkProof,
        rng: &mut ZkRng,
    ) -> Result<(ContinuationStatement, CommittedZkProof, usize), RecursionError> {
        let (expected_stmt, seg_exec) = self.execute_wrap_cont_seg_zk(
            app_rom,
            app_init_ram_digest,
            window_log_cycles,
            total_segments,
            global_ch,
            seg,
        )?;
        let executed_cycles = seg_exec.trace.executed_cycles;
        let (proof, _) = prove_committed_magnetar_zk_with_rom_commitment(
            &self.lift.verifier_rom,
            Some(&self.lift.verifier_committed_rom),
            seg_exec,
            Some(&self.lift.verifier_r1cs),
            rng,
        )?;
        Ok((expected_stmt, proof, executed_cycles))
    }

    /// Execute (dry-run without proving) `WrapContSegZkCommittedRom` (`tag = 7`) inside the bare-metal ZK `lift` ELF.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_wrap_cont_seg_zk_committed_rom(
        &self,
        app_rom_hdr: &CommittedRomHeader,
        app_init_ram_digest: [u8; 32],
        window_log_cycles: u64,
        total_segments: u64,
        global_ch: &MemContChallenges,
        seg: &SegmentZkProof,
    ) -> Result<(ContinuationStatement, SegmentExecution), RecursionError> {
        let mut hint = encode_wrap_cont_seg_zk_committed_rom_hint(
            &self.lift.verifier_rom_digest,
            &self.lift.verifier_init_ram_digest,
            &self.join.verifier_rom_digest,
            &self.join.verifier_init_ram_digest,
            app_rom_hdr,
            &app_init_ram_digest,
            window_log_cycles,
            total_segments,
            global_ch,
            seg,
        );
        let seg_exec = execute_to_halt_auto_pad(
            &self.lift.verifier_rom,
            &self.lift.verifier_init_ram,
            &mut hint,
            self.lift.max_cycles,
        )?;
        let expected_stmt = self.expected_wrap_zk_stmt(
            committed_rom_digest(app_rom_hdr),
            app_init_ram_digest,
            window_log_cycles,
            total_segments,
            global_ch,
            seg,
        );
        if seg_exec.public_io_digest != expected_stmt.digest() {
            return Err(RecursionError::Verify(
                "guest SYS_COMMIT digest mismatch in wrap_cont_seg_zk_committed_rom",
            ));
        }
        Ok((expected_stmt, seg_exec))
    }

    /// Lift one 120-bit ZK `CommittedRom` continuation segment proof (`tag = 7`) into a recursive [`CommittedZkProof`].
    #[allow(clippy::too_many_arguments)]
    pub fn wrap_cont_seg_zk_committed_rom(
        &self,
        app_rom_hdr: &CommittedRomHeader,
        app_init_ram_digest: [u8; 32],
        window_log_cycles: u64,
        total_segments: u64,
        global_ch: &MemContChallenges,
        seg: &SegmentZkProof,
        rng: &mut ZkRng,
    ) -> Result<(ContinuationStatement, CommittedZkProof, usize), RecursionError> {
        let (expected_stmt, seg_exec) = self.execute_wrap_cont_seg_zk_committed_rom(
            app_rom_hdr,
            app_init_ram_digest,
            window_log_cycles,
            total_segments,
            global_ch,
            seg,
        )?;
        let executed_cycles = seg_exec.trace.executed_cycles;
        let (proof, _) = prove_committed_magnetar_zk_with_rom_commitment(
            &self.lift.verifier_rom,
            Some(&self.lift.verifier_committed_rom),
            seg_exec,
            Some(&self.lift.verifier_r1cs),
            rng,
        )?;
        Ok((expected_stmt, proof, executed_cycles))
    }

    /// Execute (dry-run without proving) `MergeContZk` (`tag = 4`) inside the bare-metal ZK `join` ELF.
    pub fn execute_merge_cont_zk(
        &self,
        left_stmt: &ContinuationStatement,
        left_proof: &CommittedZkProof,
        right_stmt: &ContinuationStatement,
        right_proof: &CommittedZkProof,
    ) -> Result<(ContinuationStatement, SegmentExecution), RecursionError> {
        let needs_leaf = (left_stmt.end_seg_idx - left_stmt.start_seg_idx == 1)
            || (right_stmt.end_seg_idx - right_stmt.start_seg_idx == 1);
        let mut hint = encode_merge_cont_zk_hint(
            &self.join.verifier_committed_rom.header,
            &self.join.verifier_init_ram,
            self.opt_leaf_vk(needs_leaf),
            left_stmt,
            left_proof,
            right_stmt,
            right_proof,
        );
        let seg_exec = execute_to_halt_auto_pad(
            &self.join.verifier_rom,
            &self.join.verifier_init_ram,
            &mut hint,
            self.join.max_cycles,
        )?;
        let expected_stmt = self.expected_merge_stmt(left_stmt, right_stmt);
        if seg_exec.public_io_digest != expected_stmt.digest() {
            return Err(RecursionError::Verify(
                "guest SYS_COMMIT digest mismatch in merge_cont_zk",
            ));
        }
        Ok((expected_stmt, seg_exec))
    }

    /// Merge two contiguous 120-bit ZK continuation subtrees (`tag = 4`).
    pub fn merge_cont_zk(
        &self,
        left_stmt: &ContinuationStatement,
        left_proof: &CommittedZkProof,
        right_stmt: &ContinuationStatement,
        right_proof: &CommittedZkProof,
        rng: &mut ZkRng,
    ) -> Result<(ContinuationStatement, CommittedZkProof, usize), RecursionError> {
        let (expected_stmt, seg_exec) =
            self.execute_merge_cont_zk(left_stmt, left_proof, right_stmt, right_proof)?;
        let executed_cycles = seg_exec.trace.executed_cycles;
        let (proof, _) = prove_committed_magnetar_zk_with_rom_commitment(
            &self.join.verifier_rom,
            Some(&self.join.verifier_committed_rom),
            seg_exec,
            Some(&self.join.verifier_r1cs),
            rng,
        )?;
        Ok((expected_stmt, proof, executed_cycles))
    }

    /// Execute (dry-run without proving) `FinalizeContZk` (`tag = 5`) inside the bare-metal ZK `join` ELF.
    pub fn execute_finalize_cont_zk(
        &self,
        acc_stmt: &ContinuationStatement,
        acc_proof: &CommittedZkProof,
        app_init_ram: &SparseInitialRam,
        ram_addr_bits: usize,
        mem_scrub: &MemScrubZkProof,
    ) -> Result<(ContinuationStatement, SegmentExecution), RecursionError> {
        let needs_leaf = acc_stmt.end_seg_idx - acc_stmt.start_seg_idx == 1;
        let mut hint = encode_finalize_cont_zk_hint(
            &self.join.verifier_committed_rom.header,
            &self.join.verifier_init_ram,
            self.opt_leaf_vk(needs_leaf),
            acc_stmt,
            acc_proof,
            app_init_ram,
            ram_addr_bits,
            mem_scrub,
        );
        let seg_exec = execute_to_halt_auto_pad(
            &self.join.verifier_rom,
            &self.join.verifier_init_ram,
            &mut hint,
            self.join.max_cycles,
        )?;
        let expected_stmt = self.expected_finalize_stmt(acc_stmt);
        if seg_exec.public_io_digest != expected_stmt.digest() {
            return Err(RecursionError::Verify(
                "guest SYS_COMMIT digest mismatch in finalize_cont_zk",
            ));
        }
        Ok((expected_stmt, seg_exec))
    }

    /// Finalize a 120-bit ZK continuation accumulator with `MemScrubZkProof` (`tag = 5`).
    pub fn finalize_cont_zk(
        &self,
        acc_stmt: &ContinuationStatement,
        acc_proof: &CommittedZkProof,
        app_init_ram: &SparseInitialRam,
        ram_addr_bits: usize,
        mem_scrub: &MemScrubZkProof,
        rng: &mut ZkRng,
    ) -> Result<(ContinuationStatement, CommittedZkProof, usize), RecursionError> {
        let (expected_stmt, seg_exec) = self.execute_finalize_cont_zk(
            acc_stmt,
            acc_proof,
            app_init_ram,
            ram_addr_bits,
            mem_scrub,
        )?;
        let executed_cycles = seg_exec.trace.executed_cycles;
        let (proof, _) = prove_committed_magnetar_zk_with_rom_commitment(
            &self.join.verifier_rom,
            Some(&self.join.verifier_committed_rom),
            seg_exec,
            Some(&self.join.verifier_r1cs),
            rng,
        )?;
        Ok((expected_stmt, proof, executed_cycles))
    }

    /// Compress an entire $S$-segment tree-challenge 120-bit ZK [`SegmentedZkProof`] into one
    /// constant-size, $O(1)$-verifiable 120-bit ZK recursive root proof with explicit concurrency.
    pub fn compress_continuation_zk_with_concurrency(
        &self,
        app_rom: &PreprocessedRom,
        app_init_ram: &SparseInitialRam,
        seg_proof: &SegmentedZkProof,
        rng: &mut ZkRng,
        leaf_parallel: usize,
        merge_parallel: usize,
    ) -> Result<(ContinuationStatement, CommittedZkProof), RecursionError> {
        let s_count = seg_proof.segments.len();
        if s_count == 0 || s_count > u16::MAX as usize {
            return Err(RecursionError::Verify(
                "invalid segment count for compress_continuation_zk",
            ));
        }
        let app_rom_d = rom_digest(app_rom);
        let app_ram_d = app_init_ram.digest(app_rom.ram_addr_bits);
        let leaf_cms: Vec<[u8; 32]> = seg_proof
            .segments
            .iter()
            .enumerate()
            .map(|(s, seg)| {
                leaf_continuation_cm(
                    s as u64,
                    &seg.boundary_commitment.digest,
                    &seg.proof.commitment.root,
                )
            })
            .collect();
        let cm_root = fold_continuation_cm_tree(&leaf_cms);
        let global_ch = derive_mem_cont_challenges_tree(
            &app_rom_d,
            &app_ram_d,
            s_count as u64,
            &cm_root,
            &seg_proof.mem_scrub.commitment.root,
        );

        let leaf_jobs: Vec<(&SegmentZkProof, ZkRng)> = seg_proof
            .segments
            .iter()
            .map(|seg| (seg, rng.fork_child()))
            .collect();
        let mut layer: Vec<(ContinuationStatement, CommittedZkProof)> = map_bounded_parallel(
            leaf_jobs,
            leaf_parallel,
            |(seg, mut child_rng)| -> Result<_, RecursionError> {
                let (st, pr, _) = self.wrap_cont_seg_zk(
                    app_rom,
                    app_ram_d,
                    seg_proof.window_log_cycles as u64,
                    s_count as u64,
                    &global_ch,
                    seg,
                    &mut child_rng,
                )?;
                Ok((st, pr))
            },
        )?;

        while layer.len() > 1 {
            let mut pair_jobs = Vec::with_capacity(layer.len() / 2);
            let mut carry = None;
            let mut it = layer.into_iter();
            while let Some(left) = it.next() {
                if let Some(right) = it.next() {
                    pair_jobs.push((left, right, rng.fork_child()));
                } else {
                    carry = Some(left);
                }
            }
            let mut next = map_bounded_parallel(
                pair_jobs,
                merge_parallel,
                |(left, right, mut child_rng)| -> Result<_, RecursionError> {
                    let (st, pr, _) = self.merge_cont_zk(
                        &left.0,
                        &left.1,
                        &right.0,
                        &right.1,
                        &mut child_rng,
                    )?;
                    Ok((st, pr))
                },
            )?;
            if let Some(odd) = carry {
                next.push(odd);
            }
            layer = next;
        }

        let (acc_stmt, acc_proof) = layer.into_iter().next().unwrap();
        let mut fin_rng = rng.fork_child();
        let (final_stmt, final_proof, _) = self.finalize_cont_zk(
            &acc_stmt,
            &acc_proof,
            app_init_ram,
            app_rom.ram_addr_bits,
            &seg_proof.mem_scrub,
            &mut fin_rng,
        )?;
        Ok((final_stmt, final_proof))
    }

    /// Compress an entire $S$-segment tree-challenge 120-bit ZK [`SegmentedZkProof`] into one
    /// constant-size, $O(1)$-verifiable 120-bit ZK recursive root proof with default concurrency.
    pub fn compress_continuation_zk(
        &self,
        app_rom: &PreprocessedRom,
        app_init_ram: &SparseInitialRam,
        seg_proof: &SegmentedZkProof,
        rng: &mut ZkRng,
    ) -> Result<(ContinuationStatement, CommittedZkProof), RecursionError> {
        let (leaf_par, merge_par) = Self::default_concurrency();
        self.compress_continuation_zk_with_concurrency(
            app_rom,
            app_init_ram,
            seg_proof,
            rng,
            leaf_par,
            merge_par,
        )
    }

    /// Compress an entire $S$-segment `CommittedRom` tree-challenge 120-bit ZK [`SegmentedZkProof`] into one
    /// constant-size, $O(1)$-verifiable 120-bit ZK recursive root proof.
    pub fn compress_continuation_zk_committed_rom(
        &self,
        app_rom_hdr: &CommittedRomHeader,
        app_init_ram: &SparseInitialRam,
        seg_proof: &SegmentedZkProof,
        rng: &mut ZkRng,
        leaf_parallel: usize,
        merge_parallel: usize,
    ) -> Result<(ContinuationStatement, CommittedZkProof), RecursionError> {
        let s_count = seg_proof.segments.len();
        if s_count == 0 || s_count > u16::MAX as usize {
            return Err(RecursionError::Verify(
                "invalid segment count for compress_continuation_zk_committed_rom",
            ));
        }
        let app_rom_d = committed_rom_digest(app_rom_hdr);
        let app_ram_d = app_init_ram.digest(app_rom_hdr.ram_addr_bits);
        let leaf_cms: Vec<[u8; 32]> = seg_proof
            .segments
            .iter()
            .enumerate()
            .map(|(s, seg)| {
                leaf_continuation_cm(
                    s as u64,
                    &seg.boundary_commitment.digest,
                    &seg.proof.commitment.root,
                )
            })
            .collect();
        let cm_root = fold_continuation_cm_tree(&leaf_cms);
        let global_ch = derive_mem_cont_challenges_tree(
            &app_rom_d,
            &app_ram_d,
            s_count as u64,
            &cm_root,
            &seg_proof.mem_scrub.commitment.root,
        );

        let leaf_jobs: Vec<(&SegmentZkProof, ZkRng)> = seg_proof
            .segments
            .iter()
            .map(|seg| (seg, rng.fork_child()))
            .collect();
        let mut layer: Vec<(ContinuationStatement, CommittedZkProof)> = map_bounded_parallel(
            leaf_jobs,
            leaf_parallel,
            |(seg, mut child_rng)| -> Result<_, RecursionError> {
                let (st, pr, _) = self.wrap_cont_seg_zk_committed_rom(
                    app_rom_hdr,
                    app_ram_d,
                    seg_proof.window_log_cycles as u64,
                    s_count as u64,
                    &global_ch,
                    seg,
                    &mut child_rng,
                )?;
                Ok((st, pr))
            },
        )?;

        while layer.len() > 1 {
            let mut pair_jobs = Vec::with_capacity(layer.len() / 2);
            let mut carry = None;
            let mut it = layer.into_iter();
            while let Some(left) = it.next() {
                if let Some(right) = it.next() {
                    pair_jobs.push((left, right, rng.fork_child()));
                } else {
                    carry = Some(left);
                }
            }
            let mut next = map_bounded_parallel(
                pair_jobs,
                merge_parallel,
                |(left, right, mut child_rng)| -> Result<_, RecursionError> {
                    let (st, pr, _) = self.merge_cont_zk(
                        &left.0,
                        &left.1,
                        &right.0,
                        &right.1,
                        &mut child_rng,
                    )?;
                    Ok((st, pr))
                },
            )?;
            if let Some(odd) = carry {
                next.push(odd);
            }
            layer = next;
        }

        let (acc_stmt, acc_proof) = layer.into_iter().next().unwrap();
        let mut fin_rng = rng.fork_child();
        let (final_stmt, final_proof, _) = self.finalize_cont_zk(
            &acc_stmt,
            &acc_proof,
            app_init_ram,
            app_rom_hdr.ram_addr_bits,
            &seg_proof.mem_scrub,
            &mut fin_rng,
        )?;
        Ok((final_stmt, final_proof))
    }

    /// Verify a finalized 120-bit ZK continuation recursive root proof in $O(1)$ time.
    ///
    /// **Security warning**: Checks the lift/join recursion VKs only; prefer
    /// [`Self::verify_continuation_root_zk_for_app`] to bind the target guest application.
    pub fn verify_continuation_root_zk(
        &self,
        stmt: &ContinuationStatement,
        root_proof: &CommittedZkProof,
    ) -> Result<(), RecursionError> {
        verify_continuation_root_zk_with_vk(
            &self.lift.verifier_rom_digest,
            &self.lift.verifier_init_ram_digest,
            &self.join.verifier_committed_rom.header,
            &self.join.verifier_init_ram,
            stmt,
            root_proof,
            Some(&self.join.verifier_r1cs),
        )
    }

    /// Verify a finalized 120-bit ZK continuation recursive root proof against BOTH the lift/join VKs
    /// and `(expected_app_rom_digest, expected_app_init_ram_digest)`.
    pub fn verify_continuation_root_zk_for_app(
        &self,
        expected_app_rom_digest: &[u8; 32],
        expected_app_init_ram_digest: &[u8; 32],
        stmt: &ContinuationStatement,
        root_proof: &CommittedZkProof,
    ) -> Result<[u8; 32], RecursionError> {
        verify_continuation_root_zk_with_vk_for_app(
            &self.lift.verifier_rom_digest,
            &self.lift.verifier_init_ram_digest,
            &self.join.verifier_committed_rom.header,
            &self.join.verifier_init_ram,
            expected_app_rom_digest,
            expected_app_init_ram_digest,
            stmt,
            root_proof,
            Some(&self.join.verifier_r1cs),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rv64i::{execute_to_halt_auto_pad, preprocess_rv64i, HintTape};
    use magnetar_spec::syscall::{SYS_COMMIT, SYS_HINT};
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
    fn committed_zk_proof_hides_private_regs_and_rejects_tamper() {
        let rom_base = 0x1000u64;
        let ram_base = 0x8000_0000u64;
        let prog = vec![
            // x5 = ram_base
            enc(Op::Lui, 5, 0, 0, -0x8000_0000i64, 0),
            enc(Op::Slli, 5, 5, 0, 0, 32),
            enc(Op::Srli, 5, 5, 0, 0, 32),
            // x20 = secret hint (never committed!)
            enc(Op::Addi, 17, 0, 0, SYS_HINT as i64, 0),
            enc(Op::Ecall, 0, 0, 0, 0, 0),
            enc(Op::Add, 20, 10, 0, 0, 0),
            // Write public output = 0x0234 into ram_base[0], 0 elsewhere, independent of secret
            enc(Op::Addi, 6, 0, 0, 0x0234, 0),
            enc(Op::Sd, 0, 5, 6, 0, 0),
            enc(Op::Sd, 0, 5, 0, 8, 0),
            enc(Op::Sd, 0, 5, 0, 16, 0),
            enc(Op::Sd, 0, 5, 0, 24, 0),
            // SYS_COMMIT(ram_base) -> writes x36..x39
            enc(Op::Add, 10, 5, 0, 0, 0),
            enc(Op::Addi, 17, 0, 0, SYS_COMMIT as i64, 0),
            enc(Op::Ecall, 0, 0, 0, 0, 0),
            enc(Op::Addi, 17, 0, 0, 93, 0),
            enc(Op::Ecall, 0, 0, 0, 0, 0),
        ];
        let cfg = MachineConfig {
            entry: rom_base,
            rom_base,
            ram_base,
            ram_size: 1 << 19,
            stack_top: ram_base + (1 << 19),
            max_cycles: 512,
        };
        let rom = preprocess_rv64i(&ProgramImage::new(rom_base, prog), &cfg, 16).unwrap();
        let crom = CommittedRom::from_rom(&rom).unwrap();
        let init = SparseInitialRam::new();

        let mut hint = HintTape::new(vec![0xdead_beef_cafe_babe]);
        let seg_exec = execute_to_halt_auto_pad(&rom, &init, &mut hint, 256).unwrap();
        assert_eq!(seg_exec.end_regs[20], 0xdead_beef_cafe_babe);
        assert_eq!(seg_exec.end_regs[REG_PUB_IO_0 as usize], 0x0234);

        let mut rng = ZkRng::from_seed([0x7Au8; 32]);
        let (czk, _) =
            prove_committed_magnetar_zk_with_rom_commitment(&rom, Some(&crom), seg_exec, None, &mut rng)
                .unwrap();
        assert_eq!(czk.pub_out_words, [0x0234, 0, 0, 0]);
        verify_committed_magnetar_zk_with_rom_header(&crom.header, &init, &czk, None)
            .expect("CommittedZkProof MUST verify");

        // Tamper pub_out_words -> rejected!
        let mut bad_pub = czk.clone();
        bad_pub.pub_out_words[0] ^= 1;
        assert!(verify_committed_magnetar_zk_with_rom_header(&crom.header, &init, &bad_pub, None).is_err());

        // Tamper reg_end_link -> rejected!
        let mut bad_link = czk;
        bad_link.reg_end_link.wa_eval += Gf128::ONE;
        assert!(verify_committed_magnetar_zk_with_rom_header(&crom.header, &init, &bad_link, None).is_err());

        // Single-call public-IO ZK helpers (`prove_single_segment_with_hints_zk` / `verify_single_segment_zk`).
        let mut hint2 = HintTape::new(vec![0x1122_3344_5566_7788]);
        let mut rng2 = ZkRng::from_seed([0x7Bu8; 32]);
        let (single_zk, _) =
            prove_single_segment_with_hints_zk(&rom, &init, &mut hint2, 256, None, &mut rng2)
                .unwrap();
        let mut expected_digest = [0u8; 32];
        expected_digest[..8].copy_from_slice(&0x0234u64.to_le_bytes());
        assert_eq!(single_zk.public_io_digest(), expected_digest);
        verify_single_segment_zk(&rom, &init, &expected_digest, &single_zk, None)
            .expect("single-segment public-IO ZK proof must verify");

        // Wrong expected public_io_digest -> rejected!
        let mut wrong_digest = expected_digest;
        wrong_digest[0] ^= 0x01;
        assert!(verify_single_segment_zk(&rom, &init, &wrong_digest, &single_zk, None).is_err());
    }

    #[test]
    fn recursive_prover_is_send_sync_and_bounded_parallel_preserves_order_and_cap() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<RecursiveProver>();

        let active = AtomicUsize::new(0);
        let peak = AtomicUsize::new(0);
        let items: Vec<usize> = (0..16).collect();
        let out: Vec<usize> = map_bounded_parallel(items, 3, |x| -> Result<usize, &'static str> {
            let cur = active.fetch_add(1, Ordering::SeqCst) + 1;
            peak.fetch_max(cur, Ordering::SeqCst);
            std::thread::sleep(std::time::Duration::from_millis((x % 4) as u64 + 1));
            active.fetch_sub(1, Ordering::SeqCst);
            Ok(x * 10 + 7)
        })
        .unwrap();
        assert_eq!(out, (0..16).map(|x| x * 10 + 7).collect::<Vec<_>>());
        assert!(peak.load(Ordering::SeqCst) <= 3);

        // Deterministic ZkRng::fork_child under parallel vs sequential execution.
        let mut rng_seq = ZkRng::from_seed([0x55u8; 32]);
        let jobs_seq: Vec<(usize, ZkRng)> = (0..8).map(|i| (i, rng_seq.fork_child())).collect();
        let seq_out = map_bounded_parallel(jobs_seq, 1, |(i, mut r)| -> Result<u64, ()> {
            Ok(r.next_u64() ^ (i as u64))
        })
        .unwrap();

        let mut rng_par = ZkRng::from_seed([0x55u8; 32]);
        let jobs_par: Vec<(usize, ZkRng)> = (0..8).map(|i| (i, rng_par.fork_child())).collect();
        let par_out = map_bounded_parallel(jobs_par, 4, |(i, mut r)| -> Result<u64, ()> {
            Ok(r.next_u64() ^ (i as u64))
        })
        .unwrap();
        assert_eq!(seq_out, par_out);

        // Error propagation + early abort.
        let err = map_bounded_parallel((0..12).collect(), 3, |x| -> Result<usize, usize> {
            if x == 4 {
                Err(404)
            } else {
                Ok(x)
            }
        });
        assert_eq!(err, Err(404));
    }
}
