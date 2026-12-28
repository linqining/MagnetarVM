//! `eth-act/ere`-compatible unified `zkVM` interface adapter for **MagnetarVM**.
//!
//! Mirrors the core traits and telemetry reports of Ethereum ACT's `ere` framework
//! (`zkvm-interface` / `ere-prover-core` / `ere-verifier-core`):
//! - [`Input`], [`PublicValues`], [`ProverResourceType`],
//! - [`ProgramExecutionReport`] (including inclusive `region_cycles` across L1 consensus phases
//!   and hardware coprocessor event counts),
//! - [`ProgramProvingReport`],
//! - [`zkVMProver`] (`MagnetarEreProver`) & [`zkVMVerifier`] (`MagnetarEreVerifier`),
//! supporting:
//!   1. `SingleShotZk` (120-bit HVZK with `CommittedRom`),
//!   2. `SegmentedContinuationsZk` (multi-segment continuations with `128 MiB` sparse RAM),
//!   3. `EthproofsOnChainPqEvm` (`< 120 KiB` Profile A `>131.5-bit` Grover post-quantum
//!      binary-field EVM proof — well under the Ethproofs M2 `<= 300 KiB` ceiling, zero BN254).

#![allow(non_camel_case_types, dead_code)]

use magnetar_fast::{
    continuation::{
        derive_mem_cont_challenges_tree, fold_continuation_cm_tree, leaf_continuation_cm,
    },
    elf::{load_elf64_riscv, ElfSymbol},
    evm_compress::{
        compress_committed_zk_for_evm, universal_evm_circuit, verify_evm_proof, MagnetarEvmProof,
    },
    guest_wire::encode_committed_zk_proof,
    keccak_pcs::{BASEFOLD_DEFAULT_POW_BITS, BASEFOLD_PROFILE_A_QUERIES},
    magnetar::{committed_rom_digest, CommittedRom, CommittedRomHeader},
    rng::ZkRng,
    rv64i::{execute_to_halt_auto_pad, PreprocessedRom},
    sparse_ram::SparseInitialRam,
};
use magnetar_sdk::{
    evm::EvmSettlementBundle, ContinuationRecursiveClient, ContinuationVerifyingKey, ProofBundle,
    ProofKind, ProverClient, ProvingKey, PublicOutputs, SdkError, StdinBuilder,
};
use std::{
    path::Path,
    time::{Duration, Instant},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProverResourceType {
    Cpu,
    Gpu,
    Network,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PublicValues(pub Vec<u8>);

impl PublicValues {
    pub fn as_slice(&self) -> &[u8] {
        &self.0
    }
}

/// Unified host-to-guest private input stream matching `eth-act/ere`'s `Input` builder.
#[derive(Clone, Debug, Default)]
pub struct Input {
    stdin: StdinBuilder,
}

impl Input {
    pub fn new() -> Self {
        Self {
            stdin: StdinBuilder::new(),
        }
    }

    pub fn write_bytes(&mut self, bytes: &[u8]) -> &mut Self {
        self.stdin.write_bytes(bytes);
        self
    }

    pub fn write_u64(&mut self, word: u64) -> &mut Self {
        self.stdin.write_u64(word);
        self
    }

    pub fn write_u64_slice(&mut self, words: &[u64]) -> &mut Self {
        for &w in words {
            self.stdin.write_u64(w);
        }
        self
    }

    pub fn stdin(&self) -> &StdinBuilder {
        &self.stdin
    }
}

#[derive(Clone, Debug)]
pub struct ProgramExecutionReport {
    pub total_num_cycles: u64,
    pub padded_num_cycles: u64,
    pub region_cycles: Vec<(String, u64)>,
    pub active_ram_words: usize,
    pub ram_addr_bits: usize,
    pub keccak_permutations: usize,
    pub sha256_compressions: usize,
    pub uint256_modmuls: usize,
    pub muldiv_ops: usize,
    pub execution_duration: Duration,
}

#[derive(Clone, Debug)]
pub struct ProgramProvingReport {
    pub proving_time: Duration,
    pub proof_size_bytes: usize,
    pub num_segments: usize,
    pub mode_label: &'static str,
}

#[derive(Debug)]
pub enum EreError {
    Sdk(SdkError),
    Verify(String),
}

impl std::fmt::Display for EreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Sdk(e) => write!(f, "Magnetar SDK error: {e}"),
            Self::Verify(msg) => write!(f, "Magnetar verification error: {msg}"),
        }
    }
}

impl std::error::Error for EreError {}

impl From<SdkError> for EreError {
    fn from(e: SdkError) -> Self {
        Self::Sdk(e)
    }
}

/// Core prover trait mirroring `ere_prover_core::zkVMProver`.
pub trait zkVMProver {
    fn execute(&self, input: &Input) -> Result<(PublicValues, ProgramExecutionReport), EreError>;

    fn prove(
        &self,
        input: &Input,
    ) -> Result<(PublicValues, Vec<u8>, ProgramProvingReport), EreError>;

    fn program_vk(&self) -> MagnetarProgramVk;
}

/// Lightweight standalone verifier trait mirroring `ere_verifier_core::zkVMVerifier`.
pub trait zkVMVerifier {
    fn verify(&self, proof: &[u8]) -> Result<PublicValues, EreError>;
}

#[derive(Clone, Copy, Debug)]
pub enum MagnetarProofMode {
    /// Single-shot 120-bit HVZK BaseFold+Sumcheck proof (`CommittedRom`).
    SingleShotZk,
    /// Multi-segment parallel continuations 120-bit HVZK proof (`SegmentedZkTree`).
    SegmentedContinuationsZk { window_log_cycles: usize },
    /// End-to-end 120-bit HVZK + Profile A (`>131.5-bit` Grover PQ, zero BN254) binary-field
    /// EVM calldata compression (`~116 KiB <= 300 KiB` Ethproofs M2 target).
    EthproofsOnChainPqEvm,
    /// Multi-segment 120-bit HVZK continuations -> Bare-Metal RV64 (`128 MiB` sparse RAM)
    /// `Lift-ZK` + `Merge/Finalize-ZK` (`MemScrubZk`) full-tree recursion -> Profile A
    /// Post-Quantum Binary-Field EVM calldata (`~116–119 KiB <= 300 KiB`, zero BN254).
    EthproofsContinuationRecursivePqEvm { window_log_cycles: usize },
}

impl MagnetarProofMode {
    pub fn label(&self) -> &'static str {
        match self {
            Self::SingleShotZk => "SingleShotZk (120b HVZK)",
            Self::SegmentedContinuationsZk { .. } => "SegmentedContinuationsZk (120b HVZK)",
            Self::EthproofsOnChainPqEvm => "EthproofsOnChainPqEvm (>131.5b Grover PQ, 0 BN254)",
            Self::EthproofsContinuationRecursivePqEvm { .. } => {
                "EthproofsContinuationRecursivePqEvm (Seg->RV64 Tree->PQ EVM)"
            }
        }
    }
}

const PROOF_TAG_BUNDLE_BINCODE: u8 = 0x01;
const PROOF_TAG_PQ_EVM_CALLDATA: u8 = 0x02;

/// Succinct program verifying key (`MagnetarProgramVk`) consumable by [`MagnetarEreVerifier`].
#[derive(Clone)]
pub struct MagnetarProgramVk {
    pub evm_vk_root: [u8; 32],
    pub app_rom_digest: [u8; 32],
    pub app_ram_digest: [u8; 32],
    pub rom_header: CommittedRomHeader,
    pub initial_ram: SparseInitialRam,
}

pub struct MagnetarEreProver {
    client: ProverClient,
    pk: ProvingKey,
    committed_rom: CommittedRom,
    cont_rec: Option<(ContinuationRecursiveClient, ContinuationVerifyingKey)>,
    vk: MagnetarProgramVk,
    ram_addr_bits: usize,
    max_cycles: usize,
    mode: MagnetarProofMode,
    resource: ProverResourceType,
    mpc_to_pc: Vec<u64>,
    symbols: Vec<ElfSymbol>,
}

impl MagnetarEreProver {
    pub fn new(
        elf_bytes: &[u8],
        ram_addr_bits: usize,
        max_cycles: usize,
        mode: MagnetarProofMode,
        resource: ProverResourceType,
    ) -> Result<Self, EreError> {
        let loaded = load_elf64_riscv(elf_bytes, ram_addr_bits).map_err(SdkError::Elf)?;
        let client = ProverClient::new();
        let (pk, sdk_vk) = client.setup_elf_with_ram_bits(elf_bytes, ram_addr_bits)?;
        let committed_rom = CommittedRom::from_rom(pk.rom()).map_err(SdkError::Magnetar)?;
        let app_rom_digest = committed_rom_digest(&committed_rom.header);
        let app_ram_digest = sdk_vk.initial_ram_digest();
        let evm_vk_root = universal_evm_circuit().vk_root();
        let mpc_to_pc = build_mpc_to_pc_map(pk.rom());

        let vk = MagnetarProgramVk {
            evm_vk_root,
            app_rom_digest,
            app_ram_digest,
            rom_header: committed_rom.header.clone(),
            initial_ram: pk.initial_ram().clone(),
        };

        let lift_candidates = [
            "crates/magnetar-recursion-guest/target/riscv64i-unknown-none-elf/release/magnetar-recursion-cont-lift-zk-guest",
            "../../../crates/magnetar-recursion-guest/target/riscv64i-unknown-none-elf/release/magnetar-recursion-cont-lift-zk-guest",
        ];
        let join_candidates = [
            "crates/magnetar-recursion-guest/target/riscv64i-unknown-none-elf/release/magnetar-recursion-cont-join-zk-guest",
            "../../../crates/magnetar-recursion-guest/target/riscv64i-unknown-none-elf/release/magnetar-recursion-cont-join-zk-guest",
        ];
        let cont_rec = if let (Some(lp), Some(jp)) = (
            lift_candidates.iter().map(Path::new).find(|p| p.exists()),
            join_candidates.iter().map(Path::new).find(|p| p.exists()),
        ) {
            let lift_elf = std::fs::read(lp).expect("read cont-lift-zk ELF");
            let join_elf = std::fs::read(jp).expect("read cont-join-zk ELF");
            let rec_client =
                client.setup_continuation_recursive_elfs(&lift_elf, &join_elf, 1 << 27)?;
            let cvk = rec_client.verifying_key();
            Some((rec_client, cvk))
        } else {
            None
        };

        let resource = match resource {
            ProverResourceType::Gpu if magnetar_fast::gpu::device_name().is_none() => {
                ProverResourceType::Cpu
            }
            other => other,
        };
        Ok(Self {
            client,
            pk,
            committed_rom,
            cont_rec,
            vk,
            ram_addr_bits,
            max_cycles,
            mode,
            resource,
            mpc_to_pc,
            symbols: loaded.symbols,
        })
    }

    pub fn with_mode(&self, mode: MagnetarProofMode) -> MagnetarEreProverView<'_> {
        MagnetarEreProverView { prover: self, mode }
    }

    pub fn resource(&self) -> ProverResourceType {
        self.resource
    }

    fn compute_region_cycles(&self, mpc_trace: &[u32], active_cycles: usize) -> Vec<(String, u64)> {
        let find_first_cycle = |needle: &str| -> Option<usize> {
            let sym = self
                .symbols
                .iter()
                .find(|s| s.name.contains(needle) && s.end_pc > s.start_pc)?;
            mpc_trace[..active_cycles].iter().position(|&mpc| {
                let pc = self.mpc_to_pc.get(mpc as usize).copied().unwrap_or(0);
                pc >= sym.start_pc && pc < sym.end_pc
            })
        };

        if let (Some(c1), Some(c2), Some(c3), Some(c4)) = (
            find_first_cycle("phase1_verify_headers_and_txs"),
            find_first_cycle("phase2_verify_pre_state_mpt"),
            find_first_cycle("phase3_execute_revm_and_receipts"),
            find_first_cycle("phase4_compute_and_verify_post_state_mpt"),
        ) {
            if c1 <= c2 && c2 <= c3 && c3 <= c4 && c4 <= active_cycles {
                return vec![
                    ("0_witness_io_and_decode".to_string(), c1 as u64),
                    (
                        "1_headers_tx_rlp_and_ecrecover".to_string(),
                        (c2 - c1) as u64,
                    ),
                    (
                        "2_pre_state_sparse_mpt_verify".to_string(),
                        (c3 - c2) as u64,
                    ),
                    (
                        "3_revm_exec_receipts_bloom_withdrawals".to_string(),
                        (c4 - c3) as u64,
                    ),
                    (
                        "4_post_state_sparse_mpt_root".to_string(),
                        (active_cycles - c4) as u64,
                    ),
                ];
            }
        }
        vec![("total_execution".to_string(), active_cycles as u64)]
    }

    fn prove_with_mode(
        &self,
        input: &Input,
        mode: MagnetarProofMode,
    ) -> Result<(PublicValues, Vec<u8>, ProgramProvingReport), EreError> {
        let t0 = Instant::now();
        match mode {
            MagnetarProofMode::SingleShotZk => {
                let bundle = self
                    .client
                    .prove(&self.pk, input.stdin())
                    .max_cycles(self.max_cycles)
                    .committed_rom(&self.committed_rom)
                    .zk()
                    .seed([0xA1; 32])
                    .run()?;
                let proving_time = t0.elapsed();
                let pub_vals = PublicValues(bundle.public_outputs.as_bytes().to_vec());
                let raw_bundle = bundle.to_bytes()?;
                let wire_size = match &bundle.kind {
                    ProofKind::SingleZk(p) => encode_committed_zk_proof(p).len(),
                    _ => raw_bundle.len(),
                };
                let mut proof_bytes = Vec::with_capacity(1 + raw_bundle.len());
                proof_bytes.push(PROOF_TAG_BUNDLE_BINCODE);
                proof_bytes.extend_from_slice(&raw_bundle);
                Ok((
                    pub_vals,
                    proof_bytes,
                    ProgramProvingReport {
                        proving_time,
                        proof_size_bytes: wire_size,
                        num_segments: 1,
                        mode_label: mode.label(),
                    },
                ))
            }
            MagnetarProofMode::SegmentedContinuationsZk { window_log_cycles } => {
                let bundle = self
                    .client
                    .prove(&self.pk, input.stdin())
                    .max_cycles(self.max_cycles)
                    .committed_rom(&self.committed_rom)
                    .segment_log_cycles(window_log_cycles)
                    .zk()
                    .seed([0xA2; 32])
                    .run()?;
                let proving_time = t0.elapsed();
                let num_segments = bundle.num_segments();
                let pub_vals = PublicValues(bundle.public_outputs.as_bytes().to_vec());
                let raw_bundle = bundle.to_bytes()?;
                let mut proof_bytes = Vec::with_capacity(1 + raw_bundle.len());
                proof_bytes.push(PROOF_TAG_BUNDLE_BINCODE);
                proof_bytes.extend_from_slice(&raw_bundle);
                let proof_len = proof_bytes.len();
                Ok((
                    pub_vals,
                    proof_bytes,
                    ProgramProvingReport {
                        proving_time,
                        proof_size_bytes: proof_len,
                        num_segments,
                        mode_label: mode.label(),
                    },
                ))
            }
            MagnetarProofMode::EthproofsOnChainPqEvm => {
                let bundle = self
                    .client
                    .prove(&self.pk, input.stdin())
                    .max_cycles(self.max_cycles)
                    .committed_rom(&self.committed_rom)
                    .zk()
                    .seed([0xA3; 32])
                    .run()?;
                let pub_digest = *bundle.public_outputs.as_bytes();
                let ProofKind::SingleZk(ref single_zk) = bundle.kind else {
                    unreachable!();
                };
                let evm_proof = compress_committed_zk_for_evm(
                    self.vk.app_rom_digest,
                    self.vk.app_ram_digest,
                    pub_digest,
                    single_zk,
                );
                let proving_time = t0.elapsed();
                let evm_calldata = evm_proof.to_evm_bytes();
                let calldata_len = evm_calldata.len();

                let mut proof_bytes = Vec::with_capacity(1 + 32 + calldata_len);
                proof_bytes.push(PROOF_TAG_PQ_EVM_CALLDATA);
                proof_bytes.extend_from_slice(&pub_digest);
                proof_bytes.extend_from_slice(&evm_calldata);

                Ok((
                    PublicValues(pub_digest.to_vec()),
                    proof_bytes,
                    ProgramProvingReport {
                        proving_time,
                        proof_size_bytes: calldata_len,
                        num_segments: 1,
                        mode_label: mode.label(),
                    },
                ))
            }
            MagnetarProofMode::EthproofsContinuationRecursivePqEvm { window_log_cycles } => {
                let (rec_client, cvk) = self.cont_rec.as_ref().ok_or_else(|| {
                    EreError::Verify(
                        "bare-metal continuation recursion ELFs not built; run build-elf.sh"
                            .to_string(),
                    )
                })?;

                // 1. Multi-segment parallel 120-bit ZK continuation proving (`SegmentedZkTree`)
                let seg_bundle = self
                    .client
                    .prove(&self.pk, input.stdin())
                    .max_cycles(self.max_cycles)
                    .committed_rom(&self.committed_rom)
                    .segment_log_cycles(window_log_cycles)
                    .zk()
                    .seed([0xA4; 32])
                    .run()?;
                let num_segments = seg_bundle.num_segments();
                let ProofKind::SegmentedZkTree(ref seg_zk_proof) = seg_bundle.kind else {
                    unreachable!("expected SegmentedZkTree");
                };

                // 2. Full bare-metal RV64 (`128 MiB` sparse RAM) continuation tree folding:
                //    `WrapContSegZk` (parallel across segments) -> `MergeContZk` -> `FinalizeContZk` + `MemScrubZk`
                let mut rec_rng = ZkRng::from_seed([0xA5; 32]);
                let (root_stmt, root_zk_proof) = rec_client
                    .prover()
                    .compress_continuation_zk_committed_rom(
                        &self.committed_rom.header,
                        self.pk.initial_ram(),
                        seg_zk_proof,
                        &mut rec_rng,
                        1,
                        1,
                    )
                    .map_err(SdkError::Recursion)?;
                let cont_root_bundle = ProofBundle {
                    public_outputs: PublicOutputs::from_digest(root_stmt.pub_io_digest),
                    kind: ProofKind::ContinuationRecursiveZk {
                        statement: root_stmt,
                        proof: Box::new(root_zk_proof),
                    },
                    executed_cycles: seg_bundle.executed_cycles,
                };

                // 3. Verify `ContinuationRecursiveZk` root against `cvk` & compress to `< 120 KiB`
                //    Profile A Post-Quantum Binary-Field EVM proof under the SAME universal `vk_root`!
                let settlement = EvmSettlementBundle::prove_continuation_recursive_zk(
                    &self.client,
                    cvk,
                    self.vk.app_rom_digest,
                    self.vk.app_ram_digest,
                    &cont_root_bundle,
                )?;
                let proving_time = t0.elapsed();
                let pub_digest = settlement.statement.public_outputs_digest;
                let calldata_len = settlement.calldata_proof.len();

                let mut proof_bytes = Vec::with_capacity(1 + 32 + calldata_len);
                proof_bytes.push(PROOF_TAG_PQ_EVM_CALLDATA);
                proof_bytes.extend_from_slice(&pub_digest);
                proof_bytes.extend_from_slice(&settlement.calldata_proof);

                Ok((
                    PublicValues(pub_digest.to_vec()),
                    proof_bytes,
                    ProgramProvingReport {
                        proving_time,
                        proof_size_bytes: calldata_len,
                        num_segments,
                        mode_label: mode.label(),
                    },
                ))
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct BareMetalContLiftReport {
    pub num_segments: usize,
    pub segment_cycles: Vec<usize>,
    pub segment_log_cycles: Vec<usize>,
    pub max_active_ram_kib: f64,
    pub elapsed: Duration,
}

impl MagnetarEreProver {
    /// Execute and cryptographically verify every 120-bit ZK continuation segment of `seg_proof_bytes`
    /// inside the real bare-metal pure-RV64I (`128 MiB` sparse RAM, `ram_addr_bits = 24`)
    /// `magnetar-recursion-cont-lift-zk-guest` ELF, asserting the telescoping salt ring,
    /// `cm_root` Merkle fold, and tamper rejection.
    pub fn verify_segmented_in_bare_metal_rv64(
        &self,
        seg_proof_bytes: &[u8],
    ) -> Result<BareMetalContLiftReport, EreError> {
        let (rec_client, _) = self.cont_rec.as_ref().ok_or_else(|| {
            EreError::Verify(
                "bare-metal continuation recursion ELFs not built; run build-elf.sh".to_string(),
            )
        })?;
        if seg_proof_bytes.first().copied() != Some(PROOF_TAG_BUNDLE_BINCODE) {
            return Err(EreError::Verify(
                "expected SegmentedZkTree bundle".to_string(),
            ));
        }
        let bundle = ProofBundle::from_bytes(&seg_proof_bytes[1..])?;
        let ProofKind::SegmentedZkTree(ref seg_zk) = bundle.kind else {
            return Err(EreError::Verify(
                "expected SegmentedZkTree kind".to_string(),
            ));
        };
        let s_count = seg_zk.segments.len();
        let leaf_cms: Vec<[u8; 32]> = seg_zk
            .segments
            .iter()
            .enumerate()
            .map(|(s, sp)| {
                leaf_continuation_cm(
                    s as u64,
                    &sp.boundary_commitment.digest,
                    &sp.proof.commitment.root,
                )
            })
            .collect();
        let cm_root = fold_continuation_cm_tree(&leaf_cms);
        let global_ch = derive_mem_cont_challenges_tree(
            &self.vk.app_rom_digest,
            &self.vk.app_ram_digest,
            s_count as u64,
            &cm_root,
            &seg_zk.mem_scrub.commitment.root,
        );

        let t0 = Instant::now();
        let mut stmts = Vec::with_capacity(s_count);
        let mut segment_cycles = Vec::with_capacity(s_count);
        let mut segment_log_cycles = Vec::with_capacity(s_count);
        let mut max_words = 0usize;

        for seg in &seg_zk.segments {
            let (st, exec) = rec_client
                .prover()
                .execute_wrap_cont_seg_zk_committed_rom(
                    &self.committed_rom.header,
                    self.vk.app_ram_digest,
                    seg_zk.window_log_cycles as u64,
                    s_count as u64,
                    &global_ch,
                    seg,
                )
                .map_err(SdkError::Recursion)?;
            segment_cycles.push(exec.trace.executed_cycles);
            segment_log_cycles.push(exec.trace.log_cycles);
            max_words = max_words.max(exec.touched_addrs.len());
            stmts.push(st);
        }

        // Verify ZK telescoping salt-ring closure & `cm_root` folding across all segments!
        for i in 0..s_count {
            if (stmts[i].start_mpc, stmts[i].final_mpc, stmts[i].next_mpc) != (0, 0, 0) {
                return Err(EreError::Verify(
                    "ZK statement must zero intermediate MPCs".into(),
                ));
            }
            if i + 1 < s_count && stmts[i].end_regs_digest != stmts[i + 1].start_regs_digest {
                return Err(EreError::Verify(
                    "adjacent segment register digest mismatch".into(),
                ));
            }
        }
        if stmts[0].start_regs_digest != stmts[s_count - 1].end_regs_digest {
            return Err(EreError::Verify(
                "telescoping salt ring did not close".into(),
            ));
        }
        let folded =
            fold_continuation_cm_tree(&stmts.iter().map(|st| st.cm_root).collect::<Vec<_>>());
        if folded != cm_root {
            return Err(EreError::Verify("folded cm_root mismatch".into()));
        }
        if stmts[s_count - 1].pub_io_digest != *bundle.public_outputs.as_bytes() {
            return Err(EreError::Verify(
                "final segment pub_io_digest mismatch".into(),
            ));
        }

        // Negative tamper check: corrupting segment 0's commitment root MUST trap in bare-metal RV64!
        let mut bad_seg0 = seg_zk.segments[0].clone();
        bad_seg0.proof.commitment.root[0] ^= 0x01;
        if rec_client
            .prover()
            .execute_wrap_cont_seg_zk_committed_rom(
                &self.committed_rom.header,
                self.vk.app_ram_digest,
                seg_zk.window_log_cycles as u64,
                s_count as u64,
                &global_ch,
                &bad_seg0,
            )
            .is_ok()
        {
            return Err(EreError::Verify(
                "tampered L1 segment proof must trap inside bare-metal RV64 verifier!".into(),
            ));
        }

        Ok(BareMetalContLiftReport {
            num_segments: s_count,
            segment_cycles,
            segment_log_cycles,
            max_active_ram_kib: (max_words * 8) as f64 / 1024.0,
            elapsed: t0.elapsed(),
        })
    }
}

pub struct MagnetarEreProverView<'a> {
    prover: &'a MagnetarEreProver,
    mode: MagnetarProofMode,
}

impl zkVMProver for MagnetarEreProver {
    fn execute(&self, input: &Input) -> Result<(PublicValues, ProgramExecutionReport), EreError> {
        let t0 = Instant::now();
        let mut hints = input.stdin().to_hint_tape();
        let seg = execute_to_halt_auto_pad(
            self.pk.rom(),
            self.pk.initial_ram(),
            &mut hints,
            self.max_cycles,
        )
        .map_err(SdkError::Execution)?;
        let execution_duration = t0.elapsed();

        let active_cycles = seg.trace.executed_cycles;
        let region_cycles = self.compute_region_cycles(&seg.trace.mpc, active_cycles);
        let report = ProgramExecutionReport {
            total_num_cycles: active_cycles as u64,
            padded_num_cycles: 1u64 << seg.trace.log_cycles,
            region_cycles,
            active_ram_words: seg.touched_addrs.len(),
            ram_addr_bits: self.ram_addr_bits,
            keccak_permutations: seg.trace.keccak_events.len(),
            sha256_compressions: seg.trace.sha256_events.len(),
            uint256_modmuls: seg.trace.uint256_events.len(),
            muldiv_ops: seg.trace.muldiv_events.len(),
            execution_duration,
        };
        Ok((PublicValues(seg.public_io_digest.to_vec()), report))
    }

    fn prove(
        &self,
        input: &Input,
    ) -> Result<(PublicValues, Vec<u8>, ProgramProvingReport), EreError> {
        self.prove_with_mode(input, self.mode)
    }

    fn program_vk(&self) -> MagnetarProgramVk {
        self.vk.clone()
    }
}

impl zkVMProver for MagnetarEreProverView<'_> {
    fn execute(&self, input: &Input) -> Result<(PublicValues, ProgramExecutionReport), EreError> {
        self.prover.execute(input)
    }

    fn prove(
        &self,
        input: &Input,
    ) -> Result<(PublicValues, Vec<u8>, ProgramProvingReport), EreError> {
        self.prover.prove_with_mode(input, self.mode)
    }

    fn program_vk(&self) -> MagnetarProgramVk {
        self.prover.program_vk()
    }
}

pub struct MagnetarEreVerifier {
    client: ProverClient,
    vk: MagnetarProgramVk,
}

impl MagnetarEreVerifier {
    pub fn new(vk: MagnetarProgramVk) -> Self {
        Self {
            client: ProverClient::new(),
            vk,
        }
    }
}

impl zkVMVerifier for MagnetarEreVerifier {
    fn verify(&self, proof: &[u8]) -> Result<PublicValues, EreError> {
        if proof.is_empty() {
            return Err(EreError::Verify("empty proof".to_string()));
        }
        match proof[0] {
            PROOF_TAG_BUNDLE_BINCODE => {
                let bundle = ProofBundle::from_bytes(&proof[1..])?;
                self.client.verify_committed_rom(
                    &self.vk.rom_header,
                    &self.vk.initial_ram,
                    &bundle,
                )?;
                Ok(PublicValues(bundle.public_outputs.as_bytes().to_vec()))
            }
            PROOF_TAG_PQ_EVM_CALLDATA => {
                if proof.len() < 33 {
                    return Err(EreError::Verify("truncated PQ EVM proof".to_string()));
                }
                let mut pub_digest = [0u8; 32];
                pub_digest.copy_from_slice(&proof[1..33]);
                let evm_proof =
                    MagnetarEvmProof::from_evm_bytes(&proof[33..], BASEFOLD_PROFILE_A_QUERIES)
                        .map_err(|e| {
                            EreError::Verify(format!("invalid EVM calldata encoding: {e:?}"))
                        })?;
                verify_evm_proof(
                    &self.vk.evm_vk_root,
                    &self.vk.app_rom_digest,
                    &self.vk.app_ram_digest,
                    &pub_digest,
                    BASEFOLD_PROFILE_A_QUERIES,
                    BASEFOLD_DEFAULT_POW_BITS,
                    &evm_proof,
                )
                .map_err(|e| EreError::Verify(format!("PQ EVM proof rejected: {e:?}")))?;
                Ok(PublicValues(pub_digest.to_vec()))
            }
            tag => Err(EreError::Verify(format!(
                "unknown proof wire tag 0x{tag:02x}"
            ))),
        }
    }
}

fn build_mpc_to_pc_map(rom: &PreprocessedRom) -> Vec<u64> {
    let mut mpc_to_pc = vec![0u64; rom.entries.len()];
    let mut pairs: Vec<(u32, u64)> = rom
        .arch_to_mpc
        .iter()
        .enumerate()
        .filter(|(_, &mpc)| mpc != u32::MAX && (mpc as usize) < rom.entries.len())
        .map(|(half_idx, &mpc)| (mpc, rom.rom_base + (half_idx as u64) * 2))
        .collect();
    pairs.sort_unstable_by_key(|p| p.0);
    for idx in 0..pairs.len() {
        let (start_mpc, pc) = pairs[idx];
        let end_mpc = if idx + 1 < pairs.len() {
            pairs[idx + 1].0 as usize
        } else {
            rom.entries.len()
        };
        for slot in &mut mpc_to_pc[start_mpc as usize..end_mpc] {
            *slot = pc;
        }
    }
    mpc_to_pc
}
