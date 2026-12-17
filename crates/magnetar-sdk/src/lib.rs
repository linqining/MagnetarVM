//! High-level host SDK for compiling, executing, profiling, proving, and verifying
//! RISC-V (`RV64IM`) guest programs on **MagnetarVM**.
//!
//! # Quick Start
//! ```no_run
//! use magnetar_sdk::{ProverClient, StdinBuilder};
//!
//! let elf_bytes = std::fs::read("target/riscv64imac-unknown-none-elf/release/guest").unwrap();
//! let client = ProverClient::new();
//! let (pk, vk) = client.setup_elf(&elf_bytes).unwrap();
//!
//! let mut stdin = StdinBuilder::new();
//! stdin.write_bytes(b"hello magnetar");
//!
//! // Fast dry-run execution (no proof)
//! let exec = client.execute(&pk, &stdin).unwrap();
//! println!("cycles={} digest={:02x?}", exec.executed_cycles, exec.public_outputs.as_bytes());
//!
//! // 120-bit Zero-Knowledge proof
//! let bundle = client.prove(&pk, &stdin).zk().run().unwrap();
//! client.verify(&vk, &bundle).unwrap();
//! ```

pub mod evm;

use magnetar_fast::continuation::{
    prove_segmented_with_hints, prove_segmented_with_hints_zk, verify_segmented,
    verify_segmented_zk, ContinuationError, SegmentedProof, SegmentedZkProof,
};
use magnetar_fast::elf::{load_elf64_riscv, ElfDataSegment, ElfError, ElfSymbol};
use magnetar_fast::magnetar::{rom_digest, MagnetarError};
use magnetar_fast::profiler::{
    profile_execution_sparse, CycleProfile, DEFAULT_THROUGHPUT_MCYC_PER_SEC,
};
use magnetar_fast::rng::ZkRng;
use magnetar_fast::rv64i::{
    build_dual_cpu_r1cs, execute_to_halt_auto_pad, preprocess_rv64i, DualCpuR1cs, HintTape,
    PreprocessedRom, Rv64Error, REG_PUB_IO_0,
};
use magnetar_fast::sparse_ram::SparseInitialRam;
use magnetar_fast::tree_recursion::{
    prove_committed_magnetar, prove_committed_magnetar_zk, verify_committed_magnetar,
    verify_committed_magnetar_zk, CommittedProof, CommittedZkProof, RecursionError,
};
use magnetar_spec::{MachineConfig, ProgramImage};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

/// Default sparse RAM word address width (`2^20` words = 8 MiB).
pub const DEFAULT_RAM_ADDR_BITS: usize = 20;

/// Default maximum virtual cycles for single-shot execution/proving (`2^22` = 4,194,304 cycles).
pub const DEFAULT_MAX_CYCLES: usize = 1 << 22;

/// Default maximum number of continuation segments when segmented proving is enabled.
pub const DEFAULT_MAX_SEGMENTS: usize = 1024;

/// Unified error type returned by `magnetar-sdk`.
#[derive(Debug, Error)]
pub enum SdkError {
    #[error("ELF loading failed: {0}")]
    Elf(#[from] ElfError),
    #[error("guest execution or ROM preprocessing failed: {0}")]
    Execution(#[from] Rv64Error),
    #[error("prover error: {0}")]
    Magnetar(#[from] MagnetarError),
    #[error("committed proof verification failed: {0}")]
    Recursion(#[from] RecursionError),
    #[error("segmented continuation error: {0}")]
    Continuation(#[from] ContinuationError),
    #[error("serialization error: {0}")]
    Serialization(#[from] bincode::Error),
    #[error("verification failed: {0}")]
    Verify(&'static str),
}

/// Host-side builder for private guest inputs delivered via `SYS_HINT` / `SYS_HINT_LEN`.
///
/// The framing matches `magnetar_guest::io` byte-for-byte:
/// - `write_u64` / `write_u32` push 1 `u64` word.
/// - `write_u128` pushes 2 little-endian `u64` words `(lo, hi)`.
/// - `write_bytes` pushes `len: u64` followed by `ceil(len / 8)` zero-padded LE `u64` words.
/// - `write_fixed` pushes `ceil(bytes.len() / 8)` zero-padded LE `u64` words (no length prefix).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StdinBuilder {
    words: Vec<u64>,
}

impl StdinBuilder {
    /// Create an empty private input tape.
    pub fn new() -> Self {
        Self { words: Vec::new() }
    }

    /// Push a raw `u64` word onto the hint tape.
    pub fn write_u64(&mut self, value: u64) -> &mut Self {
        self.words.push(value);
        self
    }

    /// Push a `u32` zero-extended to a `u64` word.
    pub fn write_u32(&mut self, value: u32) -> &mut Self {
        self.words.push(value as u64);
        self
    }

    /// Push a `u128` as two little-endian `u64` words `(lo, hi)`.
    pub fn write_u128(&mut self, value: u128) -> &mut Self {
        self.words.push(value as u64);
        self.words.push((value >> 64) as u64);
        self
    }

    /// Push a length-prefixed byte slice matching `magnetar_guest::io::read_bytes`.
    pub fn write_bytes(&mut self, bytes: &[u8]) -> &mut Self {
        self.words.push(bytes.len() as u64);
        self.write_fixed(bytes)
    }

    /// Push raw bytes packed as little-endian `u64` words (zero-padded to 8 bytes)
    /// without a length prefix, matching `magnetar_guest::io::read_fixed`.
    pub fn write_fixed(&mut self, bytes: &[u8]) -> &mut Self {
        for chunk in bytes.chunks(8) {
            let mut buf = [0u8; 8];
            buf[..chunk.len()].copy_from_slice(chunk);
            self.words.push(u64::from_le_bytes(buf));
        }
        self
    }

    /// Serialize any `serde::Serialize` value via `bincode` and push it as length-prefixed bytes.
    pub fn write_serialize<T: Serialize>(&mut self, value: &T) -> Result<&mut Self, SdkError> {
        let encoded = bincode::serialize(value)?;
        self.write_bytes(&encoded);
        Ok(self)
    }

    /// Inspect the raw `u64` words currently queued on the tape.
    pub fn as_words(&self) -> &[u64] {
        &self.words
    }

    /// Convert into a fresh `HintTape` ready for execution or proving.
    pub fn to_hint_tape(&self) -> HintTape {
        HintTape::new(self.words.clone())
    }
}

/// The 32-byte (4 × `u64`) public output digest committed by the guest via `SYS_COMMIT` (`x36..x39`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PublicOutputs {
    digest: [u8; 32],
}

impl PublicOutputs {
    /// Wrap a raw 32-byte digest.
    pub const fn from_digest(digest: [u8; 32]) -> Self {
        Self { digest }
    }

    /// Construct from the 4 little-endian `u64` `SYS_COMMIT` words (`x36..x39`).
    pub fn from_u64s(words: [u64; 4]) -> Self {
        let mut digest = [0u8; 32];
        for (i, w) in words.iter().enumerate() {
            digest[i * 8..(i + 1) * 8].copy_from_slice(&w.to_le_bytes());
        }
        Self { digest }
    }

    /// Raw 32-byte public output digest.
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.digest
    }

    /// View the digest as 4 little-endian `u64` words.
    pub fn as_u64s(&self) -> [u64; 4] {
        let mut out = [0u64; 4];
        for (i, slot) in out.iter_mut().enumerate() {
            let mut buf = [0u8; 8];
            buf.copy_from_slice(&self.digest[i * 8..(i + 1) * 8]);
            *slot = u64::from_le_bytes(buf);
        }
        out
    }

    /// Return `true` if `self` equals `SHA-256(bytes)`, matching `magnetar_guest::io::commit_bytes`.
    pub fn matches_sha256_of(&self, bytes: &[u8]) -> bool {
        let expected: [u8; 32] = Sha256::digest(bytes).into();
        self.digest == expected
    }
}

/// Host proving key containing the preprocessed ROM, sparse initial RAM,
/// pre-built dual-CPU R1CS matrices, and optional ELF symbols for profiling.
pub struct ProvingKey {
    rom: PreprocessedRom,
    initial_ram: SparseInitialRam,
    r1cs: DualCpuR1cs,
    data_segments: Vec<ElfDataSegment>,
    symbols: Vec<ElfSymbol>,
    rom_digest: [u8; 32],
    initial_ram_digest: [u8; 32],
}

impl ProvingKey {
    /// 32-byte SHA-256 digest of the preprocessed ROM.
    pub fn rom_digest(&self) -> [u8; 32] {
        self.rom_digest
    }

    /// 32-byte SHA-256 digest of the sparse initial RAM.
    pub fn initial_ram_digest(&self) -> [u8; 32] {
        self.initial_ram_digest
    }

    /// Access the underlying `PreprocessedRom`.
    pub fn rom(&self) -> &PreprocessedRom {
        &self.rom
    }

    /// Access the underlying `SparseInitialRam`.
    pub fn initial_ram(&self) -> &SparseInitialRam {
        &self.initial_ram
    }

    /// Extract the corresponding serializable [`VerifyingKey`].
    pub fn verifying_key(&self) -> VerifyingKey {
        VerifyingKey {
            rom: self.rom.clone(),
            initial_ram: self.initial_ram.clone(),
            rom_digest: self.rom_digest,
            initial_ram_digest: self.initial_ram_digest,
        }
    }
}

/// Serializable verifying key sufficient to verify single-shot or segmented proofs
/// (both Non-ZK and 120-bit ZK).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VerifyingKey {
    rom: PreprocessedRom,
    initial_ram: SparseInitialRam,
    rom_digest: [u8; 32],
    initial_ram_digest: [u8; 32],
}

impl VerifyingKey {
    /// 32-byte SHA-256 digest of the preprocessed ROM.
    pub fn rom_digest(&self) -> [u8; 32] {
        self.rom_digest
    }

    /// 32-byte SHA-256 digest of the sparse initial RAM.
    pub fn initial_ram_digest(&self) -> [u8; 32] {
        self.initial_ram_digest
    }

    /// Serialize this verifying key to bytes (`bincode`).
    pub fn to_bytes(&self) -> Result<Vec<u8>, SdkError> {
        Ok(bincode::serialize(self)?)
    }

    /// Deserialize a verifying key from bytes (`bincode`) and validate its digests.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, SdkError> {
        let vk: Self = bincode::deserialize(bytes)?;
        if rom_digest(&vk.rom) != vk.rom_digest {
            return Err(SdkError::Verify("verifying key ROM digest mismatch"));
        }
        if vk.initial_ram.digest(vk.rom.ram_addr_bits) != vk.initial_ram_digest {
            return Err(SdkError::Verify("verifying key initial RAM digest mismatch"));
        }
        Ok(vk)
    }
}

/// Summary returned by [`ProverClient::execute`] (fast dry-run without generating a proof).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecutionSummary {
    pub public_outputs: PublicOutputs,
    pub executed_cycles: usize,
    pub log_cycles: usize,
}

/// Underlying cryptographic proof variant inside a [`ProofBundle`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum ProofKind {
    /// Single-segment transparent (non-ZK) Magnetar proof with bound `SYS_COMMIT` outputs.
    Single(CommittedProof),
    /// Single-segment 120-bit Zero-Knowledge Magnetar proof with bound `SYS_COMMIT` outputs.
    SingleZk(CommittedZkProof),
    /// Multi-segment continuation transparent (non-ZK) proof.
    Segmented(SegmentedProof),
    /// Multi-segment continuation 120-bit Zero-Knowledge proof.
    SegmentedZk(SegmentedZkProof),
}

/// Self-contained, serializable MagnetarVM proof bundle.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProofBundle {
    pub kind: ProofKind,
    pub public_outputs: PublicOutputs,
    pub executed_cycles: usize,
}

impl ProofBundle {
    /// Return `true` if this proof provides 120-bit Zero-Knowledge.
    pub fn is_zk(&self) -> bool {
        matches!(self.kind, ProofKind::SingleZk(_) | ProofKind::SegmentedZk(_))
    }

    /// Return `true` if this proof uses multi-segment continuations.
    pub fn is_segmented(&self) -> bool {
        matches!(self.kind, ProofKind::Segmented(_) | ProofKind::SegmentedZk(_))
    }

    /// Number of proved segments (`1` for single-shot proofs).
    pub fn num_segments(&self) -> usize {
        match &self.kind {
            ProofKind::Single(_) | ProofKind::SingleZk(_) => 1,
            ProofKind::Segmented(p) => p.segments.len(),
            ProofKind::SegmentedZk(p) => p.segments.len(),
        }
    }

    /// Serialize this proof bundle to bytes (`bincode`).
    pub fn to_bytes(&self) -> Result<Vec<u8>, SdkError> {
        Ok(bincode::serialize(self)?)
    }

    /// Deserialize a proof bundle from bytes (`bincode`).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, SdkError> {
        Ok(bincode::deserialize(bytes)?)
    }
}

/// High-level client for setting up, executing, profiling, proving, and verifying MagnetarVM guests.
#[derive(Clone, Debug, Default)]
pub struct ProverClient;

impl ProverClient {
    /// Create a new local CPU `ProverClient`.
    pub fn new() -> Self {
        Self
    }

    /// Load a statically linked RV64IM ELF binary using [`DEFAULT_RAM_ADDR_BITS`] (20 bits = 8 MiB).
    pub fn setup_elf(&self, elf_bytes: &[u8]) -> Result<(ProvingKey, VerifyingKey), SdkError> {
        self.setup_elf_with_ram_bits(elf_bytes, DEFAULT_RAM_ADDR_BITS)
    }

    /// Load a statically linked RV64IM ELF binary with a custom sparse RAM width (`4..=28`, multiple of 4).
    pub fn setup_elf_with_ram_bits(
        &self,
        elf_bytes: &[u8],
        ram_addr_bits: usize,
    ) -> Result<(ProvingKey, VerifyingKey), SdkError> {
        let loaded = load_elf64_riscv(elf_bytes, ram_addr_bits)?;
        let rom = loaded.preprocess()?;
        let initial_ram = loaded.to_sparse_initial_ram()?;
        let r1cs = build_dual_cpu_r1cs(rom.rom_base, rom.ram_base);
        let rom_d = rom_digest(&rom);
        let ram_d = initial_ram.digest(rom.ram_addr_bits);
        let pk = ProvingKey {
            rom,
            initial_ram,
            r1cs,
            data_segments: loaded.data_segments,
            symbols: loaded.symbols,
            rom_digest: rom_d,
            initial_ram_digest: ram_d,
        };
        let vk = pk.verifying_key();
        Ok((pk, vk))
    }

    /// Setup directly from an in-memory [`ProgramImage`], [`MachineConfig`], and [`SparseInitialRam`].
    pub fn setup_program(
        &self,
        program: &ProgramImage,
        config: &MachineConfig,
        ram_addr_bits: usize,
        initial_ram: SparseInitialRam,
    ) -> Result<(ProvingKey, VerifyingKey), SdkError> {
        let rom = preprocess_rv64i(program, config, ram_addr_bits)?;
        initial_ram
            .validate(rom.ram_addr_bits)
            .map_err(MagnetarError::InvalidParams)?;
        let r1cs = build_dual_cpu_r1cs(rom.rom_base, rom.ram_base);
        let rom_d = rom_digest(&rom);
        let ram_d = initial_ram.digest(rom.ram_addr_bits);
        let pk = ProvingKey {
            rom,
            initial_ram,
            r1cs,
            data_segments: Vec::new(),
            symbols: Vec::new(),
            rom_digest: rom_d,
            initial_ram_digest: ram_d,
        };
        let vk = pk.verifying_key();
        Ok((pk, vk))
    }

    /// Fast dry-run execution without generating a cryptographic proof.
    pub fn execute(
        &self,
        pk: &ProvingKey,
        stdin: &StdinBuilder,
    ) -> Result<ExecutionSummary, SdkError> {
        self.execute_with_max_cycles(pk, stdin, DEFAULT_MAX_CYCLES)
    }

    /// Fast dry-run execution with an explicit maximum virtual cycle budget.
    pub fn execute_with_max_cycles(
        &self,
        pk: &ProvingKey,
        stdin: &StdinBuilder,
        max_cycles: usize,
    ) -> Result<ExecutionSummary, SdkError> {
        let mut hints = stdin.to_hint_tape();
        let seg = execute_to_halt_auto_pad(&pk.rom, &pk.initial_ram, &mut hints, max_cycles)?;
        let pub_words: [u64; 4] = seg.end_regs[REG_PUB_IO_0 as usize..REG_PUB_IO_0 as usize + 4]
            .try_into()
            .unwrap();
        let log_cycles = seg.trace.log_cycles;
        Ok(ExecutionSummary {
            public_outputs: PublicOutputs::from_u64s(pub_words),
            executed_cycles: seg.trace.executed_cycles,
            log_cycles,
        })
    }

    /// Profile virtual cycles by instruction category and ELF `.symtab` function symbol.
    pub fn profile(&self, pk: &ProvingKey, max_cycles: usize) -> Result<CycleProfile, SdkError> {
        let segs: Vec<(u64, &[u8])> = pk
            .data_segments
            .iter()
            .map(|s| (s.vaddr, s.data.as_slice()))
            .collect();
        Ok(profile_execution_sparse(
            &pk.rom,
            &segs,
            &pk.symbols,
            max_cycles,
            DEFAULT_THROUGHPUT_MCYC_PER_SEC,
        )?)
    }

    /// Start building a proof for `pk` with private inputs `stdin`.
    pub fn prove<'a>(&'a self, pk: &'a ProvingKey, stdin: &'a StdinBuilder) -> ProveBuilder<'a> {
        ProveBuilder {
            pk,
            stdin,
            zk: false,
            seed: None,
            max_cycles: DEFAULT_MAX_CYCLES,
            segment_log_cycles: None,
            max_segments: DEFAULT_MAX_SEGMENTS,
        }
    }

    /// Verify a [`ProofBundle`] against a [`VerifyingKey`].
    pub fn verify(&self, vk: &VerifyingKey, bundle: &ProofBundle) -> Result<(), SdkError> {
        let r1cs = build_dual_cpu_r1cs(vk.rom.rom_base, vk.rom.ram_base);
        match &bundle.kind {
            ProofKind::Single(proof) => {
                verify_committed_magnetar(&vk.rom, &vk.initial_ram, proof, Some(&r1cs))?;
                if proof.public_io_digest() != *bundle.public_outputs.as_bytes() {
                    return Err(SdkError::Verify("bundle public_outputs mismatch"));
                }
            }
            ProofKind::SingleZk(proof) => {
                verify_committed_magnetar_zk(&vk.rom, &vk.initial_ram, proof, Some(&r1cs))?;
                if proof.public_io_digest() != *bundle.public_outputs.as_bytes() {
                    return Err(SdkError::Verify("bundle public_outputs mismatch"));
                }
            }
            ProofKind::Segmented(proof) => {
                verify_segmented(&vk.rom, &vk.initial_ram, proof)?;
                if proof.public_io_digest != *bundle.public_outputs.as_bytes() {
                    return Err(SdkError::Verify("bundle public_outputs mismatch"));
                }
            }
            ProofKind::SegmentedZk(proof) => {
                verify_segmented_zk(&vk.rom, &vk.initial_ram, proof)?;
                if proof.public_io_digest != *bundle.public_outputs.as_bytes() {
                    return Err(SdkError::Verify("bundle public_outputs mismatch"));
                }
            }
        }
        Ok(())
    }
}

/// Fluent builder for configuring and running a MagnetarVM proof.
pub struct ProveBuilder<'a> {
    pk: &'a ProvingKey,
    stdin: &'a StdinBuilder,
    zk: bool,
    seed: Option<[u8; 32]>,
    max_cycles: usize,
    segment_log_cycles: Option<usize>,
    max_segments: usize,
}

impl<'a> ProveBuilder<'a> {
    /// Enable 120-bit Zero-Knowledge proving (masks witness, sumcheck rounds, and PCS openings).
    pub fn zk(mut self) -> Self {
        self.zk = true;
        self
    }

    /// Use a deterministic 32-byte RNG seed for ZK proofs (intended for reproducible tests/benchmarks).
    /// When omitted, [`ZkRng::from_os`] is used.
    pub fn seed(mut self, seed: [u8; 32]) -> Self {
        self.seed = Some(seed);
        self
    }

    /// Override the maximum virtual cycle budget for single-shot proving.
    pub fn max_cycles(mut self, max_cycles: usize) -> Self {
        self.max_cycles = max_cycles;
        self
    }

    /// Enable multi-segment continuations with fixed segment window `2^window_log_cycles` cycles.
    pub fn segment_log_cycles(mut self, window_log_cycles: usize) -> Self {
        self.segment_log_cycles = Some(window_log_cycles);
        self
    }

    /// Override the maximum number of segments allowed in continuation mode.
    pub fn max_segments(mut self, max_segments: usize) -> Self {
        self.max_segments = max_segments;
        self
    }

    /// Execute the guest and generate the configured [`ProofBundle`].
    pub fn run(self) -> Result<ProofBundle, SdkError> {
        let mut hints = self.stdin.to_hint_tape();
        match (self.segment_log_cycles, self.zk) {
            (None, false) => {
                let seg = execute_to_halt_auto_pad(
                    &self.pk.rom,
                    &self.pk.initial_ram,
                    &mut hints,
                    self.max_cycles,
                )?;
                let executed_cycles = seg.trace.executed_cycles;
                let (proof, _) =
                    prove_committed_magnetar(&self.pk.rom, seg, Some(&self.pk.r1cs))?;
                let public_outputs = PublicOutputs::from_digest(proof.public_io_digest());
                Ok(ProofBundle {
                    kind: ProofKind::Single(proof),
                    public_outputs,
                    executed_cycles,
                })
            }
            (None, true) => {
                let seg = execute_to_halt_auto_pad(
                    &self.pk.rom,
                    &self.pk.initial_ram,
                    &mut hints,
                    self.max_cycles,
                )?;
                let executed_cycles = seg.trace.executed_cycles;
                let mut rng = match self.seed {
                    Some(s) => ZkRng::from_seed(s),
                    None => ZkRng::from_os(),
                };
                let (proof, _) = prove_committed_magnetar_zk(
                    &self.pk.rom,
                    seg,
                    Some(&self.pk.r1cs),
                    &mut rng,
                )?;
                let public_outputs = PublicOutputs::from_digest(proof.public_io_digest());
                Ok(ProofBundle {
                    kind: ProofKind::SingleZk(proof),
                    public_outputs,
                    executed_cycles,
                })
            }
            (Some(window_log), false) => {
                let (proof, _) = prove_segmented_with_hints(
                    &self.pk.rom,
                    &self.pk.initial_ram,
                    &mut hints,
                    window_log,
                    self.max_segments,
                )?;
                let executed_cycles = proof.segments.len() << window_log;
                let public_outputs = PublicOutputs::from_digest(proof.public_io_digest);
                Ok(ProofBundle {
                    kind: ProofKind::Segmented(proof),
                    public_outputs,
                    executed_cycles,
                })
            }
            (Some(window_log), true) => {
                let mut rng = match self.seed {
                    Some(s) => ZkRng::from_seed(s),
                    None => ZkRng::from_os(),
                };
                let (proof, _) = prove_segmented_with_hints_zk(
                    &self.pk.rom,
                    &self.pk.initial_ram,
                    &mut hints,
                    window_log,
                    self.max_segments,
                    &mut rng,
                )?;
                let executed_cycles = proof.segments.len() << window_log;
                let public_outputs = PublicOutputs::from_digest(proof.public_io_digest);
                Ok(ProofBundle {
                    kind: ProofKind::SegmentedZk(proof),
                    public_outputs,
                    executed_cycles,
                })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use magnetar_spec::syscall::{SYS_COMMIT, SYS_EXIT, SYS_HINT};
    use magnetar_spec::{Instruction, Op};

    fn inst(op: Op, rd: u8, rs1: u8, rs2: u8, imm: i64) -> u32 {
        Instruction {
            op,
            rd,
            rs1,
            rs2,
            imm,
            shamt: 0,
        }
        .encode()
    }

    /// Build a minimal RV64I guest that reads 2 `u64` words from `SYS_HINT`,
    /// computes `sum = a + b` and `xor = a ^ b`, commits `(sum, xor, a, b)` via `SYS_COMMIT`,
    /// and halts via `SYS_EXIT(0)`.
    fn build_hint_commit_program() -> (ProgramImage, MachineConfig) {
        let mut rom = Vec::new();
        // a7 = SYS_HINT (1000); ecall -> a0 = word0; mv s1 (x9), a0
        rom.push(inst(Op::Addi, 17, 0, 0, SYS_HINT as i64));
        rom.push(inst(Op::Ecall, 0, 0, 0, 0));
        rom.push(inst(Op::Addi, 9, 10, 0, 0));
        // ecall -> a0 = word1; mv s2 (x18), a0
        rom.push(inst(Op::Ecall, 0, 0, 0, 0));
        rom.push(inst(Op::Addi, 18, 10, 0, 0));
        // a0 = s1 + s2; a1 = s1 ^ s2; a2 = s1; a3 = s2
        rom.push(inst(Op::Add, 10, 9, 18, 0));
        rom.push(inst(Op::Xor, 11, 9, 18, 0));
        rom.push(inst(Op::Addi, 12, 9, 0, 0));
        rom.push(inst(Op::Addi, 13, 18, 0, 0));
        // Pad with NOPs so a 2^7=128 cycle segment boundary lands cleanly outside any ecall stub
        for _ in 0..140 {
            rom.push(inst(Op::Addi, 0, 0, 0, 0));
        }
        // Store 4 words into RAM at ram_base (0x0010_0000) via t0 (x5)
        rom.push(inst(Op::Lui, 5, 0, 0, 0x0010_0000));
        rom.push(inst(Op::Sd, 0, 5, 10, 0));
        rom.push(inst(Op::Sd, 0, 5, 11, 8));
        rom.push(inst(Op::Sd, 0, 5, 12, 16));
        rom.push(inst(Op::Sd, 0, 5, 13, 24));
        // SYS_COMMIT(a0 = ram_base)
        rom.push(inst(Op::Addi, 10, 5, 0, 0));
        rom.push(inst(Op::Addi, 17, 0, 0, SYS_COMMIT as i64));
        rom.push(inst(Op::Ecall, 0, 0, 0, 0));
        // SYS_EXIT(0)
        rom.push(inst(Op::Addi, 10, 0, 0, 0));
        rom.push(inst(Op::Addi, 17, 0, 0, SYS_EXIT as i64));
        rom.push(inst(Op::Ecall, 0, 0, 0, 0));

        let config = MachineConfig {
            entry: 0x0000_0000,
            rom_base: 0x0000_0000,
            ram_base: 0x0010_0000,
            ram_size: 1 << 11,
            stack_top: 0x0010_0800,
            max_cycles: 1 << 12,
        };
        let program = ProgramImage::new(config.entry, rom);
        (program, config)
    }

    #[test]
    fn stdin_builder_framing_matches_guest_io() {
        let mut stdin = StdinBuilder::new();
        stdin
            .write_u64(0x1122_3344_5566_7788)
            .write_u32(42)
            .write_u128(0x0102_0304_0506_0708_090a_0b0c_0d0e_0f10)
            .write_bytes(b"hello!");
        let w = stdin.as_words();
        assert_eq!(w[0], 0x1122_3344_5566_7788);
        assert_eq!(w[1], 42);
        assert_eq!(w[2], 0x090a_0b0c_0d0e_0f10);
        assert_eq!(w[3], 0x0102_0304_0506_0708);
        assert_eq!(w[4], 6); // len("hello!")
        assert_eq!(w[5], u64::from_le_bytes(*b"hello!\0\0"));
    }

    #[test]
    fn sdk_execute_prove_verify_non_zk_and_zk_and_tamper() {
        let (program, config) = build_hint_commit_program();
        let client = ProverClient::new();
        let (pk, vk) = client
            .setup_program(&program, &config, 8, SparseInitialRam::new())
            .expect("setup_program");

        let mut stdin = StdinBuilder::new();
        let a = 0x1234_5678_9abc_def0u64;
        let b = 0x0fed_cba9_8765_4321u64;
        stdin.write_u64(a).write_u64(b);

        let expected = PublicOutputs::from_u64s([a.wrapping_add(b), a ^ b, a, b]);

        // 1. Dry-run execute
        let exec = client.execute(&pk, &stdin).expect("execute");
        assert_eq!(exec.public_outputs, expected);
        assert!(exec.executed_cycles >= 14);

        // 2. Transparent single-shot proof + bincode roundtrip + verify
        let bundle = client.prove(&pk, &stdin).run().expect("prove non-zk");
        assert!(!bundle.is_zk());
        assert!(!bundle.is_segmented());
        assert_eq!(bundle.public_outputs, expected);
        let bytes = bundle.to_bytes().expect("serialize bundle");
        let restored = ProofBundle::from_bytes(&bytes).expect("deserialize bundle");
        let vk_bytes = vk.to_bytes().expect("serialize vk");
        let restored_vk = VerifyingKey::from_bytes(&vk_bytes).expect("deserialize vk");
        client.verify(&restored_vk, &restored).expect("verify non-zk");

        // Tamper check on public_outputs
        let mut tampered = restored.clone();
        tampered.public_outputs = PublicOutputs::from_u64s([0, 0, 0, 0]);
        assert!(client.verify(&restored_vk, &tampered).is_err());

        // 3. 120-bit ZK single-shot proof + verify
        let zk_bundle = client
            .prove(&pk, &stdin)
            .zk()
            .seed([7u8; 32])
            .run()
            .expect("prove zk");
        assert!(zk_bundle.is_zk());
        assert!(!zk_bundle.is_segmented());
        assert_eq!(zk_bundle.public_outputs, expected);
        client.verify(&vk, &zk_bundle).expect("verify zk");

        // 4. 120-bit ZK segmented continuation proof + verify (2+ segments)
        let seg_zk_bundle = client
            .prove(&pk, &stdin)
            .zk()
            .seed([9u8; 32])
            .segment_log_cycles(7)
            .run()
            .expect("prove segmented zk");
        assert!(seg_zk_bundle.is_zk());
        assert!(seg_zk_bundle.is_segmented());
        assert!(seg_zk_bundle.num_segments() >= 2);
        assert_eq!(seg_zk_bundle.public_outputs, expected);
        client.verify(&vk, &seg_zk_bundle).expect("verify segmented zk");
    }
}
