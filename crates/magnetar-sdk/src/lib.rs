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

pub mod distributed;
pub mod evm;

pub use magnetar_fast::ccs::{
    prove_ccs_standalone, prove_ccs_standalone_zk, verify_ccs_standalone,
    verify_ccs_standalone_zk, CcsBuilder, CcsCoprocessorPlugin, CcsError, CcsPluginRegistry,
    CcsRowAccess, CcsStandaloneProof, CcsStandaloneZkProof, DualCcsSpec, PlonkishGate,
};
use magnetar_fast::continuation::{
    prove_segmented_with_hints_tree_committed_rom_with_ccs,
    prove_segmented_with_hints_tree, prove_segmented_with_hints_with_ccs,
    prove_segmented_with_hints_zk_tree,
    prove_segmented_with_hints_zk_tree_committed_rom_with_ccs,
    prove_segmented_with_hints_zk_with_ccs, verify_segmented, verify_segmented_tree,
    verify_segmented_tree_committed_rom_with_ccs, verify_segmented_zk, verify_segmented_zk_tree,
    verify_segmented_zk_tree_committed_rom_with_ccs, ContinuationError, SegmentedProof,
    SegmentedZkProof,
};
use magnetar_fast::elf::{load_elf64_riscv, ElfDataSegment, ElfError, ElfSymbol};
use magnetar_fast::magnetar::{committed_rom_digest, rom_digest, MagnetarError};
pub use magnetar_fast::magnetar::{CommittedRom, CommittedRomHeader};
use magnetar_fast::profiler::{
    profile_execution_sparse, CycleProfile, DEFAULT_THROUGHPUT_MCYC_PER_SEC,
};
use magnetar_fast::rng::ZkRng;
use magnetar_fast::precompile::PrecompileConfig;
use magnetar_fast::rv64i::{
    build_dual_cpu_r1cs, execute_to_halt_auto_pad_with_ccs, preprocess_rv64i_with_ccs,
    DualCpuR1cs, HintTape, PreprocessedRom, Rv64Error, REG_PUB_IO_0,
};
use magnetar_fast::sparse_ram::SparseInitialRam;
use magnetar_fast::tree_recursion::{
    prove_committed_magnetar, prove_committed_magnetar_with_rom_commitment,
    prove_committed_magnetar_zk, prove_committed_magnetar_zk_with_rom_commitment,
    verify_committed_magnetar, verify_committed_magnetar_with_rom_header,
    verify_committed_magnetar_with_rom_header_and_ccs, verify_committed_magnetar_zk,
    verify_committed_magnetar_zk_with_rom_header,
    verify_committed_magnetar_zk_with_rom_header_and_ccs, CommittedProof, CommittedZkProof,
    RecursionError,
};
pub use magnetar_fast::tree_recursion::{
    ContinuationRecursiveProver, ContinuationStatement, RecursionStatement, RecursiveProver,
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
    #[error("CCS error: {0}")]
    Ccs(#[from] CcsError),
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

    /// Canonical 32-byte verifying-key digest (`SHA256("magnetar-vk-v1" || rom_digest || initial_ram_digest)`)
    /// used to identify this program inside deferred proof composition (`SYS_VERIFY_DEFERRED`).
    pub fn vk_digest(&self) -> [u8; 32] {
        compute_vk_digest(&self.rom_digest, &self.initial_ram_digest)
    }

    /// Access the underlying `PreprocessedRom`.
    pub fn rom(&self) -> &PreprocessedRom {
        &self.rom
    }

    /// Access the underlying `SparseInitialRam`.
    pub fn initial_ram(&self) -> &SparseInitialRam {
        &self.initial_ram
    }

    /// Pre-commit the preprocessed ROM into a succinct [`CommittedRom`] (needed for `O(1)` ROM
    /// verification and succinct recursive wrapping of large app ELFs).
    pub fn commit_rom(&self) -> Result<CommittedRom, SdkError> {
        Ok(CommittedRom::from_rom(&self.rom)?)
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
#[derive(Clone, Debug, Serialize)]
pub struct VerifyingKey {
    rom: PreprocessedRom,
    initial_ram: SparseInitialRam,
    rom_digest: [u8; 32],
    initial_ram_digest: [u8; 32],
}

impl<'de> Deserialize<'de> for VerifyingKey {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct RawVk {
            rom: PreprocessedRom,
            initial_ram: SparseInitialRam,
            rom_digest: [u8; 32],
            initial_ram_digest: [u8; 32],
        }
        let raw = RawVk::deserialize(deserializer)?;
        raw.rom.validate().map_err(serde::de::Error::custom)?;
        raw.initial_ram
            .validate(raw.rom.ram_addr_bits)
            .map_err(serde::de::Error::custom)?;
        if rom_digest(&raw.rom) != raw.rom_digest {
            return Err(serde::de::Error::custom("verifying key ROM digest mismatch"));
        }
        if raw.initial_ram.digest(raw.rom.ram_addr_bits) != raw.initial_ram_digest {
            return Err(serde::de::Error::custom(
                "verifying key initial RAM digest mismatch",
            ));
        }
        Ok(Self {
            rom: raw.rom,
            initial_ram: raw.initial_ram,
            rom_digest: raw.rom_digest,
            initial_ram_digest: raw.initial_ram_digest,
        })
    }
}

const MAX_DESERIALIZE_BYTES: u64 = 512 * 1024 * 1024;

pub(crate) fn bincode_deserialize_limited<T: serde::de::DeserializeOwned>(
    bytes: &[u8],
) -> Result<T, bincode::Error> {
    use bincode::Options;
    bincode::DefaultOptions::new()
        .with_fixint_encoding()
        .allow_trailing_bytes()
        .with_limit(MAX_DESERIALIZE_BYTES)
        .deserialize(bytes)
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

    /// Canonical 32-byte verifying-key digest (`SHA256("magnetar-vk-v1" || rom_digest || initial_ram_digest)`)
    /// used to identify this program inside deferred proof composition (`SYS_VERIFY_DEFERRED`).
    pub fn vk_digest(&self) -> [u8; 32] {
        compute_vk_digest(&self.rom_digest, &self.initial_ram_digest)
    }

    /// Access the underlying `PreprocessedRom`.
    pub fn rom(&self) -> &PreprocessedRom {
        &self.rom
    }

    /// Access the underlying `SparseInitialRam`.
    pub fn initial_ram(&self) -> &SparseInitialRam {
        &self.initial_ram
    }

    /// Compute the succinct [`CommittedRomHeader`] for this verifying key.
    pub fn committed_rom_header(&self) -> Result<CommittedRomHeader, SdkError> {
        Ok(CommittedRom::from_rom(&self.rom)?.header)
    }

    /// Serialize this verifying key to bytes (`bincode`).
    pub fn to_bytes(&self) -> Result<Vec<u8>, SdkError> {
        Ok(bincode::serialize(self)?)
    }

    /// Deserialize a verifying key from bytes (`bincode`) and validate its digests.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, SdkError> {
        let vk: Self = bincode_deserialize_limited(bytes)?;
        if rom_digest(&vk.rom) != vk.rom_digest {
            return Err(SdkError::Verify("verifying key ROM digest mismatch"));
        }
        if vk.initial_ram.digest(vk.rom.ram_addr_bits) != vk.initial_ram_digest {
            return Err(SdkError::Verify("verifying key initial RAM digest mismatch"));
        }
        Ok(vk)
    }
}

/// Succinct verifying key for verifying recursive root proofs (`ProofKind::Recursive` and
/// `ProofKind::RecursiveZk`) without loading the full verifier ELF or `PreprocessedRom`.
#[derive(Clone, Debug, Serialize)]
pub struct RecursiveVerifyingKey {
    verifier_rom_hdr: CommittedRomHeader,
    verifier_init_ram: SparseInitialRam,
    verifier_rom_digest: [u8; 32],
    verifier_init_ram_digest: [u8; 32],
}

impl<'de> Deserialize<'de> for RecursiveVerifyingKey {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct RawRvk {
            verifier_rom_hdr: CommittedRomHeader,
            verifier_init_ram: SparseInitialRam,
            verifier_rom_digest: [u8; 32],
            verifier_init_ram_digest: [u8; 32],
        }
        let raw = RawRvk::deserialize(deserializer)?;
        raw.verifier_rom_hdr
            .validate()
            .map_err(serde::de::Error::custom)?;
        raw.verifier_init_ram
            .validate(raw.verifier_rom_hdr.ram_addr_bits)
            .map_err(serde::de::Error::custom)?;
        if committed_rom_digest(&raw.verifier_rom_hdr) != raw.verifier_rom_digest {
            return Err(serde::de::Error::custom(
                "recursive verifying key ROM digest mismatch",
            ));
        }
        if raw
            .verifier_init_ram
            .digest(raw.verifier_rom_hdr.ram_addr_bits)
            != raw.verifier_init_ram_digest
        {
            return Err(serde::de::Error::custom(
                "recursive verifying key initial RAM digest mismatch",
            ));
        }
        Ok(Self {
            verifier_rom_hdr: raw.verifier_rom_hdr,
            verifier_init_ram: raw.verifier_init_ram,
            verifier_rom_digest: raw.verifier_rom_digest,
            verifier_init_ram_digest: raw.verifier_init_ram_digest,
        })
    }
}

impl RecursiveVerifyingKey {
    /// Construct from a [`RecursiveProver`]'s succinct verifier commitments.
    pub fn from_prover(prover: &RecursiveProver) -> Self {
        Self {
            verifier_rom_hdr: prover.verifier_committed_rom.header.clone(),
            verifier_init_ram: prover.verifier_init_ram.clone(),
            verifier_rom_digest: prover.verifier_rom_digest,
            verifier_init_ram_digest: prover.verifier_init_ram_digest,
        }
    }

    /// Succinct `CommittedRomHeader` of the bare-metal recursion verifier ELF.
    pub fn verifier_rom_header(&self) -> &CommittedRomHeader {
        &self.verifier_rom_hdr
    }

    /// Sparse initial RAM of the bare-metal recursion verifier ELF.
    pub fn verifier_init_ram(&self) -> &SparseInitialRam {
        &self.verifier_init_ram
    }

    /// 32-byte digest of the verifier ELF's committed ROM.
    pub fn verifier_rom_digest(&self) -> [u8; 32] {
        self.verifier_rom_digest
    }

    /// 32-byte digest of the verifier ELF's sparse initial RAM.
    pub fn verifier_init_ram_digest(&self) -> [u8; 32] {
        self.verifier_init_ram_digest
    }

    /// Serialize this recursive verifying key to bytes (`bincode`).
    pub fn to_bytes(&self) -> Result<Vec<u8>, SdkError> {
        Ok(bincode::serialize(self)?)
    }

    /// Deserialize a recursive verifying key from bytes (`bincode`) and validate its digests.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, SdkError> {
        let rvk: Self = bincode_deserialize_limited(bytes)?;
        if committed_rom_digest(&rvk.verifier_rom_hdr) != rvk.verifier_rom_digest {
            return Err(SdkError::Verify(
                "recursive verifying key ROM digest mismatch",
            ));
        }
        if rvk
            .verifier_init_ram
            .digest(rvk.verifier_rom_hdr.ram_addr_bits)
            != rvk.verifier_init_ram_digest
        {
            return Err(SdkError::Verify(
                "recursive verifying key initial RAM digest mismatch",
            ));
        }
        Ok(rvk)
    }
}

/// Succinct verifying key for verifying constant-size compressed continuation root proofs
/// (`ProofKind::ContinuationRecursive` and `ProofKind::ContinuationRecursiveZk`) in `O(1)` time.
#[derive(Clone, Debug, Serialize)]
pub struct ContinuationVerifyingKey {
    leaf_verifier_rom_digest: [u8; 32],
    leaf_verifier_init_ram_digest: [u8; 32],
    join_verifier_rom_hdr: CommittedRomHeader,
    join_verifier_init_ram: SparseInitialRam,
    join_verifier_rom_digest: [u8; 32],
    join_verifier_init_ram_digest: [u8; 32],
}

impl<'de> Deserialize<'de> for ContinuationVerifyingKey {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct RawCvk {
            leaf_verifier_rom_digest: [u8; 32],
            leaf_verifier_init_ram_digest: [u8; 32],
            join_verifier_rom_hdr: CommittedRomHeader,
            join_verifier_init_ram: SparseInitialRam,
            join_verifier_rom_digest: [u8; 32],
            join_verifier_init_ram_digest: [u8; 32],
        }
        let raw = RawCvk::deserialize(deserializer)?;
        raw.join_verifier_rom_hdr
            .validate()
            .map_err(serde::de::Error::custom)?;
        raw.join_verifier_init_ram
            .validate(raw.join_verifier_rom_hdr.ram_addr_bits)
            .map_err(serde::de::Error::custom)?;
        if committed_rom_digest(&raw.join_verifier_rom_hdr) != raw.join_verifier_rom_digest {
            return Err(serde::de::Error::custom(
                "continuation verifying key join ROM digest mismatch",
            ));
        }
        if raw
            .join_verifier_init_ram
            .digest(raw.join_verifier_rom_hdr.ram_addr_bits)
            != raw.join_verifier_init_ram_digest
        {
            return Err(serde::de::Error::custom(
                "continuation verifying key join initial RAM digest mismatch",
            ));
        }
        Ok(Self {
            leaf_verifier_rom_digest: raw.leaf_verifier_rom_digest,
            leaf_verifier_init_ram_digest: raw.leaf_verifier_init_ram_digest,
            join_verifier_rom_hdr: raw.join_verifier_rom_hdr,
            join_verifier_init_ram: raw.join_verifier_init_ram,
            join_verifier_rom_digest: raw.join_verifier_rom_digest,
            join_verifier_init_ram_digest: raw.join_verifier_init_ram_digest,
        })
    }
}

impl ContinuationVerifyingKey {
    /// Construct from a [`ContinuationRecursiveProver`]'s succinct lift/join verifier commitments.
    pub fn from_prover(prover: &ContinuationRecursiveProver) -> Self {
        Self {
            leaf_verifier_rom_digest: prover.lift.verifier_rom_digest,
            leaf_verifier_init_ram_digest: prover.lift.verifier_init_ram_digest,
            join_verifier_rom_hdr: prover.join.verifier_committed_rom.header.clone(),
            join_verifier_init_ram: prover.join.verifier_init_ram.clone(),
            join_verifier_rom_digest: prover.join.verifier_rom_digest,
            join_verifier_init_ram_digest: prover.join.verifier_init_ram_digest,
        }
    }

    pub fn leaf_verifier_rom_digest(&self) -> [u8; 32] {
        self.leaf_verifier_rom_digest
    }

    pub fn leaf_verifier_init_ram_digest(&self) -> [u8; 32] {
        self.leaf_verifier_init_ram_digest
    }

    pub fn join_verifier_rom_header(&self) -> &CommittedRomHeader {
        &self.join_verifier_rom_hdr
    }

    pub fn join_verifier_init_ram(&self) -> &SparseInitialRam {
        &self.join_verifier_init_ram
    }

    pub fn join_verifier_rom_digest(&self) -> [u8; 32] {
        self.join_verifier_rom_digest
    }

    pub fn join_verifier_init_ram_digest(&self) -> [u8; 32] {
        self.join_verifier_init_ram_digest
    }

    /// Serialize this continuation verifying key to bytes (`bincode`).
    pub fn to_bytes(&self) -> Result<Vec<u8>, SdkError> {
        Ok(bincode::serialize(self)?)
    }

    /// Deserialize a continuation verifying key from bytes (`bincode`) and validate its digests.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, SdkError> {
        let cvk: Self = bincode_deserialize_limited(bytes)?;
        if committed_rom_digest(&cvk.join_verifier_rom_hdr) != cvk.join_verifier_rom_digest {
            return Err(SdkError::Verify(
                "continuation verifying key join ROM digest mismatch",
            ));
        }
        if cvk
            .join_verifier_init_ram
            .digest(cvk.join_verifier_rom_hdr.ram_addr_bits)
            != cvk.join_verifier_init_ram_digest
        {
            return Err(SdkError::Verify(
                "continuation verifying key join initial RAM digest mismatch",
            ));
        }
        Ok(cvk)
    }
}

/// Summary returned by [`ProverClient::execute`] (fast dry-run without generating a proof).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecutionSummary {
    pub public_outputs: PublicOutputs,
    pub executed_cycles: usize,
    pub log_cycles: usize,
    /// Captured guest stdout (`SYS_WRITE` to `fd = 1`).
    pub stdout: Vec<u8>,
    /// Captured guest stderr (`SYS_WRITE` to `fd = 2`).
    pub stderr: Vec<u8>,
    /// Ordered `(vk_digest, pub_io_digest)` deferred verification claims emitted via `SYS_VERIFY_DEFERRED`.
    pub deferred_claims: Vec<([u8; 32], [u8; 32])>,
}

impl ExecutionSummary {
    /// Lossy UTF-8 view of captured guest stdout (`fd = 1`).
    pub fn stdout_str(&self) -> String {
        String::from_utf8_lossy(&self.stdout).into_owned()
    }

    /// Lossy UTF-8 view of captured guest stderr (`fd = 2`).
    pub fn stderr_str(&self) -> String {
        String::from_utf8_lossy(&self.stderr).into_owned()
    }
}

/// Domain separator for canonical verifying-key digests.
pub const VK_DIGEST_DOMAIN: &[u8] = b"magnetar-vk-v1";
/// Domain separator for chaining deferred inner proof claims (`magnetar_guest::io::verify_deferred`).
pub const DEFERRED_CHAIN_DOMAIN: &[u8] = b"magnetar-deferred-v1";
/// Domain separator for binding `(user_public_outputs, deferred_acc)` into outer `SYS_COMMIT`.
pub const COMPOSED_IO_DOMAIN: &[u8] = b"magnetar-composed-io-v1";

/// Compute canonical 32-byte VK digest `SHA256("magnetar-vk-v1" || rom_digest || initial_ram_digest)`.
pub fn compute_vk_digest(rom_digest_bytes: &[u8; 32], initial_ram_digest: &[u8; 32]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(VK_DIGEST_DOMAIN);
    h.update(rom_digest_bytes);
    h.update(initial_ram_digest);
    h.finalize().into()
}

/// Recompute the exact SHA-256 deferred-verification accumulator matching `magnetar_guest::io::verify_deferred`.
pub fn compute_deferred_accumulator(claims: &[([u8; 32], [u8; 32])]) -> [u8; 32] {
    let mut acc = [0u8; 32];
    for (vk_d, io_d) in claims {
        let mut h = Sha256::new();
        h.update(DEFERRED_CHAIN_DOMAIN);
        h.update(acc);
        h.update(vk_d);
        h.update(io_d);
        acc = h.finalize().into();
    }
    acc
}

/// Recompute the exact outer `SYS_COMMIT` digest matching `magnetar_guest::io::commit_composed`.
pub fn compute_composed_io_digest(
    user_public_io_digest: &[u8; 32],
    deferred_acc: &[u8; 32],
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(COMPOSED_IO_DOMAIN);
    h.update(user_public_io_digest);
    h.update(deferred_acc);
    h.finalize().into()
}

/// One verified inner proof bundled into a [`ComposedProof`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ComposedInnerProof {
    pub vk: VerifyingKey,
    pub proof: ProofBundle,
}

/// Composed MagnetarVM proof binding an outer guest proof that invokes `verify_deferred` /
/// `commit_composed` together with all referenced inner proofs.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ComposedProof {
    pub outer_proof: ProofBundle,
    pub user_public_outputs: PublicOutputs,
    pub inner_proofs: Vec<ComposedInnerProof>,
}

impl ComposedProof {
    /// Serialize this composed proof bundle to bytes (`bincode`).
    pub fn to_bytes(&self) -> Result<Vec<u8>, SdkError> {
        Ok(bincode::serialize(self)?)
    }

    /// Deserialize a composed proof bundle from bytes (`bincode`).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, SdkError> {
        Ok(bincode_deserialize_limited(bytes)?)
    }
}

/// Underlying cryptographic proof variant inside a [`ProofBundle`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum ProofKind {
    /// Single-segment transparent (non-ZK) Magnetar proof with bound `SYS_COMMIT` outputs.
    Single(CommittedProof),
    /// Single-segment 120-bit Zero-Knowledge Magnetar proof with bound `SYS_COMMIT` outputs.
    SingleZk(CommittedZkProof),
    /// Multi-segment continuation transparent (non-ZK) proof (linear challenge schedule).
    Segmented(SegmentedProof),
    /// Multi-segment continuation 120-bit Zero-Knowledge proof (linear challenge schedule).
    SegmentedZk(SegmentedZkProof),
    /// Multi-segment continuation transparent (non-ZK) proof with tree-recursion challenge schedule.
    SegmentedTree(SegmentedProof),
    /// Multi-segment continuation 120-bit ZK proof with tree-recursion challenge schedule.
    SegmentedZkTree(SegmentedZkProof),
    /// Constant-size recursive root transparent (non-ZK) proof over `statement.num_verified_proofs` leaves.
    Recursive {
        statement: RecursionStatement,
        proof: Box<CommittedProof>,
    },
    /// Constant-size 120-bit Zero-Knowledge recursive root proof over `statement.num_verified_proofs` leaves.
    RecursiveZk {
        statement: RecursionStatement,
        proof: Box<CommittedZkProof>,
    },
    /// Constant-size transparent (non-ZK) recursive root proof compressing an `S`-segment continuation.
    ContinuationRecursive {
        statement: ContinuationStatement,
        proof: Box<CommittedProof>,
    },
    /// Constant-size 120-bit ZK recursive root proof compressing an `S`-segment continuation.
    ContinuationRecursiveZk {
        statement: ContinuationStatement,
        proof: Box<CommittedZkProof>,
    },
}

/// Self-contained, serializable MagnetarVM proof bundle.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProofBundle {
    pub kind: ProofKind,
    pub public_outputs: PublicOutputs,
    pub executed_cycles: usize,
}

impl ProofBundle {
    /// Return `true` if this proof bundle is self-contained 120-bit Zero-Knowledge
    /// (`SingleZk`, `RecursiveZk`, or `ContinuationRecursiveZk`).
    ///
    /// Note: Uncompressed `SegmentedZk` / `SegmentedZkTree` bundles mask every per-segment
    /// subproof in ZK, but still carry cross-segment boundaries prior to compression via
    /// [`ContinuationRecursiveClient::compress_zk`] (see [`ProofBundle::has_zk_segments`]).
    pub fn is_zk(&self) -> bool {
        matches!(
            self.kind,
            ProofKind::SingleZk(_)
                | ProofKind::RecursiveZk { .. }
                | ProofKind::ContinuationRecursiveZk { .. }
        )
    }

    /// Return `true` if all underlying segment proofs use 120-bit ZK masking (including
    /// uncompressed `SegmentedZk` / `SegmentedZkTree` continuation witness bundles).
    pub fn has_zk_segments(&self) -> bool {
        matches!(
            self.kind,
            ProofKind::SingleZk(_)
                | ProofKind::SegmentedZk(_)
                | ProofKind::SegmentedZkTree(_)
                | ProofKind::RecursiveZk { .. }
                | ProofKind::ContinuationRecursiveZk { .. }
        )
    }

    /// Return `true` if this proof uses multi-segment continuations (uncompressed).
    pub fn is_segmented(&self) -> bool {
        matches!(
            self.kind,
            ProofKind::Segmented(_)
                | ProofKind::SegmentedZk(_)
                | ProofKind::SegmentedTree(_)
                | ProofKind::SegmentedZkTree(_)
        )
    }

    /// Return `true` if this proof is a constant-size recursive root proof.
    pub fn is_recursive(&self) -> bool {
        matches!(
            self.kind,
            ProofKind::Recursive { .. }
                | ProofKind::RecursiveZk { .. }
                | ProofKind::ContinuationRecursive { .. }
                | ProofKind::ContinuationRecursiveZk { .. }
        )
    }

    /// Access the recursive [`RecursionStatement`] when this is a tree/IVC recursive bundle.
    pub fn recursion_statement(&self) -> Option<&RecursionStatement> {
        match &self.kind {
            ProofKind::Recursive { statement, .. } | ProofKind::RecursiveZk { statement, .. } => {
                Some(statement)
            }
            _ => None,
        }
    }

    /// Access the [`ContinuationStatement`] when this is a compressed continuation root bundle.
    pub fn continuation_statement(&self) -> Option<&ContinuationStatement> {
        match &self.kind {
            ProofKind::ContinuationRecursive { statement, .. }
            | ProofKind::ContinuationRecursiveZk { statement, .. } => Some(statement),
            _ => None,
        }
    }

    /// Number of proved segments or folded leaf proofs (`1` for single-shot proofs).
    pub fn num_segments(&self) -> usize {
        match &self.kind {
            ProofKind::Single(_) | ProofKind::SingleZk(_) => 1,
            ProofKind::Segmented(p) | ProofKind::SegmentedTree(p) => p.segments.len(),
            ProofKind::SegmentedZk(p) | ProofKind::SegmentedZkTree(p) => p.segments.len(),
            ProofKind::Recursive { statement, .. } | ProofKind::RecursiveZk { statement, .. } => {
                statement.num_verified_proofs as usize
            }
            ProofKind::ContinuationRecursive { statement, .. }
            | ProofKind::ContinuationRecursiveZk { statement, .. } => {
                statement.total_segments as usize
            }
        }
    }

    /// Serialize this proof bundle to bytes (`bincode`).
    pub fn to_bytes(&self) -> Result<Vec<u8>, SdkError> {
        Ok(bincode::serialize(self)?)
    }

    /// Deserialize a proof bundle from bytes (`bincode`).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, SdkError> {
        Ok(bincode_deserialize_limited(bytes)?)
    }
}

/// High-level client for setting up, executing, profiling, proving, and verifying MagnetarVM guests.
#[derive(Clone, Default)]
pub struct ProverClient {
    ccs_registry: CcsPluginRegistry,
}

impl std::fmt::Debug for ProverClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProverClient")
            .field("custom_ccs_mask", &self.ccs_registry.custom_ccs_mask())
            .finish()
    }
}

impl ProverClient {
    /// Create a new local CPU `ProverClient`.
    pub fn new() -> Self {
        Self {
            ccs_registry: CcsPluginRegistry::new(),
        }
    }

    /// Register a pluggable custom Structured CCS coprocessor plugin (`ecall 0x0200 + slot`).
    pub fn with_ccs_plugin(
        mut self,
        plugin: std::sync::Arc<dyn CcsCoprocessorPlugin>,
    ) -> Result<Self, SdkError> {
        self.ccs_registry.register(plugin)?;
        Ok(self)
    }

    /// Access the registered custom CCS plugin registry.
    pub fn ccs_registry(&self) -> &CcsPluginRegistry {
        &self.ccs_registry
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
        let precompile_cfg = PrecompileConfig::auto(&loaded.program);
        let rom = preprocess_rv64i_with_ccs(
            &loaded.program,
            &loaded.config,
            loaded.ram_addr_bits,
            precompile_cfg,
            if self.ccs_registry.is_empty() {
                None
            } else {
                Some(&self.ccs_registry)
            },
        )?;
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
        let precompile_cfg = PrecompileConfig::auto(program);
        let rom = preprocess_rv64i_with_ccs(
            program,
            config,
            ram_addr_bits,
            precompile_cfg,
            if self.ccs_registry.is_empty() {
                None
            } else {
                Some(&self.ccs_registry)
            },
        )?;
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
        let seg = execute_to_halt_auto_pad_with_ccs(
            &pk.rom,
            &pk.initial_ram,
            &mut hints,
            max_cycles,
            if self.ccs_registry.is_empty() {
                None
            } else {
                Some(&self.ccs_registry)
            },
        )?;
        let pub_words: [u64; 4] = seg.end_regs[REG_PUB_IO_0 as usize..REG_PUB_IO_0 as usize + 4]
            .try_into()
            .unwrap();
        let log_cycles = seg.trace.log_cycles;
        Ok(ExecutionSummary {
            public_outputs: PublicOutputs::from_u64s(pub_words),
            executed_cycles: seg.trace.executed_cycles,
            log_cycles,
            stdout: seg.trace.stdout,
            stderr: seg.trace.stderr,
            deferred_claims: seg.trace.deferred_claims,
        })
    }

    /// Execute and prove an outer guest that defers verification of `inner_proofs` via
    /// `SYS_VERIFY_DEFERRED` (`magnetar_guest::io::verify_deferred`) and commits
    /// `commit_composed(user_public_outputs)`.
    ///
    /// Verifies every inner proof, confirms that the outer guest's emitted `deferred_claims`
    /// match `inner_proofs` in exact order, confirms the outer guest's `SYS_COMMIT` matches
    /// `compute_composed_io_digest(user_public_outputs, deferred_acc)`, and proves the outer guest.
    pub fn prove_composed(
        &self,
        outer_pk: &ProvingKey,
        outer_stdin: &StdinBuilder,
        user_public_outputs: PublicOutputs,
        inner_proofs: Vec<ComposedInnerProof>,
        zk: bool,
        seed: Option<[u8; 32]>,
    ) -> Result<ComposedProof, SdkError> {
        let mut expected_claims = Vec::with_capacity(inner_proofs.len());
        for inner in &inner_proofs {
            self.verify(&inner.vk, &inner.proof)?;
            expected_claims.push((inner.vk.vk_digest(), *inner.proof.public_outputs.as_bytes()));
        }

        let exec = self.execute(outer_pk, outer_stdin)?;
        if exec.deferred_claims != expected_claims {
            return Err(SdkError::Verify(
                "outer guest SYS_VERIFY_DEFERRED claims do not match supplied inner_proofs",
            ));
        }
        let acc = compute_deferred_accumulator(&expected_claims);
        let expected_commit = compute_composed_io_digest(user_public_outputs.as_bytes(), &acc);
        if exec.public_outputs.as_bytes() != &expected_commit {
            return Err(SdkError::Verify(
                "outer guest SYS_COMMIT does not match composed_io_digest(user_public_outputs, deferred_acc)",
            ));
        }

        let mut builder = self.prove(outer_pk, outer_stdin);
        if zk {
            builder = builder.zk();
        }
        if let Some(s) = seed {
            builder = builder.seed(s);
        }
        let outer_proof = builder.run()?;
        Ok(ComposedProof {
            outer_proof,
            user_public_outputs,
            inner_proofs,
        })
    }

    /// Verify a [`ComposedProof`] end-to-end:
    /// 1. Verify every inner proof against its [`VerifyingKey`].
    /// 2. Recompute the exact `deferred_acc` SHA-256 chain from the verified `(vk_digest, pub_io)` pairs.
    /// 3. Verify that `outer_proof.public_outputs == compute_composed_io_digest(user_public_outputs, deferred_acc)`.
    /// 4. Verify `outer_proof` against `outer_vk`.
    pub fn verify_composed(
        &self,
        outer_vk: &VerifyingKey,
        composed: &ComposedProof,
    ) -> Result<(), SdkError> {
        let mut claims = Vec::with_capacity(composed.inner_proofs.len());
        for inner in &composed.inner_proofs {
            self.verify(&inner.vk, &inner.proof)?;
            let fresh_rom_d = rom_digest(&inner.vk.rom);
            let fresh_ram_d = inner.vk.initial_ram.digest(inner.vk.rom.ram_addr_bits);
            let fresh_vk_d = compute_vk_digest(&fresh_rom_d, &fresh_ram_d);
            claims.push((fresh_vk_d, *inner.proof.public_outputs.as_bytes()));
        }
        let deferred_acc = compute_deferred_accumulator(&claims);
        let expected_outer_commit =
            compute_composed_io_digest(composed.user_public_outputs.as_bytes(), &deferred_acc);
        if composed.outer_proof.public_outputs.as_bytes() != &expected_outer_commit {
            return Err(SdkError::Verify(
                "composed outer proof SYS_COMMIT digest mismatch against verified inner claims",
            ));
        }
        self.verify(outer_vk, &composed.outer_proof)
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
            tree_challenges: false,
            committed_rom: None,
            ccs_registry: if self.ccs_registry.is_empty() {
                None
            } else {
                Some(&self.ccs_registry)
            },
        }
    }

    /// Initialize a bare-metal recursive prover client from a compiled recursion verifier ELF
    /// (`magnetar-recursion-guest` for Non-ZK or `magnetar-recursion-zk-guest` for 120-bit ZK).
    pub fn setup_recursive_elf(
        &self,
        verifier_elf_bytes: &[u8],
        max_cycles: usize,
    ) -> Result<RecursiveClient, SdkError> {
        let prover = RecursiveProver::from_elf_bytes(verifier_elf_bytes, max_cycles)?;
        Ok(RecursiveClient { prover })
    }

    /// Initialize a bare-metal continuation-to-tree-recursion client from compiled `lift` and `join`
    /// RV64I verifier ELFs (`cont-lift-[zk-]guest` + `cont-join-[zk-]guest`).
    pub fn setup_continuation_recursive_elfs(
        &self,
        lift_elf_bytes: &[u8],
        join_elf_bytes: &[u8],
        max_cycles: usize,
    ) -> Result<ContinuationRecursiveClient, SdkError> {
        let prover =
            ContinuationRecursiveProver::from_elf_bytes(lift_elf_bytes, join_elf_bytes, max_cycles)?;
        Ok(ContinuationRecursiveClient { prover })
    }

    /// Verify a single-shot proof bundle against a succinct [`CommittedRomHeader`] (`O(1)` ROM cost).
    pub fn verify_committed_rom(
        &self,
        rom_hdr: &CommittedRomHeader,
        initial_ram: &SparseInitialRam,
        bundle: &ProofBundle,
    ) -> Result<(), SdkError> {
        self.verify_committed_rom_with_ccs(rom_hdr, &[], initial_ram, bundle)
    }

    /// Verify a single-shot or segmented proof bundle against a succinct [`CommittedRomHeader`]
    /// and custom CCS specifications.
    pub fn verify_committed_rom_with_ccs(
        &self,
        rom_hdr: &CommittedRomHeader,
        ccs_specs: &[DualCcsSpec],
        initial_ram: &SparseInitialRam,
        bundle: &ProofBundle,
    ) -> Result<(), SdkError> {
        let r1cs = build_dual_cpu_r1cs(rom_hdr.rom_base, rom_hdr.ram_base);
        match &bundle.kind {
            ProofKind::Single(proof) => {
                verify_committed_magnetar_with_rom_header_and_ccs(
                    rom_hdr,
                    ccs_specs,
                    initial_ram,
                    proof,
                    Some(&r1cs),
                )?;
                if proof.public_io_digest() != *bundle.public_outputs.as_bytes() {
                    return Err(SdkError::Verify("bundle public_outputs mismatch"));
                }
            }
            ProofKind::SingleZk(proof) => {
                verify_committed_magnetar_zk_with_rom_header_and_ccs(
                    rom_hdr,
                    ccs_specs,
                    initial_ram,
                    proof,
                    Some(&r1cs),
                )?;
                if proof.public_io_digest() != *bundle.public_outputs.as_bytes() {
                    return Err(SdkError::Verify("bundle public_outputs mismatch"));
                }
            }
            ProofKind::SegmentedTree(proof) => {
                verify_segmented_tree_committed_rom_with_ccs(
                    rom_hdr,
                    ccs_specs,
                    initial_ram,
                    proof,
                )?;
                if proof.public_io_digest != *bundle.public_outputs.as_bytes() {
                    return Err(SdkError::Verify("bundle public_outputs mismatch"));
                }
            }
            ProofKind::SegmentedZkTree(proof) => {
                verify_segmented_zk_tree_committed_rom_with_ccs(
                    rom_hdr,
                    ccs_specs,
                    initial_ram,
                    proof,
                )?;
                if proof.public_io_digest != *bundle.public_outputs.as_bytes() {
                    return Err(SdkError::Verify("bundle public_outputs mismatch"));
                }
            }
            _ => {
                return Err(SdkError::Verify(
                    "verify_committed_rom only supports Single / SingleZk / SegmentedTree / SegmentedZkTree bundles",
                ));
            }
        }
        Ok(())
    }

    /// Verify a constant-size recursive root [`ProofBundle`] (`ProofKind::Recursive` or
    /// `ProofKind::RecursiveZk`) against a succinct [`RecursiveVerifyingKey`] and the
    /// expected application `(app_rom_digest, app_init_ram_digest)`.
    pub fn verify_recursive(
        &self,
        rvk: &RecursiveVerifyingKey,
        expected_app_rom_digest: &[u8; 32],
        expected_app_ram_digest: &[u8; 32],
        bundle: &ProofBundle,
    ) -> Result<(), SdkError> {
        let r1cs = build_dual_cpu_r1cs(
            rvk.verifier_rom_hdr.rom_base,
            rvk.verifier_rom_hdr.ram_base,
        );
        let check_stmt = |stmt: &RecursionStatement, pub_io: [u8; 32]| -> Result<(), SdkError> {
            if stmt.num_verified_proofs == 0 {
                return Err(SdkError::Verify("recursive statement has zero proofs"));
            }
            if stmt.verifier_rom_digest != rvk.verifier_rom_digest
                || stmt.verifier_init_ram_digest != rvk.verifier_init_ram_digest
            {
                return Err(SdkError::Verify("recursive verifier identity mismatch"));
            }
            if &stmt.app_rom_digest != expected_app_rom_digest {
                return Err(SdkError::Verify("recursive app_rom_digest mismatch"));
            }
            if &stmt.app_init_ram_digest != expected_app_ram_digest {
                return Err(SdkError::Verify("recursive app_init_ram_digest mismatch"));
            }
            if pub_io != stmt.digest() {
                return Err(SdkError::Verify(
                    "recursive root proof SYS_COMMIT != statement.digest()",
                ));
            }
            if stmt.folded_io_digest != *bundle.public_outputs.as_bytes() {
                return Err(SdkError::Verify("bundle public_outputs != folded_io_digest"));
            }
            Ok(())
        };

        match &bundle.kind {
            ProofKind::Recursive { statement, proof } => {
                check_stmt(statement, proof.public_io_digest())?;
                verify_committed_magnetar_with_rom_header(
                    &rvk.verifier_rom_hdr,
                    &rvk.verifier_init_ram,
                    proof,
                    Some(&r1cs),
                )?;
            }
            ProofKind::RecursiveZk { statement, proof } => {
                check_stmt(statement, proof.public_io_digest())?;
                verify_committed_magnetar_zk_with_rom_header(
                    &rvk.verifier_rom_hdr,
                    &rvk.verifier_init_ram,
                    proof,
                    Some(&r1cs),
                )?;
            }
            _ => {
                return Err(SdkError::Verify(
                    "verify_recursive requires ProofKind::Recursive or ProofKind::RecursiveZk",
                ));
            }
        }
        Ok(())
    }

    /// Verify a constant-size compressed continuation root [`ProofBundle`]
    /// (`ProofKind::ContinuationRecursive` or `ProofKind::ContinuationRecursiveZk`)
    /// against a succinct [`ContinuationVerifyingKey`] in `O(1)` time.
    pub fn verify_continuation_recursive(
        &self,
        cvk: &ContinuationVerifyingKey,
        expected_app_rom_digest: &[u8; 32],
        expected_app_ram_digest: &[u8; 32],
        bundle: &ProofBundle,
    ) -> Result<(), SdkError> {
        let r1cs = build_dual_cpu_r1cs(
            cvk.join_verifier_rom_hdr.rom_base,
            cvk.join_verifier_rom_hdr.ram_base,
        );
        let check_app_and_pub = |stmt: &ContinuationStatement| -> Result<(), SdkError> {
            if &stmt.app_rom_digest != expected_app_rom_digest {
                return Err(SdkError::Verify("continuation app_rom_digest mismatch"));
            }
            if &stmt.app_init_ram_digest != expected_app_ram_digest {
                return Err(SdkError::Verify("continuation app_init_ram_digest mismatch"));
            }
            if stmt.pub_io_digest != *bundle.public_outputs.as_bytes() {
                return Err(SdkError::Verify(
                    "bundle public_outputs != continuation pub_io_digest",
                ));
            }
            Ok(())
        };

        match &bundle.kind {
            ProofKind::ContinuationRecursive { statement, proof } => {
                check_app_and_pub(statement)?;
                magnetar_fast::tree_recursion::verify_continuation_root_with_vk_for_app(
                    &cvk.leaf_verifier_rom_digest,
                    &cvk.leaf_verifier_init_ram_digest,
                    &cvk.join_verifier_rom_hdr,
                    &cvk.join_verifier_init_ram,
                    expected_app_rom_digest,
                    expected_app_ram_digest,
                    statement,
                    proof,
                    Some(&r1cs),
                )?;
            }
            ProofKind::ContinuationRecursiveZk { statement, proof } => {
                check_app_and_pub(statement)?;
                magnetar_fast::tree_recursion::verify_continuation_root_zk_with_vk_for_app(
                    &cvk.leaf_verifier_rom_digest,
                    &cvk.leaf_verifier_init_ram_digest,
                    &cvk.join_verifier_rom_hdr,
                    &cvk.join_verifier_init_ram,
                    expected_app_rom_digest,
                    expected_app_ram_digest,
                    statement,
                    proof,
                    Some(&r1cs),
                )?;
            }
            _ => {
                return Err(SdkError::Verify(
                    "verify_continuation_recursive requires ContinuationRecursive or ContinuationRecursiveZk",
                ));
            }
        }
        Ok(())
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
            ProofKind::SegmentedTree(proof) => {
                verify_segmented_tree(&vk.rom, &vk.initial_ram, proof)?;
                if proof.public_io_digest != *bundle.public_outputs.as_bytes() {
                    return Err(SdkError::Verify("bundle public_outputs mismatch"));
                }
            }
            ProofKind::SegmentedZkTree(proof) => {
                verify_segmented_zk_tree(&vk.rom, &vk.initial_ram, proof)?;
                if proof.public_io_digest != *bundle.public_outputs.as_bytes() {
                    return Err(SdkError::Verify("bundle public_outputs mismatch"));
                }
            }
            ProofKind::Recursive { .. } | ProofKind::RecursiveZk { .. } => {
                return Err(SdkError::Verify(
                    "use verify_recursive with RecursiveVerifyingKey for recursive proofs",
                ));
            }
            ProofKind::ContinuationRecursive { .. }
            | ProofKind::ContinuationRecursiveZk { .. } => {
                return Err(SdkError::Verify(
                    "use verify_continuation_recursive with ContinuationVerifyingKey for continuation root proofs",
                ));
            }
        }
        Ok(())
    }
}

/// High-level client for bare-metal tree recursion and IVC wrapping (`WrapLeaf`, `MergeTwo`,
/// `StepIvc`, and parallel binary-tree folding for both Non-ZK and 120-bit ZK proofs).
pub struct RecursiveClient {
    prover: RecursiveProver,
}

impl RecursiveClient {
    /// Extract the succinct serializable [`RecursiveVerifyingKey`] for this verifier ELF.
    pub fn verifying_key(&self) -> RecursiveVerifyingKey {
        RecursiveVerifyingKey::from_prover(&self.prover)
    }

    /// Borrow the underlying [`RecursiveProver`].
    pub fn prover(&self) -> &RecursiveProver {
        &self.prover
    }

    fn make_rng(seed: Option<[u8; 32]>) -> ZkRng {
        match seed {
            Some(s) => ZkRng::from_seed(s),
            None => ZkRng::from_os(),
        }
    }

    /// Wrap one single-shot leaf proof (`Single` or `SingleZk`) using inline `PreprocessedRom`.
    pub fn wrap_leaf(
        &self,
        app_vk: &VerifyingKey,
        leaf: &ProofBundle,
        seed: Option<[u8; 32]>,
    ) -> Result<ProofBundle, SdkError> {
        match &leaf.kind {
            ProofKind::Single(p) => {
                let (statement, proof, executed_cycles) =
                    self.prover.wrap_leaf(&app_vk.rom, &app_vk.initial_ram, p)?;
                Ok(ProofBundle {
                    public_outputs: PublicOutputs::from_digest(statement.folded_io_digest),
                    kind: ProofKind::Recursive {
                        statement,
                        proof: Box::new(proof),
                    },
                    executed_cycles,
                })
            }
            ProofKind::SingleZk(p) => {
                let mut rng = Self::make_rng(seed);
                let (statement, proof, executed_cycles) = self.prover.wrap_leaf_zk_committed(
                    &app_vk.rom,
                    &app_vk.initial_ram,
                    p,
                    &mut rng,
                )?;
                Ok(ProofBundle {
                    public_outputs: PublicOutputs::from_digest(statement.folded_io_digest),
                    kind: ProofKind::RecursiveZk {
                        statement,
                        proof: Box::new(proof),
                    },
                    executed_cycles,
                })
            }
            _ => Err(SdkError::Verify(
                "wrap_leaf requires ProofKind::Single or ProofKind::SingleZk",
            )),
        }
    }

    /// Wrap one single-shot `CommittedRom`-backed leaf proof (`Single` or `SingleZk`) in `O(1)`
    /// ROM verification cost (ideal for large app ELFs).
    pub fn wrap_leaf_committed_rom(
        &self,
        app_rom_hdr: &CommittedRomHeader,
        app_init_ram: &SparseInitialRam,
        leaf: &ProofBundle,
        seed: Option<[u8; 32]>,
    ) -> Result<ProofBundle, SdkError> {
        match &leaf.kind {
            ProofKind::Single(p) => {
                let (statement, proof, executed_cycles) = self
                    .prover
                    .wrap_leaf_committed_rom(app_rom_hdr, app_init_ram, p)?;
                Ok(ProofBundle {
                    public_outputs: PublicOutputs::from_digest(statement.folded_io_digest),
                    kind: ProofKind::Recursive {
                        statement,
                        proof: Box::new(proof),
                    },
                    executed_cycles,
                })
            }
            ProofKind::SingleZk(p) => {
                let mut rng = Self::make_rng(seed);
                let (statement, proof, executed_cycles) = self
                    .prover
                    .wrap_leaf_zk_committed_rom(app_rom_hdr, app_init_ram, p, &mut rng)?;
                Ok(ProofBundle {
                    public_outputs: PublicOutputs::from_digest(statement.folded_io_digest),
                    kind: ProofKind::RecursiveZk {
                        statement,
                        proof: Box::new(proof),
                    },
                    executed_cycles,
                })
            }
            _ => Err(SdkError::Verify(
                "wrap_leaf_committed_rom requires ProofKind::Single or ProofKind::SingleZk",
            )),
        }
    }

    /// Merge two recursive proofs (`Recursive` + `Recursive` or `RecursiveZk` + `RecursiveZk`).
    pub fn merge_two(
        &self,
        left: &ProofBundle,
        right: &ProofBundle,
        seed: Option<[u8; 32]>,
    ) -> Result<ProofBundle, SdkError> {
        match (&left.kind, &right.kind) {
            (
                ProofKind::Recursive {
                    statement: ls,
                    proof: lp,
                },
                ProofKind::Recursive {
                    statement: rs,
                    proof: rp,
                },
            ) => {
                let (statement, proof, executed_cycles) =
                    self.prover.merge_two(ls, lp, rs, rp)?;
                Ok(ProofBundle {
                    public_outputs: PublicOutputs::from_digest(statement.folded_io_digest),
                    kind: ProofKind::Recursive {
                        statement,
                        proof: Box::new(proof),
                    },
                    executed_cycles,
                })
            }
            (
                ProofKind::RecursiveZk {
                    statement: ls,
                    proof: lp,
                },
                ProofKind::RecursiveZk {
                    statement: rs,
                    proof: rp,
                },
            ) => {
                let mut rng = Self::make_rng(seed);
                let (statement, proof, executed_cycles) =
                    self.prover.merge_two_zk(ls, lp, rs, rp, &mut rng)?;
                Ok(ProofBundle {
                    public_outputs: PublicOutputs::from_digest(statement.folded_io_digest),
                    kind: ProofKind::RecursiveZk {
                        statement,
                        proof: Box::new(proof),
                    },
                    executed_cycles,
                })
            }
            _ => Err(SdkError::Verify(
                "merge_two requires matching Recursive or RecursiveZk bundles",
            )),
        }
    }

    /// Fold one fresh leaf proof into an existing recursive accumulator (`StepIvc`).
    pub fn step_ivc(
        &self,
        acc: &ProofBundle,
        app_vk: &VerifyingKey,
        leaf: &ProofBundle,
        seed: Option<[u8; 32]>,
    ) -> Result<ProofBundle, SdkError> {
        match (&acc.kind, &leaf.kind) {
            (
                ProofKind::Recursive {
                    statement: prev_s,
                    proof: prev_p,
                },
                ProofKind::Single(leaf_p),
            ) => {
                let (statement, proof, executed_cycles) = self.prover.step_ivc(
                    prev_s,
                    prev_p,
                    &app_vk.rom,
                    &app_vk.initial_ram,
                    leaf_p,
                )?;
                Ok(ProofBundle {
                    public_outputs: PublicOutputs::from_digest(statement.folded_io_digest),
                    kind: ProofKind::Recursive {
                        statement,
                        proof: Box::new(proof),
                    },
                    executed_cycles,
                })
            }
            (
                ProofKind::RecursiveZk {
                    statement: prev_s,
                    proof: prev_p,
                },
                ProofKind::SingleZk(leaf_p),
            ) => {
                let mut rng = Self::make_rng(seed);
                let (statement, proof, executed_cycles) = self.prover.step_ivc_zk(
                    prev_s,
                    prev_p,
                    &app_vk.rom,
                    &app_vk.initial_ram,
                    leaf_p,
                    &mut rng,
                )?;
                Ok(ProofBundle {
                    public_outputs: PublicOutputs::from_digest(statement.folded_io_digest),
                    kind: ProofKind::RecursiveZk {
                        statement,
                        proof: Box::new(proof),
                    },
                    executed_cycles,
                })
            }
            _ => Err(SdkError::Verify(
                "step_ivc requires (Recursive, Single) or (RecursiveZk, SingleZk)",
            )),
        }
    }

    /// Fold one `CommittedRom`-backed leaf proof into an existing recursive accumulator in `O(1)` ROM cost.
    pub fn step_ivc_committed_rom(
        &self,
        acc: &ProofBundle,
        app_rom_hdr: &CommittedRomHeader,
        app_init_ram: &SparseInitialRam,
        leaf: &ProofBundle,
        seed: Option<[u8; 32]>,
    ) -> Result<ProofBundle, SdkError> {
        match (&acc.kind, &leaf.kind) {
            (
                ProofKind::Recursive {
                    statement: prev_s,
                    proof: prev_p,
                },
                ProofKind::Single(leaf_p),
            ) => {
                let (statement, proof, executed_cycles) = self.prover.step_ivc_committed_rom(
                    prev_s,
                    prev_p,
                    app_rom_hdr,
                    app_init_ram,
                    leaf_p,
                )?;
                Ok(ProofBundle {
                    public_outputs: PublicOutputs::from_digest(statement.folded_io_digest),
                    kind: ProofKind::Recursive {
                        statement,
                        proof: Box::new(proof),
                    },
                    executed_cycles,
                })
            }
            (
                ProofKind::RecursiveZk {
                    statement: prev_s,
                    proof: prev_p,
                },
                ProofKind::SingleZk(leaf_p),
            ) => {
                let mut rng = Self::make_rng(seed);
                let (statement, proof, executed_cycles) =
                    self.prover.step_ivc_zk_committed_rom(
                        prev_s,
                        prev_p,
                        app_rom_hdr,
                        app_init_ram,
                        leaf_p,
                        &mut rng,
                    )?;
                Ok(ProofBundle {
                    public_outputs: PublicOutputs::from_digest(statement.folded_io_digest),
                    kind: ProofKind::RecursiveZk {
                        statement,
                        proof: Box::new(proof),
                    },
                    executed_cycles,
                })
            }
            _ => Err(SdkError::Verify(
                "step_ivc_committed_rom requires (Recursive, Single) or (RecursiveZk, SingleZk)",
            )),
        }
    }

    /// Fold a slice of single-shot leaf proofs (`Single` or `SingleZk`) via a parallel binary tree.
    pub fn prove_tree(
        &self,
        app_vk: &VerifyingKey,
        leaves: &[ProofBundle],
        seed: Option<[u8; 32]>,
    ) -> Result<ProofBundle, SdkError> {
        if leaves.is_empty() {
            return Err(SdkError::Verify("prove_tree requires at least 1 leaf"));
        }
        match &leaves[0].kind {
            ProofKind::Single(_) => {
                let mut raw = Vec::with_capacity(leaves.len());
                for b in leaves {
                    match &b.kind {
                        ProofKind::Single(p) => raw.push(p.clone()),
                        _ => {
                            return Err(SdkError::Verify(
                                "prove_tree leaves must all share ProofKind::Single",
                            ))
                        }
                    }
                }
                let (statement, proof) =
                    self.prover
                        .prove_tree(&app_vk.rom, &app_vk.initial_ram, &raw)?;
                Ok(ProofBundle {
                    public_outputs: PublicOutputs::from_digest(statement.folded_io_digest),
                    kind: ProofKind::Recursive {
                        statement,
                        proof: Box::new(proof),
                    },
                    executed_cycles: leaves.iter().map(|b| b.executed_cycles).sum(),
                })
            }
            ProofKind::SingleZk(_) => {
                let mut raw = Vec::with_capacity(leaves.len());
                for b in leaves {
                    match &b.kind {
                        ProofKind::SingleZk(p) => raw.push(p.clone()),
                        _ => {
                            return Err(SdkError::Verify(
                                "prove_tree leaves must all share ProofKind::SingleZk",
                            ))
                        }
                    }
                }
                let mut rng = Self::make_rng(seed);
                let (statement, proof) = self.prover.prove_tree_zk(
                    &app_vk.rom,
                    &app_vk.initial_ram,
                    &raw,
                    &mut rng,
                )?;
                Ok(ProofBundle {
                    public_outputs: PublicOutputs::from_digest(statement.folded_io_digest),
                    kind: ProofKind::RecursiveZk {
                        statement,
                        proof: Box::new(proof),
                    },
                    executed_cycles: leaves.iter().map(|b| b.executed_cycles).sum(),
                })
            }
            _ => Err(SdkError::Verify(
                "prove_tree requires ProofKind::Single or ProofKind::SingleZk leaves",
            )),
        }
    }

    /// Fold `CommittedRom`-backed single-shot leaf proofs via a parallel binary tree (`O(1)` ROM cost).
    pub fn prove_tree_committed_rom(
        &self,
        app_rom_hdr: &CommittedRomHeader,
        app_init_ram: &SparseInitialRam,
        leaves: &[ProofBundle],
        seed: Option<[u8; 32]>,
    ) -> Result<ProofBundle, SdkError> {
        if leaves.is_empty() {
            return Err(SdkError::Verify(
                "prove_tree_committed_rom requires at least 1 leaf",
            ));
        }
        match &leaves[0].kind {
            ProofKind::Single(_) => {
                let mut raw = Vec::with_capacity(leaves.len());
                for b in leaves {
                    match &b.kind {
                        ProofKind::Single(p) => raw.push(p.clone()),
                        _ => {
                            return Err(SdkError::Verify(
                                "prove_tree_committed_rom leaves must all share ProofKind::Single",
                            ))
                        }
                    }
                }
                let (statement, proof) =
                    self.prover
                        .prove_tree_committed_rom(app_rom_hdr, app_init_ram, &raw)?;
                Ok(ProofBundle {
                    public_outputs: PublicOutputs::from_digest(statement.folded_io_digest),
                    kind: ProofKind::Recursive {
                        statement,
                        proof: Box::new(proof),
                    },
                    executed_cycles: leaves.iter().map(|b| b.executed_cycles).sum(),
                })
            }
            ProofKind::SingleZk(_) => {
                let mut raw = Vec::with_capacity(leaves.len());
                for b in leaves {
                    match &b.kind {
                        ProofKind::SingleZk(p) => raw.push(p.clone()),
                        _ => {
                            return Err(SdkError::Verify(
                                "prove_tree_committed_rom leaves must all share ProofKind::SingleZk",
                            ))
                        }
                    }
                }
                let mut rng = Self::make_rng(seed);
                let (statement, proof) = self.prover.prove_tree_zk_committed_rom(
                    app_rom_hdr,
                    app_init_ram,
                    &raw,
                    &mut rng,
                )?;
                Ok(ProofBundle {
                    public_outputs: PublicOutputs::from_digest(statement.folded_io_digest),
                    kind: ProofKind::RecursiveZk {
                        statement,
                        proof: Box::new(proof),
                    },
                    executed_cycles: leaves.iter().map(|b| b.executed_cycles).sum(),
                })
            }
            _ => Err(SdkError::Verify(
                "prove_tree_committed_rom requires ProofKind::Single or ProofKind::SingleZk leaves",
            )),
        }
    }
}

/// High-level client for compressing multi-segment tree-challenge continuations
/// (`SegmentedTree` / `SegmentedZkTree`) into a single constant-size, `O(1)`-verifiable
/// recursive root proof using bare-metal `lift` + `join` RV64I verifier ELFs.
pub struct ContinuationRecursiveClient {
    prover: ContinuationRecursiveProver,
}

impl ContinuationRecursiveClient {
    /// Extract the succinct serializable [`ContinuationVerifyingKey`].
    pub fn verifying_key(&self) -> ContinuationVerifyingKey {
        ContinuationVerifyingKey::from_prover(&self.prover)
    }

    /// Borrow the underlying [`ContinuationRecursiveProver`].
    pub fn prover(&self) -> &ContinuationRecursiveProver {
        &self.prover
    }

    /// Compress a tree-challenge segmented continuation bundle (`SegmentedTree` or `SegmentedZkTree`)
    /// into one constant-size recursive root [`ProofBundle`].
    pub fn compress_continuation(
        &self,
        app_vk: &VerifyingKey,
        segmented: &ProofBundle,
        seed: Option<[u8; 32]>,
    ) -> Result<ProofBundle, SdkError> {
        match &segmented.kind {
            ProofKind::SegmentedTree(seg_proof) => {
                let (statement, proof) = self.prover.compress_continuation(
                    &app_vk.rom,
                    &app_vk.initial_ram,
                    seg_proof,
                )?;
                Ok(ProofBundle {
                    public_outputs: PublicOutputs::from_digest(statement.pub_io_digest),
                    kind: ProofKind::ContinuationRecursive {
                        statement,
                        proof: Box::new(proof),
                    },
                    executed_cycles: segmented.executed_cycles,
                })
            }
            ProofKind::SegmentedZkTree(seg_proof) => {
                let mut rng = match seed {
                    Some(s) => ZkRng::from_seed(s),
                    None => ZkRng::from_os(),
                };
                let (statement, proof) = self.prover.compress_continuation_zk(
                    &app_vk.rom,
                    &app_vk.initial_ram,
                    seg_proof,
                    &mut rng,
                )?;
                Ok(ProofBundle {
                    public_outputs: PublicOutputs::from_digest(statement.pub_io_digest),
                    kind: ProofKind::ContinuationRecursiveZk {
                        statement,
                        proof: Box::new(proof),
                    },
                    executed_cycles: segmented.executed_cycles,
                })
            }
            _ => Err(SdkError::Verify(
                "compress_continuation requires ProofKind::SegmentedTree or ProofKind::SegmentedZkTree (build with .tree_challenges())",
            )),
        }
    }
}

/// Zero-CPU standalone pure-CCS client (Mode B: R1CS / Plonkish / AIR without RV64I CPU).
#[derive(Clone, Copy, Debug, Default)]
pub struct CcsStandaloneClient;

impl CcsStandaloneClient {
    pub fn prove(
        spec: &DualCcsSpec,
        flat_rows: &[u64],
        log_rows: usize,
        public_context: &[u8],
    ) -> Result<CcsStandaloneProof, SdkError> {
        Ok(prove_ccs_standalone(spec, flat_rows, log_rows, public_context)?)
    }

    pub fn verify(
        spec: &DualCcsSpec,
        public_context: &[u8],
        proof: &CcsStandaloneProof,
    ) -> Result<(), SdkError> {
        Ok(verify_ccs_standalone(spec, public_context, proof)?)
    }

    pub fn prove_zk(
        spec: &DualCcsSpec,
        flat_rows: &[u64],
        log_rows: usize,
        public_context: &[u8],
    ) -> Result<CcsStandaloneZkProof, SdkError> {
        let mut rng = ZkRng::from_os();
        Ok(prove_ccs_standalone_zk(
            spec,
            flat_rows,
            log_rows,
            public_context,
            &mut rng,
        )?)
    }

    pub fn prove_zk_with_seed(
        spec: &DualCcsSpec,
        flat_rows: &[u64],
        log_rows: usize,
        public_context: &[u8],
        seed: [u8; 32],
    ) -> Result<CcsStandaloneZkProof, SdkError> {
        let mut rng = ZkRng::from_seed(seed);
        Ok(prove_ccs_standalone_zk(
            spec,
            flat_rows,
            log_rows,
            public_context,
            &mut rng,
        )?)
    }

    pub fn verify_zk(
        spec: &DualCcsSpec,
        public_context: &[u8],
        proof: &CcsStandaloneZkProof,
    ) -> Result<(), SdkError> {
        Ok(verify_ccs_standalone_zk(spec, public_context, proof)?)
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
    tree_challenges: bool,
    committed_rom: Option<&'a CommittedRom>,
    ccs_registry: Option<&'a CcsPluginRegistry>,
}

impl<'a> ProveBuilder<'a> {
    /// Enable 120-bit Zero-Knowledge proving (masks witness, sumcheck rounds, and PCS openings).
    pub fn zk(mut self) -> Self {
        self.zk = true;
        self
    }

    /// Use a pre-committed succinct [`CommittedRom`] for single-shot proving (`O(1)` ROM
    /// verification & succinct recursive wrapping).
    pub fn committed_rom(mut self, committed_rom: &'a CommittedRom) -> Self {
        self.committed_rom = Some(committed_rom);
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

    /// Use tree-structured Fiat–Shamir challenges for segmented continuations so the
    /// resulting bundle can be compressed to `O(1)` via [`ContinuationRecursiveClient`].
    pub fn tree_challenges(mut self) -> Self {
        self.tree_challenges = true;
        self
    }

    /// Execute the guest and generate the configured [`ProofBundle`].
    pub fn run(self) -> Result<ProofBundle, SdkError> {
        let mut hints = self.stdin.to_hint_tape();
        match (self.segment_log_cycles, self.zk) {
            (None, false) => {
                let seg = execute_to_halt_auto_pad_with_ccs(
                    &self.pk.rom,
                    &self.pk.initial_ram,
                    &mut hints,
                    self.max_cycles,
                    self.ccs_registry,
                )?;
                let executed_cycles = seg.trace.executed_cycles;
                let (proof, _) = if let Some(crom) = self.committed_rom {
                    prove_committed_magnetar_with_rom_commitment(
                        &self.pk.rom,
                        Some(crom),
                        seg,
                        Some(&self.pk.r1cs),
                    )?
                } else {
                    prove_committed_magnetar(&self.pk.rom, seg, Some(&self.pk.r1cs))?
                };
                let public_outputs = PublicOutputs::from_digest(proof.public_io_digest());
                Ok(ProofBundle {
                    kind: ProofKind::Single(proof),
                    public_outputs,
                    executed_cycles,
                })
            }
            (None, true) => {
                let seg = execute_to_halt_auto_pad_with_ccs(
                    &self.pk.rom,
                    &self.pk.initial_ram,
                    &mut hints,
                    self.max_cycles,
                    self.ccs_registry,
                )?;
                let executed_cycles = seg.trace.executed_cycles;
                let mut rng = match self.seed {
                    Some(s) => ZkRng::from_seed(s),
                    None => ZkRng::from_os(),
                };
                let (proof, _) = if let Some(crom) = self.committed_rom {
                    prove_committed_magnetar_zk_with_rom_commitment(
                        &self.pk.rom,
                        Some(crom),
                        seg,
                        Some(&self.pk.r1cs),
                        &mut rng,
                    )?
                } else {
                    prove_committed_magnetar_zk(
                        &self.pk.rom,
                        seg,
                        Some(&self.pk.r1cs),
                        &mut rng,
                    )?
                };
                let public_outputs = PublicOutputs::from_digest(proof.public_io_digest());
                Ok(ProofBundle {
                    kind: ProofKind::SingleZk(proof),
                    public_outputs,
                    executed_cycles,
                })
            }
            (Some(window_log), false) => {
                if let Some(crom) = self.committed_rom {
                    let (proof, _) = prove_segmented_with_hints_tree_committed_rom_with_ccs(
                        &self.pk.rom,
                        crom,
                        &self.pk.initial_ram,
                        &mut hints,
                        window_log,
                        self.max_segments,
                        self.ccs_registry,
                    )?;
                    let executed_cycles = proof.segments.len() << window_log;
                    let public_outputs = PublicOutputs::from_digest(proof.public_io_digest);
                    return Ok(ProofBundle {
                        kind: ProofKind::SegmentedTree(proof),
                        public_outputs,
                        executed_cycles,
                    });
                }
                if self.tree_challenges {
                    let (proof, _) = prove_segmented_with_hints_tree(
                        &self.pk.rom,
                        &self.pk.initial_ram,
                        &mut hints,
                        window_log,
                        self.max_segments,
                    )?;
                    let executed_cycles = proof.segments.len() << window_log;
                    let public_outputs = PublicOutputs::from_digest(proof.public_io_digest);
                    Ok(ProofBundle {
                        kind: ProofKind::SegmentedTree(proof),
                        public_outputs,
                        executed_cycles,
                    })
                } else {
                    let (proof, _) = prove_segmented_with_hints_with_ccs(
                        &self.pk.rom,
                        &self.pk.initial_ram,
                        &mut hints,
                        window_log,
                        self.max_segments,
                        self.ccs_registry,
                    )?;
                    let executed_cycles = proof.segments.len() << window_log;
                    let public_outputs = PublicOutputs::from_digest(proof.public_io_digest);
                    Ok(ProofBundle {
                        kind: ProofKind::Segmented(proof),
                        public_outputs,
                        executed_cycles,
                    })
                }
            }
            (Some(window_log), true) => {
                let mut rng = match self.seed {
                    Some(s) => ZkRng::from_seed(s),
                    None => ZkRng::from_os(),
                };
                if let Some(crom) = self.committed_rom {
                    let (proof, _) = prove_segmented_with_hints_zk_tree_committed_rom_with_ccs(
                        &self.pk.rom,
                        crom,
                        &self.pk.initial_ram,
                        &mut hints,
                        window_log,
                        self.max_segments,
                        &mut rng,
                        self.ccs_registry,
                    )?;
                    let executed_cycles = proof.segments.len() << window_log;
                    let public_outputs = PublicOutputs::from_digest(proof.public_io_digest);
                    return Ok(ProofBundle {
                        kind: ProofKind::SegmentedZkTree(proof),
                        public_outputs,
                        executed_cycles,
                    });
                }
                if self.tree_challenges {
                    let (proof, _) = prove_segmented_with_hints_zk_tree(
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
                        kind: ProofKind::SegmentedZkTree(proof),
                        public_outputs,
                        executed_cycles,
                    })
                } else {
                    let (proof, _) = prove_segmented_with_hints_zk_with_ccs(
                        &self.pk.rom,
                        &self.pk.initial_ram,
                        &mut hints,
                        window_log,
                        self.max_segments,
                        &mut rng,
                        self.ccs_registry,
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
        assert!(!seg_zk_bundle.is_zk());
        assert!(seg_zk_bundle.has_zk_segments());
        assert!(seg_zk_bundle.is_segmented());
        assert!(seg_zk_bundle.num_segments() >= 2);
        assert_eq!(seg_zk_bundle.public_outputs, expected);
        client.verify(&vk, &seg_zk_bundle).expect("verify segmented zk");

        // 5. Succinct CommittedRom single-shot proof (Non-ZK + 120-bit ZK)
        let crom = pk.commit_rom().expect("commit_rom");
        let crom_bundle = client
            .prove(&pk, &stdin)
            .committed_rom(&crom)
            .run()
            .expect("prove committed_rom non-zk");
        client
            .verify_committed_rom(&crom.header, vk.initial_ram(), &crom_bundle)
            .expect("verify committed_rom non-zk");
        let crom_zk_bundle = client
            .prove(&pk, &stdin)
            .committed_rom(&crom)
            .zk()
            .seed([11u8; 32])
            .run()
            .expect("prove committed_rom zk");
        client
            .verify_committed_rom(&crom.header, vk.initial_ram(), &crom_zk_bundle)
            .expect("verify committed_rom zk");
    }

    #[test]
    fn sdk_recursive_wrap_committed_rom_and_verify() {
        let elf_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../magnetar-recursion-guest/target/riscv64i-unknown-none-elf/release/magnetar-recursion-guest");
        let Ok(elf_bytes) = std::fs::read(&elf_path) else {
            return; // skip if bare-metal recursion ELF has not been built
        };
        let (program, config) = build_hint_commit_program();
        let client = ProverClient::new();
        let (pk, vk) = client
            .setup_program(&program, &config, 8, SparseInitialRam::new())
            .expect("setup_program");
        let crom = pk.commit_rom().expect("commit_rom");

        let mut stdin = StdinBuilder::new();
        stdin.write_u64(0x1111_2222_3333_4444).write_u64(0x5555_6666_7777_8888);
        let leaf = client
            .prove(&pk, &stdin)
            .committed_rom(&crom)
            .run()
            .expect("prove leaf");

        let rec = client
            .setup_recursive_elf(&elf_bytes, 1 << 23)
            .expect("setup_recursive_elf");
        let rvk = rec.verifying_key();
        let rvk_restored =
            RecursiveVerifyingKey::from_bytes(&rvk.to_bytes().expect("rvk bytes"))
                .expect("rvk restore");

        let wrapped = rec
            .wrap_leaf_committed_rom(&crom.header, vk.initial_ram(), &leaf, None)
            .expect("wrap_leaf_committed_rom");
        assert!(wrapped.is_recursive());
        assert!(!wrapped.is_zk());
        assert_eq!(wrapped.public_outputs, leaf.public_outputs);
        assert_eq!(wrapped.num_segments(), 1);

        let app_rom_d = committed_rom_digest(&crom.header);
        let app_ram_d = vk.initial_ram_digest();
        client
            .verify_recursive(&rvk_restored, &app_rom_d, &app_ram_d, &wrapped)
            .expect("verify_recursive");

        // Reject wrong app digest or tampered public_outputs
        let mut wrong_rom = app_rom_d;
        wrong_rom[0] ^= 1;
        assert!(client
            .verify_recursive(&rvk_restored, &wrong_rom, &app_ram_d, &wrapped)
            .is_err());
        let mut tampered = wrapped.clone();
        tampered.public_outputs = PublicOutputs::from_u64s([0; 4]);
        assert!(client
            .verify_recursive(&rvk_restored, &app_rom_d, &app_ram_d, &tampered)
            .is_err());
    }

    #[test]
    fn sdk_continuation_tree_challenges_and_vk_roundtrip() {
        let (program, config) = build_hint_commit_program();
        let client = ProverClient::new();
        let (pk, vk) = client
            .setup_program(&program, &config, 8, SparseInitialRam::new())
            .expect("setup_program");

        let mut stdin = StdinBuilder::new();
        stdin.write_u64(0x1111_2222).write_u64(0x3333_4444);

        // Non-ZK & 120-bit ZK tree-challenge continuations
        let seg_tree = client
            .prove(&pk, &stdin)
            .segment_log_cycles(7)
            .tree_challenges()
            .run()
            .expect("prove segmented tree non-zk");
        assert!(seg_tree.is_segmented());
        assert!(!seg_tree.is_zk());
        assert!(seg_tree.num_segments() >= 2);
        client.verify(&vk, &seg_tree).expect("verify segmented tree non-zk");

        let seg_zk_tree = client
            .prove(&pk, &stdin)
            .zk()
            .seed([0x21u8; 32])
            .segment_log_cycles(7)
            .tree_challenges()
            .run()
            .expect("prove segmented tree zk");
        assert!(seg_zk_tree.is_segmented());
        assert!(!seg_zk_tree.is_zk());
        assert!(seg_zk_tree.has_zk_segments());
        assert!(seg_zk_tree.num_segments() >= 2);
        client.verify(&vk, &seg_zk_tree).expect("verify segmented tree zk");

        // Setup bare-metal continuation recursion ELFs + ContinuationVerifyingKey roundtrip
        let base = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../magnetar-recursion-guest/target/riscv64i-unknown-none-elf/release");
        let (Ok(lift_elf), Ok(join_elf)) = (
            std::fs::read(base.join("magnetar-recursion-cont-lift-guest")),
            std::fs::read(base.join("magnetar-recursion-cont-join-guest")),
        ) else {
            return;
        };
        let cont_client = client
            .setup_continuation_recursive_elfs(&lift_elf, &join_elf, 1 << 24)
            .expect("setup_continuation_recursive_elfs");
        let cvk = cont_client.verifying_key();
        let cvk_restored =
            ContinuationVerifyingKey::from_bytes(&cvk.to_bytes().expect("cvk bytes"))
                .expect("cvk restore");
        assert_eq!(cvk.leaf_verifier_rom_digest(), cvk_restored.leaf_verifier_rom_digest());
        assert_eq!(cvk.join_verifier_rom_digest(), cvk_restored.join_verifier_rom_digest());
    }

    #[test]
    fn sdk_in_guest_proof_composition_two_inner_proofs_and_tamper() {
        use magnetar_spec::syscall::{SYS_COMMIT, SYS_EXIT, SYS_HINT, SYS_SHA256_COMPRESS, SYS_VERIFY_DEFERRED};
        use magnetar_spec::{Instruction, Op};

        let enc = |op: Op, rd: u8, rs1: u8, rs2: u8, imm: i64| -> u32 {
            Instruction { op, rd, rs1, rs2, imm, shamt: 0 }.encode()
        };

        let client = ProverClient::new();

        // Inner program A: reads 1 hint word x, commits [x, x+1, 0, 0]
        let mk_inner = |delta: i64| -> (ProvingKey, VerifyingKey) {
            let rom_base = 0x1000u64;
            let ram_base = 0x1000_0000u64;
            let prog = vec![
                enc(Op::Lui, 5, 0, 0, ram_base as i64),
                enc(Op::Addi, 17, 0, 0, SYS_HINT as i64),
                enc(Op::Ecall, 0, 0, 0, 0),
                enc(Op::Sd, 0, 5, 10, 0),
                enc(Op::Addi, 11, 10, 0, delta),
                enc(Op::Sd, 0, 5, 11, 8),
                enc(Op::Add, 10, 5, 0, 0),
                enc(Op::Addi, 17, 0, 0, SYS_COMMIT as i64),
                enc(Op::Ecall, 0, 0, 0, 0),
                enc(Op::Addi, 17, 0, 0, SYS_EXIT as i64),
                enc(Op::Ecall, 0, 0, 0, 0),
            ];
            let cfg = MachineConfig {
                entry: rom_base,
                rom_base,
                ram_base,
                ram_size: 1 << 11,
                stack_top: ram_base + (1 << 11),
                max_cycles: 512,
            };
            client
                .setup_program(&ProgramImage::new(rom_base, prog), &cfg, 8, SparseInitialRam::new())
                .unwrap()
        };

        let (pk_a, vk_a) = mk_inner(1);
        let (pk_b, vk_b) = mk_inner(7);
        assert_ne!(vk_a.vk_digest(), vk_b.vk_digest());

        let mut in_a = StdinBuilder::new();
        in_a.write_u64(100);
        let proof_a = client.prove(&pk_a, &in_a).zk().seed([0xA1; 32]).run().unwrap();

        let mut in_b = StdinBuilder::new();
        in_b.write_u64(200);
        let proof_b = client.prove(&pk_b, &in_b).zk().seed([0xB2; 32]).run().unwrap();

        // Outer guest:
        // Initial RAM holds:
        //   offset 0..32:   vk_a.vk_digest()
        //   offset 32..64:  proof_a.public_outputs
        //   offset 64..96:  vk_b.vk_digest()
        //   offset 96..128: proof_b.public_outputs
        //   offset 128..160: SHA-256 initial IV (big-endian u32 words) for in-guest hash!
        //   offset 192..256: padded SHA-256 block 1 (for acc1), etc.
        // We prove inside the outer RV64IM guest that it emits SYS_VERIFY_DEFERRED for both
        // inner proofs AND compresses the final composed digest via SYS_SHA256_COMPRESS + SYS_COMMIT!
        let vka_d = vk_a.vk_digest();
        let ioa_d = *proof_a.public_outputs.as_bytes();
        let vkb_d = vk_b.vk_digest();
        let iob_d = *proof_b.public_outputs.as_bytes();
        let user_pub = PublicOutputs::from_digest(Sha256::digest(b"aggregated-user-result").into());

        // Build exact SHA-256 blocks for `SHA256(COMPOSED_IO_DOMAIN || user_pub || acc2)`
        // (87 bytes = 2 SHA-256 blocks) AND verify inside guest via SYS_SHA256_COMPRESS!
        let acc2 = compute_deferred_accumulator(&[(vka_d, ioa_d), (vkb_d, iob_d)]);
        let mut msg = Vec::new();
        msg.extend_from_slice(COMPOSED_IO_DOMAIN);
        msg.extend_from_slice(user_pub.as_bytes());
        msg.extend_from_slice(&acc2);
        let bit_len = (msg.len() as u64) * 8;
        msg.push(0x80);
        while msg.len() % 64 != 56 {
            msg.push(0);
        }
        msg.extend_from_slice(&bit_len.to_be_bytes());
        assert_eq!(msg.len(), 128);

        const SHA_IV: [u32; 8] = [
            0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
            0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
        ];
        let mut outer_ram_bytes = vec![0u8; 512];
        outer_ram_bytes[0..32].copy_from_slice(&vka_d);
        outer_ram_bytes[32..64].copy_from_slice(&ioa_d);
        outer_ram_bytes[64..96].copy_from_slice(&vkb_d);
        outer_ram_bytes[96..128].copy_from_slice(&iob_d);
        for (i, &w) in SHA_IV.iter().enumerate() {
            outer_ram_bytes[128 + 4 * i..128 + 4 * i + 4].copy_from_slice(&w.to_le_bytes());
        }
        outer_ram_bytes[192..320].copy_from_slice(&msg);
        let outer_init_ram = SparseInitialRam::from_dense_bytes(&outer_ram_bytes, 8);

        // Outer program:
        // 1. SYS_VERIFY_DEFERRED(ram+0, ram+32)
        // 2. SYS_VERIFY_DEFERRED(ram+64, ram+96)
        // 3. SYS_SHA256_COMPRESS(ram+128, ram+192)
        // 4. SYS_SHA256_COMPRESS(ram+128, ram+256)
        // 5. Byte-swap the 8 big-endian SHA-256 u32 words at ram+128 into bytes at ram+320 (or commit via hint check)
        // Wait: SYS_SHA256_COMPRESS writes state words in LE u32, while Sha256::finalize outputs BE bytes per u32.
        // Compute expected final digest on host and byte-swap in RV64I, or let's swap all 8 u32s cleanly!
        let mut outer_prog = vec![
            enc(Op::Lui, 5, 0, 0, 0x1000_0000),
            // verify_deferred(vk_a, io_a)
            enc(Op::Addi, 10, 5, 0, 0),
            enc(Op::Addi, 11, 5, 0, 32),
            enc(Op::Addi, 17, 0, 0, SYS_VERIFY_DEFERRED as i64),
            enc(Op::Ecall, 0, 0, 0, 0),
            // verify_deferred(vk_b, io_b)
            enc(Op::Addi, 10, 5, 0, 64),
            enc(Op::Addi, 11, 5, 0, 96),
            enc(Op::Addi, 17, 0, 0, SYS_VERIFY_DEFERRED as i64),
            enc(Op::Ecall, 0, 0, 0, 0),
            // SHA-256 compress block 0 & block 1
            enc(Op::Addi, 10, 5, 0, 128),
            enc(Op::Addi, 11, 5, 0, 192),
            enc(Op::Addi, 17, 0, 0, SYS_SHA256_COMPRESS as i64),
            enc(Op::Ecall, 0, 0, 0, 0),
            enc(Op::Addi, 10, 5, 0, 128),
            enc(Op::Addi, 11, 5, 0, 256),
            enc(Op::Addi, 17, 0, 0, SYS_SHA256_COMPRESS as i64),
            enc(Op::Ecall, 0, 0, 0, 0),
        ];
        // Byte-swap each of the 8 u32 words at ram+128+4*i into ram+320+4*i (BE bytes)
        for i in 0..8i64 {
            let src_off = 128 + 4 * i;
            let dst_off = 320 + 4 * i;
            outer_prog.push(enc(Op::Lbu, 6, 5, 0, src_off));
            outer_prog.push(enc(Op::Sb, 0, 5, 6, dst_off + 3));
            outer_prog.push(enc(Op::Lbu, 6, 5, 0, src_off + 1));
            outer_prog.push(enc(Op::Sb, 0, 5, 6, dst_off + 2));
            outer_prog.push(enc(Op::Lbu, 6, 5, 0, src_off + 2));
            outer_prog.push(enc(Op::Sb, 0, 5, 6, dst_off + 1));
            outer_prog.push(enc(Op::Lbu, 6, 5, 0, src_off + 3));
            outer_prog.push(enc(Op::Sb, 0, 5, 6, dst_off));
        }
        outer_prog.extend_from_slice(&[
            enc(Op::Addi, 10, 5, 0, 320),
            enc(Op::Addi, 17, 0, 0, SYS_COMMIT as i64),
            enc(Op::Ecall, 0, 0, 0, 0),
            enc(Op::Addi, 17, 0, 0, SYS_EXIT as i64),
            enc(Op::Ecall, 0, 0, 0, 0),
        ]);

        let outer_cfg = MachineConfig {
            entry: 0x1000,
            rom_base: 0x1000,
            ram_base: 0x1000_0000,
            ram_size: 1 << 11,
            stack_top: 0x1000_0000 + (1 << 11),
            max_cycles: 2048,
        };
        let (outer_pk, outer_vk) = client
            .setup_program(
                &ProgramImage::new(0x1000, outer_prog),
                &outer_cfg,
                8,
                outer_init_ram,
            )
            .unwrap();

        let composed = client
            .prove_composed(
                &outer_pk,
                &StdinBuilder::new(),
                user_pub,
                vec![
                    ComposedInnerProof { vk: vk_a.clone(), proof: proof_a.clone() },
                    ComposedInnerProof { vk: vk_b.clone(), proof: proof_b.clone() },
                ],
                true,
                Some([0xC3; 32]),
            )
            .expect("prove_composed (2 inner ZK proofs + outer ZK proof) must succeed");

        let roundtripped = ComposedProof::from_bytes(&composed.to_bytes().unwrap()).unwrap();
        client
            .verify_composed(&outer_vk, &roundtripped)
            .expect("verify_composed must accept valid composed proof");

        // Adversarial tamper 1: wrong user_public_outputs
        let mut bad1 = roundtripped.clone();
        let mut d = *bad1.user_public_outputs.as_bytes();
        d[0] ^= 1;
        bad1.user_public_outputs = PublicOutputs::from_digest(d);
        assert!(client.verify_composed(&outer_vk, &bad1).is_err());

        // Adversarial tamper 2: reordered inner proofs [B, A]
        let mut bad2 = roundtripped.clone();
        bad2.inner_proofs.reverse();
        assert!(client.verify_composed(&outer_vk, &bad2).is_err());

        // Adversarial tamper 3: dropped second inner proof
        let mut bad3 = roundtripped.clone();
        bad3.inner_proofs.pop();
        assert!(client.verify_composed(&outer_vk, &bad3).is_err());

        // Adversarial tamper 4: wrong VK on inner proof 0
        let mut bad4 = roundtripped.clone();
        bad4.inner_proofs[0].vk = vk_b.clone();
        assert!(client.verify_composed(&outer_vk, &bad4).is_err());

        // Adversarial tamper 5: tampered inner proof public outputs
        let mut bad5 = roundtripped.clone();
        bad5.inner_proofs[0].proof.public_outputs = PublicOutputs::from_u64s([0; 4]);
        assert!(client.verify_composed(&outer_vk, &bad5).is_err());

        // Adversarial tamper 6 (Regression S-1): forge inner VK replacing `rom` with B's ROM while
        // keeping A's cached `rom_digest` — custom `Deserialize` on `VerifyingKey` AND fresh digest
        // recomputation in `verify_composed` MUST BOTH reject!
        let mut forged_vk = vk_b.clone();
        forged_vk.rom_digest = vk_a.rom_digest;
        forged_vk.initial_ram_digest = vk_a.initial_ram_digest;
        let forged_composed = ComposedProof {
            outer_proof: roundtripped.outer_proof.clone(),
            user_public_outputs: roundtripped.user_public_outputs,
            inner_proofs: vec![
                ComposedInnerProof {
                    vk: forged_vk,
                    proof: proof_b.clone(),
                },
                roundtripped.inner_proofs[1].clone(),
            ],
        };
        assert!(
            client.verify_composed(&outer_vk, &forged_composed).is_err(),
            "verify_composed must reject forged cached VK digests"
        );
        let forged_bytes = forged_composed.to_bytes().unwrap();
        assert!(
            ComposedProof::from_bytes(&forged_bytes).is_err(),
            "ComposedProof::from_bytes must reject forged cached VK digests on deserialize"
        );
    }
}
