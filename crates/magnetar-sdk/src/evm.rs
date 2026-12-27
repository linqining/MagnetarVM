//! Post-Quantum Binary-Field EVM Settlement Bridge (`contracts/src/MagnetarVerifier.sol`).
//!
//! Zero elliptic curves, zero BN254, zero trusted setup:
//! - Authenticates the full 256-bit statement digest
//!   `SHA-256("magnetar-evm-pq-v2" || rom_digest || initial_ram_digest || public_outputs_digest)`
//!   with zero `MASK_253` truncation.
//! - Compresses verified 120-bit HVZK MagnetarVM proofs (`ProofKind::SingleZk`,
//!   `ProofKind::RecursiveZk`, and `ProofKind::ContinuationRecursiveZk`) into a succinct
//!   Profile A (`Rate 1/32, pow_bits = 24, Q = 54` => `130.40-bit` Grover PQ / `142.40-bit`
//!   classical) `GF(2^128) -> GF(2^256)` + `Keccak-256` BaseFold proof (`< 128 KiB` calldata).

use magnetar_fast::evm_compress::{
    compress_committed_zk_for_evm, compute_evm_statement_hash, prove_evm_from_witness_inputs,
    statement_hash_to_gf128_pair, universal_evm_circuit, verify_evm_proof,
    witness_inputs_from_committed_zk, EvmCompressError, MagnetarEvmProof, EVM_CIRCUIT_LOG_VARS,
    EVM_PQ_DOMAIN_TAG,
};
use magnetar_fast::field::Gf128;
use magnetar_fast::keccak_pcs::{BASEFOLD_DEFAULT_POW_BITS, BASEFOLD_PROFILE_A_QUERIES};

use crate::{
    ContinuationVerifyingKey, ProofBundle, ProofKind, ProverClient, RecursiveVerifyingKey,
    SdkError, VerifyingKey,
};

/// Domain separation tag shared byte-for-byte with `MagnetarVerifier.DOMAIN_TAG`.
pub const EVM_DOMAIN_TAG: &[u8] = EVM_PQ_DOMAIN_TAG;

/// Canonical MagnetarVM public statement settled on-chain by `MagnetarVerifier.sol`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EvmPublicStatement {
    pub rom_digest: [u8; 32],
    pub initial_ram_digest: [u8; 32],
    pub public_outputs_digest: [u8; 32],
}

impl EvmPublicStatement {
    /// Construct from a [`VerifyingKey`] and a verified [`ProofBundle`].
    pub fn from_vk_and_bundle(vk: &VerifyingKey, bundle: &ProofBundle) -> Self {
        Self {
            rom_digest: vk.rom_digest(),
            initial_ram_digest: vk.initial_ram_digest(),
            public_outputs_digest: *bundle.public_outputs.as_bytes(),
        }
    }

    /// Construct from explicit `(rom_digest, initial_ram_digest)` and a [`ProofBundle`].
    pub fn from_digests_and_bundle(
        rom_digest: [u8; 32],
        initial_ram_digest: [u8; 32],
        bundle: &ProofBundle,
    ) -> Self {
        Self {
            rom_digest,
            initial_ram_digest,
            public_outputs_digest: *bundle.public_outputs.as_bytes(),
        }
    }

    /// Full 256-bit domain-separated statement hash:
    /// `SHA-256("magnetar-evm-pq-v2" || rom_digest || initial_ram_digest || public_outputs_digest)`.
    ///
    /// Matches `MagnetarVerifier.computeStatementHash(...)` byte-for-byte (no 253-bit truncation).
    pub fn statement_hash(&self) -> [u8; 32] {
        compute_evm_statement_hash(
            &self.rom_digest,
            &self.initial_ram_digest,
            &self.public_outputs_digest,
        )
    }

    /// Split `statement_hash()` into the two canonical `Gf128` public inputs `(hi_128, lo_128)`.
    pub fn to_gf128_public_inputs(&self) -> (Gf128, Gf128) {
        statement_hash_to_gf128_pair(&self.statement_hash())
    }

    /// Encode the 3 × `bytes32` ABI arguments `(romDigest, initialRamDigest, publicOutputsDigest)` (96 bytes).
    pub fn encode_abi_statement(&self) -> [u8; 96] {
        let mut out = [0u8; 96];
        out[0..32].copy_from_slice(&self.rom_digest);
        out[32..64].copy_from_slice(&self.initial_ram_digest);
        out[64..96].copy_from_slice(&self.public_outputs_digest);
        out
    }
}

/// Self-contained EVM settlement bundle pairing the public statement, universal `vk_root`,
/// and flat big-endian calldata bytes (`bytes calldata proof` in `MagnetarVerifier.sol`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EvmSettlementBundle {
    pub vk_root: [u8; 32],
    pub statement: EvmPublicStatement,
    pub num_queries: usize,
    pub pow_bits: u32,
    pub proof: MagnetarEvmProof,
    pub calldata_proof: Vec<u8>,
}

impl EvmSettlementBundle {
    /// Universal `bytes32 vkRoot` constructor parameter for `MagnetarVerifier.sol`.
    pub fn universal_vk_root() -> [u8; 32] {
        universal_evm_circuit().vk_root()
    }

    /// Universal `logVars` (`17`) for `MagnetarVerifier.sol`.
    pub const fn universal_log_vars() -> usize {
        EVM_CIRCUIT_LOG_VARS
    }

    /// Verify a 120-bit ZK single-shot [`ProofBundle`] (`ProofKind::SingleZk`) against `vk`
    /// and compress it into a Profile A (`130.40-bit` Grover PQ) EVM settlement proof.
    pub fn prove_single_zk(
        client: &ProverClient,
        vk: &VerifyingKey,
        bundle: &ProofBundle,
    ) -> Result<Self, SdkError> {
        client.verify(vk, bundle)?;
        let ProofKind::SingleZk(zk_proof) = &bundle.kind else {
            return Err(SdkError::Verify(
                "EVM settlement requires a 120-bit ZK proof (ProofKind::SingleZk)",
            ));
        };
        let statement = EvmPublicStatement::from_vk_and_bundle(vk, bundle);
        let proof = compress_committed_zk_for_evm(
            statement.rom_digest,
            statement.initial_ram_digest,
            statement.public_outputs_digest,
            zk_proof,
        );
        let calldata_proof = proof.to_evm_bytes();
        Ok(Self {
            vk_root: Self::universal_vk_root(),
            statement,
            num_queries: BASEFOLD_PROFILE_A_QUERIES,
            pow_bits: BASEFOLD_DEFAULT_POW_BITS,
            proof,
            calldata_proof,
        })
    }

    /// Verify a 120-bit ZK recursive root [`ProofBundle`] (`ProofKind::RecursiveZk`) against `rvk`
    /// and compress it into a Profile A EVM settlement proof under the SAME universal `vk_root`.
    pub fn prove_recursive_zk(
        client: &ProverClient,
        rvk: &RecursiveVerifyingKey,
        app_rom_digest: [u8; 32],
        app_initial_ram_digest: [u8; 32],
        bundle: &ProofBundle,
    ) -> Result<Self, SdkError> {
        client.verify_recursive(rvk, &app_rom_digest, &app_initial_ram_digest, bundle)?;
        let ProofKind::RecursiveZk { proof: zk_proof, .. } = &bundle.kind else {
            return Err(SdkError::Verify(
                "prove_recursive_zk requires ProofKind::RecursiveZk",
            ));
        };
        let statement = EvmPublicStatement::from_digests_and_bundle(
            app_rom_digest,
            app_initial_ram_digest,
            bundle,
        );
        let proof = compress_committed_zk_for_evm(
            statement.rom_digest,
            statement.initial_ram_digest,
            statement.public_outputs_digest,
            zk_proof,
        );
        let calldata_proof = proof.to_evm_bytes();
        Ok(Self {
            vk_root: Self::universal_vk_root(),
            statement,
            num_queries: BASEFOLD_PROFILE_A_QUERIES,
            pow_bits: BASEFOLD_DEFAULT_POW_BITS,
            proof,
            calldata_proof,
        })
    }

    /// Verify a 120-bit ZK continuation recursive root [`ProofBundle`]
    /// (`ProofKind::ContinuationRecursiveZk`) against `cvk` and compress it into a Profile A
    /// EVM settlement proof under the SAME universal `vk_root`.
    pub fn prove_continuation_recursive_zk(
        client: &ProverClient,
        cvk: &ContinuationVerifyingKey,
        app_rom_digest: [u8; 32],
        app_initial_ram_digest: [u8; 32],
        bundle: &ProofBundle,
    ) -> Result<Self, SdkError> {
        client.verify_continuation_recursive(cvk, &app_rom_digest, &app_initial_ram_digest, bundle)?;
        let ProofKind::ContinuationRecursiveZk { proof: zk_proof, .. } = &bundle.kind else {
            return Err(SdkError::Verify(
                "prove_continuation_recursive_zk requires ProofKind::ContinuationRecursiveZk",
            ));
        };
        let statement = EvmPublicStatement::from_digests_and_bundle(
            app_rom_digest,
            app_initial_ram_digest,
            bundle,
        );
        let proof = compress_committed_zk_for_evm(
            statement.rom_digest,
            statement.initial_ram_digest,
            statement.public_outputs_digest,
            zk_proof,
        );
        let calldata_proof = proof.to_evm_bytes();
        Ok(Self {
            vk_root: Self::universal_vk_root(),
            statement,
            num_queries: BASEFOLD_PROFILE_A_QUERIES,
            pow_bits: BASEFOLD_DEFAULT_POW_BITS,
            proof,
            calldata_proof,
        })
    }

    /// Custom-parameter prover (e.g. for fast test fixtures with configurable `pow_bits`).
    pub fn prove_single_zk_with_params(
        client: &ProverClient,
        vk: &VerifyingKey,
        bundle: &ProofBundle,
        num_queries: usize,
        pow_bits: u32,
    ) -> Result<Self, SdkError> {
        client.verify(vk, bundle)?;
        let ProofKind::SingleZk(zk_proof) = &bundle.kind else {
            return Err(SdkError::Verify(
                "EVM settlement requires ProofKind::SingleZk",
            ));
        };
        let statement = EvmPublicStatement::from_vk_and_bundle(vk, bundle);
        let circuit = universal_evm_circuit();
        let inputs = witness_inputs_from_committed_zk(
            statement.rom_digest,
            statement.initial_ram_digest,
            statement.public_outputs_digest,
            zk_proof,
        );
        let proof = prove_evm_from_witness_inputs(circuit, &inputs, num_queries, pow_bits);
        let calldata_proof = proof.to_evm_bytes();
        Ok(Self {
            vk_root: circuit.vk_root(),
            statement,
            num_queries,
            pow_bits,
            proof,
            calldata_proof,
        })
    }

    /// Statelessly verify `self.calldata_proof` matching `MagnetarVerifier.verifyProof(...)` bit-for-bit.
    pub fn verify(&self) -> Result<(), EvmCompressError> {
        let decoded = MagnetarEvmProof::from_evm_bytes(&self.calldata_proof, self.num_queries)?;
        verify_evm_proof(
            &self.vk_root,
            &self.statement.rom_digest,
            &self.statement.initial_ram_digest,
            &self.statement.public_outputs_digest,
            self.num_queries,
            self.pow_bits,
            &decoded,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::StdinBuilder;
    use magnetar_fast::sparse_ram::SparseInitialRam;
    use magnetar_spec::syscall::{SYS_COMMIT, SYS_EXIT};
    use magnetar_spec::{Instruction, MachineConfig, Op, ProgramImage};
    use sha2::{Digest, Sha256};

    #[test]
    fn evm_pq_statement_hash_preserves_full_256_bits_and_proves_real_zk_bundle() {
        let stmt = EvmPublicStatement {
            rom_digest: [0xff; 32],
            initial_ram_digest: [0x22; 32],
            public_outputs_digest: [0x33; 32],
        };
        let hash = stmt.statement_hash();

        let mut h = Sha256::new();
        h.update(b"magnetar-evm-pq-v2");
        h.update([0xff; 32]);
        h.update([0x22; 32]);
        h.update([0x33; 32]);
        let expected: [u8; 32] = h.finalize().into();
        assert_eq!(hash, expected, "full 256-bit SHA-256 digest must not be truncated");

        // Prove a real RV64I 120-bit ZK guest execution and compress it for EVM settlement!
        let inst = |op: Op, rd: u8, rs1: u8, rs2: u8, imm: i64| -> u32 {
            Instruction {
                op,
                rd,
                rs1,
                rs2,
                imm,
                shamt: 0,
            }
            .encode()
        };
        let ram_base = 0x0010_0000u64;
        let rom = vec![
            inst(Op::Lui, 5, 0, 0, ram_base as i64),
            inst(Op::Addi, 6, 0, 0, 42),
            inst(Op::Sd, 0, 5, 6, 0),
            inst(Op::Add, 10, 5, 0, 0),
            inst(Op::Addi, 17, 0, 0, SYS_COMMIT as i64),
            inst(Op::Ecall, 0, 0, 0, 0),
            inst(Op::Addi, 17, 0, 0, SYS_EXIT as i64),
            inst(Op::Ecall, 0, 0, 0, 0),
        ];
        let cfg = MachineConfig {
            entry: 0,
            rom_base: 0,
            ram_base,
            ram_size: 1 << 11,
            stack_top: ram_base + 0x800,
            max_cycles: 1 << 12,
        };
        let program = ProgramImage::new(0, rom);
        let client = ProverClient::new();
        let (pk, vk) = client
            .setup_program(&program, &cfg, 8, SparseInitialRam::new())
            .unwrap();
        let zk_bundle = client
            .prove(&pk, &StdinBuilder::new())
            .zk()
            .seed([0x42; 32])
            .run()
            .unwrap();

        // Full Profile A (`Q = 54, pow_bits = 24` => `130.40-bit` Grover PQ)!
        let t0 = std::time::Instant::now();
        let evm_bundle = EvmSettlementBundle::prove_single_zk(&client, &vk, &zk_bundle).unwrap();
        let prove_ms = t0.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "[magnetar-sdk::evm] Profile A prove={:.1}ms calldata={} B ({:.2} KiB)",
            prove_ms,
            evm_bundle.calldata_proof.len(),
            evm_bundle.calldata_proof.len() as f64 / 1024.0
        );
        assert!(evm_bundle.calldata_proof.len() < 128 * 1024);
        evm_bundle.verify().expect("Profile A EVM bundle must verify");

        // Export Foundry test fixture when `MAGNETAR_EXPORT_EVM_FIXTURE=1`
        if std::env::var_os("MAGNETAR_EXPORT_EVM_FIXTURE").is_some() {
            let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../contracts/test/fixtures");
            std::fs::create_dir_all(&dir).unwrap();
            let mut meta = Vec::with_capacity(128);
            meta.extend_from_slice(&evm_bundle.vk_root);
            meta.extend_from_slice(&evm_bundle.statement.rom_digest);
            meta.extend_from_slice(&evm_bundle.statement.initial_ram_digest);
            meta.extend_from_slice(&evm_bundle.statement.public_outputs_digest);
            std::fs::write(dir.join("valid_evm_meta.bin"), &meta).unwrap();
            std::fs::write(dir.join("valid_evm_proof.bin"), &evm_bundle.calldata_proof).unwrap();
        }
    }
}