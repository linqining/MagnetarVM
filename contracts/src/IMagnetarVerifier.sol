// SPDX-License-Identifier: MIT OR Apache-2.0
pragma solidity ^0.8.24;

/// @title IMagnetarVerifier
/// @notice On-chain settlement interface for MagnetarVM outer-SNARK (BN254 Groth16) proofs.
interface IMagnetarVerifier {
    /// @notice Groth16 proof points on BN254 (G1: A, C; G2: B).
    struct Groth16Proof {
        uint256[2] a;
        uint256[2][2] b;
        uint256[2] c;
    }

    /// @notice Emitted when a MagnetarVM execution statement is verified and settled on-chain.
    event ProofVerified(
        bytes32 indexed romDigest,
        bytes32 indexed initialRamDigest,
        bytes32 indexed publicOutputsDigest,
        bytes32 statementHash
    );

    /// @notice Compute the canonical BN254 scalar public input (< 2^253) from a MagnetarVM statement.
    /// @dev Matches `magnetar_sdk::evm::EvmPublicStatement::to_bn254_public_input()` byte-for-byte.
    function computePublicInput(
        bytes32 romDigest,
        bytes32 initialRamDigest,
        bytes32 publicOutputsDigest
    ) external pure returns (uint256);

    /// @notice Statelessly verify a Groth16 outer-SNARK wrapping a MagnetarVM 120-bit ZK proof.
    function verifyProof(
        bytes32 romDigest,
        bytes32 initialRamDigest,
        bytes32 publicOutputsDigest,
        Groth16Proof calldata proof
    ) external view returns (bool);

    /// @notice Verify and record a proof statement hash in on-chain storage (idempotent replay guard).
    function verifyAndSettle(
        bytes32 romDigest,
        bytes32 initialRamDigest,
        bytes32 publicOutputsDigest,
        Groth16Proof calldata proof
    ) external returns (bytes32 statementHash);
}
