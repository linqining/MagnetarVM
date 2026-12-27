// SPDX-License-Identifier: MIT OR Apache-2.0
pragma solidity ^0.8.24;

/// @title IMagnetarVerifier
/// @notice Post-quantum, zero-elliptic-curve binary-field (`GF(2^128)` / `GF(2^256)` + `Keccak-256`)
///         on-chain settlement interface for MagnetarVM 120-bit ZK proofs.
interface IMagnetarVerifier {
    /// @notice Emitted when a MagnetarVM execution statement is verified and settled on-chain.
    event ProofVerified(
        bytes32 indexed romDigest,
        bytes32 indexed initialRamDigest,
        bytes32 indexed publicOutputsDigest,
        bytes32 statementHash
    );

    /// @notice Compute the full 256-bit post-quantum statement digest (zero BN254 253-bit truncation):
    ///         `SHA-256("magnetar-evm-pq-v2" || romDigest || initialRamDigest || publicOutputsDigest)`.
    /// @dev Matches `magnetar_sdk::evm::EvmPublicStatement::statement_hash()` byte-for-byte.
    function computeStatementHash(
        bytes32 romDigest,
        bytes32 initialRamDigest,
        bytes32 publicOutputsDigest
    ) external pure returns (bytes32);

    /// @notice Statelessly verify a compressed binary-field BaseFold proof wrapping a MagnetarVM
    ///         120-bit HVZK execution or recursive root proof.
    function verifyProof(
        bytes32 romDigest,
        bytes32 initialRamDigest,
        bytes32 publicOutputsDigest,
        bytes calldata proof
    ) external view returns (bool);

    /// @notice Verify and record the full 256-bit statement hash in on-chain storage.
    function verifyAndSettle(
        bytes32 romDigest,
        bytes32 initialRamDigest,
        bytes32 publicOutputsDigest,
        bytes calldata proof
    ) external returns (bytes32 statementHash);
}
