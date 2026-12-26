// SPDX-License-Identifier: MIT OR Apache-2.0
pragma solidity ^0.8.24;

import {IMagnetarVerifier} from "./IMagnetarVerifier.sol";

/// @title MagnetarVerifier
/// @notice BN254 Groth16 outer-SNARK verifier for MagnetarVM 120-bit ZK proofs using EIP-196/197 precompiles.
/// @dev Wraps a MagnetarVM `(romDigest, initialRamDigest, publicOutputsDigest)` statement into a single
///      canonical 253-bit BN254 scalar input via domain-separated SHA-256:
///      `uint256(sha256("magnetar-evm-v1" || romDigest || initialRamDigest || publicOutputsDigest)) & MASK_253`.
contract MagnetarVerifier is IMagnetarVerifier {
    /// @notice BN254 base field prime p.
    uint256 internal constant BN254_P =
        21888242871839275222246405745257275088696311157297823662689037894645226208583;

    /// @notice BN254 scalar field order r.
    uint256 internal constant BN254_R =
        21888242871839275222246405745257275088548364400416034343698204186575808495617;

    /// @notice Mask keeping the lower 253 bits so `publicInput < BN254_R` without modular wrap ambiguity.
    uint256 internal constant MASK_253 = (uint256(1) << 253) - 1;

    /// @notice Domain separation tag shared with `magnetar-sdk::evm`.
    bytes internal constant DOMAIN_TAG = "magnetar-evm-v1";

    // Groth16 Verifying Key (immutable, set at deployment for the Magnetar outer wrapper circuit)
    uint256 public immutable alphaX;
    uint256 public immutable alphaY;
    uint256 public immutable betaX1;
    uint256 public immutable betaX2;
    uint256 public immutable betaY1;
    uint256 public immutable betaY2;
    uint256 public immutable gammaX1;
    uint256 public immutable gammaX2;
    uint256 public immutable gammaY1;
    uint256 public immutable gammaY2;
    uint256 public immutable deltaX1;
    uint256 public immutable deltaX2;
    uint256 public immutable deltaY1;
    uint256 public immutable deltaY2;
    uint256 public immutable ic0X;
    uint256 public immutable ic0Y;
    uint256 public immutable ic1X;
    uint256 public immutable ic1Y;

    /// @notice Tracks settled statement hashes for downstream dApps.
    mapping(bytes32 => bool) public verifiedStatements;

    error InvalidProofPoint();
    error ProofVerificationFailed();

    constructor(
        uint256[2] memory alpha,
        uint256[2][2] memory beta,
        uint256[2][2] memory gamma,
        uint256[2][2] memory delta,
        uint256[2] memory ic0,
        uint256[2] memory ic1
    ) {
        alphaX = alpha[0];
        alphaY = alpha[1];
        betaX1 = beta[0][0];
        betaX2 = beta[0][1];
        betaY1 = beta[1][0];
        betaY2 = beta[1][1];
        gammaX1 = gamma[0][0];
        gammaX2 = gamma[0][1];
        gammaY1 = gamma[1][0];
        gammaY2 = gamma[1][1];
        deltaX1 = delta[0][0];
        deltaX2 = delta[0][1];
        deltaY1 = delta[1][0];
        deltaY2 = delta[1][1];
        ic0X = ic0[0];
        ic0Y = ic0[1];
        ic1X = ic1[0];
        ic1Y = ic1[1];
    }

    /// @inheritdoc IMagnetarVerifier
    function computePublicInput(
        bytes32 romDigest,
        bytes32 initialRamDigest,
        bytes32 publicOutputsDigest
    ) public pure override returns (uint256) {
        bytes32 h = sha256(
            abi.encodePacked(DOMAIN_TAG, romDigest, initialRamDigest, publicOutputsDigest)
        );
        return uint256(h) & MASK_253;
    }

    /// @inheritdoc IMagnetarVerifier
    function verifyProof(
        bytes32 romDigest,
        bytes32 initialRamDigest,
        bytes32 publicOutputsDigest,
        Groth16Proof calldata proof
    ) public view override returns (bool) {
        if (
            proof.a[0] >= BN254_P ||
            proof.a[1] >= BN254_P ||
            proof.c[0] >= BN254_P ||
            proof.c[1] >= BN254_P ||
            proof.b[0][0] >= BN254_P ||
            proof.b[0][1] >= BN254_P ||
            proof.b[1][0] >= BN254_P ||
            proof.b[1][1] >= BN254_P
        ) {
            revert InvalidProofPoint();
        }

        uint256 pubInput = computePublicInput(romDigest, initialRamDigest, publicOutputsDigest);
        // vk_x = IC[0] + pubInput * IC[1]
        (uint256 mulX, uint256 mulY) = _ecMul(ic1X, ic1Y, pubInput);
        (uint256 vkX, uint256 vkY) = _ecAdd(ic0X, ic0Y, mulX, mulY);

        // Negate A in G1 for pairing check: e(-A, B) * e(alpha, beta) * e(vk_x, gamma) * e(C, delta) == 1
        uint256 negAY = proof.a[1] == 0 ? 0 : BN254_P - proof.a[1];

        uint256[24] memory input;
        // Pair 0: (-A, B)
        input[0] = proof.a[0];
        input[1] = negAY;
        input[2] = proof.b[0][0];
        input[3] = proof.b[0][1];
        input[4] = proof.b[1][0];
        input[5] = proof.b[1][1];
        // Pair 1: (alpha, beta)
        input[6] = alphaX;
        input[7] = alphaY;
        input[8] = betaX1;
        input[9] = betaX2;
        input[10] = betaY1;
        input[11] = betaY2;
        // Pair 2: (vk_x, gamma)
        input[12] = vkX;
        input[13] = vkY;
        input[14] = gammaX1;
        input[15] = gammaX2;
        input[16] = gammaY1;
        input[17] = gammaY2;
        // Pair 3: (C, delta)
        input[18] = proof.c[0];
        input[19] = proof.c[1];
        input[20] = deltaX1;
        input[21] = deltaX2;
        input[22] = deltaY1;
        input[23] = deltaY2;

        uint256[1] memory out;
        bool ok;
        assembly {
            ok := staticcall(gas(), 0x08, input, 768, out, 32)
        }
        return ok && out[0] == 1;
    }

    /// @inheritdoc IMagnetarVerifier
    function verifyAndSettle(
        bytes32 romDigest,
        bytes32 initialRamDigest,
        bytes32 publicOutputsDigest,
        Groth16Proof calldata proof
    ) external override returns (bytes32 statementHash) {
        if (!verifyProof(romDigest, initialRamDigest, publicOutputsDigest, proof)) {
            revert ProofVerificationFailed();
        }
        // Key `verifiedStatements` on the exact canonical 253-bit BN254 public input
        // authenticated by the Groth16 pairing check (`to_bn254_public_input()` in `magnetar-sdk::evm`).
        statementHash = bytes32(
            computePublicInput(romDigest, initialRamDigest, publicOutputsDigest)
        );
        verifiedStatements[statementHash] = true;
        emit ProofVerified(romDigest, initialRamDigest, publicOutputsDigest, statementHash);
    }

    function _ecAdd(
        uint256 x1,
        uint256 y1,
        uint256 x2,
        uint256 y2
    ) internal view returns (uint256 rx, uint256 ry) {
        uint256[4] memory inp = [x1, y1, x2, y2];
        uint256[2] memory out;
        bool ok;
        assembly {
            ok := staticcall(gas(), 0x06, inp, 128, out, 64)
        }
        if (!ok) revert InvalidProofPoint();
        return (out[0], out[1]);
    }

    function _ecMul(
        uint256 x,
        uint256 y,
        uint256 s
    ) internal view returns (uint256 rx, uint256 ry) {
        uint256[3] memory inp = [x, y, s];
        uint256[2] memory out;
        bool ok;
        assembly {
            ok := staticcall(gas(), 0x07, inp, 96, out, 64)
        }
        if (!ok) revert InvalidProofPoint();
        return (out[0], out[1]);
    }
}
