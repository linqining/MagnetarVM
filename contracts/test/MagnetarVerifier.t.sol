// SPDX-License-Identifier: MIT OR Apache-2.0
pragma solidity ^0.8.24;

import {MagnetarVerifier} from "../src/MagnetarVerifier.sol";
import {IMagnetarVerifier} from "../src/IMagnetarVerifier.sol";

/// @notice Minimal Foundry test suite for MagnetarVerifier (no external forge-std dependency required).
contract MagnetarVerifierTest {
    MagnetarVerifier internal verifier;

    function setUp() public {
        // Generator points for unit-testing public input derivation & point-range checks
        uint256[2] memory g1 = [uint256(1), uint256(2)];
        uint256[2][2] memory g2 = [
            [
                10857046999023057135944570762232829481370756359578518086990519993285655852781,
                11559732032986387107991004021392285783925812861821192530917403151452391805634
            ],
            [
                8495653923123431417604973247489272438418190587263600148770280649306958101930,
                4082367875863433681332203403145435568316851327593401208105741076214120093531
            ]
        ];
        verifier = new MagnetarVerifier(g1, g2, g2, g2, g1, g1);
    }

    function testComputePublicInputMatchesDomainHash() public view {
        bytes32 rom = bytes32(uint256(0x1111));
        bytes32 ram = bytes32(uint256(0x2222));
        bytes32 pubOut = bytes32(uint256(0x3333));

        uint256 got = verifier.computePublicInput(rom, ram, pubOut);
        bytes32 expectedHash = sha256(abi.encodePacked("magnetar-evm-v1", rom, ram, pubOut));
        uint256 expected = uint256(expectedHash) & ((uint256(1) << 253) - 1);
        require(got == expected, "public input mismatch");
        require(got < (uint256(1) << 253), "must fit in 253 bits");
    }

    function testRejectsOutOfFieldProofPoint() public view {
        IMagnetarVerifier.Groth16Proof memory bad = IMagnetarVerifier.Groth16Proof({
            a: [type(uint256).max, 0],
            b: [[uint256(0), uint256(0)], [uint256(0), uint256(0)]],
            c: [uint256(0), uint256(0)]
        });
        try verifier.verifyProof(bytes32(0), bytes32(0), bytes32(0), bad) returns (bool) {
            revert("expected InvalidProofPoint revert");
        } catch {}
    }
}
