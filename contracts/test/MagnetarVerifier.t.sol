// SPDX-License-Identifier: MIT OR Apache-2.0
pragma solidity ^0.8.24;

import {IMagnetarVerifier} from "../src/IMagnetarVerifier.sol";
import {MagnetarVerifier} from "../src/MagnetarVerifier.sol";
import {GF128Lib} from "../src/libraries/GF128Lib.sol";
import {KeccakTranscriptMerkleLib} from "../src/libraries/KeccakTranscriptMerkleLib.sol";
import {AdditiveBaseFoldLib} from "../src/libraries/AdditiveBaseFoldLib.sol";

interface Vm {
    function readFileBinary(string calldata path) external view returns (bytes memory);
}

/// @title MagnetarVerifierTest
/// @notice Zero-dependency Foundry test & tamper-rejection suite for the pure binary-field,
///         post-quantum `MagnetarVerifier` (`GF(2^128)` / `GF(2^256)` + `Keccak-256` BaseFold).
contract MagnetarVerifierTest {
    Vm internal constant vm = Vm(address(uint160(uint256(keccak256("hevm cheat code")))));

    bytes32 internal vkRoot;
    bytes32 internal romDigest;
    bytes32 internal initialRamDigest;
    bytes32 internal publicOutputsDigest;
    bytes internal validProof;
    MagnetarVerifier internal verifier;

    function setUp() public {
        bytes memory meta = vm.readFileBinary("test/fixtures/valid_evm_meta.bin");
        require(meta.length == 128, "fixture meta must be 128 bytes");
        bytes32 vkr;
        bytes32 rom;
        bytes32 ram;
        bytes32 pubOut;
        assembly ("memory-safe") {
            vkr := mload(add(meta, 0x20))
            rom := mload(add(meta, 0x40))
            ram := mload(add(meta, 0x60))
            pubOut := mload(add(meta, 0x80))
        }
        vkRoot = vkr;
        romDigest = rom;
        initialRamDigest = ram;
        publicOutputsDigest = pubOut;
        validProof = vm.readFileBinary("test/fixtures/valid_evm_proof.bin");

        verifier = new MagnetarVerifier(vkRoot, 35, 24);
    }

    function testStatementHashPreservesFull256Bits() public view {
        bytes32 rom = bytes32(uint256(0xff112233445566778899aabbccddeeff00112233445566778899aabbccddeeff));
        bytes32 ram = bytes32(uint256(0x2222));
        bytes32 pubOut = bytes32(uint256(0x3333));

        bytes32 got = verifier.computeStatementHash(rom, ram, pubOut);
        bytes32 expected = sha256(abi.encodePacked("magnetar-evm-pq-v2", rom, ram, pubOut));
        require(got == expected, "statement hash mismatch");
    }

    function testGf128Stride5KroneckerMatchesWindowedAndFieldAxioms() public pure {
        // 1. Differential parity between `gf128Mul` (4-bit windowed) and `gf128MulStride5` (16-bit stride-5 Kronecker `mul`)
        uint128 a = 0x0123456789abcdeffedcba9876543210;
        uint128 b = 0xf0e1d2c3b4a5968778695a4b3c2d1e0f;
        uint128 c = 0xdeadbeefcafebabe13579bdf2468ace0;

        require(GF128Lib.gf128Mul(a, b) == GF128Lib.gf128MulStride5(a, b), "stride-5 vs windowed mismatch");
        require(GF128Lib.gf128Mul(a, a) == GF128Lib.gf128Square(a), "gf128Square mismatch");
        require(GF128Lib.mulX127(a) == GF128Lib.gf128Mul(a, uint128(1) << 127), "mulX127 mismatch");
        require(GF128Lib.gf128Mul(a, GF128Lib.gf128Inv(a)) == 1, "gf128Inv mismatch");

        uint256 state = 0x9e3779b97f4a7c15f39cc0605cedc835;
        for (uint256 i = 0; i < 128; ++i) {
            state = uint256(keccak256(abi.encodePacked(state, i)));
            uint128 x = uint128(state);
            uint128 y = uint128(state >> 128);
            require(GF128Lib.gf128Mul(x, y) == GF128Lib.gf128MulStride5(x, y), "fuzz stride-5 mismatch");
            require(GF128Lib.gf128Square(x) == GF128Lib.gf128Mul(x, x), "fuzz square mismatch");
        }

        // 2. Quadratic tower `GF(2^256) = GF(2^128)[Y]/(Y^2 + Y + X^127)` axioms & Galois-norm inverse
        uint256 yGen = GF128Lib.pack256(0, 1);
        uint256 x127 = GF128Lib.pack256(uint128(1) << 127, 0);
        require((GF128Lib.gf256Square(yGen) ^ yGen ^ x127) == 0, "Y^2 + Y + X^127 != 0");

        uint256 z1 = GF128Lib.pack256(a, b);
        uint256 z2 = GF128Lib.pack256(b, c);
        require(GF128Lib.gf256Mul(z1, z2) == GF128Lib.gf256Mul(z2, z1), "gf256 commutativity");
        require(GF128Lib.gf256Square(z1) == GF128Lib.gf256Mul(z1, z1), "gf256 square");
        require(GF128Lib.gf256Mul(z1, GF128Lib.gf256Inv(z1)) == 1, "gf256Inv mismatch");
        require(c != 0, "non-zero");
    }

    function testSubspaceTwiddlesBatchInversionExactness() public pure {
        AdditiveBaseFoldLib.SubspaceTwiddles memory tw = AdditiveBaseFoldLib.computeSubspaceTwiddles(18);
        for (uint256 j = 0; j < 18; ++j) {
            require(GF128Lib.gf128Mul(tw.skVk[j], tw.invSkVk[j]) == 1, "skVk * invSkVk != 1");
            // Normalized subspace polynomial satisfies `s_hat_j(2^j) == 1`
            require(AdditiveBaseFoldLib.sHatEval(tw, j, uint256(1) << j) == 1, "sHatEval(v_j) != 1");
        }
    }

    function testValidProfileAEvmProofVerifiesAndSettles() public {
        require(validProof.length < 128 * 1024, "proof exceeds 128 KiB Ethereum P2P limit");

        bool ok = verifier.verifyProof(romDigest, initialRamDigest, publicOutputsDigest, validProof);
        require(ok, "valid Profile A MagnetarEvmProof failed on-chain verification");

        bytes32 settled = verifier.verifyAndSettle(
            romDigest,
            initialRamDigest,
            publicOutputsDigest,
            validProof
        );
        bytes32 expected = verifier.computeStatementHash(
            romDigest,
            initialRamDigest,
            publicOutputsDigest
        );
        require(settled == expected, "settled statementHash mismatch");
        require(verifier.verifiedStatements(settled), "verifiedStatements mapping not updated");
    }

    function testRejectsTamperedStatementDigestsIncludingTopBits() public view {
        // Flip top bit (bit 255) of `publicOutputsDigest` (previously unauthenticated under BN254 MASK_253!)
        bytes32 badPubTop = bytes32(uint256(publicOutputsDigest) ^ (uint256(1) << 255));
        require(
            !verifier.verifyProof(romDigest, initialRamDigest, badPubTop, validProof),
            "must reject top-bit flip in publicOutputsDigest"
        );

        bytes32 badRom = bytes32(uint256(romDigest) ^ 1);
        require(
            !verifier.verifyProof(badRom, initialRamDigest, publicOutputsDigest, validProof),
            "must reject tampered romDigest"
        );

        bytes32 badRam = bytes32(uint256(initialRamDigest) ^ 1);
        require(
            !verifier.verifyProof(romDigest, badRam, publicOutputsDigest, validProof),
            "must reject tampered initialRamDigest"
        );
    }

    function testRejectsTamperedProofSectionsAndTrailingBytes() public view {
        // 1. Tamper `witRoot` (offset 32..64)
        bytes memory badWit = bytes.concat(validProof);
        badWit[40] ^= 0x01;
        require(
            !verifier.verifyProof(romDigest, initialRamDigest, publicOutputsDigest, badWit),
            "must reject tampered witRoot"
        );

        // 2. Tamper Constraint A sumcheck polynomial (offset 80)
        bytes memory badAlg = bytes.concat(validProof);
        badAlg[80] ^= 0x01;
        require(
            !verifier.verifyProof(romDigest, initialRamDigest, publicOutputsDigest, badAlg),
            "must reject tampered Constraint A sumcheck"
        );

        // 3. Tamper Ring-Switching partials (offset 5000)
        bytes memory badRs = bytes.concat(validProof);
        badRs[5000] ^= 0x01;
        require(
            !verifier.verifyProof(romDigest, initialRamDigest, publicOutputsDigest, badRs),
            "must reject tampered Ring-Switching partials"
        );

        // 4. Tamper Dual-GKR Copy-Permutation Grand-Product (offset 9000)
        bytes memory badGkr = bytes.concat(validProof);
        badGkr[9000] ^= 0x01;
        require(
            !verifier.verifyProof(romDigest, initialRamDigest, publicOutputsDigest, badGkr),
            "must reject tampered Dual-GKR proof"
        );

        // 5. Tamper BaseFold Merkle/coset opening near tail
        bytes memory badBf = bytes.concat(validProof);
        badBf[validProof.length - 128] ^= 0x01;
        require(
            !verifier.verifyProof(romDigest, initialRamDigest, publicOutputsDigest, badBf),
            "must reject tampered BaseFold opening"
        );

        // 6. Trailing 32 zero bytes -> must reject!
        bytes memory trailing = bytes.concat(validProof, bytes32(0));
        require(
            !verifier.verifyProof(romDigest, initialRamDigest, publicOutputsDigest, trailing),
            "must reject trailing bytes"
        );
    }
}
