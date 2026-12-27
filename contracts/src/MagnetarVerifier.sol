// SPDX-License-Identifier: MIT OR Apache-2.0
pragma solidity ^0.8.24;

import {IMagnetarVerifier} from "./IMagnetarVerifier.sol";
import {GF128Lib} from "./libraries/GF128Lib.sol";
import {KeccakTranscriptMerkleLib} from "./libraries/KeccakTranscriptMerkleLib.sol";
import {AdditiveBaseFoldLib} from "./libraries/AdditiveBaseFoldLib.sol";

/// @title MagnetarVerifier
/// @notice Post-quantum, zero-elliptic-curve binary-field (`GF(2^128)` / `GF(2^256)` + `Keccak-256`)
///         on-chain verifier for MagnetarVM 120-bit HVZK proofs.
/// @dev Eliminates BN254 / Groth16 / elliptic-curve pairings (`0x06`/`0x07`/`0x08`) and `MASK_253`
///      truncation completely. Default **Profile A** (`LOG_INV_RATE = 7`, `numQueries = 35`, `powBits = 24`)
///      provides `35 * log2(32/3) + 24/2 = 131.53 > 128` bits of Grover post-quantum soundness
///      (`143.53` bits classical) under the unconditional BCIKS20 Johnson bound over `GF(2^256)`.
contract MagnetarVerifier is IMagnetarVerifier {
    bytes internal constant DOMAIN_TAG = "magnetar-evm-pq-v2";

    uint256 public constant LOG_ROWS = 14;
    uint256 public constant LOG_VARS = 17;
    uint256 public constant PROFILE_A_QUERIES = 35;
    uint32 public constant PROFILE_A_POW_BITS = 24;

    /// @notice Pre-committed `Keccak-256` BaseFold Merkle root of the universal holographic verifier key `P_vk`.
    bytes32 public immutable vkRoot;
    /// @notice Number of correlated Level-0 coset queries (Profile A: `35`).
    uint256 public immutable numQueries;
    /// @notice Fiat–Shamir `keccak256` PoW leading-zero bits (Profile A: `24`).
    uint32 public immutable powBits;

    /// @notice Tracks settled full 256-bit statement hashes for downstream dApps.
    mapping(bytes32 => bool) public verifiedStatements;

    error InvalidVerifierParameters();
    error ProofVerificationFailed();

    constructor(bytes32 _vkRoot, uint256 _numQueries, uint32 _powBits) {
        if (_vkRoot == bytes32(0) || _numQueries == 0 || _numQueries > 256 || _powBits > 32) {
            revert InvalidVerifierParameters();
        }
        vkRoot = _vkRoot;
        numQueries = _numQueries;
        powBits = _powBits;
    }

    /// @inheritdoc IMagnetarVerifier
    function computeStatementHash(
        bytes32 romDigest,
        bytes32 initialRamDigest,
        bytes32 publicOutputsDigest
    ) public pure override returns (bytes32) {
        return sha256(abi.encodePacked(DOMAIN_TAG, romDigest, initialRamDigest, publicOutputsDigest));
    }

    /// @inheritdoc IMagnetarVerifier
    function verifyProof(
        bytes32 romDigest,
        bytes32 initialRamDigest,
        bytes32 publicOutputsDigest,
        bytes calldata proof
    ) public view override returns (bool) {
        if (proof.length < 2048 || (proof.length & 31) != 0) {
            return false;
        }
        uint256 ptr;
        uint256 endPtr;
        assembly ("memory-safe") {
            ptr := proof.offset
            endPtr := add(proof.offset, proof.length)
        }

        // 0. Check wire version == 2 and read `witRoot`
        if (_loadWord(ptr) != 2) {
            return false;
        }
        bytes32 witRoot = bytes32(_loadWord(ptr + 32));
        ptr += 64;

        bytes32 stmtHash = computeStatementHash(romDigest, initialRamDigest, publicOutputsDigest);
        uint128 pubIn0 = uint128(uint256(stmtHash) >> 128);
        uint128 pubIn1 = uint128(uint256(stmtHash));

        KeccakTranscriptMerkleLib.Transcript memory tr = KeccakTranscriptMerkleLib.init(DOMAIN_TAG);
        KeccakTranscriptMerkleLib.absorbWord(tr, vkRoot);
        KeccakTranscriptMerkleLib.absorbWord(tr, stmtHash);
        KeccakTranscriptMerkleLib.absorbWord(tr, witRoot);

        // 1. Constraint A: 14-round degree-4 algebraic + bit-bridge row sumcheck
        uint256[] memory rAlg;
        uint256[4] memory algVkEvals;
        uint256[8] memory algWitEvals;
        {
            bool okA;
            (okA, ptr, rAlg, algVkEvals, algWitEvals) = _verifyConstraintA(tr, ptr, endPtr, pubIn0, pubIn1);
            if (!okA) return false;
        }

        // 2. Constraint B: 19-round degree-4 32-bit Boolean `Ch/Maj` bit-gate sumcheck
        uint256[] memory rBitGate;
        uint256 bitQMajEval;
        uint256[4] memory bitBEvals;
        {
            bool okB;
            (okB, ptr, rBitGate, bitQMajEval, bitBEvals) = _verifyConstraintB(tr, ptr, endPtr);
            if (!okB) return false;
        }

        // 3. Zero-Table 32-Bit Frobenius Ring-Switching
        uint256[] memory rStar;
        uint256 rsVStar;
        {
            bool okRs;
            (okRs, ptr, rStar, rsVStar) = _verifyRingSwitching(tr, ptr, endPtr, rBitGate, bitBEvals);
            if (!okRs) return false;
        }

        // 4. Constraint C: 16-layer Commit-Free Fused Dual-GKR Copy-Permutation Grand-Product
        uint256[] memory rPerm;
        uint256 permSigmaEval;
        uint256 permWEval;
        {
            bool okPerm;
            (okPerm, ptr, rPerm, permSigmaEval, permWEval) = _verifyDualGkrPerm(tr, ptr, endPtr);
            if (!okPerm) return false;
        }

        // 5. 17-round Claim-Batching Quadratic Sumcheck -> `(rOpen, openVVk, openVWit)`
        uint256[] memory rOpen;
        uint256 openVVk;
        uint256 openVWit;
        {
            bool okBatch;
            (okBatch, ptr, rOpen, openVVk, openVWit) = _verifyClaimBatching(
                tr,
                ptr,
                endPtr,
                rAlg,
                algVkEvals,
                algWitEvals,
                rBitGate,
                bitQMajEval,
                rStar,
                rsVStar,
                rPerm,
                permSigmaEval,
                permWEval
            );
            if (!okBatch) return false;
        }

        // 6. Correlated-Coset Rate-1/128 `DualBaseFoldProof` + exact EOF framing check
        bool okBf;
        (okBf, ptr) = AdditiveBaseFoldLib.verifyDualBaseFoldCalldata(
            vkRoot,
            witRoot,
            LOG_VARS,
            rOpen,
            openVVk,
            openVWit,
            numQueries,
            powBits,
            tr,
            ptr,
            endPtr
        );
        return okBf && (ptr == endPtr);
    }

    /// @inheritdoc IMagnetarVerifier
    function verifyAndSettle(
        bytes32 romDigest,
        bytes32 initialRamDigest,
        bytes32 publicOutputsDigest,
        bytes calldata proof
    ) external override returns (bytes32 statementHash) {
        if (!verifyProof(romDigest, initialRamDigest, publicOutputsDigest, proof)) {
            revert ProofVerificationFailed();
        }
        statementHash = computeStatementHash(romDigest, initialRamDigest, publicOutputsDigest);
        verifiedStatements[statementHash] = true;
        emit ProofVerified(romDigest, initialRamDigest, publicOutputsDigest, statementHash);
    }

    // ========================================================================
    // Internal Verifier Sub-Protocols
    // ========================================================================

    function _verifyConstraintA(
        KeccakTranscriptMerkleLib.Transcript memory tr,
        uint256 ptr,
        uint256 endPtr,
        uint128 pubIn0,
        uint128 pubIn1
    )
        private
        pure
        returns (
            bool ok,
            uint256 nextPtr,
            uint256[] memory rAlg,
            uint256[4] memory vkEvals,
            uint256[8] memory witEvals
        )
    {
        // Need `14 * 4 + 4 + 8 = 68` words = `2,176` bytes
        if (ptr + 2176 > endPtr) return (false, ptr, rAlg, vkEvals, witEvals);

        uint256[] memory tauAlg = KeccakTranscriptMerkleLib.challengeGf256Vec(tr, LOG_ROWS);
        uint256 eta = KeccakTranscriptMerkleLib.challengeGf256(tr);

        uint256 claim = 0;
        rAlg = new uint256[](LOG_ROWS);
        for (uint256 i = 0; i < LOG_ROWS; ++i) {
            uint256 c0 = _loadWord(ptr);
            uint256 c2 = _loadWord(ptr + 32);
            uint256 c3 = _loadWord(ptr + 64);
            uint256 c4 = _loadWord(ptr + 96);
            ptr += 128;

            KeccakTranscriptMerkleLib.absorbGf256(tr, c0);
            KeccakTranscriptMerkleLib.absorbGf256(tr, c2);
            KeccakTranscriptMerkleLib.absorbGf256(tr, c3);
            KeccakTranscriptMerkleLib.absorbGf256(tr, c4);
            uint256 ch = KeccakTranscriptMerkleLib.challengeGf256(tr);
            claim = _evalQuartic(claim, c0, c2, c3, c4, ch);
            rAlg[i] = ch;
        }

        uint256 vkPtr = ptr;
        for (uint256 i = 0; i < 4; ++i) {
            vkEvals[i] = _loadWord(ptr);
            ptr += 32;
        }
        uint256 witPtr = ptr;
        for (uint256 i = 0; i < 8; ++i) {
            witEvals[i] = _loadWord(ptr);
            ptr += 32;
        }

        uint256 pubEval = _evalPubPoly(rAlg, pubIn0, pubIn1);
        uint256 eqAlg = GF128Lib.eqEvalGf256(tauAlg, rAlg);

        uint256 eta2 = GF128Lib.gf256Square(eta);
        uint256 eta3 = GF128Lib.gf256Mul(eta2, eta);
        uint256 eta4 = GF128Lib.gf256Square(eta2);

        // `eq0 = qm * w0 * w1 ^ (1 ^ qb) * (ql * w0 ^ w2 ^ w3) ^ qr * w1 ^ pubEval`
        uint256 eq0 = GF128Lib.gf256Mul(GF128Lib.gf256Mul(vkEvals[1], witEvals[0]), witEvals[1])
            ^ GF128Lib.gf256Mul(
                1 ^ vkEvals[0],
                GF128Lib.gf256Mul(vkEvals[2], witEvals[0]) ^ witEvals[2] ^ witEvals[3]
            )
            ^ GF128Lib.gf256Mul(vkEvals[3], witEvals[1])
            ^ pubEval;

        uint256 brInner = (witEvals[0] ^ witEvals[4])
            ^ GF128Lib.gf256Mul(eta, witEvals[1] ^ witEvals[5])
            ^ GF128Lib.gf256Mul(eta2, witEvals[2] ^ witEvals[6])
            ^ GF128Lib.gf256Mul(eta3, witEvals[3] ^ witEvals[7]);
        uint256 br = GF128Lib.gf256Mul(vkEvals[0], brInner);

        if (claim != GF128Lib.gf256Mul(eqAlg, eq0 ^ GF128Lib.gf256Mul(eta4, br))) {
            return (false, ptr, rAlg, vkEvals, witEvals);
        }

        KeccakTranscriptMerkleLib.absorbCalldataWords(tr, vkPtr, 4);
        KeccakTranscriptMerkleLib.absorbCalldataWords(tr, witPtr, 8);
        return (true, ptr, rAlg, vkEvals, witEvals);
    }

    function _verifyConstraintB(
        KeccakTranscriptMerkleLib.Transcript memory tr,
        uint256 ptr,
        uint256 endPtr
    )
        private
        pure
        returns (
            bool ok,
            uint256 nextPtr,
            uint256[] memory rBitGate,
            uint256 qMajEval,
            uint256[4] memory bEvals
        )
    {
        uint256 bitVars = 5 + LOG_ROWS; // 19
        // `19 * 4 + 1 + 4 = 81` words = `2,592` bytes
        if (ptr + 2592 > endPtr) return (false, ptr, rBitGate, qMajEval, bEvals);

        uint256[] memory tauBit = KeccakTranscriptMerkleLib.challengeGf256Vec(tr, bitVars);
        uint256 claim = 0;
        rBitGate = new uint256[](bitVars);
        for (uint256 i = 0; i < bitVars; ++i) {
            uint256 c0 = _loadWord(ptr);
            uint256 c2 = _loadWord(ptr + 32);
            uint256 c3 = _loadWord(ptr + 64);
            uint256 c4 = _loadWord(ptr + 96);
            ptr += 128;

            KeccakTranscriptMerkleLib.absorbGf256(tr, c0);
            KeccakTranscriptMerkleLib.absorbGf256(tr, c2);
            KeccakTranscriptMerkleLib.absorbGf256(tr, c3);
            KeccakTranscriptMerkleLib.absorbGf256(tr, c4);
            uint256 ch = KeccakTranscriptMerkleLib.challengeGf256(tr);
            claim = _evalQuartic(claim, c0, c2, c3, c4, ch);
            rBitGate[i] = ch;
        }

        qMajEval = _loadWord(ptr);
        ptr += 32;
        uint256 bPtr = ptr;
        for (uint256 i = 0; i < 4; ++i) {
            bEvals[i] = _loadWord(ptr);
            ptr += 32;
        }

        uint256 eqBit = GF128Lib.eqEvalGf256(tauBit, rBitGate);
        uint256 gateTerm = bEvals[3]
            ^ GF128Lib.gf256Mul(bEvals[0], bEvals[1])
            ^ GF128Lib.gf256Mul(GF128Lib.gf256Mul(qMajEval, bEvals[2]), bEvals[0] ^ bEvals[1])
            ^ GF128Lib.gf256Mul(1 ^ qMajEval, bEvals[2]);
        if (claim != GF128Lib.gf256Mul(eqBit, gateTerm)) {
            return (false, ptr, rBitGate, qMajEval, bEvals);
        }

        KeccakTranscriptMerkleLib.absorbGf256(tr, qMajEval);
        KeccakTranscriptMerkleLib.absorbCalldataWords(tr, bPtr, 4);
        return (true, ptr, rBitGate, qMajEval, bEvals);
    }

    function _verifyRingSwitching(
        KeccakTranscriptMerkleLib.Transcript memory tr,
        uint256 ptr,
        uint256 endPtr,
        uint256[] memory rBitGate,
        uint256[4] memory bEvals
    ) private pure returns (bool ok, uint256 nextPtr, uint256[] memory rStar, uint256 vStar) {
        uint256 rsVars = LOG_ROWS + 2; // 16
        // `32 + 16 * 2 + 1 = 65` words = `2,080` bytes
        if (ptr + 2080 > endPtr) return (false, ptr, rStar, vStar);

        uint256[] memory rBCol = KeccakTranscriptMerkleLib.challengeGf256Vec(tr, 2);
        uint256[] memory eqBCol = GF128Lib.eqTableGf256(rBCol);
        uint256 vBCombined = GF128Lib.gf256Mul(bEvals[0], eqBCol[0])
            ^ GF128Lib.gf256Mul(bEvals[1], eqBCol[1])
            ^ GF128Lib.gf256Mul(bEvals[2], eqBCol[2])
            ^ GF128Lib.gf256Mul(bEvals[3], eqBCol[3]);

        uint256[] memory rU = new uint256[](5);
        for (uint256 i = 0; i < 5; ++i) {
            rU[i] = rBitGate[i];
        }
        uint256[] memory eqRU = GF128Lib.eqTableGf256(rU);

        uint256 partialsPtr = ptr;
        uint256[32] memory partials;
        uint256 recomposed = 0;
        for (uint256 u = 0; u < 32; ++u) {
            uint256 su = _loadWord(ptr);
            ptr += 32;
            partials[u] = su;
            recomposed ^= GF128Lib.gf256Mul(su, eqRU[u]);
        }
        if (recomposed != vBCombined) {
            return (false, ptr, rStar, vStar);
        }

        KeccakTranscriptMerkleLib.absorbCalldataWords(tr, partialsPtr, 32);
        uint256 gammaRs = KeccakTranscriptMerkleLib.challengeGf256(tr);

        uint256 claim = _computeRingSwitch32Target(partials, gammaRs);
        rStar = new uint256[](rsVars);
        for (uint256 i = 0; i < rsVars; ++i) {
            uint256 c0 = _loadWord(ptr);
            uint256 c2 = _loadWord(ptr + 32);
            ptr += 64;
            KeccakTranscriptMerkleLib.absorbGf256(tr, c0);
            KeccakTranscriptMerkleLib.absorbGf256(tr, c2);
            uint256 ch = KeccakTranscriptMerkleLib.challengeGf256(tr);
            claim = _evalQuadratic(claim, c0, c2, ch);
            rStar[i] = ch;
        }
        vStar = _loadWord(ptr);
        ptr += 32;

        uint256[] memory rHiRs = new uint256[](rsVars);
        for (uint256 i = 0; i < LOG_ROWS; ++i) {
            rHiRs[i] = rBitGate[5 + i];
        }
        rHiRs[LOG_ROWS] = rBCol[0];
        rHiRs[LOG_ROWS + 1] = rBCol[1];

        uint256 aAtRStar = _evalFrob128Indicator(gammaRs, rHiRs, rStar);
        if (claim != GF128Lib.gf256Mul(vStar, aAtRStar)) {
            return (false, ptr, rStar, vStar);
        }
        KeccakTranscriptMerkleLib.absorbGf256(tr, vStar);
        return (true, ptr, rStar, vStar);
    }

    function _verifyDualGkrPerm(
        KeccakTranscriptMerkleLib.Transcript memory tr,
        uint256 ptr,
        uint256 endPtr
    )
        private
        pure
        returns (
            bool ok,
            uint256 nextPtr,
            uint256[] memory rPerm,
            uint256 sigmaEval,
            uint256 wEval
        )
    {
        uint256 gkrDepth = LOG_ROWS + 2; // 16 (`k = 1..15`, sum(1..15) = 120 cubic rounds)
        // `5 + 120 * 3 + 15 * 4 + 2 = 427` words = `13,664` bytes
        if (ptr + 13664 > endPtr) return (false, ptr, rPerm, sigmaEval, wEval);

        uint256 betaPerm = KeccakTranscriptMerkleLib.challengeGf256(tr);
        uint256 gammaPerm = KeccakTranscriptMerkleLib.challengeGf256(tr);

        uint256 rootProd = _loadWord(ptr);
        uint256 l1Num0 = _loadWord(ptr + 32);
        uint256 l1Num1 = _loadWord(ptr + 64);
        uint256 l1Den0 = _loadWord(ptr + 96);
        uint256 l1Den1 = _loadWord(ptr + 128);
        ptr += 160;

        if (
            rootProd == 0 ||
            GF128Lib.gf256Mul(l1Num0, l1Num1) != rootProd ||
            GF128Lib.gf256Mul(l1Den0, l1Den1) != rootProd
        ) {
            return (false, ptr, rPerm, sigmaEval, wEval);
        }

        KeccakTranscriptMerkleLib.absorbGf256(tr, rootProd);
        KeccakTranscriptMerkleLib.absorbGf256(tr, l1Num0);
        KeccakTranscriptMerkleLib.absorbGf256(tr, l1Num1);
        KeccakTranscriptMerkleLib.absorbGf256(tr, l1Den0);
        KeccakTranscriptMerkleLib.absorbGf256(tr, l1Den1);

        uint256 alpha0 = KeccakTranscriptMerkleLib.challengeGf256(tr);
        rPerm = new uint256[](1);
        rPerm[0] = alpha0;
        uint256 vNum = l1Num0 ^ GF128Lib.gf256Mul(alpha0, l1Num0 ^ l1Num1);
        uint256 vDen = l1Den0 ^ GF128Lib.gf256Mul(alpha0, l1Den0 ^ l1Den1);

        for (uint256 k = 1; k < gkrDepth; ++k) {
            uint256 rho = KeccakTranscriptMerkleLib.challengeGf256(tr);
            uint256 claim = vNum ^ GF128Lib.gf256Mul(rho, vDen);
            uint256[] memory rX = new uint256[](k);
            for (uint256 r = 0; r < k; ++r) {
                uint256 c0 = _loadWord(ptr);
                uint256 c2 = _loadWord(ptr + 32);
                uint256 c3 = _loadWord(ptr + 64);
                ptr += 96;
                KeccakTranscriptMerkleLib.absorbGf256(tr, c0);
                KeccakTranscriptMerkleLib.absorbGf256(tr, c2);
                KeccakTranscriptMerkleLib.absorbGf256(tr, c3);
                uint256 ch = KeccakTranscriptMerkleLib.challengeGf256(tr);
                claim = _evalCubic(claim, c0, c2, c3, ch);
                rX[r] = ch;
            }

            uint256 uNum0 = _loadWord(ptr);
            uint256 uNum1 = _loadWord(ptr + 32);
            uint256 uDen0 = _loadWord(ptr + 64);
            uint256 uDen1 = _loadWord(ptr + 96);
            ptr += 128;

            uint256 eqVal = GF128Lib.eqEvalGf256(rPerm, rX);
            uint256 expected = GF128Lib.gf256Mul(
                eqVal,
                GF128Lib.gf256Mul(uNum0, uNum1)
                    ^ GF128Lib.gf256Mul(rho, GF128Lib.gf256Mul(uDen0, uDen1))
            );
            if (claim != expected) {
                return (false, ptr, rPerm, sigmaEval, wEval);
            }

            KeccakTranscriptMerkleLib.absorbGf256(tr, uNum0);
            KeccakTranscriptMerkleLib.absorbGf256(tr, uNum1);
            KeccakTranscriptMerkleLib.absorbGf256(tr, uDen0);
            KeccakTranscriptMerkleLib.absorbGf256(tr, uDen1);
            uint256 alphaNext = KeccakTranscriptMerkleLib.challengeGf256(tr);

            vNum = uNum0 ^ GF128Lib.gf256Mul(alphaNext, uNum0 ^ uNum1);
            vDen = uDen0 ^ GF128Lib.gf256Mul(alphaNext, uDen0 ^ uDen1);

            uint256[] memory nextR = new uint256[](k + 1);
            nextR[0] = alphaNext;
            for (uint256 i = 0; i < k; ++i) {
                nextR[i + 1] = rX[i];
            }
            rPerm = nextR;
        }

        sigmaEval = _loadWord(ptr);
        wEval = _loadWord(ptr + 32);
        ptr += 64;

        uint256 idEval = _evalCanonicalWireIdMle(rPerm);
        uint256 bwg = GF128Lib.gf256Mul(betaPerm, wEval) ^ gammaPerm;
        if (vNum != (idEval ^ bwg) || vDen != (sigmaEval ^ bwg)) {
            return (false, ptr, rPerm, sigmaEval, wEval);
        }

        KeccakTranscriptMerkleLib.absorbGf256(tr, sigmaEval);
        KeccakTranscriptMerkleLib.absorbGf256(tr, wEval);
        return (true, ptr, rPerm, sigmaEval, wEval);
    }

    function _verifyClaimBatching(
        KeccakTranscriptMerkleLib.Transcript memory tr,
        uint256 ptr,
        uint256 endPtr,
        uint256[] memory rAlg,
        uint256[4] memory algVkEvals,
        uint256[8] memory algWitEvals,
        uint256[] memory rBitGate,
        uint256 bitQMajEval,
        uint256[] memory rStar,
        uint256 rsVStar,
        uint256[] memory rPerm,
        uint256 permSigmaEval,
        uint256 permWEval
    )
        private
        pure
        returns (bool ok, uint256 nextPtr, uint256[] memory rOpen, uint256 openVVk, uint256 openVWit)
    {
        // `17 * 2 + 2 = 36` words = `1,152` bytes
        if (ptr + 1152 > endPtr) return (false, ptr, rOpen, openVVk, openVWit);

        uint256 batchAlpha = KeccakTranscriptMerkleLib.challengeGf256(tr);
        uint256[16] memory vals = [
            algVkEvals[0],
            algVkEvals[1],
            algVkEvals[2],
            algVkEvals[3],
            bitQMajEval,
            permSigmaEval,
            algWitEvals[0],
            algWitEvals[1],
            algWitEvals[2],
            algWitEvals[3],
            algWitEvals[4],
            algWitEvals[5],
            algWitEvals[6],
            algWitEvals[7],
            rsVStar,
            permWEval
        ];

        uint256 alphaTbl = GF128Lib.initGf256MulTable(batchAlpha);
        uint256 claim = vals[15];
        for (uint256 i = 15; i > 0; ) {
            unchecked {
                --i;
            }
            claim = GF128Lib.gf256MulPrecomputed(claim, alphaTbl) ^ vals[i];
        }

        rOpen = new uint256[](LOG_VARS);
        for (uint256 i = 0; i < LOG_VARS; ++i) {
            uint256 c0 = _loadWord(ptr);
            uint256 c2 = _loadWord(ptr + 32);
            ptr += 64;
            KeccakTranscriptMerkleLib.absorbGf256(tr, c0);
            KeccakTranscriptMerkleLib.absorbGf256(tr, c2);
            uint256 ch = KeccakTranscriptMerkleLib.challengeGf256(tr);
            claim = _evalQuadratic(claim, c0, c2, ch);
            rOpen[i] = ch;
        }
        openVVk = _loadWord(ptr);
        openVWit = _loadWord(ptr + 32);
        ptr += 64;

        // Precompute `eq(rAlg, rOpen[0..14])`, `eq(rBitGate[5..19], rOpen[0..14])`, `eq(rPerm, rOpen[0..16])`, `eq(rStar, rOpen[0..16])`!
        uint256 eqAlgRow = 1 ^ rAlg[0] ^ rOpen[0];
        uint256 eqBitRow = 1 ^ rBitGate[5] ^ rOpen[0];
        for (uint256 i = 1; i < LOG_ROWS; ++i) {
            eqAlgRow = GF128Lib.gf256Mul(eqAlgRow, 1 ^ rAlg[i] ^ rOpen[i]);
            eqBitRow = GF128Lib.gf256Mul(eqBitRow, 1 ^ rBitGate[5 + i] ^ rOpen[i]);
        }
        uint256 eqPerm16 = 1 ^ rPerm[0] ^ rOpen[0];
        uint256 eqRs16 = 1 ^ rStar[0] ^ rOpen[0];
        for (uint256 i = 1; i < LOG_ROWS + 2; ++i) {
            eqPerm16 = GF128Lib.gf256Mul(eqPerm16, 1 ^ rPerm[i] ^ rOpen[i]);
            eqRs16 = GF128Lib.gf256Mul(eqRs16, 1 ^ rStar[i] ^ rOpen[i]);
        }

        uint256[3] memory rCol = [rOpen[LOG_ROWS], rOpen[LOG_ROWS + 1], rOpen[LOG_ROWS + 2]];
        uint256[] memory rColDyn = new uint256[](3);
        rColDyn[0] = rCol[0];
        rColDyn[1] = rCol[1];
        rColDyn[2] = rCol[2];
        uint256[] memory eqCol = GF128Lib.eqTableGf256(rColDyn);

        uint256 eqVk = 0;
        uint256 eqWit = 0;
        uint256 aPow = 1;
        // 6 VK claims: `cols 4..8` at `rAlg`, `col 6` at `rBitRow`, `(rPerm, 0)`
        for (uint256 c = 4; c < 8; ++c) {
            eqVk ^= GF128Lib.gf256Mul(aPow, GF128Lib.gf256Mul(eqAlgRow, eqCol[c]));
            aPow = GF128Lib.gf256MulPrecomputed(aPow, alphaTbl);
        }
        eqVk ^= GF128Lib.gf256Mul(aPow, GF128Lib.gf256Mul(eqBitRow, eqCol[6]));
        aPow = GF128Lib.gf256MulPrecomputed(aPow, alphaTbl);
        eqVk ^= GF128Lib.gf256Mul(aPow, GF128Lib.gf256Mul(eqPerm16, 1 ^ rCol[2]));
        aPow = GF128Lib.gf256MulPrecomputed(aPow, alphaTbl);

        // 10 Wit claims: `cols 0..8` at `rAlg`, `(rStar, 1)`, `(rPerm, 0)`
        for (uint256 c = 0; c < 8; ++c) {
            eqWit ^= GF128Lib.gf256Mul(aPow, GF128Lib.gf256Mul(eqAlgRow, eqCol[c]));
            aPow = GF128Lib.gf256MulPrecomputed(aPow, alphaTbl);
        }
        eqWit ^= GF128Lib.gf256Mul(aPow, GF128Lib.gf256Mul(eqRs16, rCol[2]));
        aPow = GF128Lib.gf256MulPrecomputed(aPow, alphaTbl);
        eqWit ^= GF128Lib.gf256Mul(aPow, GF128Lib.gf256Mul(eqPerm16, 1 ^ rCol[2]));

        if (claim != (GF128Lib.gf256Mul(openVVk, eqVk) ^ GF128Lib.gf256Mul(openVWit, eqWit))) {
            return (false, ptr, rOpen, openVVk, openVWit);
        }

        KeccakTranscriptMerkleLib.absorbGf256(tr, openVVk);
        KeccakTranscriptMerkleLib.absorbGf256(tr, openVWit);
        return (true, ptr, rOpen, openVVk, openVWit);
    }

    // ========================================================================
    // Low-Level Algebraic Helpers
    // ========================================================================

    function _loadWord(uint256 calldataPtr) private pure returns (uint256 w) {
        assembly ("memory-safe") {
            w := calldataload(calldataPtr)
        }
    }

    function _evalQuadratic(
        uint256 claim,
        uint256 c0,
        uint256 c2,
        uint256 r
    ) private pure returns (uint256 res) {
        uint256 tbl = GF128Lib.initGf256MulTable(r);
        uint256 c1 = claim ^ c2;
        res = c0 ^ GF128Lib.gf256MulPrecomputed(c1 ^ GF128Lib.gf256MulPrecomputed(c2, tbl), tbl);
        assembly ("memory-safe") {
            mstore(0x40, tbl)
        }
    }

    function _evalCubic(
        uint256 claim,
        uint256 c0,
        uint256 c2,
        uint256 c3,
        uint256 r
    ) private pure returns (uint256 res) {
        uint256 tbl = GF128Lib.initGf256MulTable(r);
        uint256 c1 = claim ^ c2 ^ c3;
        uint256 inner = c2 ^ GF128Lib.gf256MulPrecomputed(c3, tbl);
        res = c0 ^ GF128Lib.gf256MulPrecomputed(c1 ^ GF128Lib.gf256MulPrecomputed(inner, tbl), tbl);
        assembly ("memory-safe") {
            mstore(0x40, tbl)
        }
    }

    function _evalQuartic(
        uint256 claim,
        uint256 c0,
        uint256 c2,
        uint256 c3,
        uint256 c4,
        uint256 r
    ) private pure returns (uint256 res) {
        uint256 tbl = GF128Lib.initGf256MulTable(r);
        uint256 c1 = claim ^ c2 ^ c3 ^ c4;
        uint256 inner = c3 ^ GF128Lib.gf256MulPrecomputed(c4, tbl);
        inner = c2 ^ GF128Lib.gf256MulPrecomputed(inner, tbl);
        res = c0 ^ GF128Lib.gf256MulPrecomputed(c1 ^ GF128Lib.gf256MulPrecomputed(inner, tbl), tbl);
        assembly ("memory-safe") {
            mstore(0x40, tbl)
        }
    }

    function _evalPubPoly(
        uint256[] memory rAlg,
        uint128 pubIn0,
        uint128 pubIn1
    ) private pure returns (uint256) {
        uint256 highZero = 1;
        for (uint256 i = 2; i < LOG_ROWS; ++i) {
            highZero = GF128Lib.gf256Mul(highZero, 1 ^ rAlg[i]);
        }
        uint256 r0 = rAlg[0];
        uint256 r1 = rAlg[1];
        uint256 oneR0 = 1 ^ r0;
        uint256 oneR1 = 1 ^ r1;
        uint256 eqJ0 = GF128Lib.gf256Mul(GF128Lib.gf256Mul(oneR0, oneR1), highZero);
        uint256 eqJ1 = GF128Lib.gf256Mul(GF128Lib.gf256Mul(r0, oneR1), highZero);
        uint256 eqJ2 = GF128Lib.gf256Mul(GF128Lib.gf256Mul(oneR0, r1), highZero);
        return GF128Lib.gf256MulGf128(eqJ0, pubIn0) ^ GF128Lib.gf256MulGf128(eqJ1, pubIn1) ^ eqJ2;
    }

    function _evalCanonicalWireIdMle(uint256[] memory rPerm) private pure returns (uint256 acc) {
        for (uint256 i = 0; i < LOG_ROWS + 2; ++i) {
            acc ^= GF128Lib.gf256MulGf128(rPerm[i], uint128(uint256(1) << i));
        }
    }

    /// @dev Evaluate `T_rs = sum_{u=0}^{31} L_gamma(s_u) * X^u = sum_{k=0}^{127} gamma^k * (sum_{u=0}^{31} s_u^(2^k) * X^u)`.
    ///      Fused Yul Horner `mulX` + `gf256Square` + precomputed `gamma` table Horner accumulation!
    function _computeRingSwitch32Target(
        uint256[32] memory s,
        uint256 gamma
    ) private pure returns (uint256 acc) {
        uint256[128] memory cks;
        for (uint256 k = 0; k < 128; ) {
            uint256 ck;
            assembly ("memory-safe") {
                let m := 0xffffffffffffffffffffffffffffffff
                let hLo := 0
                let hHi := 0
                let p := add(s, 0x3e0)
                for { let i := 0 } lt(i, 32) { i := add(i, 1) } {
                    let v := mload(p)
                    hLo := xor(and(xor(shl(1, hLo), mul(shr(127, hLo), 0x87)), m), and(v, m))
                    hHi := xor(and(xor(shl(1, hHi), mul(shr(127, hHi), 0x87)), m), shr(128, v))
                    p := sub(p, 0x20)
                }
                ck := or(shl(128, hHi), hLo)
            }
            cks[k] = ck;

            if (k + 1 < 128) {
                for (uint256 u = 0; u < 32; ) {
                    s[u] = GF128Lib.gf256Square(s[u]);
                    unchecked {
                        ++u;
                    }
                }
            }
            unchecked {
                ++k;
            }
        }
        uint256 gTbl = GF128Lib.initGf256MulTable(gamma);
        acc = cks[127];
        for (uint256 k = 127; k > 0; ) {
            unchecked {
                --k;
            }
            acc = GF128Lib.gf256MulPrecomputed(acc, gTbl) ^ cks[k];
        }
        assembly ("memory-safe") {
            mstore(0x40, gTbl)
        }
    }

    /// @dev Evaluate `A_gamma~(rStar) = sum_{k=0}^{127} gamma^k * eq(rStar, rHi^(2^k))` with zero tables
    ///      and precomputed `gamma` Horner evaluation!
    function _evalFrob128Indicator(
        uint256 gamma,
        uint256[] memory rHi,
        uint256[] memory rStar
    ) private pure returns (uint256 acc) {
        uint256 n = rStar.length;
        uint256[] memory onePlusRStar = new uint256[](n);
        uint256[] memory rHiFrob = new uint256[](n);
        for (uint256 i = 0; i < n; ) {
            onePlusRStar[i] = 1 ^ rStar[i];
            rHiFrob[i] = rHi[i];
            unchecked {
                ++i;
            }
        }
        uint256[128] memory eqs;
        for (uint256 k = 0; k < 128; ) {
            uint256 eqVal = onePlusRStar[0] ^ rHiFrob[0];
            for (uint256 i = 1; i < n; ) {
                eqVal = GF128Lib.gf256Mul(eqVal, onePlusRStar[i] ^ rHiFrob[i]);
                unchecked {
                    ++i;
                }
            }
            eqs[k] = eqVal;
            if (k + 1 < 128) {
                for (uint256 i = 0; i < n; ) {
                    rHiFrob[i] = GF128Lib.gf256Square(rHiFrob[i]);
                    unchecked {
                        ++i;
                    }
                }
            }
            unchecked {
                ++k;
            }
        }
        uint256 gTbl = GF128Lib.initGf256MulTable(gamma);
        acc = eqs[127];
        for (uint256 k = 127; k > 0; ) {
            unchecked {
                --k;
            }
            acc = GF128Lib.gf256MulPrecomputed(acc, gTbl) ^ eqs[k];
        }
        assembly ("memory-safe") {
            mstore(0x40, gTbl)
        }
    }
}
