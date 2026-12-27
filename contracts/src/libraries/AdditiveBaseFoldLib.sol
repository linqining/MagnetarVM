// SPDX-License-Identifier: MIT OR Apache-2.0
pragma solidity ^0.8.24;

import {GF128Lib} from "./GF128Lib.sol";
import {KeccakTranscriptMerkleLib} from "./KeccakTranscriptMerkleLib.sol";

/// @title AdditiveBaseFoldLib
/// @notice Correlated-coset Lin–Chung–Han Additive Reed–Solomon BaseFold PCS verifier over
///         `GF(2^128) -> GF(2^256)` with `Keccak-256` pruned multi-proofs.
/// @dev Matches `crates/magnetar-fast/src/keccak_pcs.rs` (`verify_dual_basefold`) bit-for-bit.
///      Profile A uses `LOG_INV_RATE = 7` (`Rate 1/128`), `LOG_COSET = 3` (`8` elements/leaf),
///      `FINAL_LOG_MSG = 5` (`32` monomial coefficients), `powBits = 24`, `numQueries = 35`
///      (`35 * log2(32/3) + 24/2 = 131.53 > 128` bits Grover post-quantum soundness).
library AdditiveBaseFoldLib {
    uint256 internal constant LOG_INV_RATE = 7;
    uint256 internal constant LOG_COSET = 3;
    uint256 internal constant COSET_SIZE = 8;
    uint256 internal constant FINAL_LOG_MSG = 5;
    uint256 internal constant FINAL_MSG_LEN = 32;

    struct SubspaceTwiddles {
        uint128[24] skVk;
        uint128[24] invSkVk;
        uint128[24] basisBit0; // `s_hat_k(1 << (k + 1))`
        uint128[24] basisBit1; // `s_hat_k(1 << (k + 2))`
    }

    struct VerifyCtx {
        bytes32 vkRoot;
        bytes32 witRoot;
        uint256 logVars;
        uint256 foldRounds;
        uint256 interLayers;
        uint256 logL0Cosets;
        uint256 gamma;
        uint256[] alphas;
        bytes32[] interRoots;
        uint256[32] cFinal;
    }

    /// @notice Deterministically compute the Lin–Chung–Han subspace pivots `sk_vk[0..count]`
    ///         and batch-inverted `inv_sk_vk[0..count]` (`BinaryRsCode::new` in `ntt.rs`).
    function computeSubspaceTwiddles(
        uint256 count
    ) internal pure returns (SubspaceTwiddles memory tw) {
        uint128[24] memory sVals;
        for (uint256 b = 0; b < count; ++b) {
            sVals[b] = uint128(uint256(1) << b);
        }
        uint128[24] memory prefix;
        uint128 acc = 1;
        uint128[24] memory sNext0;
        uint128[24] memory sNext1;
        for (uint256 k = 0; k < count; ++k) {
            uint128 piv = sVals[k];
            tw.skVk[k] = piv;
            acc = GF128Lib.gf128Mul(acc, piv);
            prefix[k] = acc;
            if (k + 1 < count) sNext0[k] = sVals[k + 1];
            if (k + 2 < count) sNext1[k] = sVals[k + 2];
            for (uint256 b = k + 1; b < count; ++b) {
                uint128 v = sVals[b];
                sVals[b] = GF128Lib.gf128Mul(v, v ^ piv);
            }
        }
        // Single `gf128Inv` via Montgomery batch inversion!
        uint128 invAcc = GF128Lib.gf128Inv(acc);
        for (uint256 k = count - 1; k > 0; --k) {
            tw.invSkVk[k] = GF128Lib.gf128Mul(invAcc, prefix[k - 1]);
            invAcc = GF128Lib.gf128Mul(invAcc, tw.skVk[k]);
        }
        tw.invSkVk[0] = invAcc;
        for (uint256 k = 0; k < count; ++k) {
            if (k + 1 < count) tw.basisBit0[k] = GF128Lib.gf128Mul(sNext0[k], tw.invSkVk[k]);
            if (k + 2 < count) tw.basisBit1[k] = GF128Lib.gf128Mul(sNext1[k], tw.invSkVk[k]);
        }
    }

    /// @notice Evaluate normalized `F_2`-linear subspace polynomial `s_hat_{layerK}(Gf128(domainIdx))`.
    function sHatEval(
        SubspaceTwiddles memory tw,
        uint256 layerK,
        uint256 domainIdx
    ) internal pure returns (uint128) {
        uint128 t = uint128(domainIdx);
        for (uint256 j = 0; j < layerK; ++j) {
            t = GF128Lib.gf128Mul(t, t ^ tw.skVk[j]);
        }
        return GF128Lib.gf128Mul(t, tw.invSkVk[layerK]);
    }

    /// @notice Fold an `8`-element `GF(2^256)` coset across 3 consecutive BaseFold layers
    ///         using `F_2`-linearity of `s_hat_k` (`baseLayer + 5` `gf128Mul`s instead of `7 * (baseLayer + 2)`!).
    function foldCoset3Layers(
        SubspaceTwiddles memory tw,
        uint256[8] memory coset,
        uint256 baseLayer,
        uint256 cosetIdx,
        uint256 a0,
        uint256 a1,
        uint256 a2
    ) internal pure returns (uint256) {
        // Walk `t` once to `s_{baseLayer}(cosetIdx << (baseLayer + 3))`!
        uint128 t = uint128(cosetIdx << (baseLayer + 3));
        for (uint256 j = 0; j < baseLayer; ++j) {
            t = GF128Lib.gf128Mul(t, t ^ tw.skVk[j]);
        }

        // Stage 0 (`k = baseLayer`): `lam(t_idx) = base0 ^ (t_idx & 1)*bit0 ^ (t_idx >> 1)*bit1`
        uint128 base0 = GF128Lib.gf128Mul(t, tw.invSkVk[baseLayer]);
        uint128 b0 = tw.basisBit0[baseLayer];
        uint128 b1 = tw.basisBit1[baseLayer];
        uint128[4] memory lam0 = [base0, base0 ^ b0, base0 ^ b1, base0 ^ b0 ^ b1];
        uint256[4] memory s1;
        for (uint256 i = 0; i < 4; ++i) {
            uint256 y0 = coset[i << 1];
            uint256 y1 = coset[(i << 1) + 1];
            s1[i] = y0 ^ GF128Lib.gf256Mul(a0 ^ uint256(lam0[i]), y0 ^ y1);
        }

        // Advance `t` by 1 step to `s_{baseLayer + 1}(cosetIdx << (baseLayer + 3))`
        t = GF128Lib.gf128Mul(t, t ^ tw.skVk[baseLayer]);
        uint256 k1 = baseLayer + 1;
        uint128 base1 = GF128Lib.gf128Mul(t, tw.invSkVk[k1]);
        uint128[2] memory lam1 = [base1, base1 ^ tw.basisBit0[k1]];
        uint256[2] memory s2;
        for (uint256 i = 0; i < 2; ++i) {
            uint256 y0 = s1[i << 1];
            uint256 y1 = s1[(i << 1) + 1];
            s2[i] = y0 ^ GF128Lib.gf256Mul(a1 ^ uint256(lam1[i]), y0 ^ y1);
        }

        // Advance `t` by 1 step to `s_{baseLayer + 2}(cosetIdx << (baseLayer + 3))`
        t = GF128Lib.gf128Mul(t, t ^ tw.skVk[k1]);
        uint256 k2 = baseLayer + 2;
        uint128 lam2 = GF128Lib.gf128Mul(t, tw.invSkVk[k2]);
        return s2[0] ^ GF128Lib.gf256Mul(a2 ^ uint256(lam2), s2[0] ^ s2[1]);
    }

    /// @notice Evaluate `Enc_{shift}(cFinal)[queryIdx]` where `cFinal` has `2^5 = 32` `GF(2^256)` monomials.
    function evalShiftedRsAtQuery(
        SubspaceTwiddles memory tw,
        uint256[32] memory cFinal,
        uint256 shift,
        uint256 queryIdx
    ) internal pure returns (uint256) {
        uint128 t = uint128(queryIdx << shift);
        for (uint256 j = 0; j < shift; ++j) {
            t = GF128Lib.gf128Mul(t, t ^ tw.skVk[j]);
        }
        uint128[5] memory basisPt;
        for (uint256 j = 0; j < FINAL_LOG_MSG; ++j) {
            basisPt[j] = GF128Lib.gf128Mul(t, tw.invSkVk[shift + j]);
            t = GF128Lib.gf128Mul(t, t ^ tw.skVk[shift + j]);
        }

        // Fold 32-element multilinear monomial table along `basisPt[0..5]` (`5` table builds instead of `31`!)
        uint256[32] memory cur;
        for (uint256 i = 0; i < 32; ) {
            cur[i] = cFinal[i];
            unchecked {
                ++i;
            }
        }
        uint256 half = 16;
        for (uint256 lvl = 0; lvl < FINAL_LOG_MSG; ) {
            uint256 sTbl = GF128Lib.initGf128MulTable(basisPt[lvl]);
            for (uint256 i = 0; i < half; ) {
                cur[i] = cur[i << 1] ^ GF128Lib.gf256MulGf128Precomputed(cur[(i << 1) + 1], sTbl);
                unchecked {
                    ++i;
                }
            }
            assembly ("memory-safe") {
                mstore(0x40, sTbl)
            }
            half >>= 1;
            unchecked {
                ++lvl;
            }
        }
        return cur[0];
    }

    /// @notice Verify a `DualBaseFoldProof` directly from calldata matching `keccak_pcs::verify_dual_basefold`.
    function verifyDualBaseFoldCalldata(
        bytes32 vkRoot,
        bytes32 witRoot,
        uint256 logVars,
        uint256[] memory r,
        uint256 vVk,
        uint256 vWit,
        uint256 numQueries,
        uint32 powBits,
        KeccakTranscriptMerkleLib.Transcript memory tr,
        uint256 ptr,
        uint256 endPtr
    ) internal pure returns (bool ok, uint256 nextPtr) {
        if (r.length != logVars || logVars < FINAL_LOG_MSG + LOG_COSET) {
            return (false, ptr);
        }
        uint256 foldRounds = logVars - FINAL_LOG_MSG;
        if ((foldRounds % LOG_COSET) != 0) {
            return (false, ptr);
        }
        VerifyCtx memory ctx;
        ctx.vkRoot = vkRoot;
        ctx.witRoot = witRoot;
        ctx.logVars = logVars;
        ctx.foldRounds = foldRounds;
        ctx.interLayers = (foldRounds / LOG_COSET) - 1;
        ctx.logL0Cosets = logVars + LOG_INV_RATE - LOG_COSET;

        // Header bytes before query openings: `foldRounds * 64 + interLayers * 32 + 32 * 32 + 32`
        uint256 hdrBytes = (foldRounds << 6) + (ctx.interLayers << 5) + 1056;
        if (ptr + hdrBytes > endPtr) {
            return (false, ptr);
        }

        ctx.gamma = KeccakTranscriptMerkleLib.challengeGf256(tr);
        uint256 claim = vVk ^ GF128Lib.gf256Mul(ctx.gamma, vWit);
        uint256 eqPrefix = 1;
        ctx.alphas = new uint256[](foldRounds);
        ctx.interRoots = new bytes32[](ctx.interLayers);

        uint256 rootsPtr = ptr + (foldRounds << 6);
        for (uint256 i = 0; i < ctx.interLayers; ++i) {
            ctx.interRoots[i] = bytes32(_load(rootsPtr + (i << 5)));
        }

        for (uint256 round = 0; round < foldRounds; ++round) {
            uint256 c0 = _load(ptr);
            uint256 c2 = _load(ptr + 32);
            ptr += 64;

            KeccakTranscriptMerkleLib.absorbGf256(tr, c0);
            KeccakTranscriptMerkleLib.absorbGf256(tr, c2);
            uint256 alpha = KeccakTranscriptMerkleLib.challengeGf256(tr);
            uint256 c1 = claim ^ c2;
            claim = c0 ^ GF128Lib.gf256Mul(alpha, c1 ^ GF128Lib.gf256Mul(alpha, c2));
            eqPrefix = GF128Lib.gf256Mul(eqPrefix, 1 ^ r[round] ^ alpha);
            ctx.alphas[round] = alpha;

            if (((round + 1) % LOG_COSET) == 0 && (round + 1) < foldRounds) {
                uint256 layerIdx = ((round + 1) / LOG_COSET) - 1;
                KeccakTranscriptMerkleLib.absorbWord(tr, ctx.interRoots[layerIdx]);
            }
        }

        // Advance `ptr` past `interRoots` to `cFinal` (`32` words = `1,024` bytes)
        ptr = rootsPtr + (ctx.interLayers << 5);
        KeccakTranscriptMerkleLib.absorbCalldataWords(tr, ptr, FINAL_MSG_LEN);
        for (uint256 i = 0; i < FINAL_MSG_LEN; ++i) {
            ctx.cFinal[i] = _load(ptr);
            ptr += 32;
        }

        // 1. Terminal sumcheck identity: `claim == eqPrefix * evalMultilinearMonomial(cFinal, r[foldRounds..])`
        {
            uint256[32] memory cur;
            for (uint256 i = 0; i < 32; ++i) {
                cur[i] = ctx.cFinal[i];
            }
            uint256 half = 16;
            for (uint256 lvl = 0; lvl < FINAL_LOG_MSG; ++lvl) {
                uint256 riTbl = GF128Lib.initGf256MulTable(r[foldRounds + lvl]);
                for (uint256 i = 0; i < half; ++i) {
                    cur[i] = cur[i << 1] ^ GF128Lib.gf256MulPrecomputed(cur[(i << 1) + 1], riTbl);
                }
                assembly ("memory-safe") {
                    mstore(0x40, riTbl)
                }
                half >>= 1;
            }
            if (claim != GF128Lib.gf256Mul(eqPrefix, cur[0])) {
                return (false, ptr);
            }
        }

        // 2. Canonical `u64` PoW nonce + sorted query derivation
        uint256 nonceWord = _load(ptr);
        ptr += 32;
        if ((nonceWord >> 64) != 0) {
            return (false, ptr);
        }
        if (!KeccakTranscriptMerkleLib.verifyPow(tr, powBits, uint64(nonceWord))) {
            return (false, ptr);
        }
        uint256[] memory curQueries = KeccakTranscriptMerkleLib.challengeDistinctSortedQueries(
            tr,
            ctx.logL0Cosets,
            numQueries
        );

        SubspaceTwiddles memory tw = computeSubspaceTwiddles(logVars + LOG_INV_RATE);

        // 3. Level-0 `vkRoot` and `witRoot` verification + 3-layer folding
        uint256[] memory curFoldedVals;
        (ok, ptr, curFoldedVals) = _verifyAndFoldLevel0(ctx, tw, curQueries, ptr, endPtr);
        if (!ok) return (false, ptr);

        // 4. Intermediate folded layers
        for (uint256 stepIdx = 0; stepIdx < ctx.interLayers; ++stepIdx) {
            (ok, ptr, curQueries, curFoldedVals) = _verifyAndFoldInterLayer(
                ctx,
                tw,
                stepIdx,
                curQueries,
                curFoldedVals,
                ptr,
                endPtr
            );
            if (!ok) return (false, ptr);
        }

        // 5. Final low-degree RS codeword evaluation check against `cFinal`
        uint256 finalCnt = curQueries.length;
        for (uint256 i = 0; i < finalCnt; ++i) {
            uint256 expected = evalShiftedRsAtQuery(tw, ctx.cFinal, foldRounds, curQueries[i]);
            if (curFoldedVals[i] != expected) {
                return (false, ptr);
            }
        }

        return (true, ptr);
    }

    function _verifyAndFoldLevel0(
        VerifyCtx memory ctx,
        SubspaceTwiddles memory tw,
        uint256[] memory l0Queries,
        uint256 ptr,
        uint256 endPtr
    ) private pure returns (bool ok, uint256 nextPtr, uint256[] memory foldedVals) {
        uint256 qCnt = l0Queries.length;
        uint256 cosetsBytes = qCnt << 7; // `qCnt * 128` bytes

        // VK Level-0 cosets + Merkle proof
        if (ptr + cosetsBytes + 32 > endPtr) return (false, ptr, foldedVals);
        uint256 vkCosetsPtr = ptr;
        bytes32[] memory vkLeafHashes = _hashCosets128Calldata(vkCosetsPtr, qCnt);
        ptr += cosetsBytes;

        uint256 vkSibLen = _load(ptr);
        ptr += 32;
        if ((vkSibLen >> 64) != 0 || vkSibLen > qCnt * ctx.logL0Cosets || ptr + (vkSibLen << 5) > endPtr) {
            return (false, ptr, foldedVals);
        }
        if (
            !KeccakTranscriptMerkleLib.verifyPrunedMultiProofCalldata(
                ctx.vkRoot,
                ctx.logL0Cosets,
                l0Queries,
                vkLeafHashes,
                ptr,
                vkSibLen
            )
        ) {
            return (false, ptr, foldedVals);
        }
        ptr += (vkSibLen << 5);

        // Witness Level-0 cosets + Merkle proof
        if (ptr + cosetsBytes + 32 > endPtr) return (false, ptr, foldedVals);
        uint256 witCosetsPtr = ptr;
        bytes32[] memory witLeafHashes = _hashCosets128Calldata(witCosetsPtr, qCnt);
        ptr += cosetsBytes;

        uint256 witSibLen = _load(ptr);
        ptr += 32;
        if ((witSibLen >> 64) != 0 || witSibLen > qCnt * ctx.logL0Cosets || ptr + (witSibLen << 5) > endPtr) {
            return (false, ptr, foldedVals);
        }
        if (
            !KeccakTranscriptMerkleLib.verifyPrunedMultiProofCalldata(
                ctx.witRoot,
                ctx.logL0Cosets,
                l0Queries,
                witLeafHashes,
                ptr,
                witSibLen
            )
        ) {
            return (false, ptr, foldedVals);
        }
        ptr += (witSibLen << 5);

        // Fold each Level-0 coset across layers `0, 1, 2` using ONE precomputed `gamma` table across all `35 * 8` elements!
        foldedVals = new uint256[](qCnt);
        uint256 gammaTbl = GF128Lib.initGf256MulTable(ctx.gamma);
        for (uint256 qi = 0; qi < qCnt; ++qi) {
            uint256[8] memory combined = _loadAndCombineCosetL0(
                vkCosetsPtr + (qi << 7),
                witCosetsPtr + (qi << 7),
                gammaTbl
            );
            foldedVals[qi] = foldCoset3Layers(
                tw,
                combined,
                0,
                l0Queries[qi],
                ctx.alphas[0],
                ctx.alphas[1],
                ctx.alphas[2]
            );
        }
        return (true, ptr, foldedVals);
    }

    function _loadAndCombineCosetL0(
        uint256 vkOff,
        uint256 witOff,
        uint256 gammaTbl
    ) private pure returns (uint256[8] memory combined) {
        for (uint256 w = 0; w < 4; ) {
            uint256 vw = _load(vkOff + (w << 5));
            uint256 ww = _load(witOff + (w << 5));
            combined[w << 1] = GF128Lib.gf256MulPrecomputed(uint256(uint128(ww >> 128)), gammaTbl)
                ^ uint256(uint128(vw >> 128));
            combined[(w << 1) + 1] = GF128Lib.gf256MulPrecomputed(uint256(uint128(ww)), gammaTbl)
                ^ uint256(uint128(vw));
            unchecked {
                ++w;
            }
        }
    }

    function _verifyAndFoldInterLayer(
        VerifyCtx memory ctx,
        SubspaceTwiddles memory tw,
        uint256 stepIdx,
        uint256[] memory curQueries,
        uint256[] memory curFoldedVals,
        uint256 ptr,
        uint256 endPtr
    )
        private
        pure
        returns (
            bool ok,
            uint256 nextPtr,
            uint256[] memory parentQueries,
            uint256[] memory nextFoldedVals
        )
    {
        if (ptr + 32 > endPtr) return (false, ptr, parentQueries, nextFoldedVals);
        parentQueries = KeccakTranscriptMerkleLib.dedupParentQueries(curQueries);
        uint256 pCnt = _load(ptr);
        ptr += 32;
        if (pCnt != parentQueries.length) {
            return (false, ptr, parentQueries, nextFoldedVals);
        }
        uint256 sibDataBytes = pCnt * 224; // `7 * 32` bytes per parent coset
        if (ptr + sibDataBytes + 32 > endPtr) {
            return (false, ptr, parentQueries, nextFoldedVals);
        }

        uint256 baseLayer = (stepIdx + 1) * LOG_COSET;
        uint256 logLayerCosets = ctx.logL0Cosets - baseLayer;
        uint256 a0 = ctx.alphas[baseLayer];
        uint256 a1 = ctx.alphas[baseLayer + 1];
        uint256 a2 = ctx.alphas[baseLayer + 2];

        bytes32[] memory leafHashes = new bytes32[](pCnt);
        nextFoldedVals = new uint256[](pCnt);
        uint256 cqCursor = 0;
        uint256 cLen = curQueries.length;

        for (uint256 pi = 0; pi < pCnt; ++pi) {
            uint256 pCoset = parentQueries[pi];
            uint256 firstSlot = curQueries[cqCursor] & 7;
            uint256 firstVal = curFoldedVals[cqCursor];

            uint256[8] memory fullCoset;
            for (uint256 s = 0; s < 8; ++s) {
                if (s == firstSlot) {
                    fullCoset[s] = firstVal;
                } else {
                    fullCoset[s] = _load(ptr);
                    ptr += 32;
                }
            }

            while (cqCursor < cLen && (curQueries[cqCursor] >> 3) == pCoset) {
                uint256 slot = curQueries[cqCursor] & 7;
                if (fullCoset[slot] != curFoldedVals[cqCursor]) {
                    return (false, ptr, parentQueries, nextFoldedVals);
                }
                cqCursor += 1;
            }

            leafHashes[pi] = _hashCoset256(fullCoset);
            nextFoldedVals[pi] = foldCoset3Layers(tw, fullCoset, baseLayer, pCoset, a0, a1, a2);
        }

        uint256 mSibLen = _load(ptr);
        ptr += 32;
        if ((mSibLen >> 64) != 0 || mSibLen > pCnt * ctx.logL0Cosets || ptr + (mSibLen << 5) > endPtr) {
            return (false, ptr, parentQueries, nextFoldedVals);
        }
        if (
            !KeccakTranscriptMerkleLib.verifyPrunedMultiProofCalldata(
                ctx.interRoots[stepIdx],
                logLayerCosets,
                parentQueries,
                leafHashes,
                ptr,
                mSibLen
            )
        ) {
            return (false, ptr, parentQueries, nextFoldedVals);
        }
        ptr += (mSibLen << 5);
        return (true, ptr, parentQueries, nextFoldedVals);
    }

    function _hashCosets128Calldata(
        uint256 basePtr,
        uint256 count
    ) private pure returns (bytes32[] memory hashes) {
        hashes = new bytes32[](count);
        for (uint256 i = 0; i < count; ++i) {
            bytes32 h;
            uint256 off = basePtr + (i << 7);
            assembly ("memory-safe") {
                let mem := mload(0x40)
                calldatacopy(mem, off, 0x80)
                h := keccak256(mem, 0x80)
            }
            hashes[i] = h;
        }
    }

    function _hashCoset256(uint256[8] memory coset) private pure returns (bytes32 h) {
        assembly ("memory-safe") {
            h := keccak256(coset, 0x100)
        }
    }

    function _load(uint256 calldataPtr) private pure returns (uint256 w) {
        assembly ("memory-safe") {
            w := calldataload(calldataPtr)
        }
    }
}
