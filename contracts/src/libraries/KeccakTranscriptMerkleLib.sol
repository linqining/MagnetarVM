// SPDX-License-Identifier: MIT OR Apache-2.0
pragma solidity ^0.8.24;

/// @title KeccakTranscriptMerkleLib
/// @notice EVM word-aligned `keccak256` Fiat–Shamir transcript, 24-bit PoW verifier, distinct sorted
///         query sampler, and linear-pass pruned binary Merkle multi-proof verifier.
/// @dev Matches `crates/magnetar-fast/src/keccak_pcs.rs` (`KeccakTranscript` and `verify_keccak_pruned`)
///      byte-for-byte.
library KeccakTranscriptMerkleLib {
    struct Transcript {
        bytes32 state;
        uint64 counter;
    }

    /// @notice Initialize transcript with `"magnetar-evm-keccak-v2:" || domain`.
    function init(bytes memory domain) internal pure returns (Transcript memory t) {
        t.state = keccak256(abi.encodePacked("magnetar-evm-keccak-v2:", domain));
        t.counter = 0;
    }

    /// @notice Absorb one 32-byte word: `state = keccak256(state || bytes32(1) || word)`, `counter = 0`.
    function absorbWord(Transcript memory t, bytes32 word) internal pure {
        bytes32 st = t.state;
        assembly ("memory-safe") {
            let mem := mload(0x40)
            mstore(mem, st)
            mstore(add(mem, 0x20), 1)
            mstore(add(mem, 0x40), word)
            st := keccak256(mem, 0x60)
        }
        t.state = st;
        t.counter = 0;
    }

    /// @notice Absorb a `uint256` `GF(2^256)` element (`bytes32(elem)`).
    function absorbGf256(Transcript memory t, uint256 elem) internal pure {
        absorbWord(t, bytes32(elem));
    }

    /// @notice Absorb a contiguous slice of `count` 32-byte words directly from calldata at `calldataPtr`:
    ///         `digest = keccak256(bytes32(count) || words[0..count])`, `absorbWord(digest)`.
    function absorbCalldataWords(
        Transcript memory t,
        uint256 calldataPtr,
        uint256 count
    ) internal pure {
        bytes32 digest;
        assembly ("memory-safe") {
            let mem := mload(0x40)
            mstore(mem, count)
            let byteLen := shl(5, count)
            calldatacopy(add(mem, 0x20), calldataPtr, byteLen)
            digest := keccak256(mem, add(0x20, byteLen))
        }
        absorbWord(t, digest);
    }

    /// @notice Squeeze one 32-byte word: `keccak256(state || bytes32(2) || bytes32(counter++))`.
    function squeezeBytes32(Transcript memory t) internal pure returns (bytes32 out) {
        bytes32 st = t.state;
        uint256 ctr = uint256(t.counter);
        t.counter = uint64(ctr + 1);
        assembly ("memory-safe") {
            let mem := mload(0x40)
            mstore(mem, st)
            mstore(add(mem, 0x20), 2)
            mstore(add(mem, 0x40), ctr)
            out := keccak256(mem, 0x60)
        }
    }

    /// @notice Squeeze one `GF(2^256)` challenge as a canonical `uint256` (`(hi << 128) | lo`).
    function challengeGf256(Transcript memory t) internal pure returns (uint256) {
        return uint256(squeezeBytes32(t));
    }

    /// @notice Squeeze `count` `GF(2^256)` challenges.
    function challengeGf256Vec(
        Transcript memory t,
        uint256 count
    ) internal pure returns (uint256[] memory out) {
        out = new uint256[](count);
        for (uint256 i = 0; i < count; ++i) {
            out[i] = uint256(squeezeBytes32(t));
        }
    }

    /// @notice Verify `bits`-bit leading-zero `keccak256` PoW on `(state || 3 || bits || nonce)`
    ///         and absorb `bytes32(uint256(nonce))`.
    function verifyPow(Transcript memory t, uint32 bits, uint64 nonce) internal pure returns (bool) {
        if (bits > 32) return false;
        if (bits > 0) {
            bytes32 st = t.state;
            uint256 digest;
            uint256 b = uint256(bits);
            uint256 n = uint256(nonce);
            assembly ("memory-safe") {
                let mem := mload(0x40)
                mstore(mem, st)
                mstore(add(mem, 0x20), 3)
                mstore(add(mem, 0x40), b)
                mstore(add(mem, 0x60), n)
                digest := keccak256(mem, 0x80)
            }
            if ((digest >> (256 - uint256(bits))) != 0) {
                return false;
            }
        }
        absorbWord(t, bytes32(uint256(nonce)));
        return true;
    }

    /// @notice Squeeze `count` distinct strictly-ascending query indices in `0..(1 << logBound)`
    ///         by unpacking 4 big-endian `u64` words per squeezed `bytes32`.
    function challengeDistinctSortedQueries(
        Transcript memory t,
        uint256 logBound,
        uint256 count
    ) internal pure returns (uint256[] memory sorted) {
        uint256 bound = uint256(1) << logBound;
        uint256 target = count < bound ? count : bound;
        sorted = new uint256[](target);
        if (target == bound) {
            for (uint256 i = 0; i < bound; ++i) {
                sorted[i] = i;
            }
            return sorted;
        }
        uint256 mask = bound - 1;
        uint256 len = 0;
        while (len < target) {
            uint256 blk = uint256(squeezeBytes32(t));
            for (uint256 w = 0; w < 4 && len < target; ++w) {
                uint256 raw64 = (blk >> (192 - w * 64)) & 0xffffffffffffffff;
                uint256 q = raw64 & mask;
                // Binary/linear insertion into `sorted[0..len]` (`target <= 64`)
                bool dup = false;
                uint256 pos = len;
                for (uint256 i = 0; i < len; ++i) {
                    if (sorted[i] == q) {
                        dup = true;
                        break;
                    }
                    if (sorted[i] > q) {
                        pos = i;
                        break;
                    }
                }
                if (!dup) {
                    for (uint256 j = len; j > pos; --j) {
                        sorted[j] = sorted[j - 1];
                    }
                    sorted[pos] = q;
                    len += 1;
                }
            }
        }
    }

    /// @notice Deduplicate parent coset indices `q >> 3` from strictly sorted `childQueries`.
    function dedupParentQueries(
        uint256[] memory childQueries
    ) internal pure returns (uint256[] memory parents) {
        uint256 n = childQueries.length;
        uint256 cnt = 0;
        uint256 prev = type(uint256).max;
        for (uint256 i = 0; i < n; ++i) {
            uint256 p = childQueries[i] >> 3;
            if (p != prev) {
                cnt += 1;
                prev = p;
            }
        }
        parents = new uint256[](cnt);
        uint256 dst = 0;
        prev = type(uint256).max;
        for (uint256 i = 0; i < n; ++i) {
            uint256 p = childQueries[i] >> 3;
            if (p != prev) {
                parents[dst] = p;
                dst += 1;
                prev = p;
            }
        }
    }

    /// @notice Verify a deduplicated bottom-up pruned binary Merkle multi-proof directly from calldata!
    /// @param root Expected 32-byte Merkle root.
    /// @param logLeaves Tree height (`numLeaves = 1 << logLeaves`).
    /// @param sortedQueries Strictly ascending leaf indices in `0..numLeaves`.
    /// @param leafHashes Pre-hashed 32-byte leaf digests corresponding 1-to-1 with `sortedQueries`.
    /// @param siblingsCalldataPtr Calldata byte offset of the `sibCount` 32-byte sibling words.
    /// @param sibCount Exact number of sibling hashes stored at `siblingsCalldataPtr`.
    function verifyPrunedMultiProofCalldata(
        bytes32 root,
        uint256 logLeaves,
        uint256[] memory sortedQueries,
        bytes32[] memory leafHashes,
        uint256 siblingsCalldataPtr,
        uint256 sibCount
    ) internal pure returns (bool) {
        uint256 qLen = sortedQueries.length;
        if (logLeaves >= 31 || qLen == 0 || qLen != leafHashes.length) {
            return false;
        }
        uint256 numLeaves = uint256(1) << logLeaves;
        if (sortedQueries[qLen - 1] >= numLeaves) {
            return false;
        }
        for (uint256 i = 1; i < qLen; ++i) {
            if (sortedQueries[i - 1] >= sortedQueries[i]) {
                return false;
            }
        }
        if (logLeaves == 0) {
            return sibCount == 0 && leafHashes[0] == root;
        }

        uint256[] memory curIdx = new uint256[](qLen);
        bytes32[] memory curHash = new bytes32[](qLen);
        for (uint256 i = 0; i < qLen; ++i) {
            curIdx[i] = numLeaves + sortedQueries[i];
            curHash[i] = leafHashes[i];
        }
        uint256 curLen = qLen;
        uint256 sibCursor = 0;

        for (uint256 level = 0; level < logLeaves; ++level) {
            uint256 nextLen = 0;
            uint256 i = 0;
            while (i < curLen) {
                uint256 idx = curIdx[i];
                uint256 sib = idx ^ 1;
                bytes32 parentH;
                if (i + 1 < curLen && curIdx[i + 1] == sib) {
                    bytes32 leftH = curHash[i];
                    bytes32 rightH = curHash[i + 1];
                    assembly ("memory-safe") {
                        mstore(0x00, leftH)
                        mstore(0x20, rightH)
                        parentH := keccak256(0x00, 0x40)
                    }
                    i += 2;
                } else {
                    if (sibCursor >= sibCount) {
                        return false;
                    }
                    bytes32 sh;
                    uint256 off = siblingsCalldataPtr + (sibCursor << 5);
                    assembly ("memory-safe") {
                        sh := calldataload(off)
                    }
                    sibCursor += 1;
                    bytes32 ch = curHash[i];
                    if ((idx & 1) == 0) {
                        assembly ("memory-safe") {
                            mstore(0x00, ch)
                            mstore(0x20, sh)
                            parentH := keccak256(0x00, 0x40)
                        }
                    } else {
                        assembly ("memory-safe") {
                            mstore(0x00, sh)
                            mstore(0x20, ch)
                            parentH := keccak256(0x00, 0x40)
                        }
                    }
                    i += 1;
                }
                curIdx[nextLen] = idx >> 1;
                curHash[nextLen] = parentH;
                nextLen += 1;
            }
            curLen = nextLen;
        }

        return sibCursor == sibCount && curLen == 1 && curHash[0] == root;
    }
}
