//! Parallel hardware-accelerated SHA-256 Merkle tree with optimal pruned batched multi-proofs.
//!
//! Uses ARMv8 Crypto Extension `vsha256*` intrinsics directly on aarch64 (verified
//! bit-identical to FIPS 180-4 `sha2::Sha256`), with `sha2::Sha256` fallback on
//! other platforms.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub type Hash = [u8; 32];

const SHA256_IV: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

#[cfg(target_arch = "aarch64")]
const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sha2,neon")]
#[inline]
unsafe fn sha256_compress_block_hw(
    mut abcd: core::arch::aarch64::uint32x4_t,
    mut efgh: core::arch::aarch64::uint32x4_t,
    block_ptr: *const u8,
) -> (
    core::arch::aarch64::uint32x4_t,
    core::arch::aarch64::uint32x4_t,
) {
    use core::arch::aarch64::*;
    let abcd_orig = abcd;
    let efgh_orig = efgh;

    let mut s0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block_ptr)));
    let mut s1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block_ptr.add(16))));
    let mut s2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block_ptr.add(32))));
    let mut s3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block_ptr.add(48))));

    let k_ptr = SHA256_K.as_ptr();
    macro_rules! round4 {
        ($s:expr, $k_off:expr) => {{
            let tmp = vaddq_u32($s, vld1q_u32(k_ptr.add($k_off)));
            let prev = abcd;
            abcd = vsha256hq_u32(prev, efgh, tmp);
            efgh = vsha256h2q_u32(efgh, prev, tmp);
        }};
    }

    round4!(s0, 0);
    round4!(s1, 4);
    round4!(s2, 8);
    round4!(s3, 12);

    let mut t = 16;
    while t < 64 {
        s0 = vsha256su1q_u32(vsha256su0q_u32(s0, s1), s2, s3);
        round4!(s0, t);
        s1 = vsha256su1q_u32(vsha256su0q_u32(s1, s2), s3, s0);
        round4!(s1, t + 4);
        s2 = vsha256su1q_u32(vsha256su0q_u32(s2, s3), s0, s1);
        round4!(s2, t + 8);
        s3 = vsha256su1q_u32(vsha256su0q_u32(s3, s0), s1, s2);
        round4!(s3, t + 12);
        t += 16;
    }

    (vaddq_u32(abcd, abcd_orig), vaddq_u32(efgh, efgh_orig))
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sha2,neon")]
unsafe fn sha256_prefix_hw(prefix_byte: u8, data: &[u8]) -> Hash {
    use core::arch::aarch64::*;
    let mut abcd = vld1q_u32(SHA256_IV.as_ptr());
    let mut efgh = vld1q_u32(SHA256_IV.as_ptr().add(4));

    let total_len = 1 + data.len();
    let bit_len = (total_len as u64) * 8;

    // First block starts with `prefix_byte` followed by up to 63 bytes of `data`.
    let mut blk = [0u8; 64];
    blk[0] = prefix_byte;
    if data.len() < 63 {
        blk[1..1 + data.len()].copy_from_slice(data);
        blk[1 + data.len()] = 0x80;
        if 1 + data.len() + 1 <= 56 {
            blk[56..64].copy_from_slice(&bit_len.to_be_bytes());
            (abcd, efgh) = sha256_compress_block_hw(abcd, efgh, blk.as_ptr());
        } else {
            (abcd, efgh) = sha256_compress_block_hw(abcd, efgh, blk.as_ptr());
            let mut blk2 = [0u8; 64];
            blk2[56..64].copy_from_slice(&bit_len.to_be_bytes());
            (abcd, efgh) = sha256_compress_block_hw(abcd, efgh, blk2.as_ptr());
        }
    } else {
        blk[1..64].copy_from_slice(&data[..63]);
        (abcd, efgh) = sha256_compress_block_hw(abcd, efgh, blk.as_ptr());
        let mut pos = 63;
        while pos + 64 <= data.len() {
            (abcd, efgh) = sha256_compress_block_hw(abcd, efgh, data.as_ptr().add(pos));
            pos += 64;
        }
        let rem = data.len() - pos;
        let mut tail = [0u8; 64];
        tail[..rem].copy_from_slice(&data[pos..]);
        tail[rem] = 0x80;
        if rem + 1 <= 56 {
            tail[56..64].copy_from_slice(&bit_len.to_be_bytes());
            (abcd, efgh) = sha256_compress_block_hw(abcd, efgh, tail.as_ptr());
        } else {
            (abcd, efgh) = sha256_compress_block_hw(abcd, efgh, tail.as_ptr());
            let mut tail2 = [0u8; 64];
            tail2[56..64].copy_from_slice(&bit_len.to_be_bytes());
            (abcd, efgh) = sha256_compress_block_hw(abcd, efgh, tail2.as_ptr());
        }
    }

    let mut out = [0u8; 32];
    vst1q_u8(out.as_mut_ptr(), vrev32q_u8(vreinterpretq_u8_u32(abcd)));
    vst1q_u8(
        out.as_mut_ptr().add(16),
        vrev32q_u8(vreinterpretq_u8_u32(efgh)),
    );
    out
}

/// Fast ARMv8 hardware SHA-256 of 65-byte internal node `[0x01] || left[32] || right[32]`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sha2,neon")]
#[inline]
unsafe fn hash_node_hw(left: &Hash, right: &Hash) -> Hash {
    use core::arch::aarch64::*;
    let mut abcd = vld1q_u32(SHA256_IV.as_ptr());
    let mut efgh = vld1q_u32(SHA256_IV.as_ptr().add(4));

    let mut blk1 = [0u8; 64];
    blk1[0] = 0x01;
    blk1[1..33].copy_from_slice(left);
    blk1[33..64].copy_from_slice(&right[..31]);
    (abcd, efgh) = sha256_compress_block_hw(abcd, efgh, blk1.as_ptr());

    let mut blk2 = [0u8; 64];
    blk2[0] = right[31];
    blk2[1] = 0x80;
    // 65 bytes = 520 bits = 0x208
    blk2[62] = 0x02;
    blk2[63] = 0x08;
    (abcd, efgh) = sha256_compress_block_hw(abcd, efgh, blk2.as_ptr());

    let mut out = [0u8; 32];
    vst1q_u8(out.as_mut_ptr(), vrev32q_u8(vreinterpretq_u8_u32(abcd)));
    vst1q_u8(
        out.as_mut_ptr().add(16),
        vrev32q_u8(vreinterpretq_u8_u32(efgh)),
    );
    out
}

/// Hash a slice of internal node pairs using hardware SHA-256.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sha2,neon")]
unsafe fn hash_nodes_slice_hw(parents: &mut [Hash], children: &[Hash]) {
    for (p, pair) in parents.iter_mut().zip(children.chunks_exact(2)) {
        *p = hash_node_hw(&pair[0], &pair[1]);
    }
}

/// Hash a batch of equal-length leaf rows using hardware SHA-256.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sha2,neon")]
unsafe fn hash_leaves_batch_hw(rows: &[u8], row_bytes: usize, out: &mut [Hash]) {
    for (h, row) in out.iter_mut().zip(rows.chunks_exact(row_bytes)) {
        *h = sha256_prefix_hw(0x00, row);
    }
}

#[inline]
pub fn hash_leaf_bytes(data: &[u8]) -> Hash {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("sha2") {
            return unsafe { sha256_prefix_hw(0x00, data) };
        }
    }
    let mut h = Sha256::new();
    h.update([0x00]);
    h.update(data);
    h.finalize().into()
}

/// Hash `out.len()` consecutive rows of `row_bytes` bytes each with `0x00` domain prefix.
#[inline]
pub fn hash_leaf_batch(rows_bytes: &[u8], row_bytes: usize, out: &mut [Hash]) {
    debug_assert_eq!(rows_bytes.len(), row_bytes * out.len());
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("sha2") {
            unsafe { hash_leaves_batch_hw(rows_bytes, row_bytes, out) };
            return;
        }
    }
    for (h, row) in out.iter_mut().zip(rows_bytes.chunks_exact(row_bytes)) {
        let mut hasher = Sha256::new();
        hasher.update([0x00]);
        hasher.update(row);
        *h = hasher.finalize().into();
    }
}

#[inline]
pub fn hash_node(left: &Hash, right: &Hash) -> Hash {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("sha2") {
            return unsafe { hash_node_hw(left, right) };
        }
    }
    let mut h = Sha256::new();
    h.update([0x01]);
    h.update(left);
    h.update(right);
    h.finalize().into()
}

fn hash_nodes_slice(parents: &mut [Hash], children: &[Hash]) {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("sha2") {
            unsafe { hash_nodes_slice_hw(parents, children) };
            return;
        }
    }
    for (p, pair) in parents.iter_mut().zip(children.chunks_exact(2)) {
        *p = hash_node(&pair[0], &pair[1]);
    }
}

/// Complete binary Merkle tree over `num_leaves` (power of two) digests.
pub struct MerkleTree {
    pub num_leaves: usize,
    pub log_leaves: usize,
    nodes: Vec<Hash>,
}

/// Optimal pruned batched Merkle proof: minimal sibling hashes in bottom-up, left-to-right order.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrunedMerkleProof {
    pub siblings: Vec<Hash>,
}

impl MerkleTree {
    pub fn from_leaves(leaves: Vec<Hash>) -> Self {
        let num_leaves = leaves.len();
        assert!(num_leaves.is_power_of_two());
        let log_leaves = num_leaves.trailing_zeros() as usize;
        let mut nodes = vec![[0u8; 32]; 2 * num_leaves];
        nodes[num_leaves..2 * num_leaves].copy_from_slice(&leaves);
        drop(leaves);
        Self::build_internal_nodes(&mut nodes, num_leaves);
        Self {
            num_leaves,
            log_leaves,
            nodes,
        }
    }

    pub fn build_with<F>(num_leaves: usize, fill_leaf_chunk: F) -> Self
    where
        F: Fn(usize, &mut [Hash]) + Sync + Send,
    {
        assert!(num_leaves.is_power_of_two());
        let log_leaves = num_leaves.trailing_zeros() as usize;
        let mut nodes = vec![[0u8; 32]; 2 * num_leaves];
        let chunk_size = 256.min(num_leaves);
        nodes[num_leaves..2 * num_leaves]
            .par_chunks_mut(chunk_size)
            .enumerate()
            .for_each(|(chunk_idx, out)| {
                fill_leaf_chunk(chunk_idx * chunk_size, out);
            });
        Self::build_internal_nodes(&mut nodes, num_leaves);
        Self {
            num_leaves,
            log_leaves,
            nodes,
        }
    }

    fn build_internal_nodes(nodes: &mut [Hash], num_leaves: usize) {
        let mut level_size = num_leaves >> 1;
        while level_size >= 1 {
            let (parents_prefix, children_part) = nodes.split_at_mut(level_size * 2);
            let parents = &mut parents_prefix[level_size..level_size * 2];
            let children = &children_part[..level_size * 2];
            if level_size >= 2048 {
                parents
                    .par_chunks_mut(1024)
                    .zip(children.par_chunks(2048))
                    .for_each(|(p_chunk, c_chunk)| {
                        hash_nodes_slice(p_chunk, c_chunk);
                    });
            } else {
                hash_nodes_slice(parents, children);
            }
            level_size >>= 1;
        }
    }

    #[inline]
    pub fn root(&self) -> Hash {
        self.nodes[1]
    }

    pub fn prove(&self, queries: &[usize]) -> PrunedMerkleProof {
        if queries.is_empty() || self.num_leaves == 1 {
            return PrunedMerkleProof {
                siblings: Vec::new(),
            };
        }
        debug_assert!(queries.windows(2).all(|w| w[0] < w[1]));
        debug_assert!(*queries.last().unwrap() < self.num_leaves);

        let mut siblings = Vec::new();
        let mut current: Vec<usize> = queries.iter().map(|&q| q + self.num_leaves).collect();
        let mut next = Vec::with_capacity(current.len());

        for _level in 0..self.log_leaves {
            next.clear();
            let mut i = 0;
            while i < current.len() {
                let idx = current[i];
                let sibling = idx ^ 1;
                if i + 1 < current.len() && current[i + 1] == sibling {
                    i += 2;
                } else {
                    siblings.push(self.nodes[sibling]);
                    i += 1;
                }
                next.push(idx >> 1);
            }
            std::mem::swap(&mut current, &mut next);
        }

        PrunedMerkleProof { siblings }
    }
}

pub fn verify_pruned(
    root: &Hash,
    log_leaves: usize,
    queries: &[usize],
    leaf_hashes: &[Hash],
    proof: &PrunedMerkleProof,
) -> bool {
    if log_leaves >= usize::BITS as usize {
        return false;
    }
    if queries.len() != leaf_hashes.len() || queries.is_empty() {
        return false;
    }
    let num_leaves = 1usize << log_leaves;
    if queries.windows(2).any(|w| w[0] >= w[1]) || *queries.last().unwrap() >= num_leaves {
        return false;
    }
    if log_leaves == 0 {
        return proof.siblings.is_empty() && &leaf_hashes[0] == root;
    }

    let mut current: Vec<(usize, Hash)> = queries
        .iter()
        .zip(leaf_hashes.iter())
        .map(|(&q, &h)| (q + num_leaves, h))
        .collect();
    let mut next = Vec::with_capacity(current.len());
    let mut sib_cursor = 0usize;

    for _level in 0..log_leaves {
        next.clear();
        let mut i = 0;
        while i < current.len() {
            let (idx, h) = current[i];
            let sibling = idx ^ 1;
            let parent_hash = if i + 1 < current.len() && current[i + 1].0 == sibling {
                let h_right = current[i + 1].1;
                i += 2;
                hash_node(&h, &h_right)
            } else {
                if sib_cursor >= proof.siblings.len() {
                    return false;
                }
                let sib_h = proof.siblings[sib_cursor];
                sib_cursor += 1;
                i += 1;
                if idx & 1 == 0 {
                    hash_node(&h, &sib_h)
                } else {
                    hash_node(&sib_h, &h)
                }
            };
            next.push((idx >> 1, parent_hash));
        }
        std::mem::swap(&mut current, &mut next);
    }

    sib_cursor == proof.siblings.len() && current.len() == 1 && &current[0].1 == root
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hw_sha256_matches_reference_sha2_for_all_lengths() {
        for len in [0usize, 1, 54, 55, 56, 62, 63, 64, 65, 118, 119, 120, 127, 128, 256, 512, 1024] {
            let data: Vec<u8> = (0..len).map(|i| (i * 37 + 13) as u8).collect();
            let mut h = Sha256::new();
            h.update([0x00]);
            h.update(&data);
            let expected: Hash = h.finalize().into();
            assert_eq!(hash_leaf_bytes(&data), expected, "leaf len={len}");
        }
        let left = hash_leaf_bytes(b"left-node");
        let right = hash_leaf_bytes(b"right-node");
        let mut h = Sha256::new();
        h.update([0x01]);
        h.update(left);
        h.update(right);
        let expected_node: Hash = h.finalize().into();
        assert_eq!(hash_node(&left, &right), expected_node);
    }

    #[test]
    fn pruned_merkle_proof_round_trip_and_tamper() {
        let n = 1024usize;
        let tree = MerkleTree::build_with(n, |start, out| {
            for (i, slot) in out.iter_mut().enumerate() {
                *slot = hash_leaf_bytes(&(start + i).to_le_bytes());
            }
        });
        let queries: Vec<usize> = vec![0, 1, 2, 7, 15, 511, 512, 1023];
        let leaf_hashes: Vec<Hash> = queries
            .iter()
            .map(|&q| hash_leaf_bytes(&q.to_le_bytes()))
            .collect();
        let proof = tree.prove(&queries);
        assert!(verify_pruned(
            &tree.root(),
            10,
            &queries,
            &leaf_hashes,
            &proof
        ));

        let mut bad_leaves = leaf_hashes.clone();
        bad_leaves[3][0] ^= 1;
        assert!(!verify_pruned(
            &tree.root(),
            10,
            &queries,
            &bad_leaves,
            &proof
        ));

        let mut bad_proof = proof.clone();
        bad_proof.siblings[0][0] ^= 1;
        assert!(!verify_pruned(
            &tree.root(),
            10,
            &queries,
            &leaf_hashes,
            &bad_proof
        ));
    }
}
