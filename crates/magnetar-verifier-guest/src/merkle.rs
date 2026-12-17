//! `#![no_std]` SHA-256 domain-separated Merkle multiproof verifier.

use alloc::vec;
use alloc::vec::Vec;
use core::mem::swap;

use crate::GuestSha256;

pub type Hash = [u8; 32];

/// Domain-separated IV (`SHA-256("magnetar-merkle-leaf-iv-v1")`) for zero-copy Merkle leaves.
pub(crate) const SHA256_LEAF_IV: [u32; 8] = [
    0x013a2ddb, 0xe92e5782, 0xfb28bdff, 0x7dd51a4c, 0xf2d0ad43, 0xb55239e1, 0x769ac94b,
    0xe2cb2ad2,
];

/// Domain-separated IV (`SHA-256("magnetar-merkle-node-iv-v1")`) for single-compression
/// Davies-Meyer internal Merkle nodes.
pub(crate) const SHA256_NODE_IV: [u32; 8] = [
    0x51dc7b2e, 0xf73ca7c8, 0x8f2dfc6b, 0x779e18a1, 0x2f5cc2db, 0xc23004d6, 0x5fd3e4ef,
    0xcd30a411,
];

#[inline(never)]
pub(crate) fn sha256_state_to_hash_into(state: &[u32; 8], out: &mut Hash) {
    #[cfg(target_endian = "little")]
    if ((state.as_ptr() as usize) & 7) == 0 && ((out.as_ptr() as usize) & 7) == 0 {
        const M1: u64 = 0x00ff_00ff_00ff_00ff;
        const M2: u64 = 0x0000_ffff_0000_ffff;
        let src = state.as_ptr() as *const u64;
        let dst = out.as_mut_ptr() as *mut u64;
        unsafe {
            let x0 = *src;
            let t0 = ((x0 >> 8) & M1) | ((x0 & M1) << 8);
            *dst = ((t0 >> 16) & M2) | ((t0 & M2) << 16);
            let x1 = *src.add(1);
            let t1 = ((x1 >> 8) & M1) | ((x1 & M1) << 8);
            *dst.add(1) = ((t1 >> 16) & M2) | ((t1 & M2) << 16);
            let x2 = *src.add(2);
            let t2 = ((x2 >> 8) & M1) | ((x2 & M1) << 8);
            *dst.add(2) = ((t2 >> 16) & M2) | ((t2 & M2) << 16);
            let x3 = *src.add(3);
            let t3 = ((x3 >> 8) & M1) | ((x3 & M1) << 8);
            *dst.add(3) = ((t3 >> 16) & M2) | ((t3 & M2) << 16);
        }
        return;
    }
    let p = out.as_mut_ptr();
    let mut i = 0usize;
    while i < 8 {
        let w = state[i];
        unsafe {
            *p.add(i * 4) = (w >> 24) as u8;
            *p.add(i * 4 + 1) = (w >> 16) as u8;
            *p.add(i * 4 + 2) = (w >> 8) as u8;
            *p.add(i * 4 + 3) = w as u8;
        }
        i += 1;
    }
}

#[inline]
pub fn hash_leaf_bytes(data: &[u8]) -> Hash {
    let mut h = GuestSha256::new_with_iv(SHA256_LEAF_IV);
    h.update(data);
    h.finalize()
}

#[inline]
unsafe fn copy_hash_to_block(dst: *mut u8, src: &Hash) {
    if ((src.as_ptr() as usize) & 7) == 0 {
        let s = src.as_ptr() as *const u64;
        let d = dst as *mut u64;
        *d = *s;
        *d.add(1) = *s.add(1);
        *d.add(2) = *s.add(2);
        *d.add(3) = *s.add(3);
    } else {
        core::ptr::copy_nonoverlapping(src.as_ptr(), dst, 32);
    }
}

#[inline(never)]
pub(crate) fn hash_node_into(left: &Hash, right: &Hash, out: &mut Hash) {
    #[repr(C, align(8))]
    struct AlignedState([u32; 8]);
    #[repr(C, align(8))]
    struct AlignedBlock(core::mem::MaybeUninit<[u8; 64]>);

    let mut state = AlignedState(SHA256_NODE_IV);
    let mut blk = AlignedBlock(core::mem::MaybeUninit::uninit());
    unsafe {
        let p = blk.0.as_mut_ptr() as *mut u8;
        copy_hash_to_block(p, left);
        copy_hash_to_block(p.add(32), right);
        crate::sys_sha256_compress_aligned(&mut state.0, blk.0.assume_init_ref());
    }
    sha256_state_to_hash_into(&state.0, out);
}

#[inline(never)]
pub fn hash_node(left: &Hash, right: &Hash) -> Hash {
    let mut out = [0u8; 32];
    hash_node_into(left, right, &mut out);
    out
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GuestPrunedMerkleProof {
    pub siblings: Vec<Hash>,
}

#[inline(never)]
pub(crate) fn verify_pruned_owned(
    root: &Hash,
    log_leaves: usize,
    queries: &[usize],
    mut cur_hash: Vec<Hash>,
    proof: &GuestPrunedMerkleProof,
) -> bool {
    if log_leaves >= usize::BITS as usize {
        return false;
    }
    if queries.len() != cur_hash.len() || queries.is_empty() {
        return false;
    }
    let num_leaves = 1usize << log_leaves;
    if queries[queries.len() - 1] >= num_leaves {
        return false;
    }
    for i in 1..queries.len() {
        if queries[i - 1] >= queries[i] {
            return false;
        }
    }
    if log_leaves == 0 {
        return proof.siblings.is_empty() && &cur_hash[0] == root;
    }

    let n = queries.len();
    let mut cur_idx = Vec::with_capacity(n);
    for &q in queries {
        cur_idx.push(q + num_leaves);
    }
    let mut next_idx: Vec<usize> = vec![0usize; n];
    let mut next_hash: Vec<Hash> = vec![[0u8; 32]; n];
    let mut cur_len = n;
    let mut sib_cursor = 0usize;

    for _level in 0..log_leaves {
        let mut out_len = 0usize;
        let mut i = 0usize;
        while i < cur_len {
            let idx = cur_idx[i];
            let sibling = idx ^ 1;
            if i + 1 < cur_len && cur_idx[i + 1] == sibling {
                hash_node_into(&cur_hash[i], &cur_hash[i + 1], &mut next_hash[out_len]);
                i += 2;
            } else {
                if sib_cursor >= proof.siblings.len() {
                    return false;
                }
                let sib_h = &proof.siblings[sib_cursor];
                sib_cursor += 1;
                if idx & 1 == 0 {
                    hash_node_into(&cur_hash[i], sib_h, &mut next_hash[out_len]);
                } else {
                    hash_node_into(sib_h, &cur_hash[i], &mut next_hash[out_len]);
                }
                i += 1;
            }
            next_idx[out_len] = idx >> 1;
            out_len += 1;
        }
        cur_len = out_len;
        swap(&mut cur_idx, &mut next_idx);
        swap(&mut cur_hash, &mut next_hash);
    }

    sib_cursor == proof.siblings.len() && cur_len == 1 && &cur_hash[0] == root
}

pub fn verify_pruned(
    root: &Hash,
    log_leaves: usize,
    queries: &[usize],
    leaf_hashes: &[Hash],
    proof: &GuestPrunedMerkleProof,
) -> bool {
    verify_pruned_owned(root, log_leaves, queries, leaf_hashes.to_vec(), proof)
}
