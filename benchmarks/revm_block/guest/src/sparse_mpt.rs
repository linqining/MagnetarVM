//! `#![no_std]` Ethereum Yellow Paper Merkle Patricia Trie (MPT) & `reth-stateless`-compatible
//! Sparse State / Storage Trie engine.
//!
//! Implements:
//! - Canonical Hex-Prefix (Compact) nibble encoding/decoding (Yellow Paper Appendix C),
//! - Canonical RLP encoding/decoding of MPT `Leaf`, `Extension`, and 17-item `Branch` nodes
//!   (including `< 32`-byte inline child RLP vs `>= 32`-byte `keccak256` hash references),
//! - Authenticated `WitnessNodeStore` verifying `keccak256(node_rlp) == expected_hash` for every
//!   MPT node supplied in `ExecutionWitness.state_nodes` (backed by `SYS_KECCAK_PERMUTE`),
//! - `SparseMpt`: lazy witness hydration, cryptographic pre-state inclusion & non-inclusion
//!   verification against `parent_state_root` / `account.storage_root`, in-place `insert` /
//!   `remove` (including Yellow Paper branch-to-leaf/extension collapse when `SSTORE` zeros a
//!   storage slot!), and incremental `O(K log_16 N)` post-state `root_hash()` recomputation,
//! - `ordered_trie_root`: canonical Ethereum MPT root for `transactions_root`, `receipts_root`,
//!   and EIP-4895 `withdrawals_root` keyed by `rlp(index)`.

#![allow(dead_code)]

use alloc::{boxed::Box, vec, vec::Vec};
use revm::primitives::{keccak256, B256};

/// `keccak256([0x80])` — canonical Ethereum empty Merkle Patricia Trie root.
pub const EMPTY_ROOT_HASH: [u8; 32] = [
    0x56, 0xe8, 0x1f, 0x17, 0x1b, 0xcc, 0x55, 0xa6, 0xff, 0x83, 0x45, 0xe6, 0x92, 0xc0, 0xf8, 0x6e,
    0x5b, 0x48, 0xe0, 0x1b, 0x99, 0x6c, 0xad, 0xc0, 0x01, 0x62, 0x2f, 0xb5, 0xe3, 0x63, 0xb4, 0x21,
];

// ============================================================================
// Minimal Canonical Ethereum RLP Codec (Yellow Paper Appendix B)
// ============================================================================

#[inline]
pub fn trim_be_zeros(bytes: &[u8]) -> &[u8] {
    let first_nonzero = bytes.iter().position(|&b| b != 0).unwrap_or(bytes.len());
    &bytes[first_nonzero..]
}

#[inline]
pub fn rlp_encode_bytes_into(bytes: &[u8], out: &mut Vec<u8>) {
    if bytes.len() == 1 && bytes[0] < 0x80 {
        out.push(bytes[0]);
    } else if bytes.len() <= 55 {
        out.push(0x80 + bytes.len() as u8);
        out.extend_from_slice(bytes);
    } else {
        let len_be = bytes.len().to_be_bytes();
        let trimmed = trim_be_zeros(&len_be);
        out.push(0xb7 + trimmed.len() as u8);
        out.extend_from_slice(trimmed);
        out.extend_from_slice(bytes);
    }
}

#[inline]
pub fn rlp_encode_bytes(bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len() + 9);
    rlp_encode_bytes_into(bytes, &mut out);
    out
}

#[inline]
pub fn rlp_encode_uint_be_into(be_bytes: &[u8], out: &mut Vec<u8>) {
    rlp_encode_bytes_into(trim_be_zeros(be_bytes), out);
}

#[inline]
pub fn rlp_encode_u64_into(v: u64, out: &mut Vec<u8>) {
    rlp_encode_uint_be_into(&v.to_be_bytes(), out);
}

#[inline]
pub fn rlp_encode_u64(v: u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(9);
    rlp_encode_u64_into(v, &mut out);
    out
}

#[inline]
pub fn rlp_encode_u128_into(v: u128, out: &mut Vec<u8>) {
    rlp_encode_uint_be_into(&v.to_be_bytes(), out);
}

#[inline]
pub fn rlp_encode_list_payload_into(payload: &[u8], out: &mut Vec<u8>) {
    if payload.len() <= 55 {
        out.push(0xc0 + payload.len() as u8);
        out.extend_from_slice(payload);
    } else {
        let len_be = payload.len().to_be_bytes();
        let trimmed = trim_be_zeros(&len_be);
        out.push(0xf7 + trimmed.len() as u8);
        out.extend_from_slice(trimmed);
        out.extend_from_slice(payload);
    }
}

#[inline]
pub fn rlp_encode_list_payload(payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(payload.len() + 9);
    rlp_encode_list_payload_into(payload, &mut out);
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RlpItem<'a> {
    pub is_list: bool,
    pub payload: &'a [u8],
    pub raw: &'a [u8],
}

/// Decode one canonical RLP item from the front of `input`, advancing `*input` past it.
/// Enforces canonical non-leading-zero lengths and single-byte canonicality.
pub fn rlp_decode_item<'a>(input: &mut &'a [u8]) -> Result<RlpItem<'a>, &'static str> {
    let buf = *input;
    if buf.is_empty() {
        return Err("unexpected EOF in RLP");
    }
    let b0 = buf[0];
    if b0 < 0x80 {
        *input = &buf[1..];
        Ok(RlpItem {
            is_list: false,
            payload: &buf[..1],
            raw: &buf[..1],
        })
    } else if b0 <= 0xb7 {
        let len = (b0 - 0x80) as usize;
        if buf.len() < 1 + len {
            return Err("truncated short RLP string");
        }
        if len == 1 && buf[1] < 0x80 {
            return Err("non-canonical 1-byte RLP string");
        }
        let raw = &buf[..1 + len];
        let payload = &buf[1..1 + len];
        *input = &buf[1 + len..];
        Ok(RlpItem {
            is_list: false,
            payload,
            raw,
        })
    } else if b0 <= 0xbf {
        let len_of_len = (b0 - 0xb7) as usize;
        if buf.len() < 1 + len_of_len || buf[1] == 0 {
            return Err("invalid long RLP string length prefix");
        }
        let mut len = 0usize;
        for &lb in &buf[1..1 + len_of_len] {
            len = len.checked_shl(8).ok_or("RLP length overflow")? | (lb as usize);
        }
        if len <= 55 || buf.len() < 1 + len_of_len + len {
            return Err("non-canonical or truncated long RLP string");
        }
        let total = 1 + len_of_len + len;
        let raw = &buf[..total];
        let payload = &buf[1 + len_of_len..total];
        *input = &buf[total..];
        Ok(RlpItem {
            is_list: false,
            payload,
            raw,
        })
    } else if b0 <= 0xf7 {
        let len = (b0 - 0xc0) as usize;
        if buf.len() < 1 + len {
            return Err("truncated short RLP list");
        }
        let raw = &buf[..1 + len];
        let payload = &buf[1..1 + len];
        *input = &buf[1 + len..];
        Ok(RlpItem {
            is_list: true,
            payload,
            raw,
        })
    } else {
        let len_of_len = (b0 - 0xf7) as usize;
        if buf.len() < 1 + len_of_len || buf[1] == 0 {
            return Err("invalid long RLP list length prefix");
        }
        let mut len = 0usize;
        for &lb in &buf[1..1 + len_of_len] {
            len = len.checked_shl(8).ok_or("RLP list length overflow")? | (lb as usize);
        }
        if len <= 55 || buf.len() < 1 + len_of_len + len {
            return Err("non-canonical or truncated long RLP list");
        }
        let total = 1 + len_of_len + len;
        let raw = &buf[..total];
        let payload = &buf[1 + len_of_len..total];
        *input = &buf[total..];
        Ok(RlpItem {
            is_list: true,
            payload,
            raw,
        })
    }
}

pub fn rlp_decode_bytes<'a>(input: &mut &'a [u8]) -> Result<&'a [u8], &'static str> {
    let item = rlp_decode_item(input)?;
    if item.is_list {
        return Err("expected RLP byte string, found list");
    }
    Ok(item.payload)
}

pub fn rlp_decode_exact_list(mut buf: &[u8]) -> Result<&[u8], &'static str> {
    let item = rlp_decode_item(&mut buf)?;
    if !item.is_list || !buf.is_empty() {
        return Err("expected single canonical RLP list");
    }
    Ok(item.payload)
}

pub fn rlp_decode_u64(input: &mut &[u8]) -> Result<u64, &'static str> {
    let b = rlp_decode_bytes(input)?;
    if b.len() > 8 || (!b.is_empty() && b[0] == 0) {
        return Err("non-canonical RLP u64");
    }
    let mut out = 0u64;
    for &byte in b {
        out = (out << 8) | (byte as u64);
    }
    Ok(out)
}

pub fn rlp_decode_u128(input: &mut &[u8]) -> Result<u128, &'static str> {
    let b = rlp_decode_bytes(input)?;
    if b.len() > 16 || (!b.is_empty() && b[0] == 0) {
        return Err("non-canonical RLP u128");
    }
    let mut out = 0u128;
    for &byte in b {
        out = (out << 8) | (byte as u128);
    }
    Ok(out)
}

pub fn rlp_decode_u256_be(input: &mut &[u8]) -> Result<[u8; 32], &'static str> {
    let b = rlp_decode_bytes(input)?;
    if b.len() > 32 || (!b.is_empty() && b[0] == 0) {
        return Err("non-canonical RLP U256");
    }
    let mut out = [0u8; 32];
    out[32 - b.len()..].copy_from_slice(b);
    Ok(out)
}

pub fn rlp_decode_fixed<const N: usize>(input: &mut &[u8]) -> Result<[u8; N], &'static str> {
    let b = rlp_decode_bytes(input)?;
    if b.len() != N {
        return Err("unexpected fixed RLP byte length");
    }
    let mut out = [0u8; N];
    out.copy_from_slice(b);
    Ok(out)
}

// ============================================================================
// Nibbles & Yellow Paper Appendix C Hex-Prefix (Compact) Encoding
// ============================================================================

#[inline]
pub fn bytes_to_nibbles(bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(b >> 4);
        out.push(b & 0x0f);
    }
    out
}

pub fn hp_encode(nibbles: &[u8], is_leaf: bool) -> Vec<u8> {
    let flag: u8 = if is_leaf { 2 } else { 0 };
    let odd = nibbles.len() & 1;
    let mut out = Vec::with_capacity(nibbles.len() / 2 + 1);
    if odd == 1 {
        out.push(((flag | 1) << 4) | (nibbles[0] & 0x0f));
        let mut i = 1;
        while i < nibbles.len() {
            out.push((nibbles[i] << 4) | (nibbles[i + 1] & 0x0f));
            i += 2;
        }
    } else {
        out.push(flag << 4);
        let mut i = 0;
        while i < nibbles.len() {
            out.push((nibbles[i] << 4) | (nibbles[i + 1] & 0x0f));
            i += 2;
        }
    }
    out
}

pub fn hp_decode(compact: &[u8]) -> Result<(Vec<u8>, bool), &'static str> {
    if compact.is_empty() {
        return Err("empty hex-prefix key");
    }
    let flag = compact[0] >> 4;
    if flag > 3 {
        return Err("invalid hex-prefix flag nibble");
    }
    let is_leaf = (flag & 2) != 0;
    let is_odd = (flag & 1) != 0;
    if !is_odd && (compact[0] & 0x0f) != 0 {
        return Err("non-zero padding nibble in even hex-prefix");
    }
    let mut nibbles = Vec::with_capacity(compact.len() * 2);
    if is_odd {
        nibbles.push(compact[0] & 0x0f);
    }
    for &b in &compact[1..] {
        nibbles.push(b >> 4);
        nibbles.push(b & 0x0f);
    }
    Ok((nibbles, is_leaf))
}

#[inline]
fn common_prefix_len(a: &[u8], b: &[u8]) -> usize {
    let lim = a.len().min(b.len());
    let mut i = 0;
    while i < lim && a[i] == b[i] {
        i += 1;
    }
    i
}

// ============================================================================
// Ethereum State Trie Account (`TrieAccount`) RLP Codec
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrieAccount {
    pub nonce: u64,
    pub balance_be: [u8; 32],
    pub storage_root: [u8; 32],
    pub code_hash: [u8; 32],
}

impl TrieAccount {
    pub fn rlp_encode(&self) -> Vec<u8> {
        let mut payload = Vec::with_capacity(112);
        rlp_encode_u64_into(self.nonce, &mut payload);
        rlp_encode_uint_be_into(&self.balance_be, &mut payload);
        rlp_encode_bytes_into(&self.storage_root, &mut payload);
        rlp_encode_bytes_into(&self.code_hash, &mut payload);
        rlp_encode_list_payload(&payload)
    }

    pub fn rlp_decode(bytes: &[u8]) -> Result<Self, &'static str> {
        let mut payload = rlp_decode_exact_list(bytes)?;
        let nonce = rlp_decode_u64(&mut payload)?;
        let balance_be = rlp_decode_u256_be(&mut payload)?;
        let storage_root = rlp_decode_fixed::<32>(&mut payload)?;
        let code_hash = rlp_decode_fixed::<32>(&mut payload)?;
        if !payload.is_empty() {
            return Err("TrieAccount trailing RLP fields");
        }
        Ok(Self {
            nonce,
            balance_be,
            storage_root,
            code_hash,
        })
    }
}

// ============================================================================
// Authenticated Witness Node Store (`reth-stateless` `ExecutionWitness.state`)
// ============================================================================

/// Cryptographically authenticated MPT node table built by hashing every RLP node in
/// `ExecutionWitness.state_nodes` via `keccak256` (`SYS_KECCAK_PERMUTE`) and sorting by hash.
pub struct WitnessNodeStore<'a> {
    entries: Vec<([u8; 32], &'a [u8])>,
}

impl<'a> WitnessNodeStore<'a> {
    pub fn from_rlp_nodes(nodes: &'a [Vec<u8>]) -> Self {
        let mut entries: Vec<([u8; 32], &'a [u8])> = nodes
            .iter()
            .map(|n| {
                let h: [u8; 32] = keccak256(n.as_slice()).into();
                (h, n.as_slice())
            })
            .collect();
        entries.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        entries.dedup_by(|a, b| a.0 == b.0);
        Self { entries }
    }

    #[inline]
    pub fn get(&self, hash: &[u8; 32]) -> Option<&'a [u8]> {
        self.entries
            .binary_search_by(|(h, _)| h.cmp(hash))
            .ok()
            .map(|idx| self.entries[idx].1)
    }
}

// ============================================================================
// Sparse Merkle Patricia Trie (`SparseMpt`)
// ============================================================================

#[derive(Clone, Debug)]
enum SparseNode {
    Empty,
    /// Unmodified subtrie represented solely by its verified 32-byte `keccak256(node_rlp)` hash.
    Hash([u8; 32]),
    /// `< 32`-byte inline RLP node reference that has not been expanded yet.
    InlineRlp(Vec<u8>),
    Leaf {
        path: Vec<u8>,
        value: Vec<u8>,
    },
    Extension {
        prefix: Vec<u8>,
        child: Box<SparseNode>,
    },
    Branch {
        children: Box<[SparseNode; 16]>,
        value: Option<Vec<u8>>,
    },
}

fn empty_children() -> Box<[SparseNode; 16]> {
    Box::new(core::array::from_fn(|_| SparseNode::Empty))
}

impl SparseNode {
    fn decode_child_ref(item: RlpItem<'_>) -> Result<Self, &'static str> {
        if item.is_list {
            // Inline `< 32`-byte RLP node!
            if item.raw.len() >= 32 {
                return Err("non-canonical >=32B inline MPT child node");
            }
            Ok(SparseNode::InlineRlp(item.raw.to_vec()))
        } else if item.payload.is_empty() {
            Ok(SparseNode::Empty)
        } else if item.payload.len() == 32 {
            let mut h = [0u8; 32];
            h.copy_from_slice(item.payload);
            Ok(SparseNode::Hash(h))
        } else {
            Err("invalid MPT child reference length")
        }
    }

    fn decode_rlp(node_rlp: &[u8]) -> Result<Self, &'static str> {
        if node_rlp == [0x80] {
            return Ok(SparseNode::Empty);
        }
        let mut list_payload = rlp_decode_exact_list(node_rlp)?;
        // Count items (either 2 for Leaf/Extension or 17 for Branch)
        let mut items: Vec<RlpItem<'_>> = Vec::with_capacity(17);
        while !list_payload.is_empty() {
            items.push(rlp_decode_item(&mut list_payload)?);
            if items.len() > 17 {
                return Err("MPT node RLP list exceeds 17 items");
            }
        }
        match items.len() {
            2 => {
                if items[0].is_list {
                    return Err("MPT 2-item node key cannot be list");
                }
                let (nibbles, is_leaf) = hp_decode(items[0].payload)?;
                if is_leaf {
                    if items[1].is_list {
                        return Err("MPT leaf value must be byte string");
                    }
                    Ok(SparseNode::Leaf {
                        path: nibbles,
                        value: items[1].payload.to_vec(),
                    })
                } else {
                    if nibbles.is_empty() {
                        return Err("MPT extension prefix cannot be empty");
                    }
                    let child = Self::decode_child_ref(items[1])?;
                    if matches!(child, SparseNode::Empty) {
                        return Err("MPT extension child cannot be empty");
                    }
                    Ok(SparseNode::Extension {
                        prefix: nibbles,
                        child: Box::new(child),
                    })
                }
            }
            17 => {
                let mut children = empty_children();
                for i in 0..16 {
                    children[i] = Self::decode_child_ref(items[i])?;
                }
                if items[16].is_list {
                    return Err("MPT branch value cannot be list");
                }
                let value = if items[16].payload.is_empty() {
                    None
                } else {
                    Some(items[16].payload.to_vec())
                };
                Ok(SparseNode::Branch { children, value })
            }
            _ => Err("MPT node RLP list must have 2 or 17 items"),
        }
    }

    /// Expand `Hash(h)` or `InlineRlp(raw)` on demand using the authenticated `WitnessNodeStore`.
    fn resolve(&mut self, store: Option<&WitnessNodeStore<'_>>) -> Result<(), &'static str> {
        match self {
            SparseNode::Hash(h) => {
                let st = store.ok_or("missing WitnessNodeStore for sparse hash resolution")?;
                let rlp = st
                    .get(h)
                    .ok_or("incomplete ExecutionWitness: missing referenced MPT node preimage")?;
                *self = Self::decode_rlp(rlp)?;
                Ok(())
            }
            SparseNode::InlineRlp(raw) => {
                let decoded = Self::decode_rlp(raw)?;
                *self = decoded;
                Ok(())
            }
            _ => Ok(()),
        }
    }

    /// Append this node as a child reference inside a parent `Extension` or `Branch` RLP payload.
    fn encode_as_child_ref(&self, parent_payload: &mut Vec<u8>) {
        match self {
            SparseNode::Empty => parent_payload.push(0x80),
            SparseNode::Hash(h) => rlp_encode_bytes_into(h, parent_payload),
            SparseNode::InlineRlp(raw) => parent_payload.extend_from_slice(raw),
            _ => {
                let raw = self.encode_raw_rlp();
                if raw.len() < 32 {
                    parent_payload.extend_from_slice(&raw);
                } else {
                    let h: [u8; 32] = keccak256(&raw).into();
                    rlp_encode_bytes_into(&h, parent_payload);
                }
            }
        }
    }

    fn encode_raw_rlp(&self) -> Vec<u8> {
        match self {
            SparseNode::Empty => vec![0x80],
            SparseNode::InlineRlp(raw) => raw.clone(),
            SparseNode::Hash(_) => {
                panic!("SparseNode::Hash at root must be handled directly via root_hash()")
            }
            SparseNode::Leaf { path, value } => {
                let hp = hp_encode(path, true);
                let mut payload = Vec::with_capacity(hp.len() + value.len() + 8);
                rlp_encode_bytes_into(&hp, &mut payload);
                rlp_encode_bytes_into(value, &mut payload);
                rlp_encode_list_payload(&payload)
            }
            SparseNode::Extension { prefix, child } => {
                let hp = hp_encode(prefix, false);
                let mut payload = Vec::with_capacity(hp.len() + 36);
                rlp_encode_bytes_into(&hp, &mut payload);
                child.encode_as_child_ref(&mut payload);
                rlp_encode_list_payload(&payload)
            }
            SparseNode::Branch { children, value } => {
                let mut payload = Vec::with_capacity(17 * 33);
                for c in children.iter() {
                    c.encode_as_child_ref(&mut payload);
                }
                match value {
                    Some(v) => rlp_encode_bytes_into(v, &mut payload),
                    None => payload.push(0x80),
                }
                rlp_encode_list_payload(&payload)
            }
        }
    }
}

pub struct SparseMpt {
    root: SparseNode,
}

impl SparseMpt {
    pub fn empty() -> Self {
        Self {
            root: SparseNode::Empty,
        }
    }

    pub fn from_root_hash(root_hash: [u8; 32]) -> Self {
        if root_hash == EMPTY_ROOT_HASH {
            Self::empty()
        } else {
            Self {
                root: SparseNode::Hash(root_hash),
            }
        }
    }

    pub fn root_hash(&self) -> [u8; 32] {
        match &self.root {
            SparseNode::Empty => EMPTY_ROOT_HASH,
            SparseNode::Hash(h) => *h,
            other => {
                let raw = other.encode_raw_rlp();
                keccak256(&raw).into()
            }
        }
    }

    /// Cryptographically verify & hydrate the path for `key_bytes` from `WitnessNodeStore`,
    /// returning `Ok(Some(value))` on inclusion or `Ok(None)` on authenticated non-inclusion.
    pub fn get_verified(
        &mut self,
        key_bytes: &[u8],
        store: &WitnessNodeStore<'_>,
    ) -> Result<Option<Vec<u8>>, &'static str> {
        let nibbles = bytes_to_nibbles(key_bytes);
        Self::get_rec(&mut self.root, &nibbles, store)
    }

    fn get_rec(
        node: &mut SparseNode,
        key: &[u8],
        store: &WitnessNodeStore<'_>,
    ) -> Result<Option<Vec<u8>>, &'static str> {
        node.resolve(Some(store))?;
        match node {
            SparseNode::Empty => Ok(None),
            SparseNode::Leaf { path, value } => {
                if path.as_slice() == key {
                    Ok(Some(value.clone()))
                } else {
                    Ok(None)
                }
            }
            SparseNode::Extension { prefix, child } => {
                if key.len() >= prefix.len() && &key[..prefix.len()] == prefix.as_slice() {
                    Self::get_rec(child, &key[prefix.len()..], store)
                } else {
                    Ok(None)
                }
            }
            SparseNode::Branch { children, value } => {
                if key.is_empty() {
                    Ok(value.clone())
                } else {
                    let nib = key[0] as usize;
                    Self::get_rec(&mut children[nib], &key[1..], store)
                }
            }
            SparseNode::Hash(_) | SparseNode::InlineRlp(_) => unreachable!(),
        }
    }

    /// Insert or update `key_bytes -> value` (`!value.is_empty()`), resolving sparse witness nodes
    /// if `store` is provided.
    pub fn insert(
        &mut self,
        key_bytes: &[u8],
        value: Vec<u8>,
        store: Option<&WitnessNodeStore<'_>>,
    ) -> Result<(), &'static str> {
        if value.is_empty() {
            return self.remove(key_bytes, store);
        }
        let nibbles = bytes_to_nibbles(key_bytes);
        let old = core::mem::replace(&mut self.root, SparseNode::Empty);
        self.root = Self::insert_rec(old, &nibbles, value, store)?;
        Ok(())
    }

    fn insert_rec(
        mut node: SparseNode,
        key: &[u8],
        value: Vec<u8>,
        store: Option<&WitnessNodeStore<'_>>,
    ) -> Result<SparseNode, &'static str> {
        node.resolve(store)?;
        match node {
            SparseNode::Empty => Ok(SparseNode::Leaf {
                path: key.to_vec(),
                value,
            }),
            SparseNode::Leaf {
                path: old_path,
                value: old_val,
            } => {
                let c = common_prefix_len(&old_path, key);
                if c == old_path.len() && c == key.len() {
                    return Ok(SparseNode::Leaf {
                        path: old_path,
                        value,
                    });
                }
                let mut children = empty_children();
                let mut branch_val = None;
                if c == old_path.len() {
                    branch_val = Some(old_val);
                } else {
                    let old_nib = old_path[c] as usize;
                    children[old_nib] = SparseNode::Leaf {
                        path: old_path[c + 1..].to_vec(),
                        value: old_val,
                    };
                }
                if c == key.len() {
                    branch_val = Some(value);
                } else {
                    let new_nib = key[c] as usize;
                    children[new_nib] = SparseNode::Leaf {
                        path: key[c + 1..].to_vec(),
                        value,
                    };
                }
                let branch = SparseNode::Branch {
                    children,
                    value: branch_val,
                };
                if c == 0 {
                    Ok(branch)
                } else {
                    Ok(SparseNode::Extension {
                        prefix: key[..c].to_vec(),
                        child: Box::new(branch),
                    })
                }
            }
            SparseNode::Extension { prefix, mut child } => {
                let c = common_prefix_len(&prefix, key);
                if c == prefix.len() {
                    let updated = Self::insert_rec(*child, &key[c..], value, store)?;
                    return Ok(SparseNode::Extension {
                        prefix,
                        child: Box::new(updated),
                    });
                }
                let mut children = empty_children();
                let ext_nib = prefix[c] as usize;
                if c + 1 == prefix.len() {
                    children[ext_nib] = *child;
                } else {
                    // Notice: `*child` stays intact (even as `Hash`) when `c + 1 < prefix.len()`!
                    child.as_mut();
                    children[ext_nib] = SparseNode::Extension {
                        prefix: prefix[c + 1..].to_vec(),
                        child,
                    };
                }
                let branch_val = if c == key.len() {
                    Some(value)
                } else {
                    let new_nib = key[c] as usize;
                    children[new_nib] = SparseNode::Leaf {
                        path: key[c + 1..].to_vec(),
                        value,
                    };
                    None
                };
                let branch = SparseNode::Branch {
                    children,
                    value: branch_val,
                };
                if c == 0 {
                    Ok(branch)
                } else {
                    Ok(SparseNode::Extension {
                        prefix: prefix[..c].to_vec(),
                        child: Box::new(branch),
                    })
                }
            }
            SparseNode::Branch {
                mut children,
                value: mut branch_val,
            } => {
                if key.is_empty() {
                    branch_val = Some(value);
                } else {
                    let nib = key[0] as usize;
                    let old_c = core::mem::replace(&mut children[nib], SparseNode::Empty);
                    children[nib] = Self::insert_rec(old_c, &key[1..], value, store)?;
                }
                Ok(SparseNode::Branch {
                    children,
                    value: branch_val,
                })
            }
            SparseNode::Hash(_) | SparseNode::InlineRlp(_) => unreachable!(),
        }
    }

    /// Delete `key_bytes` from the trie (with full Yellow Paper branch/extension collapse).
    pub fn remove(
        &mut self,
        key_bytes: &[u8],
        store: Option<&WitnessNodeStore<'_>>,
    ) -> Result<(), &'static str> {
        let nibbles = bytes_to_nibbles(key_bytes);
        let old = core::mem::replace(&mut self.root, SparseNode::Empty);
        self.root = Self::remove_rec(old, &nibbles, store)?;
        Ok(())
    }

    fn remove_rec(
        mut node: SparseNode,
        key: &[u8],
        store: Option<&WitnessNodeStore<'_>>,
    ) -> Result<SparseNode, &'static str> {
        node.resolve(store)?;
        match node {
            SparseNode::Empty => Ok(SparseNode::Empty),
            SparseNode::Leaf { path, value } => {
                if path.as_slice() == key {
                    Ok(SparseNode::Empty)
                } else {
                    Ok(SparseNode::Leaf { path, value })
                }
            }
            SparseNode::Extension { prefix, child } => {
                if key.len() < prefix.len() || &key[..prefix.len()] != prefix.as_slice() {
                    return Ok(SparseNode::Extension { prefix, child });
                }
                let mut new_child = Self::remove_rec(*child, &key[prefix.len()..], store)?;
                if matches!(new_child, SparseNode::Empty) {
                    return Ok(SparseNode::Empty);
                }
                // Collapse `Extension -> Leaf` or `Extension -> Extension`!
                if matches!(new_child, SparseNode::Hash(_) | SparseNode::InlineRlp(_)) {
                    new_child.resolve(store)?;
                }
                match new_child {
                    SparseNode::Leaf { mut path, value } => {
                        let mut merged = prefix;
                        merged.append(&mut path);
                        Ok(SparseNode::Leaf {
                            path: merged,
                            value,
                        })
                    }
                    SparseNode::Extension {
                        prefix: mut p2,
                        child: c2,
                    } => {
                        let mut merged = prefix;
                        merged.append(&mut p2);
                        Ok(SparseNode::Extension {
                            prefix: merged,
                            child: c2,
                        })
                    }
                    other => Ok(SparseNode::Extension {
                        prefix,
                        child: Box::new(other),
                    }),
                }
            }
            SparseNode::Branch {
                mut children,
                mut value,
            } => {
                if key.is_empty() {
                    value = None;
                } else {
                    let nib = key[0] as usize;
                    let old_c = core::mem::replace(&mut children[nib], SparseNode::Empty);
                    children[nib] = Self::remove_rec(old_c, &key[1..], store)?;
                }

                // Count remaining non-empty children
                let mut non_empty_count = 0usize;
                let mut single_idx = 0usize;
                for (i, c) in children.iter().enumerate() {
                    if !matches!(c, SparseNode::Empty) {
                        non_empty_count += 1;
                        single_idx = i;
                    }
                }

                if non_empty_count == 0 {
                    return Ok(match value {
                        None => SparseNode::Empty,
                        Some(v) => SparseNode::Leaf {
                            path: Vec::new(),
                            value: v,
                        },
                    });
                }
                if non_empty_count == 1 && value.is_none() {
                    let mut rem =
                        core::mem::replace(&mut children[single_idx], SparseNode::Empty);
                    rem.resolve(store)?;
                    let nib = single_idx as u8;
                    return Ok(match rem {
                        SparseNode::Leaf { mut path, value: v } => {
                            let mut merged = Vec::with_capacity(1 + path.len());
                            merged.push(nib);
                            merged.append(&mut path);
                            SparseNode::Leaf {
                                path: merged,
                                value: v,
                            }
                        }
                        SparseNode::Extension {
                            prefix: mut p2,
                            child: c2,
                        } => {
                            let mut merged = Vec::with_capacity(1 + p2.len());
                            merged.push(nib);
                            merged.append(&mut p2);
                            SparseNode::Extension {
                                prefix: merged,
                                child: c2,
                            }
                        }
                        other => SparseNode::Extension {
                            prefix: vec![nib],
                            child: Box::new(other),
                        },
                    });
                }
                Ok(SparseNode::Branch { children, value })
            }
            SparseNode::Hash(_) | SparseNode::InlineRlp(_) => unreachable!(),
        }
    }

    /// Export all materialized RLP nodes along paths touched in a full host trie so we can build
    /// minimal `reth-stateless` `ExecutionWitness.state_nodes` bags on the host!
    pub fn collect_proof_nodes_for_key(&self, key_bytes: &[u8], out: &mut Vec<Vec<u8>>) {
        let nibbles = bytes_to_nibbles(key_bytes);
        Self::collect_rec(&self.root, &nibbles, true, out);
    }

    fn collect_rec(node: &SparseNode, key: &[u8], is_root: bool, out: &mut Vec<Vec<u8>>) {
        if matches!(
            node,
            SparseNode::Empty | SparseNode::Hash(_) | SparseNode::InlineRlp(_)
        ) {
            return;
        }
        let raw = node.encode_raw_rlp();
        if is_root || raw.len() >= 32 {
            out.push(raw);
        }
        match node {
            SparseNode::Leaf { .. } => {}
            SparseNode::Extension { prefix, child } => {
                if key.len() >= prefix.len() && &key[..prefix.len()] == prefix.as_slice() {
                    Self::collect_rec(child, &key[prefix.len()..], false, out);
                } else {
                    // Also record child if branch collapse during deletion could inspect it
                    let craw = child.encode_raw_rlp();
                    if craw.len() >= 32 {
                        out.push(craw);
                    }
                }
            }
            SparseNode::Branch { children, .. } => {
                if !key.is_empty() {
                    let nib = key[0] as usize;
                    Self::collect_rec(&children[nib], &key[1..], false, out);
                    // If this branch has <= 2 children, also include sibling node preimage so
                    // Yellow Paper branch-to-leaf/extension collapse on `SSTORE -> 0` can resolve it!
                    let active: Vec<usize> = (0..16)
                        .filter(|&i| !matches!(children[i], SparseNode::Empty))
                        .collect();
                    if active.len() <= 4 {
                        for &sib in &active {
                            if sib != nib
                                && !matches!(
                                    children[sib],
                                    SparseNode::Empty
                                        | SparseNode::Hash(_)
                                        | SparseNode::InlineRlp(_)
                                )
                            {
                                let sraw = children[sib].encode_raw_rlp();
                                if sraw.len() >= 32 {
                                    out.push(sraw);
                                }
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
}

/// Compute the canonical Ethereum Ordered Merkle Patricia Trie root (`transactions_root`,
/// `receipts_root`, `withdrawals_root`) where item `i` is stored under key `rlp(i)`.
pub fn ordered_trie_root<I, T>(items: I) -> [u8; 32]
where
    I: IntoIterator<Item = T>,
    T: AsRef<[u8]>,
{
    let mut trie = SparseMpt::empty();
    for (idx, val) in items.into_iter().enumerate() {
        let key = rlp_encode_u64(idx as u64);
        trie.insert(&key, val.as_ref().to_vec(), None)
            .expect("in-memory ordered trie insert cannot fail");
    }
    trie.root_hash()
}

/// Compute the canonical Ethereum 2048-bit (`[u8; 256]`) `logs_bloom` bitmask contribution for a
/// single address or 32-byte topic (`3` bit positions from `keccak256(item)[0..6]`).
#[inline]
pub fn bloom_insert(bloom: &mut [u8; 256], data: &[u8]) {
    let hash: B256 = keccak256(data);
    for i in [0usize, 2, 4] {
        let bit_pos = (((hash[i] as usize) << 8) | (hash[i + 1] as usize)) & 2047;
        let byte_idx = 255 - (bit_pos >> 3);
        let bit_mask = 1u8 << (bit_pos & 7);
        bloom[byte_idx] |= bit_mask;
    }
}
