//! High-level guest I/O helpers matching `magnetar_sdk::StdinBuilder` & `PublicOutputs`.

use alloc::vec::Vec;

use crate::precompile::sha256;
use crate::syscall::{sys_commit, sys_hint_len, sys_hint_read};

/// Read a single `u64` word from the private host hint tape.
#[inline]
pub fn read_u64() -> u64 {
    sys_hint_read()
}

/// Read a `u32` (stored as one 64-bit word on the hint tape).
#[inline]
pub fn read_u32() -> u32 {
    sys_hint_read() as u32
}

/// Read a `u128` (stored as two little-endian `u64` words: low, then high).
#[inline]
pub fn read_u128() -> u128 {
    let lo = sys_hint_read() as u128;
    let hi = sys_hint_read() as u128;
    lo | (hi << 64)
}

/// Number of unread `u64` words remaining on the private host hint tape.
#[inline]
pub fn remaining_words() -> u64 {
    sys_hint_len()
}

/// Read a length-prefixed byte vector written by `StdinBuilder::write_bytes`.
///
/// Wire layout on the hint tape:
/// - 1 `u64` word: `byte_len`
/// - `ceil(byte_len / 8)` little-endian `u64` words containing the payload bytes.
pub fn read_bytes() -> Vec<u8> {
    let byte_len = sys_hint_read() as usize;
    let word_count = byte_len.div_ceil(8);
    let mut out = Vec::with_capacity(word_count * 8);
    for _ in 0..word_count {
        out.extend_from_slice(&sys_hint_read().to_le_bytes());
    }
    out.truncate(byte_len);
    out
}

/// Read a fixed-size `[u8; N]` array written by `StdinBuilder::write_fixed`.
pub fn read_fixed<const N: usize>() -> [u8; N] {
    let mut out = [0u8; N];
    let word_count = N.div_ceil(8);
    let mut off = 0usize;
    for _ in 0..word_count {
        let bytes = sys_hint_read().to_le_bytes();
        let take = (N - off).min(8);
        out[off..off + take].copy_from_slice(&bytes[..take]);
        off += take;
    }
    out
}

/// Commit a 32-byte public digest directly into `x36..x39` via `SYS_COMMIT`.
#[inline]
pub fn commit_digest(digest: &[u8; 32]) {
    sys_commit(digest);
}

/// Commit four `u64` words directly into `x36..x39` via `SYS_COMMIT` (little-endian).
#[inline]
pub fn commit_u64s(words: &[u64; 4]) {
    let mut digest = [0u8; 32];
    for (i, &w) in words.iter().enumerate() {
        digest[i * 8..i * 8 + 8].copy_from_slice(&w.to_le_bytes());
    }
    sys_commit(&digest);
}

/// Hash arbitrary public output bytes with hardware-accelerated SHA-256 and commit
/// the 32-byte digest via `SYS_COMMIT`, returning the committed digest.
#[inline]
pub fn commit_bytes(bytes: &[u8]) -> [u8; 32] {
    let digest = sha256(bytes);
    sys_commit(&digest);
    digest
}
