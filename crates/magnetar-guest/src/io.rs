//! High-level guest I/O helpers matching `magnetar_sdk::StdinBuilder` & `PublicOutputs`.

use alloc::vec::Vec;

use crate::precompile::{sha256, Sha256Hasher};
use crate::syscall::{sys_commit, sys_hint_len, sys_hint_read, sys_verify_deferred, sys_write};
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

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

/// Write raw bytes to guest stdout (`fd = 1`), captured by the host runtime.
#[inline]
pub fn write_stdout(bytes: &[u8]) -> usize {
    sys_write(1, bytes)
}

/// Write raw bytes to guest stderr (`fd = 2`), captured by the host runtime.
#[inline]
pub fn write_stderr(bytes: &[u8]) -> usize {
    sys_write(2, bytes)
}

/// Write a UTF-8 line with trailing newline to guest stdout (`fd = 1`).
pub fn println_stdout(s: &str) {
    write_stdout(s.as_bytes());
    write_stdout(b"\n");
}

/// Write a UTF-8 line with trailing newline to guest stderr (`fd = 2`).
pub fn println_stderr(s: &str) {
    write_stderr(s.as_bytes());
    write_stderr(b"\n");
}

// ============================================================================
// Deterministic Guest Entropy (`getrandom` bridge)
// ============================================================================

static GETRANDOM_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Fill `dest` with deterministic pseudorandom bytes derived via hardware-accelerated
/// SHA-256 CTR mode (`SHA256("magnetar-getrandom-v1" || seed || counter_le)`).
///
/// Reproducible across prover and re-execution, suitable for bridging `getrandom` /
/// `rand_core` inside `#![no_std]` zkVM guests.
pub fn fill_random_deterministic(seed: &[u8; 32], dest: &mut [u8]) {
    let mut off = 0usize;
    while off < dest.len() {
        let ctr = GETRANDOM_COUNTER.fetch_add(1, Ordering::Relaxed);
        let mut h = Sha256Hasher::new();
        h.update(b"magnetar-getrandom-v1");
        h.update(seed);
        h.update(&ctr.to_le_bytes());
        let blk = h.finalize();
        let take = (dest.len() - off).min(32);
        dest[off..off + take].copy_from_slice(&blk[..take]);
        off += take;
    }
}

/// Fill `dest` with private host-provided randomness read from the hint tape (`SYS_HINT`).
///
/// Because the hint tape is witness-committed inside the proof, the bytes are non-predictable
/// to the verifier unless revealed, while remaining deterministic for re-execution.
pub fn fill_random_from_hint(dest: &mut [u8]) {
    let mut off = 0usize;
    while off < dest.len() {
        let bytes = sys_hint_read().to_le_bytes();
        let take = (dest.len() - off).min(8);
        dest[off..off + take].copy_from_slice(&bytes[..take]);
        off += take;
    }
}

// ============================================================================
// In-Guest Proof Composition / Deferred Proof Verification
// ============================================================================

/// Domain separator for chaining deferred inner proof claims into the guest accumulator.
pub const DEFERRED_CHAIN_DOMAIN: &[u8] = b"magnetar-deferred-v1";
/// Domain separator binding `(user_public_io_digest, deferred_acc)` into `SYS_COMMIT`.
pub const COMPOSED_IO_DOMAIN: &[u8] = b"magnetar-composed-io-v1";

struct DeferredAccCell(core::cell::UnsafeCell<[u8; 32]>);
unsafe impl Sync for DeferredAccCell {}

static DEFERRED_ACC: DeferredAccCell = DeferredAccCell(core::cell::UnsafeCell::new([0u8; 32]));
static DEFERRED_HAS_CLAIMS: AtomicBool = AtomicBool::new(false);

/// Reset the in-guest deferred verification accumulator (for host unit testing).
pub fn reset_deferred_accumulator() {
    unsafe {
        *DEFERRED_ACC.0.get() = [0u8; 32];
    }
    DEFERRED_HAS_CLAIMS.store(false, Ordering::Relaxed);
}

/// Return the current 32-byte SHA-256 chain accumulator of all [`verify_deferred`] calls.
#[inline]
pub fn deferred_accumulator() -> [u8; 32] {
    unsafe { *DEFERRED_ACC.0.get() }
}

/// Defer verification of an inner MagnetarVM proof claiming `(vk_digest, pub_io_digest)`.
///
/// 1. Deterministically chains `(vk_digest, pub_io_digest)` into the guest's SHA-256
///    `deferred_acc` (`SHA256("magnetar-deferred-v1" || prev_acc || vk_digest || pub_io_digest)`),
///    proved inside the outer guest execution via `SYS_SHA256_COMPRESS`.
/// 2. Emits `SYS_VERIFY_DEFERRED(vk_digest, pub_io_digest)` so the host SDK records the
///    exact ordered claim list and verifies/aggregates every inner proof before accepting
///    the composed outer proof.
pub fn verify_deferred(vk_digest: &[u8; 32], pub_io_digest: &[u8; 32]) -> [u8; 32] {
    let prev = deferred_accumulator();
    let mut h = Sha256Hasher::new();
    h.update(DEFERRED_CHAIN_DOMAIN);
    h.update(&prev);
    h.update(vk_digest);
    h.update(pub_io_digest);
    let next = h.finalize();
    unsafe {
        *DEFERRED_ACC.0.get() = next;
    }
    DEFERRED_HAS_CLAIMS.store(true, Ordering::Relaxed);
    sys_verify_deferred(vk_digest, pub_io_digest);
    next
}

/// Commit a composed public output digest binding `user_pub_io_digest` together with the
/// accumulated [`verify_deferred`] claims (`SHA256("magnetar-composed-io-v1" || user_pub_io_digest || deferred_acc)`).
///
/// The host [`magnetar_sdk::ProverClient::verify_composed`] verifies every inner proof,
/// recomputes the exact same `deferred_acc`, and checks that the outer proof's `SYS_COMMIT`
/// equals `composed_io_digest(user_pub_io_digest, deferred_acc)`.
pub fn commit_composed(user_pub_io_digest: &[u8; 32]) -> [u8; 32] {
    let acc = deferred_accumulator();
    let mut h = Sha256Hasher::new();
    h.update(COMPOSED_IO_DOMAIN);
    h.update(user_pub_io_digest);
    h.update(&acc);
    let final_digest = h.finalize();
    sys_commit(&final_digest);
    final_digest
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_getrandom_is_reproducible_and_distinct() {
        GETRANDOM_COUNTER.store(0, Ordering::Relaxed);
        let seed = [0x42u8; 32];
        let mut a = [0u8; 48];
        let mut b = [0u8; 48];
        fill_random_deterministic(&seed, &mut a);
        fill_random_deterministic(&seed, &mut b);
        assert_ne!(a, b);
        GETRANDOM_COUNTER.store(0, Ordering::Relaxed);
        let mut a2 = [0u8; 48];
        fill_random_deterministic(&seed, &mut a2);
        assert_eq!(a, a2);
    }

    #[test]
    fn deferred_verify_chains_and_commits_deterministically() {
        reset_deferred_accumulator();
        let vk1 = [0x11u8; 32];
        let io1 = [0x22u8; 32];
        let vk2 = [0x33u8; 32];
        let io2 = [0x44u8; 32];
        let acc1 = verify_deferred(&vk1, &io1);
        let acc2 = verify_deferred(&vk2, &io2);
        assert_ne!(acc1, [0u8; 32]);
        assert_ne!(acc1, acc2);
        assert_eq!(deferred_accumulator(), acc2);
        let user_io = sha256(b"composed-output");
        let committed = commit_composed(&user_io);
        let mut h = Sha256Hasher::new();
        h.update(COMPOSED_IO_DOMAIN);
        h.update(&user_io);
        h.update(&acc2);
        assert_eq!(committed, h.finalize());
    }
}
