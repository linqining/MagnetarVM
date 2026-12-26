//! Cryptographic CSPRNG and zero-knowledge mode configuration for Phase 8.

use crate::field::Gf128;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Zero-knowledge proving mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ZkMode {
    /// Non-ZK succinct proving mode (default for backwards compatibility & non-ZK baselines).
    #[default]
    None,
    /// Full HVZK / NIZK mode: blinded Ligerito rows, Libra masked sumchecks, and blinded scalars.
    Standard,
}

/// SHA-256 CTR DRBG seeded from OS entropy (or an explicit 256-bit seed in tests).
#[derive(Clone)]
pub struct ZkRng {
    key: [u8; 32],
    counter: u64,
    buf: [u8; 32],
    buf_pos: usize,
}

impl core::fmt::Debug for ZkRng {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ZkRng")
            .field("counter", &self.counter)
            .field("buf_pos", &self.buf_pos)
            .finish_non_exhaustive()
    }
}

impl Drop for ZkRng {
    fn drop(&mut self) {
        for b in &mut self.key {
            unsafe { core::ptr::write_volatile(b, 0) };
        }
        for b in &mut self.buf {
            unsafe { core::ptr::write_volatile(b, 0) };
        }
        unsafe { core::ptr::write_volatile(&mut self.counter, 0) };
    }
}

impl ZkRng {
    /// Seed a fresh CSPRNG from OS randomness (`/dev/urandom` on Unix).
    pub fn from_os() -> Self {
        let mut seed = [0u8; 32];
        #[cfg(unix)]
        {
            use std::io::Read;
            if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
                f.read_exact(&mut seed)
                    .expect("failed to read 32 bytes from /dev/urandom");
                return Self::from_seed(seed);
            }
        }
        #[cfg(windows)]
        {
            #[link(name = "bcrypt")]
            extern "system" {
                fn BCryptGenRandom(
                    h_algorithm: *mut core::ffi::c_void,
                    pb_buffer: *mut u8,
                    cb_buffer: u32,
                    dw_flags: u32,
                ) -> i32;
            }
            const BCRYPT_USE_SYSTEM_PREFERRED_RNG: u32 = 0x0000_0002;
            let status = unsafe {
                BCryptGenRandom(
                    core::ptr::null_mut(),
                    seed.as_mut_ptr(),
                    seed.len() as u32,
                    BCRYPT_USE_SYSTEM_PREFERRED_RNG,
                )
            };
            if status == 0 {
                return Self::from_seed(seed);
            }
        }
        panic!("OS CSPRNG source unavailable for ZkRng::from_os");
    }

    /// Construct a deterministic DRBG from a 256-bit seed (useful for reproducible tests).
    pub fn from_seed(seed: [u8; 32]) -> Self {
        Self {
            key: seed,
            counter: 0,
            buf: [0u8; 32],
            buf_pos: 32,
        }
    }

    #[inline]
    fn refill(&mut self) {
        let mut h = Sha256::new();
        h.update(b"magnetar-zk-drbg-v1");
        h.update(self.key);
        h.update(self.counter.to_le_bytes());
        self.buf = h.finalize().into();
        self.counter = self
            .counter
            .checked_add(1)
            .expect("ZkRng 64-bit block counter exhausted");
        self.buf_pos = 0;
    }

    pub fn fill_bytes(&mut self, mut dst: &mut [u8]) {
        while !dst.is_empty() {
            if self.buf_pos == 32 {
                if dst.len() >= 32 {
                    let (head, tail) = dst.split_at_mut(32);
                    let mut h = Sha256::new();
                    h.update(b"magnetar-zk-drbg-v1");
                    h.update(self.key);
                    h.update(self.counter.to_le_bytes());
                    let blk: [u8; 32] = h.finalize().into();
                    self.counter = self
                        .counter
                        .checked_add(1)
                        .expect("ZkRng 64-bit block counter exhausted");
                    head.copy_from_slice(&blk);
                    dst = tail;
                    continue;
                }
                self.refill();
            }
            let avail = 32 - self.buf_pos;
            let take = avail.min(dst.len());
            dst[..take].copy_from_slice(&self.buf[self.buf_pos..self.buf_pos + take]);
            self.buf_pos += take;
            dst = &mut dst[take..];
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut b = [0u8; 8];
        self.fill_bytes(&mut b);
        u64::from_le_bytes(b)
    }

    #[inline]
    pub fn next_gf128(&mut self) -> Gf128 {
        if self.buf_pos == 32 {
            self.refill();
        }
        if 32 - self.buf_pos >= 16 {
            let p = self.buf_pos;
            let val = u128::from_le_bytes(self.buf[p..p + 16].try_into().unwrap());
            self.buf_pos = p + 16;
            return Gf128(val);
        }
        let mut b = [0u8; 16];
        self.fill_bytes(&mut b);
        Gf128(u128::from_le_bytes(b))
    }

    #[inline]
    pub fn next_gf128_nonzero(&mut self) -> Gf128 {
        loop {
            let v = self.next_gf128();
            if !v.is_zero() {
                return v;
            }
        }
    }

    /// Derive an independent child CSPRNG stream.
    pub fn fork_child(&mut self) -> Self {
        let mut child_seed = [0u8; 32];
        self.fill_bytes(&mut child_seed);
        Self::from_seed(child_seed)
    }

    /// Generate `len` independent uniform random `Gf128` elements (parallelized for large vectors).
    pub fn next_gf128_vec(&mut self, len: usize) -> Vec<Gf128> {
        if len < 4096 {
            let mut out = Vec::with_capacity(len);
            for _ in 0..len {
                out.push(self.next_gf128());
            }
            return out;
        }
        let chunk_sz = 4096usize;
        let num_chunks = len.div_ceil(chunk_sz);
        let seeds: Vec<[u8; 32]> = (0..num_chunks)
            .map(|_| {
                let mut s = [0u8; 32];
                self.fill_bytes(&mut s);
                s
            })
            .collect();

        let mut out = vec![Gf128::ZERO; len];
        out.par_chunks_mut(chunk_sz)
            .zip(seeds.into_par_iter())
            .for_each(|(chunk, seed)| {
                let mut child = Self::from_seed(seed);
                for slot in chunk.iter_mut() {
                    *slot = child.next_gf128();
                }
            });
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zk_rng_determinism_os_entropy_and_parallel_vec() {
        let mut r1 = ZkRng::from_seed([0x42u8; 32]);
        let mut r2 = ZkRng::from_seed([0x42u8; 32]);
        for _ in 0..16 {
            assert_eq!(r1.next_gf128(), r2.next_gf128());
        }
        assert_eq!(r1.next_gf128_vec(10_000), r2.next_gf128_vec(10_000));

        let mut os1 = ZkRng::from_os();
        let mut os2 = ZkRng::from_os();
        assert_ne!(os1.next_gf128(), os2.next_gf128());
        let v = os1.next_gf128_vec(8192);
        assert_eq!(v.len(), 8192);
        assert!(v.iter().any(|x| !x.is_zero()));
    }
}
