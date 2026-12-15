//! Deterministic SHA-256 Fiat–Shamir transcript (128-bit challenges).

use crate::field::Gf128;
use sha2::{Digest, Sha256};

#[derive(Clone, Debug)]
pub struct Transcript {
    state: [u8; 32],
    counter: u64,
}

impl Transcript {
    pub fn new(domain: &[u8]) -> Self {
        let mut h = Sha256::new();
        h.update(b"magnetar-v1-transcript:");
        h.update((domain.len() as u64).to_le_bytes());
        h.update(domain);
        Self {
            state: h.finalize().into(),
            counter: 0,
        }
    }

    #[inline]
    pub fn absorb_bytes(&mut self, label: &[u8], data: &[u8]) {
        let mut h = Sha256::new();
        h.update(self.state);
        h.update([0x01]);
        h.update(self.counter.to_le_bytes());
        h.update((label.len() as u32).to_le_bytes());
        h.update(label);
        h.update((data.len() as u64).to_le_bytes());
        h.update(data);
        self.state = h.finalize().into();
        self.counter = 0;
    }

    #[inline]
    pub fn absorb_u64(&mut self, label: &[u8], value: u64) {
        self.absorb_bytes(label, &value.to_le_bytes());
    }

    #[inline]
    pub fn absorb_hash(&mut self, label: &[u8], hash: &[u8; 32]) {
        self.absorb_bytes(label, hash);
    }

    #[inline]
    pub fn absorb_gf128(&mut self, label: &[u8], elem: Gf128) {
        self.absorb_bytes(label, &elem.to_le_bytes());
    }

    #[inline]
    pub fn absorb_gf128_slice(&mut self, label: &[u8], elems: &[Gf128]) {
        #[cfg(target_endian = "little")]
        {
            let bytes: &[u8] = bytemuck::cast_slice(elems);
            self.absorb_bytes(label, bytes);
        }
        #[cfg(target_endian = "big")]
        {
            let mut bytes = Vec::with_capacity(elems.len() * 16);
            for e in elems {
                bytes.extend_from_slice(&e.to_le_bytes());
            }
            self.absorb_bytes(label, &bytes);
        }
    }

    #[inline]
    fn squeeze_block(&mut self) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(self.state);
        h.update([0x02]);
        h.update(self.counter.to_le_bytes());
        self.counter += 1;
        h.finalize().into()
    }

    /// Squeeze a uniformly random `Gf128` challenge (full 128 bits of entropy).
    #[inline]
    pub fn challenge_gf128(&mut self) -> Gf128 {
        let block = self.squeeze_block();
        Gf128::from_le_bytes(block[..16].try_into().unwrap())
    }

    /// Squeeze `n` `Gf128` challenges (2 per SHA-256 block).
    pub fn challenge_vec(&mut self, n: usize) -> Vec<Gf128> {
        let mut out = Vec::with_capacity(n);
        while out.len() < n {
            let block = self.squeeze_block();
            out.push(Gf128::from_le_bytes(block[..16].try_into().unwrap()));
            if out.len() < n {
                out.push(Gf128::from_le_bytes(block[16..32].try_into().unwrap()));
            }
        }
        out
    }

    /// Squeeze a non-zero `Gf128` challenge.
    pub fn challenge_nonzero(&mut self) -> Gf128 {
        loop {
            let c = self.challenge_gf128();
            if !c.is_zero() {
                return c;
            }
        }
    }

    /// Squeeze a Frobenius-safe challenge `r` with `1 + r + r^2 != 0` (used by
    /// the refined one-hot collision check in Section 4.4).
    pub fn challenge_frobenius_safe(&mut self) -> Gf128 {
        loop {
            let r = self.challenge_gf128();
            let c = Gf128::ONE + r + r.square();
            if !c.is_zero() {
                return r;
            }
        }
    }

    /// Squeeze `count` distinct sorted query indices in `0..bound` (where `bound` is a power of two).
    pub fn challenge_distinct_queries(&mut self, bound: usize, count: usize) -> Vec<usize> {
        assert!(bound.is_power_of_two());
        let target = count.min(bound);
        if target == bound {
            return (0..bound).collect();
        }
        let mask = (bound - 1) as u64;
        let mut seen = std::collections::BTreeSet::new();
        while seen.len() < target {
            let block = self.squeeze_block();
            for chunk in block.chunks_exact(8) {
                let v = (u64::from_le_bytes(chunk.try_into().unwrap()) & mask) as usize;
                seen.insert(v);
                if seen.len() == target {
                    break;
                }
            }
        }
        seen.into_iter().collect()
    }
}
