//! Sparse initial RAM representation (`SparseInitialRam`) and lazy 4 KiB paged
//! RAM executor (`PagedRam`) supporting up to 28-bit word addresses (2 GiB).
//!
//! Untouched memory consumes zero execution or proving memory, and both
//! `SparseInitialRam::eval_mle` and `digest` run in `O(|non_zero_init|)`.

use crate::field::{eq_table, ByteBitLut, Gf128};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

/// Words per sparse RAM page (`512 * 8 = 4 KiB`).
pub const PAGE_SHIFT: usize = 9;
pub const PAGE_WORDS: usize = 1usize << PAGE_SHIFT;
pub const PAGE_MASK: u32 = (PAGE_WORDS - 1) as u32;

/// Canonical sparse initial RAM state (`M_0`): strictly ascending `(word_idx, word)` pairs
/// with all `word != 0`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SparseInitialRam {
    /// Strictly ascending by `word_idx`, unique keys, non-zero `u64` words.
    pub entries: Vec<(u32, u64)>,
}

impl SparseInitialRam {
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Build from strictly sparse `(word_idx, word)` pairs, sorting/deduping and dropping zeros.
    pub fn from_pairs(pairs: impl IntoIterator<Item = (u32, u64)>) -> Self {
        let mut map: BTreeMap<u32, u64> = BTreeMap::new();
        for (idx, w) in pairs {
            if w != 0 {
                map.insert(idx, w);
            } else {
                map.remove(&idx);
            }
        }
        Self {
            entries: map.into_iter().collect(),
        }
    }

    /// Build from a dense initial word slice.
    pub fn from_words_slice(words: &[u64]) -> Self {
        let mut entries = Vec::new();
        for (idx, &w) in words.iter().enumerate() {
            if w != 0 {
                entries.push((idx as u32, w));
            }
        }
        Self { entries }
    }

    /// Build from dense little-endian bytes starting at word index `0`.
    pub fn from_dense_bytes(bytes: &[u8], ram_addr_bits: usize) -> Self {
        let max_words = 1usize << ram_addr_bits;
        let mut entries = Vec::new();
        for (i, chunk) in bytes.chunks(8).enumerate() {
            if i >= max_words {
                break;
            }
            let mut buf = [0u8; 8];
            buf[..chunk.len()].copy_from_slice(chunk);
            let w = u64::from_le_bytes(buf);
            if w != 0 {
                entries.push((i as u32, w));
            }
        }
        Self { entries }
    }

    /// Build from arbitrary virtual-address byte segments inside `[ram_base, ram_base + 2^(ram_addr_bits+3))`.
    pub fn from_segments(
        ram_base: u64,
        ram_addr_bits: usize,
        segments: &[(u64, &[u8])],
    ) -> Result<Self, &'static str> {
        let ram_bytes = 1u64
            .checked_shl((ram_addr_bits + 3) as u32)
            .ok_or("ram_addr_bits out of u64 range")?;
        let ram_end = ram_base
            .checked_add(ram_bytes)
            .ok_or("ram range overflow")?;

        let mut words: BTreeMap<u32, u64> = BTreeMap::new();
        for &(vaddr, bytes) in segments {
            if bytes.is_empty() {
                continue;
            }
            let seg_end = vaddr
                .checked_add(bytes.len() as u64)
                .ok_or("segment end overflow")?;
            if vaddr < ram_base || seg_end > ram_end {
                return Err("initial RAM segment out of bounds");
            }
            for (i, &b) in bytes.iter().enumerate() {
                let off = (vaddr + i as u64) - ram_base;
                let word_idx = (off >> 3) as u32;
                let lane = (off & 7) as usize;
                let mask = !(0xffu64 << (lane * 8));
                if b == 0 {
                    if let Some(e) = words.get_mut(&word_idx) {
                        *e &= mask;
                    }
                } else {
                    let e = words.entry(word_idx).or_insert(0);
                    *e = (*e & mask) | ((b as u64) << (lane * 8));
                }
            }
        }
        words.retain(|_, &mut v| v != 0);
        Ok(Self {
            entries: words.into_iter().collect(),
        })
    }

    /// Look up word `word_idx` in `O(log |entries|)`.
    #[inline]
    pub fn get(&self, word_idx: u32) -> u64 {
        match self.entries.binary_search_by_key(&word_idx, |&(k, _)| k) {
            Ok(pos) => self.entries[pos].1,
            Err(_) => 0,
        }
    }

    /// Validate strictly ascending, unique non-zero invariant (used by verifier).
    pub fn validate(&self, ram_addr_bits: usize) -> Result<(), &'static str> {
        let limit = u32::try_from(ram_addr_bits)
            .ok()
            .and_then(|b| 1u64.checked_shl(b))
            .ok_or("ram_addr_bits must be <= 63")?;
        let mut prev: Option<u32> = None;
        for &(idx, w) in &self.entries {
            if w == 0 {
                return Err("SparseInitialRam must not contain zero words");
            }
            if (idx as u64) >= limit {
                return Err("SparseInitialRam index exceeds 2^ram_addr_bits");
            }
            if let Some(p) = prev {
                if idx <= p {
                    return Err("SparseInitialRam entries must be strictly ascending");
                }
            }
            prev = Some(idx);
        }
        Ok(())
    }

    /// Deterministic SHA-256 commitment to `(ram_addr_bits, entries)`.
    pub fn digest(&self, ram_addr_bits: usize) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b"magnetar-sparse-init-ram-v2");
        h.update((ram_addr_bits as u64).to_le_bytes());
        h.update((self.entries.len() as u64).to_le_bytes());
        for &(idx, w) in &self.entries {
            h.update((idx as u64).to_le_bytes());
            h.update(w.to_le_bytes());
        }
        h.finalize().into()
    }

    /// Evaluate the multilinear extension `M_0(r_bit, r_k)` in `O(|entries|)` time
    /// and bounded `O(2^(a/2))` memory (even when `a = 28`!).
    pub fn eval_mle(&self, bit_lut: &ByteBitLut, r_k: &[Gf128]) -> Gf128 {
        if self.entries.is_empty() {
            return Gf128::ZERO;
        }
        let eq_lookup = SplitEqLookup::new(r_k);
        let mut acc = Gf128::ZERO;
        for &(idx, w) in &self.entries {
            acc += eq_lookup.get(idx as usize) * bit_lut.eval_u64(w);
        }
        acc
    }
}

/// Fast `O(1)` lookup for `eq(r_k, idx)` that avoids `O(2^a)` allocations when `a > 14`.
pub enum SplitEqLookup {
    Flat(Vec<Gf128>),
    Split {
        lo: Vec<Gf128>,
        hi: Vec<Gf128>,
        mid: usize,
        lo_mask: usize,
    },
}

impl SplitEqLookup {
    pub fn new(r: &[Gf128]) -> Self {
        if r.len() <= 14 {
            Self::Flat(eq_table(r))
        } else {
            let mid = r.len() / 2;
            Self::Split {
                lo: eq_table(&r[..mid]),
                hi: eq_table(&r[mid..]),
                mid,
                lo_mask: (1usize << mid) - 1,
            }
        }
    }

    #[inline(always)]
    pub fn get(&self, idx: usize) -> Gf128 {
        match self {
            Self::Flat(tbl) => tbl[idx],
            Self::Split {
                lo,
                hi,
                mid,
                lo_mask,
            } => lo[idx & lo_mask] * hi[idx >> mid],
        }
    }
}

/// Slot in open-addressed hash table for `PagedRam` (`EMPTY_KEY = u32::MAX`).
const EMPTY_PAGE: u32 = u32::MAX;

#[derive(Clone)]
struct PageSlot {
    page_idx: u32,
    words: Option<Box<[u64; PAGE_WORDS]>>,
}

/// High-speed lazy 4 KiB-paged sparse RAM for RV64I execution up to 28-bit word addresses.
///
/// Only pages that contain non-zero initial data or are modified at runtime allocate 4 KiB;
/// reads from unallocated pages return `0` in ~2 ns with zero allocation.
pub struct PagedRam {
    slots: Vec<PageSlot>,
    mask: usize,
    len_pages: usize,
    /// Single-entry hot page cache `(page_idx, slot_idx)` to hit sequential loops in 1 check!
    last_page: u32,
    last_slot: usize,
}

impl PagedRam {
    #[inline(always)]
    fn hash_page(page_idx: u32) -> usize {
        (page_idx.wrapping_mul(0x9e37_79b9) ^ (page_idx >> 16)) as usize
    }

    pub fn from_initial(initial: &SparseInitialRam) -> Self {
        let est_pages = (initial.entries.len() / 8).max(16);
        let cap = (est_pages * 4).next_power_of_two().max(64);
        let mut ram = Self {
            slots: vec![
                PageSlot {
                    page_idx: EMPTY_PAGE,
                    words: None,
                };
                cap
            ],
            mask: cap - 1,
            len_pages: 0,
            last_page: EMPTY_PAGE,
            last_slot: 0,
        };
        for &(word_idx, w) in &initial.entries {
            ram.write_word(word_idx, w);
        }
        ram
    }

    pub fn new() -> Self {
        Self::from_initial(&SparseInitialRam::new())
    }

    fn grow(&mut self) {
        let new_cap = self.slots.len() * 2;
        let new_mask = new_cap - 1;
        let mut new_slots = vec![
            PageSlot {
                page_idx: EMPTY_PAGE,
                words: None,
            };
            new_cap
        ];
        for slot in self.slots.drain(..) {
            if slot.page_idx != EMPTY_PAGE {
                let mut idx = Self::hash_page(slot.page_idx) & new_mask;
                while new_slots[idx].page_idx != EMPTY_PAGE {
                    idx = (idx + 1) & new_mask;
                }
                new_slots[idx] = slot;
            }
        }
        self.slots = new_slots;
        self.mask = new_mask;
        self.last_page = EMPTY_PAGE;
    }

    #[inline(always)]
    fn find_slot(&self, page_idx: u32) -> Option<usize> {
        if page_idx == self.last_page {
            return Some(self.last_slot);
        }
        let mut idx = Self::hash_page(page_idx) & self.mask;
        loop {
            let k = self.slots[idx].page_idx;
            if k == page_idx {
                return Some(idx);
            }
            if k == EMPTY_PAGE {
                return None;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[inline(always)]
    pub fn read_word(&mut self, word_idx: u32) -> u64 {
        let page_idx = word_idx >> PAGE_SHIFT;
        if let Some(slot_idx) = self.find_slot(page_idx) {
            self.last_page = page_idx;
            self.last_slot = slot_idx;
            let in_page = (word_idx & PAGE_MASK) as usize;
            return self.slots[slot_idx].words.as_ref().unwrap()[in_page];
        }
        0
    }

    #[inline(always)]
    pub fn write_word(&mut self, word_idx: u32, val: u64) {
        let page_idx = word_idx >> PAGE_SHIFT;
        if let Some(slot_idx) = self.find_slot(page_idx) {
            self.last_page = page_idx;
            self.last_slot = slot_idx;
            let in_page = (word_idx & PAGE_MASK) as usize;
            self.slots[slot_idx].words.as_mut().unwrap()[in_page] = val;
            return;
        }
        if val == 0 {
            return;
        }
        if (self.len_pages + 1) * 2 >= self.slots.len() {
            self.grow();
        }
        let mut idx = Self::hash_page(page_idx) & self.mask;
        while self.slots[idx].page_idx != EMPTY_PAGE {
            idx = (idx + 1) & self.mask;
        }
        let mut page = Box::new([0u64; PAGE_WORDS]);
        page[(word_idx & PAGE_MASK) as usize] = val;
        self.slots[idx] = PageSlot {
            page_idx,
            words: Some(page),
        };
        self.len_pages += 1;
        self.last_page = page_idx;
        self.last_slot = idx;
    }

    pub fn allocated_pages(&self) -> usize {
        self.len_pages
    }

    /// Snapshot all non-zero words as a sorted `SparseInitialRam`.
    pub fn to_sparse_initial_ram(&self) -> SparseInitialRam {
        let mut entries = Vec::new();
        for slot in &self.slots {
            if slot.page_idx != EMPTY_PAGE {
                let base = slot.page_idx << PAGE_SHIFT;
                if let Some(ref words) = slot.words {
                    for (i, &w) in words.iter().enumerate() {
                        if w != 0 {
                            entries.push((base | (i as u32), w));
                        }
                    }
                }
            }
        }
        entries.sort_unstable_by_key(|&(k, _)| k);
        SparseInitialRam { entries }
    }
}

impl Default for PagedRam {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::mle_eval;

    #[test]
    fn sparse_initial_ram_mle_matches_28bit_direct_and_paged_ram() {
        let r_bit: Vec<Gf128> = (0..6).map(|i| Gf128(100 + i * 7)).collect();
        let eq_bit = eq_table(&r_bit);
        let bit_lut = ByteBitLut::from_weights(&eq_bit);
        let r_k: Vec<Gf128> = (0..28).map(|i| Gf128(1000 + i * 13)).collect();

        // Populate high 28-bit sparse addresses near 2 GiB boundary!
        let mut pairs = vec![
            (0u32, 0x1122_3344_5566_7788u64),
            (13u32, 0xdead_beef_cafe_babeu64),
            ((1u32 << 24) - 1, 0x0102_0304_0506_0708u64),
            ((1u32 << 28) - 1, 0xffff_0000_aaaa_5555u64),
        ];
        // Direct MLE sum without allocating 2^28 elements
        let expected: Gf128 = pairs
            .iter()
            .map(|&(idx, w)| {
                let mut prod = Gf128::ONE;
                for b in 0..28 {
                    let bit = ((idx >> b) & 1) != 0;
                    prod *= if bit { r_k[b] } else { Gf128::ONE + r_k[b] };
                }
                let mut w_bits = [Gf128::ZERO; 64];
                for b in 0..64 {
                    if ((w >> b) & 1) != 0 {
                        w_bits[b] = Gf128::ONE;
                    }
                }
                prod * mle_eval(&w_bits, &r_bit)
            })
            .fold(Gf128::ZERO, |a, b| a + b);

        let sp = SparseInitialRam::from_pairs(pairs.drain(..));
        assert!(sp.validate(28).is_ok());
        assert!(sp.validate(24).is_err());
        assert_eq!(sp.eval_mle(&bit_lut, &r_k), expected);

        let mut paged = PagedRam::from_initial(&sp);
        assert_eq!(paged.read_word(0), 0x1122_3344_5566_7788);
        assert_eq!(paged.read_word((1u32 << 28) - 1), 0xffff_0000_aaaa_5555);
        assert_eq!(paged.read_word(1 << 20), 0);
        paged.write_word(1 << 20, 99);
        assert_eq!(paged.read_word(1 << 20), 99);
    }
}
