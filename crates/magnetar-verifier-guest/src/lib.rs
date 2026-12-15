//! Zero-dependency `#![no_std]` recursive verifier & 2-to-1 continuation aggregator
//! designed to run inside MagnetarVM (Phase 5B).
//!
//! Uses MagnetarVM's native precompile syscalls when compiled for `riscv64`:
//! - `SYS_SHA256_COMPRESS = 0x0101` for SHA-256 hashing & Fiat-Shamir `GuestTranscript`
//! - `SYS_GF128_MUL = 0x0103` for `GF(2^128)` arithmetic & compact sum-check verification
//! - `SYS_EXIT = 93` for halting
//!
//! On host targets (`not(target_arch = "riscv64")`), identical reference fallbacks allow
//! differential verification against `magnetar-fast::{Transcript, Gf128, verify_sumcheck}`
//! without `alloc` or `std`.

#![no_std]

pub const SYS_EXIT: usize = 93;
pub const SYS_SHA256_COMPRESS: usize = 0x0101;
pub const SYS_GF128_MUL: usize = 0x0103;

/// Invoke `SYS_SHA256_COMPRESS`: compresses one 64-byte big-endian block into 8 `u32` state words.
#[inline]
pub fn sys_sha256_compress(state: &mut [u32; 8], block: &[u8; 64]) {
    #[cfg(target_arch = "riscv64")]
    unsafe {
        core::arch::asm!(
            "ecall",
            in("a0") state.as_mut_ptr(),
            in("a1") block.as_ptr(),
            in("a7") SYS_SHA256_COMPRESS,
            options(nostack),
        );
    }
    #[cfg(not(target_arch = "riscv64"))]
    {
        host_sha256_compress(state, block);
    }
}

/// Invoke `SYS_GF128_MUL`: computes `*a = (*a) * (*b)` in `F_2[X] / (X^128 + X^7 + X^2 + X + 1)`.
#[inline]
pub fn sys_gf128_mul(a: &mut [u64; 2], b: &[u64; 2]) {
    #[cfg(target_arch = "riscv64")]
    unsafe {
        core::arch::asm!(
            "ecall",
            in("a0") a.as_mut_ptr(),
            in("a1") b.as_ptr(),
            in("a7") SYS_GF128_MUL,
            options(nostack),
        );
    }
    #[cfg(not(target_arch = "riscv64"))]
    {
        let lhs = (a[0] as u128) | ((a[1] as u128) << 64);
        let rhs = (b[0] as u128) | ((b[1] as u128) << 64);
        let prod = host_gf128_mul(lhs, rhs);
        a[0] = prod as u64;
        a[1] = (prod >> 64) as u64;
    }
}

/// Halt the MagnetarVM guest cleanly.
#[inline]
pub fn sys_exit(code: usize) -> ! {
    #[cfg(target_arch = "riscv64")]
    unsafe {
        core::arch::asm!(
            "ecall",
            in("a0") code,
            in("a7") SYS_EXIT,
            options(noreturn),
        );
    }
    #[cfg(not(target_arch = "riscv64"))]
    {
        let _ = code;
        loop {
            core::hint::spin_loop();
        }
    }
}

#[cfg(not(target_arch = "riscv64"))]
#[inline]
fn host_gf128_mul(a: u128, b: u128) -> u128 {
    let mut x = a;
    let mut r = 0u128;
    for i in 0..128 {
        if ((b >> i) & 1) != 0 {
            r ^= x;
        }
        let carry = (x >> 127) & 1;
        x <<= 1;
        if carry != 0 {
            x ^= 0x87;
        }
    }
    r
}

#[cfg(not(target_arch = "riscv64"))]
fn host_sha256_compress(state: &mut [u32; 8], block: &[u8; 64]) {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut w = [0u32; 64];
    for (i, wi) in w[..16].iter_mut().enumerate() {
        let off = i * 4;
        *wi = u32::from_be_bytes([block[off], block[off + 1], block[off + 2], block[off + 3]]);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let t1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(K[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let t2 = s0.wrapping_add(maj);
        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(t1);
        d = c;
        c = b;
        b = a;
        a = t1.wrapping_add(t2);
    }
    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

/// Guest `GF(2^128)` element stored as two little-endian `u64` limbs (matching `SYS_GF128_MUL` ABI).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GuestGf128(pub [u64; 2]);

impl GuestGf128 {
    pub const ZERO: Self = Self([0, 0]);
    pub const ONE: Self = Self([1, 0]);

    #[inline]
    pub const fn from_u128(v: u128) -> Self {
        Self([v as u64, (v >> 64) as u64])
    }

    #[inline]
    pub const fn to_u128(self) -> u128 {
        (self.0[0] as u128) | ((self.0[1] as u128) << 64)
    }

    #[inline]
    pub fn from_le_bytes(b: [u8; 16]) -> Self {
        Self([
            u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
            u64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]),
        ])
    }

    #[inline]
    pub fn to_le_bytes(self) -> [u8; 16] {
        let lo = self.0[0].to_le_bytes();
        let hi = self.0[1].to_le_bytes();
        [
            lo[0], lo[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7], hi[0], hi[1], hi[2], hi[3],
            hi[4], hi[5], hi[6], hi[7],
        ]
    }

    #[inline]
    pub fn add(self, rhs: Self) -> Self {
        Self([self.0[0] ^ rhs.0[0], self.0[1] ^ rhs.0[1]])
    }

    #[inline]
    pub fn mul(self, rhs: Self) -> Self {
        let mut out = self.0;
        sys_gf128_mul(&mut out, &rhs.0);
        Self(out)
    }

    #[inline]
    pub fn square(self) -> Self {
        self.mul(self)
    }
}

/// Zero-allocation incremental SHA-256 hasher powered by `SYS_SHA256_COMPRESS`.
#[derive(Clone)]
pub struct GuestSha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bytes: u64,
}

impl Default for GuestSha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl GuestSha256 {
    const IV: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    pub const fn new() -> Self {
        Self {
            state: Self::IV,
            buf: [0u8; 64],
            buf_len: 0,
            total_bytes: 0,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                sys_sha256_compress(&mut self.state, &self.buf);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut blk = [0u8; 64];
            blk.copy_from_slice(&data[..64]);
            sys_sha256_compress(&mut self.state, &blk);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let total_bits = self.total_bytes.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            for b in &mut self.buf[self.buf_len..64] {
                *b = 0;
            }
            sys_sha256_compress(&mut self.state, &self.buf);
            self.buf_len = 0;
        }
        for b in &mut self.buf[self.buf_len..56] {
            *b = 0;
        }
        self.buf[56..64].copy_from_slice(&total_bits.to_be_bytes());
        sys_sha256_compress(&mut self.state, &self.buf);

        let mut out = [0u8; 32];
        for (i, &w) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
        out
    }
}

/// Exact SHA-256 Fiat-Shamir transcript matching `magnetar_fast::transcript::Transcript`
/// byte-for-byte in `#![no_std]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GuestTranscript {
    pub state: [u8; 32],
    pub counter: u64,
}

impl GuestTranscript {
    pub fn new(domain: &[u8]) -> Self {
        let mut h = GuestSha256::new();
        h.update(b"magnetar-v1-transcript:");
        h.update(&(domain.len() as u64).to_le_bytes());
        h.update(domain);
        Self {
            state: h.finalize(),
            counter: 0,
        }
    }

    pub fn absorb_bytes(&mut self, label: &[u8], data: &[u8]) {
        let mut h = GuestSha256::new();
        h.update(&self.state);
        h.update(&[0x01]);
        h.update(&self.counter.to_le_bytes());
        h.update(&(label.len() as u32).to_le_bytes());
        h.update(label);
        h.update(&(data.len() as u64).to_le_bytes());
        h.update(data);
        self.state = h.finalize();
        self.counter = 0;
    }

    pub fn absorb_u64(&mut self, label: &[u8], value: u64) {
        self.absorb_bytes(label, &value.to_le_bytes());
    }

    pub fn absorb_hash(&mut self, label: &[u8], hash: &[u8; 32]) {
        self.absorb_bytes(label, hash);
    }

    pub fn absorb_gf128(&mut self, label: &[u8], elem: GuestGf128) {
        self.absorb_bytes(label, &elem.to_le_bytes());
    }

    pub fn absorb_gf128_slice(&mut self, label: &[u8], elems: &[GuestGf128]) {
        let mut h = GuestSha256::new();
        h.update(&self.state);
        h.update(&[0x01]);
        h.update(&self.counter.to_le_bytes());
        h.update(&(label.len() as u32).to_le_bytes());
        h.update(label);
        let byte_len = (elems.len() * 16) as u64;
        h.update(&byte_len.to_le_bytes());
        for &e in elems {
            h.update(&e.to_le_bytes());
        }
        self.state = h.finalize();
        self.counter = 0;
    }

    fn squeeze_block(&mut self) -> [u8; 32] {
        let mut h = GuestSha256::new();
        h.update(&self.state);
        h.update(&[0x02]);
        h.update(&self.counter.to_le_bytes());
        self.counter += 1;
        h.finalize()
    }

    pub fn challenge_gf128(&mut self) -> GuestGf128 {
        let blk = self.squeeze_block();
        GuestGf128::from_le_bytes([
            blk[0], blk[1], blk[2], blk[3], blk[4], blk[5], blk[6], blk[7], blk[8], blk[9],
            blk[10], blk[11], blk[12], blk[13], blk[14], blk[15],
        ])
    }
}

/// Compact degree-`d` (`d <= 4`) Char-2 sum-check round `[c_0, c_2, ..., c_d]`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GuestRoundPoly {
    pub degree: usize,
    pub coeffs: [GuestGf128; 4],
}

impl GuestRoundPoly {
    /// Reconstruct `c_1 = claim + sum_{k=2..=d} c_k` and evaluate `p(r)` via Horner's rule.
    pub fn eval_at(&self, claim: GuestGf128, r: GuestGf128) -> GuestGf128 {
        let d = self.degree;
        if d == 0 {
            return claim;
        }
        let c0 = self.coeffs[0];
        let mut c1 = claim;
        for &ck in &self.coeffs[1..d] {
            c1 = c1.add(ck);
        }
        let mut acc = GuestGf128::ZERO;
        let mut idx = d;
        while idx > 1 {
            idx -= 1;
            acc = acc.mul(r).add(self.coeffs[idx]);
        }
        c0.add(r.mul(c1.add(r.mul(acc))))
    }
}

/// Verify compact Char-2 sum-check rounds matching `magnetar_fast::sumcheck::verify_sumcheck`.
///
/// Updates `transcript` and fills `challenges_out[..rounds.len()]`, returning the final claim
/// `p_{n-1}(r_{n-1})`.
pub fn verify_sumcheck_compact(
    rounds: &[GuestRoundPoly],
    initial_claim: GuestGf128,
    max_degree: usize,
    transcript: &mut GuestTranscript,
    challenges_out: &mut [GuestGf128],
) -> Result<GuestGf128, &'static str> {
    if max_degree == 0 || max_degree > 4 || challenges_out.len() < rounds.len() {
        return Err("invalid sumcheck parameters");
    }
    let mut claim = initial_claim;
    for (idx, round) in rounds.iter().enumerate() {
        if round.degree != max_degree {
            return Err("round degree mismatch");
        }
        transcript.absorb_gf128_slice(b"sc-round", &round.coeffs[..round.degree]);
        let r = transcript.challenge_gf128();
        claim = round.eval_at(claim, r);
        challenges_out[idx] = r;
    }
    Ok(claim)
}

/// Fixed-size boundary state of a proven execution span (leaf segment or aggregated tree node).
/// Notice: `start_regs_hash` and `end_regs_hash` SHA-256 commit all 64 `u64` virtual registers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecursionNodeDigest {
    pub program_digest: [u8; 32],
    pub ram_digest: [u8; 32],
    pub seg_start: u64,
    pub seg_end: u64,
    pub start_mpc: u16,
    pub final_mpc: u16,
    pub next_mpc: u16,
    pub start_regs_hash: [u8; 32],
    pub end_regs_hash: [u8; 32],
    pub claim_acc: GuestGf128,
    pub state_hash: [u8; 32],
}

/// Canonical SHA-256 hash of a 64-register array matching `SegmentBoundary`.
pub fn hash_virtual_regs(regs: &[u64; 64]) -> [u8; 32] {
    let mut h = GuestSha256::new();
    h.update(b"magnetar-regs64-v1");
    for &r in regs {
        h.update(&r.to_le_bytes());
    }
    h.finalize()
}

impl RecursionNodeDigest {
    /// Compute canonical node state commitment `H(program, ram, span, mpc, regs_hashes, claim_acc)`.
    pub fn compute_state_hash(&self) -> [u8; 32] {
        let mut h = GuestSha256::new();
        h.update(b"magnetar-recursion-node-v1");
        h.update(&self.program_digest);
        h.update(&self.ram_digest);
        h.update(&self.seg_start.to_le_bytes());
        h.update(&self.seg_end.to_le_bytes());
        h.update(&self.start_mpc.to_le_bytes());
        h.update(&self.final_mpc.to_le_bytes());
        h.update(&self.next_mpc.to_le_bytes());
        h.update(&self.start_regs_hash);
        h.update(&self.end_regs_hash);
        h.update(&self.claim_acc.to_le_bytes());
        h.finalize()
    }

    pub fn from_boundary_parts(
        program_digest: [u8; 32],
        ram_digest: [u8; 32],
        seg_start: u64,
        seg_end: u64,
        start_mpc: u16,
        final_mpc: u16,
        next_mpc: u16,
        start_regs_hash: [u8; 32],
        end_regs_hash: [u8; 32],
        claim_acc: GuestGf128,
    ) -> Self {
        let mut node = Self {
            program_digest,
            ram_digest,
            seg_start,
            seg_end,
            start_mpc,
            final_mpc,
            next_mpc,
            start_regs_hash,
            end_regs_hash,
            claim_acc,
            state_hash: [0u8; 32],
        };
        node.state_hash = node.compute_state_hash();
        node
    }
}

/// Witness verifying the transition + boundary sumcheck between `left` (`[a, b)`) and
/// `right` (`[b, c)`) during 2-to-1 recursive aggregation.
pub struct RecursiveJoinWitness<'a> {
    pub join_claim: GuestGf128,
    pub max_degree: usize,
    pub sumcheck_rounds: &'a [GuestRoundPoly],
    pub left_leaf_eval: GuestGf128,
    pub right_leaf_eval: GuestGf128,
}

/// Recursively aggregate two sequential verified MagnetarVM spans `left` and `right`
/// inside `#![no_std]` guest logic using `SYS_SHA256_COMPRESS` & `SYS_GF128_MUL`.
///
/// Checks:
/// 1. Integrity of both child `state_hash` digests.
/// 2. Matching `program_digest` and `ram_digest`, and contiguous segment interval `[a, b)` + `[b, c)`.
/// 3. Exact boundary continuity: `left.next_mpc == right.start_mpc` and
///    `left.end_regs_hash == right.start_regs_hash`.
/// 4. Compact degree-`d` Char-2 sum-check over a deterministic `GuestTranscript` binding
///    both child digests (`final_claim == left_leaf_eval * right_leaf_eval`) and folds both
///    child claim accumulators via transcript challenge `alpha`.
pub fn aggregate_two_segments(
    left: &RecursionNodeDigest,
    right: &RecursionNodeDigest,
    witness: &RecursiveJoinWitness<'_>,
) -> Result<RecursionNodeDigest, &'static str> {
    if left.state_hash != left.compute_state_hash() {
        return Err("left state_hash invalid");
    }
    if right.state_hash != right.compute_state_hash() {
        return Err("right state_hash invalid");
    }
    if left.program_digest != right.program_digest {
        return Err("program_digest mismatch");
    }
    if left.ram_digest != right.ram_digest {
        return Err("ram_digest mismatch");
    }
    if left.seg_end <= left.seg_start || left.seg_end != right.seg_start || right.seg_end <= right.seg_start {
        return Err("non-contiguous segment range");
    }
    if left.next_mpc != right.start_mpc {
        return Err("control-flow next_mpc != start_mpc");
    }
    if left.end_regs_hash != right.start_regs_hash {
        return Err("register state continuity mismatch");
    }

    let mut tr = GuestTranscript::new(b"magnetar-recursive-join-v1");
    tr.absorb_hash(b"left-state", &left.state_hash);
    tr.absorb_hash(b"right-state", &right.state_hash);
    tr.absorb_gf128(b"left-acc", left.claim_acc);
    tr.absorb_gf128(b"right-acc", right.claim_acc);
    tr.absorb_gf128(b"join-claim", witness.join_claim);

    let mut chals = [GuestGf128::ZERO; 32];
    if witness.sumcheck_rounds.len() > chals.len() {
        return Err("too many sumcheck rounds");
    }
    let final_eval = verify_sumcheck_compact(
        witness.sumcheck_rounds,
        witness.join_claim,
        witness.max_degree,
        &mut tr,
        &mut chals,
    )?;
    let expected = witness.left_leaf_eval.mul(witness.right_leaf_eval);
    if final_eval != expected {
        return Err("sumcheck final evaluation mismatch");
    }

    tr.absorb_gf128(b"leaf-l", witness.left_leaf_eval);
    tr.absorb_gf128(b"leaf-r", witness.right_leaf_eval);
    let alpha = tr.challenge_gf128();
    let alpha2 = alpha.square();
    let combined_acc = left
        .claim_acc
        .add(alpha.mul(right.claim_acc))
        .add(alpha2.mul(final_eval));

    Ok(RecursionNodeDigest::from_boundary_parts(
        left.program_digest,
        left.ram_digest,
        left.seg_start,
        right.seg_end,
        left.start_mpc,
        right.final_mpc,
        right.next_mpc,
        left.start_regs_hash,
        right.end_regs_hash,
        combined_acc,
    ))
}
