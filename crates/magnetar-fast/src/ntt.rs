//! Fast binary additive NTT (Lin–Chung–Han / Novel Polynomial Basis) over `Gf128`.
//!
//! Uses the standard `F_2`-basis `v_j = X^j` (`Gf128(1 << j)`).
//!
//! For message length `M = 2^m` and block length `N = 2^n` (rate `1/4` => `n = m + 2`):
//! - Vanishing polynomials: `s_0(Y) = Y`, `s_j(Y) = s_{j-1}(Y) * (s_{j-1}(Y) + s_{j-1}(v_{j-1}))`.
//! - Normalized basis polynomials: `s_hat_j(Y) = s_j(Y) / s_j(v_j)`, so `s_hat_j(v_j) = 1`.
//! - Novel polynomial basis: `X_i(Y) = prod_{j=0}^{m-1} (s_hat_j(Y))^{i_j}`.
//! - Non-systematic RS encoding of `c[0..M]` at domain point `omega_q = Gf128(q)` (`q in 0..N`):
//!   `Enc(c)[q] = sum_{i=0}^{M-1} c[i] * X_i(omega_q)`.
//! - Crucially, generator row `q` factors as a rank-1 tensor product:
//!   `G[q, i] = prod_{j=0}^{m-1} (1, s_hat_j(omega_q))[i_j]`.

use crate::field::{FixedGf128, Gf128};

/// Precomputed subspace polynomials and twiddle steps for non-systematic
/// Reed–Solomon encoding from `2^log_msg` to `2^log_block` elements over `Gf128`.
#[derive(Clone, Debug)]
pub struct BinaryRsCode {
    pub log_msg: usize,
    pub log_block: usize,
    /// `sk_vk[j] = s_j(v_j)` for `j in 0..log_msg`.
    pub sk_vk: Vec<Gf128>,
    /// `inv_sk_vk[j] = s_j(v_j)^(-1)` for `j in 0..log_msg`.
    pub inv_sk_vk: Vec<Gf128>,
    /// For each layer `k in 0..log_msg` and bit `t in 0..(log_block - k - 1)`:
    /// `basis_eval[k][t] = s_hat_k(v_{k + 1 + t})`.
    basis_eval: Vec<Vec<Gf128>>,
    /// Gray/increment XOR steps: `xor_step[k][tz] = XOR_{t=0..=tz} basis_eval[k][t]`.
    xor_step: Vec<Vec<Gf128>>,
}

impl BinaryRsCode {
    pub fn new(log_msg: usize, log_block: usize) -> Self {
        assert!(log_block >= log_msg);
        assert!(log_block <= 30);

        // Compute `s_j(v_b)` for `j in 0..=log_msg` and `b in 0..log_block`
        // using the recurrence `s_j(y) = s_{j-1}(y) * (s_{j-1}(y) + s_{j-1}(v_{j-1}))`.
        let mut s_vals: Vec<Gf128> = (0..log_block).map(|b| Gf128(1u128 << b)).collect();
        let mut sk_vk = Vec::with_capacity(log_msg);
        let mut inv_sk_vk = Vec::with_capacity(log_msg);
        let mut basis_eval = Vec::with_capacity(log_msg);
        let mut xor_step = Vec::with_capacity(log_msg);

        for k in 0..log_msg {
            let pivot = s_vals[k];
            let inv_pivot = pivot.inv().expect("basis vector outside subspace");
            sk_vk.push(pivot);
            inv_sk_vk.push(inv_pivot);

            let num_hi = log_block - k - 1;
            let mut layer_basis = Vec::with_capacity(num_hi);
            for t in 0..num_hi {
                layer_basis.push(s_vals[k + 1 + t] * inv_pivot);
            }
            let mut layer_xor = Vec::with_capacity(num_hi);
            let mut acc = Gf128::ZERO;
            for &v in &layer_basis {
                acc += v;
                layer_xor.push(acc);
            }
            basis_eval.push(layer_basis);
            xor_step.push(layer_xor);

            // Advance `s_vals` from `s_k` to `s_{k+1}` for all `b > k`.
            for b in (k + 1)..log_block {
                let v = s_vals[b];
                s_vals[b] = v * (v + pivot);
            }
        }

        Self {
            log_msg,
            log_block,
            sk_vk,
            inv_sk_vk,
            basis_eval,
            xor_step,
        }
    }

    #[inline]
    pub fn msg_len(&self) -> usize {
        1usize << self.log_msg
    }

    #[inline]
    pub fn block_len(&self) -> usize {
        1usize << self.log_block
    }

    /// Flatten `basis_eval[k][t]` into split `(lo, hi)` `30 * 30` arrays for CUDA constant memory.
    #[cfg(feature = "cuda")]
    pub(crate) fn basis_eval_split_u64(&self) -> (Vec<u64>, Vec<u64>) {
        let mut lo = vec![0u64; 30 * 30];
        let mut hi = vec![0u64; 30 * 30];
        for (k, row) in self.basis_eval.iter().enumerate() {
            for (t, &v) in row.iter().enumerate() {
                lo[k * 30 + t] = v.0 as u64;
                hi[k * 30 + t] = (v.0 >> 64) as u64;
            }
        }
        (lo, hi)
    }

    /// Compute the `log_msg` normalized subspace evaluations
    /// `a[j] = s_hat_j(omega_q)` for query index `q in 0..block_len()`.
    #[inline]
    pub fn subspace_evals(&self, q: usize) -> Vec<Gf128> {
        let mut out = Vec::with_capacity(self.log_msg);
        let mut t = Gf128(q as u128);
        for j in 0..self.log_msg {
            out.push(t * self.inv_sk_vk[j]);
            t = t * (t + self.sk_vk[j]);
        }
        out
    }

    /// Encode a single message slice `msg` (len `2^log_msg`) into `out` (len `2^log_block`)
    /// using the non-systematic additive NTT.
    ///
    /// Notice: because `msg` is zero in indices `>= 2^log_msg`, the top
    /// `log_block - log_msg` layers simply replicate `msg` across the
    /// `2^(log_block - log_msg)` cosets, and then each coset runs an independent
    /// in-place `log_msg`-layer additive NTT with its shifted twiddle offset!
    pub fn encode_into(&self, msg: &[Gf128], out: &mut [Gf128]) {
        let m = self.msg_len();
        let n = self.block_len();
        debug_assert_eq!(msg.len(), m);
        debug_assert_eq!(out.len(), n);

        let num_cosets = n / m;
        for c in 0..num_cosets {
            out[c * m..(c + 1) * m].copy_from_slice(msg);
        }

        if self.log_msg == 0 {
            return;
        }

        // Run each coset independently so working set fits in L2/L3 cache!
        for c in 0..num_cosets {
            let coset_slice = &mut out[c * m..(c + 1) * m];
            self.ntt_coset_in_place(coset_slice, c);
        }
    }

    /// Run additive NTT on all cosets in-place assuming each coset `c * M .. (c+1) * M`
    /// already holds a copy of `msg[0..M]`. Zero extra memory allocation!
    pub fn encode_replicated_in_place(&self, out: &mut [Gf128]) {
        let m = self.msg_len();
        let n = self.block_len();
        debug_assert_eq!(out.len(), n);
        if self.log_msg == 0 {
            return;
        }
        let num_cosets = n / m;
        for c in 0..num_cosets {
            let coset = &mut out[c * m..(c + 1) * m];
            self.ntt_coset_in_place(coset, c);
        }
    }

    /// Run the `log_msg`-layer additive NTT in-place on coset `coset_idx`.
    #[inline]
    pub fn ntt_coset_slice(&self, buf: &mut [Gf128], coset_idx: usize) {
        if self.log_msg == 0 {
            return;
        }
        self.ntt_coset_in_place(buf, coset_idx);
    }

    /// Query-pruned `log_msg`-layer additive NTT on coset `coset_idx`:
    /// computes exact codeword values at all `q in sorted_local_queries` (`0 <= q < msg_len()`,
    /// sorted ascending) while skipping every cache/leaf subtree that contains zero queries!
    pub fn ntt_coset_pruned_queries(
        &self,
        buf: &mut [Gf128],
        coset_idx: usize,
        sorted_local_queries: &[usize],
    ) {
        if self.log_msg == 0 || sorted_local_queries.is_empty() {
            return;
        }
        let m = self.msg_len();
        debug_assert_eq!(buf.len(), m);

        const L2_THRESHOLD: usize = 65_536;
        const L1_THRESHOLD: usize = 4_096;

        for k in (0..self.log_msg).rev() {
            let half = 1usize << k;
            let step = half << 1;
            let num_blocks = m >> (k + 1);
            let base_block = coset_idx << (self.log_msg - k - 1);
            if step <= L1_THRESHOLD {
                self.dispatch_pruned_l1_blocks(buf, k, base_block, sorted_local_queries);
                return;
            }
            if step <= L2_THRESHOLD {
                let mut q_idx = 0usize;
                let nq = sorted_local_queries.len();
                for b in 0..num_blocks {
                    let end_pos = (b + 1) * step;
                    if q_idx >= nq || sorted_local_queries[q_idx] >= end_pos {
                        continue;
                    }
                    let q_start = q_idx;
                    while q_idx < nq && sorted_local_queries[q_idx] < end_pos {
                        q_idx += 1;
                    }
                    self.ntt_l2_block_pruned(
                        &mut buf[b * step..end_pos],
                        k,
                        base_block + b,
                        b * step,
                        &sorted_local_queries[q_start..q_idx],
                    );
                }
                return;
            }
            let mut lambda = self.eval_twiddle(k, base_block);
            let xor_steps = &self.xor_step[k];
            for b in 0..num_blocks {
                let block = &mut buf[b * step..(b + 1) * step];
                let (u, w) = block.split_at_mut(half);
                Gf128::ntt_butterfly_slice(u, w, lambda);
                if b + 1 < num_blocks {
                    let next_idx = base_block + b + 1;
                    let tz = next_idx.trailing_zeros() as usize;
                    lambda += xor_steps[tz];
                }
            }
        }
    }

    fn ntt_l2_block_pruned(
        &self,
        buf: &mut [Gf128],
        top_k: usize,
        top_block_idx: usize,
        global_offset: usize,
        queries: &[usize],
    ) {
        const L1_THRESHOLD: usize = 4_096;
        for k in (0..=top_k).rev() {
            let half = 1usize << k;
            let step = half << 1;
            let local_blocks = buf.len() >> (k + 1);
            let base_block = top_block_idx << (top_k - k);
            if step <= L1_THRESHOLD {
                let mut q_idx = 0usize;
                let nq = queries.len();
                for b in 0..local_blocks {
                    let sub_off = global_offset + b * step;
                    let sub_end = sub_off + step;
                    if q_idx >= nq || queries[q_idx] >= sub_end {
                        continue;
                    }
                    let q_start = q_idx;
                    while q_idx < nq && queries[q_idx] < sub_end {
                        q_idx += 1;
                    }
                    self.ntt_l1_block_pruned(
                        &mut buf[b * step..(b + 1) * step],
                        k,
                        base_block + b,
                        sub_off,
                        &queries[q_start..q_idx],
                    );
                }
                return;
            }
            let mut lambda = self.eval_twiddle(k, base_block);
            let xor_steps = &self.xor_step[k];
            for b in 0..local_blocks {
                let block = &mut buf[b * step..(b + 1) * step];
                let (u, w) = block.split_at_mut(half);
                Gf128::ntt_butterfly_slice(u, w, lambda);
                if b + 1 < local_blocks {
                    let next_idx = base_block + b + 1;
                    let tz = next_idx.trailing_zeros() as usize;
                    lambda += xor_steps[tz];
                }
            }
        }
    }

    fn dispatch_pruned_l1_blocks(
        &self,
        buf: &mut [Gf128],
        k: usize,
        base_block: usize,
        queries: &[usize],
    ) {
        let step = 1usize << (k + 1);
        let num_blocks = buf.len() >> (k + 1);
        let mut q_idx = 0usize;
        let nq = queries.len();
        for b in 0..num_blocks {
            let sub_off = b * step;
            let sub_end = sub_off + step;
            if q_idx >= nq || queries[q_idx] >= sub_end {
                continue;
            }
            let q_start = q_idx;
            while q_idx < nq && queries[q_idx] < sub_end {
                q_idx += 1;
            }
            self.ntt_l1_block_pruned(
                &mut buf[sub_off..sub_end],
                k,
                base_block + b,
                sub_off,
                &queries[q_start..q_idx],
            );
        }
    }

    fn ntt_l1_block_pruned(
        &self,
        buf: &mut [Gf128],
        top_k: usize,
        top_block_idx: usize,
        global_offset: usize,
        queries: &[usize],
    ) {
        // Prune again at 64-element sub-blocks (`k == 5`) and 16-element Radix-16 leaves (`k == 3`)!
        for k in (0..=top_k).rev() {
            let half = 1usize << k;
            let step = half << 1;
            let local_blocks = buf.len() >> (k + 1);
            let base_block = top_block_idx << (top_k - k);
            if k == 5 && top_k > 5 {
                let mut q_idx = 0usize;
                let nq = queries.len();
                for b in 0..local_blocks {
                    let sub_off = global_offset + b * 64;
                    let sub_end = sub_off + 64;
                    if q_idx >= nq || queries[q_idx] >= sub_end {
                        continue;
                    }
                    let q_start = q_idx;
                    while q_idx < nq && queries[q_idx] < sub_end {
                        q_idx += 1;
                    }
                    self.ntt_l1_block_pruned(
                        &mut buf[b * 64..(b + 1) * 64],
                        5,
                        base_block + b,
                        sub_off,
                        &queries[q_start..q_idx],
                    );
                }
                return;
            }
            if k == 3 {
                let mut q_idx = 0usize;
                let nq = queries.len();
                for b in 0..local_blocks {
                    let sub_off = global_offset + b * 16;
                    let sub_end = sub_off + 16;
                    if q_idx >= nq || queries[q_idx] >= sub_end {
                        continue;
                    }
                    while q_idx < nq && queries[q_idx] < sub_end {
                        q_idx += 1;
                    }
                    self.ntt_radix16_single_block(&mut buf[b * 16..(b + 1) * 16], base_block + b);
                }
                return;
            }
            let mut lambda = self.eval_twiddle(k, base_block);
            let xor_steps = &self.xor_step[k];
            for b in 0..local_blocks {
                let block = &mut buf[b * step..(b + 1) * step];
                let (u, w) = block.split_at_mut(half);
                Gf128::ntt_butterfly_slice(u, w, lambda);
                if b + 1 < local_blocks {
                    let next_idx = base_block + b + 1;
                    let tz = next_idx.trailing_zeros() as usize;
                    lambda += xor_steps[tz];
                }
            }
        }
    }

    /// Run the `log_msg`-layer additive NTT in-place on coset `coset_idx`
    /// (covering indices `[coset_idx * M .. (coset_idx + 1) * M)`).
    ///
    /// Uses two-level cache blocking:
    /// - L2 block (`65536` elems = 1 MiB): cuts DRAM passes at 2^22 from 8 down to 3!
    /// - L1 block (`4096` elems = 64 KiB): fits cleanly inside Apple Silicon L1D cache!
    fn ntt_coset_in_place(&self, buf: &mut [Gf128], coset_idx: usize) {
        let m = self.msg_len();
        debug_assert_eq!(buf.len(), m);

        const L2_THRESHOLD: usize = 65_536; // 1 MiB -> fits per-core L2 slice!
        const L1_THRESHOLD: usize = 4_096; // 64 KiB -> fits L1D cache!

        for k in (0..self.log_msg).rev() {
            let half = 1usize << k;
            let step = half << 1;
            let num_blocks = m >> (k + 1);
            let base_block = coset_idx << (self.log_msg - k - 1);
            if step <= L1_THRESHOLD {
                for b in 0..num_blocks {
                    self.ntt_l1_block(&mut buf[b * step..(b + 1) * step], k, base_block + b);
                }
                return;
            }
            if step <= L2_THRESHOLD {
                for b in 0..num_blocks {
                    self.ntt_l2_block(&mut buf[b * step..(b + 1) * step], k, base_block + b);
                }
                return;
            }
            let mut lambda = self.eval_twiddle(k, base_block);
            let xor_steps = &self.xor_step[k];
            for b in 0..num_blocks {
                let block = &mut buf[b * step..(b + 1) * step];
                let (u, w) = block.split_at_mut(half);
                Gf128::ntt_butterfly_slice(u, w, lambda);
                if b + 1 < num_blocks {
                    let next_idx = base_block + b + 1;
                    let tz = next_idx.trailing_zeros() as usize;
                    lambda += xor_steps[tz];
                }
            }
        }
    }

    /// Finish layers `top_k` down to `0` on an L2-resident slice (`<= 1 MiB`),
    /// descending into L1-resident blocks (`<= 64 KiB`).
    fn ntt_l2_block(&self, buf: &mut [Gf128], top_k: usize, top_block_idx: usize) {
        const L1_THRESHOLD: usize = 4_096;
        for k in (0..=top_k).rev() {
            let half = 1usize << k;
            let step = half << 1;
            let local_blocks = buf.len() >> (k + 1);
            let base_block = top_block_idx << (top_k - k);
            if step <= L1_THRESHOLD {
                for b in 0..local_blocks {
                    self.ntt_l1_block(&mut buf[b * step..(b + 1) * step], k, base_block + b);
                }
                return;
            }
            let mut lambda = self.eval_twiddle(k, base_block);
            let xor_steps = &self.xor_step[k];
            for b in 0..local_blocks {
                let block = &mut buf[b * step..(b + 1) * step];
                let (u, w) = block.split_at_mut(half);
                Gf128::ntt_butterfly_slice(u, w, lambda);
                if b + 1 < local_blocks {
                    let next_idx = base_block + b + 1;
                    let tz = next_idx.trailing_zeros() as usize;
                    lambda += xor_steps[tz];
                }
            }
        }
    }

    /// Finish layers `top_k` down to `0` on a cache-resident slice of length `2^(top_k + 1)`.
    fn ntt_l1_block(&self, buf: &mut [Gf128], top_k: usize, top_block_idx: usize) {
        if top_k >= 3 {
            for k in (4..=top_k).rev() {
                let half = 1usize << k;
                let step = half << 1;
                let local_blocks = buf.len() >> (k + 1);
                let base_block = top_block_idx << (top_k - k);
                let mut lambda = self.eval_twiddle(k, base_block);
                let xor_steps = &self.xor_step[k];
                for b in 0..local_blocks {
                    let block = &mut buf[b * step..(b + 1) * step];
                    let (u, w) = block.split_at_mut(half);
                    Gf128::ntt_butterfly_slice(u, w, lambda);
                    if b + 1 < local_blocks {
                        let next_idx = base_block + b + 1;
                        let tz = next_idx.trailing_zeros() as usize;
                        lambda += xor_steps[tz];
                    }
                }
            }
            let base_b3 = top_block_idx << (top_k - 3);
            self.ntt_radix16_leaves(buf, base_b3);
            return;
        }

        for k in (0..=top_k).rev() {
            let half = 1usize << k;
            let step = half << 1;
            let local_blocks = buf.len() >> (k + 1);
            let base_block = top_block_idx << (top_k - k);
            let mut lambda = self.eval_twiddle(k, base_block);
            let xor_steps = &self.xor_step[k];
            for b in 0..local_blocks {
                let block = &mut buf[b * step..(b + 1) * step];
                let (u, w) = block.split_at_mut(half);
                Gf128::ntt_butterfly_slice(u, w, lambda);
                if b + 1 < local_blocks {
                    let next_idx = base_block + b + 1;
                    let tz = next_idx.trailing_zeros() as usize;
                    lambda += xor_steps[tz];
                }
            }
        }
    }

    /// Fused 4-layer (`k = 3, 2, 1, 0`) Radix-16 leaf kernel on a single 16-element slice.
    #[inline]
    fn ntt_radix16_single_block(&self, block: &mut [Gf128], b3: usize) {
        debug_assert_eq!(block.len(), 16);
        let lam3 = FixedGf128::new(self.eval_twiddle(3, b3));
        let base2 = FixedGf128::new(self.eval_twiddle(2, b3 << 1));
        let base1 = FixedGf128::new(self.eval_twiddle(1, b3 << 2));
        let base0 = FixedGf128::new(self.eval_twiddle(0, b3 << 3));
        let e2_0 = FixedGf128::new(self.basis_eval[2][0]);
        let e1_0 = FixedGf128::new(self.basis_eval[1][0]);
        let e1_1 = FixedGf128::new(self.basis_eval[1][1]);
        let e0_0 = FixedGf128::new(self.basis_eval[0][0]);
        let e0_1 = FixedGf128::new(self.basis_eval[0][1]);
        let e0_2 = FixedGf128::new(self.basis_eval[0][2]);
        ntt_radix16_block_exec(
            block, lam3, base2, base1, base0, e2_0, e1_0, e1_1, e0_0, e0_1, e0_2,
        );
    }

    /// Fused 4-layer (`k = 3, 2, 1, 0`) Radix-16 leaf pass across `buf` (`len = 16 * local_blocks`).
    ///
    /// Loads each 16-element (`256 B`) block ONCE into 16 registers, runs all 4 NTT layers
    /// (32 butterflies) completely in registers using `F_2`-linear `FixedGf128` twiddle updates,
    /// and stores ONCE — eliminating 75% of L1 memory traffic across the bottom 4 layers!
    fn ntt_radix16_leaves(&self, buf: &mut [Gf128], base_b3: usize) {
        let local_blocks = buf.len() >> 4;
        debug_assert_eq!(buf.len(), local_blocks * 16);
        if local_blocks == 0 {
            return;
        }

        let mut lam3 = FixedGf128::new(self.eval_twiddle(3, base_b3));
        let mut base2 = FixedGf128::new(self.eval_twiddle(2, base_b3 << 1));
        let mut base1 = FixedGf128::new(self.eval_twiddle(1, base_b3 << 2));
        let mut base0 = FixedGf128::new(self.eval_twiddle(0, base_b3 << 3));

        let e2_0 = FixedGf128::new(self.basis_eval[2][0]);
        let e1_0 = FixedGf128::new(self.basis_eval[1][0]);
        let e1_1 = FixedGf128::new(self.basis_eval[1][1]);
        let e0_0 = FixedGf128::new(self.basis_eval[0][0]);
        let e0_1 = FixedGf128::new(self.basis_eval[0][1]);
        let e0_2 = FixedGf128::new(self.basis_eval[0][2]);

        let xs3 = &self.xor_step[3];
        let xs2 = &self.xor_step[2];
        let xs1 = &self.xor_step[1];
        let xs0 = &self.xor_step[0];
        let xs2_0 = xs2[0];
        let xs1_1 = xs1[1];
        let xs0_2 = xs0[2];

        for b in 0..local_blocks {
            let block = &mut buf[b * 16..(b + 1) * 16];
            ntt_radix16_block_exec(
                block, lam3, base2, base1, base0, e2_0, e1_0, e1_1, e0_0, e0_1, e0_2,
            );
            if b + 1 < local_blocks {
                let tz = (base_b3 + b + 1).trailing_zeros() as usize;
                lam3 = lam3.xor(FixedGf128::new(xs3[tz]));
                base2 = base2.xor(FixedGf128::new(xs2[tz + 1] + xs2_0));
                base1 = base1.xor(FixedGf128::new(xs1[tz + 2] + xs1_1));
                base0 = base0.xor(FixedGf128::new(xs0[tz + 3] + xs0_2));
            }
        }
    }

    /// Compute `s_hat_k(omega_{block_idx << (k+1)})` via linear combination of `basis_eval[k]`.
    #[inline]
    fn eval_twiddle(&self, k: usize, mut block_idx: usize) -> Gf128 {
        let basis = &self.basis_eval[k];
        let mut acc = Gf128::ZERO;
        let mut t = 0;
        while block_idx != 0 {
            let tz = block_idx.trailing_zeros() as usize;
            t += tz;
            acc += basis[t];
            block_idx >>= tz + 1;
            t += 1;
        }
        acc
    }

    /// Evaluate the codeword at a single query index `q` directly from `msg`
    /// in `O(msg_len)` time (used by the verifier on the small final `yr` vector!).
    pub fn eval_at(&self, msg: &[Gf128], q: usize) -> Gf128 {
        debug_assert_eq!(msg.len(), self.msg_len());
        if self.log_msg == 0 {
            return msg[0];
        }
        let a = self.subspace_evals(q);
        // Compute `<msg, bigotimes_{j=0}^{log_msg-1} (1, a[j])>` in-place.
        let mut cur = msg.to_vec();
        for &aj in &a {
            let half = cur.len() / 2;
            for i in 0..half {
                cur[i] = cur[2 * i] + aj * cur[2 * i + 1];
            }
            cur.truncate(half);
        }
        cur[0]
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn ntt_radix16_block_exec(
    block: &mut [Gf128],
    lam3: FixedGf128,
    base2: FixedGf128,
    base1: FixedGf128,
    base0: FixedGf128,
    e2_0: FixedGf128,
    e1_0: FixedGf128,
    e1_1: FixedGf128,
    e0_0: FixedGf128,
    e0_1: FixedGf128,
    e0_2: FixedGf128,
) {
    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    unsafe {
        ntt_radix16_neon(
            block, lam3, base2, base1, base0, e2_0, e1_0, e1_1, e0_0, e0_1, e0_2,
        );
        return;
    }
    #[cfg(all(target_arch = "aarch64", not(target_feature = "aes")))]
    {
        if std::arch::is_aarch64_feature_detected!("aes") {
            unsafe {
                ntt_radix16_neon(
                    block, lam3, base2, base1, base0, e2_0, e1_0, e1_1, e0_0, e0_1, e0_2,
                );
            }
            return;
        }
    }
    #[allow(unreachable_code)]
    {
        let bfly = |u: &mut Gf128, w: &mut Gf128, f: FixedGf128| {
            let un = *u + f.mul(*w);
            *u = un;
            *w += un;
        };
        let mut v = [Gf128::ZERO; 16];
        v.copy_from_slice(&block[..16]);
        // Layer k = 3
        for i in 0..8 {
            let (l, r) = v.split_at_mut(8);
            bfly(&mut l[i], &mut r[i], lam3);
        }
        // Layer k = 2
        let lam2_1 = base2.xor(e2_0);
        for i in 0..4 {
            let (l, r) = v[0..8].split_at_mut(4);
            bfly(&mut l[i], &mut r[i], base2);
            let (l2, r2) = v[8..16].split_at_mut(4);
            bfly(&mut l2[i], &mut r2[i], lam2_1);
        }
        // Layer k = 1
        let lam1_1 = base1.xor(e1_0);
        let lam1_2 = base1.xor(e1_1);
        let lam1_3 = lam1_1.xor(e1_1);
        let lams1 = [base1, lam1_1, lam1_2, lam1_3];
        for g in 0..4 {
            let sub = &mut v[g * 4..g * 4 + 4];
            let (l, r) = sub.split_at_mut(2);
            bfly(&mut l[0], &mut r[0], lams1[g]);
            bfly(&mut l[1], &mut r[1], lams1[g]);
        }
        // Layer k = 0
        let lam0_1 = base0.xor(e0_0);
        let lam0_2 = base0.xor(e0_1);
        let lam0_3 = lam0_1.xor(e0_1);
        let lam0_4 = base0.xor(e0_2);
        let lam0_5 = lam0_1.xor(e0_2);
        let lam0_6 = lam0_2.xor(e0_2);
        let lam0_7 = lam0_3.xor(e0_2);
        let lams0 = [
            base0, lam0_1, lam0_2, lam0_3, lam0_4, lam0_5, lam0_6, lam0_7,
        ];
        for g in 0..8 {
            let sub = &mut v[g * 2..g * 2 + 2];
            let (l, r) = sub.split_at_mut(1);
            bfly(&mut l[0], &mut r[0], lams0[g]);
        }
        block[..16].copy_from_slice(&v);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,aes")]
#[allow(clippy::too_many_arguments)]
unsafe fn ntt_radix16_neon(
    block: &mut [Gf128],
    lam3: FixedGf128,
    base2: FixedGf128,
    base1: FixedGf128,
    base0: FixedGf128,
    e2_0: FixedGf128,
    e1_0: FixedGf128,
    e1_1: FixedGf128,
    e0_0: FixedGf128,
    e0_1: FixedGf128,
    e0_2: FixedGf128,
) {
    use crate::field::mul_fixed_neon_vec;
    use core::arch::aarch64::*;

    let ptr = block.as_mut_ptr() as *mut u64;
    let poly = vreinterpretq_p64_u64(vdupq_n_u64(0x87));
    let zero = vdupq_n_u8(0);

    macro_rules! bfly {
        ($u:ident, $w:ident, $blo:expr, $bhi:expr) => {{
            let prod = mul_fixed_neon_vec($w, $blo, $bhi, poly, zero);
            $u = veorq_u64($u, prod);
            $w = veorq_u64($w, $u);
        }};
    }

    // Load all 16 elements ONCE into NEON registers v0..v15!
    let mut v0 = vld1q_u64(ptr);
    let mut v1 = vld1q_u64(ptr.add(2));
    let mut v2 = vld1q_u64(ptr.add(4));
    let mut v3 = vld1q_u64(ptr.add(6));
    let mut v4 = vld1q_u64(ptr.add(8));
    let mut v5 = vld1q_u64(ptr.add(10));
    let mut v6 = vld1q_u64(ptr.add(12));
    let mut v7 = vld1q_u64(ptr.add(14));
    let mut v8 = vld1q_u64(ptr.add(16));
    let mut v9 = vld1q_u64(ptr.add(18));
    let mut v10 = vld1q_u64(ptr.add(20));
    let mut v11 = vld1q_u64(ptr.add(22));
    let mut v12 = vld1q_u64(ptr.add(24));
    let mut v13 = vld1q_u64(ptr.add(26));
    let mut v14 = vld1q_u64(ptr.add(28));
    let mut v15 = vld1q_u64(ptr.add(30));

    // Layer k = 3 (stride 8)
    let l3_lo: uint64x2_t = core::mem::transmute(lam3.b_lo);
    let l3_hi: uint64x2_t = core::mem::transmute(lam3.b_hi);
    bfly!(v0, v8, l3_lo, l3_hi);
    bfly!(v1, v9, l3_lo, l3_hi);
    bfly!(v2, v10, l3_lo, l3_hi);
    bfly!(v3, v11, l3_lo, l3_hi);
    bfly!(v4, v12, l3_lo, l3_hi);
    bfly!(v5, v13, l3_lo, l3_hi);
    bfly!(v6, v14, l3_lo, l3_hi);
    bfly!(v7, v15, l3_lo, l3_hi);

    // Layer k = 2 (stride 4)
    let l20_lo: uint64x2_t = core::mem::transmute(base2.b_lo);
    let l20_hi: uint64x2_t = core::mem::transmute(base2.b_hi);
    let e20_lo: uint64x2_t = core::mem::transmute(e2_0.b_lo);
    let e20_hi: uint64x2_t = core::mem::transmute(e2_0.b_hi);
    let l21_lo = veorq_u64(l20_lo, e20_lo);
    let l21_hi = veorq_u64(l20_hi, e20_hi);
    bfly!(v0, v4, l20_lo, l20_hi);
    bfly!(v1, v5, l20_lo, l20_hi);
    bfly!(v2, v6, l20_lo, l20_hi);
    bfly!(v3, v7, l20_lo, l20_hi);
    bfly!(v8, v12, l21_lo, l21_hi);
    bfly!(v9, v13, l21_lo, l21_hi);
    bfly!(v10, v14, l21_lo, l21_hi);
    bfly!(v11, v15, l21_lo, l21_hi);

    // Layer k = 1 (stride 2)
    let l10_lo: uint64x2_t = core::mem::transmute(base1.b_lo);
    let l10_hi: uint64x2_t = core::mem::transmute(base1.b_hi);
    let e10_lo: uint64x2_t = core::mem::transmute(e1_0.b_lo);
    let e10_hi: uint64x2_t = core::mem::transmute(e1_0.b_hi);
    let e11_lo: uint64x2_t = core::mem::transmute(e1_1.b_lo);
    let e11_hi: uint64x2_t = core::mem::transmute(e1_1.b_hi);
    let l11_lo = veorq_u64(l10_lo, e10_lo);
    let l11_hi = veorq_u64(l10_hi, e10_hi);
    let l12_lo = veorq_u64(l10_lo, e11_lo);
    let l12_hi = veorq_u64(l10_hi, e11_hi);
    let l13_lo = veorq_u64(l11_lo, e11_lo);
    let l13_hi = veorq_u64(l11_hi, e11_hi);
    bfly!(v0, v2, l10_lo, l10_hi);
    bfly!(v1, v3, l10_lo, l10_hi);
    bfly!(v4, v6, l11_lo, l11_hi);
    bfly!(v5, v7, l11_lo, l11_hi);
    bfly!(v8, v10, l12_lo, l12_hi);
    bfly!(v9, v11, l12_lo, l12_hi);
    bfly!(v12, v14, l13_lo, l13_hi);
    bfly!(v13, v15, l13_lo, l13_hi);

    // Layer k = 0 (stride 1)
    let l00_lo: uint64x2_t = core::mem::transmute(base0.b_lo);
    let l00_hi: uint64x2_t = core::mem::transmute(base0.b_hi);
    let e00_lo: uint64x2_t = core::mem::transmute(e0_0.b_lo);
    let e00_hi: uint64x2_t = core::mem::transmute(e0_0.b_hi);
    let e01_lo: uint64x2_t = core::mem::transmute(e0_1.b_lo);
    let e01_hi: uint64x2_t = core::mem::transmute(e0_1.b_hi);
    let e02_lo: uint64x2_t = core::mem::transmute(e0_2.b_lo);
    let e02_hi: uint64x2_t = core::mem::transmute(e0_2.b_hi);
    let l01_lo = veorq_u64(l00_lo, e00_lo);
    let l01_hi = veorq_u64(l00_hi, e00_hi);
    let l02_lo = veorq_u64(l00_lo, e01_lo);
    let l02_hi = veorq_u64(l00_hi, e01_hi);
    let l03_lo = veorq_u64(l01_lo, e01_lo);
    let l03_hi = veorq_u64(l01_hi, e01_hi);
    bfly!(v0, v1, l00_lo, l00_hi);
    bfly!(v2, v3, l01_lo, l01_hi);
    bfly!(v4, v5, l02_lo, l02_hi);
    bfly!(v6, v7, l03_lo, l03_hi);
    let l04_lo = veorq_u64(l00_lo, e02_lo);
    let l04_hi = veorq_u64(l00_hi, e02_hi);
    let l05_lo = veorq_u64(l01_lo, e02_lo);
    let l05_hi = veorq_u64(l01_hi, e02_hi);
    let l06_lo = veorq_u64(l02_lo, e02_lo);
    let l06_hi = veorq_u64(l02_hi, e02_hi);
    let l07_lo = veorq_u64(l03_lo, e02_lo);
    let l07_hi = veorq_u64(l03_hi, e02_hi);
    bfly!(v8, v9, l04_lo, l04_hi);
    bfly!(v10, v11, l05_lo, l05_hi);
    bfly!(v12, v13, l06_lo, l06_hi);
    bfly!(v14, v15, l07_lo, l07_hi);

    // Store all 16 elements ONCE back to L1!
    vst1q_u64(ptr, v0);
    vst1q_u64(ptr.add(2), v1);
    vst1q_u64(ptr.add(4), v2);
    vst1q_u64(ptr.add(6), v3);
    vst1q_u64(ptr.add(8), v4);
    vst1q_u64(ptr.add(10), v5);
    vst1q_u64(ptr.add(12), v6);
    vst1q_u64(ptr.add(14), v7);
    vst1q_u64(ptr.add(16), v8);
    vst1q_u64(ptr.add(18), v9);
    vst1q_u64(ptr.add(20), v10);
    vst1q_u64(ptr.add(22), v11);
    vst1q_u64(ptr.add(24), v12);
    vst1q_u64(ptr.add(26), v13);
    vst1q_u64(ptr.add(28), v14);
    vst1q_u64(ptr.add(30), v15);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn additive_ntt_matches_direct_tensor_evaluation() {
        for log_msg in [1usize, 3, 6, 10, 12] {
            let log_block = log_msg + 2;
            let code = BinaryRsCode::new(log_msg, log_block);
            let msg: Vec<Gf128> = (0..code.msg_len())
                .map(|i| Gf128(((i as u128).wrapping_mul(0x9e37_79b9_7f4a_7c15)) ^ 0x5a5a_a5a5))
                .collect();
            let mut cw = vec![Gf128::ZERO; code.block_len()];
            code.encode_into(&msg, &mut cw);

            // Check a sample of queries (all queries for small sizes)
            let step = if code.block_len() <= 256 {
                1
            } else {
                code.block_len() / 64
            };
            for q in (0..code.block_len()).step_by(step) {
                assert_eq!(
                    cw[q],
                    code.eval_at(&msg, q),
                    "NTT mismatch at log_msg={log_msg}, q={q}"
                );
            }
        }
    }

    #[test]
    fn radix16_and_pruned_ntt_match_full_ntt_bit_for_bit() {
        for log_msg in [0usize, 1, 2, 3, 4, 5, 7, 12, 14] {
            let log_block = log_msg + 2;
            let code = BinaryRsCode::new(log_msg, log_block);
            let m = code.msg_len();
            let msg: Vec<Gf128> = (0..m)
                .map(|i| {
                    let lo = (i as u128).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x1234_5678;
                    let hi = (i as u128).wrapping_mul(0xd1b5_4a32_d192_ed03) ^ 0x8765_4321;
                    Gf128(lo | (hi << 64))
                })
                .collect();
            let mut full = vec![Gf128::ZERO; code.block_len()];
            code.encode_into(&msg, &mut full);
            for q in (0..code.block_len()).step_by((code.block_len() / 32).max(1)) {
                assert_eq!(full[q], code.eval_at(&msg, q));
            }

            let queries: Vec<usize> = (0..49)
                .map(|i| (i * 7919 + 13) % m)
                .collect::<std::collections::BTreeSet<_>>()
                .into_iter()
                .collect();
            for coset in 0..4 {
                let mut pruned = msg.clone();
                code.ntt_coset_pruned_queries(&mut pruned, coset, &queries);
                for &q in &queries {
                    assert_eq!(
                        pruned[q],
                        full[coset * m + q],
                        "pruned NTT mismatch at log_msg={log_msg}, coset={coset}, q={q}"
                    );
                }
            }
        }
    }
}
