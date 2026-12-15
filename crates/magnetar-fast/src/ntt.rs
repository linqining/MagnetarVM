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

use crate::field::Gf128;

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
        for k in (0..=top_k).rev() {
            let half = 1usize << k;
            let step = half << 1;
            let local_blocks = buf.len() >> (k + 1);
            let base_block = top_block_idx << (top_k - k);
            let mut lambda = self.eval_twiddle(k, base_block);
            let xor_steps = &self.xor_step[k];
            if k == 0 {
                // Specialized leaf layer (`half = 1`): inline single butterfly per pair, ZERO slice/call overhead!
                for b in 0..local_blocks {
                    let i = b * 2;
                    let w = buf[i + 1];
                    let u_new = if lambda == Gf128::ZERO {
                        buf[i]
                    } else if lambda == Gf128::ONE {
                        buf[i] + w
                    } else {
                        buf[i] + lambda * w
                    };
                    buf[i] = u_new;
                    buf[i + 1] = w + u_new;
                    if b + 1 < local_blocks {
                        let next_idx = base_block + b + 1;
                        lambda += xor_steps[next_idx.trailing_zeros() as usize];
                    }
                }
                continue;
            }
            if k == 1 {
                // Specialized `half = 2` layer: inline 2 butterflies per block!
                for b in 0..local_blocks {
                    let i = b * 4;
                    let w0 = buf[i + 2];
                    let w1 = buf[i + 3];
                    let (u0, u1) = if lambda == Gf128::ZERO {
                        (buf[i], buf[i + 1])
                    } else if lambda == Gf128::ONE {
                        (buf[i] + w0, buf[i + 1] + w1)
                    } else {
                        (buf[i] + lambda * w0, buf[i + 1] + lambda * w1)
                    };
                    buf[i] = u0;
                    buf[i + 1] = u1;
                    buf[i + 2] = w0 + u0;
                    buf[i + 3] = w1 + u1;
                    if b + 1 < local_blocks {
                        let next_idx = base_block + b + 1;
                        lambda += xor_steps[next_idx.trailing_zeros() as usize];
                    }
                }
                continue;
            }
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
}
