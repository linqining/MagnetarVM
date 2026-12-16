//! `#![no_std]` binary additive NTT (Lin-Chung-Han / Novel Polynomial Basis) over `GuestGf128`.

use alloc::vec::Vec;

use crate::GuestGf128;

#[derive(Clone, Debug)]
pub struct GuestBinaryRsCode {
    pub log_msg: usize,
    pub log_block: usize,
    pub sk_vk: Vec<GuestGf128>,
    pub inv_sk_vk: Vec<GuestGf128>,
    basis_eval: Vec<Vec<GuestGf128>>,
    xor_step: Vec<Vec<GuestGf128>>,
}

impl GuestBinaryRsCode {
    pub fn new(log_msg: usize, log_block: usize) -> Self {
        assert!(log_block >= log_msg);
        assert!(log_block <= 30);

        let mut s_vals: Vec<GuestGf128> =
            (0..log_block).map(|b| GuestGf128::from_u128(1u128 << b)).collect();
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
            let mut acc = GuestGf128::ZERO;
            for &v in &layer_basis {
                acc += v;
                layer_xor.push(acc);
            }
            basis_eval.push(layer_basis);
            xor_step.push(layer_xor);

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

    #[inline]
    pub fn subspace_evals(&self, q: usize) -> Vec<GuestGf128> {
        let mut out: Vec<GuestGf128> = Vec::with_capacity(self.log_msg);
        let mut t = GuestGf128::from_u128(q as u128);
        unsafe {
            let dst = out.as_mut_ptr();
            for j in 0..self.log_msg {
                let mut e = t;
                crate::sys_gf128_mul(&mut e.0, &self.inv_sk_vk[j].0);
                dst.add(j).write(e);
                let tp = t + self.sk_vk[j];
                crate::sys_gf128_mul(&mut t.0, &tp.0);
            }
            out.set_len(self.log_msg);
        }
        out
    }

    pub fn encode_into(&self, msg: &[GuestGf128], out: &mut [GuestGf128]) {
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
        for c in 0..num_cosets {
            self.ntt_coset_in_place(&mut out[c * m..(c + 1) * m], c);
        }
    }

    fn ntt_coset_in_place(&self, buf: &mut [GuestGf128], coset_idx: usize) {
        let m = self.msg_len();
        debug_assert_eq!(buf.len(), m);
        for k in (0..self.log_msg).rev() {
            let half = 1usize << k;
            let step = half << 1;
            let num_blocks = m >> (k + 1);
            let base_block = coset_idx << (self.log_msg - k - 1);
            let mut lambda = self.eval_twiddle(k, base_block);
            let xor_steps = &self.xor_step[k];
            for b in 0..num_blocks {
                let off = b * step;
                for i in 0..half {
                    let u = buf[off + i];
                    let mut w = buf[off + half + i];
                    let orig_w = w;
                    crate::sys_gf128_mul(&mut w.0, &lambda.0);
                    let u_new = u + w;
                    buf[off + i] = u_new;
                    buf[off + half + i] = orig_w + u_new;
                }
                if b + 1 < num_blocks {
                    let next_idx = base_block + b + 1;
                    let tz = crate::field::ctz64(next_idx as u64);
                    lambda += xor_steps[tz];
                }
            }
        }
    }

    #[inline]
    fn eval_twiddle(&self, k: usize, mut block_idx: usize) -> GuestGf128 {
        let basis = &self.basis_eval[k];
        let mut acc = GuestGf128::ZERO;
        let mut t = 0;
        while block_idx != 0 {
            let tz = crate::field::ctz64(block_idx as u64);
            t += tz;
            acc += basis[t];
            block_idx >>= tz + 1;
            t += 1;
        }
        acc
    }
}
