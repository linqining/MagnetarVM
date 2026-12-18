//! `#![no_std]` binary additive NTT (Lin-Chung-Han / Novel Polynomial Basis) over `GuestGf128`.

use alloc::vec::Vec;

use crate::GuestGf128;

/// Precomputed universal subspace vanishing pivots `s_k(v_k)` for `k = 0..28`.
/// Independent of `(log_msg, log_block)` for the standard basis `1 << b` over
/// `GF(2^128) = F_2[X] / (X^128 + X^7 + X^2 + X + 1)`.
static SK_VK: [[u64; 2]; 28] = [
    [0x0000000000000001, 0x0000000000000000],
    [0x0000000000000006, 0x0000000000000000],
    [0x0000000000000168, 0x0000000000000000],
    [0x0000000001166880, 0x0000000000000000],
    [0x0116166868808000, 0x0000000000000001],
    [0x6880808780878c62, 0x0116166816686880],
    [0x977dcfdeca5763a3, 0xe4e99706977dcfa5],
    [0xb9db1ae235f97b78, 0xd738e365b46abbf3],
    [0x030f75909af71f18, 0xdb3f8356fe4c8aae],
    [0x7206f70a338f4695, 0xd8e6a10ef60e4734],
    [0x51dd7adac28a6297, 0x8ee9519cd23466ce],
    [0x5ff07b8f5c1f9d6a, 0xfbd61fe266c82bf2],
    [0x88c3d85b6c32f957, 0x8f4a1c96f72deb13],
    [0x0a79d9858273d54c, 0x83ad3f8aaaa6e6a2],
    [0x48d8ee13015f698e, 0x69a798e77cf5b06e],
    [0xe06ba4468e8c21cc, 0x8ee54c8e8ae297ba],
    [0xaaa2b91320af4f9a, 0x267da383a0b4a6ec],
    [0x2d24309579f502ec, 0x30f556da177d94c8],
    [0x517cd50cfd167ed4, 0x4a0793046f3e66c0],
    [0xfb14b88ada747186, 0x1399f4f9afb56ae0],
    [0x781b54b7ed1db6cb, 0x836a410cea8384d2],
    [0x7458fdfb343d809f, 0xb1c201bdfda6af9d],
    [0xcde3753a43aa9865, 0x06379afc27b1cb40],
    [0xd119d7ce1e4de8bd, 0xf8bd0542e9d1c09b],
    [0x8447841ac1efb10c, 0xe19b1423499f5bdd],
    [0xd88934c2e6fe7c14, 0x99baf0a32c6f9cb9],
    [0xdcb4f9b26cd865b8, 0xc8a3ee15787627e0],
    [0xb64bd5f8acb8dbc1, 0xde2a33f838331e7c],
];

/// Precomputed `SK_VK[k].inv()` for `k = 0..28` (eliminates runtime Itoh-Tsujii inversions).
static INV_SK_VK: [[u64; 2]; 28] = [
    [0x0000000000000001, 0x0000000000000000],
    [0xffffffffffffffc1, 0x7fffffffffffffff],
    [0x17a17a17a17a1780, 0x417a17a17a17a17a],
    [0x32e90f8783da2c98, 0x9d4b0e91fe644455],
    [0x132f66fdf8c78de4, 0x80696be9d0c98a4b],
    [0x0055d85762c271e7, 0x764be4962d988034],
    [0xa95ba8d6df11dad7, 0xa41ff55b9500437e],
    [0x8964a812a21315a1, 0x4dd562aa8b845508],
    [0x5db3b17f23c8a44f, 0x253ac55c92cfebbb],
    [0x4b7932a521a13dda, 0x375d876741d656cf],
    [0x4e55376b60ab48b4, 0xe56c5d01781b379f],
    [0xf8c06e1386e15eb0, 0x1e1bd8c410fe7ab4],
    [0x7f910e8b0b90a6bb, 0x7d008f4afbdc58c1],
    [0x6c785cf286ad28b1, 0xab4be9424e355f1b],
    [0xf65d7a7f3b20cc77, 0x89c83afddde8d460],
    [0x5faee3c5c5310820, 0x213d16e6ea1d1240],
    [0x11ecaa37f59721e4, 0x4ef6992cd9f01c0a],
    [0x5c03c118a5329364, 0x2fac059f72d5f737],
    [0x3371def3a94a5975, 0xc964e29e48b762fb],
    [0x8758f855cd417d9f, 0x365e76484a8cc035],
    [0x2dd0f6b26687487f, 0x14a5eaaa7f46d045],
    [0x29a1507d104cf647, 0xb10fea2b96d41431],
    [0xa02df4e7cd730205, 0x46efb3f4ea407b23],
    [0x87a7bdaec748a0e2, 0xd2bb71379ac034a5],
    [0x310908e20b2f25fa, 0x91790b94a8d712a6],
    [0x9e8d8e2b9111304a, 0x1268d77713d93821],
    [0xd6fe8791892013f3, 0x6bd41840b0336545],
    [0x33c244f732eb3baf, 0x87303dcc7f621c60],
];

/// Evaluate normalized vanishing polynomials `s_hat_0(q)..s_hat_{log_msg-1}(q)` without
/// allocating a `GuestBinaryRsCode`.
#[inline(never)]
pub fn subspace_evals_for_log_msg(log_msg: usize, q: usize) -> Vec<GuestGf128> {
    assert!(log_msg <= SK_VK.len());
    let mut out: Vec<GuestGf128> = Vec::with_capacity(log_msg);
    let mut t = GuestGf128::from_u128(q as u128);
    unsafe {
        let dst = out.as_mut_ptr();
        for j in 0..log_msg {
            let mut e = t;
            crate::sys_gf128_mul(&mut e.0, &INV_SK_VK[j]);
            dst.add(j).write(e);
            let tp = t + GuestGf128(SK_VK[j]);
            crate::sys_gf128_mul(&mut t.0, &tp.0);
        }
        out.set_len(log_msg);
    }
    out
}

#[derive(Clone, Debug)]
pub struct GuestBinaryRsCode {
    pub log_msg: usize,
    pub log_block: usize,
    basis_eval: Vec<Vec<GuestGf128>>,
    xor_step: Vec<Vec<GuestGf128>>,
}

impl GuestBinaryRsCode {
    pub fn new(log_msg: usize, log_block: usize) -> Self {
        Self::new_shifted(0, log_msg, log_block)
    }

    #[inline(never)]
    pub fn new_shifted(shift: usize, log_msg: usize, log_block: usize) -> Self {
        assert!(log_block >= log_msg);
        assert!(shift + log_block <= 30 && shift + log_msg <= SK_VK.len());

        let mut s_vals: Vec<GuestGf128> = (0..log_block)
            .map(|b| GuestGf128::from_u128(1u128 << (shift + b)))
            .collect();
        for j in 0..shift {
            let pivot = GuestGf128(SK_VK[j]);
            for v in &mut s_vals {
                let vp = *v + pivot;
                crate::sys_gf128_mul(&mut v.0, &vp.0);
            }
        }
        let mut basis_eval = Vec::with_capacity(log_msg);
        let mut xor_step = Vec::with_capacity(log_msg);

        for k in 0..log_msg {
            let pivot = GuestGf128(SK_VK[shift + k]);
            let inv_pivot = GuestGf128(INV_SK_VK[shift + k]);

            let num_hi = log_block - k - 1;
            let mut layer_basis = Vec::with_capacity(num_hi);
            for t in 0..num_hi {
                let mut v = s_vals[k + 1 + t];
                crate::sys_gf128_mul(&mut v.0, &inv_pivot.0);
                layer_basis.push(v);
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
                let mut v = s_vals[b];
                let vp = v + pivot;
                crate::sys_gf128_mul(&mut v.0, &vp.0);
                s_vals[b] = v;
            }
        }

        Self {
            log_msg,
            log_block,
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
        subspace_evals_for_log_msg(self.log_msg, q)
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
            self.ntt_coset_inner(&mut out[c * m..(c + 1) * m], c, None);
        }
    }

    /// Evaluate RS codeword ONLY at sorted query indices `queries` in `0..block_len()`,
    /// allocating only a single `m`-element scratch buffer and pruning butterfly sub-blocks
    /// containing no queried indices.
    #[inline(never)]
    pub fn eval_at_queries(&self, msg: &[GuestGf128], queries: &[usize]) -> Vec<GuestGf128> {
        let m = self.msg_len();
        debug_assert_eq!(msg.len(), m);
        let mut out = alloc::vec![GuestGf128::ZERO; queries.len()];
        if queries.is_empty() {
            return out;
        }
        if self.log_msg == 0 {
            for o in &mut out {
                *o = msg[0];
            }
            return out;
        }
        let mut buf = alloc::vec![GuestGf128::ZERO; m];
        let mut qi = 0usize;
        while qi < queries.len() {
            let coset = queries[qi] >> self.log_msg;
            let coset_base = coset << self.log_msg;
            let coset_end = coset_base + m;
            let q_start = qi;
            while qi < queries.len() && queries[qi] < coset_end {
                qi += 1;
            }
            buf.copy_from_slice(msg);
            self.ntt_coset_inner(&mut buf, coset, Some((coset_base, &queries[q_start..qi])));
            for idx in q_start..qi {
                out[idx] = buf[queries[idx] - coset_base];
            }
        }
        out
    }

    #[inline(always)]
    unsafe fn butterfly_block(up: *mut GuestGf128, half: usize, lambda: GuestGf128) {
        let wp = up.add(half);
        if lambda.is_zero() {
            let mut u_p = up;
            let mut w_p = wp;
            let end = up.add(half);
            while u_p < end {
                let u = *u_p;
                let w = *w_p;
                w_p.write(u + w);
                u_p = u_p.add(1);
                w_p = w_p.add(1);
            }
            return;
        }
        #[cfg(feature = "zk")]
        if half >= 16 {
            let lam16 = [lambda.0; 16];
            let mut prod16 = [[0u64; 2]; 16];
            let mut u_p = up;
            let mut w_p = wp;
            let end = up.add(half);
            while u_p < end {
                crate::sys_gf128_mul16_ptr(
                    prod16.as_mut_ptr(),
                    w_p as *const [u64; 2],
                    lam16.as_ptr(),
                );
                let mut pp = prod16.as_ptr();
                let mut j = 0usize;
                while j < 16 {
                    let u = *u_p;
                    let w = *w_p;
                    let u_new = u + GuestGf128(*pp);
                    u_p.write(u_new);
                    w_p.write(w + u_new);
                    u_p = u_p.add(1);
                    w_p = w_p.add(1);
                    pp = pp.add(1);
                    j += 1;
                }
            }
            return;
        }
        let mut u_p = up;
        let mut w_p = wp;
        let end = up.add(half);
        while u_p < end {
            let u = *u_p;
            let mut w = *w_p;
            let orig_w = w;
            crate::sys_gf128_mul(&mut w.0, &lambda.0);
            let u_new = u + w;
            u_p.write(u_new);
            w_p.write(orig_w + u_new);
            u_p = u_p.add(1);
            w_p = w_p.add(1);
        }
    }

    #[inline(never)]
    fn ntt_coset_inner(
        &self,
        buf: &mut [GuestGf128],
        coset_idx: usize,
        pruned: Option<(usize, &[usize])>,
    ) {
        let m = self.msg_len();
        debug_assert_eq!(buf.len(), m);
        let base_ptr = buf.as_mut_ptr();
        for k in (0..self.log_msg).rev() {
            let half = 1usize << k;
            let step = half << 1;
            let num_blocks = m >> (k + 1);
            let base_block = coset_idx << (self.log_msg - k - 1);

            if let Some((coset_base, qs)) = pruned {
                if num_blocks > (qs.len() << 1) {
                    // Sparse bottom stages: jump directly to blocks containing queries.
                    #[cfg(feature = "zk")]
                    if half < 16 {
                        let mut u_ptrs = [core::ptr::null_mut::<GuestGf128>(); 16];
                        let mut w_ptrs = [core::ptr::null_mut::<GuestGf128>(); 16];
                        let mut w_in = [[0u64; 2]; 16];
                        let mut l_in = [[0u64; 2]; 16];
                        let mut prod = [[0u64; 2]; 16];
                        let mut cnt = 0usize;
                        let mut q_cur = 0usize;
                        while q_cur < qs.len() {
                            let b = (qs[q_cur] - coset_base) >> (k + 1);
                            let blk_hi = coset_base + ((b + 1) << (k + 1));
                            while q_cur < qs.len() && qs[q_cur] < blk_hi {
                                q_cur += 1;
                            }
                            let lambda = self.eval_twiddle(k, base_block + b);
                            let up = unsafe { base_ptr.add(b << (k + 1)) };
                            if lambda.is_zero() {
                                unsafe { Self::butterfly_block(up, half, lambda) };
                            } else {
                                let wp = unsafe { up.add(half) };
                                for i in 0..half {
                                    unsafe {
                                        let u_p = up.add(i);
                                        let w_p = wp.add(i);
                                        u_ptrs[cnt] = u_p;
                                        w_ptrs[cnt] = w_p;
                                        w_in[cnt] = (*w_p).0;
                                        l_in[cnt] = lambda.0;
                                    }
                                    cnt += 1;
                                    if cnt == 16 {
                                        unsafe {
                                            crate::sys_gf128_mul16_ptr(
                                                prod.as_mut_ptr(),
                                                w_in.as_ptr(),
                                                l_in.as_ptr(),
                                            );
                                            for j in 0..16 {
                                                let u = *u_ptrs[j];
                                                let u_new = u + GuestGf128(prod[j]);
                                                u_ptrs[j].write(u_new);
                                                w_ptrs[j].write(GuestGf128(w_in[j]) + u_new);
                                            }
                                        }
                                        cnt = 0;
                                    }
                                }
                            }
                        }
                        if cnt >= 8 {
                            for j in cnt..16 {
                                w_in[j] = [0, 0];
                                l_in[j] = [0, 0];
                            }
                            unsafe {
                                crate::sys_gf128_mul16_ptr(
                                    prod.as_mut_ptr(),
                                    w_in.as_ptr(),
                                    l_in.as_ptr(),
                                );
                                for j in 0..cnt {
                                    let u = *u_ptrs[j];
                                    let u_new = u + GuestGf128(prod[j]);
                                    u_ptrs[j].write(u_new);
                                    w_ptrs[j].write(GuestGf128(w_in[j]) + u_new);
                                }
                            }
                        } else {
                            for j in 0..cnt {
                                let mut w = w_in[j];
                                crate::sys_gf128_mul(&mut w, &l_in[j]);
                                unsafe {
                                    let u = *u_ptrs[j];
                                    let u_new = u + GuestGf128(w);
                                    u_ptrs[j].write(u_new);
                                    w_ptrs[j].write(GuestGf128(w_in[j]) + u_new);
                                }
                            }
                        }
                        continue;
                    }
                    let mut q_cur = 0usize;
                    while q_cur < qs.len() {
                        let b = (qs[q_cur] - coset_base) >> (k + 1);
                        let blk_hi = coset_base + ((b + 1) << (k + 1));
                        while q_cur < qs.len() && qs[q_cur] < blk_hi {
                            q_cur += 1;
                        }
                        let lambda = self.eval_twiddle(k, base_block + b);
                        unsafe {
                            Self::butterfly_block(base_ptr.add(b << (k + 1)), half, lambda);
                        }
                    }
                    continue;
                }
            }

            let mut lambda = self.eval_twiddle(k, base_block);
            let xor_steps = &self.xor_step[k];
            let mut q_cur = 0usize;
            let mut off = 0usize;
            for b in 0..num_blocks {
                let run_blk = if let Some((coset_base, qs)) = pruned {
                    let blk_lo = coset_base + off;
                    let blk_hi = blk_lo + step;
                    while q_cur < qs.len() && qs[q_cur] < blk_lo {
                        q_cur += 1;
                    }
                    if q_cur >= qs.len() {
                        break;
                    }
                    qs[q_cur] < blk_hi
                } else {
                    true
                };
                if run_blk {
                    unsafe {
                        Self::butterfly_block(base_ptr.add(off), half, lambda);
                    }
                }
                off += step;
                if b + 1 < num_blocks {
                    let next_idx = base_block + b + 1;
                    let tz = if (next_idx & 1) != 0 {
                        0
                    } else if (next_idx & 2) != 0 {
                        1
                    } else {
                        crate::field::ctz64(next_idx as u64)
                    };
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
            let tz = if (block_idx & 1) != 0 {
                0
            } else {
                crate::field::ctz64(block_idx as u64)
            };
            t += tz;
            acc += basis[t];
            block_idx >>= tz + 1;
            t += 1;
        }
        acc
    }
}
