//! `#![no_std]` MosaicPCS (Binius64 Packed Subcube Commitment + Ring-Switching + Ligerito) verifier.

use alloc::vec;
use alloc::vec::Vec;

use crate::field::{dot, eq_eval, eq_eval_bool, eq_table};
#[cfg(not(all(feature = "zk", feature = "inline_rom_only", not(feature = "nonzk"))))]
use crate::ligerito::verify_multilinear;
use crate::ligerito::{GuestLigeritoCommitment, GuestLigeritoProof};
use crate::transcript::{verify_sumcheck, GuestSumcheckProof};
use crate::{GuestGf128, GuestTranscript};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GuestMosaicComponentSpec {
    pub id: usize,
    pub log_bits: usize,
    pub word_offset: usize,
    pub suffix: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GuestMosaicLayout {
    pub components: Vec<GuestMosaicComponentSpec>,
    pub total_log_bits: usize,
    pub packed_log_len: usize,
}

impl GuestMosaicLayout {
    pub fn from_log_bits(log_bits_list: &[usize]) -> Result<Self, &'static str> {
        let max_packed_log = crate::ligerito::LIGERITO_MAX_LOG_SIZE.min((usize::BITS as usize) - 2);
        let max_words = 1usize << max_packed_log;
        let mut order: Vec<(usize, usize)> = Vec::with_capacity(log_bits_list.len());
        for (id, &lb) in log_bits_list.iter().enumerate() {
            if lb < 7 {
                return Err("component log_bits must be >= 7");
            }
            if lb - 7 > max_packed_log {
                return Err("component log_bits exceeds target address space");
            }
            order.push((id, lb));
        }
        for i in 1..order.len() {
            let cur = order[i];
            let mut j = i;
            while j > 0 {
                let prev = order[j - 1];
                if cur.1 > prev.1 || (cur.1 == prev.1 && cur.0 < prev.0) {
                    order[j] = prev;
                    j -= 1;
                } else {
                    break;
                }
            }
            order[j] = cur;
        }

        let mut cursor_words = 0usize;
        let mut specs = vec![
            GuestMosaicComponentSpec {
                id: 0,
                log_bits: 7,
                word_offset: 0,
                suffix: 0,
            };
            log_bits_list.len()
        ];

        for (id, lb) in order {
            let wlen = 1usize << (lb - 7);
            let aligned = cursor_words
                .checked_add(wlen - 1)
                .ok_or("Mosaic layout cursor overflow")?
                & !(wlen - 1);
            let next_cursor = aligned
                .checked_add(wlen)
                .ok_or("Mosaic layout cursor overflow")?;
            if next_cursor > max_words {
                return Err("Mosaic layout exceeds max_packed_log");
            }
            specs[id] = GuestMosaicComponentSpec {
                id,
                log_bits: lb,
                word_offset: aligned,
                suffix: aligned >> (lb - 7),
            };
            cursor_words = next_cursor;
        }

        let packed_words = cursor_words.max(64).next_power_of_two();
        let packed_log_len = crate::field::ctz64(packed_words as u64);
        if packed_log_len > max_packed_log {
            return Err("Mosaic packed_log_len exceeds max_packed_log");
        }
        let total_log_bits = packed_log_len + 7;

        Ok(Self {
            components: specs,
            total_log_bits,
            packed_log_len,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GuestBitClaim {
    pub comp_id: usize,
    pub point: Vec<GuestGf128>,
    pub value: GuestGf128,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GuestMosaicProof {
    pub batch_sumcheck: GuestSumcheckProof,
    pub v_g: GuestGf128,
    pub rs_partials: Vec<GuestGf128>,
    pub rs_sumcheck: GuestSumcheckProof,
    pub v_star: GuestGf128,
    pub ligerito_proof: GuestLigeritoProof,
}

/// Trace-dual basis `d[j] = (M^{-1})[0][j]` for `M[j][k] = (X^j)^(2^k)` over `GF(2^128)`.
/// Satisfies `(M^{-1})[k][j] = d[j]^(2^k)` for all `k, j in 0..128`.
pub const TRACE_DUAL_BASIS: [[u64; 2]; 128] = [
    [0x2082082082082083, 0x0208208208208208], [0x30c30c30c30c3081, 0x830c30c30c30c30c],
    [0x38e38e38e38e3880, 0xc38e38e38e38e38e], [0x1c71c71c71c71c40, 0x61c71c71c71c71c7],
    [0x8e38e38e38e38e20, 0x30e38e38e38e38e3], [0xc71c71c71c71c710, 0x1871c71c71c71c71],
    [0xe38e38e38e38e388, 0x0c38e38e38e38e38], [0x5145145145145147, 0x0414514514514514],
    [0x28a28a28a28a28e0, 0x820a28a28a28a28a], [0x1451451451451470, 0x4105145145145145],
    [0x8a28a28a28a28a38, 0x20828a28a28a28a2], [0x451451451451451c, 0x1041451451451451],
    [0xa28a28a28a28a28e, 0x0820a28a28a28a28], [0x5145145145145147, 0x0410514514514514],
    [0x28a28a28a28a28e0, 0x820828a28a28a28a], [0x1451451451451470, 0x4104145145145145],
    [0x8a28a28a28a28a38, 0x20820a28a28a28a2], [0x451451451451451c, 0x1041051451451451],
    [0xa28a28a28a28a28e, 0x0820828a28a28a28], [0x5145145145145147, 0x0410414514514514],
    [0x28a28a28a28a28e0, 0x820820a28a28a28a], [0x1451451451451470, 0x4104105145145145],
    [0x8a28a28a28a28a38, 0x20820828a28a28a2], [0x451451451451451c, 0x1041041451451451],
    [0xa28a28a28a28a28e, 0x0820820a28a28a28], [0x5145145145145147, 0x0410410514514514],
    [0x28a28a28a28a28e0, 0x820820828a28a28a], [0x1451451451451470, 0x4104104145145145],
    [0x8a28a28a28a28a38, 0x20820820a28a28a2], [0x451451451451451c, 0x1041041051451451],
    [0xa28a28a28a28a28e, 0x0820820828a28a28], [0x5145145145145147, 0x0410410414514514],
    [0x28a28a28a28a28e0, 0x820820820a28a28a], [0x1451451451451470, 0x4104104105145145],
    [0x8a28a28a28a28a38, 0x20820820828a28a2], [0x451451451451451c, 0x1041041041451451],
    [0xa28a28a28a28a28e, 0x0820820820a28a28], [0x5145145145145147, 0x0410410410514514],
    [0x28a28a28a28a28e0, 0x820820820828a28a], [0x1451451451451470, 0x4104104104145145],
    [0x8a28a28a28a28a38, 0x20820820820a28a2], [0x451451451451451c, 0x1041041041051451],
    [0xa28a28a28a28a28e, 0x0820820820828a28], [0x5145145145145147, 0x0410410410414514],
    [0x28a28a28a28a28e0, 0x820820820820a28a], [0x1451451451451470, 0x4104104104105145],
    [0x8a28a28a28a28a38, 0x20820820820828a2], [0x451451451451451c, 0x1041041041041451],
    [0xa28a28a28a28a28e, 0x0820820820820a28], [0x5145145145145147, 0x0410410410410514],
    [0x28a28a28a28a28e0, 0x820820820820828a], [0x1451451451451470, 0x4104104104104145],
    [0x8a28a28a28a28a38, 0x20820820820820a2], [0x451451451451451c, 0x1041041041041051],
    [0xa28a28a28a28a28e, 0x0820820820820828], [0x5145145145145147, 0x0410410410410414],
    [0x28a28a28a28a28e0, 0x820820820820820a], [0x1451451451451470, 0x4104104104104105],
    [0x8a28a28a28a28a38, 0x2082082082082082], [0x451451451451451c, 0x1041041041041041],
    [0xa28a28a28a28a28e, 0x0820820820820820], [0x5145145145145147, 0x0410410410410410],
    [0x28a28a28a28a28e0, 0x8208208208208208], [0x1451451451451470, 0x4104104104104104],
    [0x0a28a28a28a28a38, 0x2082082082082082], [0x051451451451451c, 0x1041041041041041],
    [0x828a28a28a28a28e, 0x0820820820820820], [0x4145145145145147, 0x0410410410410410],
    [0x20a28a28a28a28e0, 0x8208208208208208], [0x1051451451451470, 0x4104104104104104],
    [0x0828a28a28a28a38, 0x2082082082082082], [0x041451451451451c, 0x1041041041041041],
    [0x820a28a28a28a28e, 0x0820820820820820], [0x4105145145145147, 0x0410410410410410],
    [0x20828a28a28a28e0, 0x8208208208208208], [0x1041451451451470, 0x4104104104104104],
    [0x0820a28a28a28a38, 0x2082082082082082], [0x041051451451451c, 0x1041041041041041],
    [0x820828a28a28a28e, 0x0820820820820820], [0x4104145145145147, 0x0410410410410410],
    [0x20820a28a28a28e0, 0x8208208208208208], [0x1041051451451470, 0x4104104104104104],
    [0x0820828a28a28a38, 0x2082082082082082], [0x041041451451451c, 0x1041041041041041],
    [0x820820a28a28a28e, 0x0820820820820820], [0x4104105145145147, 0x0410410410410410],
    [0x20820828a28a28e0, 0x8208208208208208], [0x1041041451451470, 0x4104104104104104],
    [0x0820820a28a28a38, 0x2082082082082082], [0x041041051451451c, 0x1041041041041041],
    [0x820820828a28a28e, 0x0820820820820820], [0x4104104145145147, 0x0410410410410410],
    [0x20820820a28a28e0, 0x8208208208208208], [0x1041041051451470, 0x4104104104104104],
    [0x0820820828a28a38, 0x2082082082082082], [0x041041041451451c, 0x1041041041041041],
    [0x820820820a28a28e, 0x0820820820820820], [0x4104104105145147, 0x0410410410410410],
    [0x20820820828a28e0, 0x8208208208208208], [0x1041041041451470, 0x4104104104104104],
    [0x0820820820a28a38, 0x2082082082082082], [0x041041041051451c, 0x1041041041041041],
    [0x820820820828a28e, 0x0820820820820820], [0x4104104104145147, 0x0410410410410410],
    [0x20820820820a28e0, 0x8208208208208208], [0x1041041041051470, 0x4104104104104104],
    [0x0820820820828a38, 0x2082082082082082], [0x041041041041451c, 0x1041041041041041],
    [0x820820820820a28e, 0x0820820820820820], [0x4104104104105147, 0x0410410410410410],
    [0x20820820820828e0, 0x8208208208208208], [0x1041041041041470, 0x4104104104104104],
    [0x0820820820820a38, 0x2082082082082082], [0x041041041041051c, 0x1041041041041041],
    [0x820820820820828e, 0x0820820820820820], [0x4104104104104147, 0x0410410410410410],
    [0x20820820820820e0, 0x8208208208208208], [0x1041041041041070, 0x4104104104104104],
    [0x0820820820820838, 0x2082082082082082], [0x041041041041041c, 0x1041041041041041],
    [0x820820820820820e, 0x0820820820820820], [0x4104104104104107, 0x0410410410410410],
    [0x20820820820820c0, 0x8208208208208208], [0x1041041041041060, 0x4104104104104104],
    [0x0820820820820830, 0x2082082082082082], [0x0410410410410418, 0x1041041041041041],
    [0x820820820820820c, 0x0820820820820820], [0x4104104104104106, 0x0410410410410410],
];

/// Invert the `128 x 128` Moore matrix `M[j][k] = (X^j)^(2^k)` over `GF(2^128)` (heap-allocated).
pub fn inv_moore_matrix() -> Vec<[GuestGf128; 128]> {
    let mut a = vec![[GuestGf128::ZERO; 128]; 128];
    let mut inv = vec![[GuestGf128::ZERO; 128]; 128];
    for j in 0..128 {
        let mut cur = GuestGf128::from_u128(1u128 << j);
        for k in 0..128 {
            a[j][k] = cur;
            cur = cur.square();
        }
        inv[j][j] = GuestGf128::ONE;
    }

    for col in 0..128 {
        let piv_row = (col..128)
            .find(|&r| !a[r][col].is_zero())
            .expect("Moore matrix is invertible");
        a.swap(col, piv_row);
        inv.swap(col, piv_row);

        let inv_piv = a[col][col].inv().unwrap();
        for k in col..128 {
            a[col][k] *= inv_piv;
        }
        for k in 0..128 {
            inv[col][k] *= inv_piv;
        }

        let piv_a = a[col];
        let piv_inv = inv[col];
        for r in 0..128 {
            if r == col {
                continue;
            }
            let factor = a[r][col];
            if factor.is_zero() {
                continue;
            }
            for k in col..128 {
                a[r][k] += factor * piv_a[k];
            }
            for k in 0..128 {
                inv[r][k] += factor * piv_inv[k];
            }
        }
    }
    inv
}

#[inline(always)]
fn square_slice_in_place(xs: &mut [GuestGf128]) {
    let mut i = 0usize;
    #[cfg(feature = "zk")]
    while i + 16 <= xs.len() {
        unsafe {
            let p = xs.as_mut_ptr().add(i) as *mut [u64; 2];
            crate::sys_gf128_mul16_ptr(p, p, p);
        }
        i += 16;
    }
    while i < xs.len() {
        let v = xs[i].0;
        crate::sys_gf128_mul(&mut xs[i].0, &v);
        i += 1;
    }
}

#[inline(never)]
pub(crate) fn eval_ring_switch_eq_indicator(
    r_pp: &[GuestGf128],
    r_g_hi: &[GuestGf128],
    r_star: &[GuestGf128],
) -> GuestGf128 {
    let w = eq_table(r_pp);
    let mut cur_row: [GuestGf128; 128] = core::array::from_fn(|j| GuestGf128(TRACE_DUAL_BASIS[j]));
    let mut r_hi_frob = r_g_hi.to_vec();
    let mut total = GuestGf128::ZERO;
    for k in 0..128 {
        let mut dot_acc = [0u64; 2];
        for c in 0..8 {
            let a_blk = unsafe { &*(cur_row.as_ptr().add(c * 16) as *const [[u64; 2]; 16]) };
            let b_blk = unsafe { &*(w.as_ptr().add(c * 16) as *const [[u64; 2]; 16]) };
            crate::sys_gf128_dot16(&mut dot_acc, a_blk, b_blk);
        }
        let mut term = eq_eval(r_star, &r_hi_frob);
        crate::sys_gf128_mul(&mut term.0, &dot_acc);
        total += term;
        if k + 1 < 128 {
            square_slice_in_place(&mut cur_row);
            square_slice_in_place(&mut r_hi_frob);
        }
    }
    total
}

static TRANSPOSE_MASKS: [u64; 6] = [
    0x0000_0000_ffff_ffff,
    0x0000_ffff_0000_ffff,
    0x00ff_00ff_00ff_00ff,
    0x0f0f_0f0f_0f0f_0f0f,
    0x3333_3333_3333_3333,
    0x5555_5555_5555_5555,
];

#[inline(never)]
fn transpose_64x64(a: &mut [u64; 64]) {
    let mut j = 32usize;
    let mut step = 0usize;
    while j != 0 {
        let m = TRANSPOSE_MASKS[step];
        let mut k = 0usize;
        while k < 64 {
            let mut i = 0usize;
            while i < j {
                let x = a[k + i];
                let y = a[k + i + j];
                let t = ((x >> j) ^ y) & m;
                a[k + i + j] = y ^ t;
                a[k + i] = x ^ (t << j);
                i += 1;
            }
            k += j << 1;
        }
        j >>= 1;
        step += 1;
    }
}

#[inline(never)]
pub(crate) fn eval_ring_switch_partials_target(
    rs_partials: &[GuestGf128],
    r_g_lo: &[GuestGf128],
    v_g: GuestGf128,
    transcript: &mut GuestTranscript,
) -> Result<(Vec<GuestGf128>, GuestGf128), &'static str> {
    if rs_partials.len() != 128 {
        return Err("rs_partials length != 128");
    }
    let eq_r_g_lo = eq_table(r_g_lo);
    let recomposed_vg = dot(rs_partials, &eq_r_g_lo);
    if recomposed_vg != v_g {
        return Err("ring switch partial sum != v_g");
    }
    transcript.absorb_gf128_slice(b"rs-partials", rs_partials);
    let r_pp = transcript.challenge_vec(7);

    // 128x128 bit-matrix transpose via four 64x64 SWAR quadrants (zero trailing_zeros / __muldi3).
    let mut t_vec = [GuestGf128::ZERO; 128];
    let mut q = [0u64; 64];
    for u_hi in 0..2usize {
        for j_hi in 0..2usize {
            let u_base = u_hi << 6;
            let j_base = j_hi << 6;
            for i in 0..64 {
                q[i] = rs_partials[u_base + i].0[j_hi];
            }
            transpose_64x64(&mut q);
            for j in 0..64 {
                t_vec[j_base + j].0[u_hi] = q[j];
            }
        }
    }
    let eq_r_pp = eq_table(&r_pp);
    let rs_target = dot(&t_vec, &eq_r_pp);
    Ok((r_pp, rs_target))
}

#[cfg(feature = "zk")]
pub(crate) enum AnyMosaic<'a, 'b> {
    #[cfg(not(all(feature = "inline_rom_only", not(feature = "nonzk"))))]
    Plain {
        claims: &'a [GuestBitClaim],
        proof: &'a GuestMosaicProof,
    },
    Zk {
        mc: &'a crate::zk::ZkMosaicClaims,
        proof: &'a crate::zk::GuestMosaicZkSharedProof,
        zk: &'a mut crate::zk::GuestZkVerifierCtx<'b>,
    },
}

#[cfg(not(feature = "zk"))]
pub(crate) enum AnyMosaic<'a, 'b> {
    Plain {
        claims: &'a [GuestBitClaim],
        proof: &'a GuestMosaicProof,
    },
    #[allow(dead_code)]
    _Phantom(core::marker::PhantomData<&'b ()>),
}

#[inline(never)]
pub(crate) fn verify_mosaic_impl<'a, 'b>(
    layout: &GuestMosaicLayout,
    commitment: &GuestLigeritoCommitment,
    mut any: AnyMosaic<'a, 'b>,
    transcript: &mut GuestTranscript,
) -> Result<(), &'static str> {
    if layout.total_log_bits != layout.packed_log_len + 7 || commitment.log_size != layout.packed_log_len {
        return Err("invalid Mosaic layout or commitment log_size");
    }
    let (num_claims, rs_partials_slice, v_g, v_star) = match &any {
        #[cfg(not(all(feature = "zk", feature = "inline_rom_only", not(feature = "nonzk"))))]
        AnyMosaic::Plain { claims, proof } => {
            if claims.is_empty() || layout.packed_log_len < 6 {
                return Err("invalid Mosaic claims or layout");
            }
            (claims.len(), &proof.rs_partials, proof.v_g, proof.v_star)
        }
        #[cfg(feature = "zk")]
        AnyMosaic::Zk { mc, proof, .. } => {
            if mc.claims.is_empty() || layout.packed_log_len < crate::zk::LIGERITO_ZK_MIN_LOG_SIZE {
                return Err("invalid ZK-Mosaic claims or layout");
            }
            let cfg = crate::zk::ligerito_config_for_log_size_zk(layout.packed_log_len)?;
            let blind_words = crate::zk::LIGERITO_ZK_BLIND_ROWS * (1usize << cfg.initial_k);
            for spec in &layout.components {
                let wlen = 1usize << (spec.log_bits - 7);
                if spec.word_offset + wlen > (1usize << layout.packed_log_len) - blind_words {
                    return Err("ZK-Mosaic component overlaps blinding region");
                }
            }
            (mc.claims.len(), &proof.rs_partials, proof.v_g, proof.v_star)
        }
        #[cfg(not(feature = "zk"))]
        AnyMosaic::_Phantom(_) => unreachable!(),
    };

    for i in 0..num_claims {
        let (cid, pt_len) = match &any {
            #[cfg(not(all(feature = "zk", feature = "inline_rom_only", not(feature = "nonzk"))))]
            AnyMosaic::Plain { claims, .. } => (claims[i].comp_id, claims[i].point.len()),
            #[cfg(feature = "zk")]
            AnyMosaic::Zk { mc, .. } => (mc.claims[i].comp_id as usize, mc.claims[i].pt_len as usize),
            #[cfg(not(feature = "zk"))]
            AnyMosaic::_Phantom(_) => unreachable!(),
        };
        let spec = layout
            .components
            .get(cid)
            .ok_or("invalid Mosaic component id")?;
        if pt_len != spec.log_bits {
            return Err("claim point length mismatch");
        }
    }

    transcript.absorb_u64(b"mosaic-num-claims", num_claims as u64);
    for i in 0..num_claims {
        match &any {
            #[cfg(not(all(feature = "zk", feature = "inline_rom_only", not(feature = "nonzk"))))]
            AnyMosaic::Plain { claims, .. } => {
                transcript.absorb_u64(b"mosaic-cid", claims[i].comp_id as u64);
                transcript.absorb_gf128_slice(b"mosaic-pt", &claims[i].point);
                transcript.absorb_gf128(b"mosaic-val", claims[i].value);
            }
            #[cfg(feature = "zk")]
            AnyMosaic::Zk { mc, .. } => {
                let c = &mc.claims[i];
                transcript.absorb_u64(b"mosaic-cid", c.comp_id as u64);
                transcript.absorb_gf128_slice(b"mosaic-pt", mc.pt_slice(c));
            }
            #[cfg(not(feature = "zk"))]
            AnyMosaic::_Phantom(_) => unreachable!(),
        }
    }
    let alphas = transcript.challenge_vec(num_claims);

    #[cfg(feature = "zk")]
    let mut batch_final_zk = crate::zk::ZkLin::public(GuestGf128::ZERO);

    #[allow(unused_variables)]
    let (r_g, batch_final_plain) = match &mut any {
        #[cfg(not(all(feature = "zk", feature = "inline_rom_only", not(feature = "nonzk"))))]
        AnyMosaic::Plain { claims, proof } => {
            let mut batch_target = GuestGf128::ZERO;
            for (c, &a) in claims.iter().zip(&alphas) {
                batch_target += a * c.value;
            }
            let (rg, bf) = verify_sumcheck(
                &proof.batch_sumcheck,
                batch_target,
                layout.total_log_bits,
                2,
                transcript,
            )
            .ok_or("batch sumcheck failed")?;
            (rg, bf)
        }
        #[cfg(feature = "zk")]
        AnyMosaic::Zk { mc, proof, zk } => {
            let mut batch_pairs = Vec::with_capacity(num_claims);
            for (c, &alpha) in mc.claims.iter().zip(&alphas) {
                batch_pairs.push((c.value_lin, alpha));
            }
            let batch_target_lin = zk.lin_comb(GuestGf128::ZERO, &batch_pairs);
            let mut rg = Vec::new();
            let bf_lin = zk.verify_sumcheck_into(
                &proof.batch_sumcheck,
                batch_target_lin,
                layout.total_log_bits,
                2,
                &mut rg,
                transcript,
            )?;
            batch_final_zk = bf_lin;
            (rg, GuestGf128::ZERO)
        }
        #[cfg(not(feature = "zk"))]
        AnyMosaic::_Phantom(_) => unreachable!(),
    };

    let mut w_at_rg = GuestGf128::ZERO;
    for (i, &alpha) in alphas.iter().enumerate() {
        let (cid, pt): (usize, &[GuestGf128]) = match &any {
            #[cfg(not(all(feature = "zk", feature = "inline_rom_only", not(feature = "nonzk"))))]
            AnyMosaic::Plain { claims, .. } => (claims[i].comp_id, &claims[i].point),
            #[cfg(feature = "zk")]
            AnyMosaic::Zk { mc, .. } => (mc.claims[i].comp_id as usize, mc.pt_slice(&mc.claims[i])),
            #[cfg(not(feature = "zk"))]
            AnyMosaic::_Phantom(_) => unreachable!(),
        };
        let spec = &layout.components[cid];
        let local_eq = eq_eval(pt, &r_g[..spec.log_bits]);
        let suffix_eq = eq_eval_bool(&r_g[spec.log_bits..], spec.suffix);
        w_at_rg += alpha * local_eq * suffix_eq;
    }
    let expected_rg = v_g * w_at_rg;
    match &mut any {
        #[cfg(not(all(feature = "zk", feature = "inline_rom_only", not(feature = "nonzk"))))]
        AnyMosaic::Plain { .. } => {
            if batch_final_plain != expected_rg {
                return Err("batch sumcheck terminal mismatch");
            }
        }
        #[cfg(feature = "zk")]
        AnyMosaic::Zk { zk, .. } => {
            zk.assert_eq(batch_final_zk, crate::zk::ZkLin::public(expected_rg));
        }
        #[cfg(not(feature = "zk"))]
        AnyMosaic::_Phantom(_) => unreachable!(),
    }
    transcript.absorb_gf128(b"mosaic-vg", v_g);

    let (r_pp, rs_target) =
        eval_ring_switch_partials_target(rs_partials_slice, &r_g[..7], v_g, transcript)?;

    #[cfg(feature = "zk")]
    let mut rs_final_zk = crate::zk::ZkLin::public(GuestGf128::ZERO);

    #[allow(unused_variables)]
    let (r_star, rs_final_plain) = match &mut any {
        #[cfg(not(all(feature = "zk", feature = "inline_rom_only", not(feature = "nonzk"))))]
        AnyMosaic::Plain { proof, .. } => {
            let (rs, rf) = verify_sumcheck(
                &proof.rs_sumcheck,
                rs_target,
                layout.packed_log_len,
                2,
                transcript,
            )
            .ok_or("ring switch sumcheck failed")?;
            (rs, rf)
        }
        #[cfg(feature = "zk")]
        AnyMosaic::Zk { proof, zk, .. } => {
            let mut rs = Vec::new();
            let rf_lin = zk.verify_sumcheck_into(
                &proof.rs_sumcheck,
                crate::zk::ZkLin::public(rs_target),
                layout.packed_log_len,
                2,
                &mut rs,
                transcript,
            )?;
            rs_final_zk = rf_lin;
            (rs, GuestGf128::ZERO)
        }
        #[cfg(not(feature = "zk"))]
        AnyMosaic::_Phantom(_) => unreachable!(),
    };
    let a_at_rstar = eval_ring_switch_eq_indicator(&r_pp, &r_g[7..], &r_star);
    let expected_rs = v_star * a_at_rstar;
    match &mut any {
        #[cfg(not(all(feature = "zk", feature = "inline_rom_only", not(feature = "nonzk"))))]
        AnyMosaic::Plain { .. } => {
            if rs_final_plain != expected_rs {
                return Err("ring switch terminal mismatch");
            }
        }
        #[cfg(feature = "zk")]
        AnyMosaic::Zk { zk, .. } => {
            zk.assert_eq(rs_final_zk, crate::zk::ZkLin::public(expected_rs));
        }
        #[cfg(not(feature = "zk"))]
        AnyMosaic::_Phantom(_) => unreachable!(),
    }
    transcript.absorb_gf128(b"rs-vstar", v_star);

    match any {
        #[cfg(not(all(feature = "zk", feature = "inline_rom_only", not(feature = "nonzk"))))]
        AnyMosaic::Plain { proof, .. } => verify_multilinear(
            commitment,
            &r_star,
            v_star,
            &proof.ligerito_proof,
            transcript,
        ),
        #[cfg(feature = "zk")]
        AnyMosaic::Zk { proof, zk, .. } => crate::zk::verify_multilinear_zk_with_ctx(
            commitment,
            &r_star,
            v_star,
            &proof.ligerito_proof,
            Some(zk),
            transcript,
        ),
        #[cfg(not(feature = "zk"))]
        AnyMosaic::_Phantom(_) => unreachable!(),
    }
}

#[cfg(not(all(feature = "zk", feature = "inline_rom_only", not(feature = "nonzk"))))]
#[inline(never)]
pub fn verify_mosaic(
    layout: &GuestMosaicLayout,
    commitment: &GuestLigeritoCommitment,
    claims: &[GuestBitClaim],
    proof: &GuestMosaicProof,
    transcript: &mut GuestTranscript,
) -> Result<(), &'static str> {
    verify_mosaic_impl(
        layout,
        commitment,
        AnyMosaic::Plain { claims, proof },
        transcript,
    )
}
