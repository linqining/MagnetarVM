//! `#![no_std]` MosaicPCS (Binius64 Packed Subcube Commitment + Ring-Switching + Ligerito) verifier.

use alloc::vec;
use alloc::vec::Vec;

use crate::field::{dot, eq_eval, eq_eval_bool, eq_table};
use crate::ligerito::{verify_multilinear, GuestLigeritoCommitment, GuestLigeritoProof};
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
        let mut order: Vec<(usize, usize)> = log_bits_list
            .iter()
            .enumerate()
            .map(|(id, &lb)| (id, lb))
            .collect();
        for &(_id, lb) in &order {
            if lb < 7 {
                return Err("component log_bits must be >= 7");
            }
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
            let aligned = (cursor_words + wlen - 1) & !(wlen - 1);
            specs[id] = GuestMosaicComponentSpec {
                id,
                log_bits: lb,
                word_offset: aligned,
                suffix: aligned >> (lb - 7),
            };
            cursor_words = aligned + wlen;
        }

        let packed_words = cursor_words.max(64).next_power_of_two();
        let packed_log_len = crate::field::ctz64(packed_words as u64);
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
    for x in xs {
        let v = x.0;
        crate::sys_gf128_mul(&mut x.0, &v);
    }
}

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

#[inline(never)]
pub fn verify_mosaic(
    layout: &GuestMosaicLayout,
    commitment: &GuestLigeritoCommitment,
    claims: &[GuestBitClaim],
    proof: &GuestMosaicProof,
    transcript: &mut GuestTranscript,
) -> Result<(), &'static str> {
    if claims.is_empty() {
        return Err("empty claim list");
    }
    if layout.total_log_bits != layout.packed_log_len + 7 || layout.packed_log_len < 6 {
        return Err("invalid Mosaic layout dimensions");
    }
    if commitment.log_size != layout.packed_log_len {
        return Err("commitment log_size mismatch");
    }
    for claim in claims {
        let spec = layout
            .components
            .get(claim.comp_id)
            .ok_or("invalid Mosaic component id")?;
        if claim.point.len() != spec.log_bits {
            return Err("claim point length mismatch");
        }
    }

    transcript.absorb_u64(b"mosaic-num-claims", claims.len() as u64);
    for claim in claims {
        transcript.absorb_u64(b"mosaic-cid", claim.comp_id as u64);
        transcript.absorb_gf128_slice(b"mosaic-pt", &claim.point);
        transcript.absorb_gf128(b"mosaic-val", claim.value);
    }
    let alphas = transcript.challenge_vec(claims.len());
    let mut batch_target = GuestGf128::ZERO;
    for (c, &a) in claims.iter().zip(&alphas) {
        batch_target += a * c.value;
    }

    let (r_g, batch_final) = verify_sumcheck(
        &proof.batch_sumcheck,
        batch_target,
        layout.total_log_bits,
        2,
        transcript,
    )
    .ok_or("batch sumcheck failed")?;

    let mut w_at_rg = GuestGf128::ZERO;
    for (claim, &alpha) in claims.iter().zip(&alphas) {
        let spec = &layout.components[claim.comp_id];
        let local_eq = eq_eval(&claim.point, &r_g[..spec.log_bits]);
        let suffix_eq = eq_eval_bool(&r_g[spec.log_bits..], spec.suffix);
        w_at_rg += alpha * local_eq * suffix_eq;
    }
    if batch_final != proof.v_g * w_at_rg {
        return Err("batch sumcheck terminal mismatch");
    }
    transcript.absorb_gf128(b"mosaic-vg", proof.v_g);

    if proof.rs_partials.len() != 128 {
        return Err("rs_partials length != 128");
    }
    let eq_r_g_lo = eq_table(&r_g[..7]);
    let recomposed_vg = dot(&proof.rs_partials, &eq_r_g_lo);
    if recomposed_vg != proof.v_g {
        return Err("ring switch partial sum != v_g");
    }
    transcript.absorb_gf128_slice(b"rs-partials", &proof.rs_partials);
    let r_pp = transcript.challenge_vec(7);

    let eq_r_pp = eq_table(&r_pp);
    let mut eq_nib = [[GuestGf128::ZERO; 16]; 32];
    for nib in 0..32 {
        let base = nib * 4;
        let e0 = eq_r_pp[base];
        let e1 = eq_r_pp[base + 1];
        let e2 = eq_r_pp[base + 2];
        let e3 = eq_r_pp[base + 3];
        let tbl = &mut eq_nib[nib];
        tbl[1] = e0;
        tbl[2] = e1;
        tbl[3] = e0 + e1;
        tbl[4] = e2;
        tbl[5] = e2 + e0;
        tbl[6] = e2 + e1;
        tbl[7] = e2 + tbl[3];
        tbl[8] = e3;
        for m in 1..8usize {
            tbl[8 + m] = e3 + tbl[m];
        }
    }
    let mut row_dot = [GuestGf128::ZERO; 128];
    let mut pow_x = [GuestGf128::ZERO; 128];
    for u in 0..128 {
        let su = proof.rs_partials[u];
        let lo = su.0[0];
        let hi = su.0[1];
        let mut acc = GuestGf128::ZERO;
        for i in 0..16 {
            let d_lo = ((lo >> (i * 4)) & 0xf) as usize;
            if d_lo != 0 {
                acc += eq_nib[i][d_lo];
            }
            let d_hi = ((hi >> (i * 4)) & 0xf) as usize;
            if d_hi != 0 {
                acc += eq_nib[16 + i][d_hi];
            }
        }
        row_dot[u] = acc;
        pow_x[u] = GuestGf128::bit(u);
    }
    let rs_target = dot(&row_dot, &pow_x);

    let (r_star, rs_final) = verify_sumcheck(
        &proof.rs_sumcheck,
        rs_target,
        layout.packed_log_len,
        2,
        transcript,
    )
    .ok_or("ring switch sumcheck failed")?;

    let a_at_rstar = eval_ring_switch_eq_indicator(&r_pp, &r_g[7..], &r_star);
    if rs_final != proof.v_star * a_at_rstar {
        return Err("ring switch terminal mismatch");
    }
    transcript.absorb_gf128(b"rs-vstar", proof.v_star);

    verify_multilinear(
        commitment,
        &r_star,
        proof.v_star,
        &proof.ligerito_proof,
        transcript,
    )?;

    Ok(())
}
