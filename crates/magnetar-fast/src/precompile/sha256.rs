//! Native SHA-256 compression precompile (`SYS_SHA256_COMPRESS = 0x0101`).
//!
//! Uses 3-input Carry-Save Adders (CSA) to pack an entire 64-round FIPS 180-4
//! compression into **`29,544 <= 32,768` (`2^15`) witness bits**, `20,712 <= 32,768`
//! `s1` (`F_2`) rows, and `248 <= 256` `s2` (`GF(2^128)`) rows!

use crate::bus::TAG_SHA256;
use crate::field::Gf128;
use crate::precompile::{
    check_coproc_r1cs, CoprocSpec, PrecompileKind, BIT_COPROC_EN, W_COPROC_CID, W_COPROC_CTRL,
};
use crate::rv64i::SparseRow;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

pub const SHA256_ROW_LOG_BITS: usize = 15; // 32,768 bits = 512 x u64
pub const SHA256_ROW_WORDS: usize = 512;

const K256: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Sha256Event {
    pub call_id: u64,
    /// `[a0+0..a0+32)` as 4 little-endian `u64` words (8 x `u32` LE state words).
    pub state_in: [u64; 4],
    /// `[a1+0..a1+64)` as 8 raw little-endian `u64` memory words.
    pub block_in: [u64; 8],
    /// `[a0+0..a0+32)` output as 4 little-endian `u64` words.
    pub state_out: [u64; 4],
}

impl Sha256Event {
    /// FIPS 180-4 64-round SHA-256 compression function.
    pub fn compress256_block(st: &mut [u32; 8], blk: &[u8; 64]) {
        let mut w = [0u32; 64];
        for t in 0..16 {
            w[t] = u32::from_be_bytes(blk[t * 4..(t + 1) * 4].try_into().unwrap());
        }
        for t in 16..64 {
            let s0 = w[t - 15].rotate_right(7) ^ w[t - 15].rotate_right(18) ^ (w[t - 15] >> 3);
            let s1 = w[t - 2].rotate_right(17) ^ w[t - 2].rotate_right(19) ^ (w[t - 2] >> 10);
            w[t] = w[t - 16]
                .wrapping_add(s0)
                .wrapping_add(w[t - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *st;
        for t in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K256[t])
                .wrapping_add(w[t]);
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
        let delta = [a, b, c, d, e, f, g, h];
        for i in 0..8 {
            st[i] = st[i].wrapping_add(delta[i]);
        }
    }

    pub fn eval(call_id: u64, state_in: [u64; 4], block_in: [u64; 8]) -> Self {
        let mut st = [0u32; 8];
        for i in 0..4 {
            st[2 * i] = state_in[i] as u32;
            st[2 * i + 1] = (state_in[i] >> 32) as u32;
        }
        let mut blk = [0u8; 64];
        for i in 0..8 {
            blk[i * 8..(i + 1) * 8].copy_from_slice(&block_in[i].to_le_bytes());
        }
        Self::compress256_block(&mut st, &blk);
        let mut state_out = [0u64; 4];
        for i in 0..4 {
            state_out[i] = (st[2 * i] as u64) | ((st[2 * i + 1] as u64) << 32);
        }
        Self {
            call_id,
            state_in,
            block_in,
            state_out,
        }
    }
}

/// Bit expression over witness columns: `XOR_{col in terms} w[col]`.
type BitExpr = Vec<u16>;
/// 32-bit word represented as 32 `BitExpr`s (LSB first: bit `0..32`).
type Word32Expr = [BitExpr; 32];

#[inline]
fn col_word32(start_col: usize) -> Word32Expr {
    core::array::from_fn(|b| vec![(start_col + b) as u16])
}

fn xor_expr(a: &[u16], b: &[u16]) -> BitExpr {
    let mut out = Vec::with_capacity(a.len() + b.len());
    out.extend_from_slice(a);
    out.extend_from_slice(b);
    out.sort_unstable();
    let mut dedup: Vec<u16> = Vec::with_capacity(out.len());
    for v in out {
        if dedup.last() == Some(&v) {
            dedup.pop();
        } else {
            dedup.push(v);
        }
    }
    dedup
}

fn rotr_w32(w: &Word32Expr, r: usize) -> Word32Expr {
    core::array::from_fn(|b| w[(b + r) & 31].clone())
}

fn shr_w32(w: &Word32Expr, s: usize) -> Word32Expr {
    core::array::from_fn(|b| {
        if b + s < 32 {
            w[b + s].clone()
        } else {
            Vec::new()
        }
    })
}

fn xor3_w32(a: &Word32Expr, b: &Word32Expr, c: &Word32Expr) -> Word32Expr {
    core::array::from_fn(|i| xor_expr(&xor_expr(&a[i], &b[i]), &c[i]))
}

fn const_w32_gated(k: u32, col_en: u16) -> Word32Expr {
    core::array::from_fn(|i| {
        if ((k >> i) & 1) != 0 {
            vec![col_en]
        } else {
            Vec::new()
        }
    })
}

#[inline]
fn to_terms_f2(expr: &[u16]) -> Vec<(u16, Gf128)> {
    expr.iter().map(|&c| (c, Gf128::ONE)).collect()
}

struct CircuitBuilder {
    next_bit: usize,
    s1: Vec<SparseRow>,
    s2: Vec<SparseRow>,
}

impl CircuitBuilder {
    fn new(start_bit: usize) -> Self {
        Self {
            next_bit: start_bit,
            s1: Vec::with_capacity(22_000),
            s2: Vec::with_capacity(256),
        }
    }

    fn alloc_bits(&mut self, n: usize) -> usize {
        let off = self.next_bit;
        self.next_bit += n;
        assert!(self.next_bit <= (1usize << SHA256_ROW_LOG_BITS));
        off
    }

    fn alloc_word32(&mut self) -> (usize, Word32Expr) {
        let off = self.alloc_bits(32);
        (off, col_word32(off))
    }

    /// 3-input Carry-Save Adder: `x + y + z = u + (v << 1) mod 2^32`.
    /// Returns `(u, v_shifted)` where `v_shifted[0] = 0`.
    fn emit_csa(&mut self, x: &Word32Expr, y: &Word32Expr, z: &Word32Expr) -> (Word32Expr, Word32Expr) {
        let u = xor3_w32(x, y, z);
        let v_off = self.alloc_bits(31);
        for i in 0..31 {
            // (x_i ^ y_i) * (z_i ^ x_i) = v_{i+1} ^ x_i
            let a = xor_expr(&x[i], &y[i]);
            let b = xor_expr(&z[i], &x[i]);
            let mut c = x[i].clone();
            c = xor_expr(&c, &[(v_off + i) as u16]);
            self.s1.push(SparseRow {
                a: to_terms_f2(&a),
                b: to_terms_f2(&b),
                c: to_terms_f2(&c),
            });
        }
        let mut v_shifted: Word32Expr = core::array::from_fn(|_| Vec::new());
        for i in 1..32 {
            v_shifted[i] = vec![(v_off + i - 1) as u16];
        }
        (u, v_shifted)
    }

    /// 32-bit ripple add `x + y = out mod 2^32` into pre-allocated or fresh `out`.
    fn emit_ripple_add_into(&mut self, x: &Word32Expr, y: &Word32Expr, out: &Word32Expr, col_const_one: u16) {
        let car_off = self.alloc_bits(31);
        for i in 0..31 {
            let cin_val = (car_off + i).saturating_sub(1) as u16;
            let cin_col: &[u16] = if i == 0 {
                &[]
            } else {
                core::slice::from_ref(&cin_val)
            };
            // (x_i ^ c_i) * (y_i ^ c_i) = c_{i+1} ^ c_i
            let a = xor_expr(&x[i], cin_col);
            let b = xor_expr(&y[i], cin_col);
            let c = xor_expr(&[(car_off + i) as u16], cin_col);
            self.s1.push(SparseRow {
                a: to_terms_f2(&a),
                b: to_terms_f2(&b),
                c: to_terms_f2(&c),
            });
        }
        // Single s2 row checking `sum_i == x_i ^ y_i ^ c_i` for `i in 0..32`!
        let mut b_terms = Vec::with_capacity(128);
        for i in 0..32 {
            let coeff = Gf128(1u128 << i);
            let cin_val = (car_off + i).saturating_sub(1) as u16;
            let cin_col: &[u16] = if i == 0 {
                &[]
            } else {
                core::slice::from_ref(&cin_val)
            };
            let diff = xor_expr(&xor_expr(&out[i], &x[i]), &xor_expr(&y[i], cin_col));
            for col in diff {
                b_terms.push((col, coeff));
            }
        }
        self.s2.push(SparseRow {
            a: vec![(col_const_one, Gf128::ONE)],
            b: b_terms,
            c: Vec::new(),
        });
    }

    fn emit_ripple_add(&mut self, x: &Word32Expr, y: &Word32Expr, col_const_one: u16) -> Word32Expr {
        let (_, out) = self.alloc_word32();
        self.emit_ripple_add_into(x, y, &out, col_const_one);
        out
    }

    fn emit_ch(&mut self, e: &Word32Expr, f: &Word32Expr, g: &Word32Expr) -> Word32Expr {
        let (off, out) = self.alloc_word32();
        for i in 0..32 {
            // e_i * (f_i ^ g_i) = out_i ^ g_i
            let b = xor_expr(&f[i], &g[i]);
            let c = xor_expr(&[(off + i) as u16], &g[i]);
            self.s1.push(SparseRow {
                a: to_terms_f2(&e[i]),
                b: to_terms_f2(&b),
                c: to_terms_f2(&c),
            });
        }
        out
    }

    fn emit_maj(&mut self, a: &Word32Expr, b: &Word32Expr, c: &Word32Expr) -> Word32Expr {
        let (off, out) = self.alloc_word32();
        for i in 0..32 {
            // (a_i ^ b_i) * (c_i ^ a_i) = out_i ^ a_i
            let ra = xor_expr(&a[i], &b[i]);
            let rb = xor_expr(&c[i], &a[i]);
            let rc = xor_expr(&[(off + i) as u16], &a[i]);
            self.s1.push(SparseRow {
                a: to_terms_f2(&ra),
                b: to_terms_f2(&rb),
                c: to_terms_f2(&rc),
            });
        }
        out
    }
}

/// Build the static `CoprocSpec` for `SYS_SHA256_COMPRESS`.
pub fn sha256_coproc_spec_cached() -> &'static CoprocSpec {
    static CACHE: std::sync::OnceLock<CoprocSpec> = std::sync::OnceLock::new();
    CACHE.get_or_init(sha256_coproc_spec)
}

/// Build the static `CoprocSpec` for `SYS_SHA256_COMPRESS`.
pub fn sha256_coproc_spec() -> CoprocSpec {
    let col_const_one = (1usize << SHA256_ROW_LOG_BITS) as u16;
    let col_en = (W_COPROC_CTRL * 64 + BIT_COPROC_EN) as u16;
    let mut b = CircuitBuilder::new(18 * 64);

    // 1. State_in[0..8] at words 2..6 (little-endian pairs)
    let state_in: [Word32Expr; 8] = core::array::from_fn(|i| {
        let w_idx = 2 + (i / 2);
        let bit_off = (i & 1) * 32;
        col_word32(w_idx * 64 + bit_off)
    });

    // 2. Message W[0..16] from block_in[0..8] (words 6..14) with BE32 byte permutation!
    let mut w_sched: Vec<Word32Expr> = Vec::with_capacity(64);
    for t in 0..16 {
        let w_idx = 6 + (t / 2);
        let u32_off = (t & 1) * 32;
        let expr: Word32Expr = core::array::from_fn(|bit| {
            let be_byte = bit >> 3; // 0..4 (LSB of W[t] = byte 3 of BE stream!)
            let le_byte = 3 - be_byte;
            let col = w_idx * 64 + u32_off + le_byte * 8 + (bit & 7);
            vec![col as u16]
        });
        w_sched.push(expr);
    }

    // 3. Message schedule W[16..64] via 2x CSA + 1x ripple add
    for t in 16..64 {
        let s0 = xor3_w32(
            &rotr_w32(&w_sched[t - 15], 7),
            &rotr_w32(&w_sched[t - 15], 18),
            &shr_w32(&w_sched[t - 15], 3),
        );
        let s1 = xor3_w32(
            &rotr_w32(&w_sched[t - 2], 17),
            &rotr_w32(&w_sched[t - 2], 19),
            &shr_w32(&w_sched[t - 2], 10),
        );
        let (u1, v1) = b.emit_csa(&s1, &w_sched[t - 7], &s0);
        let (u2, v2) = b.emit_csa(&u1, &v1, &w_sched[t - 16]);
        let wt = b.emit_ripple_add(&u2, &v2, col_const_one);
        w_sched.push(wt);
    }

    // 4. 64 compression rounds
    let [mut ra, mut rb, mut rc, mut rd, mut re, mut rf, mut rg, mut rh] = state_in.clone();
    for t in 0..64 {
        let cap_s1 = xor3_w32(&rotr_w32(&re, 6), &rotr_w32(&re, 11), &rotr_w32(&re, 25));
        let ch = b.emit_ch(&re, &rf, &rg);
        let cap_s0 = xor3_w32(&rotr_w32(&ra, 2), &rotr_w32(&ra, 13), &rotr_w32(&ra, 22));
        let maj = b.emit_maj(&ra, &rb, &rc);

        // T1 = rh + cap_s1 + ch + w_sched[t] + K256[t]
        let (u1, v1) = b.emit_csa(&rh, &cap_s1, &ch);
        let (u2, v2) = b.emit_csa(&u1, &v1, &w_sched[t]);
        let kt = const_w32_gated(K256[t], col_en);
        let (u3, v3) = b.emit_csa(&u2, &v2, &kt);
        let t1 = b.emit_ripple_add(&u3, &v3, col_const_one);

        // e_new = rd + t1
        let e_new = b.emit_ripple_add(&rd, &t1, col_const_one);

        // a_new = t1 + cap_s0 + maj
        let (ua, va) = b.emit_csa(&t1, &cap_s0, &maj);
        let a_new = b.emit_ripple_add(&ua, &va, col_const_one);

        rh = rg;
        rg = rf;
        rf = re;
        re = e_new;
        rd = rc;
        rc = rb;
        rb = ra;
        ra = a_new;
    }

    // 5. Final state_out[0..8] at words 14..18
    let working = [ra, rb, rc, rd, re, rf, rg, rh];
    for i in 0..8 {
        let w_idx = 14 + (i / 2);
        let bit_off = (i & 1) * 32;
        let out_i = col_word32(w_idx * 64 + bit_off);
        b.emit_ripple_add_into(&state_in[i], &working[i], &out_i, col_const_one);
    }

    debug_assert!(b.s1.len() <= (1 << 15));
    debug_assert!(b.s2.len() <= (1 << 8));

    let mut in_beat_valid = vec![0u8; 16];
    let mut in_beat_word_cols = vec![None; 16];
    for i in 0..12 {
        in_beat_valid[i] = 1;
        in_beat_word_cols[i] = Some(2 + i);
    }
    let out_beat_valid = vec![1u8; 4];
    let out_beat_word_cols = vec![Some(14), Some(15), Some(16), Some(17)];

    CoprocSpec {
        kind: PrecompileKind::Sha256,
        tag: TAG_SHA256,
        row_log_bits: SHA256_ROW_LOG_BITS,
        bus_col_log_bits: 11, // words 0..18 < 32 words = 2048 bits
        s1_log_rows: 15,
        s2_log_rows: 8,
        s1_rows: b.s1,
        s2_rows: b.s2,
        s1_wide: Vec::new(),
        s2_wide: Vec::new(),
        in_log_beats: 4,
        in_beat_valid,
        in_beat_word_cols,
        out_log_beats: 2,
        out_beat_valid,
        out_beat_word_cols,
        flat_s1: std::sync::Arc::new(std::sync::OnceLock::new()),
        flat_s2: std::sync::Arc::new(std::sync::OnceLock::new()),
    }
}

#[inline]
fn write_bit(row: &mut [u64], col: usize, val: u32) {
    if (val & 1) != 0 {
        row[col >> 6] |= 1u64 << (col & 63);
    }
}

#[inline]
fn write_word32(row: &mut [u64], start_col: usize, val: u32) {
    let w = start_col >> 6;
    let sh = start_col & 63;
    let v = val as u64;
    if sh == 0 {
        row[w] = v;
    } else if sh + 32 <= 64 {
        row[w] |= v << sh;
    } else {
        row[w] |= v << sh;
        row[w + 1] |= v >> (64 - sh);
    }
}

#[inline]
fn csa_vals(row: &mut [u64], bit_cursor: &mut usize, x: u32, y: u32, z: u32) -> (u32, u32) {
    let u = x ^ y ^ z;
    let maj = (x & y) | ((x ^ y) & z);
    let v_off = *bit_cursor;
    *bit_cursor += 31;
    for i in 0..31 {
        write_bit(row, v_off + i, (maj >> i) & 1);
    }
    (u, maj << 1)
}

#[inline]
fn ripple_vals(row: &mut [u64], bit_cursor: &mut usize, x: u32, y: u32, write_sum: bool) -> u32 {
    let sum = x.wrapping_add(y);
    let carries = (x ^ y ^ sum) >> 1; // c_1..c_31 in bits 0..30!
    if write_sum {
        let sum_off = *bit_cursor;
        *bit_cursor += 32;
        write_word32(row, sum_off, sum);
    }
    let car_off = *bit_cursor;
    *bit_cursor += 31;
    for i in 0..31 {
        write_bit(row, car_off + i, (carries >> i) & 1);
    }
    sum
}

/// Fill one active `SHA256_ROW_WORDS` row strictly matching `sha256_coproc_spec()`.
fn fill_sha256_row(row: &mut [u64], ev: &Sha256Event) {
    row[W_COPROC_CTRL] = 1u64 << BIT_COPROC_EN;
    row[W_COPROC_CID] = ev.call_id;
    row[2..6].copy_from_slice(&ev.state_in);
    row[6..14].copy_from_slice(&ev.block_in);
    row[14..18].copy_from_slice(&ev.state_out);

    let mut cur = 18 * 64;
    let mut w = [0u32; 64];
    for t in 0..16 {
        let raw = ev.block_in[t / 2];
        let u_le = ((raw >> (32 * (t & 1))) & 0xffff_ffff) as u32;
        w[t] = u_le.swap_bytes();
    }
    for t in 16..64 {
        let s0 = w[t - 15].rotate_right(7) ^ w[t - 15].rotate_right(18) ^ (w[t - 15] >> 3);
        let s1 = w[t - 2].rotate_right(17) ^ w[t - 2].rotate_right(19) ^ (w[t - 2] >> 10);
        let (u1, v1) = csa_vals(row, &mut cur, s1, w[t - 7], s0);
        let (u2, v2) = csa_vals(row, &mut cur, u1, v1, w[t - 16]);
        w[t] = ripple_vals(row, &mut cur, u2, v2, true);
    }

    let state_in_u32: [u32; 8] = core::array::from_fn(|i| {
        ((ev.state_in[i / 2] >> (32 * (i & 1))) & 0xffff_ffff) as u32
    });
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = state_in_u32;
    for t in 0..64 {
        let cap_s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let ch_off = cur;
        cur += 32;
        write_word32(row, ch_off, ch);

        let cap_s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ ((a ^ b) & c);
        let maj_off = cur;
        cur += 32;
        write_word32(row, maj_off, maj);

        let (u1, v1) = csa_vals(row, &mut cur, h, cap_s1, ch);
        let (u2, v2) = csa_vals(row, &mut cur, u1, v1, w[t]);
        let (u3, v3) = csa_vals(row, &mut cur, u2, v2, K256[t]);
        let t1 = ripple_vals(row, &mut cur, u3, v3, true);
        let e_new = ripple_vals(row, &mut cur, d, t1, true);
        let (ua, va) = csa_vals(row, &mut cur, t1, cap_s0, maj);
        let a_new = ripple_vals(row, &mut cur, ua, va, true);

        h = g;
        g = f;
        f = e;
        e = e_new;
        d = c;
        c = b;
        b = a;
        a = a_new;
    }

    let working = [a, b, c, d, e, f, g, h];
    for i in 0..8 {
        let sum = ripple_vals(row, &mut cur, state_in_u32[i], working[i], false);
        debug_assert_eq!(
            sum,
            ((ev.state_out[i / 2] >> (32 * (i & 1))) & 0xffff_ffff) as u32
        );
    }
    let _ = check_coproc_r1cs;
}

/// Pack `events` into power-of-two `flat_rows` (`2^log_rows * 512` u64s).
pub fn pack_sha256_rows(events: &[Sha256Event], log_rows: usize) -> Vec<u64> {
    let t_m = 1usize << log_rows;
    assert!(events.len() <= t_m);
    let mut flat = vec![0u64; t_m * SHA256_ROW_WORDS];
    flat.par_chunks_exact_mut(SHA256_ROW_WORDS)
        .enumerate()
        .for_each(|(i, row)| {
            if let Some(ev) = events.get(i) {
                fill_sha256_row(row, ev);
            }
        });
    flat
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mosaic::{commit_mosaic, open_mosaic, verify_mosaic, MosaicLayout};
    use crate::precompile::{pack_coproc_component, prove_coproc_bus, verify_coproc_bus};
    use crate::transcript::Transcript;

    const IV: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    #[test]
    fn sha256_precompile_nist_abc_and_mosaic_end_to_end() {
        let spec = sha256_coproc_spec();
        assert_eq!(spec.s1_rows.len(), 22_696);
        assert_eq!(spec.s2_rows.len(), 248);

        // NIST test vector: "abc"
        let state_in: [u64; 4] =
            core::array::from_fn(|i| (IV[2 * i] as u64) | ((IV[2 * i + 1] as u64) << 32));
        let mut msg = [0u8; 64];
        msg[0..3].copy_from_slice(b"abc");
        msg[3] = 0x80;
        msg[62..64].copy_from_slice(&24u16.to_be_bytes());
        let block_in: [u64; 8] =
            core::array::from_fn(|i| u64::from_le_bytes(msg[i * 8..(i + 1) * 8].try_into().unwrap()));

        let ev0 = Sha256Event::eval(1, state_in, block_in);
        // Verify against sha2 digest("abc") = ba7816bf 8f01cfea ...
        assert_eq!(ev0.state_out[0] as u32, 0xba7816bf);
        assert_eq!((ev0.state_out[0] >> 32) as u32, 0x8f01cfea);
        assert_eq!(ev0.state_out[1] as u32, 0x414140de);
        assert_eq!((ev0.state_out[3] >> 32) as u32, 0xf20015ad);

        let mut events = vec![ev0];
        for i in 1..5u64 {
            let mut blk = block_in;
            blk[0] ^= i.wrapping_mul(0x9e37_79b9);
            events.push(Sha256Event::eval(i + 1, events[(i - 1) as usize].state_out, blk));
        }
        let log_rows = 4; // 16 rows (5 active + 11 zero padding)
        let flat = pack_sha256_rows(&events, log_rows);
        check_coproc_r1cs(&spec, &flat).unwrap();

        let layout = MosaicLayout::from_log_bits(&[log_rows + spec.row_log_bits]).unwrap();
        let mut packed = vec![Gf128::ZERO; layout.packed_len()];
        pack_coproc_component(&spec, &flat, log_rows, &mut packed);
        let committed = commit_mosaic(layout.clone(), packed).unwrap();
        let root = committed.commitment().clone();

        let mut tp = Transcript::new(b"sha256-test");
        tp.absorb_bytes(b"root", &root.root);
        let r_in_bit = tp.challenge_vec(6);
        let beta_in: [Gf128; 4] = tp.challenge_vec(4).try_into().unwrap();
        let gamma_in = tp.challenge_gf128();
        let r_out_bit = tp.challenge_vec(6);
        let beta_out: [Gf128; 4] = tp.challenge_vec(4).try_into().unwrap();
        let gamma_out = tp.challenge_gf128();
        let (proof, p_claims) = prove_coproc_bus(
            &spec,
            0,
            &flat,
            log_rows,
            &r_in_bit,
            &beta_in,
            gamma_in,
            &r_out_bit,
            &beta_out,
            gamma_out,
            &mut tp,
        );
        let mosaic_proof = open_mosaic(committed, &p_claims, &mut tp).unwrap();

        let mut tv = Transcript::new(b"sha256-test");
        tv.absorb_bytes(b"root", &root.root);
        let rv_in = tv.challenge_vec(6);
        let bv_in: [Gf128; 4] = tv.challenge_vec(4).try_into().unwrap();
        let gv_in = tv.challenge_gf128();
        let rv_out = tv.challenge_vec(6);
        let bv_out: [Gf128; 4] = tv.challenge_vec(4).try_into().unwrap();
        let gv_out = tv.challenge_gf128();
        let (v_in, v_out, v_claims) = verify_coproc_bus(
            &spec, 0, &rv_in, &bv_in, gv_in, &rv_out, &bv_out, gv_out, &proof, &mut tv,
        )
        .unwrap();
        assert_eq!(v_in, proof.in_bus.gp_proof.root_prod);
        assert_eq!(v_out, proof.out_bus.gp_proof.root_prod);
        verify_mosaic(&layout, &root, &v_claims, &mosaic_proof, &mut tv).unwrap();

        // Tamper output state bit MUST fail R1CS!
        let mut bad_flat = flat.clone();
        bad_flat[14] ^= 1;
        assert!(check_coproc_r1cs(&spec, &bad_flat).is_err());
    }
}
