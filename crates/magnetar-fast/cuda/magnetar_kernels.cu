// MagnetarVM CUDA acceleration kernels for RTX 4060 / RTX 5090 (SM 7.5+).
//
// Primary binary field: GF(2^128) = F_2[X] / (X^128 + X^7 + X^2 + X + 1)
// Representation: little-endian (lo, hi) = uint2/ulonglong2, matching Rust `Gf128(u128)`.
// Merkle hash: Davies-Meyer SHA-256 with domain-separated IVs (`SHA256_LEAF_IV`, `SHA256_NODE_IV`).

#include <stdint.h>

typedef struct __align__(16) {
    uint64_t lo;
    uint64_t hi;
} Gf128;

typedef struct {
    uint32_t mid[8];
    uint32_t w0_8[9];
    uint32_t pb3_hi;
} PowMidstate;

// ---------------------------------------------------------------------------
// Fast GF(2^128) arithmetic (carryless multiply + GHASH 0x87 reduction)
// ---------------------------------------------------------------------------

// Branchless 32x32 -> 64-bit carryless multiply using 4-bit spaced integer MUL (BearSSL bm32).
// For each masked pair (a_k, b_j), at most 8 products sum in any 4-bit slot (max 8 < 16 => NO
// cross-nibble carry). XOR has no carry, so we only mask once at the end!
__device__ __forceinline__ void clmul32(uint32_t a, uint32_t b, uint32_t &lo, uint32_t &hi) {
    uint32_t a0 = a & 0x11111111u;
    uint32_t a1 = a & 0x22222222u;
    uint32_t a2 = a & 0x44444444u;
    uint32_t a3 = a & 0x88888888u;
    uint32_t b0 = b & 0x11111111u;
    uint32_t b1 = b & 0x22222222u;
    uint32_t b2 = b & 0x44444444u;
    uint32_t b3 = b & 0x88888888u;

    uint64_t p00 = (uint64_t)a0 * b0, p13 = (uint64_t)a1 * b3;
    uint64_t p22 = (uint64_t)a2 * b2, p31 = (uint64_t)a3 * b1;
    uint64_t z0 = p00 ^ p13 ^ p22 ^ p31;

    uint64_t p01 = (uint64_t)a0 * b1, p10 = (uint64_t)a1 * b0;
    uint64_t p23 = (uint64_t)a2 * b3, p32 = (uint64_t)a3 * b2;
    uint64_t z1 = p01 ^ p10 ^ p23 ^ p32;

    uint64_t p02 = (uint64_t)a0 * b2, p11 = (uint64_t)a1 * b1;
    uint64_t p20 = (uint64_t)a2 * b0, p33 = (uint64_t)a3 * b3;
    uint64_t z2 = p02 ^ p11 ^ p20 ^ p33;

    uint64_t p03 = (uint64_t)a0 * b3, p12 = (uint64_t)a1 * b2;
    uint64_t p21 = (uint64_t)a2 * b1, p30 = (uint64_t)a3 * b0;
    uint64_t z3 = p03 ^ p12 ^ p21 ^ p30;

    uint64_t r = (z0 & 0x1111111111111111ULL)
               | (z1 & 0x2222222222222222ULL)
               | (z2 & 0x4444444444444444ULL)
               | (z3 & 0x8888888888888888ULL);
    lo = (uint32_t)r;
    hi = (uint32_t)(r >> 32);
}

// Carryless multiply of two 64-bit polynomials -> 128-bit product (lo, hi)
// using 3-mul Karatsuba over branchless `bm32` `clmul32`.
__device__ __forceinline__ void clmul64(uint64_t a, uint64_t b, uint64_t &lo, uint64_t &hi) {
    uint32_t a0 = (uint32_t)a, a1 = (uint32_t)(a >> 32);
    uint32_t b0 = (uint32_t)b, b1 = (uint32_t)(b >> 32);

    uint32_t z0l, z0h, z2l, z2h, z1l, z1h;
    clmul32(a0, b0, z0l, z0h);
    clmul32(a1, b1, z2l, z2h);
    clmul32(a0 ^ a1, b0 ^ b1, z1l, z1h);

    uint32_t ml = z1l ^ z0l ^ z2l;
    uint32_t mh = z1h ^ z0h ^ z2h;

    lo = ((uint64_t)(z0h ^ ml) << 32) | z0l;
    hi = ((uint64_t)z2h << 32) | (z2l ^ mh);
}

// Reduce a 256-bit polynomial (p0, p1, p2, p3) modulo X^128 + X^7 + X^2 + X + 1 (0x87).
__device__ __forceinline__ Gf128 gf128_reduce256(uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3) {
    // Reduce p3 (bits 192..255) into (p1, p2) via * 0x87 = * (1 + X + X^2 + X^7)
    p1 ^= p3 ^ (p3 << 1) ^ (p3 << 2) ^ (p3 << 7);
    p2 ^= (p3 >> 63) ^ (p3 >> 62) ^ (p3 >> 57);
    // Reduce p2 (bits 128..191) into (p0, p1)
    p0 ^= p2 ^ (p2 << 1) ^ (p2 << 2) ^ (p2 << 7);
    p1 ^= (p2 >> 63) ^ (p2 >> 62) ^ (p2 >> 57);
    Gf128 r;
    r.lo = p0;
    r.hi = p1;
    return r;
}

// Accumulate unreduced 256-bit carryless product `a * b` into `(acc0..acc3)` via XOR.
// By `F_2`-linearity of `gf128_reduce256` (`MagnetarFormal.Field.reduceNeon_eq`),
// reduction can be deferred to once after an entire inner reduction loop!
__device__ __forceinline__ void gf128_mul_wide_acc(
    Gf128 a,
    Gf128 b,
    uint64_t &acc0,
    uint64_t &acc1,
    uint64_t &acc2,
    uint64_t &acc3
) {
    uint64_t z0_lo, z0_hi, z2_lo, z2_hi, z1_lo, z1_hi;
    clmul64(a.lo, b.lo, z0_lo, z0_hi);
    clmul64(a.hi, b.hi, z2_lo, z2_hi);
    clmul64(a.lo ^ a.hi, b.lo ^ b.hi, z1_lo, z1_hi);

    uint64_t mid_lo = z1_lo ^ z0_lo ^ z2_lo;
    uint64_t mid_hi = z1_hi ^ z0_hi ^ z2_hi;

    acc0 ^= z0_lo;
    acc1 ^= z0_hi ^ mid_lo;
    acc2 ^= z2_lo ^ mid_hi;
    acc3 ^= z2_hi;
}

// Full GF(2^128) multiply using 3-mul Karatsuba (saves 25% over schoolbook!).
__device__ __forceinline__ Gf128 gf128_mul(Gf128 a, Gf128 b) {
    uint64_t p0 = 0, p1 = 0, p2 = 0, p3 = 0;
    gf128_mul_wide_acc(a, b, p0, p1, p2, p3);
    return gf128_reduce256(p0, p1, p2, p3);
}

// Register-disciplined non-inlined helpers for multi-term degree-3 Gruen kernels,
// preventing ptxas from live-ranging 10+ simultaneous Karatsuba trees into 255-reg spills.
typedef struct {
    uint64_t p0;
    uint64_t p1;
    uint64_t p2;
    uint64_t p3;
} Gf256;

__device__ __noinline__ Gf128 gf128_mul_ni(Gf128 a, Gf128 b) {
    return gf128_mul(a, b);
}

__device__ __noinline__ Gf256 gf128_mul_wide_ni(Gf128 a, Gf128 b) {
    Gf256 r = {0ULL, 0ULL, 0ULL, 0ULL};
    gf128_mul_wide_acc(a, b, r.p0, r.p1, r.p2, r.p3);
    return r;
}

// Fast path: skip multiply when `lam == 0` (common on coset 0, block 0!).
__device__ __forceinline__ Gf128 gf128_mul_opt(Gf128 lam, Gf128 w) {
    if ((lam.lo | lam.hi) == 0ULL) {
        return {0ULL, 0ULL};
    }
    return gf128_mul(lam, w);
}

__device__ __forceinline__ Gf128 gf128_add(Gf128 a, Gf128 b) {
    Gf128 r;
    r.lo = a.lo ^ b.lo;
    r.hi = a.hi ^ b.hi;
    return r;
}

__device__ __forceinline__ Gf128 warp_reduce_gf128(Gf128 v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v.lo ^= __shfl_xor_sync(0xffffffffu, v.lo, mask);
        v.hi ^= __shfl_xor_sync(0xffffffffu, v.hi, mask);
    }
    return v;
}

// Multiply `a` by X^4 mod (X^128 + X^7 + X^2 + X + 1) — 6 integer ops, 0 IMAD!
__device__ __forceinline__ Gf128 gf128_mul_x4(Gf128 a) {
    uint64_t top = a.hi >> 60;
    uint64_t hi = (a.hi << 4) | (a.lo >> 60);
    uint64_t lo = (a.lo << 4) ^ top ^ (top << 1) ^ (top << 2) ^ (top << 7);
    return { lo, hi };
}

// Multiply `a` by X^8 mod (X^128 + X^7 + X^2 + X + 1) — 6 integer ops, 0 IMAD!
__device__ __forceinline__ Gf128 gf128_mul_x8(Gf128 a) {
    uint64_t top = a.hi >> 56;
    uint64_t hi = (a.hi << 8) | (a.lo >> 56);
    uint64_t lo = (a.lo << 8) ^ top ^ (top << 1) ^ (top << 2) ^ (top << 7);
    return { lo, hi };
}

// 32-bit Structure-of-Arrays (SoA) 256-entry byte table (`4 KiB`):
// Uses single-bank `LDS.32` instead of 4-bank `LDS.128` (3.5x fewer bank conflicts, 0 IMAD.WIDE!).
typedef struct {
    uint32_t t0[256];
    uint32_t t1[256];
    uint32_t t2[256];
    uint32_t t3[256];
} ByteLut256SoA;

__device__ __forceinline__ void build_byte_lut256_soa_coop(
    Gf128 lam,
    ByteLut256SoA &lut,
    uint32_t tid
) {
    Gf128 p[8];
    p[0] = lam;
    #pragma unroll
    for (int i = 1; i < 8; ++i) {
        uint64_t t = p[i - 1].hi >> 63;
        p[i] = { (p[i - 1].lo << 1) ^ (t * 0x87ULL), (p[i - 1].hi << 1) | (p[i - 1].lo >> 63) };
    }
    Gf128 acc = {0ULL, 0ULL};
    if (tid & 1u)   acc = gf128_add(acc, p[0]);
    if (tid & 2u)   acc = gf128_add(acc, p[1]);
    if (tid & 4u)   acc = gf128_add(acc, p[2]);
    if (tid & 8u)   acc = gf128_add(acc, p[3]);
    if (tid & 16u)  acc = gf128_add(acc, p[4]);
    if (tid & 32u)  acc = gf128_add(acc, p[5]);
    if (tid & 64u)  acc = gf128_add(acc, p[6]);
    if (tid & 128u) acc = gf128_add(acc, p[7]);
    lut.t0[tid] = (uint32_t)acc.lo;
    lut.t1[tid] = (uint32_t)(acc.lo >> 32);
    lut.t2[tid] = (uint32_t)acc.hi;
    lut.t3[tid] = (uint32_t)(acc.hi >> 32);
}

__device__ __forceinline__ Gf128 gf128_mul_lut256_soa(const ByteLut256SoA &lut, Gf128 w) {
    uint32_t btop = (uint32_t)((w.hi >> 56) & 0xFFULL);
    Gf128 acc = {
        ((uint64_t)lut.t1[btop] << 32) | lut.t0[btop],
        ((uint64_t)lut.t3[btop] << 32) | lut.t2[btop]
    };
    #pragma unroll
    for (int i = 6; i >= 0; --i) {
        acc = gf128_mul_x8(acc);
        uint32_t byte = (uint32_t)((w.hi >> (i * 8)) & 0xFFULL);
        acc.lo ^= ((uint64_t)lut.t1[byte] << 32) | lut.t0[byte];
        acc.hi ^= ((uint64_t)lut.t3[byte] << 32) | lut.t2[byte];
    }
    #pragma unroll
    for (int i = 7; i >= 0; --i) {
        acc = gf128_mul_x8(acc);
        uint32_t byte = (uint32_t)((w.lo >> (i * 8)) & 0xFFULL);
        acc.lo ^= ((uint64_t)lut.t1[byte] << 32) | lut.t0[byte];
        acc.hi ^= ((uint64_t)lut.t3[byte] << 32) | lut.t2[byte];
    }
    return acc;
}

// Per-warp 32-bit SoA 16-entry nibble table (`2 KiB` for 8 warps):
// Populated cooperatively by lanes 0..15 of each warp via `__syncwarp()` (0 block barriers!).
typedef struct {
    uint32_t t0[8][16];
    uint32_t t1[8][16];
    uint32_t t2[8][16];
    uint32_t t3[8][16];
} WarpNibLut16SoA;

__device__ __forceinline__ void build_warp_nib16_soa(
    Gf128 lam,
    WarpNibLut16SoA &lut,
    uint32_t wid,
    uint32_t lane
) {
    if (lane < 16u) {
        Gf128 p0 = lam;
        uint64_t c1 = p0.hi >> 63;
        Gf128 p1 = { (p0.lo << 1) ^ (c1 * 0x87ULL), (p0.hi << 1) | (p0.lo >> 63) };
        uint64_t c2 = p1.hi >> 63;
        Gf128 p2 = { (p1.lo << 1) ^ (c2 * 0x87ULL), (p1.hi << 1) | (p1.lo >> 63) };
        uint64_t c3 = p2.hi >> 63;
        Gf128 p3 = { (p2.lo << 1) ^ (c3 * 0x87ULL), (p2.hi << 1) | (p2.lo >> 63) };
        Gf128 acc = {0ULL, 0ULL};
        if (lane & 1u) acc = gf128_add(acc, p0);
        if (lane & 2u) acc = gf128_add(acc, p1);
        if (lane & 4u) acc = gf128_add(acc, p2);
        if (lane & 8u) acc = gf128_add(acc, p3);
        lut.t0[wid][lane] = (uint32_t)acc.lo;
        lut.t1[wid][lane] = (uint32_t)(acc.lo >> 32);
        lut.t2[wid][lane] = (uint32_t)acc.hi;
        lut.t3[wid][lane] = (uint32_t)(acc.hi >> 32);
    }
    __syncwarp();
}

__device__ __forceinline__ Gf128 gf128_mul_wnib16_soa(
    const WarpNibLut16SoA &lut,
    uint32_t wid,
    Gf128 w
) {
    uint32_t ntop = (uint32_t)((w.hi >> 60) & 0xFULL);
    Gf128 acc = {
        ((uint64_t)lut.t1[wid][ntop] << 32) | lut.t0[wid][ntop],
        ((uint64_t)lut.t3[wid][ntop] << 32) | lut.t2[wid][ntop]
    };
    #pragma unroll
    for (int i = 14; i >= 0; --i) {
        acc = gf128_mul_x4(acc);
        uint32_t nib = (uint32_t)((w.hi >> (i * 4)) & 0xFULL);
        acc.lo ^= ((uint64_t)lut.t1[wid][nib] << 32) | lut.t0[wid][nib];
        acc.hi ^= ((uint64_t)lut.t3[wid][nib] << 32) | lut.t2[wid][nib];
    }
    #pragma unroll
    for (int i = 15; i >= 0; --i) {
        acc = gf128_mul_x4(acc);
        uint32_t nib = (uint32_t)((w.lo >> (i * 4)) & 0xFULL);
        acc.lo ^= ((uint64_t)lut.t1[wid][nib] << 32) | lut.t0[wid][nib];
        acc.hi ^= ((uint64_t)lut.t3[wid][nib] << 32) | lut.t2[wid][nib];
    }
    return acc;
}

// ---------------------------------------------------------------------------
// Additive NTT twiddle helper (constant memory up to log_block <= 30)
// ---------------------------------------------------------------------------

__constant__ uint64_t c_basis_lo[30 * 30];
__constant__ uint64_t c_basis_hi[30 * 30];

__device__ __forceinline__ Gf128 eval_twiddle(int k, uint32_t block_idx) {
    uint64_t alo = 0, ahi = 0;
    const int base = k * 30;
    int t = 0;
    while (block_idx != 0) {
        int tz = __ffs(block_idx) - 1;
        t += tz;
        alo ^= c_basis_lo[base + t];
        ahi ^= c_basis_hi[base + t];
        block_idx >>= (tz + 1);
        t += 1;
    }
    Gf128 r;
    r.lo = alo;
    r.hi = ahi;
    return r;
}

// ---------------------------------------------------------------------------
// Kernel 1: Transpose row-major `poly` (m x n) into column-major `cols` (n x block)
//           and replicate coset 0 into all `num_cosets` cosets in a single pass.
// ---------------------------------------------------------------------------
extern "C" __global__ void transpose_replicate_kernel(
    const Gf128* __restrict__ poly,
    Gf128* __restrict__ cols,
    uint32_t m,
    uint32_t n,
    uint32_t block,
    uint32_t num_cosets,
    uint32_t row_mask
) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)m * (uint64_t)n;
    if (idx >= total) return;

    uint32_t r = (uint32_t)(idx / n);
    uint32_t c = (uint32_t)(idx % n);
    uint32_t dst_row = r ^ row_mask;
    Gf128 val = poly[idx];

    uint64_t col_base = (uint64_t)c * (uint64_t)block + dst_row;
    for (uint32_t cs = 0; cs < num_cosets; ++cs) {
        cols[col_base + (uint64_t)cs * m] = val;
    }
}

// ---------------------------------------------------------------------------
// Kernel 1b: Transpose a 4-column slice `[c0 .. c0+4)` from row-major `poly`
//            (m x poly_stride) into column-major `out_cols` (4 x block) and
//            replicate coset 0 into all `num_cosets` cosets in a single pass.
// ---------------------------------------------------------------------------
extern "C" __global__ void transpose_replicate_group_kernel(
    const Gf128* __restrict__ poly,
    Gf128* __restrict__ out_cols,
    uint32_t m,
    uint32_t poly_stride,
    uint32_t c0,
    uint32_t block,
    uint32_t num_cosets,
    uint32_t row_mask
) {
    uint64_t r = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= (uint64_t)m) return;

    uint32_t dst_row = (uint32_t)r ^ row_mask;
    uint64_t src_base = r * (uint64_t)poly_stride + c0;
    Gf128 v0 = poly[src_base + 0];
    Gf128 v1 = poly[src_base + 1];
    Gf128 v2 = poly[src_base + 2];
    Gf128 v3 = poly[src_base + 3];

    for (uint32_t cs = 0; cs < num_cosets; ++cs) {
        uint64_t off = (uint64_t)cs * m + dst_row;
        out_cols[0ULL * block + off] = v0;
        out_cols[1ULL * block + off] = v1;
        out_cols[2ULL * block + off] = v2;
        out_cols[3ULL * block + off] = v3;
    }
}

// ---------------------------------------------------------------------------
// Kernel 2a: Single additive NTT layer fallback (zero bank-conflict ALU path).
// ---------------------------------------------------------------------------
extern "C" __global__ void ntt_layer_kernel(
    Gf128* __restrict__ cols,
    int k,
    int log_msg,
    uint32_t n_cols,
    uint32_t num_cosets
) {
    uint32_t m = 1u << log_msg;
    uint32_t half_m = m >> 1;
    uint32_t half = 1u << k;
    uint32_t step = half << 1;
    uint64_t total_bfly = (uint64_t)n_cols * (uint64_t)num_cosets * (uint64_t)half_m;
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total_bfly) return;

    uint32_t c_global = (uint32_t)(tid / half_m);
    uint32_t coset_idx = c_global % num_cosets;
    uint32_t local_tid = (uint32_t)(tid % half_m);
    uint32_t b = local_tid >> k;
    uint32_t off = local_tid & (half - 1u);
    uint32_t base_block = coset_idx << (log_msg - k - 1);
    Gf128 lam = eval_twiddle(k, base_block + b);

    uint64_t i0 = (uint64_t)c_global * m + (uint64_t)b * step + off;
    uint64_t i1 = i0 + half;
    Gf128 u = cols[i0];
    Gf128 w = cols[i1];
    Gf128 t = gf128_add(u, gf128_mul_opt(lam, w));
    cols[i0] = t;
    cols[i1] = gf128_add(t, w);
}

// ---------------------------------------------------------------------------
// Kernel 2b: Four-Step Fused Outer NTT Stage (`k_hi` down to `k_lo`, `L = 1..=3` layers)
//            Tiles `TILE_LOW = 256` (4 KiB contiguous = 32 cache-lines coalesced!)
//            x `radix = 2^L <= 8` (`32 KiB` smem + `4 KiB` `ByteLut256SoA` = `36 KiB`, 256 threads).
//            All 256 threads share one uniform twiddle at a time and use the 16-step
//            32-bit SoA 256-entry byte LUT (`2x` fewer steps than nibble LUT, `0` IMAD.WIDE!).
// ---------------------------------------------------------------------------
extern "C" __global__ void ntt_fused_stage_kernel(
    Gf128* __restrict__ cols,
    int k_hi,
    int k_lo,
    int log_msg,
    uint32_t n_cols,
    uint32_t num_cosets
) {
    __shared__ Gf128 s_tile[8 * 256];
    __shared__ ByteLut256SoA s_blut;

    int L = k_hi - k_lo + 1;
    uint32_t radix = 1u << L;
    uint32_t half_radix = radix >> 1;
    uint32_t stride = 1u << k_lo;
    uint32_t m = 1u << log_msg;
    uint32_t group_span = radix << k_lo;
    uint32_t outer_groups = m >> (k_hi + 1);
    uint32_t low_tiles = stride >> 8; // stride >= 512 => divisible by 256!
    uint64_t tiles_per_coset = (uint64_t)outer_groups * (uint64_t)low_tiles;
    uint64_t total_tiles = (uint64_t)n_cols * (uint64_t)num_cosets * tiles_per_coset;

    uint64_t block_id = (uint64_t)blockIdx.x;
    if (block_id >= total_tiles) return;

    uint32_t c_global = (uint32_t)(block_id / tiles_per_coset);
    uint32_t rem = (uint32_t)(block_id % tiles_per_coset);
    uint32_t outer_grp = rem / low_tiles;
    uint32_t low_base = (rem % low_tiles) << 8;
    uint32_t coset_idx = c_global % num_cosets;
    uint64_t g_base = (uint64_t)c_global * m + (uint64_t)outer_grp * group_span + low_base;

    uint32_t tid = threadIdx.x;
    for (uint32_t j = 0; j < radix; ++j) {
        s_tile[(j << 8) | tid] = cols[g_base + (uint64_t)j * stride + tid];
    }
    __syncthreads();

    for (int rel_k = L - 1; rel_k >= 0; --rel_k) {
        int k = k_lo + rel_k;
        uint32_t half_r = 1u << rel_k;
        uint32_t step_r = half_r << 1;
        uint32_t num_b = half_radix >> rel_k;
        uint32_t base_block = (coset_idx << (log_msg - k - 1)) + (outer_grp << (L - 1 - rel_k));

        for (uint32_t b_rel = 0; b_rel < num_b; ++b_rel) {
            Gf128 lam = eval_twiddle(k, base_block + b_rel);
            bool lam_zero = ((lam.lo | lam.hi) == 0ULL);
            if (!lam_zero) {
                build_byte_lut256_soa_coop(lam, s_blut, tid);
                __syncthreads();
            }
            for (uint32_t off_rel = 0; off_rel < half_r; ++off_rel) {
                uint32_t j0 = b_rel * step_r + off_rel;
                uint32_t j1 = j0 + half_r;
                uint32_t s0 = (j0 << 8) | tid;
                uint32_t s1 = (j1 << 8) | tid;
                Gf128 u = s_tile[s0];
                Gf128 w = s_tile[s1];
                Gf128 t = lam_zero ? u : gf128_add(u, gf128_mul_lut256_soa(s_blut, w));
                s_tile[s0] = t;
                s_tile[s1] = gf128_add(t, w);
            }
            __syncthreads();
        }
    }

    for (uint32_t j = 0; j < radix; ++j) {
        cols[g_base + (uint64_t)j * stride + tid] = s_tile[(j << 8) | tid];
    }
}

// ---------------------------------------------------------------------------
// Kernel 3: Fused bottom up-to-9 layers (`top_k <= 8`, `sub_size <= 512` = 8 KiB, 256 threads)
//           - Block-uniform layer `k == 8` (256 threads): 16-step `ByteLut256SoA`!
//           - Warp-uniform layers `k in 5..=7`: 32-bit SoA warp nibble LUT via `__syncwarp()`!
//           - Sub-warp layers `k = 4..=0`: broadcast `s_lam` + pure-ALU Karatsuba!
// ---------------------------------------------------------------------------
extern "C" __global__ void ntt_fused_low_kernel(
    Gf128* __restrict__ cols,
    int top_k,
    int log_msg,
    uint32_t n_cols,
    uint32_t num_cosets
) {
    // Supported: top_k in 0..=8 (sub_size = 2..=512, threads = sub_size / 2 <= 256 = 8 warps).
    extern __shared__ Gf128 smem[];
    __shared__ union {
        ByteLut256SoA blut;
        WarpNibLut16SoA wlut;
        Gf128 lam[256];
    } s_aux;

    uint32_t sub_size = 1u << (top_k + 1);
    uint32_t half_sub = sub_size >> 1;
    uint32_t tid = threadIdx.x;
    if (tid >= half_sub) return;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;

    uint32_t m = 1u << log_msg;
    uint32_t subs_per_coset = m >> (top_k + 1);
    uint32_t sub_global = blockIdx.x;
    uint32_t total_subs = n_cols * num_cosets * subs_per_coset;
    if (sub_global >= total_subs) return;

    uint32_t c_global = sub_global / subs_per_coset;
    uint32_t local_sub = sub_global % subs_per_coset;
    uint32_t coset_idx = c_global % num_cosets;
    uint64_t g_base = (uint64_t)c_global * m + (uint64_t)local_sub * sub_size;

    smem[tid] = cols[g_base + tid];
    smem[tid + half_sub] = cols[g_base + tid + half_sub];
    __syncthreads();

    for (int k = top_k; k >= 0; --k) {
        uint32_t half = 1u << k;
        uint32_t step = half << 1;
        uint32_t b = tid >> k;
        uint32_t off = tid & (half - 1u);
        uint32_t base_block = (coset_idx << (log_msg - k - 1)) + (local_sub << (top_k - k));

        uint32_t i0 = b * step + off;
        uint32_t i1 = i0 + half;
        Gf128 u = smem[i0];
        Gf128 w = smem[i1];
        Gf128 t;

        if (k == 8 && half_sub == 256u) {
            Gf128 lam = eval_twiddle(8, base_block);
            if ((lam.lo | lam.hi) == 0ULL) {
                t = u;
            } else {
                build_byte_lut256_soa_coop(lam, s_aux.blut, tid);
                __syncthreads();
                t = gf128_add(u, gf128_mul_lut256_soa(s_aux.blut, w));
            }
        } else if (k >= 5) {
            Gf128 lam = eval_twiddle(k, base_block + b);
            if ((lam.lo | lam.hi) == 0ULL) {
                t = u;
            } else {
                build_warp_nib16_soa(lam, s_aux.wlut, wid, lane);
                t = gf128_add(u, gf128_mul_wnib16_soa(s_aux.wlut, wid, w));
            }
        } else {
            uint32_t num_b = half_sub >> k;
            if (tid < num_b) {
                s_aux.lam[tid] = eval_twiddle(k, base_block + tid);
            }
            __syncthreads();
            t = gf128_add(u, gf128_mul_opt(s_aux.lam[b], w));
        }
        smem[i0] = t;
        smem[i1] = gf128_add(t, w);
        __syncthreads();
    }

    cols[g_base + tid] = smem[tid];
    cols[g_base + tid + half_sub] = smem[tid + half_sub];
}

// ---------------------------------------------------------------------------
// Davies-Meyer SHA-256 (exact match to `crates/magnetar-fast/src/merkle.rs`)
// ---------------------------------------------------------------------------

__constant__ uint32_t c_sha256_k[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

__constant__ uint32_t c_leaf_iv[8] = {
    0x013a2ddbu, 0xe92e5782u, 0xfb28bdffu, 0x7dd51a4cu,
    0xf2d0ad43u, 0xb55239e1u, 0x769ac94bu, 0xe2cb2ad2u
};

__constant__ uint32_t c_node_iv[8] = {
    0x51dc7b2eu, 0xf73ca7c8u, 0x8f2dfc6bu, 0x779e18a1u,
    0x2f5cc2dbu, 0xc23004d6u, 0x5fd3e4efu, 0xcd30a411u
};

__device__ __forceinline__ uint32_t rotr(uint32_t x, uint32_t n) {
    return __funnelshift_r(x, x, n);
}

__device__ __forceinline__ uint32_t bswap32(uint32_t x) {
    return __byte_perm(x, 0u, 0x0123u);
}

// 16-register sliding message schedule SHA-256 compression (saves 48 registers vs w[64]).
__device__ __forceinline__ void sha256_compress(uint32_t st[8], uint32_t w[16]) {
    uint32_t a = st[0], b = st[1], c = st[2], d = st[3];
    uint32_t e = st[4], f = st[5], g = st[6], h = st[7];

    #pragma unroll
    for (int i = 0; i < 64; ++i) {
        uint32_t wi;
        if (i < 16) {
            wi = w[i];
        } else {
            uint32_t w15 = w[(i - 15) & 15];
            uint32_t w2  = w[(i - 2) & 15];
            uint32_t s0 = rotr(w15, 7) ^ rotr(w15, 18) ^ (w15 >> 3);
            uint32_t s1 = rotr(w2, 17) ^ rotr(w2, 19) ^ (w2 >> 10);
            wi = w[i & 15] + s0 + w[(i - 7) & 15] + s1;
            w[i & 15] = wi;
        }
        uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + S1 + ch + c_sha256_k[i] + wi;
        uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = S0 + maj;
        h = g; g = f; f = e; e = d + temp1;
        d = c; c = b; b = a; a = temp1 + temp2;
    }

    st[0] += a; st[1] += b; st[2] += c; st[3] += d;
    st[4] += e; st[5] += f; st[6] += g; st[7] += h;
}

// Kernel 4-full: Single-pass register-resident SHA-256 leaf hashing across all `num_cols` columns
//                (eliminates 10+ launches and hundreds of MiB of intermediate state DRAM R/W!).
extern "C" __global__ void sha256_leaves_full_kernel(
    uint32_t* __restrict__ out_leaves,
    const uint32_t* __restrict__ cols_u32,
    uint32_t block_len,
    uint32_t num_cols
) {
    uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= block_len) return;

    uint32_t st[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) st[i] = c_leaf_iv[i];

    const uint4* cols_u4 = reinterpret_cast<const uint4*>(cols_u32);
    for (uint32_t c0 = 0; c0 < num_cols; c0 += 4) {
        uint32_t w[16];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint4 v = cols_u4[(uint64_t)(c0 + c) * block_len + r];
            w[c * 4 + 0] = bswap32(v.x);
            w[c * 4 + 1] = bswap32(v.y);
            w[c * 4 + 2] = bswap32(v.z);
            w[c * 4 + 3] = bswap32(v.w);
        }
        sha256_compress(st, w);
    }

    uint64_t bit_len = (uint64_t)num_cols * 16ULL * 8ULL;
    uint32_t w_pad[16];
    w_pad[0] = 0x80000000u;
    #pragma unroll
    for (int i = 1; i < 14; ++i) w_pad[i] = 0u;
    w_pad[14] = (uint32_t)(bit_len >> 32);
    w_pad[15] = (uint32_t)(bit_len & 0xffffffffULL);
    sha256_compress(st, w_pad);

    uint64_t sbase = (uint64_t)r * 8ULL;
    #pragma unroll
    for (int i = 0; i < 8; ++i) out_leaves[sbase + i] = bswap32(st[i]);
}

// Kernel 4a..4c: Streaming 4-column leaf hashing (used when codeword > 4 GiB VRAM threshold).
extern "C" __global__ void sha256_leaves_init_kernel(uint32_t* __restrict__ states, uint32_t num_leaves) {
    uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= num_leaves) return;
    uint64_t base = (uint64_t)r * 8ULL;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        states[base + i] = c_leaf_iv[i];
    }
}

extern "C" __global__ void sha256_leaves_update4_kernel(
    uint32_t* __restrict__ states,
    const uint32_t* __restrict__ cols_u32,
    uint32_t block_len
) {
    uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= block_len) return;

    const uint4* cols_u4 = reinterpret_cast<const uint4*>(cols_u32);
    uint32_t w[16];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        uint4 v = cols_u4[(uint64_t)c * block_len + r];
        w[c * 4 + 0] = bswap32(v.x);
        w[c * 4 + 1] = bswap32(v.y);
        w[c * 4 + 2] = bswap32(v.z);
        w[c * 4 + 3] = bswap32(v.w);
    }

    uint32_t st[8];
    uint64_t sbase = (uint64_t)r * 8ULL;
    #pragma unroll
    for (int i = 0; i < 8; ++i) st[i] = states[sbase + i];

    sha256_compress(st, w);

    #pragma unroll
    for (int i = 0; i < 8; ++i) states[sbase + i] = st[i];
}

extern "C" __global__ void sha256_leaves_finalize_kernel(
    uint32_t* __restrict__ states,
    uint32_t block_len,
    uint64_t total_row_bytes
) {
    uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= block_len) return;

    uint64_t bit_len = total_row_bytes * 8ULL;
    uint32_t w[16];
    w[0] = 0x80000000u;
    #pragma unroll
    for (int i = 1; i < 14; ++i) w[i] = 0u;
    w[14] = (uint32_t)(bit_len >> 32);
    w[15] = (uint32_t)(bit_len & 0xffffffffULL);

    uint32_t st[8];
    uint64_t sbase = (uint64_t)r * 8ULL;
    #pragma unroll
    for (int i = 0; i < 8; ++i) st[i] = states[sbase + i];

    sha256_compress(st, w);

    #pragma unroll
    for (int i = 0; i < 8; ++i) states[sbase + i] = bswap32(st[i]);
}

// Kernel 5: Hash one entire internal level of the binary Merkle tree.
extern "C" __global__ void sha256_nodes_level_kernel(
    uint32_t* __restrict__ parents,
    const uint32_t* __restrict__ children,
    uint32_t level_size
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= level_size) return;

    uint32_t w[16];
    uint64_t cbase = (uint64_t)i * 16ULL;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        w[j] = bswap32(children[cbase + j]);
    }

    uint32_t st[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) st[j] = c_node_iv[j];

    sha256_compress(st, w);

    uint64_t pbase = (uint64_t)i * 8ULL;
    #pragma unroll
    for (int j = 0; j < 8; ++j) parents[pbase + j] = bswap32(st[j]);
}

// Kernel 5b: Deterministic Fiat-Shamir PoW grinder using 9-round SHA-256 midstate + `atomicMin`.
//            Returns the exact smallest nonce in `[base_nonce, base_nonce + total)` with
//            `leading_zeros(SHA-256(state || 0x03 || pow_bits_le || nonce_le)) >= pow_bits`,
//            matching `Transcript::grind_pow` bit-for-bit!
extern "C" __global__ void sha256_pow_grind_kernel(
    PowMidstate ms,
    uint32_t pow_bits,
    uint64_t base_nonce,
    uint32_t nonces_per_thread,
    unsigned long long* __restrict__ d_best
) {
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t start = base_nonce + tid * (uint64_t)nonces_per_thread;
    volatile unsigned long long* best_vol = d_best;
    if (start >= *best_vol) return;

    for (uint32_t step = 0; step < nonces_per_thread; ++step) {
        uint64_t cand = start + step;
        if ((step & 3u) == 0u && cand >= *best_vol) return;

        uint32_t w[16];
        #pragma unroll
        for (int i = 0; i < 9; ++i) w[i] = ms.w0_8[i];
        w[9]  = ms.pb3_hi | (bswap32((uint32_t)cand) >> 8);
        w[10] = bswap32((uint32_t)(cand >> 24));
        w[11] = ((uint32_t)(cand >> 56) << 24) | 0x00800000u;
        w[12] = 0u;
        w[13] = 0u;
        w[14] = 0u;
        w[15] = 360u;

        uint32_t a = ms.mid[0], b = ms.mid[1], c = ms.mid[2], d = ms.mid[3];
        uint32_t e = ms.mid[4], f = ms.mid[5], g = ms.mid[6], h = ms.mid[7];

        #pragma unroll
        for (int i = 9; i < 64; ++i) {
            uint32_t wi;
            if (i < 16) {
                wi = w[i];
            } else {
                uint32_t w15 = w[(i - 15) & 15];
                uint32_t w2  = w[(i - 2) & 15];
                uint32_t s0 = rotr(w15, 7) ^ rotr(w15, 18) ^ (w15 >> 3);
                uint32_t s1 = rotr(w2, 17) ^ rotr(w2, 19) ^ (w2 >> 10);
                wi = w[i & 15] + s0 + w[(i - 7) & 15] + s1;
                w[i & 15] = wi;
            }
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t temp1 = h + S1 + ch + c_sha256_k[i] + wi;
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t temp2 = S0 + maj;
            h = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }

        uint32_t h0 = 0x6a09e667u + a;
        if ((uint32_t)__clz(h0) >= pow_bits) {
            atomicMin(d_best, (unsigned long long)cand);
            return;
        }
    }
}

// ---------------------------------------------------------------------------
// Helper Kernel: Build `eq_table(tau[0..num_bits])` directly in VRAM (< 3 us, 0 PCIe H2D!).
// ---------------------------------------------------------------------------
extern "C" __global__ void build_eq_table_kernel(
    const Gf128* __restrict__ tau,
    Gf128* __restrict__ out,
    uint32_t num_bits
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t len = 1u << num_bits;
    if (idx >= len) return;

    Gf128 acc = { 1ULL, 0ULL };
    for (uint32_t bit = 0; bit < num_bits; ++bit) {
        Gf128 t = tau[bit];
        Gf128 factor = ((idx >> bit) & 1u) ? t : Gf128{ t.lo ^ 1ULL, t.hi };
        acc = gf128_mul(acc, factor);
    }
    out[idx] = acc;
}

// ---------------------------------------------------------------------------
// Kernel 6: Degree-2 product sum-check partial reduction (deferred 256-bit reduction
//           + warp-shuffle reduction) & LSB fold
// ---------------------------------------------------------------------------
extern "C" __global__ void sumcheck_product2_reduce_kernel(
    const Gf128* __restrict__ f,
    const Gf128* __restrict__ g,
    Gf128* __restrict__ out_c0,
    Gf128* __restrict__ out_c2,
    uint64_t half
) {
    __shared__ Gf128 s_w0[8];
    __shared__ Gf128 s_w2[8];

    uint32_t tid = threadIdx.x;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + tid;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;

    uint64_t a0_0 = 0, a0_1 = 0, a0_2 = 0, a0_3 = 0;
    uint64_t a2_0 = 0, a2_1 = 0, a2_2 = 0, a2_3 = 0;
    for (uint64_t i = idx; i < half; i += stride) {
        Gf128 f0 = f[2 * i];
        Gf128 f1 = f[2 * i + 1];
        Gf128 g0 = g[2 * i];
        Gf128 g1 = g[2 * i + 1];
        gf128_mul_wide_acc(f0, g0, a0_0, a0_1, a0_2, a0_3);
        gf128_mul_wide_acc(gf128_add(f0, f1), gf128_add(g0, g1), a2_0, a2_1, a2_2, a2_3);
    }

    Gf128 c0 = warp_reduce_gf128(gf128_reduce256(a0_0, a0_1, a0_2, a0_3));
    Gf128 c2 = warp_reduce_gf128(gf128_reduce256(a2_0, a2_1, a2_2, a2_3));

    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;
    if (lane == 0u) {
        s_w0[wid] = c0;
        s_w2[wid] = c2;
    }
    __syncthreads();

    if (wid == 0u) {
        uint32_t num_warps = blockDim.x >> 5;
        Gf128 b0 = (lane < num_warps) ? s_w0[lane] : Gf128{0ULL, 0ULL};
        Gf128 b2 = (lane < num_warps) ? s_w2[lane] : Gf128{0ULL, 0ULL};
        b0 = warp_reduce_gf128(b0);
        b2 = warp_reduce_gf128(b2);
        if (lane == 0u) {
            out_c0[blockIdx.x] = b0;
            out_c2[blockIdx.x] = b2;
        }
    }
}

extern "C" __global__ void fold_lsb_kernel(
    const Gf128* __restrict__ src,
    Gf128* __restrict__ dst,
    Gf128 r,
    uint64_t half
) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= half) return;
    Gf128 v0 = src[2 * i];
    Gf128 v1 = src[2 * i + 1];
    dst[i] = gf128_add(v0, gf128_mul(r, gf128_add(v0, v1)));
}

extern "C" __global__ void sumcheck_product2_final_kernel(
    const Gf128* __restrict__ in_c0,
    const Gf128* __restrict__ in_c2,
    Gf128* __restrict__ out_pair,
    uint32_t count
) {
    __shared__ Gf128 s_w0[8];
    __shared__ Gf128 s_w2[8];
    uint32_t tid = threadIdx.x;
    Gf128 a0 = {0ULL, 0ULL};
    Gf128 a2 = {0ULL, 0ULL};
    for (uint32_t i = tid; i < count; i += blockDim.x) {
        a0 = gf128_add(a0, in_c0[i]);
        a2 = gf128_add(a2, in_c2[i]);
    }
    a0 = warp_reduce_gf128(a0);
    a2 = warp_reduce_gf128(a2);
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;
    if (lane == 0u) {
        s_w0[wid] = a0;
        s_w2[wid] = a2;
    }
    __syncthreads();
    if (wid == 0u) {
        uint32_t num_warps = blockDim.x >> 5;
        Gf128 b0 = (lane < num_warps) ? s_w0[lane] : Gf128{0ULL, 0ULL};
        Gf128 b2 = (lane < num_warps) ? s_w2[lane] : Gf128{0ULL, 0ULL};
        b0 = warp_reduce_gf128(b0);
        b2 = warp_reduce_gf128(b2);
        if (lane == 0u) {
            out_pair[0] = b0;
            out_pair[1] = b2;
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 6b: Zero-Spill Templated Gruen Split-Eq Degree-3 R1CS Sum-Check
//            - Specializes `NEED_Q1 == false` (taken 1 - 2^-128 of rounds), eliminating
//              4 multiplies, `c[2*i+1]` global reads, and 255-register spilling!
//            - Preloads `eq_lo` into shared memory when `lo_len <= 1024` (<= 16 KiB).
//            - Packs `256 / lo_len` `hi_idx` rows per block when `lo_len < 256` so all
//              256 threads stay 100% utilized down to `1 << 12`!
//            - Defers 256->128 modular reduction across both inner and outer loops!
// ---------------------------------------------------------------------------
template <bool NEED_Q1>
__device__ void eq_r1cs_gruen_reduce_device(
    const Gf128* __restrict__ a,
    const Gf128* __restrict__ b,
    const Gf128* __restrict__ c,
    const Gf128* __restrict__ eq_lo,
    const Gf128* __restrict__ eq_hi,
    Gf128* __restrict__ out_q0,
    Gf128* __restrict__ out_q1,
    Gf128* __restrict__ out_q2,
    uint64_t half,
    uint32_t lo_bits
) {
    __shared__ Gf128 s_eq_lo[1024];
    __shared__ Gf128 s_w0[8];
    __shared__ Gf128 s_w1[8];
    __shared__ Gf128 s_w2[8];

    uint32_t tid = threadIdx.x;
    uint32_t lo_len = 1u << lo_bits;
    uint64_t hi_len = (half + lo_len - 1u) >> lo_bits;
    bool use_smem_eq = (lo_len <= 1024u);
    if (use_smem_eq) {
        for (uint32_t idx = tid; idx < lo_len; idx += blockDim.x) {
            s_eq_lo[idx] = eq_lo[idx];
        }
        __syncthreads();
    }

    uint64_t a0_0 = 0, a0_1 = 0, a0_2 = 0, a0_3 = 0;
    uint64_t a1_0 = 0, a1_1 = 0, a1_2 = 0, a1_3 = 0;
    uint64_t a2_0 = 0, a2_1 = 0, a2_2 = 0, a2_3 = 0;

    // Pack `hi_per_blk >= 1` rows into one 256-thread block whenever `lo_len < 256`.
    uint32_t hi_per_blk = (lo_len < blockDim.x) ? (blockDim.x >> lo_bits) : 1u;
    uint32_t sub_hi = (lo_len < blockDim.x) ? (tid >> lo_bits) : 0u;
    uint32_t sub_tid = (lo_len < blockDim.x) ? (tid & (lo_len - 1u)) : tid;
    uint32_t inner_step = (lo_len < blockDim.x) ? lo_len : blockDim.x;

    uint64_t hi_start = (uint64_t)blockIdx.x * hi_per_blk + sub_hi;
    uint64_t hi_stride = (uint64_t)gridDim.x * hi_per_blk;

    for (uint64_t hi_idx = hi_start; hi_idx < hi_len; hi_idx += hi_stride) {
        uint64_t h0_0 = 0, h0_1 = 0, h0_2 = 0, h0_3 = 0;
        uint64_t h1_0 = 0, h1_1 = 0, h1_2 = 0, h1_3 = 0;
        uint64_t h2_0 = 0, h2_1 = 0, h2_2 = 0, h2_3 = 0;
        uint64_t base = hi_idx << lo_bits;
        uint32_t lim = (base + lo_len <= half) ? lo_len : (uint32_t)(half - base);
        for (uint32_t lo_idx = sub_tid; lo_idx < lim; lo_idx += inner_step) {
            uint64_t i = base + lo_idx;
            Gf128 wl = use_smem_eq ? s_eq_lo[lo_idx] : eq_lo[lo_idx];
            Gf128 av0 = a[2 * i];
            Gf128 av1 = a[2 * i + 1];
            Gf128 bv0 = b[2 * i];
            Gf128 bv1 = b[2 * i + 1];
            Gf128 cv0 = c[2 * i];
            Gf128 da = gf128_add(av0, av1);
            Gf128 db = gf128_add(bv0, bv1);
            Gf128 u0 = gf128_add(gf128_mul_ni(av0, bv0), cv0);
            Gf128 u2 = gf128_mul_ni(da, db);
            Gf256 w0 = gf128_mul_wide_ni(wl, u0);
            h0_0 ^= w0.p0; h0_1 ^= w0.p1; h0_2 ^= w0.p2; h0_3 ^= w0.p3;
            Gf256 w2 = gf128_mul_wide_ni(wl, u2);
            h2_0 ^= w2.p0; h2_1 ^= w2.p1; h2_2 ^= w2.p2; h2_3 ^= w2.p3;
            if (NEED_Q1) {
                Gf128 cv1 = c[2 * i + 1];
                Gf128 mid = gf128_add(gf128_mul_ni(av0, db), gf128_mul_ni(da, bv0));
                Gf128 u1 = gf128_add(mid, gf128_add(cv0, cv1));
                Gf256 w1 = gf128_mul_wide_ni(wl, u1);
                h1_0 ^= w1.p0; h1_1 ^= w1.p1; h1_2 ^= w1.p2; h1_3 ^= w1.p3;
            }
        }
        Gf128 wh = eq_hi[hi_idx];
        Gf256 g0 = gf128_mul_wide_ni(wh, gf128_reduce256(h0_0, h0_1, h0_2, h0_3));
        a0_0 ^= g0.p0; a0_1 ^= g0.p1; a0_2 ^= g0.p2; a0_3 ^= g0.p3;
        Gf256 g2 = gf128_mul_wide_ni(wh, gf128_reduce256(h2_0, h2_1, h2_2, h2_3));
        a2_0 ^= g2.p0; a2_1 ^= g2.p1; a2_2 ^= g2.p2; a2_3 ^= g2.p3;
        if (NEED_Q1) {
            Gf256 g1 = gf128_mul_wide_ni(wh, gf128_reduce256(h1_0, h1_1, h1_2, h1_3));
            a1_0 ^= g1.p0; a1_1 ^= g1.p1; a1_2 ^= g1.p2; a1_3 ^= g1.p3;
        }
    }

    Gf128 q0 = warp_reduce_gf128(gf128_reduce256(a0_0, a0_1, a0_2, a0_3));
    Gf128 q2 = warp_reduce_gf128(gf128_reduce256(a2_0, a2_1, a2_2, a2_3));
    Gf128 q1 = NEED_Q1 ? warp_reduce_gf128(gf128_reduce256(a1_0, a1_1, a1_2, a1_3)) : Gf128{0ULL, 0ULL};

    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;
    if (lane == 0u) {
        s_w0[wid] = q0;
        s_w2[wid] = q2;
        if (NEED_Q1) s_w1[wid] = q1;
    }
    __syncthreads();

    if (wid == 0u) {
        uint32_t num_warps = blockDim.x >> 5;
        Gf128 b0 = (lane < num_warps) ? s_w0[lane] : Gf128{0ULL, 0ULL};
        Gf128 b2 = (lane < num_warps) ? s_w2[lane] : Gf128{0ULL, 0ULL};
        b0 = warp_reduce_gf128(b0);
        b2 = warp_reduce_gf128(b2);
        Gf128 b1 = {0ULL, 0ULL};
        if (NEED_Q1) {
            b1 = (lane < num_warps) ? s_w1[lane] : Gf128{0ULL, 0ULL};
            b1 = warp_reduce_gf128(b1);
        }
        if (lane == 0u) {
            out_q0[blockIdx.x] = b0;
            out_q1[blockIdx.x] = b1;
            out_q2[blockIdx.x] = b2;
        }
    }
}

extern "C" __global__ void eq_r1cs_gruen_reduce_noq1_kernel(
    const Gf128* __restrict__ a,
    const Gf128* __restrict__ b,
    const Gf128* __restrict__ c,
    const Gf128* __restrict__ eq_lo,
    const Gf128* __restrict__ eq_hi,
    Gf128* __restrict__ out_q0,
    Gf128* __restrict__ out_q1,
    Gf128* __restrict__ out_q2,
    uint64_t half,
    uint32_t lo_bits
) {
    eq_r1cs_gruen_reduce_device<false>(a, b, c, eq_lo, eq_hi, out_q0, out_q1, out_q2, half, lo_bits);
}

extern "C" __global__ void eq_r1cs_gruen_reduce_q1_kernel(
    const Gf128* __restrict__ a,
    const Gf128* __restrict__ b,
    const Gf128* __restrict__ c,
    const Gf128* __restrict__ eq_lo,
    const Gf128* __restrict__ eq_hi,
    Gf128* __restrict__ out_q0,
    Gf128* __restrict__ out_q1,
    Gf128* __restrict__ out_q2,
    uint64_t half,
    uint32_t lo_bits
) {
    eq_r1cs_gruen_reduce_device<true>(a, b, c, eq_lo, eq_hi, out_q0, out_q1, out_q2, half, lo_bits);
}

extern "C" __global__ void eq_r1cs_gruen_final_kernel(
    const Gf128* __restrict__ in_q0,
    const Gf128* __restrict__ in_q1,
    const Gf128* __restrict__ in_q2,
    Gf128* __restrict__ out_triple,
    uint32_t count
) {
    __shared__ Gf128 s_w0[8];
    __shared__ Gf128 s_w1[8];
    __shared__ Gf128 s_w2[8];
    uint32_t tid = threadIdx.x;
    Gf128 a0 = {0ULL, 0ULL}, a1 = {0ULL, 0ULL}, a2 = {0ULL, 0ULL};
    for (uint32_t i = tid; i < count; i += blockDim.x) {
        a0 = gf128_add(a0, in_q0[i]);
        a1 = gf128_add(a1, in_q1[i]);
        a2 = gf128_add(a2, in_q2[i]);
    }
    a0 = warp_reduce_gf128(a0);
    a1 = warp_reduce_gf128(a1);
    a2 = warp_reduce_gf128(a2);
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;
    if (lane == 0u) {
        s_w0[wid] = a0;
        s_w1[wid] = a1;
        s_w2[wid] = a2;
    }
    __syncthreads();
    if (wid == 0u) {
        uint32_t num_warps = blockDim.x >> 5;
        Gf128 b0 = (lane < num_warps) ? s_w0[lane] : Gf128{0ULL, 0ULL};
        Gf128 b1 = (lane < num_warps) ? s_w1[lane] : Gf128{0ULL, 0ULL};
        Gf128 b2 = (lane < num_warps) ? s_w2[lane] : Gf128{0ULL, 0ULL};
        b0 = warp_reduce_gf128(b0);
        b1 = warp_reduce_gf128(b1);
        b2 = warp_reduce_gf128(b2);
        if (lane == 0u) {
            out_triple[0] = b0;
            out_triple[1] = b1;
            out_triple[2] = b2;
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 6c: Simultaneous 2-array or 3-array LSB fold using 32-bit SoA 256-entry
//            byte table (`LDS.32`, 0 IMAD.WIDE, 3.5x fewer bank conflicts!).
// ---------------------------------------------------------------------------
extern "C" __global__ void fold_lsb_pair_kernel(
    const Gf128* __restrict__ f_src,
    const Gf128* __restrict__ g_src,
    Gf128* __restrict__ f_dst,
    Gf128* __restrict__ g_dst,
    Gf128 r,
    uint64_t half
) {
    __shared__ ByteLut256SoA s_lut;
    build_byte_lut256_soa_coop(r, s_lut, threadIdx.x);
    __syncthreads();
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= half) return;
    Gf128 f0 = f_src[2 * i], f1 = f_src[2 * i + 1];
    Gf128 g0 = g_src[2 * i], g1 = g_src[2 * i + 1];
    f_dst[i] = gf128_add(f0, gf128_mul_lut256_soa(s_lut, gf128_add(f0, f1)));
    g_dst[i] = gf128_add(g0, gf128_mul_lut256_soa(s_lut, gf128_add(g0, g1)));
}

extern "C" __global__ void fold_lsb_triple_kernel(
    const Gf128* __restrict__ a_src,
    const Gf128* __restrict__ b_src,
    const Gf128* __restrict__ c_src,
    Gf128* __restrict__ a_dst,
    Gf128* __restrict__ b_dst,
    Gf128* __restrict__ c_dst,
    Gf128 r,
    uint64_t half
) {
    __shared__ ByteLut256SoA s_lut;
    build_byte_lut256_soa_coop(r, s_lut, threadIdx.x);
    __syncthreads();
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= half) return;
    Gf128 a0 = a_src[2 * i], a1 = a_src[2 * i + 1];
    Gf128 b0 = b_src[2 * i], b1 = b_src[2 * i + 1];
    Gf128 c0 = c_src[2 * i], c1 = c_src[2 * i + 1];
    a_dst[i] = gf128_add(a0, gf128_mul_lut256_soa(s_lut, gf128_add(a0, a1)));
    b_dst[i] = gf128_add(b0, gf128_mul_lut256_soa(s_lut, gf128_add(b0, b1)));
    c_dst[i] = gf128_add(c0, gf128_mul_lut256_soa(s_lut, gf128_add(c0, c1)));
}

// ---------------------------------------------------------------------------
// Kernel 6d (Batch 2): 5-Array Dual-R1CS Gruen Split-Eq Degree-3 Sum-Check
//   Accelerates `VirtualSpartan`, all 10 `Precompile` Coprocessors (`UINT256`,
//   `KECCAK`, `SHA256`, `BLAKE3`, ...), and `MulDiv`:
//     `sum_x eq(tau, x) * (a1[x]*b1[x] + gamma * (a2[x]*b2[x]) + cc[x])`
//   Uses block-shared `ByteLut256SoA` for `gamma * (...)` (zero IMAD.WIDE on `gamma`),
//   `eq_lo` shared-memory caching, `hi_per_blk` sub-block packing, and deferred 256-bit reduction!
// ---------------------------------------------------------------------------
template <bool NEED_Q1>
__device__ void eq_dual_r1cs_gruen_reduce_device(
    const Gf128* __restrict__ a1,
    const Gf128* __restrict__ b1,
    const Gf128* __restrict__ a2,
    const Gf128* __restrict__ b2,
    const Gf128* __restrict__ cc,
    Gf128 gamma,
    const Gf128* __restrict__ eq_lo,
    const Gf128* __restrict__ eq_hi,
    Gf128* __restrict__ out_q0,
    Gf128* __restrict__ out_q1,
    Gf128* __restrict__ out_q2,
    uint64_t half,
    uint32_t lo_bits
) {
    __shared__ Gf128 s_eq_lo[1024];
    __shared__ ByteLut256SoA s_gamma_lut;
    __shared__ Gf128 s_w0[8];
    __shared__ Gf128 s_w1[8];
    __shared__ Gf128 s_w2[8];

    uint32_t tid = threadIdx.x;
    uint32_t lo_len = 1u << lo_bits;
    uint64_t hi_len = (half + lo_len - 1u) >> lo_bits;
    bool gamma_zero = ((gamma.lo | gamma.hi) == 0ULL);
    if (!gamma_zero) {
        build_byte_lut256_soa_coop(gamma, s_gamma_lut, tid);
    }
    bool use_smem_eq = (lo_len <= 1024u);
    if (use_smem_eq) {
        for (uint32_t idx = tid; idx < lo_len; idx += blockDim.x) {
            s_eq_lo[idx] = eq_lo[idx];
        }
    }
    __syncthreads();

    uint64_t acc0_0 = 0, acc0_1 = 0, acc0_2 = 0, acc0_3 = 0;
    uint64_t acc1_0 = 0, acc1_1 = 0, acc1_2 = 0, acc1_3 = 0;
    uint64_t acc2_0 = 0, acc2_1 = 0, acc2_2 = 0, acc2_3 = 0;

    uint32_t hi_per_blk = (lo_len < blockDim.x) ? (blockDim.x >> lo_bits) : 1u;
    uint32_t sub_hi = (lo_len < blockDim.x) ? (tid >> lo_bits) : 0u;
    uint32_t sub_tid = (lo_len < blockDim.x) ? (tid & (lo_len - 1u)) : tid;
    uint32_t inner_step = (lo_len < blockDim.x) ? lo_len : blockDim.x;

    uint64_t hi_start = (uint64_t)blockIdx.x * hi_per_blk + sub_hi;
    uint64_t hi_stride = (uint64_t)gridDim.x * hi_per_blk;

    for (uint64_t hi_idx = hi_start; hi_idx < hi_len; hi_idx += hi_stride) {
        uint64_t h0_0 = 0, h0_1 = 0, h0_2 = 0, h0_3 = 0;
        uint64_t h1_0 = 0, h1_1 = 0, h1_2 = 0, h1_3 = 0;
        uint64_t h2_0 = 0, h2_1 = 0, h2_2 = 0, h2_3 = 0;
        uint64_t base = hi_idx << lo_bits;
        uint32_t lim = (base + lo_len <= half) ? lo_len : (uint32_t)(half - base);
        for (uint32_t lo_idx = sub_tid; lo_idx < lim; lo_idx += inner_step) {
            uint64_t i = base + lo_idx;
            Gf128 wl = use_smem_eq ? s_eq_lo[lo_idx] : eq_lo[lo_idx];
            Gf128 u0 = a1[2 * i], u1 = a1[2 * i + 1];
            Gf128 v0 = b1[2 * i], v1 = b1[2 * i + 1];
            Gf128 x0 = a2[2 * i], x1 = a2[2 * i + 1];
            Gf128 y0 = b2[2 * i], y1 = b2[2 * i + 1];
            Gf128 z0 = cc[2 * i];
            Gf128 du = gf128_add(u0, u1);
            Gf128 dv = gf128_add(v0, v1);
            Gf128 dx = gf128_add(x0, x1);
            Gf128 dy = gf128_add(y0, y1);

            Gf128 xy0_g = gamma_zero ? Gf128{0ULL, 0ULL} : gf128_mul_lut256_soa(s_gamma_lut, gf128_mul_ni(x0, y0));
            Gf128 dxy_g = gamma_zero ? Gf128{0ULL, 0ULL} : gf128_mul_lut256_soa(s_gamma_lut, gf128_mul_ni(dx, dy));
            Gf128 term0 = gf128_add(gf128_add(gf128_mul_ni(u0, v0), xy0_g), z0);
            Gf128 term2 = gf128_add(gf128_mul_ni(du, dv), dxy_g);

            Gf256 w0 = gf128_mul_wide_ni(wl, term0);
            h0_0 ^= w0.p0; h0_1 ^= w0.p1; h0_2 ^= w0.p2; h0_3 ^= w0.p3;
            Gf256 w2 = gf128_mul_wide_ni(wl, term2);
            h2_0 ^= w2.p0; h2_1 ^= w2.p1; h2_2 ^= w2.p2; h2_3 ^= w2.p3;

            if (NEED_Q1) {
                Gf128 z1 = cc[2 * i + 1];
                Gf128 m1 = gf128_add(gf128_mul_ni(u0, dv), gf128_mul_ni(du, v0));
                Gf128 m2 = gamma_zero
                    ? Gf128{0ULL, 0ULL}
                    : gf128_mul_lut256_soa(
                          s_gamma_lut,
                          gf128_add(gf128_mul_ni(x0, dy), gf128_mul_ni(dx, y0))
                      );
                Gf128 term1 = gf128_add(gf128_add(m1, m2), gf128_add(z0, z1));
                Gf256 w1 = gf128_mul_wide_ni(wl, term1);
                h1_0 ^= w1.p0; h1_1 ^= w1.p1; h1_2 ^= w1.p2; h1_3 ^= w1.p3;
            }
        }
        Gf128 wh = eq_hi[hi_idx];
        Gf256 g0 = gf128_mul_wide_ni(wh, gf128_reduce256(h0_0, h0_1, h0_2, h0_3));
        acc0_0 ^= g0.p0; acc0_1 ^= g0.p1; acc0_2 ^= g0.p2; acc0_3 ^= g0.p3;
        Gf256 g2 = gf128_mul_wide_ni(wh, gf128_reduce256(h2_0, h2_1, h2_2, h2_3));
        acc2_0 ^= g2.p0; acc2_1 ^= g2.p1; acc2_2 ^= g2.p2; acc2_3 ^= g2.p3;
        if (NEED_Q1) {
            Gf256 g1 = gf128_mul_wide_ni(wh, gf128_reduce256(h1_0, h1_1, h1_2, h1_3));
            acc1_0 ^= g1.p0; acc1_1 ^= g1.p1; acc1_2 ^= g1.p2; acc1_3 ^= g1.p3;
        }
    }

    Gf128 q0 = warp_reduce_gf128(gf128_reduce256(acc0_0, acc0_1, acc0_2, acc0_3));
    Gf128 q2 = warp_reduce_gf128(gf128_reduce256(acc2_0, acc2_1, acc2_2, acc2_3));
    Gf128 q1 = NEED_Q1 ? warp_reduce_gf128(gf128_reduce256(acc1_0, acc1_1, acc1_2, acc1_3)) : Gf128{0ULL, 0ULL};

    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;
    if (lane == 0u) {
        s_w0[wid] = q0;
        s_w2[wid] = q2;
        if (NEED_Q1) s_w1[wid] = q1;
    }
    __syncthreads();

    if (wid == 0u) {
        uint32_t num_warps = blockDim.x >> 5;
        Gf128 b0 = (lane < num_warps) ? s_w0[lane] : Gf128{0ULL, 0ULL};
        Gf128 b2 = (lane < num_warps) ? s_w2[lane] : Gf128{0ULL, 0ULL};
        b0 = warp_reduce_gf128(b0);
        b2 = warp_reduce_gf128(b2);
        Gf128 b1 = {0ULL, 0ULL};
        if (NEED_Q1) {
            b1 = (lane < num_warps) ? s_w1[lane] : Gf128{0ULL, 0ULL};
            b1 = warp_reduce_gf128(b1);
        }
        if (lane == 0u) {
            out_q0[blockIdx.x] = b0;
            out_q1[blockIdx.x] = b1;
            out_q2[blockIdx.x] = b2;
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void eq_dual_r1cs_gruen_reduce_noq1_kernel(
    const Gf128* __restrict__ a1,
    const Gf128* __restrict__ b1,
    const Gf128* __restrict__ a2,
    const Gf128* __restrict__ b2,
    const Gf128* __restrict__ cc,
    Gf128 gamma,
    const Gf128* __restrict__ eq_lo,
    const Gf128* __restrict__ eq_hi,
    Gf128* __restrict__ out_q0,
    Gf128* __restrict__ out_q1,
    Gf128* __restrict__ out_q2,
    uint64_t half,
    uint32_t lo_bits
) {
    eq_dual_r1cs_gruen_reduce_device<false>(
        a1, b1, a2, b2, cc, gamma, eq_lo, eq_hi, out_q0, out_q1, out_q2, half, lo_bits
    );
}

extern "C" __global__ void eq_dual_r1cs_gruen_reduce_q1_kernel(
    const Gf128* __restrict__ a1,
    const Gf128* __restrict__ b1,
    const Gf128* __restrict__ a2,
    const Gf128* __restrict__ b2,
    const Gf128* __restrict__ cc,
    Gf128 gamma,
    const Gf128* __restrict__ eq_lo,
    const Gf128* __restrict__ eq_hi,
    Gf128* __restrict__ out_q0,
    Gf128* __restrict__ out_q1,
    Gf128* __restrict__ out_q2,
    uint64_t half,
    uint32_t lo_bits
) {
    eq_dual_r1cs_gruen_reduce_device<true>(
        a1, b1, a2, b2, cc, gamma, eq_lo, eq_hi, out_q0, out_q1, out_q2, half, lo_bits
    );
}

extern "C" __global__ void fold_lsb_5_kernel(
    const Gf128* __restrict__ a1_src,
    const Gf128* __restrict__ b1_src,
    const Gf128* __restrict__ a2_src,
    const Gf128* __restrict__ b2_src,
    const Gf128* __restrict__ cc_src,
    Gf128* __restrict__ a1_dst,
    Gf128* __restrict__ b1_dst,
    Gf128* __restrict__ a2_dst,
    Gf128* __restrict__ b2_dst,
    Gf128* __restrict__ cc_dst,
    Gf128 r,
    uint64_t half
) {
    __shared__ ByteLut256SoA s_lut;
    build_byte_lut256_soa_coop(r, s_lut, threadIdx.x);
    __syncthreads();
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= half) return;
    Gf128 u0 = a1_src[2 * i], u1 = a1_src[2 * i + 1];
    Gf128 v0 = b1_src[2 * i], v1 = b1_src[2 * i + 1];
    Gf128 x0 = a2_src[2 * i], x1 = a2_src[2 * i + 1];
    Gf128 y0 = b2_src[2 * i], y1 = b2_src[2 * i + 1];
    Gf128 z0 = cc_src[2 * i], z1 = cc_src[2 * i + 1];
    a1_dst[i] = gf128_add(u0, gf128_mul_lut256_soa(s_lut, gf128_add(u0, u1)));
    b1_dst[i] = gf128_add(v0, gf128_mul_lut256_soa(s_lut, gf128_add(v0, v1)));
    a2_dst[i] = gf128_add(x0, gf128_mul_lut256_soa(s_lut, gf128_add(x0, x1)));
    b2_dst[i] = gf128_add(y0, gf128_mul_lut256_soa(s_lut, gf128_add(y0, y1)));
    cc_dst[i] = gf128_add(z0, gf128_mul_lut256_soa(s_lut, gf128_add(z0, z1)));
}

// ---------------------------------------------------------------------------
// Kernel 7: Batched gather for resident GpuCommit opening (145 rows & ~1K siblings)
// ---------------------------------------------------------------------------
extern "C" __global__ void gather_rows_kernel(
    const Gf128* __restrict__ cols,
    const uint32_t* __restrict__ queries,
    Gf128* __restrict__ out_rows,
    uint32_t num_queries,
    uint32_t num_cols,
    uint32_t num_leaves
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = num_queries * num_cols;
    if (idx >= total) return;
    uint32_t qi = idx / num_cols;
    uint32_t c = idx % num_cols;
    uint32_t q = queries[qi];
    out_rows[idx] = cols[(uint64_t)c * num_leaves + q];
}

extern "C" __global__ void gather_hashes_kernel(
    const uint32_t* __restrict__ nodes_u32,
    const uint32_t* __restrict__ indices,
    uint32_t* __restrict__ out_u32,
    uint32_t count
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    uint64_t src = (uint64_t)indices[i] * 8ULL;
    uint64_t dst = (uint64_t)i * 8ULL;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        out_u32[dst + j] = nodes_u32[src + j];
    }
}

// Sanity test kernel: verify GF(2^128) multiply matches CPU bit-for-bit.
extern "C" __global__ void gf128_mul_batch_kernel(
    const Gf128* __restrict__ a,
    const Gf128* __restrict__ b,
    Gf128* __restrict__ out,
    uint32_t count
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    out[i] = gf128_mul(a[i], b[i]);
}

// ===========================================================================
// Kernel Group 8: Keccak-f[1600] & EVM-Native Keccak-256 (PQ BaseFold & PoW)
// ===========================================================================

__constant__ uint64_t c_keccak_rc[24] = {
    0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL, 0x8000000080008000ULL,
    0x000000000000808bULL, 0x0000000080000001ULL, 0x8000000080008081ULL, 0x8000000000008009ULL,
    0x000000000000008aULL, 0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000aULL,
    0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL, 0x8000000000008003ULL,
    0x8000000000008002ULL, 0x8000000000000080ULL, 0x000000000000800aULL, 0x800000008000000aULL,
    0x8000000080008081ULL, 0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL
};

__device__ __forceinline__ uint64_t bswap64_dev(uint64_t x) {
    uint32_t lo = __byte_perm((uint32_t)x, 0u, 0x0123u);
    uint32_t hi = __byte_perm((uint32_t)(x >> 32), 0u, 0x0123u);
    return ((uint64_t)lo << 32) | (uint64_t)hi;
}

__device__ __forceinline__ uint64_t rotl64_dev(uint64_t x, uint32_t s) {
    return (x << s) | (x >> (64u - s));
}

// Zero-spill register-resident Keccak-f[1600] using compile-time constant indices
// for in-place 24-step Rho+Pi cycle and 5-lane row Chi (`0` stack frame, `0` spills!).
__device__ __forceinline__ void keccak_f1600_device(uint64_t (&st)[25]) {
    #pragma unroll 1
    for (int rnd = 0; rnd < 24; ++rnd) {
        uint64_t c0 = st[0] ^ st[5] ^ st[10] ^ st[15] ^ st[20];
        uint64_t c1 = st[1] ^ st[6] ^ st[11] ^ st[16] ^ st[21];
        uint64_t c2 = st[2] ^ st[7] ^ st[12] ^ st[17] ^ st[22];
        uint64_t c3 = st[3] ^ st[8] ^ st[13] ^ st[18] ^ st[23];
        uint64_t c4 = st[4] ^ st[9] ^ st[14] ^ st[19] ^ st[24];

        uint64_t d0 = c4 ^ rotl64_dev(c1, 1u);
        uint64_t d1 = c0 ^ rotl64_dev(c2, 1u);
        uint64_t d2 = c1 ^ rotl64_dev(c3, 1u);
        uint64_t d3 = c2 ^ rotl64_dev(c4, 1u);
        uint64_t d4 = c3 ^ rotl64_dev(c0, 1u);

        st[0] ^= d0; st[5] ^= d0; st[10] ^= d0; st[15] ^= d0; st[20] ^= d0;
        st[1] ^= d1; st[6] ^= d1; st[11] ^= d1; st[16] ^= d1; st[21] ^= d1;
        st[2] ^= d2; st[7] ^= d2; st[12] ^= d2; st[17] ^= d2; st[22] ^= d2;
        st[3] ^= d3; st[8] ^= d3; st[13] ^= d3; st[18] ^= d3; st[23] ^= d3;
        st[4] ^= d4; st[9] ^= d4; st[14] ^= d4; st[19] ^= d4; st[24] ^= d4;

        uint64_t t = st[1];
        uint64_t u;
        #define KECCAK_PI_RHO(dst, rot) do { u = st[dst]; st[dst] = rotl64_dev(t, rot); t = u; } while (0)
        KECCAK_PI_RHO(10,  1u);
        KECCAK_PI_RHO( 7,  3u);
        KECCAK_PI_RHO(11,  6u);
        KECCAK_PI_RHO(17, 10u);
        KECCAK_PI_RHO(18, 15u);
        KECCAK_PI_RHO( 3, 21u);
        KECCAK_PI_RHO( 5, 28u);
        KECCAK_PI_RHO(16, 36u);
        KECCAK_PI_RHO( 8, 45u);
        KECCAK_PI_RHO(21, 55u);
        KECCAK_PI_RHO(24,  2u);
        KECCAK_PI_RHO( 4, 14u);
        KECCAK_PI_RHO(15, 27u);
        KECCAK_PI_RHO(23, 41u);
        KECCAK_PI_RHO(19, 56u);
        KECCAK_PI_RHO(13,  8u);
        KECCAK_PI_RHO(12, 25u);
        KECCAK_PI_RHO( 2, 43u);
        KECCAK_PI_RHO(20, 62u);
        KECCAK_PI_RHO(14, 18u);
        KECCAK_PI_RHO(22, 39u);
        KECCAK_PI_RHO( 9, 61u);
        KECCAK_PI_RHO( 6, 20u);
        KECCAK_PI_RHO( 1, 44u);
        #undef KECCAK_PI_RHO

        #define KECCAK_CHI_ROW(b) do { \
            uint64_t r0 = st[(b)+0], r1 = st[(b)+1], r2 = st[(b)+2], r3 = st[(b)+3], r4 = st[(b)+4]; \
            st[(b)+0] = r0 ^ ((~r1) & r2); \
            st[(b)+1] = r1 ^ ((~r2) & r3); \
            st[(b)+2] = r2 ^ ((~r3) & r4); \
            st[(b)+3] = r3 ^ ((~r4) & r0); \
            st[(b)+4] = r4 ^ ((~r0) & r1); \
        } while (0)
        KECCAK_CHI_ROW(0);
        KECCAK_CHI_ROW(5);
        KECCAK_CHI_ROW(10);
        KECCAK_CHI_ROW(15);
        KECCAK_CHI_ROW(20);
        #undef KECCAK_CHI_ROW

        st[0] ^= c_keccak_rc[rnd];
    }
}

extern "C" __global__ void keccak256_pow_grind_kernel(
    uint64_t s0,
    uint64_t s1,
    uint64_t s2,
    uint64_t s3,
    uint32_t pow_bits,
    uint64_t base_nonce,
    uint32_t nonces_per_thread,
    unsigned long long* __restrict__ best_nonce
) {
    uint64_t tid_global = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t start = base_nonce + tid_global * (uint64_t)nonces_per_thread;
    uint64_t w7 = bswap64_dev(3ULL);
    uint64_t w11 = bswap64_dev((uint64_t)pow_bits);
    uint32_t shift = 64u - pow_bits;

    for (uint32_t step = 0; step < nonces_per_thread; ++step) {
        if (*best_nonce <= start + step) break;
        uint64_t cand = start + step;
        uint64_t st[25];
        st[0] = s0; st[1] = s1; st[2] = s2; st[3] = s3;
        st[4] = 0ULL; st[5] = 0ULL; st[6] = 0ULL; st[7] = w7;
        st[8] = 0ULL; st[9] = 0ULL; st[10] = 0ULL; st[11] = w11;
        st[12] = 0ULL; st[13] = 0ULL; st[14] = 0ULL; st[15] = bswap64_dev(cand);
        st[16] = 0x8000000000000001ULL;
        st[17] = 0ULL; st[18] = 0ULL; st[19] = 0ULL; st[20] = 0ULL;
        st[21] = 0ULL; st[22] = 0ULL; st[23] = 0ULL; st[24] = 0ULL;
        keccak_f1600_device(st);
        uint64_t top64 = bswap64_dev(st[0]);
        if ((top64 >> shift) == 0ULL) {
            atomicMin(best_nonce, (unsigned long long)cand);
            break;
        }
    }
}

extern "C" __global__ void keccak256_cosets_gf128_kernel(
    const Gf128* __restrict__ cw,
    uint64_t* __restrict__ out_leaves_u64,
    uint32_t num_leaves
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_leaves) return;
    const Gf128* src = cw + (uint64_t)idx * 8ULL;
    uint64_t st[25];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        Gf128 v = src[i];
        st[2 * i]     = bswap64_dev(v.hi);
        st[2 * i + 1] = bswap64_dev(v.lo);
    }
    st[16] = 0x8000000000000001ULL;
    #pragma unroll
    for (int i = 17; i < 25; ++i) st[i] = 0ULL;
    keccak_f1600_device(st);

    uint64_t* dst = out_leaves_u64 + (uint64_t)idx * 4ULL;
    dst[0] = st[0];
    dst[1] = st[1];
    dst[2] = st[2];
    dst[3] = st[3];
}

typedef struct __align__(16) {
    Gf128 lo;
    Gf128 hi;
} Gf256Ext;

extern "C" __global__ void keccak256_cosets_gf256_kernel(
    const Gf256Ext* __restrict__ cw,
    uint64_t* __restrict__ out_leaves_u64,
    uint32_t num_leaves
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_leaves) return;
    const Gf256Ext* src = cw + (uint64_t)idx * 8ULL;

    // First 136-byte sponge block: elements 0..3 (16 u64s) + first u64 of element 4 (`e4.hi.hi`).
    uint64_t st[25];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        Gf256Ext e = src[i];
        st[4 * i + 0] = bswap64_dev(e.hi.hi);
        st[4 * i + 1] = bswap64_dev(e.hi.lo);
        st[4 * i + 2] = bswap64_dev(e.lo.hi);
        st[4 * i + 3] = bswap64_dev(e.lo.lo);
    }
    Gf256Ext e4 = src[4];
    st[16] = bswap64_dev(e4.hi.hi);
    #pragma unroll
    for (int i = 17; i < 25; ++i) st[i] = 0ULL;
    keccak_f1600_device(st);

    // Second 120-byte sponge block: remaining 3 u64s of e4 + elements 5..7 (12 u64s) = 15 u64s.
    st[0] ^= bswap64_dev(e4.hi.lo);
    st[1] ^= bswap64_dev(e4.lo.hi);
    st[2] ^= bswap64_dev(e4.lo.lo);
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        Gf256Ext e = src[5 + i];
        st[3 + 4 * i + 0] ^= bswap64_dev(e.hi.hi);
        st[3 + 4 * i + 1] ^= bswap64_dev(e.hi.lo);
        st[3 + 4 * i + 2] ^= bswap64_dev(e.lo.hi);
        st[3 + 4 * i + 3] ^= bswap64_dev(e.lo.lo);
    }
    st[15] ^= 0x0000000000000001ULL;
    st[16] ^= 0x8000000000000000ULL;
    keccak_f1600_device(st);

    uint64_t* dst = out_leaves_u64 + (uint64_t)idx * 4ULL;
    dst[0] = st[0];
    dst[1] = st[1];
    dst[2] = st[2];
    dst[3] = st[3];
}

extern "C" __global__ void keccak256_nodes_level_kernel(
    uint64_t* __restrict__ parents_u64,
    const uint64_t* __restrict__ children_u64,
    uint32_t level_size
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= level_size) return;
    const uint64_t* ch = children_u64 + (uint64_t)idx * 8ULL;
    uint64_t st[25];
    #pragma unroll
    for (int i = 0; i < 8; ++i) st[i] = ch[i];
    st[8] = 0x0000000000000001ULL;
    #pragma unroll
    for (int i = 9; i < 16; ++i) st[i] = 0ULL;
    st[16] = 0x8000000000000000ULL;
    #pragma unroll
    for (int i = 17; i < 25; ++i) st[i] = 0ULL;
    keccak_f1600_device(st);

    uint64_t* dst = parents_u64 + (uint64_t)idx * 4ULL;
    dst[0] = st[0];
    dst[1] = st[1];
    dst[2] = st[2];
    dst[3] = st[3];
}

// ===========================================================================
// Kernel Group 9: GF(2^256) Tower Arithmetic & DualBaseFold Codeword Folding
// ===========================================================================

__constant__ Gf128 c_subspace_sk[28];
__constant__ Gf128 c_subspace_inv_sk[28];

__device__ __forceinline__ Gf128 gf128_mul_x127_dev(Gf128 u) {
    uint64_t b0_hi = (u.lo & 1ULL) << 63;
    uint64_t q_lo = (u.lo >> 1) | (u.hi << 63);
    uint64_t q_hi = u.hi >> 1;
    uint64_t qh_lo = q_hi & ((1ULL << 57) - 1ULL);
    uint64_t qh_top = q_hi >> 57;

    uint64_t lo_prod = q_lo ^ (q_lo << 1) ^ (q_lo << 2) ^ (q_lo << 7);
    uint64_t mid_carry = (q_lo >> 63) ^ (q_lo >> 62) ^ (q_lo >> 57);
    uint64_t hi_prod = qh_lo ^ (qh_lo << 1) ^ (qh_lo << 2) ^ (qh_lo << 7);

    uint64_t p = qh_top ^ (qh_top << 1) ^ (qh_top << 2) ^ (qh_top << 7);
    uint64_t p_in_hi = (p & 0x7FULL) << 57;
    uint64_t t = p >> 7;
    uint64_t t_red_lo = t ^ (t << 1) ^ (t << 2) ^ (t << 7);

    Gf128 res;
    res.lo = lo_prod ^ t_red_lo;
    res.hi = b0_hi ^ mid_carry ^ hi_prod ^ p_in_hi;
    return res;
}

__device__ __forceinline__ Gf256Ext gf256_add_dev(Gf256Ext a, Gf256Ext b) {
    return Gf256Ext{ gf128_add(a.lo, b.lo), gf128_add(a.hi, b.hi) };
}

__device__ __forceinline__ Gf256Ext gf256_add_gf128_dev(Gf256Ext a, Gf128 s) {
    return Gf256Ext{ gf128_add(a.lo, s), a.hi };
}

__device__ __forceinline__ Gf256Ext gf256_mul_dev(Gf256Ext a, Gf256Ext b) {
    Gf128 p0 = gf128_mul_ni(a.lo, b.lo);
    Gf128 p1 = gf128_mul_ni(a.hi, b.hi);
    Gf128 p01 = gf128_mul_ni(gf128_add(a.lo, a.hi), gf128_add(b.lo, b.hi));
    return Gf256Ext{
        gf128_add(p0, gf128_mul_x127_dev(p1)),
        gf128_add(p01, p0)
    };
}

__device__ __forceinline__ Gf128 s_hat_eval_device(int layer_k, uint64_t domain_idx) {
    Gf128 t = { domain_idx, 0ULL };
    for (int j = 0; j < layer_k; ++j) {
        t = gf128_mul_ni(t, gf128_add(t, c_subspace_sk[j]));
    }
    return gf128_mul_ni(t, c_subspace_inv_sk[layer_k]);
}

extern "C" __global__ void replicate_1d_cosets_kernel(
    const Gf128* __restrict__ mono,
    Gf128* __restrict__ out_cw,
    uint32_t m,
    uint32_t num_cosets
) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)m * (uint64_t)num_cosets;
    if (idx >= total) return;
    out_cw[idx] = mono[idx & (m - 1u)];
}

extern "C" __global__ void basefold_fold_layer0_kernel(
    const Gf128* __restrict__ vk_cw,
    const Gf128* __restrict__ wit_cw,
    Gf256Ext* __restrict__ out_cw,
    Gf256Ext gamma,
    Gf256Ext alpha0,
    uint32_t half
) {
    __shared__ ByteLut256SoA s_glo;
    __shared__ ByteLut256SoA s_ghi;
    build_byte_lut256_soa_coop(gamma.lo, s_glo, threadIdx.x);
    build_byte_lut256_soa_coop(gamma.hi, s_ghi, threadIdx.x);
    __syncthreads();

    uint32_t p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= half) return;

    Gf128 vk0 = vk_cw[2u * p], vk1 = vk_cw[2u * p + 1u];
    Gf128 wt0 = wit_cw[2u * p], wt1 = wit_cw[2u * p + 1u];
    Gf256Ext y0 = {
        gf128_add(vk0, gf128_mul_lut256_soa(s_glo, wt0)),
        gf128_mul_lut256_soa(s_ghi, wt0)
    };
    Gf256Ext y1 = {
        gf128_add(vk1, gf128_mul_lut256_soa(s_glo, wt1)),
        gf128_mul_lut256_soa(s_ghi, wt1)
    };
    Gf128 lam = gf128_mul_ni(Gf128{ (uint64_t)(2u * p), 0ULL }, c_subspace_inv_sk[0]);
    Gf256Ext dy = gf256_add_dev(y0, y1);
    out_cw[p] = gf256_add_dev(y0, gf256_mul_dev(gf256_add_gf128_dev(alpha0, lam), dy));
}

extern "C" __global__ void basefold_fold_layer_gf256_kernel(
    const Gf256Ext* __restrict__ in_cw,
    Gf256Ext* __restrict__ out_cw,
    int layer_k,
    Gf256Ext alpha,
    uint32_t half
) {
    uint32_t p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= half) return;

    Gf256Ext y0 = in_cw[2u * p];
    Gf256Ext y1 = in_cw[2u * p + 1u];
    uint64_t dom = ((uint64_t)(2u * p)) << layer_k;
    Gf128 lam = s_hat_eval_device(layer_k, dom);
    out_cw[p] = gf256_add_dev(y0, gf256_mul_dev(gf256_add_gf128_dev(alpha, lam), gf256_add_dev(y0, y1)));
}

extern "C" __global__ void gather_cosets_gf128_kernel(
    const Gf128* __restrict__ cw,
    const uint32_t* __restrict__ queries,
    Gf128* __restrict__ out_cosets,
    uint32_t num_queries
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = num_queries * 8u;
    if (idx >= total) return;
    uint32_t qi = idx >> 3;
    uint32_t lane = idx & 7u;
    uint64_t base = (uint64_t)queries[qi] * 8ULL;
    out_cosets[idx] = cw[base + lane];
}

// ===========================================================================
// Kernel Group 10: Streaming GpuCommit Gather, Ligerito Fold & MosaicPCS
// ===========================================================================

extern "C" __global__ void gather_group_rows_kernel(
    const Gf128* __restrict__ group_cols,
    const uint32_t* __restrict__ queries,
    Gf128* __restrict__ out_rows,
    uint32_t num_queries,
    uint32_t total_cols,
    uint32_t c0,
    uint32_t group_width,
    uint32_t block
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = num_queries * group_width;
    if (idx >= total) return;
    uint32_t qi = idx / group_width;
    uint32_t g = idx % group_width;
    uint32_t q = queries[qi];
    out_rows[(uint64_t)qi * total_cols + c0 + g] = group_cols[(uint64_t)g * block + q];
}

extern "C" __global__ void ligerito_fold_rows_kernel(
    const Gf128* __restrict__ poly,
    const Gf128* __restrict__ eq_row,
    Gf128* __restrict__ out_u,
    uint32_t m0,
    uint32_t n0,
    uint32_t row_mask
) {
    __shared__ Gf128 s_w[8];
    uint32_t col = blockIdx.y;
    if (col >= n0) return;

    uint32_t tid = threadIdx.x;
    uint64_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
    for (uint32_t r = blockIdx.x * blockDim.x + tid; r < m0; r += gridDim.x * blockDim.x) {
        uint32_t phys = r ^ row_mask;
        Gf128 p = poly[(uint64_t)phys * n0 + col];
        Gf128 w = eq_row[r];
        Gf256 prod = gf128_mul_wide_ni(p, w);
        acc0 ^= prod.p0; acc1 ^= prod.p1; acc2 ^= prod.p2; acc3 ^= prod.p3;
    }
    Gf128 sum = warp_reduce_gf128(gf128_reduce256(acc0, acc1, acc2, acc3));
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;
    if (lane == 0u) s_w[wid] = sum;
    __syncthreads();
    if (wid == 0u) {
        uint32_t nw = blockDim.x >> 5;
        Gf128 b = (lane < nw) ? s_w[lane] : Gf128{0ULL, 0ULL};
        b = warp_reduce_gf128(b);
        if (lane == 0u) {
            atomicXor((unsigned long long*)&out_u[col].lo, (unsigned long long)b.lo);
            atomicXor((unsigned long long*)&out_u[col].hi, (unsigned long long)b.hi);
        }
    }
}

extern "C" __global__ void ligerito_fold_cols_kernel(
    const Gf128* __restrict__ poly,
    const Gf128* __restrict__ eq_col,
    Gf128* __restrict__ out_v,
    uint32_t m0,
    uint32_t n0,
    uint32_t row_mask
) {
    __shared__ Gf128 s_eq[256];
    for (uint32_t c = threadIdx.x; c < n0; c += blockDim.x) {
        s_eq[c] = eq_col[c];
    }
    __syncthreads();

    uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= m0) return;
    uint32_t phys = r ^ row_mask;
    const Gf128* row_ptr = poly + (uint64_t)phys * n0;
    uint64_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
    for (uint32_t c = 0; c < n0; ++c) {
        Gf256 prod = gf128_mul_wide_ni(row_ptr[c], s_eq[c]);
        acc0 ^= prod.p0; acc1 ^= prod.p1; acc2 ^= prod.p2; acc3 ^= prod.p3;
    }
    out_v[r] = gf128_reduce256(acc0, acc1, acc2, acc3);
}

// 8 KiB shared-memory F_2-linear map LUT (`32` nibbles x `16` entries x `16` B).
typedef struct {
    Gf128 tbl[32][16];
} NibLut128;

__device__ __forceinline__ void build_nib_lut128_coop(
    const Gf128* __restrict__ weights128,
    NibLut128 &s_lut,
    uint32_t tid
) {
    for (uint32_t idx = tid; idx < 512u; idx += blockDim.x) {
        uint32_t nib = idx >> 4;
        uint32_t mask = idx & 15u;
        const Gf128* w = weights128 + nib * 4u;
        Gf128 acc = {0ULL, 0ULL};
        if (mask & 1u) acc = gf128_add(acc, w[0]);
        if (mask & 2u) acc = gf128_add(acc, w[1]);
        if (mask & 4u) acc = gf128_add(acc, w[2]);
        if (mask & 8u) acc = gf128_add(acc, w[3]);
        s_lut.tbl[nib][mask] = acc;
    }
}

__device__ __forceinline__ Gf128 eval_nib_lut128(const NibLut128 &s_lut, Gf128 x) {
    Gf128 acc = {0ULL, 0ULL};
    uint64_t lo = x.lo;
    #pragma unroll
    for (int n = 0; n < 16; ++n) {
        Gf128 v = s_lut.tbl[n][(uint32_t)(lo & 15ULL)];
        acc.lo ^= v.lo;
        acc.hi ^= v.hi;
        lo >>= 4;
    }
    uint64_t hi = x.hi;
    #pragma unroll
    for (int n = 0; n < 16; ++n) {
        Gf128 v = s_lut.tbl[16 + n][(uint32_t)(hi & 15ULL)];
        acc.lo ^= v.lo;
        acc.hi ^= v.hi;
        hi >>= 4;
    }
    return acc;
}

extern "C" __global__ void axpy_offset_kernel(
    Gf128* __restrict__ dst_w,
    const Gf128* __restrict__ eq_src,
    Gf128 scale,
    uint64_t offset,
    uint64_t len
) {
    __shared__ ByteLut256SoA s_lut;
    build_byte_lut256_soa_coop(scale, s_lut, threadIdx.x);
    __syncthreads();

    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) return;
    Gf128 cur = dst_w[offset + i];
    Gf128 add = gf128_mul_lut256_soa(s_lut, eq_src[i]);
    dst_w[offset + i] = gf128_add(cur, add);
}

extern "C" __global__ void mosaic_p1b_round7_kernel(
    const Gf128* __restrict__ d_poly,
    const Gf128* __restrict__ d_w,
    const Gf128* __restrict__ weights_g128,
    Gf128* __restrict__ out_c0,
    Gf128* __restrict__ out_c2,
    uint64_t half_len
) {
    __shared__ NibLut128 s_glut;
    __shared__ Gf128 s_w0[8];
    __shared__ Gf128 s_w2[8];
    uint32_t tid = threadIdx.x;
    build_nib_lut128_coop(weights_g128, s_glut, tid);
    __syncthreads();

    uint64_t a0_0 = 0, a0_1 = 0, a0_2 = 0, a0_3 = 0;
    uint64_t a2_0 = 0, a2_1 = 0, a2_2 = 0, a2_3 = 0;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + tid; i < half_len; i += stride) {
        Gf128 w0 = d_w[2 * i];
        Gf128 w1 = d_w[2 * i + 1];
        if (((w0.lo | w0.hi | w1.lo | w1.hi) == 0ULL)) continue;
        Gf128 p0 = d_poly[2 * i];
        Gf128 p1 = d_poly[2 * i + 1];
        Gf128 g0 = eval_nib_lut128(s_glut, p0);
        Gf128 dg = eval_nib_lut128(s_glut, gf128_add(p0, p1));
        Gf256 m0 = gf128_mul_wide_ni(g0, w0);
        a0_0 ^= m0.p0; a0_1 ^= m0.p1; a0_2 ^= m0.p2; a0_3 ^= m0.p3;
        Gf256 m2 = gf128_mul_wide_ni(dg, gf128_add(w0, w1));
        a2_0 ^= m2.p0; a2_1 ^= m2.p1; a2_2 ^= m2.p2; a2_3 ^= m2.p3;
    }

    Gf128 c0 = warp_reduce_gf128(gf128_reduce256(a0_0, a0_1, a0_2, a0_3));
    Gf128 c2 = warp_reduce_gf128(gf128_reduce256(a2_0, a2_1, a2_2, a2_3));
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;
    if (lane == 0u) { s_w0[wid] = c0; s_w2[wid] = c2; }
    __syncthreads();
    if (wid == 0u) {
        uint32_t nw = blockDim.x >> 5;
        Gf128 b0 = warp_reduce_gf128((lane < nw) ? s_w0[lane] : Gf128{0ULL, 0ULL});
        Gf128 b2 = warp_reduce_gf128((lane < nw) ? s_w2[lane] : Gf128{0ULL, 0ULL});
        if (lane == 0u) { out_c0[blockIdx.x] = b0; out_c2[blockIdx.x] = b2; }
    }
}

extern "C" __global__ void mosaic_p1b_round8_kernel(
    const Gf128* __restrict__ d_poly,
    const Gf128* __restrict__ d_w,
    const Gf128* __restrict__ weights_g128,
    Gf128 r7,
    Gf128* __restrict__ out_c0,
    Gf128* __restrict__ out_c2,
    uint64_t quarter_len
) {
    __shared__ NibLut128 s_glut;
    __shared__ ByteLut256SoA s_r7lut;
    __shared__ Gf128 s_w0[8];
    __shared__ Gf128 s_w2[8];
    uint32_t tid = threadIdx.x;
    build_nib_lut128_coop(weights_g128, s_glut, tid);
    build_byte_lut256_soa_coop(r7, s_r7lut, tid);
    __syncthreads();

    uint64_t a0_0 = 0, a0_1 = 0, a0_2 = 0, a0_3 = 0;
    uint64_t a2_0 = 0, a2_1 = 0, a2_2 = 0, a2_3 = 0;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t q = (uint64_t)blockIdx.x * blockDim.x + tid; q < quarter_len; q += stride) {
        uint64_t base = q * 4ULL;
        Gf128 w0 = d_w[base], w1 = d_w[base + 1], w2 = d_w[base + 2], w3 = d_w[base + 3];
        if (((w0.lo | w0.hi | w1.lo | w1.hi | w2.lo | w2.hi | w3.lo | w3.hi) == 0ULL)) continue;
        Gf128 p0 = d_poly[base], p1 = d_poly[base + 1], p2 = d_poly[base + 2], p3 = d_poly[base + 3];
        Gf128 lg0  = eval_nib_lut128(s_glut, p0);
        Gf128 lg01 = eval_nib_lut128(s_glut, gf128_add(p0, p1));
        Gf128 lg2  = eval_nib_lut128(s_glut, p2);
        Gf128 lg23 = eval_nib_lut128(s_glut, gf128_add(p2, p3));

        Gf128 gf0  = gf128_add(lg0, gf128_mul_lut256_soa(s_r7lut, lg01));
        Gf128 dgf  = gf128_add(gf128_add(lg0, lg2), gf128_mul_lut256_soa(s_r7lut, gf128_add(lg01, lg23)));
        Gf128 dw01 = gf128_add(w0, w1);
        Gf128 dw23 = gf128_add(w2, w3);
        Gf128 wf0  = gf128_add(w0, gf128_mul_lut256_soa(s_r7lut, dw01));
        Gf128 dwf  = gf128_add(gf128_add(w0, w2), gf128_mul_lut256_soa(s_r7lut, gf128_add(dw01, dw23)));

        Gf256 m0 = gf128_mul_wide_ni(gf0, wf0);
        a0_0 ^= m0.p0; a0_1 ^= m0.p1; a0_2 ^= m0.p2; a0_3 ^= m0.p3;
        Gf256 m2 = gf128_mul_wide_ni(dgf, dwf);
        a2_0 ^= m2.p0; a2_1 ^= m2.p1; a2_2 ^= m2.p2; a2_3 ^= m2.p3;
    }

    Gf128 c0 = warp_reduce_gf128(gf128_reduce256(a0_0, a0_1, a0_2, a0_3));
    Gf128 c2 = warp_reduce_gf128(gf128_reduce256(a2_0, a2_1, a2_2, a2_3));
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;
    if (lane == 0u) { s_w0[wid] = c0; s_w2[wid] = c2; }
    __syncthreads();
    if (wid == 0u) {
        uint32_t nw = blockDim.x >> 5;
        Gf128 b0 = warp_reduce_gf128((lane < nw) ? s_w0[lane] : Gf128{0ULL, 0ULL});
        Gf128 b2 = warp_reduce_gf128((lane < nw) ? s_w2[lane] : Gf128{0ULL, 0ULL});
        if (lane == 0u) { out_c0[blockIdx.x] = b0; out_c2[blockIdx.x] = b2; }
    }
}

extern "C" __global__ void mosaic_p1b_build_quarter_kernel(
    const Gf128* __restrict__ d_poly,
    const Gf128* __restrict__ d_w,
    Gf128* __restrict__ out_g_q,
    Gf128* __restrict__ out_w_q,
    const Gf128* __restrict__ weights_g128,
    Gf128 r7,
    Gf128 r8,
    uint64_t quarter_len
) {
    __shared__ NibLut128 s_glut;
    __shared__ ByteLut256SoA s_r7lut;
    __shared__ ByteLut256SoA s_r8lut;
    uint32_t tid = threadIdx.x;
    build_nib_lut128_coop(weights_g128, s_glut, tid);
    build_byte_lut256_soa_coop(r7, s_r7lut, tid);
    build_byte_lut256_soa_coop(r8, s_r8lut, tid);
    __syncthreads();

    uint64_t q = (uint64_t)blockIdx.x * blockDim.x + tid;
    if (q >= quarter_len) return;
    uint64_t base = q * 4ULL;

    Gf128 p0 = d_poly[base], p1 = d_poly[base + 1], p2 = d_poly[base + 2], p3 = d_poly[base + 3];
    Gf128 lg0  = eval_nib_lut128(s_glut, p0);
    Gf128 lg01 = eval_nib_lut128(s_glut, gf128_add(p0, p1));
    Gf128 lg2  = eval_nib_lut128(s_glut, p2);
    Gf128 lg23 = eval_nib_lut128(s_glut, gf128_add(p2, p3));
    Gf128 gf0  = gf128_add(lg0, gf128_mul_lut256_soa(s_r7lut, lg01));
    Gf128 dgf  = gf128_add(gf128_add(lg0, lg2), gf128_mul_lut256_soa(s_r7lut, gf128_add(lg01, lg23)));
    out_g_q[q] = gf128_add(gf0, gf128_mul_lut256_soa(s_r8lut, dgf));

    Gf128 w0 = d_w[base], w1 = d_w[base + 1], w2 = d_w[base + 2], w3 = d_w[base + 3];
    if (((w0.lo | w0.hi | w1.lo | w1.hi | w2.lo | w2.hi | w3.lo | w3.hi) == 0ULL)) {
        out_w_q[q] = Gf128{0ULL, 0ULL};
    } else {
        Gf128 dw01 = gf128_add(w0, w1);
        Gf128 dw23 = gf128_add(w2, w3);
        Gf128 wf0  = gf128_add(w0, gf128_mul_lut256_soa(s_r7lut, dw01));
        Gf128 dwf  = gf128_add(gf128_add(w0, w2), gf128_mul_lut256_soa(s_r7lut, gf128_add(dw01, dw23)));
        out_w_q[q] = gf128_add(wf0, gf128_mul_lut256_soa(s_r8lut, dwf));
    }
}

// Zero-multiply warp-ballot Ring-Switching 128-bit partial sum kernel!
extern "C" __global__ void mosaic_rs_partials_quad_kernel(
    const Gf128* __restrict__ d_poly,
    const Gf128* __restrict__ d_eq_q,
    Gf128 f0,
    Gf128 f1,
    Gf128 f2,
    Gf128 f3,
    Gf128* __restrict__ out_partials128,
    uint64_t quarter_len
) {
    __shared__ Gf128 s_eq[8][32];
    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    Gf128 f_arr[4] = { f0, f1, f2, f3 };

    // Thread `lane` (0..31) owns 4 bit positions: `lane`, `32 + lane`, `64 + lane`, `96 + lane`.
    Gf128 total_b0 = {0ULL, 0ULL};
    Gf128 total_b1 = {0ULL, 0ULL};
    Gf128 total_b2 = {0ULL, 0ULL};
    Gf128 total_b3 = {0ULL, 0ULL};

    // Per-lane accumulators across quads BEFORE scaling by `f_arr[c]` at the end!
    Gf128 c_acc[4][4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            c_acc[c][g] = Gf128{0ULL, 0ULL};
        }
    }

    uint64_t total_warps = ((uint64_t)gridDim.x * blockDim.x) >> 5;
    uint64_t warp_global = ((uint64_t)blockIdx.x * (blockDim.x >> 5)) + wid;

    for (uint64_t w_tile = warp_global; w_tile * 32ULL < quarter_len; w_tile += total_warps) {
        uint64_t q_idx = w_tile * 32ULL + lane;
        bool valid = (q_idx < quarter_len);
        s_eq[wid][lane] = valid ? d_eq_q[q_idx] : Gf128{0ULL, 0ULL};
        __syncwarp();

        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            Gf128 p = valid ? d_poly[q_idx * 4ULL + (uint64_t)c] : Gf128{0ULL, 0ULL};
            uint32_t limbs[4] = {
                (uint32_t)p.lo,
                (uint32_t)(p.lo >> 32),
                (uint32_t)p.hi,
                (uint32_t)(p.hi >> 32)
            };
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                uint32_t word32 = limbs[g];
                uint32_t my_mask = 0u;
                #pragma unroll
                for (int bit = 0; bit < 32; ++bit) {
                    uint32_t m = __ballot_sync(0xFFFFFFFFu, (word32 >> bit) & 1u);
                    if (lane == (uint32_t)bit) my_mask = m;
                }
                Gf128 acc = c_acc[c][g];
                while (my_mask != 0u) {
                    int j = __ffs(my_mask) - 1;
                    Gf128 e = s_eq[wid][j];
                    acc.lo ^= e.lo;
                    acc.hi ^= e.hi;
                    my_mask &= (my_mask - 1u);
                }
                c_acc[c][g] = acc;
            }
        }
        __syncwarp();
    }

    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        Gf128 fc = f_arr[c];
        total_b0 = gf128_add(total_b0, gf128_mul_ni(fc, c_acc[c][0]));
        total_b1 = gf128_add(total_b1, gf128_mul_ni(fc, c_acc[c][1]));
        total_b2 = gf128_add(total_b2, gf128_mul_ni(fc, c_acc[c][2]));
        total_b3 = gf128_add(total_b3, gf128_mul_ni(fc, c_acc[c][3]));
    }

    atomicXor((unsigned long long*)&out_partials128[lane].lo, (unsigned long long)total_b0.lo);
    atomicXor((unsigned long long*)&out_partials128[lane].hi, (unsigned long long)total_b0.hi);
    atomicXor((unsigned long long*)&out_partials128[32u + lane].lo, (unsigned long long)total_b1.lo);
    atomicXor((unsigned long long*)&out_partials128[32u + lane].hi, (unsigned long long)total_b1.hi);
    atomicXor((unsigned long long*)&out_partials128[64u + lane].lo, (unsigned long long)total_b2.lo);
    atomicXor((unsigned long long*)&out_partials128[64u + lane].hi, (unsigned long long)total_b2.hi);
    atomicXor((unsigned long long*)&out_partials128[96u + lane].lo, (unsigned long long)total_b3.lo);
    atomicXor((unsigned long long*)&out_partials128[96u + lane].hi, (unsigned long long)total_b3.hi);
}

extern "C" __global__ void mosaic_rs_round0_quad_kernel(
    const Gf128* __restrict__ d_poly,
    const Gf128* __restrict__ d_eq_q,
    const Gf128* __restrict__ weights_4x128,
    Gf128* __restrict__ out_c0,
    Gf128* __restrict__ out_c2,
    uint64_t quarter_len
) {
    __shared__ NibLut128 s_luts[4]; // 32 KiB: t0, t2, t01, t23
    __shared__ Gf128 s_w0[8];
    __shared__ Gf128 s_w2[8];
    uint32_t tid = threadIdx.x;
    for (int k = 0; k < 4; ++k) {
        build_nib_lut128_coop(weights_4x128 + k * 128, s_luts[k], tid);
    }
    __syncthreads();

    uint64_t a0_0 = 0, a0_1 = 0, a0_2 = 0, a0_3 = 0;
    uint64_t a2_0 = 0, a2_1 = 0, a2_2 = 0, a2_3 = 0;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t q = (uint64_t)blockIdx.x * blockDim.x + tid; q < quarter_len; q += stride) {
        Gf128 eq = d_eq_q[q];
        Gf128 a0  = eval_nib_lut128(s_luts[0], eq);
        Gf128 a2  = eval_nib_lut128(s_luts[1], eq);
        Gf128 a01 = eval_nib_lut128(s_luts[2], eq);
        Gf128 a23 = eval_nib_lut128(s_luts[3], eq);

        uint64_t base = q * 4ULL;
        Gf128 p0 = d_poly[base], p1 = d_poly[base + 1], p2 = d_poly[base + 2], p3 = d_poly[base + 3];
        Gf256 m00 = gf128_mul_wide_ni(p0, a0);
        Gf256 m02 = gf128_mul_wide_ni(p2, a2);
        a0_0 ^= m00.p0 ^ m02.p0; a0_1 ^= m00.p1 ^ m02.p1;
        a0_2 ^= m00.p2 ^ m02.p2; a0_3 ^= m00.p3 ^ m02.p3;

        Gf256 m20 = gf128_mul_wide_ni(gf128_add(p0, p1), a01);
        Gf256 m22 = gf128_mul_wide_ni(gf128_add(p2, p3), a23);
        a2_0 ^= m20.p0 ^ m22.p0; a2_1 ^= m20.p1 ^ m22.p1;
        a2_2 ^= m20.p2 ^ m22.p2; a2_3 ^= m20.p3 ^ m22.p3;
    }

    Gf128 c0 = warp_reduce_gf128(gf128_reduce256(a0_0, a0_1, a0_2, a0_3));
    Gf128 c2 = warp_reduce_gf128(gf128_reduce256(a2_0, a2_1, a2_2, a2_3));
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;
    if (lane == 0u) { s_w0[wid] = c0; s_w2[wid] = c2; }
    __syncthreads();
    if (wid == 0u) {
        uint32_t nw = blockDim.x >> 5;
        Gf128 b0 = warp_reduce_gf128((lane < nw) ? s_w0[lane] : Gf128{0ULL, 0ULL});
        Gf128 b2 = warp_reduce_gf128((lane < nw) ? s_w2[lane] : Gf128{0ULL, 0ULL});
        if (lane == 0u) { out_c0[blockIdx.x] = b0; out_c2[blockIdx.x] = b2; }
    }
}

extern "C" __global__ void mosaic_rs_round1_quad_kernel(
    const Gf128* __restrict__ d_poly,
    const Gf128* __restrict__ d_eq_q,
    const Gf128* __restrict__ weights_2x128,
    Gf128 rs_r0,
    Gf128* __restrict__ out_c0,
    Gf128* __restrict__ out_c2,
    uint64_t quarter_len
) {
    __shared__ NibLut128 s_af0;
    __shared__ NibLut128 s_af01;
    __shared__ ByteLut256SoA s_r0lut;
    __shared__ Gf128 s_w0[8];
    __shared__ Gf128 s_w2[8];
    uint32_t tid = threadIdx.x;
    build_nib_lut128_coop(weights_2x128, s_af0, tid);
    build_nib_lut128_coop(weights_2x128 + 128, s_af01, tid);
    build_byte_lut256_soa_coop(rs_r0, s_r0lut, tid);
    __syncthreads();

    uint64_t a0_0 = 0, a0_1 = 0, a0_2 = 0, a0_3 = 0;
    uint64_t a2_0 = 0, a2_1 = 0, a2_2 = 0, a2_3 = 0;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t q = (uint64_t)blockIdx.x * blockDim.x + tid; q < quarter_len; q += stride) {
        Gf128 eq = d_eq_q[q];
        Gf128 af0  = eval_nib_lut128(s_af0, eq);
        Gf128 af01 = eval_nib_lut128(s_af01, eq);

        uint64_t base = q * 4ULL;
        Gf128 p0 = d_poly[base], p1 = d_poly[base + 1], p2 = d_poly[base + 2], p3 = d_poly[base + 3];
        Gf128 dp01 = gf128_add(p0, p1);
        Gf128 dp23 = gf128_add(p2, p3);
        Gf128 pf0  = gf128_add(p0, gf128_mul_lut256_soa(s_r0lut, dp01));
        Gf128 pf01 = gf128_add(gf128_add(p0, p2), gf128_mul_lut256_soa(s_r0lut, gf128_add(dp01, dp23)));

        Gf256 m0 = gf128_mul_wide_ni(pf0, af0);
        a0_0 ^= m0.p0; a0_1 ^= m0.p1; a0_2 ^= m0.p2; a0_3 ^= m0.p3;
        Gf256 m2 = gf128_mul_wide_ni(pf01, af01);
        a2_0 ^= m2.p0; a2_1 ^= m2.p1; a2_2 ^= m2.p2; a2_3 ^= m2.p3;
    }

    Gf128 c0 = warp_reduce_gf128(gf128_reduce256(a0_0, a0_1, a0_2, a0_3));
    Gf128 c2 = warp_reduce_gf128(gf128_reduce256(a2_0, a2_1, a2_2, a2_3));
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;
    if (lane == 0u) { s_w0[wid] = c0; s_w2[wid] = c2; }
    __syncthreads();
    if (wid == 0u) {
        uint32_t nw = blockDim.x >> 5;
        Gf128 b0 = warp_reduce_gf128((lane < nw) ? s_w0[lane] : Gf128{0ULL, 0ULL});
        Gf128 b2 = warp_reduce_gf128((lane < nw) ? s_w2[lane] : Gf128{0ULL, 0ULL});
        if (lane == 0u) { out_c0[blockIdx.x] = b0; out_c2[blockIdx.x] = b2; }
    }
}

extern "C" __global__ void mosaic_rs_fold_quad_kernel(
    const Gf128* __restrict__ d_poly,
    const Gf128* __restrict__ d_eq_q,
    Gf128* __restrict__ out_p_q,
    Gf128* __restrict__ out_a_q,
    const Gf128* __restrict__ weights_128,
    Gf128 rs_r0,
    Gf128 rs_r1,
    uint64_t quarter_len
) {
    __shared__ NibLut128 s_flut;
    __shared__ ByteLut256SoA s_r0lut;
    __shared__ ByteLut256SoA s_r1lut;
    uint32_t tid = threadIdx.x;
    build_nib_lut128_coop(weights_128, s_flut, tid);
    build_byte_lut256_soa_coop(rs_r0, s_r0lut, tid);
    build_byte_lut256_soa_coop(rs_r1, s_r1lut, tid);
    __syncthreads();

    uint64_t q = (uint64_t)blockIdx.x * blockDim.x + tid;
    if (q >= quarter_len) return;
    Gf128 eq = d_eq_q[q];
    out_a_q[q] = eval_nib_lut128(s_flut, eq);

    uint64_t base = q * 4ULL;
    Gf128 p0 = d_poly[base], p1 = d_poly[base + 1], p2 = d_poly[base + 2], p3 = d_poly[base + 3];
    Gf128 dp01 = gf128_add(p0, p1);
    Gf128 dp23 = gf128_add(p2, p3);
    Gf128 pf0  = gf128_add(p0, gf128_mul_lut256_soa(s_r0lut, dp01));
    Gf128 dpf  = gf128_add(gf128_add(p0, p2), gf128_mul_lut256_soa(s_r0lut, gf128_add(dp01, dp23)));
    out_p_q[q] = gf128_add(pf0, gf128_mul_lut256_soa(s_r1lut, dpf));
}

// ===========================================================================
// Kernel Group 11: GPU GKR Grand-Product / BusLeaf & Coprocessor S1 Bitmask
// ===========================================================================

extern "C" __global__ void gkr_tree_layer_mul_kernel(
    const Gf128* __restrict__ child,
    Gf128* __restrict__ parent,
    uint32_t half
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= half) return;
    parent[i] = gf128_mul_ni(child[2u * i], child[2u * i + 1u]);
}

extern "C" __global__ void gkr_deinterleave_kernel(
    const Gf128* __restrict__ child,
    Gf128* __restrict__ left,
    Gf128* __restrict__ right,
    uint32_t num_pairs
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_pairs) return;
    left[i]  = child[2u * i];
    right[i] = child[2u * i + 1u];
}

template <bool NEED_Q1>
__device__ void eq_prod2_gruen_reduce_device(
    const Gf128* __restrict__ a,
    const Gf128* __restrict__ b,
    const Gf128* __restrict__ eq_lo,
    const Gf128* __restrict__ eq_hi,
    Gf128* __restrict__ out_q0,
    Gf128* __restrict__ out_q1,
    Gf128* __restrict__ out_q2,
    uint64_t half,
    uint32_t lo_bits
) {
    __shared__ Gf128 s_eq_lo[1024];
    __shared__ Gf128 s_w0[8];
    __shared__ Gf128 s_w1[8];
    __shared__ Gf128 s_w2[8];

    uint32_t tid = threadIdx.x;
    uint32_t lo_len = 1u << lo_bits;
    uint64_t hi_len = (half + lo_len - 1u) >> lo_bits;
    bool use_smem_eq = (lo_len <= 1024u);
    if (use_smem_eq) {
        for (uint32_t idx = tid; idx < lo_len; idx += blockDim.x) {
            s_eq_lo[idx] = eq_lo[idx];
        }
    }
    __syncthreads();

    uint64_t acc0_0 = 0, acc0_1 = 0, acc0_2 = 0, acc0_3 = 0;
    uint64_t acc1_0 = 0, acc1_1 = 0, acc1_2 = 0, acc1_3 = 0;
    uint64_t acc2_0 = 0, acc2_1 = 0, acc2_2 = 0, acc2_3 = 0;

    uint32_t hi_per_blk = (lo_len < blockDim.x) ? (blockDim.x >> lo_bits) : 1u;
    uint32_t sub_hi = (lo_len < blockDim.x) ? (tid >> lo_bits) : 0u;
    uint32_t sub_tid = (lo_len < blockDim.x) ? (tid & (lo_len - 1u)) : tid;
    uint32_t inner_step = (lo_len < blockDim.x) ? lo_len : blockDim.x;
    uint64_t hi_start = (uint64_t)blockIdx.x * hi_per_blk + sub_hi;
    uint64_t hi_stride = (uint64_t)gridDim.x * hi_per_blk;

    for (uint64_t hi_idx = hi_start; hi_idx < hi_len; hi_idx += hi_stride) {
        uint64_t h0_0 = 0, h0_1 = 0, h0_2 = 0, h0_3 = 0;
        uint64_t h1_0 = 0, h1_1 = 0, h1_2 = 0, h1_3 = 0;
        uint64_t h2_0 = 0, h2_1 = 0, h2_2 = 0, h2_3 = 0;
        uint64_t base = hi_idx << lo_bits;
        uint32_t lim = (base + lo_len <= half) ? lo_len : (uint32_t)(half - base);
        for (uint32_t lo_idx = sub_tid; lo_idx < lim; lo_idx += inner_step) {
            uint64_t i = base + lo_idx;
            Gf128 a0 = a[2 * i], a1 = a[2 * i + 1];
            if (((a0.lo | a0.hi | a1.lo | a1.hi) == 0ULL)) continue;
            Gf128 b0 = b[2 * i], b1 = b[2 * i + 1];
            if (((b0.lo | b0.hi | b1.lo | b1.hi) == 0ULL)) continue;
            Gf128 wl = use_smem_eq ? s_eq_lo[lo_idx] : eq_lo[lo_idx];
            Gf128 da = gf128_add(a0, a1);
            Gf128 db = gf128_add(b0, b1);

            Gf256 w0 = gf128_mul_wide_ni(wl, gf128_mul_ni(a0, b0));
            h0_0 ^= w0.p0; h0_1 ^= w0.p1; h0_2 ^= w0.p2; h0_3 ^= w0.p3;
            Gf256 w2 = gf128_mul_wide_ni(wl, gf128_mul_ni(da, db));
            h2_0 ^= w2.p0; h2_1 ^= w2.p1; h2_2 ^= w2.p2; h2_3 ^= w2.p3;
            if (NEED_Q1) {
                Gf128 t1 = gf128_add(gf128_mul_ni(a0, db), gf128_mul_ni(da, b0));
                Gf256 w1 = gf128_mul_wide_ni(wl, t1);
                h1_0 ^= w1.p0; h1_1 ^= w1.p1; h1_2 ^= w1.p2; h1_3 ^= w1.p3;
            }
        }
        Gf128 wh = eq_hi[hi_idx];
        Gf256 g0 = gf128_mul_wide_ni(wh, gf128_reduce256(h0_0, h0_1, h0_2, h0_3));
        acc0_0 ^= g0.p0; acc0_1 ^= g0.p1; acc0_2 ^= g0.p2; acc0_3 ^= g0.p3;
        Gf256 g2 = gf128_mul_wide_ni(wh, gf128_reduce256(h2_0, h2_1, h2_2, h2_3));
        acc2_0 ^= g2.p0; acc2_1 ^= g2.p1; acc2_2 ^= g2.p2; acc2_3 ^= g2.p3;
        if (NEED_Q1) {
            Gf256 g1 = gf128_mul_wide_ni(wh, gf128_reduce256(h1_0, h1_1, h1_2, h1_3));
            acc1_0 ^= g1.p0; acc1_1 ^= g1.p1; acc1_2 ^= g1.p2; acc1_3 ^= g1.p3;
        }
    }

    Gf128 q0 = warp_reduce_gf128(gf128_reduce256(acc0_0, acc0_1, acc0_2, acc0_3));
    Gf128 q2 = warp_reduce_gf128(gf128_reduce256(acc2_0, acc2_1, acc2_2, acc2_3));
    Gf128 q1 = NEED_Q1 ? warp_reduce_gf128(gf128_reduce256(acc1_0, acc1_1, acc1_2, acc1_3)) : Gf128{0ULL, 0ULL};

    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;
    if (lane == 0u) {
        s_w0[wid] = q0;
        s_w2[wid] = q2;
        if (NEED_Q1) s_w1[wid] = q1;
    }
    __syncthreads();
    if (wid == 0u) {
        uint32_t nw = blockDim.x >> 5;
        Gf128 b0 = warp_reduce_gf128((lane < nw) ? s_w0[lane] : Gf128{0ULL, 0ULL});
        Gf128 b2 = warp_reduce_gf128((lane < nw) ? s_w2[lane] : Gf128{0ULL, 0ULL});
        Gf128 b1 = NEED_Q1 ? warp_reduce_gf128((lane < nw) ? s_w1[lane] : Gf128{0ULL, 0ULL}) : Gf128{0ULL, 0ULL};
        if (lane == 0u) {
            out_q0[blockIdx.x] = b0;
            out_q1[blockIdx.x] = b1;
            out_q2[blockIdx.x] = b2;
        }
    }
}

extern "C" __global__ void eq_prod2_gruen_reduce_noq1_kernel(
    const Gf128* __restrict__ a,
    const Gf128* __restrict__ b,
    const Gf128* __restrict__ eq_lo,
    const Gf128* __restrict__ eq_hi,
    Gf128* __restrict__ out_q0,
    Gf128* __restrict__ out_q1,
    Gf128* __restrict__ out_q2,
    uint64_t half,
    uint32_t lo_bits
) {
    eq_prod2_gruen_reduce_device<false>(a, b, eq_lo, eq_hi, out_q0, out_q1, out_q2, half, lo_bits);
}

extern "C" __global__ void eq_prod2_gruen_reduce_q1_kernel(
    const Gf128* __restrict__ a,
    const Gf128* __restrict__ b,
    const Gf128* __restrict__ eq_lo,
    const Gf128* __restrict__ eq_hi,
    Gf128* __restrict__ out_q0,
    Gf128* __restrict__ out_q1,
    Gf128* __restrict__ out_q2,
    uint64_t half,
    uint32_t lo_bits
) {
    eq_prod2_gruen_reduce_device<true>(a, b, eq_lo, eq_hi, out_q0, out_q1, out_q2, half, lo_bits);
}

// Coprocessor S1 bitmask Gruen reduction for rounds 0..=5 (`stride <= 4` bytes => `16 KiB` smem LUT!).
// Parallelizes cleanly across `(j, byte_tile)` so both `t_m = 512` (Keccak) and `t_m = 8192` (Uint256)
// saturate all GPU SMs with coalesced byte reads and deferred 256-bit reduction!
template <bool NEED_Q1>
__device__ void coproc_s1_bitmask_round_device(
    const uint8_t* __restrict__ a_masks,
    const uint8_t* __restrict__ b_masks,
    const Gf128* __restrict__ eq_cyc,
    const Gf128* __restrict__ eq_hi,
    const Gf128* __restrict__ eq_r,
    Gf128* __restrict__ out_q0,
    Gf128* __restrict__ out_q1,
    Gf128* __restrict__ out_q2,
    uint32_t t_m,
    uint32_t s1_bytes,
    uint32_t round
) {
    __shared__ Gf128 s_byte_luts[4][256]; // 16 KiB: used for round in {1, 2, 3, 4, 5}
    __shared__ Gf128 s_w0[8];
    __shared__ Gf128 s_w1[8];
    __shared__ Gf128 s_w2[8];

    uint32_t tid = threadIdx.x;
    if (round == 1u) {
        // Build 256-entry nibble-pair product tables in `s_byte_luts[0..3]` (`p0, p2, p1`).
        Gf128 er0 = eq_r[0], er1 = eq_r[1];
        for (uint32_t idx = tid; idx < 256u; idx += blockDim.x) {
            uint32_t an = idx >> 4;
            uint32_t bn = idx & 15u;
            Gf128 a0 = gf128_add((an & 1u) ? er0 : Gf128{0ULL, 0ULL}, (an & 2u) ? er1 : Gf128{0ULL, 0ULL});
            Gf128 a1 = gf128_add((an & 4u) ? er0 : Gf128{0ULL, 0ULL}, (an & 8u) ? er1 : Gf128{0ULL, 0ULL});
            Gf128 da = gf128_add(a0, a1);
            Gf128 b0 = gf128_add((bn & 1u) ? er0 : Gf128{0ULL, 0ULL}, (bn & 2u) ? er1 : Gf128{0ULL, 0ULL});
            Gf128 b1 = gf128_add((bn & 4u) ? er0 : Gf128{0ULL, 0ULL}, (bn & 8u) ? er1 : Gf128{0ULL, 0ULL});
            Gf128 db = gf128_add(b0, b1);
            s_byte_luts[0][idx] = gf128_mul_ni(a0, b0);
            s_byte_luts[2][idx] = gf128_mul_ni(da, db);
            if (NEED_Q1) {
                s_byte_luts[1][idx] = gf128_add(gf128_mul_ni(a0, db), gf128_mul_ni(da, b0));
            }
        }
    } else if (round == 2u) {
        if (tid < 16u) {
            Gf128 acc = {0ULL, 0ULL};
            for (int b = 0; b < 4; ++b) {
                if ((tid >> b) & 1u) acc = gf128_add(acc, eq_r[b]);
            }
            s_byte_luts[0][tid] = acc;
        }
    } else if (round >= 3u) {
        uint32_t stride = 1u << (round - 3u); // 1, 2, or 4
        for (uint32_t s_off = 0; s_off < stride; ++s_off) {
            Gf128 acc = {0ULL, 0ULL};
            for (uint32_t b = 0; b < 8u; ++b) {
                if ((tid >> b) & 1u) acc = gf128_add(acc, eq_r[(s_off << 3) + b]);
            }
            if (tid < 256u) s_byte_luts[s_off][tid] = acc;
        }
    }
    __syncthreads();

    uint64_t tot0_0 = 0, tot0_1 = 0, tot0_2 = 0, tot0_3 = 0;
    uint64_t tot1_0 = 0, tot1_1 = 0, tot1_2 = 0, tot1_3 = 0;
    uint64_t tot2_0 = 0, tot2_1 = 0, tot2_2 = 0, tot2_3 = 0;

    if (round < 3u) {
        uint64_t total_bytes = (uint64_t)t_m * (uint64_t)s1_bytes;
        uint64_t g_stride = (uint64_t)gridDim.x * blockDim.x;
        for (uint64_t g_bi = (uint64_t)blockIdx.x * blockDim.x + tid; g_bi < total_bytes; g_bi += g_stride) {
            uint8_t a_byte = a_masks[g_bi];
            uint8_t b_byte = b_masks[g_bi];
            if (a_byte == 0u || b_byte == 0u) continue;
            uint32_t j = (uint32_t)(g_bi / s1_bytes);
            uint32_t bi = (uint32_t)(g_bi % s1_bytes);
            Gf128 wc = eq_cyc[j];

            Gf128 loc0 = {0ULL, 0ULL}, loc1 = {0ULL, 0ULL}, loc2 = {0ULL, 0ULL};
            if (round == 0u) {
                uint8_t ea = a_byte & 0x55u, oa = (a_byte >> 1) & 0x55u;
                uint8_t eb = b_byte & 0x55u, ob = (b_byte >> 1) & 0x55u;
                uint8_t da = ea ^ oa, db = eb ^ ob;
                uint8_t p0b = ea & eb, p2b = da & db;
                uint8_t p1b = NEED_Q1 ? ((ea & db) ^ (da & eb)) : 0u;
                if ((p0b | p2b | p1b) == 0u) continue;
                uint32_t base = bi * 4u;
                if (p0b & 0x01u) loc0 = gf128_add(loc0, eq_hi[base]);
                if (p0b & 0x04u) loc0 = gf128_add(loc0, eq_hi[base + 1u]);
                if (p0b & 0x10u) loc0 = gf128_add(loc0, eq_hi[base + 2u]);
                if (p0b & 0x40u) loc0 = gf128_add(loc0, eq_hi[base + 3u]);
                if (p2b & 0x01u) loc2 = gf128_add(loc2, eq_hi[base]);
                if (p2b & 0x04u) loc2 = gf128_add(loc2, eq_hi[base + 1u]);
                if (p2b & 0x10u) loc2 = gf128_add(loc2, eq_hi[base + 2u]);
                if (p2b & 0x40u) loc2 = gf128_add(loc2, eq_hi[base + 3u]);
                if (NEED_Q1 && p1b != 0u) {
                    if (p1b & 0x01u) loc1 = gf128_add(loc1, eq_hi[base]);
                    if (p1b & 0x04u) loc1 = gf128_add(loc1, eq_hi[base + 1u]);
                    if (p1b & 0x10u) loc1 = gf128_add(loc1, eq_hi[base + 2u]);
                    if (p1b & 0x40u) loc1 = gf128_add(loc1, eq_hi[base + 3u]);
                }
            } else if (round == 1u) {
                uint32_t an0 = a_byte & 15u, bn0 = b_byte & 15u;
                if (an0 != 0u && bn0 != 0u) {
                    uint32_t idx = (an0 << 4) | bn0;
                    Gf128 wp = eq_hi[2u * bi];
                    loc0 = gf128_mul_ni(wp, s_byte_luts[0][idx]);
                    loc2 = gf128_mul_ni(wp, s_byte_luts[2][idx]);
                    if (NEED_Q1) loc1 = gf128_mul_ni(wp, s_byte_luts[1][idx]);
                }
                uint32_t an1 = a_byte >> 4, bn1 = b_byte >> 4;
                if (an1 != 0u && bn1 != 0u) {
                    uint32_t idx = (an1 << 4) | bn1;
                    Gf128 wp = eq_hi[2u * bi + 1u];
                    loc0 = gf128_add(loc0, gf128_mul_ni(wp, s_byte_luts[0][idx]));
                    loc2 = gf128_add(loc2, gf128_mul_ni(wp, s_byte_luts[2][idx]));
                    if (NEED_Q1) loc1 = gf128_add(loc1, gf128_mul_ni(wp, s_byte_luts[1][idx]));
                }
            } else {
                Gf128 a0 = s_byte_luts[0][a_byte & 15u];
                Gf128 a1 = s_byte_luts[0][a_byte >> 4];
                Gf128 b0 = s_byte_luts[0][b_byte & 15u];
                Gf128 b1 = s_byte_luts[0][b_byte >> 4];
                Gf128 wp = eq_hi[bi];
                Gf128 da = gf128_add(a0, a1);
                Gf128 db = gf128_add(b0, b1);
                loc0 = gf128_mul_ni(wp, gf128_mul_ni(a0, b0));
                loc2 = gf128_mul_ni(wp, gf128_mul_ni(da, db));
                if (NEED_Q1) {
                    loc1 = gf128_mul_ni(wp, gf128_add(gf128_mul_ni(a0, db), gf128_mul_ni(da, b0)));
                }
            }

            Gf256 g0 = gf128_mul_wide_ni(wc, loc0);
            tot0_0 ^= g0.p0; tot0_1 ^= g0.p1; tot0_2 ^= g0.p2; tot0_3 ^= g0.p3;
            Gf256 g2 = gf128_mul_wide_ni(wc, loc2);
            tot2_0 ^= g2.p0; tot2_1 ^= g2.p1; tot2_2 ^= g2.p2; tot2_3 ^= g2.p3;
            if (NEED_Q1) {
                Gf256 g1 = gf128_mul_wide_ni(wc, loc1);
                tot1_0 ^= g1.p0; tot1_1 ^= g1.p1; tot1_2 ^= g1.p2; tot1_3 ^= g1.p3;
            }
        }
    } else {
        uint32_t stride = 1u << (round - 3u); // 1, 2, or 4
        uint32_t num_pairs = s1_bytes / (2u * stride);
        uint64_t total_work = (uint64_t)t_m * (uint64_t)num_pairs;
        uint64_t g_stride = (uint64_t)gridDim.x * blockDim.x;
        for (uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + tid; idx < total_work; idx += g_stride) {
            uint32_t j = (uint32_t)(idx / num_pairs);
            uint32_t p = (uint32_t)(idx % num_pairs);
            uint64_t off0 = (uint64_t)j * s1_bytes + (uint64_t)(2u * p) * stride;
            uint64_t off1 = off0 + stride;

            Gf128 a0 = {0ULL, 0ULL}, a1 = {0ULL, 0ULL};
            for (uint32_t s = 0; s < stride; ++s) {
                uint8_t b0_byte = a_masks[off0 + s];
                uint8_t b1_byte = a_masks[off1 + s];
                if (b0_byte) a0 = gf128_add(a0, s_byte_luts[s][b0_byte]);
                if (b1_byte) a1 = gf128_add(a1, s_byte_luts[s][b1_byte]);
            }
            if (((a0.lo | a0.hi | a1.lo | a1.hi) == 0ULL)) continue;

            Gf128 b0 = {0ULL, 0ULL}, b1 = {0ULL, 0ULL};
            for (uint32_t s = 0; s < stride; ++s) {
                uint8_t b0_byte = b_masks[off0 + s];
                uint8_t b1_byte = b_masks[off1 + s];
                if (b0_byte) b0 = gf128_add(b0, s_byte_luts[s][b0_byte]);
                if (b1_byte) b1 = gf128_add(b1, s_byte_luts[s][b1_byte]);
            }
            if (((b0.lo | b0.hi | b1.lo | b1.hi) == 0ULL)) continue;

            Gf128 w = gf128_mul_ni(eq_cyc[j], eq_hi[p]);
            Gf128 da = gf128_add(a0, a1);
            Gf128 db = gf128_add(b0, b1);

            Gf256 g0 = gf128_mul_wide_ni(w, gf128_mul_ni(a0, b0));
            tot0_0 ^= g0.p0; tot0_1 ^= g0.p1; tot0_2 ^= g0.p2; tot0_3 ^= g0.p3;
            Gf256 g2 = gf128_mul_wide_ni(w, gf128_mul_ni(da, db));
            tot2_0 ^= g2.p0; tot2_1 ^= g2.p1; tot2_2 ^= g2.p2; tot2_3 ^= g2.p3;
            if (NEED_Q1) {
                Gf128 t1 = gf128_add(gf128_mul_ni(a0, db), gf128_mul_ni(da, b0));
                Gf256 g1 = gf128_mul_wide_ni(w, t1);
                tot1_0 ^= g1.p0; tot1_1 ^= g1.p1; tot1_2 ^= g1.p2; tot1_3 ^= g1.p3;
            }
        }
    }

    Gf128 q0 = warp_reduce_gf128(gf128_reduce256(tot0_0, tot0_1, tot0_2, tot0_3));
    Gf128 q2 = warp_reduce_gf128(gf128_reduce256(tot2_0, tot2_1, tot2_2, tot2_3));
    Gf128 q1 = NEED_Q1 ? warp_reduce_gf128(gf128_reduce256(tot1_0, tot1_1, tot1_2, tot1_3)) : Gf128{0ULL, 0ULL};

    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;
    if (lane == 0u) {
        s_w0[wid] = q0;
        s_w2[wid] = q2;
        if (NEED_Q1) s_w1[wid] = q1;
    }
    __syncthreads();
    if (wid == 0u) {
        uint32_t nw = blockDim.x >> 5;
        Gf128 b0 = warp_reduce_gf128((lane < nw) ? s_w0[lane] : Gf128{0ULL, 0ULL});
        Gf128 b2 = warp_reduce_gf128((lane < nw) ? s_w2[lane] : Gf128{0ULL, 0ULL});
        Gf128 b1 = NEED_Q1 ? warp_reduce_gf128((lane < nw) ? s_w1[lane] : Gf128{0ULL, 0ULL}) : Gf128{0ULL, 0ULL};
        if (lane == 0u) {
            out_q0[blockIdx.x] = b0;
            out_q1[blockIdx.x] = b1;
            out_q2[blockIdx.x] = b2;
        }
    }
}

extern "C" __global__ void coproc_s1_bitmask_round_noq1_kernel(
    const uint8_t* __restrict__ a_masks,
    const uint8_t* __restrict__ b_masks,
    const Gf128* __restrict__ eq_cyc,
    const Gf128* __restrict__ eq_hi,
    const Gf128* __restrict__ eq_r,
    Gf128* __restrict__ out_q0,
    Gf128* __restrict__ out_q1,
    Gf128* __restrict__ out_q2,
    uint32_t t_m,
    uint32_t s1_bytes,
    uint32_t round
) {
    coproc_s1_bitmask_round_device<false>(
        a_masks, b_masks, eq_cyc, eq_hi, eq_r, out_q0, out_q1, out_q2, t_m, s1_bytes, round
    );
}

extern "C" __global__ void coproc_s1_bitmask_round_q1_kernel(
    const uint8_t* __restrict__ a_masks,
    const uint8_t* __restrict__ b_masks,
    const Gf128* __restrict__ eq_cyc,
    const Gf128* __restrict__ eq_hi,
    const Gf128* __restrict__ eq_r,
    Gf128* __restrict__ out_q0,
    Gf128* __restrict__ out_q1,
    Gf128* __restrict__ out_q2,
    uint32_t t_m,
    uint32_t s1_bytes,
    uint32_t round
) {
    coproc_s1_bitmask_round_device<true>(
        a_masks, b_masks, eq_cyc, eq_hi, eq_r, out_q0, out_q1, out_q2, t_m, s1_bytes, round
    );
}

extern "C" __global__ void coproc_s1_materialize_fold_kernel(
    const uint8_t* __restrict__ a_masks,
    const uint8_t* __restrict__ b_masks,
    const Gf128* __restrict__ eq_r,
    Gf128* __restrict__ out_a,
    Gf128* __restrict__ out_b,
    uint32_t t_m,
    uint32_t s1_bytes,
    uint32_t out_len,
    uint32_t stride
) {
    __shared__ Gf128 s_byte_luts[4][256];
    uint32_t tid = threadIdx.x;
    for (uint32_t s_off = 0; s_off < stride; ++s_off) {
        Gf128 acc = {0ULL, 0ULL};
        for (uint32_t b = 0; b < 8u; ++b) {
            if ((tid >> b) & 1u) acc = gf128_add(acc, eq_r[(s_off << 3) + b]);
        }
        if (tid < 256u) s_byte_luts[s_off][tid] = acc;
    }
    __syncthreads();

    uint64_t total = (uint64_t)t_m * (uint64_t)out_len;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + tid;
    if (idx >= total) return;
    uint32_t j = (uint32_t)(idx / out_len);
    uint32_t i = (uint32_t)(idx % out_len);
    uint64_t off = (uint64_t)j * s1_bytes + (uint64_t)i * stride;

    Gf128 a_acc = {0ULL, 0ULL}, b_acc = {0ULL, 0ULL};
    for (uint32_t s = 0; s < stride; ++s) {
        uint8_t ab = a_masks[off + s];
        uint8_t bb = b_masks[off + s];
        if (ab) a_acc = gf128_add(a_acc, s_byte_luts[s][ab]);
        if (bb) b_acc = gf128_add(b_acc, s_byte_luts[s][bb]);
    }
    out_a[idx] = a_acc;
    out_b[idx] = b_acc;
}

template <bool NEED_Q1>
__device__ void coproc_s1_folded_round_device(
    const Gf128* __restrict__ a_flat,
    const Gf128* __restrict__ b_flat,
    const Gf128* __restrict__ eq_cyc,
    const Gf128* __restrict__ eq_hi,
    Gf128* __restrict__ out_q0,
    Gf128* __restrict__ out_q1,
    Gf128* __restrict__ out_q2,
    uint32_t t_m,
    uint32_t num_pairs
) {
    __shared__ Gf128 s_eq_hi[1024];
    __shared__ Gf128 s_w0[8];
    __shared__ Gf128 s_w1[8];
    __shared__ Gf128 s_w2[8];
    uint32_t tid = threadIdx.x;
    bool use_smem = (num_pairs <= 1024u);
    if (use_smem) {
        for (uint32_t i = tid; i < num_pairs; i += blockDim.x) {
            s_eq_hi[i] = eq_hi[i];
        }
    }
    __syncthreads();

    uint64_t tot0_0 = 0, tot0_1 = 0, tot0_2 = 0, tot0_3 = 0;
    uint64_t tot1_0 = 0, tot1_1 = 0, tot1_2 = 0, tot1_3 = 0;
    uint64_t tot2_0 = 0, tot2_1 = 0, tot2_2 = 0, tot2_3 = 0;

    uint64_t total_work = (uint64_t)t_m * (uint64_t)num_pairs;
    uint64_t g_stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + tid; idx < total_work; idx += g_stride) {
        Gf128 a0 = a_flat[2ULL * idx], a1 = a_flat[2ULL * idx + 1ULL];
        if (((a0.lo | a0.hi | a1.lo | a1.hi) == 0ULL)) continue;
        Gf128 b0 = b_flat[2ULL * idx], b1 = b_flat[2ULL * idx + 1ULL];
        if (((b0.lo | b0.hi | b1.lo | b1.hi) == 0ULL)) continue;

        uint32_t j = (uint32_t)(idx / num_pairs);
        uint32_t p = (uint32_t)(idx % num_pairs);
        Gf128 wp = use_smem ? s_eq_hi[p] : eq_hi[p];
        Gf128 w = gf128_mul_ni(eq_cyc[j], wp);
        Gf128 da = gf128_add(a0, a1);
        Gf128 db = gf128_add(b0, b1);

        Gf256 g0 = gf128_mul_wide_ni(w, gf128_mul_ni(a0, b0));
        tot0_0 ^= g0.p0; tot0_1 ^= g0.p1; tot0_2 ^= g0.p2; tot0_3 ^= g0.p3;
        Gf256 g2 = gf128_mul_wide_ni(w, gf128_mul_ni(da, db));
        tot2_0 ^= g2.p0; tot2_1 ^= g2.p1; tot2_2 ^= g2.p2; tot2_3 ^= g2.p3;
        if (NEED_Q1) {
            Gf128 t1 = gf128_add(gf128_mul_ni(a0, db), gf128_mul_ni(da, b0));
            Gf256 g1 = gf128_mul_wide_ni(w, t1);
            tot1_0 ^= g1.p0; tot1_1 ^= g1.p1; tot1_2 ^= g1.p2; tot1_3 ^= g1.p3;
        }
    }

    Gf128 q0 = warp_reduce_gf128(gf128_reduce256(tot0_0, tot0_1, tot0_2, tot0_3));
    Gf128 q2 = warp_reduce_gf128(gf128_reduce256(tot2_0, tot2_1, tot2_2, tot2_3));
    Gf128 q1 = NEED_Q1 ? warp_reduce_gf128(gf128_reduce256(tot1_0, tot1_1, tot1_2, tot1_3)) : Gf128{0ULL, 0ULL};

    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;
    if (lane == 0u) {
        s_w0[wid] = q0;
        s_w2[wid] = q2;
        if (NEED_Q1) s_w1[wid] = q1;
    }
    __syncthreads();
    if (wid == 0u) {
        uint32_t nw = blockDim.x >> 5;
        Gf128 b0 = warp_reduce_gf128((lane < nw) ? s_w0[lane] : Gf128{0ULL, 0ULL});
        Gf128 b2 = warp_reduce_gf128((lane < nw) ? s_w2[lane] : Gf128{0ULL, 0ULL});
        Gf128 b1 = NEED_Q1 ? warp_reduce_gf128((lane < nw) ? s_w1[lane] : Gf128{0ULL, 0ULL}) : Gf128{0ULL, 0ULL};
        if (lane == 0u) {
            out_q0[blockIdx.x] = b0;
            out_q1[blockIdx.x] = b1;
            out_q2[blockIdx.x] = b2;
        }
    }
}

extern "C" __global__ void coproc_s1_folded_round_noq1_kernel(
    const Gf128* __restrict__ a_flat,
    const Gf128* __restrict__ b_flat,
    const Gf128* __restrict__ eq_cyc,
    const Gf128* __restrict__ eq_hi,
    Gf128* __restrict__ out_q0,
    Gf128* __restrict__ out_q1,
    Gf128* __restrict__ out_q2,
    uint32_t t_m,
    uint32_t num_pairs
) {
    coproc_s1_folded_round_device<false>(a_flat, b_flat, eq_cyc, eq_hi, out_q0, out_q1, out_q2, t_m, num_pairs);
}

extern "C" __global__ void coproc_s1_folded_round_q1_kernel(
    const Gf128* __restrict__ a_flat,
    const Gf128* __restrict__ b_flat,
    const Gf128* __restrict__ eq_cyc,
    const Gf128* __restrict__ eq_hi,
    Gf128* __restrict__ out_q0,
    Gf128* __restrict__ out_q1,
    Gf128* __restrict__ out_q2,
    uint32_t t_m,
    uint32_t num_pairs
) {
    coproc_s1_folded_round_device<true>(a_flat, b_flat, eq_cyc, eq_hi, out_q0, out_q1, out_q2, t_m, num_pairs);
}

// GPU BinaryShout histogram scatter (`H[mpc[j]] ^= eq_g[j]` in Ada 32 MiB L2 cache!)
extern "C" __global__ void shout_histogram_xor_kernel(
    const uint32_t* __restrict__ mpc,
    const Gf128* __restrict__ eq_g,
    Gf128* __restrict__ out_h,
    uint32_t t_len
) {
    uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= t_len) return;
    uint32_t k = mpc[j];
    Gf128 w = eq_g[j];
    atomicXor((unsigned long long*)&out_h[k].lo, (unsigned long long)w.lo);
    atomicXor((unsigned long long*)&out_h[k].hi, (unsigned long long)w.hi);
}

// ===========================================================================
// Group 12: Dual-Field CCS-AIR (`s1` R1CS Bitmask + General `s1`/`s2` CSR
//           Evaluation, Fused Multi-Point Degree-d Row Sumcheck & Row Fold)
// ===========================================================================

// Transpose `flat_rows[t_len * row_words]` -> `flat_rows_t[row_words * t_len]`
// using a 32x32 shared-memory tile so both reads and writes are coalesced.
extern "C" __global__ void ccs_transpose_u64_kernel(
    const uint64_t* __restrict__ flat_rows,
    uint64_t* __restrict__ flat_rows_t,
    uint32_t t_len,
    uint32_t row_words
) {
    __shared__ uint64_t tile[32][33];
    uint32_t w = blockIdx.x * 32u + threadIdx.x;
    uint32_t k_base = blockIdx.y * 32u;
    #pragma unroll
    for (uint32_t i = 0; i < 32u; i += 8u) {
        uint32_t k = k_base + threadIdx.y + i;
        if (w < row_words && k < t_len) {
            tile[threadIdx.y + i][threadIdx.x] = flat_rows[(uint64_t)k * row_words + w];
        }
    }
    __syncthreads();
    uint32_t k_out = blockIdx.y * 32u + threadIdx.x;
    uint32_t w_base = blockIdx.x * 32u;
    #pragma unroll
    for (uint32_t i = 0; i < 32u; i += 8u) {
        uint32_t w_out = w_base + threadIdx.y + i;
        if (w_out < row_words && k_out < t_len) {
            flat_rows_t[(uint64_t)w_out * t_len + k_out] = tile[threadIdx.x][threadIdx.y + i];
        }
    }
}

// Evaluate one `F_2` CSR matrix row on column `ke` using register-cached `u64` words
// from transposed `flat_rows_t[w * t_len + ke]`.
__device__ __forceinline__ uint32_t ccs_eval_f2_row_cached(
    const uint32_t* __restrict__ cols,
    uint32_t s,
    uint32_t e,
    const uint64_t* __restrict__ flat_rows_t,
    uint32_t t_len,
    uint32_t ke,
    uint32_t w_bits,
    uint32_t sub,
    uint32_t block_mask
) {
    uint32_t acc = 0u;
    uint32_t cached_w = 0xFFFFFFFFu;
    uint64_t cached_val = 0ULL;
    for (uint32_t idx = s; idx < e; ++idx) {
        uint32_t c = cols[idx];
        uint32_t bit;
        if (c < w_bits) {
            uint32_t w = c >> 6;
            if (w != cached_w) {
                cached_w = w;
                cached_val = flat_rows_t[(uint64_t)w * t_len + ke];
            }
            bit = (uint32_t)((cached_val >> (c & 63u)) & 1ULL);
        } else {
            uint32_t v = c - w_bits;
            if (v == 0u) bit = 1u;                 // VIRT_OFF_ONE
            else if (v == 1u) bit = (sub == 0u);   // VIRT_OFF_IS_FIRST
            else if (v == 2u) bit = (sub == block_mask); // VIRT_OFF_IS_LAST
            else if (v == 3u) bit = (sub != block_mask); // VIRT_OFF_IS_TRANS
            else bit = 0u;
        }
        acc ^= bit;
    }
    return acc;
}

// Fast-path R1CS `s1` bitmask evaluator for 3 `Current` `F_2` matrices (`A, B, C`).
// Writes compact bitmasks `a_masks, b_masks, c_masks` of shape `[t_len, s1_bytes]`.
extern "C" __global__ void ccs_eval_s1_r1cs_masks_kernel(
    const uint64_t* __restrict__ flat_rows_t,
    const uint32_t* __restrict__ row_off,
    const uint32_t* __restrict__ cols,
    uint8_t* __restrict__ a_masks,
    uint8_t* __restrict__ b_masks,
    uint8_t* __restrict__ c_masks,
    uint32_t t_len,
    uint32_t n_r1,
    uint32_t s1_bytes,
    uint32_t w_bits,
    uint32_t block_mask
) {
    uint32_t m = blockIdx.y; // 0=A, 1=B, 2=C
    uint32_t bi = blockIdx.z; // byte index 0..s1_bytes
    uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= t_len || bi >= s1_bytes) return;

    uint32_t sub = k & block_mask;
    uint32_t r_base = bi * 8u;
    uint8_t out_byte = 0u;
    #pragma unroll
    for (uint32_t bit = 0; bit < 8u; ++bit) {
        uint32_t r = r_base + bit;
        uint32_t mr = m * n_r1 + r;
        uint32_t s = row_off[mr];
        uint32_t e = row_off[mr + 1u];
        if (s != e) {
            uint32_t v = ccs_eval_f2_row_cached(
                cols, s, e, flat_rows_t, t_len, k, w_bits, sub, block_mask
            );
            if (v) out_byte |= (uint8_t)(1u << bit);
        }
    }
    uint8_t* dst = (m == 0u) ? a_masks : ((m == 1u) ? b_masks : c_masks);
    dst[(uint64_t)k * s1_bytes + bi] = out_byte;
}

// Compute `c1_folded[r] = XOR_{k : bit(c_masks, k, r) == 1} eq_inst[k]` (one warp per row `r`).
extern "C" __global__ void ccs_fold_c_masks_inst_kernel(
    const uint8_t* __restrict__ c_masks,
    const Gf128* __restrict__ eq_inst,
    Gf128* __restrict__ c1_folded,
    uint32_t t_len,
    uint32_t n_r1,
    uint32_t s1_bytes
) {
    uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31u;
    if (warp_id >= n_r1) return;
    uint32_t bi = warp_id >> 3;
    uint8_t bit_mask = (uint8_t)(1u << (warp_id & 7u));
    Gf128 acc = {0ULL, 0ULL};
    for (uint32_t k = lane; k < t_len; k += 32u) {
        if (c_masks[(uint64_t)k * s1_bytes + bi] & bit_mask) {
            acc = gf128_add(acc, eq_inst[k]);
        }
    }
    acc = warp_reduce_gf128(acc);
    if (lane == 0u) {
        c1_folded[warp_id] = acc;
    }
}

// Compute `vc1[k] = XOR_{r : bit(c_masks, k, r) == 1} eq_r1[r]` (one warp per `k`, coalesced over `bi`).
extern "C" __global__ void ccs_fold_bitmask_rows_kernel(
    const uint8_t* __restrict__ masks,
    const Gf128* __restrict__ eq_r1,
    Gf128* __restrict__ out_v,
    uint32_t t_len,
    uint32_t s1_bytes
) {
    uint32_t k = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31u;
    if (k >= t_len) return;
    const uint8_t* row = masks + (uint64_t)k * s1_bytes;
    Gf128 acc = {0ULL, 0ULL};
    for (uint32_t bi = lane; bi < s1_bytes; bi += 32u) {
        uint8_t b = row[bi];
        if (!b) continue;
        uint32_t r_base = bi * 8u;
        while (b) {
            int bit = __ffs((int)b) - 1;
            acc = gf128_add(acc, eq_r1[r_base + (uint32_t)bit]);
            b &= (uint8_t)(b - 1u);
        }
    }
    acc = warp_reduce_gf128(acc);
    if (lane == 0u) {
        out_v[k] = acc;
    }
}

// General `s1` (`F_2`) CSR evaluator -> `out_vals[n_mat * eval_r * t_len]` (supports `Current` & `Next`).
// Only evaluates rows `0..eval_r` (with `eval_r <= n_r`, rounded up to even), saving VRAM & bandwidth.
extern "C" __global__ void ccs_eval_s1_csr_kernel(
    const uint64_t* __restrict__ flat_rows_t,
    const uint32_t* __restrict__ row_off,
    const uint8_t* __restrict__ mat_access,
    const uint32_t* __restrict__ cols,
    Gf128* __restrict__ out_vals,
    uint32_t t_len,
    uint32_t n_r,
    uint32_t eval_r,
    uint32_t w_bits,
    uint32_t block_mask
) {
    uint32_t r = blockIdx.y;
    uint32_t m = blockIdx.z;
    uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= t_len || r >= eval_r) return;

    uint32_t mr_csr = m * n_r + r;
    uint32_t s = row_off[mr_csr];
    uint32_t e = row_off[mr_csr + 1u];
    uint64_t out_idx = ((uint64_t)m * eval_r + r) * t_len + k;
    if (s == e) {
        out_vals[out_idx] = {0ULL, 0ULL};
        return;
    }
    uint32_t ke = k;
    if (mat_access[m] != 0u) {
        ke = k + 1u;
        if (ke >= t_len) {
            out_vals[out_idx] = {0ULL, 0ULL};
            return;
        }
    }
    uint32_t sub = ke & block_mask;
    uint32_t bit = ccs_eval_f2_row_cached(
        cols, s, e, flat_rows_t, t_len, ke, w_bits, sub, block_mask
    );
    out_vals[out_idx] = bit ? Gf128{1ULL, 0ULL} : Gf128{0ULL, 0ULL};
}

// General `s2` (`GF(2^128)`) CSR evaluator -> `out_vals[n_mat * eval_r * t_len]` (supports `Current` & `Next`).
extern "C" __global__ void ccs_eval_s2_csr_kernel(
    const uint64_t* __restrict__ flat_rows_t,
    const uint32_t* __restrict__ row_off,
    const uint8_t* __restrict__ mat_access,
    const uint32_t* __restrict__ term_col,
    const Gf128* __restrict__ term_coeff,
    Gf128* __restrict__ out_vals,
    uint32_t t_len,
    uint32_t n_r,
    uint32_t eval_r,
    uint32_t w_bits,
    uint32_t block_mask
) {
    uint32_t r = blockIdx.y;
    uint32_t m = blockIdx.z;
    uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= t_len || r >= eval_r) return;

    uint32_t mr_csr = m * n_r + r;
    uint32_t s = row_off[mr_csr];
    uint32_t e = row_off[mr_csr + 1u];
    uint64_t out_idx = ((uint64_t)m * eval_r + r) * t_len + k;
    if (s == e) {
        out_vals[out_idx] = {0ULL, 0ULL};
        return;
    }
    uint32_t ke = k;
    if (mat_access[m] != 0u) {
        ke = k + 1u;
        if (ke >= t_len) {
            out_vals[out_idx] = {0ULL, 0ULL};
            return;
        }
    }
    uint32_t sub = ke & block_mask;
    Gf128 acc = {0ULL, 0ULL};
    uint32_t cached_w = 0xFFFFFFFFu;
    uint64_t cached_val = 0ULL;
    for (uint32_t idx = s; idx < e; ++idx) {
        uint32_t c = term_col[idx];
        uint32_t bit;
        if (c < w_bits) {
            uint32_t w = c >> 6;
            if (w != cached_w) {
                cached_w = w;
                cached_val = flat_rows_t[(uint64_t)w * t_len + ke];
            }
            bit = (uint32_t)((cached_val >> (c & 63u)) & 1ULL);
        } else {
            uint32_t v = c - w_bits;
            if (v == 0u) bit = 1u;
            else if (v == 1u) bit = (sub == 0u);
            else if (v == 2u) bit = (sub == block_mask);
            else if (v == 3u) bit = (sub != block_mask);
            else bit = 0u;
        }
        if (bit) {
            acc = gf128_add(acc, term_coeff[idx]);
        }
    }
    out_vals[out_idx] = acc;
}

// Compact POD description of CCS polynomial terms with factored common prefix:
// `P = (prod_{c in common_mats[0..common_len]} V_c) * sum_{ti} coeff[ti] * prod_{j in 0..lens[ti]} V_{mats[ti,j]}`.
// Uploaded ONCE before the round loop (`extra_pts` passed directly via scalar kernel args).
typedef struct __align__(16) {
    uint32_t num_terms;
    uint32_t target_deg;
    uint32_t common_len;
    uint32_t pad0;
    Gf128 coeffs[64];
    uint8_t common_mats[8];
    uint8_t coeff_is_one[64];
    uint8_t lens[64];
    uint8_t mats[64 * 8];
    uint64_t pad1;
} CcsTermsDesc;

// Fast GF(2^128) multiply by a small integer polynomial `pt` (0..255) mod `0x87`.
__device__ __forceinline__ Gf128 gf128_mul_small_u8(Gf128 x, uint32_t pt) {
    if ((x.lo | x.hi) == 0ULL) return {0ULL, 0ULL};
    if (pt == 2u) {
        uint64_t top = x.hi >> 63;
        return {(x.lo << 1) ^ (top * 0x87ULL), (x.hi << 1) | (x.lo >> 63)};
    }
    if (pt == 3u) {
        uint64_t top = x.hi >> 63;
        return {
            x.lo ^ (x.lo << 1) ^ (top * 0x87ULL),
            x.hi ^ ((x.hi << 1) | (x.lo >> 63))
        };
    }
    Gf128 acc = {0ULL, 0ULL};
    Gf128 cur = x;
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        if ((pt >> b) & 1u) {
            acc = gf128_add(acc, cur);
        }
        if (b < 7) {
            uint64_t top = cur.hi >> 63;
            cur.hi = (cur.hi << 1) | (cur.lo >> 63);
            cur.lo = (cur.lo << 1) ^ (top * 0x87ULL);
        }
    }
    return acc;
}

// Fast GF(2^128) multiply skipping trivial `0` and `1` operands (`{0, 1}` selectors!).
__device__ __forceinline__ Gf128 gf128_mul_fast(Gf128 x, Gf128 y) {
    if (((x.lo | x.hi) == 0ULL) || ((y.lo | y.hi) == 0ULL)) return {0ULL, 0ULL};
    if (x.lo == 1ULL && x.hi == 0ULL) return y;
    if (y.lo == 1ULL && y.hi == 0ULL) return x;
    return gf128_mul_ni(x, y);
}

// Fused multi-point degree-d CCS row sumcheck round kernel.
// Evaluates `q(0)`, `q(extra_pts[0..num_extra])`, and `q_inf` in a SINGLE pass over `vals`,
// factoring common leading matrices (e.g. `mt * ms` in ClearingAir v3) for early zero-skip!
template <int MAX_SLOTS>
__device__ void ccs_row_sc_round_device(
    const Gf128* __restrict__ vals,
    const Gf128* __restrict__ rem_eq,
    const Gf128* __restrict__ eq_inst,
    const CcsTermsDesc* __restrict__ desc,
    Gf128* __restrict__ out_evals,
    uint32_t active_half_r,
    uint32_t log_t,
    uint64_t mat_stride,
    uint32_t num_extra,
    uint64_t extra_pts_packed
) {
    __shared__ uint32_t s_num_terms;
    __shared__ uint32_t s_target_deg;
    __shared__ uint32_t s_common_len;
    __shared__ uint8_t s_common_mats[8];
    __shared__ uint8_t s_coeff_is_one[64];
    __shared__ uint8_t s_lens[64];
    __shared__ uint8_t s_mats[64 * 8];
    __shared__ Gf128 s_coeffs[64];
    __shared__ Gf128 s_warp[MAX_SLOTS][8];

    uint32_t tid = threadIdx.x;
    if (tid == 0u) {
        s_num_terms = desc->num_terms;
        s_target_deg = desc->target_deg;
        s_common_len = desc->common_len;
    }
    if (tid < 8u) s_common_mats[tid] = desc->common_mats[tid];
    if (tid < 64u) {
        s_coeff_is_one[tid] = desc->coeff_is_one[tid];
        s_lens[tid] = desc->lens[tid];
        s_coeffs[tid] = desc->coeffs[tid];
    }
    for (uint32_t i = tid; i < 64u * 8u; i += blockDim.x) {
        s_mats[i] = desc->mats[i];
    }
    __syncthreads();

    uint32_t num_terms = s_num_terms;
    uint32_t target_deg = s_target_deg;
    uint32_t common_len = s_common_len;
    uint32_t num_slots = 2u + num_extra; // slot 0 = q(0), 1..=num_extra = extras, last = q_inf
    uint32_t t_len = 1u << log_t;
    uint32_t t_mask = t_len - 1u;

    uint32_t extra_pts[6];
    #pragma unroll
    for (int e = 0; e < 6; ++e) {
        extra_pts[e] = (uint32_t)((extra_pts_packed >> (e * 8)) & 0xFFu);
    }

    Gf128 acc[MAX_SLOTS];
    #pragma unroll
    for (int s = 0; s < MAX_SLOTS; ++s) acc[s] = {0ULL, 0ULL};

    uint64_t total_work = (uint64_t)active_half_r << log_t;
    uint64_t g_stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + tid; idx < total_work; idx += g_stride) {
        uint32_t p = (uint32_t)(idx >> log_t);
        uint32_t k = (uint32_t)(idx & t_mask);
        Gf128 er = rem_eq[p];
        Gf128 ek = eq_inst[k];
        if (((er.lo | er.hi) == 0ULL) || ((ek.lo | ek.hi) == 0ULL)) continue;

        uint64_t i0 = ((uint64_t)(2u * p) << log_t) + k;
        uint64_t i1 = i0 + t_len;

        // 1. Evaluate common leading prefix ONCE (skips 85-90% of pairs immediately when 0!).
        Gf128 pref[MAX_SLOTS];
        #pragma unroll
        for (int s = 0; s < MAX_SLOTS; ++s) pref[s] = {1ULL, 0ULL};
        bool pref_dead = false;
        for (uint32_t cj = 0u; cj < common_len; ++cj) {
            uint64_t m_off = (uint64_t)s_common_mats[cj] * mat_stride;
            Gf128 a = vals[m_off + i0];
            Gf128 b = vals[m_off + i1];
            if ((a.lo | a.hi | b.lo | b.hi) == 0ULL) {
                pref_dead = true;
                break;
            }
            Gf128 d = gf128_add(a, b);
            if ((d.lo | d.hi) == 0ULL) {
                // Constant along row pair (`a == b`): `V(X) = a` for finite X, `V(inf) = 0`!
                if ((pref[0].lo | pref[0].hi) != 0ULL) pref[0] = gf128_mul_fast(pref[0], a);
                for (uint32_t e = 0u; e < num_extra; ++e) {
                    uint32_t slot = 1u + e;
                    if ((pref[slot].lo | pref[slot].hi) != 0ULL) {
                        pref[slot] = gf128_mul_fast(pref[slot], a);
                    }
                }
                pref[1u + num_extra] = {0ULL, 0ULL};
            } else {
                if ((pref[0].lo | pref[0].hi) != 0ULL) pref[0] = gf128_mul_fast(pref[0], a);
                for (uint32_t e = 0u; e < num_extra; ++e) {
                    uint32_t slot = 1u + e;
                    if ((pref[slot].lo | pref[slot].hi) != 0ULL) {
                        Gf128 ev = gf128_add(a, gf128_mul_small_u8(d, extra_pts[e]));
                        pref[slot] = gf128_mul_fast(pref[slot], ev);
                    }
                }
                if ((pref[1u + num_extra].lo | pref[1u + num_extra].hi) != 0ULL) {
                    pref[1u + num_extra] = gf128_mul_fast(pref[1u + num_extra], d);
                }
            }
        }
        if (pref_dead) continue;

        uint32_t live_mask = 0u;
        for (uint32_t s = 0u; s < num_slots; ++s) {
            if ((pref[s].lo | pref[s].hi) != 0ULL) live_mask |= (1u << s);
        }
        if (live_mask == 0u) continue;

        Gf128 loc[MAX_SLOTS];
        #pragma unroll
        for (int s = 0; s < MAX_SLOTS; ++s) loc[s] = {0ULL, 0ULL};
        bool any_nz = false;

        for (uint32_t ti = 0u; ti < num_terms; ++ti) {
            uint32_t len = s_lens[ti];
            uint32_t mat_base = ti * 8u;
            bool term_dead = false;
            bool do_inf = ((common_len + len) == target_deg) && ((live_mask >> (1u + num_extra)) & 1u);

            Gf128 prod[MAX_SLOTS];
            Gf128 init_c = s_coeff_is_one[ti] ? Gf128{1ULL, 0ULL} : s_coeffs[ti];
            #pragma unroll
            for (int s = 0; s < MAX_SLOTS; ++s) {
                prod[s] = ((live_mask >> s) & 1u) ? init_c : Gf128{0ULL, 0ULL};
            }
            if (!do_inf) prod[1u + num_extra] = {0ULL, 0ULL};

            for (uint32_t j = 0u; j < len; ++j) {
                uint64_t m_off = (uint64_t)s_mats[mat_base + j] * mat_stride;
                Gf128 a = vals[m_off + i0];
                Gf128 b = vals[m_off + i1];
                if ((a.lo | a.hi | b.lo | b.hi) == 0ULL) {
                    term_dead = true;
                    break;
                }
                Gf128 d = gf128_add(a, b);
                if ((d.lo | d.hi) == 0ULL) {
                    if ((prod[0].lo | prod[0].hi) != 0ULL) prod[0] = gf128_mul_fast(prod[0], a);
                    for (uint32_t e = 0u; e < num_extra; ++e) {
                        uint32_t slot = 1u + e;
                        if ((prod[slot].lo | prod[slot].hi) != 0ULL) {
                            prod[slot] = gf128_mul_fast(prod[slot], a);
                        }
                    }
                    prod[1u + num_extra] = {0ULL, 0ULL};
                } else {
                    if ((prod[0].lo | prod[0].hi) != 0ULL) {
                        prod[0] = gf128_mul_fast(prod[0], a);
                    }
                    for (uint32_t e = 0u; e < num_extra; ++e) {
                        uint32_t slot = 1u + e;
                        if ((prod[slot].lo | prod[slot].hi) != 0ULL) {
                            Gf128 ev = gf128_add(a, gf128_mul_small_u8(d, extra_pts[e]));
                            prod[slot] = gf128_mul_fast(prod[slot], ev);
                        }
                    }
                    if (do_inf && (prod[1u + num_extra].lo | prod[1u + num_extra].hi) != 0ULL) {
                        prod[1u + num_extra] = gf128_mul_fast(prod[1u + num_extra], d);
                    }
                }
            }
            if (!term_dead) {
                for (uint32_t s = 0u; s < num_slots; ++s) {
                    if ((prod[s].lo | prod[s].hi) != 0ULL) {
                        loc[s] = gf128_add(loc[s], prod[s]);
                        any_nz = true;
                    }
                }
            }
        }

        if (any_nz) {
            Gf128 w = gf128_mul_ni(er, ek);
            for (uint32_t s = 0u; s < num_slots; ++s) {
                if ((loc[s].lo | loc[s].hi) != 0ULL) {
                    Gf128 v = (common_len > 0u) ? gf128_mul_fast(loc[s], pref[s]) : loc[s];
                    if ((v.lo | v.hi) != 0ULL) {
                        acc[s] = gf128_add(acc[s], gf128_mul_ni(w, v));
                    }
                }
            }
        }
    }

    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;
    for (uint32_t s = 0u; s < num_slots; ++s) {
        Gf128 v = warp_reduce_gf128(acc[s]);
        if (lane == 0u) s_warp[s][wid] = v;
    }
    __syncthreads();
    if (wid == 0u) {
        uint32_t nw = blockDim.x >> 5;
        for (uint32_t s = 0u; s < num_slots; ++s) {
            Gf128 bv = warp_reduce_gf128((lane < nw) ? s_warp[s][lane] : Gf128{0ULL, 0ULL});
            if (lane == 0u) {
                out_evals[(uint64_t)blockIdx.x * num_slots + s] = bv;
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void ccs_row_sc_round_s3_kernel(
    const Gf128* __restrict__ vals,
    const Gf128* __restrict__ rem_eq,
    const Gf128* __restrict__ eq_inst,
    const CcsTermsDesc* __restrict__ desc,
    Gf128* __restrict__ out_evals,
    uint32_t active_half_r,
    uint32_t log_t,
    uint64_t mat_stride,
    uint32_t num_extra,
    uint64_t extra_pts_packed
) {
    ccs_row_sc_round_device<3>(vals, rem_eq, eq_inst, desc, out_evals, active_half_r, log_t, mat_stride, num_extra, extra_pts_packed);
}

extern "C" __global__ __launch_bounds__(256, 2) void ccs_row_sc_round_s6_kernel(
    const Gf128* __restrict__ vals,
    const Gf128* __restrict__ rem_eq,
    const Gf128* __restrict__ eq_inst,
    const CcsTermsDesc* __restrict__ desc,
    Gf128* __restrict__ out_evals,
    uint32_t active_half_r,
    uint32_t log_t,
    uint64_t mat_stride,
    uint32_t num_extra,
    uint64_t extra_pts_packed
) {
    ccs_row_sc_round_device<6>(vals, rem_eq, eq_inst, desc, out_evals, active_half_r, log_t, mat_stride, num_extra, extra_pts_packed);
}

extern "C" __global__ __launch_bounds__(256, 2) void ccs_row_sc_round_s8_kernel(
    const Gf128* __restrict__ vals,
    const Gf128* __restrict__ rem_eq,
    const Gf128* __restrict__ eq_inst,
    const CcsTermsDesc* __restrict__ desc,
    Gf128* __restrict__ out_evals,
    uint32_t active_half_r,
    uint32_t log_t,
    uint64_t mat_stride,
    uint32_t num_extra,
    uint64_t extra_pts_packed
) {
    ccs_row_sc_round_device<8>(vals, rem_eq, eq_inst, desc, out_evals, active_half_r, log_t, mat_stride, num_extra, extra_pts_packed);
}

extern "C" __global__ void ccs_reduce_evals_final_kernel(
    const Gf128* __restrict__ in_evals,
    Gf128* __restrict__ final_evals,
    uint32_t num_blocks,
    uint32_t num_slots
) {
    __shared__ Gf128 s_warp[8];
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;
    uint32_t nw = blockDim.x >> 5;
    for (uint32_t s = 0u; s < num_slots; ++s) {
        Gf128 acc = {0ULL, 0ULL};
        for (uint32_t b = tid; b < num_blocks; b += blockDim.x) {
            acc = gf128_add(acc, in_evals[(uint64_t)b * num_slots + s]);
        }
        Gf128 v = warp_reduce_gf128(acc);
        if (lane == 0u) s_warp[wid] = v;
        __syncthreads();
        if (wid == 0u) {
            Gf128 bv = warp_reduce_gf128((lane < nw) ? s_warp[lane] : Gf128{0ULL, 0ULL});
            if (lane == 0u) final_evals[s] = bv;
        }
        __syncthreads();
    }
}

// Fold LSB row variable across all `n_mat` matrices using 3D grid `(k_blocks, next_eval_r, n_mat)`
// (ZERO integer divisions!) and shared-memory 256-entry byte LUT for `rc`.
extern "C" __global__ void ccs_fold_row_lsb_kernel(
    const Gf128* __restrict__ src,
    Gf128* __restrict__ dst,
    Gf128 rc,
    uint32_t active_half_r,
    uint32_t next_eval_r,
    uint32_t t_len,
    uint64_t src_mat_stride,
    uint64_t dst_mat_stride
) {
    __shared__ ByteLut256SoA s_lut;
    uint32_t p = blockIdx.y;
    uint32_t m = blockIdx.z;
    uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= next_eval_r) return;

    if (p >= active_half_r) {
        if (k < t_len) {
            dst[(uint64_t)m * dst_mat_stride + (uint64_t)p * t_len + k] = {0ULL, 0ULL};
        }
        return;
    }

    build_byte_lut256_soa_coop(rc, s_lut, threadIdx.x);
    __syncthreads();

    if (k >= t_len) return;
    uint64_t s0 = (uint64_t)m * src_mat_stride + (uint64_t)(2u * p) * t_len + k;
    uint64_t d0 = (uint64_t)m * dst_mat_stride + (uint64_t)p * t_len + k;
    Gf128 a = src[s0];
    Gf128 b = src[s0 + t_len];
    if ((a.lo | a.hi | b.lo | b.hi) == 0ULL) {
        dst[d0] = {0ULL, 0ULL};
        return;
    }
    Gf128 d = gf128_add(a, b);
    if ((d.lo | d.hi) == 0ULL) {
        dst[d0] = a;
    } else {
        dst[d0] = gf128_add(a, gf128_mul_lut256_soa(s_lut, d));
    }
}

// Phase 3A/3B: GPU weighted bit-column fold over transposed `flat_rows_t[row_words * t_len]`:
// `out_w[w * 64 + bit] = XOR_{k=0..t_len-1 : ((flat_rows_t[w * t_len + k] >> bit) & 1)} weights[k]`.
// 1 block per u64 word `w` (`grid = row_words`, `blockDim = 256`), 4 slices x 64 bits in shared memory.
extern "C" __global__ void ccs_fold_bits_weighted_kernel(
    const uint64_t* __restrict__ flat_rows_t,
    const Gf128* __restrict__ weights,
    Gf128* __restrict__ out_w,
    uint32_t t_len,
    uint32_t row_words
) {
    __shared__ uint64_t s_words[256];
    __shared__ Gf128 s_weights[256];
    __shared__ Gf128 s_red[4][64];

    uint32_t w = blockIdx.x;
    if (w >= row_words) return;
    uint32_t tid = threadIdx.x;
    uint32_t bit = tid & 63u;
    uint32_t slice = tid >> 6; // 0..3
    const uint64_t* word_row = flat_rows_t + (uint64_t)w * t_len;

    Gf128 acc = {0ULL, 0ULL};
    for (uint32_t base = 0u; base < t_len; base += 256u) {
        uint32_t k = base + tid;
        if (k < t_len) {
            s_words[tid] = word_row[k];
            s_weights[tid] = weights[k];
        } else {
            s_words[tid] = 0ULL;
            s_weights[tid] = {0ULL, 0ULL};
        }
        __syncthreads();

        uint32_t tile_n = (t_len - base < 256u) ? (t_len - base) : 256u;
        uint32_t i_start = slice * 64u;
        uint32_t i_end = i_start + 64u;
        if (i_end > tile_n) i_end = tile_n;
        for (uint32_t i = i_start; i < i_end; ++i) {
            if ((s_words[i] >> bit) & 1ULL) {
                acc = gf128_add(acc, s_weights[i]);
            }
        }
        __syncthreads();
    }

    s_red[slice][bit] = acc;
    __syncthreads();
    if (slice == 0u) {
        Gf128 sum = gf128_add(
            gf128_add(s_red[0][bit], s_red[1][bit]),
            gf128_add(s_red[2][bit], s_red[3][bit])
        );
        out_w[(uint64_t)w * 64u + bit] = sum;
    }
}

// Phase 3B: Sparse weighted bit-row linear combination for `Next` shift sumcheck:
// `out_lin[y] = XOR_{i : bit(flat_rows_t, nz_cols[i], y)} nz_weights[i] ^ virt_contrib(y)`.
// `nz_cols` is sorted ascending, so consecutive bits in the same `u64` word reuse one coalesced load!
extern "C" __global__ void ccs_next_row_lin_kernel(
    const uint64_t* __restrict__ flat_rows_t,
    const uint32_t* __restrict__ nz_cols,
    const Gf128* __restrict__ nz_weights,
    uint32_t num_nz,
    Gf128 v_one,
    Gf128 v_first,
    Gf128 v_last,
    Gf128 v_trans,
    Gf128* __restrict__ out_lin,
    uint32_t t_len,
    uint32_t block_mask
) {
    __shared__ uint32_t s_cols[256];
    __shared__ Gf128 s_weights[256];

    uint32_t tid = threadIdx.x;
    uint32_t y = blockIdx.x * blockDim.x + tid;
    bool active = (y < t_len);

    Gf128 acc = v_one;
    if (active) {
        uint32_t sub = y & block_mask;
        if (sub == 0u) acc = gf128_add(acc, v_first);
        if (sub == block_mask) acc = gf128_add(acc, v_last);
        else acc = gf128_add(acc, v_trans);
    }

    uint32_t cached_w = 0xFFFFFFFFu;
    uint64_t cached_val = 0ULL;
    for (uint32_t base = 0u; base < num_nz; base += 256u) {
        uint32_t idx = base + tid;
        if (idx < num_nz) {
            s_cols[tid] = nz_cols[idx];
            s_weights[tid] = nz_weights[idx];
        }
        __syncthreads();

        if (active) {
            uint32_t tile_n = (num_nz - base < 256u) ? (num_nz - base) : 256u;
            for (uint32_t i = 0u; i < tile_n; ++i) {
                uint32_t c = s_cols[i];
                uint32_t w = c >> 6;
                if (w != cached_w) {
                    cached_w = w;
                    cached_val = flat_rows_t[(uint64_t)w * t_len + y];
                }
                if ((cached_val >> (c & 63u)) & 1ULL) {
                    acc = gf128_add(acc, s_weights[i]);
                }
            }
        }
        __syncthreads();
    }

    if (active) {
        out_lin[y] = acc;
    }
}



