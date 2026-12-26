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

extern "C" __global__ __launch_bounds__(256, 2) void eq_r1cs_gruen_reduce_noq1_kernel(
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
