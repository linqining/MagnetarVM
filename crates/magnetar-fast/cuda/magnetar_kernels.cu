// MagnetarVM CUDA acceleration kernels for RTX 4060 / RTX 5090 (SM 8.0+).
//
// Primary binary field: GF(2^128) = F_2[X] / (X^128 + X^7 + X^2 + X + 1)
// Representation: little-endian (lo, hi) = uint2/ulonglong2, matching Rust `Gf128(u128)`.
// Merkle hash: Davies-Meyer SHA-256 with domain-separated IVs (`SHA256_LEAF_IV`, `SHA256_NODE_IV`).

#include <stdint.h>

typedef struct __align__(16) {
    uint64_t lo;
    uint64_t hi;
} Gf128;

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

// Full GF(2^128) multiply using 3-mul Karatsuba (saves 25% over schoolbook!).
__device__ __forceinline__ Gf128 gf128_mul(Gf128 a, Gf128 b) {
    uint64_t z0_lo, z0_hi;
    uint64_t z2_lo, z2_hi;
    uint64_t z1_lo, z1_hi;

    clmul64(a.lo, b.lo, z0_lo, z0_hi);
    clmul64(a.hi, b.hi, z2_lo, z2_hi);
    clmul64(a.lo ^ a.hi, b.lo ^ b.hi, z1_lo, z1_hi);

    uint64_t mid_lo = z1_lo ^ z0_lo ^ z2_lo;
    uint64_t mid_hi = z1_hi ^ z0_hi ^ z2_hi;

    uint64_t p0 = z0_lo;
    uint64_t p1 = z0_hi ^ mid_lo;
    uint64_t p2 = z2_lo ^ mid_hi;
    uint64_t p3 = z2_hi;

    return gf128_reduce256(p0, p1, p2, p3);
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

// Multiply `a` by X^4 mod (X^128 + X^7 + X^2 + X + 1) — only 4 ops!
__device__ __forceinline__ Gf128 gf128_mul_x4(Gf128 a) {
    uint64_t top = a.hi >> 60;
    uint64_t hi = (a.hi << 4) | (a.lo >> 60);
    uint64_t lo = (a.lo << 4) ^ top ^ (top << 1) ^ (top << 2) ^ (top << 7);
    Gf128 r;
    r.lo = lo;
    r.hi = hi;
    return r;
}

// Build a 16-entry nibble table `tbl[i] = lambda * i` for 4-bit polynomial `i in 0..15`.
__device__ __forceinline__ void build_nibble_tbl16(Gf128 lam, Gf128 tbl[16]) {
    tbl[0].lo = 0; tbl[0].hi = 0;
    Gf128 x1 = lam;
    // lam * X
    uint64_t t1 = lam.hi >> 63;
    Gf128 l1 = { (lam.lo << 1) ^ (t1 * 0x87ULL), (lam.hi << 1) | (lam.lo >> 63) };
    uint64_t t2 = l1.hi >> 63;
    Gf128 l2 = { (l1.lo << 1) ^ (t2 * 0x87ULL), (l1.hi << 1) | (l1.lo >> 63) };
    uint64_t t3 = l2.hi >> 63;
    Gf128 l3 = { (l2.lo << 1) ^ (t3 * 0x87ULL), (l2.hi << 1) | (l2.lo >> 63) };

    tbl[1] = x1;
    tbl[2] = l1;
    tbl[3] = gf128_add(x1, l1);
    tbl[4] = l2;
    tbl[5] = gf128_add(tbl[1], l2);
    tbl[6] = gf128_add(tbl[2], l2);
    tbl[7] = gf128_add(tbl[3], l2);
    tbl[8] = l3;
    tbl[9] = gf128_add(tbl[1], l3);
    tbl[10] = gf128_add(tbl[2], l3);
    tbl[11] = gf128_add(tbl[3], l3);
    tbl[12] = gf128_add(tbl[4], l3);
    tbl[13] = gf128_add(tbl[5], l3);
    tbl[14] = gf128_add(tbl[6], l3);
    tbl[15] = gf128_add(tbl[7], l3);
}

// Multiply `a` by X^8 mod (X^128 + X^7 + X^2 + X + 1) — only 6 ops!
__device__ __forceinline__ Gf128 gf128_mul_x8(Gf128 a) {
    uint64_t top = a.hi >> 56;
    uint64_t hi = (a.hi << 8) | (a.lo >> 56);
    uint64_t lo = (a.lo << 8) ^ top ^ (top << 1) ^ (top << 2) ^ (top << 7);
    Gf128 r;
    r.lo = lo;
    r.hi = hi;
    return r;
}

// Build a 256-entry byte table `tbl[i] = lambda * i` cooperatively across 256 threads!
// Each thread computes its own entry independently with zero bank conflicts on write.
__device__ __forceinline__ void build_byte_tbl256_coop(Gf128 lam, Gf128 tbl[256], uint32_t tid) {
    Gf128 p[8];
    p[0] = lam;
    #pragma unroll
    for (int i = 1; i < 8; ++i) {
        uint64_t t = p[i - 1].hi >> 63;
        p[i] = { (p[i - 1].lo << 1) ^ (t * 0x87ULL), (p[i - 1].hi << 1) | (p[i - 1].lo >> 63) };
    }
    Gf128 acc = {0ULL, 0ULL};
    if (tid & 1u) acc = gf128_add(acc, p[0]);
    if (tid & 2u) acc = gf128_add(acc, p[1]);
    if (tid & 4u) acc = gf128_add(acc, p[2]);
    if (tid & 8u) acc = gf128_add(acc, p[3]);
    if (tid & 16u) acc = gf128_add(acc, p[4]);
    if (tid & 32u) acc = gf128_add(acc, p[5]);
    if (tid & 64u) acc = gf128_add(acc, p[6]);
    if (tid & 128u) acc = gf128_add(acc, p[7]);
    tbl[tid] = acc;
}

// Multiply `w` by `lambda` using precomputed 256-entry byte table (16 iters instead of 32!).
__device__ __forceinline__ Gf128 gf128_mul_tbl256(const Gf128 tbl[256], Gf128 w) {
    Gf128 acc = tbl[(uint32_t)((w.hi >> 56) & 0xFFULL)];
    #pragma unroll
    for (int i = 6; i >= 0; --i) {
        acc = gf128_mul_x8(acc);
        uint32_t byte = (uint32_t)((w.hi >> (i * 8)) & 0xFFULL);
        acc = gf128_add(acc, tbl[byte]);
    }
    #pragma unroll
    for (int i = 7; i >= 0; --i) {
        acc = gf128_mul_x8(acc);
        uint32_t byte = (uint32_t)((w.lo >> (i * 8)) & 0xFFULL);
        acc = gf128_add(acc, tbl[byte]);
    }
    return acc;
}

// Multiply `w` by `lambda` using precomputed 16-entry nibble table (shared by warp/block!).
// Horner's method from most significant nibble down to 0, using 4-bit shift + 0x87 reduction!
__device__ __forceinline__ Gf128 gf128_mul_tbl16(const Gf128 tbl[16], Gf128 w) {
    Gf128 acc = {0, 0};
    #pragma unroll
    for (int i = 15; i >= 0; --i) {
        acc = gf128_mul_x4(acc);
        uint32_t nib = (uint32_t)((w.hi >> (i * 4)) & 0xFULL);
        acc = gf128_add(acc, tbl[nib]);
    }
    #pragma unroll
    for (int i = 15; i >= 0; --i) {
        acc = gf128_mul_x4(acc);
        uint32_t nib = (uint32_t)((w.lo >> (i * 4)) & 0xFULL);
        acc = gf128_add(acc, tbl[nib]);
    }
    return acc;
}

// ---------------------------------------------------------------------------
// Additive NTT twiddle helper (constant memory up to log_block <= 30)
// ---------------------------------------------------------------------------

// Maximum supported `log_block = 30`. `basis_lo/hi[k * 30 + t] = s_hat_k(v_{k + 1 + t})`.
// Wait: 30 * 30 * 16 = 14,400 bytes -> easily fits in 64 KiB constant memory!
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
// Kernel 2: Single additive NTT layer across ALL `n_cols * num_cosets` cosets.
//           For `k >= 5` all threads in a block/warp share `lambda`, so we use
//           a fast shared-memory 16-entry nibble table when `half >= blockDim.x`.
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

    // Fast 256-entry byte table path when entire thread block shares one `lambda`.
    if (half >= (uint32_t)blockDim.x && blockDim.x == 256) {
        __shared__ Gf128 s_tbl256[256];
        uint32_t block_local = (uint32_t)(((uint64_t)blockIdx.x * blockDim.x) % half_m);
        uint32_t b_blk = block_local >> k;
        uint32_t c_global_blk = (uint32_t)(((uint64_t)blockIdx.x * blockDim.x) / half_m);
        uint32_t coset_idx_blk = c_global_blk % num_cosets;
        uint32_t base_block_blk = coset_idx_blk << (log_msg - k - 1);
        Gf128 lam_blk = eval_twiddle(k, base_block_blk + b_blk);
        bool lam_zero = ((lam_blk.lo | lam_blk.hi) == 0ULL);
        if (!lam_zero) {
            build_byte_tbl256_coop(lam_blk, s_tbl256, threadIdx.x);
        }
        __syncthreads();
        if (tid >= total_bfly) return;

        uint32_t c_global = (uint32_t)(tid / half_m);
        uint32_t local_tid = (uint32_t)(tid % half_m);
        uint32_t b = local_tid >> k;
        uint32_t off = local_tid & (half - 1u);
        uint64_t i0 = (uint64_t)c_global * m + (uint64_t)b * step + off;
        uint64_t i1 = i0 + half;

        Gf128 u = cols[i0];
        Gf128 w = cols[i1];
        Gf128 t = lam_zero ? u : gf128_add(u, gf128_mul_tbl256(s_tbl256, w));
        cols[i0] = t;
        cols[i1] = gf128_add(t, w);
        return;
    }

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
    Gf128 t = gf128_add(u, gf128_mul(lam, w));
    cols[i0] = t;
    cols[i1] = gf128_add(t, w);
}

// ---------------------------------------------------------------------------
// Kernel 3: Fused bottom `FUSED_LAYERS` (up to 9 layers = 512 elements = 8 KiB)
//           inside shared memory — eliminates up to 9 global memory passes!
//           Uses shared-memory 16-entry nibble tables for warp-uniform layers k >= 5
//           (where only 1, 2, 4, or 8 distinct twiddles exist per 512-element block!).
// ---------------------------------------------------------------------------
extern "C" __global__ void ntt_fused_low_kernel(
    Gf128* __restrict__ cols,
    int top_k,
    int log_msg,
    uint32_t n_cols,
    uint32_t num_cosets
) {
    // Supported: top_k in 0..=8 (sub_size = 2..=512, threads = sub_size / 2 <= 256).
    extern __shared__ Gf128 smem[];
    __shared__ Gf128 s_tbls[8][16];

    uint32_t sub_size = 1u << (top_k + 1);
    uint32_t half_sub = sub_size >> 1;
    uint32_t tid = threadIdx.x;
    if (tid >= half_sub) return;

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

        Gf128 prod;
        if (k >= 5) {
            uint32_t num_b = half_sub >> k;
            if (tid < num_b) {
                Gf128 lam = eval_twiddle(k, base_block + tid);
                build_nibble_tbl16(lam, s_tbls[tid]);
            }
            __syncthreads();
            prod = gf128_mul_tbl16(s_tbls[b], w);
        } else {
            Gf128 lam = eval_twiddle(k, base_block + b);
            prod = gf128_mul_opt(lam, w);
        }
        Gf128 t = gf128_add(u, prod);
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
    return (x >> n) | (x << (32u - n));
}

__device__ __forceinline__ uint32_t bswap32(uint32_t x) {
    return ((x & 0xff000000u) >> 24) |
           ((x & 0x00ff0000u) >> 8)  |
           ((x & 0x0000ff00u) << 8)  |
           ((x & 0x000000ffu) << 24);
}

__device__ __forceinline__ void sha256_compress(uint32_t st[8], const uint32_t w_in[16]) {
    uint32_t w[64];
    #pragma unroll
    for (int i = 0; i < 16; ++i) w[i] = w_in[i];
    #pragma unroll
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = st[0], b = st[1], c = st[2], d = st[3];
    uint32_t e = st[4], f = st[5], g = st[6], h = st[7];

    #pragma unroll
    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + S1 + ch + c_sha256_k[i] + w[i];
        uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = S0 + maj;
        h = g; g = f; f = e; e = d + temp1;
        d = c; c = b; b = a; a = temp1 + temp2;
    }

    st[0] += a; st[1] += b; st[2] += c; st[3] += d;
    st[4] += e; st[5] += f; st[6] += g; st[7] += h;
}

// Kernel 4a: Initialize leaf SHA-256 states to SHA256_LEAF_IV (as 8 x u32 = 32 bytes).
extern "C" __global__ void sha256_leaves_init_kernel(uint32_t* __restrict__ states, uint32_t num_leaves) {
    uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= num_leaves) return;
    uint64_t base = (uint64_t)r * 8ULL;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        states[base + i] = c_leaf_iv[i];
    }
}

// Kernel 4b: Stream-compress 4 encoded columns (64 bytes/row) directly from column-major `cols`!
extern "C" __global__ void sha256_leaves_update4_kernel(
    uint32_t* __restrict__ states,
    const uint32_t* __restrict__ cols_u32,
    uint32_t block_len
) {
    uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= block_len) return;

    uint32_t w[16];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        uint64_t off = ((uint64_t)c * block_len + r) * 4ULL;
        w[c * 4 + 0] = bswap32(cols_u32[off + 0]);
        w[c * 4 + 1] = bswap32(cols_u32[off + 1]);
        w[c * 4 + 2] = bswap32(cols_u32[off + 2]);
        w[c * 4 + 3] = bswap32(cols_u32[off + 3]);
    }

    uint32_t st[8];
    uint64_t sbase = (uint64_t)r * 8ULL;
    #pragma unroll
    for (int i = 0; i < 8; ++i) st[i] = states[sbase + i];

    sha256_compress(st, w);

    #pragma unroll
    for (int i = 0; i < 8; ++i) states[sbase + i] = st[i];
}

// Kernel 4c: Finalize leaf states (when total_row_bytes % 64 == 0) into big-endian SHA-256 digests.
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
//           children: `2 * level_size` digests (32 bytes each, big-endian bytes as u32s).
//           parents:  `level_size` digests.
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

// ---------------------------------------------------------------------------
// Kernel 6: Degree-2 product sum-check partial reduction + LSB fold
// ---------------------------------------------------------------------------
extern "C" __global__ void sumcheck_product2_reduce_kernel(
    const Gf128* __restrict__ f,
    const Gf128* __restrict__ g,
    Gf128* __restrict__ out_c0,
    Gf128* __restrict__ out_c2,
    uint64_t half
) {
    __shared__ uint64_t s_c0_lo[256];
    __shared__ uint64_t s_c0_hi[256];
    __shared__ uint64_t s_c2_lo[256];
    __shared__ uint64_t s_c2_hi[256];

    uint32_t tid = threadIdx.x;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + tid;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;

    uint64_t a0_lo = 0, a0_hi = 0, a2_lo = 0, a2_hi = 0;
    for (uint64_t i = idx; i < half; i += stride) {
        Gf128 f0 = f[2 * i];
        Gf128 f1 = f[2 * i + 1];
        Gf128 g0 = g[2 * i];
        Gf128 g1 = g[2 * i + 1];
        Gf128 p0 = gf128_mul(f0, g0);
        Gf128 p2 = gf128_mul(gf128_add(f0, f1), gf128_add(g0, g1));
        a0_lo ^= p0.lo; a0_hi ^= p0.hi;
        a2_lo ^= p2.lo; a2_hi ^= p2.hi;
    }

    s_c0_lo[tid] = a0_lo; s_c0_hi[tid] = a0_hi;
    s_c2_lo[tid] = a2_lo; s_c2_hi[tid] = a2_hi;
    __syncthreads();

    for (uint32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            s_c0_lo[tid] ^= s_c0_lo[tid + s];
            s_c0_hi[tid] ^= s_c0_hi[tid + s];
            s_c2_lo[tid] ^= s_c2_lo[tid + s];
            s_c2_hi[tid] ^= s_c2_hi[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        out_c0[blockIdx.x] = { s_c0_lo[0], s_c0_hi[0] };
        out_c2[blockIdx.x] = { s_c2_lo[0], s_c2_hi[0] };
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

// Fast block-uniform fold using shared-memory nibble table for challenge `r`!
// Every thread in the block shares the exact same `r`, so `gf128_mul_tbl16` is 2x-3x faster.
extern "C" __global__ void fold_lsb_fast_kernel(
    const Gf128* __restrict__ src,
    Gf128* __restrict__ dst,
    Gf128 r,
    uint64_t half
) {
    __shared__ Gf128 s_tbl[16];
    if (threadIdx.x == 0) {
        build_nibble_tbl16(r, s_tbl);
    }
    __syncthreads();
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= half) return;
    Gf128 v0 = src[2 * i];
    Gf128 v1 = src[2 * i + 1];
    dst[i] = gf128_add(v0, gf128_mul_tbl16(s_tbl, gf128_add(v0, v1)));
}

// Reduce partial (c0, c2) arrays from `sumcheck_product2_reduce_kernel` into 1 pair on GPU!
extern "C" __global__ void sumcheck_product2_final_kernel(
    const Gf128* __restrict__ in_c0,
    const Gf128* __restrict__ in_c2,
    Gf128* __restrict__ out_pair,
    uint32_t count
) {
    __shared__ uint64_t s0l[256], s0h[256], s2l[256], s2h[256];
    uint32_t tid = threadIdx.x;
    uint64_t a0l = 0, a0h = 0, a2l = 0, a2h = 0;
    for (uint32_t i = tid; i < count; i += blockDim.x) {
        Gf128 v0 = in_c0[i];
        Gf128 v2 = in_c2[i];
        a0l ^= v0.lo; a0h ^= v0.hi;
        a2l ^= v2.lo; a2h ^= v2.hi;
    }
    s0l[tid] = a0l; s0h[tid] = a0h;
    s2l[tid] = a2l; s2h[tid] = a2h;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            s0l[tid] ^= s0l[tid + s]; s0h[tid] ^= s0h[tid + s];
            s2l[tid] ^= s2l[tid + s]; s2h[tid] ^= s2h[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_pair[0] = { s0l[0], s0h[0] };
        out_pair[1] = { s2l[0], s2h[0] };
    }
}

// ---------------------------------------------------------------------------
// Kernel 6b: Gruen split-eq degree-3 R1CS sum-check reduction + final reduce
//            Computes:
//              q0 = sum_i w_i * (a0 * b0 + c0)
//              q2 = sum_i w_i * ((a0 + a1) * (b0 + b1))
//              q1 = sum_i w_i * (a0*(b0+b1) + (a0+a1)*b0 + c0 + c1)  [if need_q1]
//            where w_i = eq_lo[i & lo_mask] * eq_hi[i >> lo_bits].
// ---------------------------------------------------------------------------
extern "C" __global__ void eq_r1cs_gruen_reduce_kernel(
    const Gf128* __restrict__ a,
    const Gf128* __restrict__ b,
    const Gf128* __restrict__ c,
    const Gf128* __restrict__ eq_lo,
    const Gf128* __restrict__ eq_hi,
    Gf128* __restrict__ out_q0,
    Gf128* __restrict__ out_q1,
    Gf128* __restrict__ out_q2,
    uint64_t half,
    uint32_t lo_bits,
    uint32_t need_q1
) {
    __shared__ uint64_t s0l[256], s0h[256], s1l[256], s1h[256], s2l[256], s2h[256];
    uint32_t tid = threadIdx.x;
    uint32_t lo_len = 1u << lo_bits;
    uint64_t hi_len = (half + lo_len - 1u) >> lo_bits;

    uint64_t a0l = 0, a0h = 0, a1l = 0, a1h = 0, a2l = 0, a2h = 0;

    // Factor `eq_hi[hi_idx]` outside the inner `lo_idx` loop:
    // eliminates 2 of 5 (or 3 of 8) `gf128_mul` calls per element!
    for (uint64_t hi_idx = (uint64_t)blockIdx.x; hi_idx < hi_len; hi_idx += (uint64_t)gridDim.x) {
        uint64_t h0l = 0, h0h = 0, h1l = 0, h1h = 0, h2l = 0, h2h = 0;
        uint64_t base = hi_idx << lo_bits;
        uint32_t lim = (base + lo_len <= half) ? lo_len : (uint32_t)(half - base);
        for (uint32_t lo_idx = tid; lo_idx < lim; lo_idx += blockDim.x) {
            uint64_t i = base + lo_idx;
            Gf128 wl = eq_lo[lo_idx];
            Gf128 av0 = a[2 * i];
            Gf128 av1 = a[2 * i + 1];
            Gf128 bv0 = b[2 * i];
            Gf128 bv1 = b[2 * i + 1];
            Gf128 cv0 = c[2 * i];
            Gf128 da = gf128_add(av0, av1);
            Gf128 db = gf128_add(bv0, bv1);
            Gf128 t0 = gf128_mul(wl, gf128_add(gf128_mul(av0, bv0), cv0));
            Gf128 t2 = gf128_mul(wl, gf128_mul(da, db));
            h0l ^= t0.lo; h0h ^= t0.hi;
            h2l ^= t2.lo; h2h ^= t2.hi;
            if (need_q1) {
                Gf128 cv1 = c[2 * i + 1];
                Gf128 mid = gf128_add(gf128_mul(av0, db), gf128_mul(da, bv0));
                Gf128 t1 = gf128_mul(wl, gf128_add(mid, gf128_add(cv0, cv1)));
                h1l ^= t1.lo; h1h ^= t1.hi;
            }
        }
        Gf128 wh = eq_hi[hi_idx];
        Gf128 g0 = gf128_mul(wh, { h0l, h0h });
        Gf128 g2 = gf128_mul(wh, { h2l, h2h });
        a0l ^= g0.lo; a0h ^= g0.hi;
        a2l ^= g2.lo; a2h ^= g2.hi;
        if (need_q1) {
            Gf128 g1 = gf128_mul(wh, { h1l, h1h });
            a1l ^= g1.lo; a1h ^= g1.hi;
        }
    }

    s0l[tid] = a0l; s0h[tid] = a0h;
    s1l[tid] = a1l; s1h[tid] = a1h;
    s2l[tid] = a2l; s2h[tid] = a2h;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            s0l[tid] ^= s0l[tid + s]; s0h[tid] ^= s0h[tid + s];
            s1l[tid] ^= s1l[tid + s]; s1h[tid] ^= s1h[tid + s];
            s2l[tid] ^= s2l[tid + s]; s2h[tid] ^= s2h[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_q0[blockIdx.x] = { s0l[0], s0h[0] };
        out_q1[blockIdx.x] = { s1l[0], s1h[0] };
        out_q2[blockIdx.x] = { s2l[0], s2h[0] };
    }
}

extern "C" __global__ void eq_r1cs_gruen_final_kernel(
    const Gf128* __restrict__ in_q0,
    const Gf128* __restrict__ in_q1,
    const Gf128* __restrict__ in_q2,
    Gf128* __restrict__ out_triple,
    uint32_t count
) {
    __shared__ uint64_t s0l[256], s0h[256], s1l[256], s1h[256], s2l[256], s2h[256];
    uint32_t tid = threadIdx.x;
    uint64_t a0l = 0, a0h = 0, a1l = 0, a1h = 0, a2l = 0, a2h = 0;
    for (uint32_t i = tid; i < count; i += blockDim.x) {
        Gf128 v0 = in_q0[i];
        Gf128 v1 = in_q1[i];
        Gf128 v2 = in_q2[i];
        a0l ^= v0.lo; a0h ^= v0.hi;
        a1l ^= v1.lo; a1h ^= v1.hi;
        a2l ^= v2.lo; a2h ^= v2.hi;
    }
    s0l[tid] = a0l; s0h[tid] = a0h;
    s1l[tid] = a1l; s1h[tid] = a1h;
    s2l[tid] = a2l; s2h[tid] = a2h;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            s0l[tid] ^= s0l[tid + s]; s0h[tid] ^= s0h[tid + s];
            s1l[tid] ^= s1l[tid + s]; s1h[tid] ^= s1h[tid + s];
            s2l[tid] ^= s2l[tid + s]; s2h[tid] ^= s2h[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_triple[0] = { s0l[0], s0h[0] };
        out_triple[1] = { s1l[0], s1h[0] };
        out_triple[2] = { s2l[0], s2h[0] };
    }
}

// ---------------------------------------------------------------------------
// Kernel 6c: Simultaneous 2-array or 3-array LSB fold (1 kernel launch per round!)
//            Uses block-uniform shared-memory nibble table for challenge `r`.
// ---------------------------------------------------------------------------
extern "C" __global__ void fold_lsb_pair_kernel(
    const Gf128* __restrict__ f_src,
    const Gf128* __restrict__ g_src,
    Gf128* __restrict__ f_dst,
    Gf128* __restrict__ g_dst,
    Gf128 r,
    uint64_t half
) {
    __shared__ Gf128 s_tbl[16];
    if (threadIdx.x == 0) {
        build_nibble_tbl16(r, s_tbl);
    }
    __syncthreads();
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= half) return;
    Gf128 f0 = f_src[2 * i], f1 = f_src[2 * i + 1];
    Gf128 g0 = g_src[2 * i], g1 = g_src[2 * i + 1];
    f_dst[i] = gf128_add(f0, gf128_mul_tbl16(s_tbl, gf128_add(f0, f1)));
    g_dst[i] = gf128_add(g0, gf128_mul_tbl16(s_tbl, gf128_add(g0, g1)));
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
    __shared__ Gf128 s_tbl[16];
    if (threadIdx.x == 0) {
        build_nibble_tbl16(r, s_tbl);
    }
    __syncthreads();
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= half) return;
    Gf128 a0 = a_src[2 * i], a1 = a_src[2 * i + 1];
    Gf128 b0 = b_src[2 * i], b1 = b_src[2 * i + 1];
    Gf128 c0 = c_src[2 * i], c1 = c_src[2 * i + 1];
    a_dst[i] = gf128_add(a0, gf128_mul_tbl16(s_tbl, gf128_add(a0, a1)));
    b_dst[i] = gf128_add(b0, gf128_mul_tbl16(s_tbl, gf128_add(b0, b1)));
    c_dst[i] = gf128_add(c0, gf128_mul_tbl16(s_tbl, gf128_add(c0, c1)));
}

// ---------------------------------------------------------------------------
// Kernel 7: Batched gather for resident GpuCommit opening (136 rows & ~1K siblings)
//           Turns ~2,100 synchronous PCIe D2H calls into 2 tiny transfers!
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

// Sanity test kernel: verify GF(2^128) multiply & nibble table match CPU bit-for-bit.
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
