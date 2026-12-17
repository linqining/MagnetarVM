//! Low-level MagnetarVM RISC-V syscall bindings with host reference fallbacks.

pub const SYS_EXIT: usize = 93;
pub const SYS_HINT: usize = 1000;
pub const SYS_HINT_LEN: usize = 1002;
pub const SYS_COMMIT: usize = 1003;

pub const SYS_SHA256_COMPRESS: usize = 0x0101;
pub const SYS_KECCAK_PERMUTE: usize = 0x0102;
pub const SYS_GF128_MUL: usize = 0x0103;
pub const SYS_GF128_DOT16: usize = 0x0104;
pub const SYS_MUL32_8: usize = 0x0105;
pub const SYS_NTT_BFLY8: usize = 0x0106;

#[cfg(target_arch = "riscv64")]
#[repr(C, align(8))]
struct Aligned64([u8; 64]);

#[cfg(target_arch = "riscv64")]
#[repr(C, align(8))]
struct Aligned32([u8; 32]);

#[cfg(target_arch = "riscv64")]
#[repr(C, align(8))]
struct AlignedShaState([u32; 8]);

/// Halt the guest cleanly with exit code `code` via `SYS_EXIT`.
#[inline]
pub fn sys_exit(code: usize) -> ! {
    #[cfg(target_arch = "riscv64")]
    unsafe {
        core::arch::asm!(
            "ecall",
            in("a0") code,
            in("a7") SYS_EXIT,
            options(noreturn, nostack),
        );
    }
    #[cfg(not(target_arch = "riscv64"))]
    {
        let _ = code;
        panic!("sys_exit called on host target");
    }
}

/// Read the next 64-bit little-endian word from the private host hint tape (`SYS_HINT`).
#[inline]
pub fn sys_hint_read() -> u64 {
    #[cfg(target_arch = "riscv64")]
    unsafe {
        let out: u64;
        core::arch::asm!(
            "ecall",
            lateout("a0") out,
            in("a7") SYS_HINT,
            options(nostack),
        );
        out
    }
    #[cfg(not(target_arch = "riscv64"))]
    {
        0
    }
}

/// Query remaining unread 64-bit words on the private host hint tape (`SYS_HINT_LEN`).
#[inline]
pub fn sys_hint_len() -> u64 {
    #[cfg(target_arch = "riscv64")]
    unsafe {
        let out: u64;
        core::arch::asm!(
            "ecall",
            lateout("a0") out,
            in("a7") SYS_HINT_LEN,
            options(nostack),
        );
        out
    }
    #[cfg(not(target_arch = "riscv64"))]
    {
        0
    }
}

/// Commit a 32-byte public output digest into virtual registers `x36..x39` (`SYS_COMMIT`).
#[inline]
pub fn sys_commit(digest: &[u8; 32]) {
    #[cfg(target_arch = "riscv64")]
    unsafe {
        if ((digest.as_ptr() as usize) & 7) == 0 {
            core::arch::asm!(
                "ecall",
                in("a0") digest.as_ptr(),
                in("a7") SYS_COMMIT,
                options(nostack),
            );
        } else {
            let aligned = Aligned32(*digest);
            core::arch::asm!(
                "ecall",
                in("a0") aligned.0.as_ptr(),
                in("a7") SYS_COMMIT,
                options(nostack),
            );
        }
    }
    #[cfg(not(target_arch = "riscv64"))]
    {
        let _ = digest;
    }
}

/// Hardware-accelerated SHA-256 single-block compression (`SYS_SHA256_COMPRESS`).
#[inline]
pub fn sys_sha256_compress(state: &mut [u32; 8], block: &[u8; 64]) {
    #[cfg(target_arch = "riscv64")]
    unsafe {
        if ((state.as_ptr() as usize) & 7) == 0 && ((block.as_ptr() as usize) & 7) == 0 {
            core::arch::asm!(
                "ecall",
                in("a0") state.as_mut_ptr(),
                in("a1") block.as_ptr(),
                in("a7") SYS_SHA256_COMPRESS,
                options(nostack),
            );
        } else {
            let mut a_state = AlignedShaState(*state);
            let a_block = Aligned64(*block);
            core::arch::asm!(
                "ecall",
                in("a0") a_state.0.as_mut_ptr(),
                in("a1") a_block.0.as_ptr(),
                in("a7") SYS_SHA256_COMPRESS,
                options(nostack),
            );
            *state = a_state.0;
        }
    }
    #[cfg(not(target_arch = "riscv64"))]
    {
        host_sha256_compress(state, block);
    }
}

/// Hardware-accelerated Keccak-f[1600] permutation (`SYS_KECCAK_PERMUTE`).
#[inline]
pub fn sys_keccak_permute(state: &mut [u64; 25]) {
    #[cfg(target_arch = "riscv64")]
    unsafe {
        core::arch::asm!(
            "ecall",
            in("a0") state.as_mut_ptr(),
            in("a7") SYS_KECCAK_PERMUTE,
            options(nostack),
        );
    }
    #[cfg(not(target_arch = "riscv64"))]
    {
        host_keccak_permute(state);
    }
}

/// Hardware-accelerated `GF(2^128)` multiplication (`SYS_GF128_MUL`): `*a = (*a) * (*b)`.
#[inline]
pub fn sys_gf128_mul(a: &mut [u64; 2], b: &[u64; 2]) {
    #[cfg(target_arch = "riscv64")]
    unsafe {
        core::arch::asm!(
            "ecall",
            in("a0") a.as_mut_ptr(),
            in("a1") b.as_ptr(),
            in("a7") SYS_GF128_MUL,
            options(nostack),
        );
    }
    #[cfg(not(target_arch = "riscv64"))]
    {
        let lhs = (a[0] as u128) | ((a[1] as u128) << 64);
        let rhs = (b[0] as u128) | ((b[1] as u128) << 64);
        let prod = host_gf128_mul(lhs, rhs);
        a[0] = prod as u64;
        a[1] = (prod >> 64) as u64;
    }
}

/// Hardware-accelerated 16-lane `GF(2^128)` dot product (`SYS_GF128_DOT16`).
#[inline]
pub fn sys_gf128_dot16(acc: &mut [u64; 2], a: &[[u64; 2]; 16], b: &[[u64; 2]; 16]) {
    #[cfg(target_arch = "riscv64")]
    unsafe {
        core::arch::asm!(
            "ecall",
            in("a0") acc.as_mut_ptr(),
            in("a1") a.as_ptr(),
            in("a2") b.as_ptr(),
            in("a7") SYS_GF128_DOT16,
            options(nostack),
        );
    }
    #[cfg(not(target_arch = "riscv64"))]
    {
        let mut sum = (acc[0] as u128) | ((acc[1] as u128) << 64);
        for i in 0..16 {
            let lhs = (a[i][0] as u128) | ((a[i][1] as u128) << 64);
            let rhs = (b[i][0] as u128) | ((b[i][1] as u128) << 64);
            sum ^= host_gf128_mul(lhs, rhs);
        }
        acc[0] = sum as u64;
        acc[1] = (sum >> 64) as u64;
    }
}

/// Hardware-accelerated 8-lane unsigned `32 x 32 -> 64`-bit multiply (`SYS_MUL32_8`).
/// Computes `out[i] = (a[i] as u64) * (b[i] as u64)` for `i in 0..8`.
#[inline]
pub fn sys_mul32_8(out: &mut [u64; 8], a: &[u32; 8], b: &[u32; 8]) {
    #[cfg(target_arch = "riscv64")]
    unsafe {
        #[repr(C, align(8))]
        struct Aligned8U32([u32; 8]);
        if ((a.as_ptr() as usize) & 7) == 0 && ((b.as_ptr() as usize) & 7) == 0 {
            core::arch::asm!(
                "ecall",
                in("a0") out.as_mut_ptr(),
                in("a1") a.as_ptr(),
                in("a2") b.as_ptr(),
                in("a7") SYS_MUL32_8,
                options(nostack),
            );
        } else {
            let aa = Aligned8U32(*a);
            let bb = Aligned8U32(*b);
            core::arch::asm!(
                "ecall",
                in("a0") out.as_mut_ptr(),
                in("a1") aa.0.as_ptr(),
                in("a2") bb.0.as_ptr(),
                in("a7") SYS_MUL32_8,
                options(nostack),
            );
        }
    }
    #[cfg(not(target_arch = "riscv64"))]
    {
        for i in 0..8 {
            out[i] = (a[i] as u64) * (b[i] as u64);
        }
    }
}

/// Hardware-accelerated 8-lane fused 28-bit Solinas NTT butterfly (`SYS_NTT_BFLY8`).
///
/// `out` holds `[u_out[0..8], v_out[0..8]]` (16 `u32`s = 8 `u64` words, 8-byte aligned).
/// `z_and_limb` holds `zeta[0..8]` (4 `u64` words) followed by `limb` (`0` = Q0, `1` = Q1) at word 4.
#[inline]
pub fn sys_ntt_bfly8(
    out: &mut [u64; 8],
    u: &[u32; 8],
    b: &[u32; 8],
    z_and_limb: &[u64; 5],
) {
    #[cfg(target_arch = "riscv64")]
    unsafe {
        #[repr(C, align(8))]
        struct Aligned8U32([u32; 8]);
        if ((u.as_ptr() as usize) & 7) == 0 && ((b.as_ptr() as usize) & 7) == 0 {
            core::arch::asm!(
                "ecall",
                in("a0") out.as_mut_ptr(),
                in("a1") u.as_ptr(),
                in("a2") b.as_ptr(),
                in("a3") z_and_limb.as_ptr(),
                in("a7") SYS_NTT_BFLY8,
                options(nostack),
            );
        } else {
            let uu = Aligned8U32(*u);
            let bb = Aligned8U32(*b);
            core::arch::asm!(
                "ecall",
                in("a0") out.as_mut_ptr(),
                in("a1") uu.0.as_ptr(),
                in("a2") bb.0.as_ptr(),
                in("a3") z_and_limb.as_ptr(),
                in("a7") SYS_NTT_BFLY8,
                options(nostack),
            );
        }
    }
    #[cfg(not(target_arch = "riscv64"))]
    {
        let q: u64 = if (z_and_limb[4] & 1) == 0 {
            268_369_921
        } else {
            268_361_729
        };
        let mut uo = [0u64; 8];
        let mut vo = [0u64; 8];
        for i in 0..8 {
            let z = ((z_and_limb[i >> 1] >> ((i & 1) * 32)) & 0xffff_ffff) as u64;
            let v = ((b[i] as u64) * z) % q;
            let uv = u[i] as u64;
            let s = uv + v;
            uo[i] = if s >= q { s - q } else { s };
            vo[i] = if uv >= v { uv - v } else { uv + q - v };
        }
        for k in 0..4 {
            out[k] = (uo[2 * k] & 0xffff_ffff) | ((uo[2 * k + 1] & 0xffff_ffff) << 32);
            out[4 + k] = (vo[2 * k] & 0xffff_ffff) | ((vo[2 * k + 1] & 0xffff_ffff) << 32);
        }
    }
}

#[cfg(not(target_arch = "riscv64"))]
fn host_gf128_mul(mut a: u128, mut b: u128) -> u128 {
    let mut res = 0u128;
    while b != 0 {
        if (b & 1) != 0 {
            res ^= a;
        }
        let hi = (a >> 127) != 0;
        a <<= 1;
        if hi {
            a ^= 0x87;
        }
        b >>= 1;
    }
    res
}

#[cfg(not(target_arch = "riscv64"))]
fn host_sha256_compress(state: &mut [u32; 8], block: &[u8; 64]) {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut w = [0u32; 64];
    for i in 0..16 {
        w[i] = u32::from_be_bytes([
            block[4 * i],
            block[4 * i + 1],
            block[4 * i + 2],
            block[4 * i + 3],
        ]);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let temp1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(K[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = s0.wrapping_add(maj);
        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(temp1);
        d = c;
        c = b;
        b = a;
        a = temp1.wrapping_add(temp2);
    }
    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

#[cfg(not(target_arch = "riscv64"))]
fn host_keccak_permute(state: &mut [u64; 25]) {
    const RC: [u64; 24] = [
        0x0000000000000001, 0x0000000000008082, 0x800000000000808a, 0x8000000080008000,
        0x000000000000808b, 0x0000000080000001, 0x8000000080008081, 0x8000000000008009,
        0x000000000000008a, 0x0000000000000088, 0x0000000080008009, 0x000000008000000a,
        0x000000008000808b, 0x800000000000008b, 0x8000000000008089, 0x8000000000008003,
        0x8000000000008002, 0x8000000000000080, 0x000000000000800a, 0x800000008000000a,
        0x8000000080008081, 0x8000000000008080, 0x0000000080000001, 0x8000000080008008,
    ];
    const RHO: [u32; 25] = [
        0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56,
        14,
    ];
    for &rc in &RC {
        let mut c = [0u64; 5];
        for x in 0..5 {
            c[x] = state[x] ^ state[x + 5] ^ state[x + 10] ^ state[x + 15] ^ state[x + 20];
        }
        for x in 0..5 {
            let d = c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1);
            for y in 0..5 {
                state[x + 5 * y] ^= d;
            }
        }
        let mut b = [0u64; 25];
        for y in 0..5 {
            for x in 0..5 {
                let idx = x + 5 * y;
                let nidx = y + 5 * ((2 * x + 3 * y) % 5);
                b[nidx] = state[idx].rotate_left(RHO[idx]);
            }
        }
        for y in 0..5 {
            for x in 0..5 {
                let idx = x + 5 * y;
                state[idx] = b[idx] ^ ((!b[(x + 1) % 5 + 5 * y]) & b[(x + 2) % 5 + 5 * y]);
            }
        }
        state[0] ^= rc;
    }
}
