#![no_main]
sp1_zkvm::entrypoint!(main);

use core::hint::black_box;
use sp1_zkvm::syscalls::{
    syscall_keccak_permute, syscall_sha256_compress, syscall_sha256_extend,
};

pub fn main() {
    let workload_id: u32 = sp1_zkvm::io::read();
    let param: u32 = sp1_zkvm::io::read();

    let out: [u64; 4] = match workload_id {
        // 0: sha256_precompile (`param` blocks)
        0 => {
            let mut state: [u32; 8] = [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ];
            let mut w = [0u32; 64];
            for i in 0..param {
                w[0] = 0x61626380;
                for slot in &mut w[1..15] {
                    *slot = 0;
                }
                w[15] = 24;
                syscall_sha256_extend(&mut w);
                syscall_sha256_compress(&mut w, &mut state);
                if i == 0 {
                    assert_eq!(state[0], 0xba7816bf);
                }
            }
            [
                (state[0] as u64) | ((state[1] as u64) << 32),
                (state[2] as u64) | ((state[3] as u64) << 32),
                (state[4] as u64) | ((state[5] as u64) << 32),
                (state[6] as u64) | ((state[7] as u64) << 32),
            ]
        }
        // 1: keccak_precompile (`param` permutations)
        1 => {
            let mut state = [0u64; 25];
            for i in 0..param {
                syscall_keccak_permute(&mut state);
                if i == 0 {
                    assert_eq!(state[0], 0xf125_8f79_40e1_dde7);
                }
            }
            [state[0], state[1], state[2], state[3]]
        }
        // 2: fibonacci (`param` loop iterations)
        2 => {
            let mut a: u64 = black_box(0);
            let mut b: u64 = black_box(1);
            for _ in 0..param {
                let c = a.wrapping_add(b);
                a = b;
                b = c;
            }
            let a = black_box(a);
            let b = black_box(b);
            [a, b, 0, 0]
        }
        // 3: erc20-mixed-block (`param` tx iterations over 256 accounts + 256 receipt slots)
        3 => {
            let mut accounts = [10_000u64; 256];
            let mut receipts = [0u8; 2048];
            let mut seed: u64 = 0xdead_beefu64;
            let mut prng: u64 = 0x1234_5678u64;
            for _ in 0..param {
                prng ^= prng << 13;
                prng ^= prng >> 7;
                prng ^= prng << 17;
                let sender = (prng & 0xff) as usize;
                let receiver = ((prng >> 8) & 0xff) as usize;
                let amount = (prng >> 16) & 0x3f;
                let s_bal = accounts[sender];
                if s_bal >= amount {
                    accounts[sender] = s_bal - amount;
                    accounts[receiver] = accounts[receiver].wrapping_add(amount);
                }
                let r_off = sender * 8;
                receipts[r_off..r_off + 4].copy_from_slice(&(amount as u32).to_le_bytes());
                receipts[r_off + 5] = (prng & 0xff) as u8;
                seed ^= accounts[sender];
            }
            let seed = black_box(seed);
            let acc0 = black_box(accounts[0]);
            let rc0 = u32::from_le_bytes([receipts[0], receipts[1], receipts[2], receipts[3]]) as u64;
            [seed, acc0, rc0, prng]
        }
        // 4: stream-copy (`param` u64 words copied across 1024-word buffers)
        4 => {
            let mut src = [0u64; 1024];
            let mut dst = [0u64; 1024];
            for i in 0..1024 {
                src[i] = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            }
            for k in 0..(param as usize) {
                let idx = k & 1023;
                let v = black_box(src[idx]).wrapping_add(k as u64);
                unsafe {
                    core::ptr::write_volatile(&mut dst[idx], v);
                }
            }
            let sum = unsafe { core::ptr::read_volatile(&dst[0]) }
                ^ unsafe { core::ptr::read_volatile(&dst[(param as usize).saturating_sub(1) & 1023]) };
            [sum, dst[1], 0, 0]
        }
        // 5: hot-cell-inc (`param` volatile load-add-store cycles)
        5 => {
            let mut cell: u64 = 0;
            for _ in 0..param {
                unsafe {
                    let v = core::ptr::read_volatile(&cell);
                    core::ptr::write_volatile(&mut cell, v.wrapping_add(1));
                }
            }
            let final_v = unsafe { core::ptr::read_volatile(&cell) };
            [final_v, 0, 0, 0]
        }
        // 6: hint_commit_zk (private hint read + 4-word digest commit)
        6 => {
            let secret: u64 = sp1_zkvm::io::read();
            [secret, secret.wrapping_add(1), 0, 0]
        }
        _ => panic!("unknown workload_id"),
    };

    sp1_zkvm::io::commit(&out);
}
