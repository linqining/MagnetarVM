//! Realistic RV64I benchmark workloads modeled after Magnetar Paper Table 1.
//!
//! Each workload builder emits a self-contained RV64I `ProgramImage` + initial RAM bytes
//! calibrated to run for approximately `target_cycles` virtual cycles (then halt cleanly
//! via `ECALL`, padded to exact power-of-two `target_cycles`).

use crate::rv64i::{preprocess_rv64i, PreprocessedRom};
use magnetar_spec::{Instruction, MachineConfig, Op, ProgramImage};

fn enc(op: Op, rd: u8, rs1: u8, rs2: u8, imm: i64, shamt: u8) -> u32 {
    Instruction {
        op,
        rd,
        rs1,
        rs2,
        imm,
        shamt,
    }
    .encode()
}

pub struct Workload {
    pub name: &'static str,
    pub rom: PreprocessedRom,
    pub initial_ram_bytes: Vec<u8>,
}

fn default_config(ram_addr_bits: usize, target_cycles: usize) -> MachineConfig {
    let rom_base = 0x1000u64;
    let ram_base = 0x1000_0000u64;
    let ram_bytes = 1usize << (ram_addr_bits + 3);
    MachineConfig {
        entry: rom_base,
        rom_base,
        ram_base,
        ram_size: ram_bytes,
        stack_top: ram_base + ram_bytes as u64,
        max_cycles: target_cycles as u64,
    }
}

/// Emit `x_reg = val` using 1–2 instructions (`LUI` + `ADDI` for up to 31-bit positive ints).
fn push_load_imm32(prog: &mut Vec<u32>, rd: u8, val: u32) {
    let lo = (val & 0xfff) as i32;
    let (hi, lo_s) = if lo >= 0x800 {
        ((val >> 12).wrapping_add(1), lo - 0x1000)
    } else {
        (val >> 12, lo)
    };
    if hi != 0 {
        prog.push(enc(Op::Lui, rd, 0, 0, (hi << 12) as i32 as i64, 0));
        if lo_s != 0 {
            prog.push(enc(Op::Addi, rd, rd, 0, lo_s as i64, 0));
        }
    } else {
        prog.push(enc(Op::Addi, rd, 0, 0, lo_s as i64, 0));
    }
}

/// 1. `fibonacci`: tight pure-ALU register recurrence (Paper Table 1).
/// Loop body = 5 cycles (`add, addi, addi, addi, bne`).
pub fn workload_fibonacci(target_cycles: usize, ram_addr_bits: usize) -> Workload {
    let iters = ((target_cycles.saturating_sub(32)) / 5).max(1) as u32;
    let mut prog = Vec::new();
    prog.push(enc(Op::Addi, 1, 0, 0, 0, 0)); // a = 0
    prog.push(enc(Op::Addi, 2, 0, 0, 1, 0)); // b = 1
    push_load_imm32(&mut prog, 4, iters);
    let loop_pc = prog.len();
    prog.push(enc(Op::Add, 3, 1, 2, 0, 0)); // c = a + b
    prog.push(enc(Op::Addi, 1, 2, 0, 0, 0)); // a = b
    prog.push(enc(Op::Addi, 2, 3, 0, 0, 0)); // b = c
    prog.push(enc(Op::Addi, 4, 4, 0, -1, 0)); // i -= 1
    let back = -((prog.len() - loop_pc) as i64) * 4;
    prog.push(enc(Op::Bne, 0, 4, 0, back, 0));
    prog.push(enc(Op::Ecall, 0, 0, 0, 0, 0));

    let cfg = default_config(ram_addr_bits, target_cycles);
    let rom = preprocess_rv64i(&ProgramImage::new(cfg.rom_base, prog), &cfg, ram_addr_bits).unwrap();
    Workload {
        name: "fibonacci",
        rom,
        initial_ram_bytes: Vec::new(),
    }
}

/// 2. `hot_cell_increment`: repeated load-add-store to a single hot RAM cell (Paper Table 1).
/// Stresses RAM Twist read/write dependency chain (`ld, addi, sd, addi, bne` = 5 cyc/iter).
pub fn workload_hot_cell_increment(target_cycles: usize, ram_addr_bits: usize) -> Workload {
    let iters = ((target_cycles.saturating_sub(32)) / 5).max(1) as u32;
    let mut prog = Vec::new();
    prog.push(enc(Op::Lui, 10, 0, 0, 0x1000_0000, 0)); // base = ram_base
    push_load_imm32(&mut prog, 4, iters);
    let loop_pc = prog.len();
    prog.push(enc(Op::Ld, 1, 10, 0, 0, 0));
    prog.push(enc(Op::Addi, 1, 1, 0, 1, 0));
    prog.push(enc(Op::Sd, 0, 10, 1, 0, 0));
    prog.push(enc(Op::Addi, 4, 4, 0, -1, 0));
    let back = -((prog.len() - loop_pc) as i64) * 4;
    prog.push(enc(Op::Bne, 0, 4, 0, back, 0));
    prog.push(enc(Op::Ecall, 0, 0, 0, 0, 0));

    let cfg = default_config(ram_addr_bits, target_cycles);
    let rom = preprocess_rv64i(&ProgramImage::new(cfg.rom_base, prog), &cfg, ram_addr_bits).unwrap();
    Workload {
        name: "hot-cell-inc",
        rom,
        initial_ram_bytes: 7u64.to_le_bytes().to_vec(),
    }
}

/// 3. `stream_copy`: sequential memory stream copy across thousands of distinct RAM cells!
/// Stresses sparse-to-dense RAM Twist across high unique-cell footprint (Paper Table 1).
/// Loop body = 9 cycles (`add, ld, add, xori, sd, addi, and, addi, bne`).
pub fn workload_stream_copy(target_cycles: usize, ram_addr_bits: usize) -> Workload {
    let half_words = (1usize << (ram_addr_bits - 1)).min(16384);
    let mask_bytes = ((half_words * 8) - 1) as u32;
    let dst_off = (half_words * 8) as u32;
    let iters = ((target_cycles.saturating_sub(64)) / 9).max(1) as u32;

    let mut prog = Vec::new();
    prog.push(enc(Op::Lui, 10, 0, 0, 0x1000_0000, 0)); // src_base
    push_load_imm32(&mut prog, 11, dst_off);
    prog.push(enc(Op::Add, 11, 10, 11, 0, 0)); // dst_base = ram_base + dst_off
    push_load_imm32(&mut prog, 12, mask_bytes);
    prog.push(enc(Op::Addi, 13, 0, 0, 0, 0)); // byte_idx = 0
    push_load_imm32(&mut prog, 4, iters);

    let loop_pc = prog.len();
    prog.push(enc(Op::Add, 14, 10, 13, 0, 0)); // src_ptr
    prog.push(enc(Op::Ld, 1, 14, 0, 0, 0));
    prog.push(enc(Op::Add, 15, 11, 13, 0, 0)); // dst_ptr
    prog.push(enc(Op::Xori, 1, 1, 0, 0x55, 0));
    prog.push(enc(Op::Sd, 0, 15, 1, 0, 0));
    prog.push(enc(Op::Addi, 13, 13, 0, 8, 0));
    prog.push(enc(Op::And, 13, 13, 12, 0, 0));
    prog.push(enc(Op::Addi, 4, 4, 0, -1, 0));
    let back = -((prog.len() - loop_pc) as i64) * 4;
    prog.push(enc(Op::Bne, 0, 4, 0, back, 0));
    prog.push(enc(Op::Ecall, 0, 0, 0, 0, 0));

    let mut init_bytes = vec![0u8; half_words * 8];
    for i in 0..half_words {
        let v = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0xcafe_babe;
        init_bytes[i * 8..(i + 1) * 8].copy_from_slice(&v.to_le_bytes());
    }

    let cfg = default_config(ram_addr_bits, target_cycles);
    let rom = preprocess_rv64i(&ProgramImage::new(cfg.rom_base, prog), &cfg, ram_addr_bits).unwrap();
    Workload {
        name: "stream-copy",
        rom,
        initial_ram_bytes: init_bytes,
    }
}

/// 4. `sha256_mix`: heavy shift + rotate + bitwise + 32-bit add workload (SHA-256 compression style).
/// Exercises Shift BinaryRouter (`srli, slli, srliw, slliw, xor, and, addw`) + ALU!
pub fn workload_sha256_mix(target_cycles: usize, ram_addr_bits: usize) -> Workload {
    // 18 instructions per round
    let iters = ((target_cycles.saturating_sub(64)) / 18).max(1) as u32;
    let mut prog = Vec::new();
    push_load_imm32(&mut prog, 1, 0x6a09e667); // a
    push_load_imm32(&mut prog, 2, 0xbb67ae85); // b
    push_load_imm32(&mut prog, 3, 0x3c6ef372); // c
    push_load_imm32(&mut prog, 5, 0xa54ff53a); // e
    push_load_imm32(&mut prog, 6, 0x510e527f); // f
    push_load_imm32(&mut prog, 7, 0x9b05688c); // g
    push_load_imm32(&mut prog, 8, 0x1f83d9ab); // h
    push_load_imm32(&mut prog, 4, iters);

    let loop_pc = prog.len();
    // Sigma1(e) = rotr32(e,6) ^ rotr32(e,11) ^ rotr32(e,25)
    prog.push(enc(Op::Srliw, 10, 5, 0, 0, 6));
    prog.push(enc(Op::Slliw, 11, 5, 0, 0, 26));
    prog.push(enc(Op::Or, 10, 10, 11, 0, 0));
    prog.push(enc(Op::Srliw, 11, 5, 0, 0, 11));
    prog.push(enc(Op::Slliw, 12, 5, 0, 0, 21));
    prog.push(enc(Op::Or, 11, 11, 12, 0, 0));
    prog.push(enc(Op::Xor, 10, 10, 11, 0, 0));
    // Ch(e, f, g) = (e & f) ^ (~e & g) = g ^ (e & (f ^ g))
    prog.push(enc(Op::Xor, 13, 6, 7, 0, 0));
    prog.push(enc(Op::And, 13, 5, 13, 0, 0));
    prog.push(enc(Op::Xor, 13, 13, 7, 0, 0));
    // t1 = h + Sigma1 + Ch
    prog.push(enc(Op::Addw, 14, 8, 10, 0, 0));
    prog.push(enc(Op::Addw, 14, 14, 13, 0, 0));
    // rotate state
    prog.push(enc(Op::Addi, 8, 7, 0, 0, 0));
    prog.push(enc(Op::Addi, 7, 6, 0, 0, 0));
    prog.push(enc(Op::Addi, 6, 5, 0, 0, 0));
    prog.push(enc(Op::Addw, 5, 3, 14, 0, 0));
    prog.push(enc(Op::Addi, 4, 4, 0, -1, 0));
    let back = -((prog.len() - loop_pc) as i64) * 4;
    prog.push(enc(Op::Bne, 0, 4, 0, back, 0));
    prog.push(enc(Op::Ecall, 0, 0, 0, 0, 0));

    let cfg = default_config(ram_addr_bits, target_cycles);
    let rom = preprocess_rv64i(&ProgramImage::new(cfg.rom_base, prog), &cfg, ram_addr_bits).unwrap();
    Workload {
        name: "sha256-mix",
        rom,
        initial_ram_bytes: Vec::new(),
    }
}

/// 5. `erc20_mixed_block`: realistic mixed RV64I ERC-20 ledger transfer + sub-word receipt +
/// hash update workload (Paper Table 1 & Table 2 centerpiece!).
/// Combines: random-access RAM account balances, balance underflow branch checks (`bltu`),
/// `ld`/`sd` balance updates, sub-word `sb`/`sh`/`sw`/`lbu` receipt logging, bit shifts,
/// and state-root XOR-rotate mixing!
pub fn workload_erc20_mixed_block(target_cycles: usize, ram_addr_bits: usize) -> Workload {
    // 256 accounts at RAM[0..256] (2 KiB) + 256 receipt slots at RAM[256..512]
    // Each transfer iteration executes ~28 instructions!
    let iters = ((target_cycles.saturating_sub(128)) / 28).max(1) as u32;

    let mut prog = Vec::new();
    prog.push(enc(Op::Lui, 10, 0, 0, 0x1000_0000, 0)); // accounts base
    push_load_imm32(&mut prog, 11, 256 * 8);
    prog.push(enc(Op::Add, 11, 10, 11, 0, 0)); // receipts base
    push_load_imm32(&mut prog, 12, 0x1234_5678); // PRNG / tx seed
    push_load_imm32(&mut prog, 13, 0xdead_beef); // running state hash
    push_load_imm32(&mut prog, 4, iters);

    let loop_pc = prog.len();
    // Advance PRNG x12 via xorshift64-style mix
    prog.push(enc(Op::Slli, 14, 12, 0, 0, 13));
    prog.push(enc(Op::Xor, 12, 12, 14, 0, 0));
    prog.push(enc(Op::Srli, 14, 12, 0, 0, 7));
    prog.push(enc(Op::Xor, 12, 12, 14, 0, 0));
    prog.push(enc(Op::Slli, 14, 12, 0, 0, 17));
    prog.push(enc(Op::Xor, 12, 12, 14, 0, 0));
    // sender_off = (seed & 0xff) << 3; receiver_off = ((seed >> 8) & 0xff) << 3; amount = (seed >> 16) & 0x3f
    prog.push(enc(Op::Andi, 15, 12, 0, 0xff, 0));
    prog.push(enc(Op::Slli, 15, 15, 0, 0, 3));
    prog.push(enc(Op::Srli, 16, 12, 0, 0, 8));
    prog.push(enc(Op::Andi, 16, 16, 0, 0xff, 0));
    prog.push(enc(Op::Slli, 16, 16, 0, 0, 3));
    prog.push(enc(Op::Srli, 17, 12, 0, 0, 16));
    prog.push(enc(Op::Andi, 17, 17, 0, 0x3f, 0));
    // Load sender & receiver balances
    prog.push(enc(Op::Add, 18, 10, 15, 0, 0));
    prog.push(enc(Op::Ld, 20, 18, 0, 0, 0)); // sender bal
    prog.push(enc(Op::Add, 19, 10, 16, 0, 0));
    prog.push(enc(Op::Ld, 21, 19, 0, 0, 0)); // receiver bal
    // Check balance >= amount (skip transfer if insufficient)
    prog.push(enc(Op::Bltu, 0, 20, 17, 20, 0)); // skip 4 instrs if bal < amt
    prog.push(enc(Op::Sub, 20, 20, 17, 0, 0));
    prog.push(enc(Op::Sd, 0, 18, 20, 0, 0));
    prog.push(enc(Op::Add, 21, 21, 17, 0, 0));
    prog.push(enc(Op::Sd, 0, 19, 21, 0, 0));
    // Write sub-word receipt (`sw` + `sb`) & fold into state hash!
    prog.push(enc(Op::Add, 22, 11, 15, 0, 0));
    prog.push(enc(Op::Sw, 0, 22, 17, 0, 0));
    prog.push(enc(Op::Sb, 0, 22, 12, 5, 0));
    prog.push(enc(Op::Xor, 13, 13, 20, 0, 0));
    prog.push(enc(Op::Addi, 4, 4, 0, -1, 0));
    let back = -((prog.len() - loop_pc) as i64) * 4;
    prog.push(enc(Op::Bne, 0, 4, 0, back, 0));
    prog.push(enc(Op::Ecall, 0, 0, 0, 0, 0));

    // Seed all 256 accounts with initial balances of 1_000_000_000
    let mut init_bytes = vec![0u8; 256 * 8];
    for i in 0..256usize {
        let bal = 1_000_000_000u64 + (i as u64) * 1000;
        init_bytes[i * 8..(i + 1) * 8].copy_from_slice(&bal.to_le_bytes());
    }

    let cfg = default_config(ram_addr_bits, target_cycles);
    let rom = preprocess_rv64i(&ProgramImage::new(cfg.rom_base, prog), &cfg, ram_addr_bits).unwrap();
    Workload {
        name: "erc20-mixed-block",
        rom,
        initial_ram_bytes: init_bytes,
    }
}
