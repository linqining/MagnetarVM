//! Phase 9 Recursion, `SYS_GF128_DOT16` Speedup & ZK Wrapping Benchmark.
//!
//! Measures:
//! 1. `SYS_GF128_DOT16` vs scalar `SYS_GF128_MUL` cycle & proving speedup inside MagnetarVM.
//! 2. Real bare-metal `magnetar-recursion-guest` ELF execution profile (`wrap_leaf`,
//!    `step_ivc`, `merge_two` cycle counts, precompile syscall counts, and top ELF hotspots).
//! 3. End-to-end `wrap_leaf` (non-ZK) vs `wrap_leaf_zk` (120-bit ZK root wrapper) and
//!    self-referential `step_ivc` proving/verification latency, proof size, and peak RSS.
//!
//! Usage:
//!   RUSTFLAGS="-C target-cpu=native" cargo run --release -p magnetar-fast --example bench_recursion --offline -- [--mode dot16|profile|wrap|all] [--ivc-leaves N]

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

use magnetar_fast::continuation::{
    derive_mem_cont_challenges_tree, fold_continuation_cm_tree, leaf_continuation_cm,
    prove_segmented_with_hints, prove_segmented_with_hints_tree, prove_segmented_with_hints_zk,
    prove_segmented_with_hints_zk_tree, verify_segmented, verify_segmented_tree,
    verify_segmented_zk, verify_segmented_zk_tree,
};
use magnetar_fast::elf::{load_elf64_riscv, ElfSymbol};
use magnetar_fast::guest_wire::{
    encode_merge_two_hint, encode_merge_two_zk_hint, encode_step_ivc_hint, encode_step_ivc_zk_hint,
    encode_wrap_leaf_committed_rom_hint, encode_wrap_leaf_hint,
    encode_wrap_leaf_zk_committed_rom_hint, encode_wrap_leaf_zk_hint,
};
use magnetar_fast::magnetar::{
    prove_magnetar, rom_digest, verify_magnetar, CommittedRom,
};
use magnetar_fast::mosaic::warm_up_ring_switch;
use magnetar_fast::precompile::PrecompileConfig;
use magnetar_fast::rng::ZkRng;
use magnetar_fast::rv64i::{
    build_dual_cpu_r1cs, execute_to_halt_auto_pad, preprocess_rv64i,
    preprocess_rv64i_with_precompiles, CompactTrace, DualCpuR1cs, HintTape, PreprocessedRom,
    REG_PUB_IO_0,
};
use magnetar_fast::sparse_ram::SparseInitialRam;
use magnetar_fast::tree_recursion::{
    prove_committed_magnetar, prove_committed_magnetar_with_rom_commitment,
    prove_committed_magnetar_zk, prove_committed_magnetar_zk_with_rom_commitment,
    verify_committed_magnetar, verify_committed_magnetar_zk, CommittedProof, CommittedZkProof,
    ContinuationRecursiveProver, RecursiveProver,
};
use magnetar_spec::syscall::{
    SYS_COMMIT, SYS_EXIT, SYS_GF128_DOT16, SYS_GF128_MUL, SYS_HINT, SYS_MUL32_8, SYS_NTT_BFLY8,
};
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

fn peak_rss_gib() -> f64 {
    magnetar_fast::peak_rss_bytes() as f64 / (1024.0 * 1024.0 * 1024.0)
}

fn recursion_elf_bytes() -> Vec<u8> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let elf_path = manifest_dir.join(
        "../magnetar-recursion-guest/target/riscv64i-unknown-none-elf/release/magnetar-recursion-guest",
    );
    std::fs::read(&elf_path).unwrap_or_else(|e| {
        panic!(
            "Failed to read recursive verifier ELF at {}: {e}\nRun `bash crates/magnetar-recursion-guest/build-elf.sh` first.",
            elf_path.display()
        )
    })
}

fn recursion_zk_elf_bytes() -> Vec<u8> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let elf_path = manifest_dir.join(
        "../magnetar-recursion-guest/target/riscv64i-unknown-none-elf/release/magnetar-recursion-zk-guest",
    );
    std::fs::read(&elf_path).unwrap_or_else(|e| {
        panic!(
            "Failed to read ZK recursive verifier ELF at {}: {e}\nRun `bash crates/magnetar-recursion-guest/build-elf.sh` first.",
            elf_path.display()
        )
    })
}

fn cont_elf_bytes(name: &str) -> Vec<u8> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let elf_path = manifest_dir
        .join("../magnetar-recursion-guest/target/riscv64i-unknown-none-elf/release")
        .join(name);
    std::fs::read(&elf_path).unwrap_or_else(|e| {
        panic!(
            "Failed to read continuation verifier ELF at {}: {e}\nRun `bash crates/magnetar-recursion-guest/build-elf.sh` first.",
            elf_path.display()
        )
    })
}

fn prove_base_zk_leaf(
    rom: &PreprocessedRom,
    init_ram: &SparseInitialRam,
    r1cs: &DualCpuR1cs,
    hint_word: u64,
    rng: &mut ZkRng,
) -> (CommittedZkProof, f64, f64) {
    let mut hint = HintTape::new(vec![hint_word]);
    let seg_exec = execute_to_halt_auto_pad(rom, init_ram, &mut hint, 256).unwrap();
    assert_eq!(seg_exec.end_regs[REG_PUB_IO_0 as usize], hint_word);
    let t_p = Instant::now();
    let (committed, _) = prove_committed_magnetar_zk(rom, seg_exec, Some(r1cs), rng).unwrap();
    let p_ms = t_p.elapsed().as_secs_f64() * 1e3;
    let t_v = Instant::now();
    verify_committed_magnetar_zk(rom, init_ram, &committed, Some(r1cs)).unwrap();
    let v_ms = t_v.elapsed().as_secs_f64() * 1e3;
    (committed, p_ms, v_ms)
}

fn build_hint_commit_app() -> (PreprocessedRom, SparseInitialRam, DualCpuR1cs) {
    let rom_base = 0x1000u64;
    let ram_base = 0x1000_0000u64;
    let prog = vec![
        enc(Op::Lui, 10, 0, 0, ram_base as i64, 0),
        enc(Op::Addi, 17, 0, 0, SYS_HINT as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
        enc(Op::Lui, 11, 0, 0, ram_base as i64, 0),
        enc(Op::Sd, 0, 11, 10, 0, 0),
        enc(Op::Addi, 12, 10, 0, 1, 0),
        enc(Op::Sd, 0, 11, 12, 8, 0),
        enc(Op::Addi, 10, 11, 0, 0, 0),
        enc(Op::Addi, 17, 0, 0, SYS_COMMIT as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
        enc(Op::Addi, 17, 0, 0, SYS_EXIT as i64, 0),
        enc(Op::Addi, 10, 0, 0, 0, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
    ];
    let cfg = MachineConfig {
        entry: rom_base,
        rom_base,
        ram_base,
        ram_size: 1 << 19,
        stack_top: ram_base + (1 << 19),
        max_cycles: 256,
    };
    let p_cfg = PrecompileConfig {
        hint: true,
        ..PrecompileConfig::default()
    };
    let rom = preprocess_rv64i_with_precompiles(&ProgramImage::new(rom_base, prog), &cfg, 16, p_cfg)
        .unwrap();
    let init_ram = SparseInitialRam::new();
    let r1cs = build_dual_cpu_r1cs(rom_base, ram_base);
    (rom, init_ram, r1cs)
}

fn prove_base_leaf(
    rom: &PreprocessedRom,
    init_ram: &SparseInitialRam,
    r1cs: &DualCpuR1cs,
    hint_word: u64,
) -> (CommittedProof, f64, f64) {
    let mut hint = HintTape::new(vec![hint_word]);
    let seg_exec = execute_to_halt_auto_pad(rom, init_ram, &mut hint, 256).unwrap();
    assert_eq!(seg_exec.end_regs[REG_PUB_IO_0 as usize], hint_word);
    let t_p = Instant::now();
    let (committed, _) = prove_committed_magnetar(rom, seg_exec, Some(r1cs)).unwrap();
    let p_ms = t_p.elapsed().as_secs_f64() * 1e3;
    let t_v = Instant::now();
    verify_committed_magnetar(rom, init_ram, &committed, Some(r1cs)).unwrap();
    let v_ms = t_v.elapsed().as_secs_f64() * 1e3;
    (committed, p_ms, v_ms)
}

/// Part 1: Benchmark `SYS_GF128_DOT16` vs scalar `SYS_GF128_MUL` loop over `iters`
/// 16-element GF(2^128) dot products (`iters * 16` multiplications).
fn bench_gf128_dot16_speedup(iters: usize) {
    println!(
        "\n=== Part 1: SYS_GF128_DOT16 vs Scalar SYS_GF128_MUL ({iters} x 16-elem dot products = {} GF128 muls) ===",
        iters * 16
    );
    let rom_base = 0x1000u64;
    let ram_base = 0x1000_0000u64;

    // RAM layout:
    //   [0..16)     : acc (16B = 2 u64)
    //   [16..32)    : tmp (16B = 2 u64)
    //   [32..288)   : vec A (16 * 16B = 256B)
    //   [288..544)  : vec B (16 * 16B = 256B)
    let mut init_pairs = Vec::new();
    for k in 0..16u32 {
        init_pairs.push((4 + 2 * k, 0x1111_0000_0000_0001u64 + k as u64));
        init_pairs.push((4 + 2 * k + 1, 0x2222_0000_0000_0003u64 + k as u64));
        init_pairs.push((36 + 2 * k, 0x3333_0000_0000_0005u64 + k as u64));
        init_pairs.push((36 + 2 * k + 1, 0x4444_0000_0000_0007u64 + k as u64));
    }
    let init = SparseInitialRam::from_pairs(init_pairs);
    let cfg = MachineConfig {
        entry: rom_base,
        rom_base,
        ram_base,
        ram_size: 1 << 19,
        stack_top: ram_base + (1 << 19),
        max_cycles: 1 << 20,
    };

    // Variant A: Scalar SYS_GF128_MUL loop
    // For outer in 0..iters:
    //   for inner in 0..16:
    //     tmp = A[inner]; SYS_GF128_MUL(&tmp, &B[inner]); acc ^= tmp
    let scalar_prog = vec![
        enc(Op::Lui, 5, 0, 0, ram_base as i64, 0), // 0: x5 = ram_base (acc)
        enc(Op::Addi, 6, 0, 0, iters as i64, 0),   // 1: x6 = outer counter
        // outer_loop (idx 2):
        enc(Op::Addi, 7, 0, 0, 16, 0),             // 2: x7 = inner counter
        enc(Op::Addi, 8, 5, 0, 32, 0),             // 3: x8 = &A[0]
        enc(Op::Addi, 9, 5, 0, 288, 0),            // 4: x9 = &B[0]
        // inner_loop (idx 5):
        enc(Op::Ld, 12, 8, 0, 0, 0),               // 5: x12 = A[i].lo
        enc(Op::Ld, 13, 8, 0, 8, 0),               // 6: x13 = A[i].hi
        enc(Op::Sd, 0, 5, 12, 16, 0),              // 7: tmp.lo = A[i].lo
        enc(Op::Sd, 0, 5, 13, 24, 0),              // 8: tmp.hi = A[i].hi
        enc(Op::Addi, 10, 5, 0, 16, 0),            // 9: a0 = &tmp
        enc(Op::Add, 11, 9, 0, 0, 0),              // 10: a1 = &B[i]
        enc(Op::Addi, 17, 0, 0, SYS_GF128_MUL as i64, 0), // 11
        enc(Op::Ecall, 0, 0, 0, 0, 0),             // 12: tmp *= B[i]
        enc(Op::Ld, 12, 5, 0, 16, 0),              // 13: x12 = tmp.lo
        enc(Op::Ld, 13, 5, 0, 24, 0),              // 14: x13 = tmp.hi
        enc(Op::Ld, 14, 5, 0, 0, 0),               // 15: x14 = acc.lo
        enc(Op::Ld, 15, 5, 0, 8, 0),               // 16: x15 = acc.hi
        enc(Op::Xor, 14, 14, 12, 0, 0),            // 17
        enc(Op::Xor, 15, 15, 13, 0, 0),            // 18
        enc(Op::Sd, 0, 5, 14, 0, 0),               // 19
        enc(Op::Sd, 0, 5, 15, 8, 0),               // 20
        enc(Op::Addi, 8, 8, 0, 16, 0),             // 21: ptr_a += 16
        enc(Op::Addi, 9, 9, 0, 16, 0),             // 22: ptr_b += 16
        enc(Op::Addi, 7, 7, 0, -1, 0),             // 23: inner--
        enc(Op::Bne, 0, 7, 0, -76, 0),             // 24: branch back to idx 5 (-19*4 = -76)
        enc(Op::Addi, 6, 6, 0, -1, 0),             // 25: outer--
        enc(Op::Bne, 0, 6, 0, -96, 0),             // 26: branch back to idx 2 (-24*4 = -96)
        enc(Op::Addi, 17, 0, 0, SYS_EXIT as i64, 0), // 27
        enc(Op::Ecall, 0, 0, 0, 0, 0),             // 28
    ];

    // Variant B: Batched SYS_GF128_DOT16 loop
    let dot16_prog = vec![
        enc(Op::Lui, 5, 0, 0, ram_base as i64, 0), // 0: x5 = ram_base
        enc(Op::Addi, 6, 0, 0, iters as i64, 0),   // 1: x6 = outer counter
        // outer_loop (idx 2):
        enc(Op::Add, 10, 5, 0, 0, 0),              // 2: a0 = &acc
        enc(Op::Addi, 11, 5, 0, 32, 0),            // 3: a1 = &A[0]
        enc(Op::Addi, 12, 5, 0, 288, 0),           // 4: a2 = &B[0]
        enc(Op::Addi, 17, 0, 0, SYS_GF128_DOT16 as i64, 0), // 5
        enc(Op::Ecall, 0, 0, 0, 0, 0),             // 6
        enc(Op::Addi, 6, 6, 0, -1, 0),             // 7: outer--
        enc(Op::Bne, 0, 6, 0, -24, 0),             // 8: branch back to idx 2 (-6*4 = -24)
        enc(Op::Addi, 17, 0, 0, SYS_EXIT as i64, 0), // 9
        enc(Op::Ecall, 0, 0, 0, 0, 0),             // 10
    ];

    let rom_scalar = preprocess_rv64i(&ProgramImage::new(rom_base, scalar_prog), &cfg, 16).unwrap();
    let rom_dot16 = preprocess_rv64i(&ProgramImage::new(rom_base, dot16_prog), &cfg, 16).unwrap();
    let r1cs = build_dual_cpu_r1cs(rom_base, ram_base);

    let mut empty_hint1 = HintTape::new(Vec::new());
    let seg_scalar =
        execute_to_halt_auto_pad(&rom_scalar, &init, &mut empty_hint1, 1 << 20).unwrap();
    let cyc_scalar = seg_scalar.trace.executed_cycles;
    let log_scalar = seg_scalar.trace.log_cycles;
    let calls_scalar = seg_scalar.trace.gf128_events.len();
    let (proof_scalar, tm_scalar) =
        prove_magnetar(&rom_scalar, seg_scalar.trace, Some(&r1cs)).unwrap();
    verify_magnetar(&rom_scalar, &init, &proof_scalar, Some(&r1cs)).unwrap();

    let mut empty_hint2 = HintTape::new(Vec::new());
    let seg_dot16 =
        execute_to_halt_auto_pad(&rom_dot16, &init, &mut empty_hint2, 1 << 20).unwrap();
    let cyc_dot16 = seg_dot16.trace.executed_cycles;
    let log_dot16 = seg_dot16.trace.log_cycles;
    let calls_dot16 = seg_dot16.trace.gf128_dot_events.len();
    let (proof_dot16, tm_dot16) =
        prove_magnetar(&rom_dot16, seg_dot16.trace, Some(&r1cs)).unwrap();
    verify_magnetar(&rom_dot16, &init, &proof_dot16, Some(&r1cs)).unwrap();

    println!(
        "  Scalar SYS_GF128_MUL  : exec {:>7} cyc (2^{:<2}), {:>4} calls | prove {:>7.1} ms | proof {:>6.1} KiB",
        cyc_scalar,
        log_scalar,
        calls_scalar,
        tm_scalar.total_ms,
        proof_scalar.serialized_size() as f64 / 1024.0
    );
    println!(
        "  Batch  SYS_GF128_DOT16: exec {:>7} cyc (2^{:<2}), {:>4} calls | prove {:>7.1} ms | proof {:>6.1} KiB",
        cyc_dot16,
        log_dot16,
        calls_dot16,
        tm_dot16.total_ms,
        proof_dot16.serialized_size() as f64 / 1024.0
    );
    println!(
        "  => Speedup: {:.2}x fewer cycles | {:.2}x faster proving",
        cyc_scalar as f64 / cyc_dot16 as f64,
        tm_scalar.total_ms / tm_dot16.total_ms,
    );
}

fn summarize_trace_hotspots(
    label: &str,
    rom: &PreprocessedRom,
    symbols: &[ElfSymbol],
    trace: &CompactTrace,
) {
    let pc_hi = rom.rom_base & !0xff_ffffu64;
    let mut fn_cycles: HashMap<&str, usize> = HashMap::new();
    let mut sorted_syms: Vec<&ElfSymbol> = symbols.iter().collect();
    sorted_syms.sort_by_key(|s| s.start_pc);

    for &mpc in &trace.mpc[..trace.executed_cycles] {
        let e = &rom.entries[mpc as usize];
        let pc = pc_hi | ((e.arch_pc_half as u64) << 1);
        let name = match sorted_syms.binary_search_by(|s| {
            if pc < s.start_pc {
                std::cmp::Ordering::Greater
            } else if pc >= s.end_pc {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Equal
            }
        }) {
            Ok(idx) => sorted_syms[idx].name.as_str(),
            Err(_) => "<unattributed>",
        };
        *fn_cycles.entry(name).or_insert(0) += 1;
    }

    let mut top: Vec<(&str, usize)> = fn_cycles.into_iter().collect();
    top.sort_by(|a, b| b.1.cmp(&a.1));

    println!(
        "  [{label}] executed={:>10} cyc (pad 2^{:<2}, util {:.1}%) | syscalls: sha256={} gf128_mul={} gf128_dot16={} gf128_mul16={} muldiv={}",
        trace.executed_cycles,
        trace.log_cycles,
        100.0 * trace.executed_cycles as f64 / (1usize << trace.log_cycles) as f64,
        trace.sha256_events.len(),
        trace.gf128_events.len(),
        trace.gf128_dot_events.len(),
        trace.gf128_mul16_events.len(),
        trace.muldiv_events.len(),
    );
    println!("    top ELF symbol hotspots:");
    for (name, cyc) in top.into_iter().take(15) {
        let pct = 100.0 * cyc as f64 / trace.executed_cycles as f64;
        let short = if name.len() > 72 { &name[..72] } else { name };
        println!("      {:>9} cyc ({:>5.1}%)  {}", cyc, pct, short);
    }
}

fn main() {
    warm_up_ring_switch();
    let args: Vec<String> = std::env::args().collect();
    let mut mode = "all".to_string();
    let mut ivc_leaves: usize = 2;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--mode" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    mode = v.clone();
                }
            }
            "--ivc-leaves" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    ivc_leaves = v.parse().expect("invalid --ivc-leaves");
                }
            }
            other => {
                mode = other.to_string();
            }
        }
        i += 1;
    }

    println!("=== MagnetarVM Phase 9 Recursion, Precompile & ZK Wrapping Benchmark ===");

    if mode == "rss-cont" {
        warm_up_ring_switch();
        let cont_prover = ContinuationRecursiveProver::from_elf_bytes(
            &cont_elf_bytes("magnetar-recursion-cont-lift-guest"),
            &cont_elf_bytes("magnetar-recursion-cont-join-guest"),
            1 << 26,
        )
        .unwrap();
        let ram_base = 0x1000_0000u64;
        let rom_base = 0x1000u64;
        let ram_addr_bits = 12usize;
        let build_loop = |iters: i64| {
            let prog = vec![
                enc(Op::Lui, 10, 0, 0, ram_base as i64, 0),
                enc(Op::Addi, 17, 0, 0, SYS_HINT as i64, 0),
                enc(Op::Ecall, 0, 0, 0, 0, 0),
                enc(Op::Addi, 5, 10, 0, 0, 0),
                enc(Op::Lui, 10, 0, 0, ram_base as i64, 0),
                enc(Op::Sd, 0, 10, 5, 64, 0),
                enc(Op::Addi, 8, 0, 0, iters, 0),
                enc(Op::Ld, 7, 10, 0, 64, 0),
                enc(Op::Addi, 7, 7, 0, 1, 0),
                enc(Op::Sd, 0, 10, 7, 64, 0),
                enc(Op::Addi, 8, 8, 0, -1, 0),
                enc(Op::Bne, 0, 8, 0, -16, 0),
                enc(Op::Ld, 7, 10, 0, 64, 0),
                enc(Op::Sd, 0, 10, 7, 0, 0),
                enc(Op::Addi, 17, 0, 0, SYS_COMMIT as i64, 0),
                enc(Op::Ecall, 0, 0, 0, 0, 0),
                enc(Op::Addi, 17, 0, 0, SYS_EXIT as i64, 0),
                enc(Op::Ecall, 0, 0, 0, 0, 0),
            ];
            let cfg = MachineConfig {
                entry: rom_base,
                rom_base,
                ram_base,
                ram_size: 1 << (ram_addr_bits + 3),
                stack_top: ram_base + (1 << (ram_addr_bits + 3)),
                max_cycles: 4096,
            };
            preprocess_rv64i(&ProgramImage::new(rom_base, prog), &cfg, ram_addr_bits).unwrap()
        };
        let init_ram = SparseInitialRam::from_pairs(vec![(8, 0x1111_2222)]);

        // 1. S=1 FinalizeCont (2^25 cycles)
        let rom_s1 = build_loop(10);
        let mut h_s1 = HintTape::new(vec![42]);
        let (seg_s1, _) = prove_segmented_with_hints_tree(&rom_s1, &init_ram, &mut h_s1, 8, 8).unwrap();
        assert_eq!(seg_s1.segments.len(), 1);
        let t1 = Instant::now();
        let (stmt1, proof1) = cont_prover
            .compress_continuation_with_concurrency(&rom_s1, &init_ram, &seg_s1, 1, 1)
            .unwrap();
        let s1_s = t1.elapsed().as_secs_f64();
        let tv1 = Instant::now();
        cont_prover.verify_continuation_root(&stmt1, &proof1).unwrap();
        let v1_ms = tv1.elapsed().as_secs_f64() * 1e3;
        println!(
            "  [Milestone 3 RSS] S=1 FinalizeCont (2^{}): prove={:.2}s | verify={:.2}ms | root={:.1} KiB | peak RSS={:.2} GiB",
            proof1.proof.log_cycles,
            s1_s,
            v1_ms,
            bincode::serialized_size(&proof1).unwrap() as f64 / 1024.0,
            peak_rss_gib(),
        );

        // 2. S=2 Full MergeCont (2^26 cycles) + FinalizeCont (2^25 cycles)!
        let rom_s2 = build_loop(60);
        let mut h_s2 = HintTape::new(vec![42]);
        let (seg_s2, _) = prove_segmented_with_hints_tree(&rom_s2, &init_ram, &mut h_s2, 8, 8).unwrap();
        assert_eq!(seg_s2.segments.len(), 2);
        let t2 = Instant::now();
        let (stmt2, proof2) = cont_prover
            .compress_continuation_with_concurrency(&rom_s2, &init_ram, &seg_s2, 1, 1)
            .unwrap();
        let s2_s = t2.elapsed().as_secs_f64();
        let tv2 = Instant::now();
        cont_prover.verify_continuation_root(&stmt2, &proof2).unwrap();
        let v2_ms = tv2.elapsed().as_secs_f64() * 1e3;
        println!(
            "  [Milestone 3 RSS] S=2 Full MergeCont(2^26)+FinalizeCont(2^{}): prove={:.2}s | verify={:.2}ms | root={:.1} KiB | peak RSS={:.2} GiB",
            proof2.proof.log_cycles,
            s2_s,
            v2_ms,
            bincode::serialized_size(&proof2).unwrap() as f64 / 1024.0,
            peak_rss_gib(),
        );
        return;
    }

    if mode == "baseline-p0p1" {
        println!("\n=== [Baseline P0-1] Large-ROM App Leaf via Inline ROM ===");
        let elf_bytes = recursion_elf_bytes();
        let prover = RecursiveProver::from_elf_bytes(&elf_bytes, 1 << 26).unwrap();
        let zk_elf_bytes = recursion_zk_elf_bytes();
        let zk_prover = RecursiveProver::from_elf_bytes(&zk_elf_bytes, 1 << 27).unwrap();

        for target_rom_entries in [1024usize, 4096, 8192] {
            let rom_base = 0x1000u64;
            let ram_base = 0x1000_0000u64;
            let mut prog = vec![
                enc(Op::Lui, 10, 0, 0, ram_base as i64, 0),
                enc(Op::Addi, 17, 0, 0, SYS_HINT as i64, 0),
                enc(Op::Ecall, 0, 0, 0, 0, 0),
                enc(Op::Lui, 11, 0, 0, ram_base as i64, 0),
                enc(Op::Sd, 0, 11, 10, 0, 0),
                enc(Op::Addi, 10, 11, 0, 0, 0),
                enc(Op::Addi, 17, 0, 0, SYS_COMMIT as i64, 0),
                enc(Op::Ecall, 0, 0, 0, 0, 0),
                enc(Op::Addi, 17, 0, 0, SYS_EXIT as i64, 0),
                enc(Op::Addi, 10, 0, 0, 0, 0),
                enc(Op::Ecall, 0, 0, 0, 0, 0),
            ];
            // Pad unreachable code to reach `target_rom_entries` (realistic large app binary).
            while prog.len() < target_rom_entries - 128 {
                prog.push(enc(Op::Addi, 0, 0, 0, 0, 0));
            }
            let cfg = MachineConfig {
                entry: rom_base,
                rom_base,
                ram_base,
                ram_size: 1 << 19,
                stack_top: ram_base + (1 << 19),
                max_cycles: 256,
            };
            let p_cfg = PrecompileConfig {
                hint: true,
                ..PrecompileConfig::default()
            };
            let large_rom =
                preprocess_rv64i_with_precompiles(&ProgramImage::new(rom_base, prog), &cfg, 16, p_cfg)
                    .unwrap();
            let init_ram = SparseInitialRam::new();
            let r1cs = build_dual_cpu_r1cs(rom_base, ram_base);
            let (leaf_plain, _, _) = prove_base_leaf(&large_rom, &init_ram, &r1cs, 0x1234_5678);
            let mut h = encode_wrap_leaf_hint(
                &prover.verifier_rom_digest,
                &prover.verifier_init_ram_digest,
                &large_rom,
                &init_ram,
                &leaf_plain,
            );
            let hw = h.remaining_words();
            let t0 = Instant::now();
            let ex = execute_to_halt_auto_pad(
                &prover.verifier_rom,
                &prover.verifier_init_ram,
                &mut h,
                1 << 26,
            );
            match ex {
                Ok(seg) => println!(
                    "  Inline Non-ZK  (rom=2^{:<2}, {:>5} entries): hint_words={:>7} | exec={:>9} cyc (pad 2^{:<2}) | wall={:.1}ms",
                    large_rom.rom_addr_bits,
                    large_rom.entries.len(),
                    hw,
                    seg.trace.executed_cycles,
                    seg.trace.log_cycles,
                    t0.elapsed().as_secs_f64() * 1e3,
                ),
                Err(e) => println!(
                    "  Inline Non-ZK  (rom=2^{:<2}, {:>5} entries): hint_words={:>7} | FAILED: {e:?}",
                    large_rom.rom_addr_bits,
                    large_rom.entries.len(),
                    hw,
                ),
            }

            let mut rng = ZkRng::from_seed([0x33u8; 32]);
            let (leaf_zk, _, _) = prove_base_zk_leaf(&large_rom, &init_ram, &r1cs, 0x1234_5678, &mut rng);
            let mut zh = encode_wrap_leaf_zk_hint(
                &zk_prover.verifier_rom_digest,
                &zk_prover.verifier_init_ram_digest,
                &large_rom,
                &init_ram,
                &leaf_zk,
            );
            let zhw = zh.remaining_words();
            let t1 = Instant::now();
            let zex = execute_to_halt_auto_pad(
                &zk_prover.verifier_rom,
                &zk_prover.verifier_init_ram,
                &mut zh,
                1 << 27,
            );
            match zex {
                Ok(seg) => println!(
                    "  Inline 120b ZK (rom=2^{:<2}, {:>5} entries): hint_words={:>7} | exec={:>9} cyc (pad 2^{:<2}) | wall={:.1}ms",
                    large_rom.rom_addr_bits,
                    large_rom.entries.len(),
                    zhw,
                    seg.trace.executed_cycles,
                    seg.trace.log_cycles,
                    t1.elapsed().as_secs_f64() * 1e3,
                ),
                Err(e) => println!(
                    "  Inline 120b ZK (rom=2^{:<2}, {:>5} entries): hint_words={:>7} | FAILED: {e:?}",
                    large_rom.rom_addr_bits,
                    large_rom.entries.len(),
                    zhw,
                ),
            }
        }

        println!("\n=== [Baseline P1] Multi-Segment Continuation Linear O(S) Scaling ===");
        let ram_base = 0x1000_0000u64;
        let rom_base = 0x1000u64;
        let ram_addr_bits = 12usize;
        for iters in [80i64, 180, 380] {
            let prog = vec![
                enc(Op::Lui, 10, 0, 0, ram_base as i64, 0),
                enc(Op::Addi, 17, 0, 0, SYS_HINT as i64, 0),
                enc(Op::Ecall, 0, 0, 0, 0, 0),
                enc(Op::Addi, 5, 10, 0, 0, 0),
                enc(Op::Lui, 10, 0, 0, ram_base as i64, 0),
                enc(Op::Sd, 0, 10, 5, 64, 0),
                enc(Op::Addi, 8, 0, 0, iters, 0),
                // loop_head (idx 7): 5 cycles/iter
                enc(Op::Ld, 7, 10, 0, 64, 0),
                enc(Op::Addi, 7, 7, 0, 1, 0),
                enc(Op::Sd, 0, 10, 7, 64, 0),
                enc(Op::Addi, 8, 8, 0, -1, 0),
                enc(Op::Bne, 0, 8, 0, -16, 0),
                enc(Op::Ld, 7, 10, 0, 64, 0),
                enc(Op::Sd, 0, 10, 7, 0, 0),
                enc(Op::Addi, 17, 0, 0, SYS_COMMIT as i64, 0),
                enc(Op::Ecall, 0, 0, 0, 0, 0),
                enc(Op::Addi, 17, 0, 0, SYS_EXIT as i64, 0),
                enc(Op::Ecall, 0, 0, 0, 0, 0),
            ];
            let cfg = MachineConfig {
                entry: rom_base,
                rom_base,
                ram_base,
                ram_size: 1 << (ram_addr_bits + 3),
                stack_top: ram_base + (1 << (ram_addr_bits + 3)),
                max_cycles: 4096,
            };
            let rom = preprocess_rv64i(&ProgramImage::new(rom_base, prog), &cfg, ram_addr_bits).unwrap();
            let init_ram = SparseInitialRam::from_pairs(vec![(8, 0x1111_2222)]);

            let mut hint = HintTape::new(vec![42]);
            let t_p = Instant::now();
            let (seg_proof, _) =
                prove_segmented_with_hints(&rom, &init_ram, &mut hint, 8, 32).unwrap();
            let p_ms = t_p.elapsed().as_secs_f64() * 1e3;
            let t_v = Instant::now();
            verify_segmented(&rom, &init_ram, &seg_proof).unwrap();
            let v_ms = t_v.elapsed().as_secs_f64() * 1e3;
            let sz_kib = bincode::serialized_size(&seg_proof).unwrap() as f64 / 1024.0;
            println!(
                "  SegmentedProof   [NONE] S={:<2} (win 2^8): prove={:>6.1} ms | verify={:>5.2} ms | size={:>7.1} KiB",
                seg_proof.segments.len(),
                p_ms,
                v_ms,
                sz_kib,
            );

            let mut hint_zk = HintTape::new(vec![42]);
            let mut rng = ZkRng::from_seed([0x77u8; 32]);
            let t_pz = Instant::now();
            let (seg_zk, _) =
                prove_segmented_with_hints_zk(&rom, &init_ram, &mut hint_zk, 8, 32, &mut rng).unwrap();
            let pz_ms = t_pz.elapsed().as_secs_f64() * 1e3;
            let t_vz = Instant::now();
            verify_segmented_zk(&rom, &init_ram, &seg_zk).unwrap();
            let vz_ms = t_vz.elapsed().as_secs_f64() * 1e3;
            let szz_kib = bincode::serialized_size(&seg_zk).unwrap() as f64 / 1024.0;
            println!(
                "  SegmentedZkProof [ZK  ] S={:<2} (win 2^8): prove={:>6.1} ms | verify={:>5.2} ms | size={:>7.1} KiB",
                seg_zk.segments.len(),
                pz_ms,
                vz_ms,
                szz_kib,
            );
        }
        return;
    }

    if mode == "after-p0p1" {
        println!("\n=== [After P0-1] Large-ROM App Leaf via O(1) CommittedRomHeader ===");
        let elf_bytes = recursion_elf_bytes();
        let prover = RecursiveProver::from_elf_bytes(&elf_bytes, 1 << 26).unwrap();
        let zk_elf_bytes = recursion_zk_elf_bytes();
        let zk_prover = RecursiveProver::from_elf_bytes(&zk_elf_bytes, 1 << 27).unwrap();

        for target_rom_entries in [1024usize, 4096, 8192, 16384] {
            let rom_base = 0x1000u64;
            let ram_base = 0x1000_0000u64;
            let mut prog = vec![
                enc(Op::Lui, 10, 0, 0, ram_base as i64, 0),
                enc(Op::Addi, 17, 0, 0, SYS_HINT as i64, 0),
                enc(Op::Ecall, 0, 0, 0, 0, 0),
                enc(Op::Lui, 11, 0, 0, ram_base as i64, 0),
                enc(Op::Sd, 0, 11, 10, 0, 0),
                enc(Op::Addi, 10, 11, 0, 0, 0),
                enc(Op::Addi, 17, 0, 0, SYS_COMMIT as i64, 0),
                enc(Op::Ecall, 0, 0, 0, 0, 0),
                enc(Op::Addi, 17, 0, 0, SYS_EXIT as i64, 0),
                enc(Op::Addi, 10, 0, 0, 0, 0),
                enc(Op::Ecall, 0, 0, 0, 0, 0),
            ];
            while prog.len() < target_rom_entries - 128 {
                prog.push(enc(Op::Addi, 0, 0, 0, 0, 0));
            }
            let cfg = MachineConfig {
                entry: rom_base,
                rom_base,
                ram_base,
                ram_size: 1 << 19,
                stack_top: ram_base + (1 << 19),
                max_cycles: 256,
            };
            let p_cfg = PrecompileConfig {
                hint: true,
                ..PrecompileConfig::default()
            };
            let large_rom =
                preprocess_rv64i_with_precompiles(&ProgramImage::new(rom_base, prog), &cfg, 16, p_cfg)
                    .unwrap();
            let crom = CommittedRom::from_rom(&large_rom).unwrap();
            let init_ram = SparseInitialRam::new();
            let r1cs = build_dual_cpu_r1cs(rom_base, ram_base);

            let mut hint_p = HintTape::new(vec![0x1234_5678]);
            let seg_p = execute_to_halt_auto_pad(&large_rom, &init_ram, &mut hint_p, 256).unwrap();
            let (leaf_plain, _) = prove_committed_magnetar_with_rom_commitment(
                &large_rom,
                Some(&crom),
                seg_p,
                Some(&r1cs),
            )
            .unwrap();
            let mut h = encode_wrap_leaf_committed_rom_hint(
                &prover.verifier_rom_digest,
                &prover.verifier_init_ram_digest,
                &crom.header,
                &init_ram,
                &leaf_plain,
            );
            let hw = h.remaining_words();
            let t0 = Instant::now();
            let ex = execute_to_halt_auto_pad(
                &prover.verifier_rom,
                &prover.verifier_init_ram,
                &mut h,
                1 << 26,
            )
            .expect("CommittedRom Non-ZK wrap exec failed");
            println!(
                "  CommittedRom Non-ZK  (rom=2^{:<2}, {:>5} entries): hint_words={:>7} | exec={:>9} cyc (pad 2^{:<2}) | wall={:.1}ms",
                large_rom.rom_addr_bits,
                large_rom.entries.len(),
                hw,
                ex.trace.executed_cycles,
                ex.trace.log_cycles,
                t0.elapsed().as_secs_f64() * 1e3,
            );

            let mut hint_z = HintTape::new(vec![0x1234_5678]);
            let seg_z = execute_to_halt_auto_pad(&large_rom, &init_ram, &mut hint_z, 256).unwrap();
            let mut rng = ZkRng::from_seed([0x33u8; 32]);
            let (leaf_zk, _) = prove_committed_magnetar_zk_with_rom_commitment(
                &large_rom,
                Some(&crom),
                seg_z,
                Some(&r1cs),
                &mut rng,
            )
            .unwrap();
            let mut zh = encode_wrap_leaf_zk_committed_rom_hint(
                &zk_prover.verifier_rom_digest,
                &zk_prover.verifier_init_ram_digest,
                &crom.header,
                &init_ram,
                &leaf_zk,
            );
            let zhw = zh.remaining_words();
            let t1 = Instant::now();
            let zex = execute_to_halt_auto_pad(
                &zk_prover.verifier_rom,
                &zk_prover.verifier_init_ram,
                &mut zh,
                1 << 27,
            )
            .expect("CommittedRom 120b ZK wrap exec failed");
            println!(
                "  CommittedRom 120b ZK (rom=2^{:<2}, {:>5} entries): hint_words={:>7} | exec={:>9} cyc (pad 2^{:<2}) | wall={:.1}ms",
                large_rom.rom_addr_bits,
                large_rom.entries.len(),
                zhw,
                zex.trace.executed_cycles,
                zex.trace.log_cycles,
                t1.elapsed().as_secs_f64() * 1e3,
            );

            // Real end-to-end wrap prove on rom=2^13 (8,192 entries)
            if target_rom_entries == 8192 {
                let tp = Instant::now();
                let (st_p, pr_p, cyc_p) = prover
                    .wrap_leaf_committed_rom(&crom.header, &init_ram, &leaf_plain)
                    .unwrap();
                let p_s = tp.elapsed().as_secs_f64();
                let tv = Instant::now();
                prover.verify_recursive_root(&st_p, &pr_p).unwrap();
                let v_ms = tv.elapsed().as_secs_f64() * 1e3;
                println!(
                    "    -> E2E wrap_leaf_committed_rom [NONE] rom=2^13: {} cyc (2^{}) | prove={:.2}s | verify={:.2}ms | size={:.1} KiB",
                    cyc_p,
                    pr_p.proof.log_cycles,
                    p_s,
                    v_ms,
                    bincode::serialized_size(&pr_p).unwrap() as f64 / 1024.0,
                );

                let tpz = Instant::now();
                let (st_z, pr_z, cyc_z) = zk_prover
                    .wrap_leaf_zk_committed_rom(&crom.header, &init_ram, &leaf_zk, &mut rng)
                    .unwrap();
                let pz_s = tpz.elapsed().as_secs_f64();
                let tvz = Instant::now();
                zk_prover.verify_recursive_root_zk(&st_z, &pr_z).unwrap();
                let vz_ms = tvz.elapsed().as_secs_f64() * 1e3;
                println!(
                    "    -> E2E wrap_leaf_zk_committed_rom [ZK] rom=2^13: {} cyc (2^{}) | prove={:.2}s | verify={:.2}ms | size={:.1} KiB",
                    cyc_z,
                    pr_z.proof.log_cycles,
                    pz_s,
                    vz_ms,
                    bincode::serialized_size(&pr_z).unwrap() as f64 / 1024.0,
                );
            }
        }

        println!("\n=== [After P0-2] Bare-Metal Recursive Wrap of SYS_MUL32_8 + SYS_NTT_BFLY8 App ===");
        {
            let rom_base = 0x1000u64;
            let ram_base = 0x1000_0000u64;
            let mut init_pairs = Vec::new();
            for k in 0..4u32 {
                init_pairs.push((158 + k, (0x1234_0001u64 + k as u64) | ((0x5678_0002u64 + k as u64) << 32)));
                init_pairs.push((162 + k, (0x9abc_0003u64 + k as u64) | ((0x0def_0004u64 + k as u64) << 32)));
                init_pairs.push((174 + k, (1000u64 + k as u64) | ((2000u64 + k as u64) << 32)));
                init_pairs.push((178 + k, (3000u64 + k as u64) | ((4000u64 + k as u64) << 32)));
                init_pairs.push((182 + k, (5000u64 + k as u64) | ((6000u64 + k as u64) << 32)));
            }
            init_pairs.push((186, 0));
            let init_ram = SparseInitialRam::from_pairs(init_pairs);
            let prog = vec![
                enc(Op::Lui, 5, 0, 0, ram_base as i64, 0),
                enc(Op::Addi, 10, 5, 0, 1200, 0),
                enc(Op::Addi, 11, 5, 0, 1264, 0),
                enc(Op::Addi, 12, 5, 0, 1296, 0),
                enc(Op::Addi, 17, 0, 0, SYS_MUL32_8 as i64, 0),
                enc(Op::Ecall, 0, 0, 0, 0, 0),
                enc(Op::Addi, 10, 5, 0, 1328, 0),
                enc(Op::Addi, 11, 5, 0, 1392, 0),
                enc(Op::Addi, 12, 5, 0, 1424, 0),
                enc(Op::Addi, 13, 5, 0, 1456, 0),
                enc(Op::Addi, 17, 0, 0, SYS_NTT_BFLY8 as i64, 0),
                enc(Op::Ecall, 0, 0, 0, 0, 0),
                enc(Op::Addi, 10, 5, 0, 1200, 0),
                enc(Op::Addi, 17, 0, 0, SYS_COMMIT as i64, 0),
                enc(Op::Ecall, 0, 0, 0, 0, 0),
                enc(Op::Addi, 17, 0, 0, SYS_EXIT as i64, 0),
                enc(Op::Ecall, 0, 0, 0, 0, 0),
            ];
            let cfg = MachineConfig {
                entry: rom_base,
                rom_base,
                ram_base,
                ram_size: 1 << 19,
                stack_top: ram_base + (1 << 19),
                max_cycles: 512,
            };
            let rom = preprocess_rv64i(&ProgramImage::new(rom_base, prog), &cfg, 16).unwrap();
            let r1cs = build_dual_cpu_r1cs(rom_base, ram_base);
            let mut h1 = HintTape::new(vec![]);
            let ex1 = execute_to_halt_auto_pad(&rom, &init_ram, &mut h1, 512).unwrap();
            let (leaf_p, _) = prove_committed_magnetar(&rom, ex1, Some(&r1cs)).unwrap();
            let t0 = Instant::now();
            let (st0, pr0, cyc0) = prover.wrap_leaf(&rom, &init_ram, &leaf_p).unwrap();
            let p0_s = t0.elapsed().as_secs_f64();
            let tv0 = Instant::now();
            prover.verify_recursive_root(&st0, &pr0).unwrap();
            println!(
                "  MUL32_8+NTT_BFLY8 wrap_leaf    [NONE]: {} cyc (2^{}) | prove={:.2}s | verify={:.2}ms | size={:.1} KiB",
                cyc0,
                pr0.proof.log_cycles,
                p0_s,
                tv0.elapsed().as_secs_f64() * 1e3,
                bincode::serialized_size(&pr0).unwrap() as f64 / 1024.0,
            );

            let mut h2 = HintTape::new(vec![]);
            let ex2 = execute_to_halt_auto_pad(&rom, &init_ram, &mut h2, 512).unwrap();
            let mut rng = ZkRng::from_seed([0x88u8; 32]);
            let (leaf_z, _) = prove_committed_magnetar_zk(&rom, ex2, Some(&r1cs), &mut rng).unwrap();
            let t1 = Instant::now();
            let (st1, pr1, cyc1) = zk_prover
                .wrap_leaf_zk_committed(&rom, &init_ram, &leaf_z, &mut rng)
                .unwrap();
            let p1_s = t1.elapsed().as_secs_f64();
            let tv1 = Instant::now();
            zk_prover.verify_recursive_root_zk(&st1, &pr1).unwrap();
            println!(
                "  MUL32_8+NTT_BFLY8 wrap_leaf_zk [ZK  ]: {} cyc (2^{}) | prove={:.2}s | verify={:.2}ms | size={:.1} KiB",
                cyc1,
                pr1.proof.log_cycles,
                p1_s,
                tv1.elapsed().as_secs_f64() * 1e3,
                bincode::serialized_size(&pr1).unwrap() as f64 / 1024.0,
            );
        }

        println!("\n=== [After P1] Continuation-to-Tree-Recursion O(1) Scaling vs Linear O(S) ===");
        let cont_prover = ContinuationRecursiveProver::from_elf_bytes(
            &cont_elf_bytes("magnetar-recursion-cont-lift-guest"),
            &cont_elf_bytes("magnetar-recursion-cont-join-guest"),
            1 << 26,
        )
        .unwrap();
        let cont_zk_prover = ContinuationRecursiveProver::from_elf_bytes(
            &cont_elf_bytes("magnetar-recursion-cont-lift-zk-guest"),
            &cont_elf_bytes("magnetar-recursion-cont-join-zk-guest"),
            1 << 27,
        )
        .unwrap();

        let ram_base = 0x1000_0000u64;
        let rom_base = 0x1000u64;
        let ram_addr_bits = 12usize;
        let build_loop = |iters: i64| {
            let prog = vec![
                enc(Op::Lui, 10, 0, 0, ram_base as i64, 0),
                enc(Op::Addi, 17, 0, 0, SYS_HINT as i64, 0),
                enc(Op::Ecall, 0, 0, 0, 0, 0),
                enc(Op::Addi, 5, 10, 0, 0, 0),
                enc(Op::Lui, 10, 0, 0, ram_base as i64, 0),
                enc(Op::Sd, 0, 10, 5, 64, 0),
                enc(Op::Addi, 8, 0, 0, iters, 0),
                enc(Op::Ld, 7, 10, 0, 64, 0),
                enc(Op::Addi, 7, 7, 0, 1, 0),
                enc(Op::Sd, 0, 10, 7, 64, 0),
                enc(Op::Addi, 8, 8, 0, -1, 0),
                enc(Op::Bne, 0, 8, 0, -16, 0),
                enc(Op::Ld, 7, 10, 0, 64, 0),
                enc(Op::Sd, 0, 10, 7, 0, 0),
                enc(Op::Addi, 17, 0, 0, SYS_COMMIT as i64, 0),
                enc(Op::Ecall, 0, 0, 0, 0, 0),
                enc(Op::Addi, 17, 0, 0, SYS_EXIT as i64, 0),
                enc(Op::Ecall, 0, 0, 0, 0, 0),
            ];
            let cfg = MachineConfig {
                entry: rom_base,
                rom_base,
                ram_base,
                ram_size: 1 << (ram_addr_bits + 3),
                stack_top: ram_base + (1 << (ram_addr_bits + 3)),
                max_cycles: 4096,
            };
            preprocess_rv64i(&ProgramImage::new(rom_base, prog), &cfg, ram_addr_bits).unwrap()
        };
        let init_ram = SparseInitialRam::from_pairs(vec![(8, 0x1111_2222)]);

        for iters in [80i64, 180, 380] {
            let rom = build_loop(iters);
            let app_rom_d = rom_digest(&rom);
            let app_ram_d = init_ram.digest(ram_addr_bits);

            let mut hint = HintTape::new(vec![42]);
            let t_p = Instant::now();
            let (seg_proof, _) =
                prove_segmented_with_hints_tree(&rom, &init_ram, &mut hint, 8, 32).unwrap();
            let p_ms = t_p.elapsed().as_secs_f64() * 1e3;
            let t_v = Instant::now();
            verify_segmented_tree(&rom, &init_ram, &seg_proof).unwrap();
            let v_ms = t_v.elapsed().as_secs_f64() * 1e3;
            let sz_kib = bincode::serialized_size(&seg_proof).unwrap() as f64 / 1024.0;
            let s_cnt = seg_proof.segments.len();
            let leaf_cms: Vec<[u8; 32]> = seg_proof
                .segments
                .iter()
                .enumerate()
                .map(|(s, seg)| {
                    leaf_continuation_cm(s as u64, &seg.boundary.digest(), &seg.proof.commitment.root)
                })
                .collect();
            let cm_root = fold_continuation_cm_tree(&leaf_cms);
            let gch = derive_mem_cont_challenges_tree(
                &app_rom_d,
                &app_ram_d,
                s_cnt as u64,
                &cm_root,
                &seg_proof.mem_scrub.commitment.root,
            );
            let (_, lift0_ex) = cont_prover
                .execute_wrap_cont_seg(&rom, app_ram_d, 8, s_cnt as u64, &gch, &seg_proof.segments[0])
                .unwrap();
            println!(
                "  SegmentedTree    [NONE] S={:<2} (win 2^8): base_prove={:>5.1}ms | linear_ver={:>5.2}ms | linear_sz={:>6.1}KiB | lift_seg0={} cyc (2^{})",
                s_cnt,
                p_ms,
                v_ms,
                sz_kib,
                lift0_ex.trace.executed_cycles,
                lift0_ex.trace.log_cycles,
            );

            let mut hint_zk = HintTape::new(vec![42]);
            let mut rng = ZkRng::from_seed([0x77u8; 32]);
            let t_pz = Instant::now();
            let (seg_zk, _) =
                prove_segmented_with_hints_zk_tree(&rom, &init_ram, &mut hint_zk, 8, 32, &mut rng)
                    .unwrap();
            let pz_ms = t_pz.elapsed().as_secs_f64() * 1e3;
            let t_vz = Instant::now();
            verify_segmented_zk_tree(&rom, &init_ram, &seg_zk).unwrap();
            let vz_ms = t_vz.elapsed().as_secs_f64() * 1e3;
            let szz_kib = bincode::serialized_size(&seg_zk).unwrap() as f64 / 1024.0;
            let leaf_cms_z: Vec<[u8; 32]> = seg_zk
                .segments
                .iter()
                .enumerate()
                .map(|(s, seg)| {
                    leaf_continuation_cm(
                        s as u64,
                        &seg.boundary_commitment.digest,
                        &seg.proof.commitment.root,
                    )
                })
                .collect();
            let cm_root_z = fold_continuation_cm_tree(&leaf_cms_z);
            let gch_z = derive_mem_cont_challenges_tree(
                &app_rom_d,
                &app_ram_d,
                s_cnt as u64,
                &cm_root_z,
                &seg_zk.mem_scrub.commitment.root,
            );
            let (_, lift0_zex) = cont_zk_prover
                .execute_wrap_cont_seg_zk(&rom, app_ram_d, 8, s_cnt as u64, &gch_z, &seg_zk.segments[0])
                .unwrap();
            println!(
                "  SegmentedZkTree  [ZK  ] S={:<2} (win 2^8): base_prove={:>5.1}ms | linear_ver={:>5.2}ms | linear_sz={:>6.1}KiB | lift_seg0={} cyc (2^{})",
                s_cnt,
                pz_ms,
                vz_ms,
                szz_kib,
                lift0_zex.trace.executed_cycles,
                lift0_zex.trace.log_cycles,
            );
        }

        // Measure REAL O(1) finalized ContinuationRecursive root proof size & verify latency (Non-ZK E2E prove)
        // plus MergeCont / MergeContZk / FinalizeContZk exact bare-metal guest cycles.
        let rom_s1 = build_loop(10);
        let mut h_s1 = HintTape::new(vec![42]);
        let (seg_s1, _) = prove_segmented_with_hints_tree(&rom_s1, &init_ram, &mut h_s1, 8, 8).unwrap();
        assert_eq!(seg_s1.segments.len(), 1);
        let t_comp = Instant::now();
        let (root_stmt, root_proof) = cont_prover
            .compress_continuation_with_concurrency(&rom_s1, &init_ram, &seg_s1, 1, 1)
            .unwrap();
        let comp_s = t_comp.elapsed().as_secs_f64();
        let t_rv = Instant::now();
        cont_prover
            .verify_continuation_root(&root_stmt, &root_proof)
            .unwrap();
        let rv_ms = t_rv.elapsed().as_secs_f64() * 1e3;
        let root_kib = bincode::serialized_size(&root_proof).unwrap() as f64 / 1024.0;
        println!(
            "  O(1) ContinuationRecursive Root [NONE] (finalize log_cycles=2^{}): prove={:.2}s | verify={:.2}ms | root_size={:.1} KiB | peak RSS={:.2} GiB",
            root_proof.proof.log_cycles,
            comp_s,
            rv_ms,
            root_kib,
            peak_rss_gib(),
        );
        return;
    }

    if mode == "profile-all" {
        let (app_rom, app_init_ram, app_r1cs) = build_hint_commit_app();

        // 1. Non-ZK ELF: wrap_leaf, step_ivc, merge_two
        println!("\n=== Non-ZK Verifier ELF Hotspots ===");
        let elf_bytes = recursion_elf_bytes();
        let loaded = load_elf64_riscv(
            &elf_bytes,
            magnetar_fast::tree_recursion::RECURSION_ELF_RAM_ADDR_BITS,
        )
        .expect("ELF load failed");
        let prover = RecursiveProver::from_elf_bytes(&elf_bytes, 1 << 26).unwrap();
        let (leaf0, _, _) = prove_base_leaf(&app_rom, &app_init_ram, &app_r1cs, 0xdead_0001);
        let (leaf1, _, _) = prove_base_leaf(&app_rom, &app_init_ram, &app_r1cs, 0xdead_0002);

        let mut h_wl = encode_wrap_leaf_hint(
            &prover.verifier_rom_digest,
            &prover.verifier_init_ram_digest,
            &app_rom,
            &app_init_ram,
            &leaf0,
        );
        let h_wl_words = h_wl.remaining_words();
        let ex_wl = execute_to_halt_auto_pad(&prover.verifier_rom, &prover.verifier_init_ram, &mut h_wl, 1 << 25).unwrap();
        println!("  [wrap_leaf] hint_words={h_wl_words}");
        summarize_trace_hotspots("wrap_leaf", &prover.verifier_rom, &loaded.symbols, &ex_wl.trace);

        let (stmt0, proof0, _) = prover.wrap_leaf(&app_rom, &app_init_ram, &leaf0).unwrap();
        let mut h_ivc = encode_step_ivc_hint(
            &prover.verifier_committed_rom.header,
            &prover.verifier_init_ram,
            &stmt0,
            &proof0,
            &app_rom,
            &app_init_ram,
            &leaf1,
        );
        let h_ivc_words = h_ivc.remaining_words();
        let ex_ivc = execute_to_halt_auto_pad(&prover.verifier_rom, &prover.verifier_init_ram, &mut h_ivc, 1 << 26).unwrap();
        println!("  [step_ivc] hint_words={h_ivc_words}");
        summarize_trace_hotspots("step_ivc", &prover.verifier_rom, &loaded.symbols, &ex_ivc.trace);

        let mut h_m2 = encode_merge_two_hint(
            &prover.verifier_committed_rom.header,
            &prover.verifier_init_ram,
            &stmt0,
            &proof0,
            &stmt0,
            &proof0,
        );
        let h_m2_words = h_m2.remaining_words();
        let ex_m2 = execute_to_halt_auto_pad(&prover.verifier_rom, &prover.verifier_init_ram, &mut h_m2, 1 << 26).unwrap();
        println!("  [merge_two] hint_words={h_m2_words}");
        summarize_trace_hotspots("merge_two", &prover.verifier_rom, &loaded.symbols, &ex_m2.trace);

        // 2. ZK ELF: wrap_leaf_zk_committed, step_ivc_zk, merge_two_zk
        println!("\n=== 120-bit ZK Verifier ELF Hotspots ===");
        let zk_elf_bytes = recursion_zk_elf_bytes();
        let zk_loaded = load_elf64_riscv(
            &zk_elf_bytes,
            magnetar_fast::tree_recursion::RECURSION_ELF_RAM_ADDR_BITS,
        )
        .expect("ZK ELF load failed");
        let zk_prover = RecursiveProver::from_elf_bytes(&zk_elf_bytes, 1 << 27).unwrap();
        let mut rng = ZkRng::from_seed([0xB7u8; 32]);
        let (zk_leaf0, _, _) = prove_base_zk_leaf(&app_rom, &app_init_ram, &app_r1cs, 0x1111_0001, &mut rng);
        let (zk_leaf1, _, _) = prove_base_zk_leaf(&app_rom, &app_init_ram, &app_r1cs, 0x2222_0002, &mut rng);

        let mut h_zwl = encode_wrap_leaf_zk_hint(
            &zk_prover.verifier_rom_digest,
            &zk_prover.verifier_init_ram_digest,
            &app_rom,
            &app_init_ram,
            &zk_leaf0,
        );
        let h_zwl_words = h_zwl.remaining_words();
        let ex_zwl = execute_to_halt_auto_pad(&zk_prover.verifier_rom, &zk_prover.verifier_init_ram, &mut h_zwl, 1 << 26).unwrap();
        println!("  [wrap_leaf_zk_committed] hint_words={h_zwl_words}");
        summarize_trace_hotspots("wrap_leaf_zk_committed", &zk_prover.verifier_rom, &zk_loaded.symbols, &ex_zwl.trace);

        let t_zwl_p = Instant::now();
        let (zstmt0, zproof0, _) = zk_prover.wrap_leaf_zk_committed(&app_rom, &app_init_ram, &zk_leaf0, &mut rng).unwrap();
        println!(
            "  [wrap_leaf_zk_committed] prove={:.2}s | log_cycles={} | zk_aux_log_m={} | proof={:.1} KiB",
            t_zwl_p.elapsed().as_secs_f64(),
            zproof0.proof.log_cycles,
            zproof0.proof.zk_aux_log_m,
            bincode::serialized_size(&zproof0).unwrap() as f64 / 1024.0,
        );

        let mut h_zivc = encode_step_ivc_zk_hint(
            &zk_prover.verifier_committed_rom.header,
            &zk_prover.verifier_init_ram,
            &zstmt0,
            &zproof0,
            &app_rom,
            &app_init_ram,
            &zk_leaf1,
        );
        let h_zivc_words = h_zivc.remaining_words();
        let ex_zivc = execute_to_halt_auto_pad(&zk_prover.verifier_rom, &zk_prover.verifier_init_ram, &mut h_zivc, 1 << 27).unwrap();
        println!("  [step_ivc_zk] hint_words={h_zivc_words}");
        summarize_trace_hotspots("step_ivc_zk", &zk_prover.verifier_rom, &zk_loaded.symbols, &ex_zivc.trace);

        let mut h_zm2 = encode_merge_two_zk_hint(
            &zk_prover.verifier_committed_rom.header,
            &zk_prover.verifier_init_ram,
            &zstmt0,
            &zproof0,
            &zstmt0,
            &zproof0,
        );
        let h_zm2_words = h_zm2.remaining_words();
        let ex_zm2 = execute_to_halt_auto_pad(&zk_prover.verifier_rom, &zk_prover.verifier_init_ram, &mut h_zm2, 1 << 27).unwrap();
        println!("  [merge_two_zk] hint_words={h_zm2_words}");
        summarize_trace_hotspots("merge_two_zk", &zk_prover.verifier_rom, &zk_loaded.symbols, &ex_zm2.trace);
        return;
    }

    // Part 1: SYS_GF128_DOT16 speedup
    bench_gf128_dot16_speedup(128);
    if mode == "dot16" {
        return;
    }

    // Part 2: Load & profile real bare-metal recursion verifier ELF
    println!("\n=== Part 2: Bare-Metal RV64I Verifier ELF Profile (magnetar-recursion-guest) ===");
    let elf_bytes = recursion_elf_bytes();
    let loaded = load_elf64_riscv(
        &elf_bytes,
        magnetar_fast::tree_recursion::RECURSION_ELF_RAM_ADDR_BITS,
    )
    .expect("ELF load failed");
    let prover = RecursiveProver::from_elf_bytes(&elf_bytes, 1 << 25).expect("RecursiveProver init");
    println!(
        "  ELF size={} B | ROM entries={} (2^{}) | init_ram_words={} | symbols={}",
        elf_bytes.len(),
        prover.verifier_rom.entries.len(),
        prover.verifier_rom.rom_addr_bits,
        prover.verifier_init_ram.entries.len(),
        loaded.symbols.len(),
    );

    let (app_rom, app_init_ram, app_r1cs) = build_hint_commit_app();
    let (leaf0, leaf_p_ms, leaf_v_ms) =
        prove_base_leaf(&app_rom, &app_init_ram, &app_r1cs, 0xdead_beef_0000_0001);
    println!(
        "  Base leaf CommittedProof: prove={:.1} ms | verify={:.2} ms | size={:.1} KiB",
        leaf_p_ms,
        leaf_v_ms,
        bincode::serialized_size(&leaf0).unwrap() as f64 / 1024.0,
    );

    let mut wrap_hint = encode_wrap_leaf_hint(
        &prover.verifier_rom_digest,
        &prover.verifier_init_ram_digest,
        &app_rom,
        &app_init_ram,
        &leaf0,
    );
    let t_exec = Instant::now();
    let wrap_exec = execute_to_halt_auto_pad(
        &prover.verifier_rom,
        &prover.verifier_init_ram,
        &mut wrap_hint,
        1 << 24,
    )
    .expect("wrap_leaf exec failed");
    let exec_ms = t_exec.elapsed().as_secs_f64() * 1e3;
    println!("  wrap_leaf guest exec wall time: {:.1} ms", exec_ms);
    summarize_trace_hotspots("wrap_leaf", &prover.verifier_rom, &loaded.symbols, &wrap_exec.trace);

    if mode == "profile" {
        return;
    }

    // Part 3: End-to-end wrap_leaf (non-ZK) vs wrap_leaf_zk (120-bit ZK) & IVC
    println!("\n=== Part 3: End-to-End Recursion (`wrap_leaf`, `wrap_leaf_zk`, `step_ivc`) ===");
    let t_wl = Instant::now();
    let (stmt0, proof0, wl_cyc) = prover
        .wrap_leaf(&app_rom, &app_init_ram, &leaf0)
        .expect("wrap_leaf failed");
    let wl_prove_s = t_wl.elapsed().as_secs_f64();
    let t_wlv = Instant::now();
    prover
        .verify_recursive_root(&stmt0, &proof0)
        .expect("verify_recursive_root failed");
    let wl_ver_ms = t_wlv.elapsed().as_secs_f64() * 1e3;
    let wl_kib = bincode::serialized_size(&proof0).unwrap() as f64 / 1024.0;
    println!(
        "  wrap_leaf    [NONE]: {:>9} cyc (2^{:<2}) | prove {:>6.2} s | verify {:>5.2} ms | proof {:>6.1} KiB | peak RSS {:.2} GiB",
        wl_cyc,
        proof0.proof.log_cycles,
        wl_prove_s,
        wl_ver_ms,
        wl_kib,
        peak_rss_gib(),
    );

    let mut zk_rng = ZkRng::from_seed([0x5Au8; 32]);
    let t_wlz = Instant::now();
    let (stmt0_zk, proof0_zk, wlz_cyc) = prover
        .wrap_leaf_zk(&app_rom, &app_init_ram, &leaf0, &mut zk_rng)
        .expect("wrap_leaf_zk failed");
    let wlz_prove_s = t_wlz.elapsed().as_secs_f64();
    let t_wlzv = Instant::now();
    prover
        .verify_recursive_root_zk(&stmt0_zk, &proof0_zk)
        .expect("verify_recursive_root_zk failed");
    let wlz_ver_ms = t_wlzv.elapsed().as_secs_f64() * 1e3;
    let wlz_kib = bincode::serialized_size(&proof0_zk).unwrap() as f64 / 1024.0;
    println!(
        "  wrap_leaf_zk [ZK  ]: {:>9} cyc (2^{:<2}) | prove {:>6.2} s | verify {:>5.2} ms | proof {:>6.1} KiB | peak RSS {:.2} GiB (prove {:+.1}%)",
        wlz_cyc,
        proof0_zk.proof.log_cycles,
        wlz_prove_s,
        wlz_ver_ms,
        wlz_kib,
        peak_rss_gib(),
        (wlz_prove_s / wl_prove_s - 1.0) * 100.0,
    );

    if mode == "wrap" || ivc_leaves < 2 {
        return;
    }

    // Streaming Left-Leaning IVC across `ivc_leaves` base proofs
    println!("\n--- Streaming Self-Referential IVC ({ivc_leaves} base leaves) ---");
    let mut cur_stmt = stmt0;
    let mut cur_proof = proof0;
    for idx in 1..ivc_leaves {
        let (leaf_i, _, _) = prove_base_leaf(
            &app_rom,
            &app_init_ram,
            &app_r1cs,
            0xdead_beef_0000_0001 + idx as u64,
        );
        if idx == 1 {
            // Also profile step_ivc & merge_two guest execution once
            let mut ivc_h = encode_step_ivc_hint(
                &prover.verifier_committed_rom.header,
                &prover.verifier_init_ram,
                &cur_stmt,
                &cur_proof,
                &app_rom,
                &app_init_ram,
                &leaf_i,
            );
            let ivc_ex = execute_to_halt_auto_pad(
                &prover.verifier_rom,
                &prover.verifier_init_ram,
                &mut ivc_h,
                1 << 25,
            )
            .expect("step_ivc profile exec");
            summarize_trace_hotspots("step_ivc", &prover.verifier_rom, &loaded.symbols, &ivc_ex.trace);

            let (stmt_b, proof_b, _) = prover
                .wrap_leaf(&app_rom, &app_init_ram, &leaf_i)
                .expect("wrap_leaf B for merge_two profile");
            let mut m_h = encode_merge_two_hint(
                &prover.verifier_committed_rom.header,
                &prover.verifier_init_ram,
                &cur_stmt,
                &cur_proof,
                &stmt_b,
                &proof_b,
            );
            let m_ex = execute_to_halt_auto_pad(
                &prover.verifier_rom,
                &prover.verifier_init_ram,
                &mut m_h,
                1 << 26,
            )
            .expect("merge_two profile exec");
            summarize_trace_hotspots("merge_two", &prover.verifier_rom, &loaded.symbols, &m_ex.trace);
        }

        let t_step = Instant::now();
        let (next_stmt, next_proof, step_cyc) = prover
            .step_ivc(&cur_stmt, &cur_proof, &app_rom, &app_init_ram, &leaf_i)
            .expect("step_ivc failed");
        let step_s = t_step.elapsed().as_secs_f64();
        let t_sv = Instant::now();
        prover
            .verify_recursive_root(&next_stmt, &next_proof)
            .expect("verify_recursive_root failed");
        let sv_ms = t_sv.elapsed().as_secs_f64() * 1e3;
        println!(
            "  step_ivc depth={:<2} (n={:<2}): {:>9} cyc (2^{:<2}) | prove {:>6.2} s | verify {:>5.2} ms | proof {:>6.1} KiB | peak RSS {:.2} GiB",
            next_stmt.recursion_depth,
            next_stmt.num_verified_proofs,
            step_cyc,
            next_proof.proof.log_cycles,
            step_s,
            sv_ms,
            bincode::serialized_size(&next_proof).unwrap() as f64 / 1024.0,
            peak_rss_gib(),
        );
        cur_stmt = next_stmt;
        cur_proof = next_proof;
    }
}
