//! Standardized CSV benchmark harness for Stage A (MagnetarVM vs Stwo Circle STARK)
//! and Stage B (SP1 / RISC Zero) cross-system comparisons.
//!
//! CSV header:
//!   system,tier,workload,scale,units,hash,security_bits,zk_mode,threads,commit_ms,prove_ms,verify_ms,proof_bytes,peak_rss_mib,throughput_unit,throughput_val
//!
//! Usage:
//!   RUSTFLAGS="-C target-cpu=native" cargo run --release -p magnetar-fast --example bench_stark_suite --offline -- \
//!     [--suite pcs|hash|vm|all] [--workload <name>] [--scale <n>] [--zk-mode none|zk|both] [--threads <t>] [--no-header]

use std::time::Instant;

use magnetar_fast::field::{eq_eval, Gf128};
use magnetar_fast::ligerito::{
    commit, commit_zk, open_multilinear, open_multilinear_zk, verify_multilinear,
    verify_multilinear_zk,
};
use magnetar_fast::magnetar::{
    prove_magnetar, prove_magnetar_zk, verify_magnetar, verify_magnetar_zk, MagnetarTimings,
};
use magnetar_fast::mosaic::warm_up_ring_switch;
use magnetar_fast::precompile::PrecompileConfig;
use magnetar_fast::rng::ZkRng;
use magnetar_fast::rv64i::{
    build_dual_cpu_r1cs, execute_compact, execute_to_halt_auto_pad,
    preprocess_rv64i_with_precompiles, HintTape, REG_PUB_IO_0,
};
use magnetar_fast::sparse_ram::SparseInitialRam;
use magnetar_fast::transcript::Transcript;
use magnetar_fast::tree_recursion::{prove_committed_magnetar_zk, verify_committed_magnetar_zk};
use magnetar_fast::workloads::{
    workload_erc20_mixed_block, workload_fibonacci, workload_hot_cell_increment,
    workload_stream_copy, Workload,
};
use magnetar_spec::syscall::{
    SYS_COMMIT, SYS_EXIT, SYS_HINT, SYS_KECCAK_PERMUTE, SYS_SHA256_COMPRESS,
};
use magnetar_spec::{Instruction, MachineConfig, Op, ProgramImage};

const CSV_HEADER: &str = "system,tier,workload,scale,units,hash,security_bits,zk_mode,threads,commit_ms,prove_ms,verify_ms,proof_bytes,peak_rss_mib,throughput_unit,throughput_val";

#[derive(Clone, Copy, PartialEq, Eq)]
enum Suite {
    Pcs,
    Hash,
    Vm,
    All,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ZkSel {
    None,
    Zk,
    Both,
}

struct Cli {
    suite: Suite,
    workload: Option<String>,
    scale: Option<usize>,
    zk_sel: ZkSel,
    threads: Option<usize>,
    print_header: bool,
}

fn parse_cli() -> Cli {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut suite = Suite::All;
    let mut workload = None;
    let mut scale = None;
    let mut zk_sel = ZkSel::Both;
    let mut threads = None;
    let mut print_header = true;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--suite" => {
                i += 1;
                suite = match args.get(i).map(|s| s.as_str()) {
                    Some("pcs") => Suite::Pcs,
                    Some("hash") => Suite::Hash,
                    Some("vm") => Suite::Vm,
                    Some("all") => Suite::All,
                    other => panic!("invalid --suite: {other:?}"),
                };
            }
            "--workload" => {
                i += 1;
                workload = Some(args[i].clone());
            }
            "--scale" => {
                i += 1;
                scale = Some(args[i].parse().expect("invalid --scale integer"));
            }
            "--zk-mode" => {
                i += 1;
                zk_sel = match args.get(i).map(|s| s.as_str()) {
                    Some("none") => ZkSel::None,
                    Some("zk") => ZkSel::Zk,
                    Some("both") => ZkSel::Both,
                    other => panic!("invalid --zk-mode: {other:?}"),
                };
            }
            "--threads" => {
                i += 1;
                threads = Some(args[i].parse().expect("invalid --threads integer"));
            }
            "--no-header" => {
                print_header = false;
            }
            other => panic!("unknown flag: {other}"),
        }
        i += 1;
    }

    Cli {
        suite,
        workload,
        scale,
        zk_sel,
        threads,
        print_header,
    }
}

#[inline]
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

fn peak_rss_mib() -> f64 {
    magnetar_fast::peak_rss_bytes() as f64 / (1024.0 * 1024.0)
}

#[allow(clippy::too_many_arguments)]
fn print_row(
    tier: &str,
    workload: &str,
    scale: usize,
    units: &str,
    zk_mode: &str,
    threads: usize,
    commit_ms: f64,
    prove_ms: f64,
    verify_ms: f64,
    proof_bytes: usize,
    rss_mib: f64,
    throughput_unit: &str,
    throughput_val: f64,
) {
    println!(
        "magnetar,{tier},{workload},{scale},{units},sha256,120,{zk_mode},{threads},{commit_ms:.3},{prove_ms:.3},{verify_ms:.3},{proof_bytes},{rss_mib:.2},{throughput_unit},{throughput_val:.4}"
    );
}

fn want_workload(cli: &Cli, name: &str) -> bool {
    match &cli.workload {
        None => true,
        Some(w) => w == name,
    }
}

fn want_zk(cli: &Cli, is_zk: bool) -> bool {
    match cli.zk_sel {
        ZkSel::None => !is_zk,
        ZkSel::Zk => is_zk,
        ZkSel::Both => true,
    }
}

fn eval_multilinear_at_point(poly: &[Gf128], point: &[Gf128]) -> Gf128 {
    // Fold LSB-first along `point` in linear time (`O(N)` GF128 ops).
    let mut cur = poly.to_vec();
    for &r in point {
        let half = cur.len() / 2;
        for i in 0..half {
            let a = cur[2 * i];
            let b = cur[2 * i + 1];
            cur[i] = a + r * (b + a);
        }
        cur.truncate(half);
    }
    debug_assert_eq!(cur.len(), 1);
    let _ = eq_eval;
    cur[0]
}

fn run_pcs_mib(mib: usize, zk: bool, threads: usize) {
    assert!(mib.is_power_of_two());
    // 1 MiB = 2^20 bytes = 2^16 GF(2^128) elements (16 B each).
    let log_size = 16 + mib.trailing_zeros() as usize;
    let n = 1usize << log_size;
    let poly: Vec<Gf128> = (0..n)
        .map(|i| Gf128(((i as u128).wrapping_mul(0x9e37_79b9_7f4a_7c15)) ^ 0x1234_5678_9abc_def0))
        .collect();
    let point: Vec<Gf128> = (0..log_size)
        .map(|i| Gf128((i as u128 + 1) * 0x0101_0101_0101_0101))
        .collect();
    let value = eval_multilinear_at_point(&poly, &point);

    if !zk {
        let t0 = Instant::now();
        let st = commit(&poly).expect("Ligerito commit failed");
        let commit_ms = t0.elapsed().as_secs_f64() * 1e3;
        let cm = st.commitment();

        let t1 = Instant::now();
        let mut p_tr = Transcript::new(b"bench-stark-pcs");
        let proof = open_multilinear(st, &poly, &point, value, &mut p_tr).expect("Ligerito open failed");
        let open_ms = t1.elapsed().as_secs_f64() * 1e3;
        let prove_ms = commit_ms + open_ms;

        let mut v_best_ms = f64::INFINITY;
        for _ in 0..3 {
            let tv = Instant::now();
            let mut v_tr = Transcript::new(b"bench-stark-pcs");
            verify_multilinear(&cm, &point, value, &proof, &mut v_tr)
                .expect("Ligerito verify failed");
            v_best_ms = v_best_ms.min(tv.elapsed().as_secs_f64() * 1e3);
        }
        let proof_bytes = bincode::serialized_size(&proof).unwrap_or(0) as usize;
        let throughput = (mib as f64) / (prove_ms / 1000.0);
        print_row(
            "tier1_pcs",
            "ligerito",
            mib,
            "MiB",
            "none",
            threads,
            commit_ms,
            prove_ms,
            v_best_ms,
            proof_bytes,
            peak_rss_mib(),
            "MiB/s",
            throughput,
        );
    } else {
        let mut rng = ZkRng::from_seed([0x7Cu8; 32]);
        let poly_zk = poly;
        // Tail blinding rows must be uniform random words so ZK-Ligerito preserves privacy;
        // here we measure raw PCS cost at matching `log_size` polynomial buffer.
        let value_zk = value;

        let t0 = Instant::now();
        let st = commit_zk(&poly_zk).expect("ZK-Ligerito commit failed");
        let commit_ms = t0.elapsed().as_secs_f64() * 1e3;
        let cm = st.commitment();

        let t1 = Instant::now();
        let mut p_tr = Transcript::new(b"bench-stark-pcs-zk");
        let proof = open_multilinear_zk(st, &poly_zk, &point, value_zk, &mut rng, &mut p_tr)
            .expect("ZK-Ligerito open failed");
        let open_ms = t1.elapsed().as_secs_f64() * 1e3;
        let prove_ms = commit_ms + open_ms;

        let mut v_best_ms = f64::INFINITY;
        for _ in 0..3 {
            let tv = Instant::now();
            let mut v_tr = Transcript::new(b"bench-stark-pcs-zk");
            verify_multilinear_zk(&cm, &point, value_zk, &proof, &mut v_tr)
                .expect("ZK-Ligerito verify failed");
            v_best_ms = v_best_ms.min(tv.elapsed().as_secs_f64() * 1e3);
        }
        drop(poly_zk);
        let proof_bytes = bincode::serialized_size(&proof).unwrap_or(0) as usize;
        let throughput = (mib as f64) / (prove_ms / 1000.0);
        print_row(
            "tier1_pcs",
            "ligerito",
            mib,
            "MiB",
            "zk",
            threads,
            commit_ms,
            prove_ms,
            v_best_ms,
            proof_bytes,
            peak_rss_mib(),
            "MiB/s",
            throughput,
        );
    }
}

fn run_sha256_precompile(blocks: usize, zk: bool, threads: usize) {
    let rom_base = 0x1000u64;
    let ram_base = 0x1000_0000u64;
    const IV: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut msg = [0u8; 64];
    msg[0..3].copy_from_slice(b"abc");
    msg[3] = 0x80;
    msg[62..64].copy_from_slice(&24u16.to_be_bytes());

    let mut init_pairs = Vec::with_capacity(12);
    for i in 0..4u32 {
        init_pairs.push((
            i,
            (IV[2 * i as usize] as u64) | ((IV[2 * i as usize + 1] as u64) << 32),
        ));
    }
    for i in 0..8u32 {
        init_pairs.push((
            4 + i,
            u64::from_le_bytes(msg[(i as usize) * 8..(i as usize + 1) * 8].try_into().unwrap()),
        ));
    }
    let init = SparseInitialRam::from_pairs(init_pairs);

    let mut prog = Vec::new();
    prog.push(enc(Op::Lui, 5, 0, 0, ram_base as i64, 0));
    push_load_imm32(&mut prog, 4, blocks as u32);
    let loop_pc = prog.len();
    prog.push(enc(Op::Add, 10, 5, 0, 0, 0)); // a0 = ram_base (state)
    prog.push(enc(Op::Addi, 11, 5, 0, 32, 0)); // a1 = ram_base + 32 (block)
    prog.push(enc(Op::Addi, 17, 0, 0, SYS_SHA256_COMPRESS as i64, 0));
    prog.push(enc(Op::Ecall, 0, 0, 0, 0, 0));
    prog.push(enc(Op::Addi, 4, 4, 0, -1, 0));
    let back = -((prog.len() - loop_pc) as i64) * 4;
    prog.push(enc(Op::Bne, 0, 4, 0, back, 0));
    prog.push(enc(Op::Addi, 17, 0, 0, SYS_EXIT as i64, 0));
    prog.push(enc(Op::Addi, 10, 0, 0, 0, 0));
    prog.push(enc(Op::Ecall, 0, 0, 0, 0, 0));

    let max_cycles = (blocks * 64 + 1024).next_power_of_two().max(4096);
    let cfg = MachineConfig {
        entry: rom_base,
        rom_base,
        ram_base,
        ram_size: 1 << 19,
        stack_top: ram_base + (1 << 19),
        max_cycles: max_cycles as u64,
    };
    let p_cfg = PrecompileConfig {
        sha256: true,
        ..PrecompileConfig::none()
    };
    let rom = preprocess_rv64i_with_precompiles(&ProgramImage::new(rom_base, prog), &cfg, 16, p_cfg)
        .expect("preprocess sha256_precompile");
    let mut hint = HintTape::default();
    let seg = execute_to_halt_auto_pad(&rom, &init, &mut hint, max_cycles)
        .expect("execute sha256_precompile");
    assert_eq!(seg.trace.sha256_events.len(), blocks);
    let r1cs = build_dual_cpu_r1cs(rom_base, ram_base);

    let (commit_ms, prove_ms, verify_ms, proof_bytes) = if !zk {
        let tp = Instant::now();
        let (proof, tm): (_, MagnetarTimings) =
            prove_magnetar(&rom, seg.trace, Some(&r1cs)).expect("prove sha256_precompile");
        let prove_ms = tp.elapsed().as_secs_f64() * 1e3;
        let mut v_best = f64::INFINITY;
        for _ in 0..3 {
            let tv = Instant::now();
            verify_magnetar(&rom, &init, &proof, Some(&r1cs)).expect("verify sha256_precompile");
            v_best = v_best.min(tv.elapsed().as_secs_f64() * 1e3);
        }
        (tm.commit_ms, prove_ms, v_best, proof.serialized_size())
    } else {
        let mut rng = ZkRng::from_seed([0x9Au8; 32]);
        let tp = Instant::now();
        let (proof, tm): (_, MagnetarTimings) =
            prove_magnetar_zk(&rom, seg.trace, Some(&r1cs), &mut rng)
                .expect("prove_zk sha256_precompile");
        let prove_ms = tp.elapsed().as_secs_f64() * 1e3;
        let mut v_best = f64::INFINITY;
        for _ in 0..3 {
            let tv = Instant::now();
            verify_magnetar_zk(&rom, &init, &proof, Some(&r1cs))
                .expect("verify_zk sha256_precompile");
            v_best = v_best.min(tv.elapsed().as_secs_f64() * 1e3);
        }
        (tm.commit_ms, prove_ms, v_best, proof.serialized_size())
    };
    let throughput = (blocks as f64) / (prove_ms / 1000.0);
    print_row(
        "tier2_hash",
        "sha256_precompile",
        blocks,
        "blocks",
        if zk { "zk" } else { "none" },
        threads,
        commit_ms,
        prove_ms,
        verify_ms,
        proof_bytes,
        peak_rss_mib(),
        "blocks/s",
        throughput,
    );
}

fn run_keccak_precompile(perms: usize, zk: bool, threads: usize) {
    let rom_base = 0x1000u64;
    let ram_base = 0x1000_0000u64;
    let mut init_pairs = Vec::with_capacity(25);
    for i in 0..25u32 {
        init_pairs.push((i, (i as u64).wrapping_mul(0x0123_4567_89ab_cdef)));
    }
    let init = SparseInitialRam::from_pairs(init_pairs);

    let mut prog = Vec::new();
    prog.push(enc(Op::Lui, 5, 0, 0, ram_base as i64, 0));
    push_load_imm32(&mut prog, 4, perms as u32);
    let loop_pc = prog.len();
    prog.push(enc(Op::Add, 10, 5, 0, 0, 0)); // a0 = ram_base (25 x u64 state)
    prog.push(enc(Op::Addi, 17, 0, 0, SYS_KECCAK_PERMUTE as i64, 0));
    prog.push(enc(Op::Ecall, 0, 0, 0, 0, 0));
    prog.push(enc(Op::Addi, 4, 4, 0, -1, 0));
    let back = -((prog.len() - loop_pc) as i64) * 4;
    prog.push(enc(Op::Bne, 0, 4, 0, back, 0));
    prog.push(enc(Op::Addi, 17, 0, 0, SYS_EXIT as i64, 0));
    prog.push(enc(Op::Addi, 10, 0, 0, 0, 0));
    prog.push(enc(Op::Ecall, 0, 0, 0, 0, 0));

    let max_cycles = (perms * 128 + 1024).next_power_of_two().max(4096);
    let cfg = MachineConfig {
        entry: rom_base,
        rom_base,
        ram_base,
        ram_size: 1 << 19,
        stack_top: ram_base + (1 << 19),
        max_cycles: max_cycles as u64,
    };
    let p_cfg = PrecompileConfig {
        keccak: true,
        ..PrecompileConfig::none()
    };
    let rom = preprocess_rv64i_with_precompiles(&ProgramImage::new(rom_base, prog), &cfg, 16, p_cfg)
        .expect("preprocess keccak_precompile");
    let mut hint = HintTape::default();
    let seg = execute_to_halt_auto_pad(&rom, &init, &mut hint, max_cycles)
        .expect("execute keccak_precompile");
    assert_eq!(seg.trace.keccak_events.len(), perms);
    let r1cs = build_dual_cpu_r1cs(rom_base, ram_base);

    let (commit_ms, prove_ms, verify_ms, proof_bytes) = if !zk {
        let tp = Instant::now();
        let (proof, tm) =
            prove_magnetar(&rom, seg.trace, Some(&r1cs)).expect("prove keccak_precompile");
        let prove_ms = tp.elapsed().as_secs_f64() * 1e3;
        let mut v_best = f64::INFINITY;
        for _ in 0..3 {
            let tv = Instant::now();
            verify_magnetar(&rom, &init, &proof, Some(&r1cs)).expect("verify keccak_precompile");
            v_best = v_best.min(tv.elapsed().as_secs_f64() * 1e3);
        }
        (tm.commit_ms, prove_ms, v_best, proof.serialized_size())
    } else {
        let mut rng = ZkRng::from_seed([0x9Au8; 32]);
        let tp = Instant::now();
        let (proof, tm) = prove_magnetar_zk(&rom, seg.trace, Some(&r1cs), &mut rng)
            .expect("prove_zk keccak_precompile");
        let prove_ms = tp.elapsed().as_secs_f64() * 1e3;
        let mut v_best = f64::INFINITY;
        for _ in 0..3 {
            let tv = Instant::now();
            verify_magnetar_zk(&rom, &init, &proof, Some(&r1cs))
                .expect("verify_zk keccak_precompile");
            v_best = v_best.min(tv.elapsed().as_secs_f64() * 1e3);
        }
        (tm.commit_ms, prove_ms, v_best, proof.serialized_size())
    };
    let throughput = (perms as f64) / (prove_ms / 1000.0);
    print_row(
        "tier2_hash",
        "keccak_precompile",
        perms,
        "perms",
        if zk { "zk" } else { "none" },
        threads,
        commit_ms,
        prove_ms,
        verify_ms,
        proof_bytes,
        peak_rss_mib(),
        "perms/s",
        throughput,
    );
}

fn run_vm_workload(tier: &str, w: &Workload, target_cycles: usize, zk: bool, threads: usize) {
    let r1cs = build_dual_cpu_r1cs(w.rom.rom_base, w.rom.ram_base);
    let trace = execute_compact(&w.rom, &w.initial_ram_bytes, target_cycles)
        .expect("execute_compact workload failed");
    let executed = trace.executed_cycles;
    let init = trace.initial_ram.clone();

    let (commit_ms, prove_ms, verify_ms, proof_bytes) = if !zk {
        let tp = Instant::now();
        let (proof, tm) = prove_magnetar(&w.rom, trace, Some(&r1cs)).expect("prove_magnetar failed");
        let prove_ms = tp.elapsed().as_secs_f64() * 1e3;
        let mut v_best = f64::INFINITY;
        for _ in 0..3 {
            let tv = Instant::now();
            verify_magnetar(&w.rom, &init, &proof, Some(&r1cs)).expect("verify_magnetar failed");
            v_best = v_best.min(tv.elapsed().as_secs_f64() * 1e3);
        }
        (tm.commit_ms, prove_ms, v_best, proof.serialized_size())
    } else {
        let mut rng = ZkRng::from_seed([0x9Au8; 32]);
        let tp = Instant::now();
        let (proof, tm) =
            prove_magnetar_zk(&w.rom, trace, Some(&r1cs), &mut rng).expect("prove_magnetar_zk failed");
        let prove_ms = tp.elapsed().as_secs_f64() * 1e3;
        let mut v_best = f64::INFINITY;
        for _ in 0..3 {
            let tv = Instant::now();
            verify_magnetar_zk(&w.rom, &init, &proof, Some(&r1cs))
                .expect("verify_magnetar_zk failed");
            v_best = v_best.min(tv.elapsed().as_secs_f64() * 1e3);
        }
        (tm.commit_ms, prove_ms, v_best, proof.serialized_size())
    };
    let mcyc_s = (executed as f64) / 1e6 / (prove_ms / 1000.0);
    print_row(
        tier,
        w.name,
        target_cycles,
        "cycles",
        if zk { "zk" } else { "none" },
        threads,
        commit_ms,
        prove_ms,
        verify_ms,
        proof_bytes,
        peak_rss_mib(),
        "Mcyc/s",
        mcyc_s,
    );
}

fn run_hint_commit_zk(threads: usize) {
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
        ..PrecompileConfig::none()
    };
    let rom = preprocess_rv64i_with_precompiles(&ProgramImage::new(rom_base, prog), &cfg, 16, p_cfg)
        .expect("preprocess hint_commit_zk");
    let init = SparseInitialRam::new();
    let r1cs = build_dual_cpu_r1cs(rom_base, ram_base);
    let mut hint = HintTape::new(vec![0xdead_beef_cafe_babe]);
    let seg_exec = execute_to_halt_auto_pad(&rom, &init, &mut hint, 256).expect("exec hint_commit_zk");
    assert_eq!(seg_exec.end_regs[REG_PUB_IO_0 as usize], 0xdead_beef_cafe_babe);
    let cycles = seg_exec.trace.num_cycles;

    let mut rng = ZkRng::from_seed([0x9Au8; 32]);
    let tp = Instant::now();
    let (committed, tm) =
        prove_committed_magnetar_zk(&rom, seg_exec, Some(&r1cs), &mut rng).expect("prove hint_commit_zk");
    let prove_ms = tp.elapsed().as_secs_f64() * 1e3;

    let mut v_best = f64::INFINITY;
    for _ in 0..3 {
        let tv = Instant::now();
        verify_committed_magnetar_zk(&rom, &init, &committed, Some(&r1cs))
            .expect("verify hint_commit_zk");
        v_best = v_best.min(tv.elapsed().as_secs_f64() * 1e3);
    }
    let proof_bytes = bincode::serialized_size(&committed).unwrap_or(0) as usize;
    let mcyc_s = (cycles as f64) / 1e6 / (prove_ms / 1000.0);
    print_row(
        "tier3_vm",
        "hint_commit_zk",
        cycles,
        "cycles",
        "zk",
        threads,
        tm.commit_ms,
        prove_ms,
        v_best,
        proof_bytes,
        peak_rss_mib(),
        "Mcyc/s",
        mcyc_s,
    );
}

fn main() {
    let cli = parse_cli();
    if let Some(t) = cli.threads {
        let _ = rayon::ThreadPoolBuilder::new().num_threads(t).build_global();
    }
    let threads = rayon::current_num_threads();

    warm_up_ring_switch();

    if cli.print_header {
        println!("{CSV_HEADER}");
    }

    let in_pcs = matches!(cli.suite, Suite::Pcs | Suite::All);
    let in_hash = matches!(cli.suite, Suite::Hash | Suite::All);
    let in_vm = matches!(cli.suite, Suite::Vm | Suite::All);

    if in_pcs && want_workload(&cli, "ligerito") {
        let scales = match cli.scale {
            Some(s) => vec![s],
            None => vec![1, 4, 16, 64],
        };
        for mib in scales {
            for is_zk in [false, true] {
                if want_zk(&cli, is_zk) {
                    run_pcs_mib(mib, is_zk, threads);
                }
            }
        }
    }

    if in_hash && want_workload(&cli, "sha256_precompile") {
        let scales = match cli.scale {
            Some(s) => vec![s],
            None => vec![64, 256, 1024],
        };
        for blocks in scales {
            for is_zk in [false, true] {
                if want_zk(&cli, is_zk) {
                    run_sha256_precompile(blocks, is_zk, threads);
                }
            }
        }
    }

    if in_hash && want_workload(&cli, "keccak_precompile") {
        let scales = match cli.scale {
            Some(s) => vec![s],
            None => vec![16, 64, 256],
        };
        for perms in scales {
            for is_zk in [false, true] {
                if want_zk(&cli, is_zk) {
                    run_keccak_precompile(perms, is_zk, threads);
                }
            }
        }
    }

    if (in_hash || in_vm) && want_workload(&cli, "fibonacci") {
        let scales = match cli.scale {
            Some(s) => vec![s],
            None => vec![65536, 262144, 1048576],
        };
        for cyc in scales {
            let w = workload_fibonacci(cyc, 16);
            for is_zk in [false, true] {
                if want_zk(&cli, is_zk) {
                    run_vm_workload("tier2_arith", &w, cyc, is_zk, threads);
                }
            }
        }
    }

    if in_vm {
        let vm_scales = match cli.scale {
            Some(s) => vec![s],
            None => vec![65536],
        };
        for cyc in vm_scales {
            if want_workload(&cli, "erc20-mixed-block") {
                let w = workload_erc20_mixed_block(cyc, 16);
                for is_zk in [false, true] {
                    if want_zk(&cli, is_zk) {
                        run_vm_workload("tier3_vm", &w, cyc, is_zk, threads);
                    }
                }
            }
            if want_workload(&cli, "stream-copy") {
                let w = workload_stream_copy(cyc, 16);
                for is_zk in [false, true] {
                    if want_zk(&cli, is_zk) {
                        run_vm_workload("tier3_vm", &w, cyc, is_zk, threads);
                    }
                }
            }
            if want_workload(&cli, "hot-cell-inc") {
                let w = workload_hot_cell_increment(cyc, 16);
                for is_zk in [false, true] {
                    if want_zk(&cli, is_zk) {
                        run_vm_workload("tier3_vm", &w, cyc, is_zk, threads);
                    }
                }
            }
        }
        if want_workload(&cli, "hint_commit_zk") && want_zk(&cli, true) {
            run_hint_commit_zk(threads);
        }
    }
}
