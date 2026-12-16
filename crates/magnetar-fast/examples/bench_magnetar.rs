//! End-to-end Magnetar RV64IM zkVM benchmark: proving time, per-stage breakdown,
//! throughput (M cycles/s), proof size, statement-only verify time, peak RSS,
//! and side-by-side `ZkMode::None` vs `ZkMode::Standard` comparison!
//!
//! Usage:
//!   RUSTFLAGS="-C target-cpu=native" cargo run --release -p magnetar-fast --example bench_magnetar --offline -- [log_cycles] [workload] [mode]
//!
//! Arguments:
//!   log_cycles : power-of-two cycle count (default: 16 -> 65,536 cycles)
//!   workload   : all | erc20 | fib | hot | stream | sha256 (default: all)
//!   mode       : none | zk | compare (default: none)
//!
//! Examples:
//!   ... -- 16 all            # non-ZK across all 5 workloads at 2^16
//!   ... -- 16 erc20 zk       # 120-bit ZK on erc20-mixed-block at 2^16
//!   ... -- 16 all compare    # side-by-side None vs ZK comparison at 2^16
//!   ... -- 20 erc20 compare  # side-by-side None vs ZK comparison at 2^20

use magnetar_fast::magnetar::{
    prove_magnetar, prove_magnetar_zk, verify_magnetar, verify_magnetar_zk, MagnetarTimings,
};
use magnetar_fast::mosaic::warm_up_ring_switch;
use magnetar_fast::rng::{ZkMode, ZkRng};
use magnetar_fast::rv64i::{build_dual_cpu_r1cs, execute_compact};
use magnetar_fast::workloads::{
    workload_erc20_mixed_block, workload_fibonacci, workload_hot_cell_increment,
    workload_sha256_mix, workload_stream_copy, Workload,
};
use std::time::Instant;

fn peak_rss_mib() -> f64 {
    unsafe {
        let mut usage: libc::rusage = std::mem::zeroed();
        libc::getrusage(libc::RUSAGE_SELF, &mut usage);
        #[cfg(target_os = "macos")]
        {
            usage.ru_maxrss as f64 / (1024.0 * 1024.0)
        }
        #[cfg(not(target_os = "macos"))]
        {
            usage.ru_maxrss as f64 / 1024.0
        }
    }
}

struct RunMetrics {
    name: &'static str,
    mode: ZkMode,
    executed: usize,
    exec_ms: f64,
    tm: MagnetarTimings,
    verify_ms: f64,
    proof_kib: f64,
    rss_mib: f64,
}

fn run_mode(w: &Workload, target_cycles: usize, mode: ZkMode) -> RunMetrics {
    let r1cs = build_dual_cpu_r1cs(w.rom.rom_base, w.rom.ram_base);
    let t_exec = Instant::now();
    let trace = execute_compact(&w.rom, &w.initial_ram_bytes, target_cycles)
        .expect("RV64I execution failed");
    let exec_ms = t_exec.elapsed().as_secs_f64() * 1e3;
    let executed = trace.executed_cycles;
    let initial_ram = trace.initial_ram.clone();

    let (tm, verify_ms, proof_kib) = match mode {
        ZkMode::None => {
            let (proof, tm) = prove_magnetar(&w.rom, trace, Some(&r1cs)).expect("proving failed");
            let mut v_best_ms = f64::INFINITY;
            for _ in 0..3 {
                let tv = Instant::now();
                verify_magnetar(&w.rom, &initial_ram, &proof, Some(&r1cs))
                    .expect("statement-only verification failed");
                v_best_ms = v_best_ms.min(tv.elapsed().as_secs_f64() * 1e3);
            }
            (tm, v_best_ms, proof.serialized_size() as f64 / 1024.0)
        }
        ZkMode::Standard => {
            let mut rng = ZkRng::from_seed([0x9Au8; 32]);
            let (proof, tm) =
                prove_magnetar_zk(&w.rom, trace, Some(&r1cs), &mut rng).expect("ZK proving failed");
            let mut v_best_ms = f64::INFINITY;
            for _ in 0..3 {
                let tv = Instant::now();
                verify_magnetar_zk(&w.rom, &initial_ram, &proof, Some(&r1cs))
                    .expect("ZK statement-only verification failed");
                v_best_ms = v_best_ms.min(tv.elapsed().as_secs_f64() * 1e3);
            }
            (tm, v_best_ms, proof.serialized_size() as f64 / 1024.0)
        }
    };

    let rss_mib = peak_rss_mib();
    RunMetrics {
        name: w.name,
        mode,
        executed,
        exec_ms,
        tm,
        verify_ms,
        proof_kib,
        rss_mib,
    }
}

fn print_metrics(m: &RunMetrics, target_cycles: usize) {
    let tag = match m.mode {
        ZkMode::None => "NONE",
        ZkMode::Standard => "ZK  ",
    };
    let mcyc_s = (target_cycles as f64 / 1e6) / (m.tm.total_ms / 1e3);
    println!(
        "{:<18} [{}] | 2^{:<2} (exec {:>7}, {:>5.1}ms) | prove {:>7.1} ms ({:>5.2} Mcyc/s) | verify {:>5.2} ms | proof {:>6.1} KiB | peak RSS {:>7.1} MiB ({:.2} GiB)",
        m.name,
        tag,
        target_cycles.trailing_zeros(),
        m.executed,
        m.exec_ms,
        m.tm.total_ms,
        mcyc_s,
        m.verify_ms,
        m.proof_kib,
        m.rss_mib,
        m.rss_mib / 1024.0,
    );
    println!(
        "   breakdown (ms): pack={:.1}  commit={:.1}  vs={:.1}  reg={:.1}  ram={:.1}  routers={:.1}  shout={:.1}  mosaic_open={:.1}",
        m.tm.pack_ms,
        m.tm.commit_ms,
        m.tm.virtual_spartan_ms,
        m.tm.reg_twist_ms,
        m.tm.ram_twist_ms,
        m.tm.routers_ms,
        m.tm.bytecode_shout_ms,
        m.tm.mosaic_open_ms,
    );
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BenchMode {
    None,
    Zk,
    Compare,
}

fn main() {
    warm_up_ring_switch();
    let args: Vec<String> = std::env::args().collect();
    let mut positional: Vec<&str> = Vec::new();
    let mut mode = BenchMode::None;

    for arg in &args[1..] {
        match arg.as_str() {
            "--zk" => mode = BenchMode::Zk,
            "--compare" => mode = BenchMode::Compare,
            "--none" => mode = BenchMode::None,
            other => positional.push(other),
        }
    }

    let log_cycles: usize = positional
        .first()
        .and_then(|s| s.parse().ok())
        .unwrap_or(16);
    let filter = positional.get(1).copied().unwrap_or("all");
    if let Some(m_str) = positional.get(2) {
        mode = match *m_str {
            "zk" | "standard" => BenchMode::Zk,
            "compare" | "both" => BenchMode::Compare,
            _ => BenchMode::None,
        };
    }

    let target_cycles = 1usize << log_cycles;
    let ram_addr_bits = 16usize;

    let mode_label = match mode {
        BenchMode::None => "ZkMode::None",
        BenchMode::Zk => "ZkMode::Standard (120-bit ZK)",
        BenchMode::Compare => "ZkMode::None vs ZkMode::Standard (120-bit ZK)",
    };

    println!(
        "=== Magnetar-Fast End-to-End RV64I zkVM Benchmark ({mode_label}, 2^{log_cycles} = {target_cycles} cycles, 120-bit UDR SHA-256) ==="
    );

    let all: Vec<(&str, fn(usize, usize) -> Workload)> = vec![
        ("erc20", workload_erc20_mixed_block),
        ("fib", workload_fibonacci),
        ("hot", workload_hot_cell_increment),
        ("stream", workload_stream_copy),
        ("sha256", workload_sha256_mix),
    ];

    let mut compare_rows: Vec<(RunMetrics, RunMetrics)> = Vec::new();
    for (key, builder) in all {
        if filter == "all" || filter == key {
            let w = builder(target_cycles, ram_addr_bits);
            match mode {
                BenchMode::None => {
                    let m = run_mode(&w, target_cycles, ZkMode::None);
                    print_metrics(&m, target_cycles);
                }
                BenchMode::Zk => {
                    let m = run_mode(&w, target_cycles, ZkMode::Standard);
                    print_metrics(&m, target_cycles);
                }
                BenchMode::Compare => {
                    let m_none = run_mode(&w, target_cycles, ZkMode::None);
                    print_metrics(&m_none, target_cycles);
                    let m_zk = run_mode(&w, target_cycles, ZkMode::Standard);
                    print_metrics(&m_zk, target_cycles);
                    let prove_ovh = (m_zk.tm.total_ms / m_none.tm.total_ms - 1.0) * 100.0;
                    let size_delta = m_zk.proof_kib - m_none.proof_kib;
                    println!(
                        "   => ZK delta ({}): prove {:+.1}% ({:.2}x) | verify {:+.2} ms ({:.2}x) | proof {:+.1} KiB ({:.2}x)",
                        w.name,
                        prove_ovh,
                        m_zk.tm.total_ms / m_none.tm.total_ms,
                        m_zk.verify_ms - m_none.verify_ms,
                        m_zk.verify_ms / m_none.verify_ms,
                        size_delta,
                        m_zk.proof_kib / m_none.proof_kib,
                    );
                    compare_rows.push((m_none, m_zk));
                }
            }
        }
    }

    if !compare_rows.is_empty() {
        println!("\n--- Summary: ZkMode::None vs ZkMode::Standard (2^{log_cycles} cycles) ---");
        println!(
            "{:<18} | {:>10} | {:>10} | {:>9} | {:>9} | {:>9} | {:>10} | {:>10}",
            "Workload", "None (ms)", "ZK (ms)", "Overhead", "Ver None", "Ver ZK", "Size None", "Size ZK"
        );
        for (mn, mz) in &compare_rows {
            let ovh = (mz.tm.total_ms / mn.tm.total_ms - 1.0) * 100.0;
            println!(
                "{:<18} | {:>10.1} | {:>10.1} | {:>+8.1}% | {:>6.2} ms | {:>6.2} ms | {:>6.1} KiB | {:>6.1} KiB",
                mn.name,
                mn.tm.total_ms,
                mz.tm.total_ms,
                ovh,
                mn.verify_ms,
                mz.verify_ms,
                mn.proof_kib,
                mz.proof_kib,
            );
        }
    }
}
