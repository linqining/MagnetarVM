//! End-to-end Magnetar RV64I zkVM benchmark: proving time, per-stage breakdown,
//! throughput (M cycles/s), proof size, statement-only verify time, and peak RSS!
//!
//! Usage:
//!   RUSTFLAGS="-C target-cpu=native" cargo run --release -p magnetar-fast --example bench_magnetar --offline -- [log_cycles] [workload]
//!
//! Examples:
//!   ... -- 16            # runs all 5 workloads at 2^16 cycles
//!   ... -- 16 erc20      # runs erc20-mixed-block at 2^16 cycles

use magnetar_fast::magnetar::{prove_magnetar, verify_magnetar};
use magnetar_fast::mosaic::warm_up_ring_switch;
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

fn run_one(w: Workload, target_cycles: usize) {
    let r1cs = build_dual_cpu_r1cs(w.rom.rom_base, w.rom.ram_base);
    let t_exec = Instant::now();
    let trace = execute_compact(&w.rom, &w.initial_ram_bytes, target_cycles)
        .expect("RV64I execution failed");
    let exec_ms = t_exec.elapsed().as_secs_f64() * 1e3;
    let executed = trace.executed_cycles;
    let initial_ram = trace.initial_ram.clone();

    let (proof, tm) = prove_magnetar(&w.rom, trace, Some(&r1cs)).expect("proving failed");

    // Measure statement-only verification (average of 3 runs after warm-up)
    let mut v_best_ms = f64::INFINITY;
    for _ in 0..3 {
        let tv = Instant::now();
        verify_magnetar(&w.rom, &initial_ram, &proof, Some(&r1cs))
            .expect("statement-only verification failed");
        let ms = tv.elapsed().as_secs_f64() * 1e3;
        if ms < v_best_ms {
            v_best_ms = ms;
        }
    }

    let proof_kib = proof.serialized_size() as f64 / 1024.0;
    let mcyc_s = (target_cycles as f64 / 1e6) / (tm.total_ms / 1e3);
    let rss_mib = peak_rss_mib();

    println!(
        "{:<18} | 2^{:<2} (exec {:>7}, {:>5.1}ms) | prove {:>7.1} ms ({:>5.2} Mcyc/s) | verify {:>5.2} ms | proof {:>6.1} KiB | peak RSS {:>7.1} MiB ({:.2} GiB)",
        w.name,
        target_cycles.trailing_zeros(),
        executed,
        exec_ms,
        tm.total_ms,
        mcyc_s,
        v_best_ms,
        proof_kib,
        rss_mib,
        rss_mib / 1024.0,
    );
    println!(
        "   breakdown (ms): pack={:.1}  commit={:.1}  vs={:.1}  reg={:.1}  ram={:.1}  routers={:.1}  shout={:.1}  mosaic_open={:.1}",
        tm.pack_ms,
        tm.commit_ms,
        tm.virtual_spartan_ms,
        tm.reg_twist_ms,
        tm.ram_twist_ms,
        tm.routers_ms,
        tm.bytecode_shout_ms,
        tm.mosaic_open_ms,
    );
}

fn main() {
    warm_up_ring_switch();
    let args: Vec<String> = std::env::args().collect();
    let log_cycles: usize = args
        .get(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(16);
    let filter = args.get(2).map(|s| s.as_str()).unwrap_or("all");
    let target_cycles = 1usize << log_cycles;
    let ram_addr_bits = 16usize;

    println!(
        "=== Magnetar-Fast End-to-End RV64I zkVM Benchmark (2^{log_cycles} = {target_cycles} cycles, 120-bit UDR SHA-256) ==="
    );

    let all: Vec<(&str, fn(usize, usize) -> Workload)> = vec![
        ("erc20", workload_erc20_mixed_block),
        ("fib", workload_fibonacci),
        ("hot", workload_hot_cell_increment),
        ("stream", workload_stream_copy),
        ("sha256", workload_sha256_mix),
    ];

    for (key, builder) in all {
        if filter == "all" || filter == key {
            run_one(builder(target_cycles, ram_addr_bits), target_cycles);
        }
    }
}
