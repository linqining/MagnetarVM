//! Cycle profiler CLI for RV64 ELF64 binaries and built-in Magnetar workloads.
//!
//! Usage:
//!   RUSTFLAGS="-C target-cpu=native" cargo run --release -p magnetar-fast --example profile_guest --offline -- [options]
//!
//! Options:
//!   --elf <path>        Load and profile a statically linked EM_RISCV ELF64 binary
//!   --ram-bits <N>      RAM word address bits (multiple of 4, default 16)
//!   --max-cycles <N>    Execution cycle limit (default 4194304 = 2^22)
//!   --target <N>        Target cycles for built-in workloads (default 65536 = 2^16)
//!   --tput <Mcyc/s>     Calibrated proving throughput (default 1.40)
//!   --flamegraph        Print FlameGraph folded stack lines instead of table

use magnetar_fast::elf::load_elf64_riscv;
use magnetar_fast::profiler::{
    profile_execution_sparse, DEFAULT_THROUGHPUT_MCYC_PER_SEC,
};
use magnetar_fast::workloads::{
    workload_erc20_mixed_block, workload_fibonacci, workload_hot_cell_increment,
    workload_sha256_mix, workload_stream_copy, Workload,
};
use std::process;

fn print_help() {
    eprintln!("Usage: profile_guest [--elf <path>] [--ram-bits <N>] [--max-cycles <N>] [--target <N>] [--tput <Mcyc/s>] [--flamegraph]");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut elf_path: Option<String> = None;
    let mut ram_bits: usize = 16;
    let mut max_cycles: usize = 1 << 22;
    let mut target_cycles: usize = 1 << 16;
    let mut tput: f64 = DEFAULT_THROUGHPUT_MCYC_PER_SEC;
    let mut flamegraph = false;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--elf" => {
                i += 1;
                elf_path = args.get(i).cloned();
            }
            "--ram-bits" => {
                i += 1;
                ram_bits = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| {
                    eprintln!("invalid --ram-bits");
                    process::exit(2);
                });
            }
            "--max-cycles" => {
                i += 1;
                max_cycles = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| {
                    eprintln!("invalid --max-cycles");
                    process::exit(2);
                });
            }
            "--target" => {
                i += 1;
                target_cycles = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| {
                    eprintln!("invalid --target");
                    process::exit(2);
                });
            }
            "--tput" => {
                i += 1;
                tput = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| {
                    eprintln!("invalid --tput");
                    process::exit(2);
                });
            }
            "--flamegraph" => {
                flamegraph = true;
            }
            "-h" | "--help" => {
                print_help();
                return;
            }
            other => {
                eprintln!("unknown argument: {other}");
                print_help();
                process::exit(2);
            }
        }
        i += 1;
    }

    if let Some(path) = elf_path {
        let bytes = std::fs::read(&path).unwrap_or_else(|e| {
            eprintln!("failed to read {path}: {e}");
            process::exit(1);
        });
        let loaded = load_elf64_riscv(&bytes, ram_bits).unwrap_or_else(|e| {
            eprintln!("failed to parse ELF64 {path}: {e}");
            process::exit(1);
        });
        let rom = loaded.preprocess().unwrap_or_else(|e| {
            eprintln!("failed to preprocess ROM: {e}");
            process::exit(1);
        });
        let segs: Vec<(u64, &[u8])> = loaded
            .data_segments
            .iter()
            .map(|s| (s.vaddr, s.data.as_slice()))
            .collect();
        let prof = profile_execution_sparse(&rom, &segs, &loaded.symbols, max_cycles, tput)
            .unwrap_or_else(|e| {
                eprintln!("profiling failed: {e}");
                process::exit(1);
            });
        if flamegraph {
            print!("{}", prof.render_folded_stacks());
        } else {
            println!("ELF: {path} (symbols: {})", loaded.symbols.len());
            print!("{}", prof.render_table());
        }
        return;
    }

    let builders: [fn(usize, usize) -> Workload; 5] = [
        workload_erc20_mixed_block,
        workload_fibonacci,
        workload_hot_cell_increment,
        workload_stream_copy,
        workload_sha256_mix,
    ];
    for b in builders {
        let w = b(target_cycles, ram_bits);
        let segs: Vec<(u64, &[u8])> = if w.initial_ram_bytes.is_empty() {
            vec![]
        } else {
            vec![(w.rom.ram_base, w.initial_ram_bytes.as_slice())]
        };
        let prof = profile_execution_sparse(&w.rom, &segs, &[], target_cycles, tput)
            .expect("workload profile failed");
        println!("Workload: {}", w.name);
        println!("{}", prof.render_table());
    }
}
