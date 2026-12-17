//! Standardized CPU-only RISC Zero v3.2.0 benchmark host emitting Stage B CSV lines.

use std::time::Instant;

use risc0_binfmt::ProgramBinary;
use risc0_zkos_v1compat::V1COMPAT_ELF;
use risc0_zkvm::{compute_image_id, default_prover, ExecutorEnv, ProverOpts};

const USER_ELF: &[u8] =
    include_bytes!("../../guest/target/riscv32im-risc0-zkvm-elf/release/risc0_bench_guest");
const CSV_HEADER: &str = "system,tier,workload,scale,units,hash,security_bits,zk_mode,threads,commit_ms,prove_ms,verify_ms,proof_bytes,peak_rss_mib,throughput_unit,throughput_val";

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Composite,
    Succinct,
}

impl Mode {
    fn as_str(self) -> &'static str {
        match self {
            Mode::Composite => "composite",
            Mode::Succinct => "succinct",
        }
    }
}

struct Cli {
    workload: String,
    scale: Option<usize>,
    mode: Mode,
    threads: Option<usize>,
    print_header: bool,
}

fn parse_cli() -> Cli {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut workload = None;
    let mut scale = None;
    let mut mode = Mode::Composite;
    let mut threads = None;
    let mut print_header = true;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--workload" => {
                i += 1;
                workload = Some(args[i].clone());
            }
            "--scale" => {
                i += 1;
                scale = Some(args[i].parse().expect("invalid --scale"));
            }
            "--mode" => {
                i += 1;
                mode = match args[i].as_str() {
                    "composite" => Mode::Composite,
                    "succinct" => Mode::Succinct,
                    other => panic!("invalid --mode: {other}"),
                };
            }
            "--threads" => {
                i += 1;
                threads = Some(args[i].parse().expect("invalid --threads"));
            }
            "--no-header" => {
                print_header = false;
            }
            other => panic!("unknown arg: {other}"),
        }
        i += 1;
    }

    Cli {
        workload: workload.expect("--workload is required"),
        scale,
        mode,
        threads,
        print_header,
    }
}

fn map_workload(
    name: &str,
    scale: Option<usize>,
) -> (u32, u32, &'static str, usize, &'static str, &'static str) {
    match name {
        "sha256_precompile" => {
            let s = scale.unwrap_or(64);
            (0, s as u32, "tier2_hash", s, "blocks", "blocks/s")
        }
        "keccak_precompile" => {
            let s = scale.unwrap_or(16);
            (1, s as u32, "tier2_hash", s, "perms", "perms/s")
        }
        "fibonacci" => {
            let s = scale.unwrap_or(65536);
            let iters = ((s.saturating_sub(32)) / 5).max(1) as u32;
            (2, iters, "tier2_arith", s, "cycles", "Mcyc/s")
        }
        "erc20-mixed-block" => {
            let s = scale.unwrap_or(65536);
            let iters = ((s.saturating_sub(128)) / 28).max(1) as u32;
            (3, iters, "tier3_vm", s, "cycles", "Mcyc/s")
        }
        "stream-copy" => {
            let s = scale.unwrap_or(65536);
            let iters = ((s.saturating_sub(64)) / 9).max(1) as u32;
            (4, iters, "tier3_vm", s, "cycles", "Mcyc/s")
        }
        "hot-cell-inc" => {
            let s = scale.unwrap_or(65536);
            let iters = ((s.saturating_sub(64)) / 5).max(1) as u32;
            (5, iters, "tier3_vm", s, "cycles", "Mcyc/s")
        }
        "hint_commit_zk" => {
            let s = scale.unwrap_or(32);
            (6, 1, "tier3_vm", s, "cycles", "Mcyc/s")
        }
        other => panic!("unknown workload: {other}"),
    }
}

fn main() {
    let cli = parse_cli();
    if let Some(t) = cli.threads {
        std::env::set_var("RAYON_NUM_THREADS", t.to_string());
        let _ = rayon::ThreadPoolBuilder::new().num_threads(t).build_global();
    }
    std::env::set_var("RISC0_PROVER", "local");
    let threads = rayon::current_num_threads();

    if cli.print_header {
        println!("{CSV_HEADER}");
    }

    let (wid, param, tier, scale, units, throughput_unit) =
        map_workload(&cli.workload, cli.scale);

    let elf = ProgramBinary::new(USER_ELF, V1COMPAT_ELF).encode();
    let image_id = compute_image_id(&elf).expect("compute_image_id failed");

    let mut env_builder = ExecutorEnv::builder();
    env_builder.write(&wid).unwrap().write(&param).unwrap();
    if wid == 6 {
        env_builder.write(&0xdead_beef_cafe_babeu64).unwrap();
    }
    let env = env_builder.build().unwrap();

    let opts = match cli.mode {
        Mode::Composite => ProverOpts::composite(),
        Mode::Succinct => ProverOpts::succinct(),
    };

    let prover = default_prover();
    let tp = Instant::now();
    let prove_info = prover
        .prove_with_opts(env, &elf, &opts)
        .expect("RISC Zero prove_with_opts failed");
    let prove_ms = tp.elapsed().as_secs_f64() * 1e3;

    eprintln!(
        "CYCLES:risc0,{},{},{},{}",
        cli.workload,
        scale,
        cli.mode.as_str(),
        prove_info.stats.total_cycles
    );

    let receipt = prove_info.receipt;
    let mut v_best_ms = f64::INFINITY;
    for _ in 0..3 {
        let tv = Instant::now();
        receipt.verify(image_id).expect("RISC Zero verify failed");
        v_best_ms = v_best_ms.min(tv.elapsed().as_secs_f64() * 1e3);
    }

    let proof_bytes = bincode::serialized_size(&receipt).unwrap_or(0) as usize;
    let throughput_val = match throughput_unit {
        "blocks/s" | "perms/s" => (scale as f64) / (prove_ms / 1000.0),
        _ => (scale as f64) / 1e6 / (prove_ms / 1000.0),
    };

    println!(
        "risc0,{tier},{},{scale},{units},babybear_poseidon2,100,{},{threads},0.000,{prove_ms:.3},{v_best_ms:.3},{proof_bytes},0.00,{throughput_unit},{throughput_val:.4}",
        cli.workload,
        cli.mode.as_str(),
    );
}
