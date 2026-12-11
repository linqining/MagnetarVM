//! Verify a proof saved by `paper_unified_bench` (`MAGNETAR_SAVE_PROOF`).
//!
//! Same trace/statement derivation as the bench, so `ADDS`, `WIDTH` and
//! `TRACE_SHOUT` must match the proving run. This exists so a verification can
//! be retried (or run under a looser memory cap) without re-proving for hours.

use std::time::Instant;

use magnetar_executor::execute;
use magnetar_runtime::{
    program_hash, trace_digest, verify_native_unified, Statement, UnifiedTraceProof,
};
use magnetar_spec::{Instruction, MachineConfig, Op, ProgramImage};

fn width() -> usize {
    std::env::var("WIDTH")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(64)
}

fn main() {
    let adds = std::env::var("ADDS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .expect("ADDS");
    let path = std::env::var("MAGNETAR_LOAD_PROOF").expect("MAGNETAR_LOAD_PROOF");
    let mut rom = Vec::new();
    for index in 0..adds {
        rom.push(
            Instruction {
                op: Op::Addi,
                rd: 1,
                rs1: 1,
                rs2: 0,
                imm: index as i64 + 1,
                shamt: 0,
            }
            .encode(),
        );
    }
    rom.push(Instruction::new(Op::Ecall).encode());
    let program = ProgramImage::new(0x1000, rom);
    let config = MachineConfig {
        entry: 0x1000,
        rom_base: 0x1000,
        ram_base: 0x1000_0000,
        ram_size: 0x100,
        stack_top: 0x1000_0100,
        max_cycles: 10_000_000,
    };
    let trace = execute(&program, config).expect("trace");
    let use_trace_shout = std::env::var_os("TRACE_SHOUT").is_some();
    let trace_claim_root = if use_trace_shout {
        magnetar_runtime::claim_table::statement_claim_root(&trace)
    } else {
        magnetar_runtime::paper_statement_claim_root(&trace, width())
    };
    let statement = Statement {
        program_hash: program_hash(&program),
        rom: trace.rom.clone(),
        trace_commitment: trace_digest(&trace),
        trace_claim_root,
        access_statement_digest: magnetar_runtime::statement_access_digest(&trace),
        config: trace.config.clone(),
        initial_state: trace.initial_state.clone(),
        initial_ram: trace.initial_ram.clone(),
        final_state: trace.final_state.clone(),
        trace_len: trace.len() as u64,
        output: trace.io_output.clone(),
        input: trace.io_input.clone(),
        halted: trace.halted,
        exit_code: trace.exit_code,
    };
    let bytes = std::fs::read(&path).expect("read saved proof");
    eprintln!("loaded {} B from {path}", bytes.len());
    let proof: UnifiedTraceProof = bincode::deserialize(&bytes).expect("deserialize proof");
    let no_claim = std::env::var_os("NO_CLAIM").is_some();

    let started = Instant::now();
    let result = if no_claim {
        magnetar_runtime::verify_unified_trace(&trace, &proof, width())
    } else {
        verify_native_unified(&statement, &proof, width())
    };
    let verify = started.elapsed();
    match result {
        Ok(()) => {
            let peak = magnetar_testkit::peak_rss_bytes().unwrap_or(0);
            println!(
                "verify-saved: ACCEPTED in {verify:?}, peak {:.2} GiB, proof {} B",
                peak as f64 / (1024.0 * 1024.0 * 1024.0),
                bytes.len()
            );
        }
        Err(error) => {
            eprintln!("verify-saved: rejected: {error}");
            std::process::exit(1);
        }
    }
}
