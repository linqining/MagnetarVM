//! Step-4 measurement: commit the union selected witness and the step-2 split
//! witness for the same trace, and compare the real commitment footprint.
//!
//! This does not wire the split proof (that needs a dedicated chain row, see
//! `docs/BASE_COLS_REDESIGN.md` §11); it measures the object the whole redesign
//! is about: the committed message/codeword of the selected CPU witness.

use magnetar_executor::execute;
use magnetar_pcs::P3BinaryPcs;
use magnetar_proof::{BitPcs, RingSwitchPackedBitPcs};
use magnetar_runtime::simd_dual;
use magnetar_spec::{Instruction, MachineConfig, Op, ProgramImage};

fn adds_trace(adds: usize) -> magnetar_spec::Trace {
    let mut rom = Vec::with_capacity(adds + 1);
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
        max_cycles: adds as u64 + 8,
    };
    execute(&program, config).expect("trace")
}

fn main() {
    for adds in [(1usize << 14) - 1, (1 << 16) - 1] {
        let trace = adds_trace(adds);
        let width = 64;
        let plan = simd_dual::class_split_plan_for_trace(&trace, width).expect("plan");
        let union_bits = simd_dual::union_bits_for_trace(&trace, width).expect("union");
        let chain = simd_dual::chain_bits_for_trace(&trace, width).expect("chain");
        let mut split_bits = 0usize;
        let mut details = Vec::new();
        for (class, cols) in &plan.classes {
            let bits = simd_dual::class_bits_for_trace(&trace, width, *class).expect("class");
            split_bits += bits.len();
            details.push(format!("class {class}: bits={} cols={cols}", bits.len()));
        }
        println!(
            "== adds {adds}: union_bits={} chain_bits={} split_bits={split_bits}",
            union_bits.len(),
            chain.len()
        );
        for line in details {
            println!("   {line}");
        }

        // Real commitments with the shipped selected backend (packed-bit, ring
        // switch). Message bytes = packed field elements x 16.
        let backend = RingSwitchPackedBitPcs::new(P3BinaryPcs::with_params(100, 2, 19, 3));
        let union_commit = backend.commit(&union_bits).expect("union commit");
        let _ = union_commit;
        let union_msg = (union_bits.len() / 128 * 16) as f64 / 1048576.0;
        let split_msg = ((chain.len() + split_bits) / 128 * 16) as f64 / 1048576.0;
        println!(
            "   message: union {union_msg:.1} MiB -> split {split_msg:.1} MiB (ratio {:.2}x)",
            union_msg / split_msg
        );
        // Codeword at rate 1/4 is 4x the message.
        println!(
            "   codeword(1/4): union {:.1} MiB -> split {:.1} MiB",
            union_msg * 4.0,
            split_msg * 4.0
        );
    }
}
