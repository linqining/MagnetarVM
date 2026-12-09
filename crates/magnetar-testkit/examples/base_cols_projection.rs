//! Projection for the `base_cols` split (`docs/BASE_COLS_REDESIGN.md`).
//!
//! Only the classes the dynamic selected path can actually produce are used
//! (`ALU`, `Branch`, `Memory`); the split design's other classes are listed for
//! completeness but a trace that used them would not reach this path.
//!
//! For each mix it reports the union `base_cols` the shipped layout pays, the
//! per-class split it would pay, and the resulting selected-witness message and
//! rate-1/4 codeword at `2^20` and `2^22`.

use magnetar_runtime::simd_dual;

const ALU: u8 = 1;
const BRANCH: u8 = 2;
const MEMORY: u8 = 4;
const JUMP: u8 = 128;

/// Column counts of the **step-2 shape**: one shared chain segment (the union
/// row's tail: PC chain, selectors, AND/raw-next columns) plus one segment per
/// class, each padded to a power of two per cycle.
fn step2_shape(mix: &[(u8, usize)]) -> (u8, usize, usize) {
    let mask = mix.iter().fold(0u8, |acc, (class, _)| acc | *class);
    let layout = simd_dual::class_column_layout(mask, 64).expect("layout");
    let tail_cols = layout.tail.1;
    let mut cells = 0usize;
    for (index, (_, count)) in mix.iter().enumerate() {
        let (_, _, class_cols) = layout.classes[index];
        cells += count.next_power_of_two().max(2) * class_cols;
    }
    cells += mix.iter().map(|(_, count)| *count).sum::<usize>() * tail_cols;
    (mask, tail_cols, cells)
}

fn report(name: &str, mix: &[(u8, usize)]) {
    let total: usize = mix.iter().map(|(_, count)| count).sum();
    // The union row is one row over every class in the mix: ask the runtime for
    // its exact variable count (it also contains the shared PC-chain parts).
    let mask = mix.iter().fold(0u8, |acc, (class, _)| acc | *class);
    let union_vars = simd_dual::mixed_row_relation_vars(mask, 64).expect("union vars");
    let union_cols = (union_vars + 1).next_power_of_two();
    let (_mask2, tail_cols, split_cells) = step2_shape(mix);
    let union_cells = total * union_cols;
    let ratio = union_cells as f64 / split_cells as f64;
    println!("{name}\n  union_vars={union_vars} union_cols={union_cols} chain_cols={tail_cols} union_cells={union_cells} split_cells={split_cells} ratio={ratio:.2}x");
    // Selected witness: bits -> /128 field elements -> x16 B; codeword is 4x at
    // rate 1/4.
    for log_cycles in [20usize, 22] {
        let scale = (1usize << log_cycles) as f64 / total as f64;
        let msg_union = union_cells as f64 * scale / 128.0 * 16.0 / 1073741824.0;
        let msg_split = split_cells as f64 * scale / 128.0 * 16.0 / 1073741824.0;
        println!(
            "  2^{log_cycles}: message {msg_union:.2} -> {msg_split:.2} GiB | codeword(1/4) {:.2} -> {:.2} GiB",
            msg_union * 4.0,
            msg_split * 4.0
        );
    }
}

fn main() {
    // Real mixes: `adds` from the paper bench at 2^18, `arith_memory` from
    // `magnetar-testkit::arith_memory_program`.
    // The real mask the shipped adds bench derives is ALU | JUMP (129), with a
    // single terminating cycle (measured: `geom: base_cols=8192`).
    report("adds 2^18 (ALU + 1 Jump cycle)", &[(ALU, 262_143), (JUMP, 1)]);
    report("adds 2^20 (ALU + 1 Jump cycle)", &[(ALU, 1_048_575), (JUMP, 1)]);
    report("arith_memory (ALU 40, Branch 4, Memory 8)", &[(ALU, 40), (BRANCH, 4), (MEMORY, 8)]);

    // Reachable mixes at 2^20, as a sensitivity table. The paper's workloads are
    // not in this repository, so these are parameterised, not measured.
    let cycles = 1_048_576usize;
    for (alu, branch, memory) in [
        (999, 0, 1),
        (95, 0, 5),
        (80, 3, 17),
        (60, 10, 30),
        (34, 33, 33),
    ] {
        let mix = [
            (ALU, cycles * alu / 1000),
            (BRANCH, cycles * branch / 1000),
            (MEMORY, cycles * memory / 1000),
        ];
        report(&format!("2^20 mix ALU {alu} / Branch {branch} / Memory {memory}"), &mix);
    }
}
