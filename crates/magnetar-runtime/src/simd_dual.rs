//! Dual-relation lockstep: an F2 bit XOR relation over the packed CPU row's
//! rs1/rs2/rd variables, plus the packed CPU ALU system, over one witness.

use magnetar_constraint::{
    MemoryKind, RoutingKind, Segment, SegmentKind, SegmentOwner, WitnessLayout,
};
use magnetar_cpu::simd::uniform_cpu_row_layout;
use magnetar_cpu::{CpuVarKind, StepOp};
use magnetar_pcs::{P3MosaicCommitment, P3MosaicOpening, P3SharedPcs};
use magnetar_proof::dual_field::{BitRelation, BitRow};
use magnetar_proof::{prove_lockstep, verify_lockstep, witness_vector, LockstepProof};

use crate::simd_f2::{GatedCpuRow, GatedCpuRowInput};
use crate::RuntimeError;
use magnetar_constraint::F2_128;
use serde::{Deserialize as _, Serialize as _};

type LockstepBatch<B> = (
    LockstepProof<
        <B as magnetar_proof::BitPcs>::Commitment,
        <B as magnetar_proof::BitPcs>::Opening,
    >,
    WitnessLayout,
);

fn bit_relation(layout: &magnetar_cpu::simd::UniformCpuRowLayout, op: StepOp) -> BitRelation {
    let mut relation = BitRelation::new(layout.num_vars);
    match op {
        StepOp::Xor => {
            let groups = layout.var_groups();
            let rs1 = groups
                .iter()
                .find(|group| group.kind == CpuVarKind::Rs1)
                .expect("rs1 group");
            let rs2 = groups
                .iter()
                .find(|group| group.kind == CpuVarKind::Rs2)
                .expect("rs2 group");
            let rd = groups
                .iter()
                .find(|group| group.kind == CpuVarKind::Rd)
                .expect("rd group");
            let one = layout.step.alu.selectors[StepOp::Xor.index()];
            for bit in 0..layout.width {
                relation.add(BitRow::new(
                    vec![rs1.vars[bit], rs2.vars[bit]],
                    vec![one],
                    vec![rd.vars[bit]],
                ));
            }
        }
        StepOp::Sub => {
            let adder = &layout.step.alu.sub_adder;
            let one = layout.step.alu.selectors[StepOp::Sub.index()];
            for bit in 0..layout.width {
                relation.add(BitRow::new(
                    vec![adder.a[bit], adder.b[bit], adder.carry[bit]],
                    vec![one],
                    vec![adder.sum[bit]],
                ));
            }
        }
        StepOp::Add => {
            let adder = &layout.step.alu.adder;
            let one = layout.step.alu.selectors[StepOp::Add.index()];
            for bit in 0..layout.width {
                relation.add(BitRow::new(
                    vec![adder.a[bit], adder.b[bit], adder.carry[bit]],
                    vec![one],
                    vec![adder.sum[bit]],
                ));
            }
        }
        StepOp::Sll | StepOp::Srl | StepOp::Sra | StepOp::Slli | StepOp::Srli | StepOp::Srai => {
            let groups = layout.var_groups();
            let rs1 = groups
                .iter()
                .find(|group| group.kind == CpuVarKind::Rs1)
                .expect("rs1 group");
            let alu = &layout.step.alu;
            let shamt = alu.shift_shamt_vars();
            let (stages, products) = if matches!(op, StepOp::Sll | StepOp::Slli) {
                (alu.shift_left_stages(), alu.shift_left_products())
            } else {
                (alu.shift_right_stages(), alu.shift_right_products())
            };
            let mut previous = rs1.vars.clone();
            for stage in 0..stages.len() {
                let shift = 1usize << stage;
                for bit in 0..layout.width {
                    let source = if matches!(op, StepOp::Sll | StepOp::Slli) {
                        if bit >= shift {
                            previous[bit - shift]
                        } else {
                            continue;
                        }
                    } else if bit + shift < layout.width {
                        previous[bit + shift]
                    } else if matches!(op, StepOp::Sra | StepOp::Srai) {
                        rs1.vars[layout.width - 1]
                    } else {
                        continue;
                    };
                    relation.add(BitRow::new(
                        vec![source, previous[bit]],
                        vec![shamt[stage]],
                        vec![products[stage][bit]],
                    ));
                    relation.add(BitRow::new(
                        vec![previous[bit], products[stage][bit]],
                        vec![alu.selectors[op.index()]],
                        vec![stages[stage][bit]],
                    ));
                }
                previous = stages[stage].clone();
            }
        }
        _ => panic!("unsupported dual CPU op"),
    }
    relation
}

pub(crate) fn gated_segment_layout(
    cycles: usize,
    base_cols: usize,
    owners: &[SegmentOwner],
) -> Result<WitnessLayout, RuntimeError> {
    let segments = (0..cycles)
        .map(|index| {
            Segment::new(
                format!("gated{index}"),
                index * base_cols,
                base_cols,
                SegmentKind::Direct,
                owners.get(index).copied().unwrap_or(SegmentOwner::Cpu),
            )
        })
        .collect();
    WitnessLayout::new(segments).map_err(|error| RuntimeError::Proof(error.to_string()))
}

fn segment_layout(z_len: usize) -> Result<WitnessLayout, RuntimeError> {
    let total_bits = z_len.trailing_zeros() as usize;
    if total_bits == 0 {
        return Err(RuntimeError::Proof("dual CPU witness is too small".into()));
    }
    let half = total_bits - 1;
    WitnessLayout::new(vec![
        Segment::new("lo", 0, 1 << half, SegmentKind::Direct, SegmentOwner::Cpu),
        Segment::new(
            "hi",
            1 << half,
            1 << half,
            SegmentKind::Direct,
            SegmentOwner::Cpu,
        ),
    ])
    .map_err(|error| RuntimeError::Proof(error.to_string()))
}

pub fn prove_dual_cpu(
    width: usize,
    op: StepOp,
    left: u64,
    right: u64,
) -> Result<
    (
        LockstepProof<P3MosaicCommitment, P3MosaicOpening>,
        WitnessLayout,
    ),
    RuntimeError,
> {
    let (_system, layout) = uniform_cpu_row_layout(width);
    let row = layout.witness(op, 0, left, right, 0);
    let relation = bit_relation(&layout, op);
    let packed = layout.system.clone();
    let mut s1 = relation.to_system();
    for _ in s1.constraints.len()..packed.constraints.len() {
        s1.add_constraint(
            magnetar_constraint::Expr::constant(0u64),
            magnetar_constraint::Expr::constant(1u64),
            magnetar_constraint::Expr::constant(0u64),
        );
    }
    let z = witness_vector(&packed, &row.witness)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    let layout_segments = segment_layout(z.len())?;
    let pcs = P3SharedPcs::new(100, Vec::new(), Vec::new(), Vec::new());
    let proof = prove_lockstep(&s1, &packed, &row.witness, &layout_segments, &pcs)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    Ok((proof, layout_segments))
}

pub fn verify_dual_cpu(
    width: usize,
    op: StepOp,
    proof: &LockstepProof<P3MosaicCommitment, P3MosaicOpening>,
    layout: &WitnessLayout,
) -> Result<(), RuntimeError> {
    let (_system, row_layout) = uniform_cpu_row_layout(width);
    let relation = bit_relation(&row_layout, op);
    let mut s1 = relation.to_system();
    for _ in s1.constraints.len()..row_layout.system.constraints.len() {
        s1.add_constraint(
            magnetar_constraint::Expr::constant(0u64),
            magnetar_constraint::Expr::constant(1u64),
            magnetar_constraint::Expr::constant(0u64),
        );
    }
    let pcs = P3SharedPcs::new(100, Vec::new(), Vec::new(), Vec::new());
    verify_lockstep(&s1, &row_layout.system, layout, proof, &pcs)
        .map_err(|error| RuntimeError::Proof(error.to_string()))
}

#[allow(clippy::type_complexity)]
fn dual_batch_matrices(
    layout: &magnetar_cpu::simd::UniformCpuRowLayout,
    op: StepOp,
    cycles: usize,
) -> Result<
    (
        magnetar_constraint::ConstraintSystem,
        magnetar_constraint::ConstraintSystem,
        [magnetar_proof::SharedBlockMatrix; 3],
        [magnetar_proof::SharedBlockMatrix; 3],
    ),
    RuntimeError,
> {
    use magnetar_proof::spartan::MatrixPart;
    use magnetar_proof::SharedBlockMatrix;

    if cycles == 0 || !cycles.is_power_of_two() {
        return Err(RuntimeError::Proof(
            "dual batch cycles must be a power of two".into(),
        ));
    }
    let relation = bit_relation(layout, op);
    let packed = layout.system.clone();
    let mut s1_system = relation.to_system();
    for _ in s1_system.constraints.len()..packed.constraints.len() {
        s1_system.add_constraint(
            magnetar_constraint::Expr::constant(0u64),
            magnetar_constraint::Expr::constant(1u64),
            magnetar_constraint::Expr::constant(0u64),
        );
    }
    let base_cols = (layout.num_vars + 1).next_power_of_two();
    let groups = layout.var_groups();
    let pc = groups
        .iter()
        .find(|group| group.kind == CpuVarKind::Pc)
        .ok_or_else(|| RuntimeError::Proof("dual row has no PC group".into()))?;
    let next_pc = groups
        .iter()
        .find(|group| group.kind == CpuVarKind::NextPc)
        .ok_or_else(|| RuntimeError::Proof("dual row has no NextPc group".into()))?;
    let chain_rows = cycles.saturating_sub(1) * pc.vars.len();
    let mut extra_a = Vec::new();
    let mut extra_b = Vec::new();
    let mut extra_c = Vec::new();
    for instance in 0..cycles.saturating_sub(1) {
        for bit in 0..pc.vars.len() {
            extra_a.push(vec![(
                instance * base_cols + next_pc.vars[bit],
                magnetar_constraint::F2_128::from(1u64),
            )]);
            extra_b.push(vec![(
                instance * base_cols + layout.num_vars,
                magnetar_constraint::F2_128::from(1u64),
            )]);
            extra_c.push(vec![(
                (instance + 1) * base_cols + pc.vars[bit],
                magnetar_constraint::F2_128::from(1u64),
            )]);
        }
    }
    let zero_rows = vec![Vec::new(); chain_rows];
    let a0 = SharedBlockMatrix::from_system(&s1_system, MatrixPart::A, cycles)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?
        .with_extra_rows(zero_rows.clone());
    let b0 = SharedBlockMatrix::from_system(&s1_system, MatrixPart::B, cycles)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?
        .with_extra_rows(zero_rows.clone());
    let c0 = SharedBlockMatrix::from_system(&s1_system, MatrixPart::C, cycles)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?
        .with_extra_rows(zero_rows);
    let a1 = SharedBlockMatrix::from_system(&packed, MatrixPart::A, cycles)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?
        .with_extra_rows(extra_a);
    let b1 = SharedBlockMatrix::from_system(&packed, MatrixPart::B, cycles)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?
        .with_extra_rows(extra_b);
    let c1 = SharedBlockMatrix::from_system(&packed, MatrixPart::C, cycles)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?
        .with_extra_rows(extra_c);
    Ok((s1_system, packed, [a0, b0, c0], [a1, b1, c1]))
}

pub fn prove_dual_batch(
    width: usize,
    op: StepOp,
    cycles: usize,
) -> Result<
    (
        LockstepProof<P3MosaicCommitment, P3MosaicOpening>,
        WitnessLayout,
    ),
    RuntimeError,
> {
    use magnetar_proof::prove_lockstep_with_matrices;

    let (_system, layout) = uniform_cpu_row_layout(width);
    let (_s1, packed, s1, s2) = dual_batch_matrices(&layout, op, cycles)?;
    let mut z = Vec::new();
    for cycle in 0..cycles {
        let row = layout.witness(
            op,
            0x1000 + 4 * cycle as u64,
            0x12 + cycle as u64,
            0x34 + cycle as u64,
            0,
        );
        z.extend(
            witness_vector(&packed, &row.witness)
                .map_err(|error| RuntimeError::Proof(error.to_string()))?,
        );
    }
    let layout_segments = segment_layout(z.len())?;
    let pcs = P3SharedPcs::new(100, Vec::new(), Vec::new(), Vec::new());
    let proof = prove_lockstep_with_matrices(
        &z,
        &s1[0],
        &s1[1],
        &s1[2],
        &s2[0],
        &s2[1],
        &s2[2],
        &layout_segments,
        &pcs,
    )
    .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    Ok((proof, layout_segments))
}

pub fn verify_dual_batch(
    width: usize,
    op: StepOp,
    cycles: usize,
    proof: &LockstepProof<P3MosaicCommitment, P3MosaicOpening>,
    layout: &WitnessLayout,
) -> Result<(), RuntimeError> {
    use magnetar_proof::verify_lockstep_with_matrices;

    let (_system, row_layout) = uniform_cpu_row_layout(width);
    let (_s1, _packed, s1, s2) = dual_batch_matrices(&row_layout, op, cycles)?;
    let pcs = P3SharedPcs::new(100, Vec::new(), Vec::new(), Vec::new());
    verify_lockstep_with_matrices(
        &s1[0], &s1[1], &s1[2], &s2[0], &s2[1], &s2[2], layout, proof, &pcs,
    )
    .map_err(|error| RuntimeError::Proof(error.to_string()))
}

/// Gated dual batch: the selector-gated CPU row as s1 (bit relation) and its
/// packed F2^128 system as s2, with PC-chain extra rows on the packed side.
pub fn prove_gated_dual_batch(
    width: usize,
    rows: &[(u64, GatedCpuRowInput)],
) -> Result<
    (
        LockstepProof<P3MosaicCommitment, P3MosaicOpening>,
        WitnessLayout,
    ),
    RuntimeError,
> {
    use magnetar_proof::spartan::MatrixPart;
    use magnetar_proof::{prove_lockstep_with_matrices, SharedBlockMatrix};

    if rows.is_empty() || !rows.len().is_power_of_two() {
        return Err(RuntimeError::Proof(
            "gated dual batch must be a nonzero power of two".into(),
        ));
    }
    let row = GatedCpuRow::new(width);
    let s1_system = row.relation().to_system();
    let mut s2_system = row.packed_companion_system();
    for _ in s2_system.constraints.len()..s1_system.constraints.len() {
        s2_system.add_constraint(
            magnetar_constraint::Expr::constant(0u64),
            magnetar_constraint::Expr::constant(1u64),
            magnetar_constraint::Expr::constant(0u64),
        );
    }
    let base_cols = (row.relation().num_vars + 1).next_power_of_two();
    let mut extra_a = Vec::new();
    let mut extra_b = Vec::new();
    let mut extra_c = Vec::new();
    for instance in 0..rows.len().saturating_sub(1) {
        for bit in 0..width {
            extra_a.push(vec![(
                instance * base_cols + row.next_pc[bit],
                magnetar_constraint::F2_128::from(1u64),
            )]);
            extra_b.push(vec![(
                instance * base_cols + row.alu.one,
                magnetar_constraint::F2_128::from(1u64),
            )]);
            extra_c.push(vec![(
                (instance + 1) * base_cols + row.pc()[bit],
                magnetar_constraint::F2_128::from(1u64),
            )]);
        }
    }
    let zero_rows = vec![Vec::new(); rows.len().saturating_sub(1) * width];
    let a0 = SharedBlockMatrix::from_system(&s1_system, MatrixPart::A, rows.len())
        .map_err(|error| RuntimeError::Proof(error.to_string()))?
        .with_extra_rows(zero_rows.clone());
    let b0 = SharedBlockMatrix::from_system(&s1_system, MatrixPart::B, rows.len())
        .map_err(|error| RuntimeError::Proof(error.to_string()))?
        .with_extra_rows(zero_rows.clone());
    let c0 = SharedBlockMatrix::from_system(&s1_system, MatrixPart::C, rows.len())
        .map_err(|error| RuntimeError::Proof(error.to_string()))?
        .with_extra_rows(zero_rows);
    let a1 = SharedBlockMatrix::from_system(&s2_system, MatrixPart::A, rows.len())
        .map_err(|error| RuntimeError::Proof(error.to_string()))?
        .with_extra_rows(extra_a);
    let b1 = SharedBlockMatrix::from_system(&s2_system, MatrixPart::B, rows.len())
        .map_err(|error| RuntimeError::Proof(error.to_string()))?
        .with_extra_rows(extra_b);
    let c1 = SharedBlockMatrix::from_system(&s2_system, MatrixPart::C, rows.len())
        .map_err(|error| RuntimeError::Proof(error.to_string()))?
        .with_extra_rows(extra_c);
    let mut z = Vec::new();
    for (pc, input) in rows {
        let bits = match input {
            GatedCpuRowInput::Alu { left, right, op } => {
                row.alu_witness_at(*pc, *left, *right, *op)
            }
            GatedCpuRowInput::Memory {
                rs1,
                imm,
                value,
                is_mem,
            } => row.memory_witness_at(*pc, *rs1, *imm, *value, *is_mem),
            GatedCpuRowInput::Shift { left, shamt, kind } => {
                row.shift_witness_at(*pc, *left, *shamt, *kind)
            }
            GatedCpuRowInput::Branch {
                left,
                right,
                imm,
                kind,
            } => row.branch_witness_at(*pc, *left, *right, *imm, *kind),
            GatedCpuRowInput::Mul {
                left,
                right,
                out,
                high,
                signed_a,
                signed_b,
            } => row.mul_witness_at(*pc, *left, *right, *out, *high, *signed_a, *signed_b),
            GatedCpuRowInput::Div {
                num,
                den,
                out,
                is_rem,
            } => row.div_witness_at(*pc, *num, *den, *out, *is_rem),
            GatedCpuRowInput::SDiv {
                num,
                den,
                out,
                is_rem,
            } => row.sdiv_witness_at(*pc, *num, *den, *out, *is_rem),
        };
        z.extend(
            witness_vector(&s2_system, &row.relation.to_witness(&bits))
                .map_err(|error| RuntimeError::Proof(error.to_string()))?,
        );
    }
    let layout_segments = segment_layout(z.len())?;
    let pcs = P3SharedPcs::new(100, Vec::new(), Vec::new(), Vec::new());
    let proof =
        prove_lockstep_with_matrices(&z, &a0, &b0, &c0, &a1, &b1, &c1, &layout_segments, &pcs)
            .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    Ok((proof, layout_segments))
}

pub fn verify_gated_dual_batch(
    width: usize,
    rows: &[(u64, GatedCpuRowInput)],
    proof: &LockstepProof<P3MosaicCommitment, P3MosaicOpening>,
    layout: &WitnessLayout,
) -> Result<(), RuntimeError> {
    use magnetar_proof::spartan::MatrixPart;
    use magnetar_proof::{verify_lockstep_with_matrices, SharedBlockMatrix};

    let row = GatedCpuRow::new(width);
    let s1_system = row.relation.to_system();
    let mut s2_system = row.packed_companion_system();
    for _ in s2_system.constraints.len()..s1_system.constraints.len() {
        s2_system.add_constraint(
            magnetar_constraint::Expr::constant(0u64),
            magnetar_constraint::Expr::constant(1u64),
            magnetar_constraint::Expr::constant(0u64),
        );
    }
    let base_cols = (row.relation.num_vars + 1).next_power_of_two();
    let mut extra_a = Vec::new();
    let mut extra_b = Vec::new();
    let mut extra_c = Vec::new();
    for instance in 0..rows.len().saturating_sub(1) {
        for bit in 0..width {
            extra_a.push(vec![(
                instance * base_cols + row.next_pc[bit],
                magnetar_constraint::F2_128::from(1u64),
            )]);
            extra_b.push(vec![(
                instance * base_cols + row.alu.one,
                magnetar_constraint::F2_128::from(1u64),
            )]);
            extra_c.push(vec![(
                (instance + 1) * base_cols + row.pc()[bit],
                magnetar_constraint::F2_128::from(1u64),
            )]);
        }
    }
    let zero_rows = vec![Vec::new(); rows.len().saturating_sub(1) * width];
    let a0 = SharedBlockMatrix::from_system(&s1_system, MatrixPart::A, rows.len())
        .map_err(|error| RuntimeError::Proof(error.to_string()))?
        .with_extra_rows(zero_rows.clone());
    let b0 = SharedBlockMatrix::from_system(&s1_system, MatrixPart::B, rows.len())
        .map_err(|error| RuntimeError::Proof(error.to_string()))?
        .with_extra_rows(zero_rows.clone());
    let c0 = SharedBlockMatrix::from_system(&s1_system, MatrixPart::C, rows.len())
        .map_err(|error| RuntimeError::Proof(error.to_string()))?
        .with_extra_rows(zero_rows);
    let a1 = SharedBlockMatrix::from_system(&s2_system, MatrixPart::A, rows.len())
        .map_err(|error| RuntimeError::Proof(error.to_string()))?
        .with_extra_rows(extra_a);
    let b1 = SharedBlockMatrix::from_system(&s2_system, MatrixPart::B, rows.len())
        .map_err(|error| RuntimeError::Proof(error.to_string()))?
        .with_extra_rows(extra_b);
    let c1 = SharedBlockMatrix::from_system(&s2_system, MatrixPart::C, rows.len())
        .map_err(|error| RuntimeError::Proof(error.to_string()))?
        .with_extra_rows(extra_c);
    let pcs = P3SharedPcs::new(100, Vec::new(), Vec::new(), Vec::new());
    verify_lockstep_with_matrices(&a0, &b0, &c0, &a1, &b1, &c1, layout, proof, &pcs)
        .map_err(|error| RuntimeError::Proof(error.to_string()))
}

#[allow(clippy::type_complexity)]
pub trait GatedRowLike {
    fn relation(&self) -> &magnetar_proof::dual_field::BitRelation;
    fn packed_companion_system(&self) -> magnetar_constraint::ConstraintSystem;
    fn width(&self) -> usize;
    fn pc(&self) -> &[magnetar_constraint::VarId];
    fn next_pc(&self) -> &[magnetar_constraint::VarId];
    fn one(&self) -> magnetar_constraint::VarId;
}

impl GatedRowLike for GatedCpuRow {
    fn relation(&self) -> &magnetar_proof::dual_field::BitRelation {
        &self.relation
    }
    fn packed_companion_system(&self) -> magnetar_constraint::ConstraintSystem {
        self.packed_companion_system()
    }
    fn width(&self) -> usize {
        self.width
    }
    fn pc(&self) -> &[magnetar_constraint::VarId] {
        &self.pc
    }
    fn next_pc(&self) -> &[magnetar_constraint::VarId] {
        &self.next_pc
    }
    fn one(&self) -> magnetar_constraint::VarId {
        self.alu.one
    }
}

impl GatedRowLike for crate::reservation_cpu_row::ReservationCpuRow {
    fn relation(&self) -> &magnetar_proof::dual_field::BitRelation {
        &self.relation
    }
    fn packed_companion_system(&self) -> magnetar_constraint::ConstraintSystem {
        self.cpu.packed_companion_system()
    }
    fn width(&self) -> usize {
        self.width
    }
    fn pc(&self) -> &[magnetar_constraint::VarId] {
        &self.cpu.pc
    }
    fn next_pc(&self) -> &[magnetar_constraint::VarId] {
        &self.cpu.next_pc
    }
    fn one(&self) -> magnetar_constraint::VarId {
        self.cpu.alu.one
    }
}

fn gated_shared_matrices<R: GatedRowLike>(
    row: &R,
    cycles: usize,
    statement: Option<(u64, u64)>,
) -> Result<
    (
        usize,
        [magnetar_proof::SharedBlockMatrix; 3],
        [magnetar_proof::SharedBlockMatrix; 3],
    ),
    RuntimeError,
> {
    use magnetar_proof::spartan::MatrixPart;
    use magnetar_proof::SharedBlockMatrix;

    let s1_system = row.relation().to_system();
    let mut s2_system = row.packed_companion_system();
    for _ in s2_system.constraints.len()..s1_system.constraints.len() {
        s2_system.add_constraint(
            magnetar_constraint::Expr::constant(0u64),
            magnetar_constraint::Expr::constant(1u64),
            magnetar_constraint::Expr::constant(0u64),
        );
    }
    let base_cols = (row.relation().num_vars + 1).next_power_of_two();
    let mut extra_a = Vec::new();
    let mut extra_b = Vec::new();
    let mut extra_c = Vec::new();
    for instance in 0..cycles.saturating_sub(1) {
        for bit in 0..row.width() {
            extra_a.push(vec![(
                instance * base_cols + row.next_pc()[bit],
                magnetar_constraint::F2_128::from(1u64),
            )]);
            extra_b.push(vec![(
                instance * base_cols + row.one(),
                magnetar_constraint::F2_128::from(1u64),
            )]);
            extra_c.push(vec![(
                (instance + 1) * base_cols + row.pc()[bit],
                magnetar_constraint::F2_128::from(1u64),
            )]);
        }
    }
    let mut statement_rows = 0usize;
    if let Some((initial_pc, final_pc)) = statement {
        statement_rows = 2 * row.width();
        for (instance, pc) in [(0usize, initial_pc), (cycles - 1, final_pc)] {
            for bit in 0..row.width() {
                let value = (pc >> bit) & 1;
                let var = if instance == 0 {
                    row.pc()[bit]
                } else {
                    row.next_pc()[bit]
                };
                extra_a.push(vec![(
                    instance * base_cols + var,
                    magnetar_constraint::F2_128::from(1u64),
                )]);
                extra_b.push(vec![(
                    instance * base_cols + row.one(),
                    magnetar_constraint::F2_128::from(1u64),
                )]);
                if value == 1 {
                    extra_c.push(vec![(
                        instance * base_cols + row.one(),
                        magnetar_constraint::F2_128::from(1u64),
                    )]);
                } else {
                    extra_c.push(Vec::new());
                }
            }
        }
    }
    let zero_count = cycles.saturating_sub(1) * row.width() + statement_rows;
    let a0 = SharedBlockMatrix::from_system(&s1_system, MatrixPart::A, cycles)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?
        .with_extra_zero_rows(zero_count);
    let b0 = SharedBlockMatrix::from_system(&s1_system, MatrixPart::B, cycles)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?
        .with_extra_zero_rows(zero_count);
    let c0 = SharedBlockMatrix::from_system(&s1_system, MatrixPart::C, cycles)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?
        .with_extra_zero_rows(zero_count);
    let a1 = SharedBlockMatrix::from_system(&s2_system, MatrixPart::A, cycles)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?
        .with_extra_rows(extra_a);
    let b1 = SharedBlockMatrix::from_system(&s2_system, MatrixPart::B, cycles)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?
        .with_extra_rows(extra_b);
    let c1 = SharedBlockMatrix::from_system(&s2_system, MatrixPart::C, cycles)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?
        .with_extra_rows(extra_c);
    Ok((base_cols, [a0, b0, c0], [a1, b1, c1]))
}

#[allow(clippy::type_complexity)]
fn gated_shared_matrices_lazy<R: GatedRowLike>(
    row: &R,
    cycles: usize,
    statement: Option<(u64, u64)>,
) -> Result<
    (
        usize,
        [magnetar_proof::SharedBlockMatrix; 3],
        [magnetar_proof::SharedBlockMatrix; 3],
    ),
    RuntimeError,
> {
    use magnetar_proof::spartan::MatrixPart;
    use magnetar_proof::{LazyExtraRows, SharedBlockMatrix};

    let s1_system = row.relation().to_system();
    let mut s2_system = row.packed_companion_system();
    for _ in s2_system.constraints.len()..s1_system.constraints.len() {
        s2_system.add_constraint(
            magnetar_constraint::Expr::constant(0u64),
            magnetar_constraint::Expr::constant(1u64),
            magnetar_constraint::Expr::constant(0u64),
        );
    }
    let base_cols = (row.relation().num_vars + 1).next_power_of_two();
    gated_shared_matrices_with_chain(row, cycles, statement, true)
}

/// As [`gated_shared_matrices_lazy`], but `chain = false` drops the cross-step
/// PC-chain extra rows. A per-class segment of the `base_cols` split needs this:
/// its rows are a subsequence of the cycles, so adjacent rows are not adjacent
/// cycles and the machine chain does not hold there. Continuity is proven once
/// on the chain segment; the class rows are bound to it by the multiset
/// argument (`docs/BASE_COLS_REDESIGN.md` §13).
fn gated_shared_matrices_with_chain<R: GatedRowLike>(
    row: &R,
    cycles: usize,
    statement: Option<(u64, u64)>,
    chain: bool,
) -> Result<
    (
        usize,
        [magnetar_proof::SharedBlockMatrix; 3],
        [magnetar_proof::SharedBlockMatrix; 3],
    ),
    RuntimeError,
> {
    use magnetar_proof::spartan::MatrixPart;
    use magnetar_proof::{LazyExtraRows, SharedBlockMatrix};

    let s1_system = row.relation().to_system();
    let mut s2_system = row.packed_companion_system();
    for _ in s2_system.constraints.len()..s1_system.constraints.len() {
        s2_system.add_constraint(
            magnetar_constraint::Expr::constant(0u64),
            magnetar_constraint::Expr::constant(1u64),
            magnetar_constraint::Expr::constant(0u64),
        );
    }
    let base_cols = (row.relation().num_vars + 1).next_power_of_two();
    let statement_rows = if statement.is_some() { 2 * row.width() } else { 0 };
    let chain_rows = if chain {
        cycles.saturating_sub(1) * row.width()
    } else {
        0
    };
    let extra_count = chain_rows + statement_rows;
    let a0 = SharedBlockMatrix::from_system(&s1_system, MatrixPart::A, cycles)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?
        .with_extra_zero_rows(extra_count);
    let b0 = SharedBlockMatrix::from_system(&s1_system, MatrixPart::B, cycles)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?
        .with_extra_zero_rows(extra_count);
    let c0 = SharedBlockMatrix::from_system(&s1_system, MatrixPart::C, cycles)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?
        .with_extra_zero_rows(extra_count);
    let pattern = |part: u8| LazyExtraRows::Gated {
        part,
        width: row.width(),
        cycles,
        base_cols,
        pc: row.pc().to_vec(),
        next_pc: row.next_pc().to_vec(),
        one: row.one(),
        statement,
        bare: !chain,
    };
    // Without a chain and without statement bounds there are no extra rows to
    // add; the sparse rows alone carry the relation, so skip the lazy pattern
    // entirely (it cannot describe zero extra rows).
    let plain = !chain && statement.is_none() && extra_count == 0;
    let with_extra = |matrix: SharedBlockMatrix, part: u8| {
        if plain {
            matrix
        } else {
            matrix.with_lazy_extra(pattern(part))
        }
    };
    let a1 = with_extra(
        SharedBlockMatrix::from_system(&s2_system, MatrixPart::A, cycles)
            .map_err(|error| RuntimeError::Proof(error.to_string()))?,
        0,
    );
    let b1 = with_extra(
        SharedBlockMatrix::from_system(&s2_system, MatrixPart::B, cycles)
            .map_err(|error| RuntimeError::Proof(error.to_string()))?,
        1,
    );
    let c1 = with_extra(
        SharedBlockMatrix::from_system(&s2_system, MatrixPart::C, cycles)
            .map_err(|error| RuntimeError::Proof(error.to_string()))?,
        2,
    );
    Ok((base_cols, [a0, b0, c0], [a1, b1, c1]))
}

#[allow(dead_code)]
#[allow(clippy::type_complexity)]
pub(crate) fn gated_claim_inputs(
    width: usize,
    rows: &[(u64, GatedCpuRowInput)],
) -> Result<
    (
        Vec<F2_128>,
        [magnetar_proof::SharedBlockMatrix; 3],
        [magnetar_proof::SharedBlockMatrix; 3],
        magnetar_constraint::WitnessLayout,
    ),
    RuntimeError,
> {
    let row = GatedCpuRow::new(width);
    let (base_cols, systems0, systems1) = gated_shared_matrices(&row, rows.len(), None)?;
    let bits = gated_batch_bits(&row, base_cols, rows);
    let layout = segment_layout(bits.len())?;
    let z = bits
        .iter()
        .map(|bit| F2_128::from(u64::from(*bit)))
        .collect::<Vec<_>>();
    Ok((z, systems0, systems1, layout))
}

#[allow(dead_code, clippy::type_complexity)]
/// C2 building block: one SIMD instance covering several consecutive cycles.
///
/// The base relation is replicated block-diagonally for `group` rows and
/// cross-step rows force `next_pc(row i) == pc(row i+1)` using the per-row
/// constant-one variable. This is the intra-instance part of the paper's
/// multi-cycle SIMD instance; boundary links between instances are still the
/// existing extra rows in `gated_shared_matrices`.
pub(crate) fn grouped_gated_system(
    width: usize,
    rows: &[(u64, crate::reservation_cpu_row::ReservationCpuInput)],
    group: usize,
) -> Result<
    (
        magnetar_constraint::ConstraintSystem,
        magnetar_constraint::ConstraintSystem,
        Vec<F2_128>,
        usize,
    ),
    RuntimeError,
> {
    use magnetar_constraint::{ConstraintSystem, Expr};
    if group == 0 || !group.is_power_of_two() || !rows.len().is_multiple_of(group) {
        return Err(RuntimeError::Proof(
            "SIMD group must divide the cycle count".into(),
        ));
    }
    let row = crate::reservation_cpu_row::ReservationCpuRow::new(width);
    let base = row.cpu.relation.to_system();
    let base_cols = base.num_vars;
    let mut base2 = row.cpu.packed_companion_system();
    while base2.constraints.len() < base.constraints.len() {
        base2.add_constraint(
            magnetar_constraint::Expr::constant(0u64),
            magnetar_constraint::Expr::constant(1u64),
            magnetar_constraint::Expr::constant(0u64),
        );
    }
    let mut combined = ConstraintSystem::new(0);
    let mut combined2 = ConstraintSystem::new(0);
    let mut offsets = Vec::with_capacity(group);
    for _ in 0..group {
        offsets.push(combined.merge(base.clone()));
        combined2.merge(base2.clone());
    }
    for index in 0..group - 1 {
        for bit in 0..width {
            combined2.add_constraint(
                Expr::var(offsets[index] + row.cpu.next_pc[bit]),
                Expr::var(offsets[index] + row.cpu.alu.one),
                Expr::var(offsets[index + 1] + row.cpu.pc[bit]),
            );
        }
    }
    let padded_cols = (combined.num_vars + 1).next_power_of_two();
    combined.num_vars = padded_cols - 1;
    combined2.num_vars = padded_cols - 1;
    let (z, _, _, _) = reservation_claim_inputs(width, rows)?;
    let row_stride = (row.cpu.relation.num_vars + 1).next_power_of_two();
    let mut witness = Vec::with_capacity(rows.len() / group * padded_cols);
    for group_start in (0..rows.len()).step_by(group) {
        for local in 0..group {
            let start = (group_start + local) * row_stride;
            witness.extend_from_slice(&z[start..start + base_cols]);
        }
        witness.resize(
            witness.len() + padded_cols - group * base_cols,
            F2_128::from(0u64),
        );
    }
    Ok((combined, combined2, witness, base_cols))
}

pub(crate) fn reservation_claim_matrices(
    width: usize,
    cycles: usize,
) -> Result<
    (
        [magnetar_proof::SharedBlockMatrix; 3],
        [magnetar_proof::SharedBlockMatrix; 3],
        magnetar_constraint::WitnessLayout,
    ),
    RuntimeError,
> {
    let row = crate::reservation_cpu_row::ReservationCpuRow::new(width);
    let (base_cols, systems0, systems1) = gated_shared_matrices(&row, cycles, None)?;
    let layout = gated_segment_layout(cycles, base_cols, &[])?;
    Ok((systems0, systems1, layout))
}

#[allow(dead_code, clippy::type_complexity)]
pub(crate) fn group_virtual_specs(
    specs: &[crate::VirtualSegmentSpec],
    cycles: usize,
    base_cols: usize,
    row_vars: usize,
    block_cols: usize,
    group: usize,
) -> Vec<crate::VirtualSegmentSpec> {
    let mut grouped = Vec::with_capacity(specs.len() + 1);
    for spec in specs {
        let mut sources = Vec::new();
        for (offset, len) in &spec.sources {
            for index in *offset..*offset + *len {
                let cycle = index / base_cols;
                if cycle >= cycles {
                    continue;
                }
                let column = index % base_cols;
                if column >= row_vars {
                    continue;
                }
                let mapped = (cycle / group) * block_cols + (cycle % group) * row_vars + column;
                sources.push((mapped, 1usize));
            }
        }
        if !sources.is_empty() {
            grouped.push(crate::VirtualSegmentSpec {
                name: spec.name.clone(),
                sources,
                owner: spec.owner,
                projection: spec.projection,
            });
        }
    }
    let padding = block_cols - group * row_vars;
    if padding > 0 {
        let sources = (0..cycles / group)
            .map(|instance| (instance * block_cols + group * row_vars, padding))
            .collect::<Vec<_>>();
        grouped.push(crate::VirtualSegmentSpec {
            name: "group_padding".into(),
            sources,
            owner: magnetar_constraint::SegmentOwner::Cpu,
            projection: magnetar_constraint::ProjectionKind::Identity,
        });
    }
    grouped
}

pub(crate) fn choose_group(cycles: usize) -> usize {
    if cycles >= 4 && cycles.is_multiple_of(2) {
        2
    } else {
        1
    }
}

#[allow(dead_code, clippy::type_complexity)]
fn grouped_virtual_layout(
    width: usize,
    cycles: usize,
    group: usize,
    block_cols: usize,
) -> Result<(magnetar_constraint::WitnessLayout, Vec<usize>, usize), RuntimeError> {
    let row = crate::reservation_cpu_row::ReservationCpuRow::new(width);
    let row_vars = row.cpu.relation.num_vars;
    let base_cols = (row_vars + 1).next_power_of_two();
    let specs = reservation_virtual_specs(width, cycles, base_cols);
    let grouped = group_virtual_specs(&specs, cycles, base_cols, row_vars, block_cols, group);
    let padded = crate::build_padded_virtual_layout(&grouped)?;
    let inner_cols = cycles / group * block_cols;
    let mut mapping = vec![0usize; inner_cols];
    for map in &padded.mapping {
        let mut cursor = map.padded_offset;
        for (original, len) in &map.sources {
            for offset in 0..*len {
                mapping[original + offset] = cursor + offset;
            }
            cursor += len;
        }
    }
    Ok((padded.layout, mapping, inner_cols))
}

#[allow(dead_code, clippy::type_complexity)]
pub(crate) fn reservation_grouped_virtual_inputs(
    width: usize,
    rows: &[(u64, crate::reservation_cpu_row::ReservationCpuInput)],
    group: usize,
) -> Result<
    (
        Vec<F2_128>,
        [magnetar_proof::SharedBlockMatrix; 3],
        [magnetar_proof::SharedBlockMatrix; 3],
        magnetar_constraint::WitnessLayout,
        Vec<usize>,
        usize,
    ),
    RuntimeError,
> {
    let cycles = rows.len();
    let (z_group, a0, a1, _) = reservation_grouped_lockstep(width, rows, group)?;
    let block_cols = a0[0].cols() / (cycles / group);
    let (layout, mapping, inner_cols) = grouped_virtual_layout(width, cycles, group, block_cols)?;
    let mut z_virtual = vec![F2_128::from(0u64); layout.total_bits];
    for (original, virtual_index) in mapping.iter().enumerate().take(inner_cols) {
        z_virtual[*virtual_index] = z_group[original];
    }
    Ok((z_virtual, a0, a1, layout, mapping, inner_cols))
}

#[allow(dead_code, clippy::type_complexity)]
pub(crate) fn reservation_grouped_virtual_view(
    width: usize,
    cycles: usize,
    group: usize,
) -> Result<
    (
        [magnetar_proof::SharedBlockMatrix; 3],
        [magnetar_proof::SharedBlockMatrix; 3],
        magnetar_constraint::WitnessLayout,
        Vec<usize>,
        usize,
    ),
    RuntimeError,
> {
    let dummy = vec![
        (
            0u64,
            crate::reservation_cpu_row::ReservationCpuInput {
                cpu: crate::simd_f2::GatedCpuRowInput::Alu {
                    left: 0,
                    right: 0,
                    op: crate::simd_f2::GatedAluOp::Inactive,
                },
                addr: 0,
                res_addr: 0,
                pre_valid: false,
                is_lr: false,
                is_sc: false,
                is_invalidate: false,
                next_pre_valid: false,
                next_pre_addr: 0,
                value: 0,
                has_value: false,
                next_pc: 4,
                step2: false,
            },
        );
        cycles
    ];
    let (_, a0, a1, layout, mapping, inner) =
        reservation_grouped_virtual_inputs(width, &dummy, group)?;
    Ok((a0, a1, layout, mapping, inner))
}

#[allow(dead_code, clippy::type_complexity)]
pub(crate) fn reservation_grouped_lockstep(
    width: usize,
    rows: &[(u64, crate::reservation_cpu_row::ReservationCpuInput)],
    group: usize,
) -> Result<
    (
        Vec<F2_128>,
        [magnetar_proof::SharedBlockMatrix; 3],
        [magnetar_proof::SharedBlockMatrix; 3],
        magnetar_constraint::WitnessLayout,
    ),
    RuntimeError,
> {
    use magnetar_constraint::{Segment, SegmentKind, SegmentOwner, WitnessLayout};
    use magnetar_proof::spartan::MatrixPart;
    use magnetar_proof::SharedBlockMatrix;
    let cycles = rows.len();
    let groups = cycles / group;
    let (system, system2, z, row_cols) = grouped_gated_system(width, rows, group)?;
    let block_cols = (system.num_vars + 1).next_power_of_two();
    let row = crate::reservation_cpu_row::ReservationCpuRow::new(width);
    let mut extra_a = Vec::new();
    let mut extra_b = Vec::new();
    let mut extra_c = Vec::new();
    for instance in 0..groups.saturating_sub(1) {
        for bit in 0..width {
            extra_a.push(vec![(
                instance * block_cols + (group - 1) * row_cols + row.cpu.next_pc[bit],
                F2_128::from(1u64),
            )]);
            extra_b.push(vec![(
                instance * block_cols + (group - 1) * row_cols + row.cpu.alu.one,
                F2_128::from(1u64),
            )]);
            extra_c.push(vec![(
                (instance + 1) * block_cols + row.cpu.pc[bit],
                F2_128::from(1u64),
            )]);
        }
    }
    let zero = vec![Vec::new(); extra_a.len()];
    let a0 = SharedBlockMatrix::from_system(&system, MatrixPart::A, groups)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?
        .with_extra_rows(zero.clone());
    let b0 = SharedBlockMatrix::from_system(&system, MatrixPart::B, groups)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?
        .with_extra_rows(zero.clone());
    let c0 = SharedBlockMatrix::from_system(&system, MatrixPart::C, groups)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?
        .with_extra_rows(zero);
    let a1 = SharedBlockMatrix::from_system(&system2, MatrixPart::A, groups)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?
        .with_extra_rows(extra_a);
    let b1 = SharedBlockMatrix::from_system(&system2, MatrixPart::B, groups)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?
        .with_extra_rows(extra_b);
    let c1 = SharedBlockMatrix::from_system(&system2, MatrixPart::C, groups)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?
        .with_extra_rows(extra_c);
    let segments = (0..groups)
        .map(|instance| {
            Segment::new(
                format!("group{instance}"),
                instance * block_cols,
                block_cols,
                SegmentKind::Direct,
                SegmentOwner::Cpu,
            )
        })
        .collect::<Vec<_>>();
    let layout =
        WitnessLayout::new(segments).map_err(|error| RuntimeError::Proof(error.to_string()))?;
    Ok((z, [a0, b0, c0], [a1, b1, c1], layout))
}

pub(crate) fn reservation_virtual_specs(
    width: usize,
    cycles: usize,
    base_cols: usize,
) -> Vec<crate::VirtualSegmentSpec> {
    let row = crate::reservation_cpu_row::ReservationCpuRow::new(width);
    let gated = &row.cpu;
    let pc_start = gated.pc[0];
    let seq_start = pc_start + width;
    let reservation_start = row.reservation_offset;
    let gated_end = reservation_start;
    let mut parts: Vec<(&str, usize, usize, SegmentOwner)> = vec![
        ("alu", 0, gated.memory_offset, SegmentOwner::Cpu),
        (
            "memory_cpu_lo",
            gated.memory_offset,
            gated.memory_offset + gated.memory.adder.out[0],
            SegmentOwner::Cpu,
        ),
        (
            "memory_cpu_mid",
            gated.memory_offset + gated.memory.adder.out[0] + width,
            gated.memory_offset + gated.memory.data[0],
            SegmentOwner::Cpu,
        ),
        (
            "memory_cpu_hi",
            gated.memory_offset + gated.memory.data[0] + width,
            gated.shift_offset,
            SegmentOwner::Cpu,
        ),
        (
            "shift_sll_lo",
            gated.shift_offset,
            gated.shift_offset + gated.shift.sll.shamt[0],
            SegmentOwner::Routing(RoutingKind::Shifts),
        ),
        (
            "shift_sll_hi",
            gated.shift_offset + gated.shift.sll.shamt[0] + width.trailing_zeros() as usize,
            gated.shift_offset + gated.shift.srl_offset,
            SegmentOwner::Routing(RoutingKind::Shifts),
        ),
        (
            "shift_srl_lo",
            gated.shift_offset + gated.shift.srl_offset,
            gated.shift_offset + gated.shift.srl_offset + gated.shift.srl.shamt[0],
            SegmentOwner::Routing(RoutingKind::Shifts),
        ),
        (
            "shift_srl_hi",
            gated.shift_offset
                + gated.shift.srl_offset
                + gated.shift.srl.shamt[0]
                + width.trailing_zeros() as usize,
            gated.shift_offset + gated.shift.sra_offset,
            SegmentOwner::Routing(RoutingKind::Shifts),
        ),
        (
            "shift_sra_lo",
            gated.shift_offset + gated.shift.sra_offset,
            gated.shift_offset + gated.shift.sra_offset + gated.shift.sra.shamt[0],
            SegmentOwner::Routing(RoutingKind::Shifts),
        ),
        (
            "shift_sra_hi",
            gated.shift_offset
                + gated.shift.sra_offset
                + gated.shift.sra.shamt[0]
                + width.trailing_zeros() as usize,
            gated.shift_offset + gated.shift.is_sll,
            SegmentOwner::Routing(RoutingKind::Shifts),
        ),
        (
            "shift_sel_lo",
            gated.shift_offset + gated.shift.is_sll,
            gated.shift_offset + gated.shift.is_shift,
            SegmentOwner::Routing(RoutingKind::Shifts),
        ),
        (
            "shift_one",
            gated.shift_offset + gated.shift.is_shift + 1,
            gated.branch_offset,
            SegmentOwner::Routing(RoutingKind::Shifts),
        ),
        (
            "branch",
            gated.branch_offset,
            gated.mul_offset,
            SegmentOwner::Pcs,
        ),
        ("mul", gated.mul_offset, gated.div_offset, SegmentOwner::Cpu),
        (
            "div",
            gated.div_offset,
            gated.sdiv_offset,
            SegmentOwner::Cpu,
        ),
        ("sdiv", gated.sdiv_offset, pc_start, SegmentOwner::Cpu),
        ("tail", seq_start, gated_end, SegmentOwner::Cpu),
        (
            "reservation",
            reservation_start,
            row.relation.num_vars,
            SegmentOwner::Cpu,
        ),
        (
            "padding",
            row.relation.num_vars,
            base_cols,
            SegmentOwner::Cpu,
        ),
    ];
    parts.retain(|(_, start, end, _)| end > start);
    let mut specs = Vec::with_capacity(parts.len() * cycles);
    for cycle in 0..cycles {
        let base = cycle * base_cols;
        for (name, start, end, owner) in &parts {
            specs.push(crate::VirtualSegmentSpec {
                name: format!("{name}{cycle}"),
                sources: vec![(base + start, end - start)],
                owner: *owner,
                projection: owner.projection(),
            });
        }
    }
    let addr_sources = (0..cycles)
        .map(|cycle| {
            (
                cycle * base_cols + gated.memory_offset + gated.memory.adder.out[0],
                width,
            )
        })
        .collect::<Vec<_>>();
    let data_sources = (0..cycles)
        .map(|cycle| {
            (
                cycle * base_cols + gated.memory_offset + gated.memory.data[0],
                width,
            )
        })
        .collect::<Vec<_>>();
    let active_sources = (0..cycles)
        .map(|cycle| {
            (
                cycle * base_cols + gated.shift_offset + gated.shift.is_shift,
                1,
            )
        })
        .collect::<Vec<_>>();
    specs.push(crate::VirtualSegmentSpec {
        name: "shift_active".into(),
        sources: active_sources,
        owner: SegmentOwner::Routing(RoutingKind::Shifts),
        projection: SegmentOwner::Routing(RoutingKind::Shifts).projection(),
    });
    let shift_stages = width.trailing_zeros() as usize;
    for (name, shamt) in [
        ("shift_sll", gated.shift.sll.shamt[0]),
        (
            "shift_srl",
            gated.shift.srl_offset + gated.shift.srl.shamt[0],
        ),
        (
            "shift_sra",
            gated.shift.sra_offset + gated.shift.sra.shamt[0],
        ),
    ] {
        let sources = (0..cycles)
            .map(|cycle| (cycle * base_cols + gated.shift_offset + shamt, shift_stages))
            .collect::<Vec<_>>();
        specs.push(crate::VirtualSegmentSpec {
            name: name.into(),
            sources,
            owner: SegmentOwner::Routing(RoutingKind::Shifts),
            projection: SegmentOwner::Routing(RoutingKind::Shifts).projection(),
        });
    }
    let pc_sources = (0..cycles)
        .map(|cycle| (cycle * base_cols + pc_start, seq_start - pc_start))
        .collect::<Vec<_>>();
    specs.push(crate::VirtualSegmentSpec {
        name: "pc_bits".into(),
        sources: pc_sources,
        owner: SegmentOwner::Pcs,
        projection: SegmentOwner::Pcs.projection(),
    });
    specs.push(crate::VirtualSegmentSpec {
        name: "memory_addr".into(),
        sources: addr_sources,
        owner: SegmentOwner::Memory(MemoryKind::Ram),
        projection: SegmentOwner::Memory(MemoryKind::Ram).projection(),
    });
    specs.push(crate::VirtualSegmentSpec {
        name: "memory_data".into(),
        sources: data_sources,
        owner: SegmentOwner::Memory(MemoryKind::Ram),
        projection: SegmentOwner::Memory(MemoryKind::Ram).projection(),
    });
    specs
}

#[allow(clippy::type_complexity)]
pub(crate) fn reservation_claim_inputs(
    width: usize,
    rows: &[(u64, crate::reservation_cpu_row::ReservationCpuInput)],
) -> Result<
    (
        Vec<F2_128>,
        [magnetar_proof::SharedBlockMatrix; 3],
        [magnetar_proof::SharedBlockMatrix; 3],
        magnetar_constraint::WitnessLayout,
    ),
    RuntimeError,
> {
    let row = crate::reservation_cpu_row::ReservationCpuRow::new(width);
    let (base_cols, systems0, systems1) = gated_shared_matrices(&row, rows.len(), None)?;
    let mut bits = Vec::with_capacity(rows.len() * base_cols);
    for (pc, input) in rows {
        bits.extend(row.witness(*pc, *input));
        bits.resize(bits.len() + base_cols - row.relation.num_vars, false);
    }
    let owners = rows
        .iter()
        .map(|(_, input)| match input.cpu {
            crate::simd_f2::GatedCpuRowInput::Memory { .. } if input.is_invalidate => {
                SegmentOwner::Routing(RoutingKind::Stores)
            }
            crate::simd_f2::GatedCpuRowInput::Memory { .. } => {
                SegmentOwner::Memory(MemoryKind::Ram)
            }
            crate::simd_f2::GatedCpuRowInput::Shift { .. } => {
                SegmentOwner::Routing(RoutingKind::Shifts)
            }
            crate::simd_f2::GatedCpuRowInput::Branch { .. } => SegmentOwner::Pcs,
            _ => SegmentOwner::Cpu,
        })
        .collect::<Vec<_>>();
    let layout = gated_segment_layout(rows.len(), base_cols, &owners)?;
    let z = bits
        .iter()
        .map(|bit| F2_128::from(u64::from(*bit)))
        .collect::<Vec<_>>();
    Ok((z, systems0, systems1, layout))
}

#[allow(clippy::type_complexity)]
pub(crate) fn reservation_virtual_inputs(
    width: usize,
    rows: &[(u64, crate::reservation_cpu_row::ReservationCpuInput)],
) -> Result<
    (
        Vec<F2_128>,
        [magnetar_proof::SharedBlockMatrix; 3],
        [magnetar_proof::SharedBlockMatrix; 3],
        magnetar_constraint::WitnessLayout,
        Vec<usize>,
    ),
    RuntimeError,
> {
    let cycles = rows.len();
    let (z, a0, a1, _) = reservation_claim_inputs(width, rows)?;
    let base_cols = a0[0].cols() / cycles;
    let specs = reservation_virtual_specs(width, cycles, base_cols);
    let padded = crate::build_padded_virtual_layout(&specs)?;
    let mut mapping = vec![0usize; z.len()];
    for map in &padded.mapping {
        let mut cursor = map.padded_offset;
        for (original, len) in &map.sources {
            for offset in 0..*len {
                mapping[original + offset] = cursor + offset;
            }
            cursor += len;
        }
    }
    Ok((padded.pad_values(&z), a0, a1, padded.layout, mapping))
}

pub(crate) fn reservation_virtual_view(
    width: usize,
    cycles: usize,
    base_cols: usize,
) -> Result<(magnetar_constraint::WitnessLayout, Vec<usize>, usize), RuntimeError> {
    let specs = reservation_virtual_specs(width, cycles, base_cols);
    let padded = crate::build_padded_virtual_layout(&specs)?;
    let total = cycles * base_cols;
    let mut mapping = vec![0usize; total];
    for map in &padded.mapping {
        let mut cursor = map.padded_offset;
        for (original, len) in &map.sources {
            for offset in 0..*len {
                mapping[original + offset] = cursor + offset;
            }
            cursor += len;
        }
    }
    Ok((padded.layout, mapping, total))
}

pub(crate) fn gated_batch_bits(
    row: &GatedCpuRow,
    base_cols: usize,
    rows: &[(u64, GatedCpuRowInput)],
) -> Vec<bool> {
    let mut bits = Vec::with_capacity(rows.len() * base_cols);
    for (pc, input) in rows {
        let instance = match input {
            GatedCpuRowInput::Alu { left, right, op } => {
                row.alu_witness_at(*pc, *left, *right, *op)
            }
            GatedCpuRowInput::Memory {
                rs1,
                imm,
                value,
                is_mem,
            } => row.memory_witness_at(*pc, *rs1, *imm, *value, *is_mem),
            GatedCpuRowInput::Shift { left, shamt, kind } => {
                row.shift_witness_at(*pc, *left, *shamt, *kind)
            }
            GatedCpuRowInput::Branch {
                left,
                right,
                imm,
                kind,
            } => row.branch_witness_at(*pc, *left, *right, *imm, *kind),
            GatedCpuRowInput::Mul {
                left,
                right,
                out,
                high,
                signed_a,
                signed_b,
            } => row.mul_witness_at(*pc, *left, *right, *out, *high, *signed_a, *signed_b),
            GatedCpuRowInput::Div {
                num,
                den,
                out,
                is_rem,
            } => row.div_witness_at(*pc, *num, *den, *out, *is_rem),
            GatedCpuRowInput::SDiv {
                num,
                den,
                out,
                is_rem,
            } => row.sdiv_witness_at(*pc, *num, *den, *out, *is_rem),
        };
        bits.extend(instance);
        bits.resize(bits.len() + base_cols - row.relation.num_vars, false);
    }
    bits
}

#[allow(clippy::type_complexity)]
/// Prototype op-specialized row: only the ALU relation is committed, instead
/// of the full combined gated CPU row. Used to measure the benefit of removing
/// unused mul/div/shift/memory subrelations.
pub fn prove_alu_only_batch_bits<B: magnetar_proof::BitPcs>(
    width: usize,
    cycles: usize,
    backend: &B,
) -> Result<LockstepBatch<B>, RuntimeError> {
    use magnetar_proof::spartan::MatrixPart;
    use magnetar_proof::{prove_lockstep_bits, SharedBlockMatrix};

    if cycles == 0 || !cycles.is_power_of_two() {
        return Err(RuntimeError::Proof(
            "ALU-only batch must be a nonzero power of two".into(),
        ));
    }
    let row = crate::simd_f2::GatedAluRow::new(width);
    let relation = row.relation.clone();
    let mut system = relation.to_system();
    let base_cols = (system.num_vars + 1).next_power_of_two();
    while system.constraints.len() < system.constraints.len().next_power_of_two() {
        system.add_constraint(
            magnetar_constraint::Expr::constant(0u64),
            magnetar_constraint::Expr::constant(1u64),
            magnetar_constraint::Expr::constant(0u64),
        );
    }
    let matrices = |part| {
        SharedBlockMatrix::from_system(&system, part, cycles)
            .map_err(|error| RuntimeError::Proof(error.to_string()))
    };
    let a = matrices(MatrixPart::A)?;
    let b = matrices(MatrixPart::B)?;
    let c = matrices(MatrixPart::C)?;
    let mut bits = Vec::with_capacity(cycles * base_cols);
    for row_index in 0..cycles {
        let mut witness = row.witness(
            0x12 + row_index as u64,
            0x34 + row_index as u64,
            if row_index % 2 == 0 {
                crate::simd_f2::GatedAluOp::Add
            } else {
                crate::simd_f2::GatedAluOp::Xor
            },
        );
        witness.resize(base_cols, false);
        bits.extend(witness);
    }
    let layout = segment_layout(bits.len())?;
    let proof = prove_lockstep_bits(&bits, &a, &b, &c, &a, &b, &c, &layout, backend)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    Ok((proof, layout))
}

pub fn verify_alu_only_batch_bits<B: magnetar_proof::BitPcs>(
    width: usize,
    cycles: usize,
    proof: &LockstepProof<B::Commitment, B::Opening>,
    layout: &WitnessLayout,
    backend: &B,
) -> Result<(), RuntimeError> {
    use magnetar_proof::spartan::MatrixPart;
    use magnetar_proof::{verify_lockstep_bits, SharedBlockMatrix};

    let row = crate::simd_f2::GatedAluRow::new(width);
    let relation = row.relation.clone();
    let mut system = relation.to_system();
    while system.constraints.len() < system.constraints.len().next_power_of_two() {
        system.add_constraint(
            magnetar_constraint::Expr::constant(0u64),
            magnetar_constraint::Expr::constant(1u64),
            magnetar_constraint::Expr::constant(0u64),
        );
    }
    let matrices = |part| {
        SharedBlockMatrix::from_system(&system, part, cycles)
            .map_err(|error| RuntimeError::Proof(error.to_string()))
    };
    let a = matrices(MatrixPart::A)?;
    let b = matrices(MatrixPart::B)?;
    let c = matrices(MatrixPart::C)?;
    verify_lockstep_bits(&a, &b, &c, &a, &b, &c, layout, proof, backend)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    Ok(())
}

struct AluPcRow {
    width: usize,
    instr: crate::simd_f2::GatedAluRow,
    pc_add: crate::simd_f2::GatedBitAdder,
    pc: Vec<magnetar_constraint::VarId>,
    next_pc: Vec<magnetar_constraint::VarId>,
    relation: BitRelation,
}

impl AluPcRow {
    fn new(width: usize) -> Self {
        use magnetar_constraint::VarId;
        let instr = crate::simd_f2::GatedAluRow::new(width);
        let pc_add = crate::simd_f2::GatedBitAdder::new(width);
        let mut relation = instr.relation.clone();
        let add_offset = relation.num_vars;
        relation.num_vars += pc_add.relation.num_vars;
        for row in &pc_add.relation.rows {
            let shift =
                |vars: &[VarId]| vars.iter().map(|var| *var + add_offset).collect::<Vec<_>>();
            relation.add(BitRow::new(shift(&row.a), shift(&row.b), shift(&row.c)));
        }
        let pc = (relation.num_vars..relation.num_vars + width)
            .map(|var| var as VarId)
            .collect::<Vec<_>>();
        relation.num_vars += width;
        let next_pc = (relation.num_vars..relation.num_vars + width)
            .map(|var| var as VarId)
            .collect::<Vec<_>>();
        relation.num_vars += width;
        let one = instr.one;
        for bit in 0..width {
            relation.add(BitRow::new(vec![pc[bit]], vec![pc[bit]], vec![pc[bit]]));
            relation.add(BitRow::new(
                vec![next_pc[bit]],
                vec![next_pc[bit]],
                vec![next_pc[bit]],
            ));
            relation.add(BitRow::new(
                vec![pc[bit]],
                vec![one],
                vec![add_offset as VarId + pc_add.a[bit]],
            ));
            relation.add(BitRow::new(
                vec![next_pc[bit]],
                vec![one],
                vec![add_offset as VarId + pc_add.out[bit]],
            ));
            let constant = add_offset as VarId + pc_add.b[bit];
            if bit == 2 {
                relation.add(BitRow::new(vec![constant], vec![one], vec![one]));
            } else {
                relation.add(BitRow::new(vec![constant], vec![one], Vec::new()));
            }
        }
        relation.add(BitRow::new(
            vec![add_offset as VarId + pc_add.gate],
            vec![one],
            vec![one],
        ));
        Self {
            width,
            instr,
            pc_add,
            pc,
            next_pc,
            relation,
        }
    }

    fn witness_at(
        &self,
        pc: u64,
        left: u64,
        right: u64,
        op: crate::simd_f2::GatedAluOp,
    ) -> Vec<bool> {
        let mut bits = self.instr.witness(left, right, op);
        let addition = self.pc_add.witness(pc, 4, true);
        bits.extend(addition);
        bits.resize(self.relation.num_vars, false);
        for bit in 0..self.width {
            bits[self.pc[bit]] = (pc >> bit) & 1 == 1;
            bits[self.next_pc[bit]] = ((pc + 4) >> bit) & 1 == 1;
        }
        bits
    }
}

impl GatedRowLike for AluPcRow {
    fn relation(&self) -> &BitRelation {
        &self.relation
    }
    fn packed_companion_system(&self) -> magnetar_constraint::ConstraintSystem {
        self.relation.to_system()
    }
    fn width(&self) -> usize {
        self.width
    }
    fn pc(&self) -> &[magnetar_constraint::VarId] {
        &self.pc
    }
    fn next_pc(&self) -> &[magnetar_constraint::VarId] {
        &self.next_pc
    }
    fn one(&self) -> magnetar_constraint::VarId {
        self.instr.one
    }
}

pub fn prove_alu_pc_batch_bits<B: magnetar_proof::BitPcs>(
    width: usize,
    cycles: usize,
    initial_pc: u64,
    final_pc: u64,
    backend: &B,
) -> Result<LockstepBatch<B>, RuntimeError> {
    use magnetar_proof::prove_lockstep_bits;

    if cycles == 0 || !cycles.is_power_of_two() {
        return Err(RuntimeError::Proof(
            "ALU+PC batch must be a nonzero power of two".into(),
        ));
    }
    let row = AluPcRow::new(width);
    let system = row.relation.to_system();
    let witness = row.relation.to_witness(&row.witness_at(
        0x1000,
        0x12,
        0x34,
        crate::simd_f2::GatedAluOp::Add,
    ));
    system
        .check(&witness)
        .map_err(|error| RuntimeError::Proof(format!("ALU+PC row witness: {error}")))?;
    let (base_cols, s1, s2) = gated_shared_matrices(&row, cycles, Some((initial_pc, final_pc)))?;
    let mut bits = Vec::with_capacity(cycles * base_cols);
    for index in 0..cycles {
        let pc = initial_pc + 4 * index as u64;
        let mut witness = row.witness_at(
            pc,
            0x12 + index as u64,
            0x34 + index as u64,
            if index % 2 == 0 {
                crate::simd_f2::GatedAluOp::Add
            } else {
                crate::simd_f2::GatedAluOp::Xor
            },
        );
        witness.resize(base_cols, false);
        bits.extend(witness);
    }
    let layout = segment_layout(bits.len())?;
    let proof = prove_lockstep_bits(
        &bits, &s1[0], &s1[1], &s1[2], &s2[0], &s2[1], &s2[2], &layout, backend,
    )
    .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    Ok((proof, layout))
}

pub fn verify_alu_pc_batch_bits<B: magnetar_proof::BitPcs>(
    width: usize,
    cycles: usize,
    initial_pc: u64,
    final_pc: u64,
    proof: &LockstepProof<B::Commitment, B::Opening>,
    layout: &WitnessLayout,
    backend: &B,
) -> Result<(), RuntimeError> {
    use magnetar_proof::verify_lockstep_bits;

    let row = AluPcRow::new(width);
    let (_, s1, s2) = gated_shared_matrices(&row, cycles, Some((initial_pc, final_pc)))?;
    verify_lockstep_bits(
        &s1[0], &s1[1], &s1[2], &s2[0], &s2[1], &s2[2], layout, proof, backend,
    )
    .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    Ok(())
}

struct ShiftPcRow {
    width: usize,
    instr: crate::simd_f2::GatedShiftRow,
    pc_add: crate::simd_f2::GatedBitAdder,
    pc: Vec<magnetar_constraint::VarId>,
    next_pc: Vec<magnetar_constraint::VarId>,
    relation: BitRelation,
}

impl ShiftPcRow {
    fn new(width: usize) -> Self {
        use magnetar_constraint::VarId;
        let instr = crate::simd_f2::GatedShiftRow::new(width);
        let pc_add = crate::simd_f2::GatedBitAdder::new(width);
        let mut relation = instr.relation.clone();
        let add_offset = relation.num_vars;
        relation.num_vars += pc_add.relation.num_vars;
        for row in &pc_add.relation.rows {
            let shift =
                |vars: &[VarId]| vars.iter().map(|var| *var + add_offset).collect::<Vec<_>>();
            relation.add(BitRow::new(shift(&row.a), shift(&row.b), shift(&row.c)));
        }
        let pc = (relation.num_vars..relation.num_vars + width)
            .map(|var| var as VarId)
            .collect::<Vec<_>>();
        relation.num_vars += width;
        let next_pc = (relation.num_vars..relation.num_vars + width)
            .map(|var| var as VarId)
            .collect::<Vec<_>>();
        relation.num_vars += width;
        let one = instr.one;
        for bit in 0..width {
            relation.add(BitRow::new(vec![pc[bit]], vec![pc[bit]], vec![pc[bit]]));
            relation.add(BitRow::new(
                vec![next_pc[bit]],
                vec![next_pc[bit]],
                vec![next_pc[bit]],
            ));
            relation.add(BitRow::new(
                vec![pc[bit]],
                vec![one],
                vec![add_offset as VarId + pc_add.a[bit]],
            ));
            relation.add(BitRow::new(
                vec![next_pc[bit]],
                vec![one],
                vec![add_offset as VarId + pc_add.out[bit]],
            ));
            let constant = add_offset as VarId + pc_add.b[bit];
            if bit == 2 {
                relation.add(BitRow::new(vec![constant], vec![one], vec![one]));
            } else {
                relation.add(BitRow::new(vec![constant], vec![one], Vec::new()));
            }
        }
        relation.add(BitRow::new(
            vec![add_offset as VarId + pc_add.gate],
            vec![one],
            vec![one],
        ));
        Self {
            width,
            instr,
            pc_add,
            pc,
            next_pc,
            relation,
        }
    }

    fn witness_at(
        &self,
        pc: u64,
        left: u64,
        shamt: u64,
        kind: crate::simd_f2::BitShiftKind,
    ) -> Vec<bool> {
        let mut bits = self.instr.witness(left, shamt, kind);
        let addition = self.pc_add.witness(pc, 4, true);
        bits.extend(addition);
        bits.resize(self.relation.num_vars, false);
        for bit in 0..self.width {
            bits[self.pc[bit]] = (pc >> bit) & 1 == 1;
            bits[self.next_pc[bit]] = ((pc + 4) >> bit) & 1 == 1;
        }
        bits
    }
}

impl GatedRowLike for ShiftPcRow {
    fn relation(&self) -> &BitRelation {
        &self.relation
    }
    fn packed_companion_system(&self) -> magnetar_constraint::ConstraintSystem {
        self.relation.to_system()
    }
    fn width(&self) -> usize {
        self.width
    }
    fn pc(&self) -> &[magnetar_constraint::VarId] {
        &self.pc
    }
    fn next_pc(&self) -> &[magnetar_constraint::VarId] {
        &self.next_pc
    }
    fn one(&self) -> magnetar_constraint::VarId {
        self.instr.one
    }
}

pub fn prove_shift_pc_batch_bits<B: magnetar_proof::BitPcs>(
    width: usize,
    cycles: usize,
    initial_pc: u64,
    final_pc: u64,
    backend: &B,
) -> Result<LockstepBatch<B>, RuntimeError> {
    use magnetar_proof::prove_lockstep_bits;

    let row = ShiftPcRow::new(width);
    let system = row.relation.to_system();
    let witness = row.relation.to_witness(&row.witness_at(
        initial_pc,
        0x12,
        2,
        crate::simd_f2::BitShiftKind::Sll,
    ));
    system
        .check(&witness)
        .map_err(|error| RuntimeError::Proof(format!("shift+PC row witness: {error}")))?;
    let (base_cols, s1, s2) = gated_shared_matrices(&row, cycles, Some((initial_pc, final_pc)))?;
    let mut bits = Vec::with_capacity(cycles * base_cols);
    for index in 0..cycles {
        let pc = initial_pc + 4 * index as u64;
        let mut witness = row.witness_at(
            pc,
            0x12 + index as u64,
            (index % 4) as u64,
            crate::simd_f2::BitShiftKind::Sll,
        );
        witness.resize(base_cols, false);
        bits.extend(witness);
    }
    let layout = segment_layout(bits.len())?;
    let proof = prove_lockstep_bits(
        &bits, &s1[0], &s1[1], &s1[2], &s2[0], &s2[1], &s2[2], &layout, backend,
    )
    .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    Ok((proof, layout))
}

pub fn verify_shift_pc_batch_bits<B: magnetar_proof::BitPcs>(
    width: usize,
    cycles: usize,
    initial_pc: u64,
    final_pc: u64,
    proof: &LockstepProof<B::Commitment, B::Opening>,
    layout: &WitnessLayout,
    backend: &B,
) -> Result<(), RuntimeError> {
    use magnetar_proof::verify_lockstep_bits;

    let row = ShiftPcRow::new(width);
    let (_, s1, s2) = gated_shared_matrices(&row, cycles, Some((initial_pc, final_pc)))?;
    verify_lockstep_bits(
        &s1[0], &s1[1], &s1[2], &s2[0], &s2[1], &s2[2], layout, proof, backend,
    )
    .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    Ok(())
}

struct MulPcRow {
    width: usize,
    instr: crate::mul_row::GatedMulRow,
    pc_add: crate::simd_f2::GatedBitAdder,
    pc: Vec<magnetar_constraint::VarId>,
    next_pc: Vec<magnetar_constraint::VarId>,
    relation: BitRelation,
}

impl MulPcRow {
    fn new(width: usize) -> Self {
        use magnetar_constraint::VarId;
        let instr = crate::mul_row::GatedMulRow::new(width);
        let pc_add = crate::simd_f2::GatedBitAdder::new(width);
        let mut relation = instr.relation.clone();
        let add_offset = relation.num_vars;
        relation.num_vars += pc_add.relation.num_vars;
        for row in &pc_add.relation.rows {
            let shift =
                |vars: &[VarId]| vars.iter().map(|var| *var + add_offset).collect::<Vec<_>>();
            relation.add(BitRow::new(shift(&row.a), shift(&row.b), shift(&row.c)));
        }
        let pc = (relation.num_vars..relation.num_vars + width)
            .map(|var| var as VarId)
            .collect::<Vec<_>>();
        relation.num_vars += width;
        let next_pc = (relation.num_vars..relation.num_vars + width)
            .map(|var| var as VarId)
            .collect::<Vec<_>>();
        relation.num_vars += width;
        let one = instr.one;
        for bit in 0..width {
            relation.add(BitRow::new(vec![pc[bit]], vec![pc[bit]], vec![pc[bit]]));
            relation.add(BitRow::new(
                vec![next_pc[bit]],
                vec![next_pc[bit]],
                vec![next_pc[bit]],
            ));
            relation.add(BitRow::new(
                vec![pc[bit]],
                vec![one],
                vec![add_offset as VarId + pc_add.a[bit]],
            ));
            relation.add(BitRow::new(
                vec![next_pc[bit]],
                vec![one],
                vec![add_offset as VarId + pc_add.out[bit]],
            ));
            let constant = add_offset as VarId + pc_add.b[bit];
            if bit == 2 {
                relation.add(BitRow::new(vec![constant], vec![one], vec![one]));
            } else {
                relation.add(BitRow::new(vec![constant], vec![one], Vec::new()));
            }
        }
        relation.add(BitRow::new(
            vec![add_offset as VarId + pc_add.gate],
            vec![one],
            vec![one],
        ));
        Self {
            width,
            instr,
            pc_add,
            pc,
            next_pc,
            relation,
        }
    }

    fn witness_at(&self, pc: u64, left: u64, right: u64) -> Vec<bool> {
        self.witness_with_flags(pc, left, right, false, false, false)
    }

    fn witness_with_flags(
        &self,
        pc: u64,
        left: u64,
        right: u64,
        high: bool,
        signed_a: bool,
        signed_b: bool,
    ) -> Vec<bool> {
        let _ = high;
        let mut bits = self
            .instr
            .witness_with_signs(left, right, signed_a, signed_b);
        let addition = self.pc_add.witness(pc, 4, true);
        bits.extend(addition);
        bits.resize(self.relation.num_vars, false);
        for bit in 0..self.width {
            bits[self.pc[bit]] = (pc >> bit) & 1 == 1;
            bits[self.next_pc[bit]] = ((pc + 4) >> bit) & 1 == 1;
        }
        bits
    }
}

impl GatedRowLike for MulPcRow {
    fn relation(&self) -> &BitRelation {
        &self.relation
    }
    fn packed_companion_system(&self) -> magnetar_constraint::ConstraintSystem {
        self.relation.to_system()
    }
    fn width(&self) -> usize {
        self.width
    }
    fn pc(&self) -> &[magnetar_constraint::VarId] {
        &self.pc
    }
    fn next_pc(&self) -> &[magnetar_constraint::VarId] {
        &self.next_pc
    }
    fn one(&self) -> magnetar_constraint::VarId {
        self.instr.one
    }
}

pub fn prove_mul_pc_batch_bits<B: magnetar_proof::BitPcs>(
    width: usize,
    cycles: usize,
    initial_pc: u64,
    final_pc: u64,
    backend: &B,
) -> Result<LockstepBatch<B>, RuntimeError> {
    use magnetar_proof::prove_lockstep_bits;

    let row = MulPcRow::new(width);
    let system = row.relation.to_system();
    let witness = row
        .relation
        .to_witness(&row.witness_at(initial_pc, 0x12, 0x34));
    system
        .check(&witness)
        .map_err(|error| RuntimeError::Proof(format!("mul+PC row witness: {error}")))?;
    let (base_cols, s1, s2) = gated_shared_matrices(&row, cycles, Some((initial_pc, final_pc)))?;
    let mut bits = Vec::with_capacity(cycles * base_cols);
    for index in 0..cycles {
        let pc = initial_pc + 4 * index as u64;
        let mut witness = row.witness_at(pc, 0x12 + index as u64, 0x34 + index as u64);
        witness.resize(base_cols, false);
        bits.extend(witness);
    }
    let layout = segment_layout(bits.len())?;
    let proof = prove_lockstep_bits(
        &bits, &s1[0], &s1[1], &s1[2], &s2[0], &s2[1], &s2[2], &layout, backend,
    )
    .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    Ok((proof, layout))
}

pub fn verify_mul_pc_batch_bits<B: magnetar_proof::BitPcs>(
    width: usize,
    cycles: usize,
    initial_pc: u64,
    final_pc: u64,
    proof: &LockstepProof<B::Commitment, B::Opening>,
    layout: &WitnessLayout,
    backend: &B,
) -> Result<(), RuntimeError> {
    use magnetar_proof::verify_lockstep_bits;

    let row = MulPcRow::new(width);
    let (_, s1, s2) = gated_shared_matrices(&row, cycles, Some((initial_pc, final_pc)))?;
    verify_lockstep_bits(
        &s1[0], &s1[1], &s1[2], &s2[0], &s2[1], &s2[2], layout, proof, backend,
    )
    .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    Ok(())
}

struct MemPcRow {
    width: usize,
    instr: crate::simd_f2::GatedMemoryRow,
    pc_add: crate::simd_f2::GatedBitAdder,
    pc: Vec<magnetar_constraint::VarId>,
    next_pc: Vec<magnetar_constraint::VarId>,
    relation: BitRelation,
}

impl MemPcRow {
    fn new(width: usize) -> Self {
        use magnetar_constraint::VarId;
        let instr = crate::simd_f2::GatedMemoryRow::new(width);
        let pc_add = crate::simd_f2::GatedBitAdder::new(width);
        let mut relation = instr.relation.clone();
        let add_offset = relation.num_vars;
        relation.num_vars += pc_add.relation.num_vars;
        for row in &pc_add.relation.rows {
            let shift =
                |vars: &[VarId]| vars.iter().map(|var| *var + add_offset).collect::<Vec<_>>();
            relation.add(BitRow::new(shift(&row.a), shift(&row.b), shift(&row.c)));
        }
        let pc = (relation.num_vars..relation.num_vars + width)
            .map(|var| var as VarId)
            .collect::<Vec<_>>();
        relation.num_vars += width;
        let next_pc = (relation.num_vars..relation.num_vars + width)
            .map(|var| var as VarId)
            .collect::<Vec<_>>();
        relation.num_vars += width;
        let one = instr.adder.gate;
        for bit in 0..width {
            relation.add(BitRow::new(vec![pc[bit]], vec![pc[bit]], vec![pc[bit]]));
            relation.add(BitRow::new(
                vec![next_pc[bit]],
                vec![next_pc[bit]],
                vec![next_pc[bit]],
            ));
            relation.add(BitRow::new(
                vec![pc[bit]],
                vec![one],
                vec![add_offset as VarId + pc_add.a[bit]],
            ));
            relation.add(BitRow::new(
                vec![next_pc[bit]],
                vec![one],
                vec![add_offset as VarId + pc_add.out[bit]],
            ));
            let constant = add_offset as VarId + pc_add.b[bit];
            if bit == 2 {
                relation.add(BitRow::new(vec![constant], vec![one], vec![one]));
            } else {
                relation.add(BitRow::new(vec![constant], vec![one], Vec::new()));
            }
        }
        relation.add(BitRow::new(
            vec![add_offset as VarId + pc_add.gate],
            vec![one],
            vec![one],
        ));
        Self {
            width,
            instr,
            pc_add,
            pc,
            next_pc,
            relation,
        }
    }

    fn witness_at(&self, pc: u64, rs1: u64, imm: u64, value: u64) -> Vec<bool> {
        let mut bits = self.instr.witness(rs1, imm, value, true);
        let addition = self.pc_add.witness(pc, 4, true);
        bits.extend(addition);
        bits.resize(self.relation.num_vars, false);
        for bit in 0..self.width {
            bits[self.pc[bit]] = (pc >> bit) & 1 == 1;
            bits[self.next_pc[bit]] = ((pc + 4) >> bit) & 1 == 1;
        }
        bits
    }
}

impl GatedRowLike for MemPcRow {
    fn relation(&self) -> &BitRelation {
        &self.relation
    }
    fn packed_companion_system(&self) -> magnetar_constraint::ConstraintSystem {
        self.relation.to_system()
    }
    fn width(&self) -> usize {
        self.width
    }
    fn pc(&self) -> &[magnetar_constraint::VarId] {
        &self.pc
    }
    fn next_pc(&self) -> &[magnetar_constraint::VarId] {
        &self.next_pc
    }
    fn one(&self) -> magnetar_constraint::VarId {
        self.instr.adder.gate
    }
}

pub fn prove_mem_pc_batch_bits<B: magnetar_proof::BitPcs>(
    width: usize,
    cycles: usize,
    initial_pc: u64,
    final_pc: u64,
    backend: &B,
) -> Result<LockstepBatch<B>, RuntimeError> {
    use magnetar_proof::prove_lockstep_bits;

    let row = MemPcRow::new(width);
    let system = row.relation.to_system();
    let witness = row
        .relation
        .to_witness(&row.witness_at(initial_pc, 0x10, 0, 0x40));
    system
        .check(&witness)
        .map_err(|error| RuntimeError::Proof(format!("mem+PC row witness: {error}")))?;
    let (base_cols, s1, s2) = gated_shared_matrices(&row, cycles, Some((initial_pc, final_pc)))?;
    let mut bits = Vec::with_capacity(cycles * base_cols);
    for index in 0..cycles {
        let pc = initial_pc + 4 * index as u64;
        let mut witness = row.witness_at(pc, 0x10 + index as u64, 0, 0x40 + index as u64);
        witness.resize(base_cols, false);
        bits.extend(witness);
    }
    let layout = segment_layout(bits.len())?;
    let proof = prove_lockstep_bits(
        &bits, &s1[0], &s1[1], &s1[2], &s2[0], &s2[1], &s2[2], &layout, backend,
    )
    .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    Ok((proof, layout))
}

pub fn verify_mem_pc_batch_bits<B: magnetar_proof::BitPcs>(
    width: usize,
    cycles: usize,
    initial_pc: u64,
    final_pc: u64,
    proof: &LockstepProof<B::Commitment, B::Opening>,
    layout: &WitnessLayout,
    backend: &B,
) -> Result<(), RuntimeError> {
    use magnetar_proof::verify_lockstep_bits;

    let row = MemPcRow::new(width);
    let (_, s1, s2) = gated_shared_matrices(&row, cycles, Some((initial_pc, final_pc)))?;
    verify_lockstep_bits(
        &s1[0], &s1[1], &s1[2], &s2[0], &s2[1], &s2[2], layout, proof, backend,
    )
    .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    Ok(())
}

struct DivPcRow {
    width: usize,
    instr: crate::div_row::GatedDivRow,
    pc_add: crate::simd_f2::GatedBitAdder,
    pc: Vec<magnetar_constraint::VarId>,
    next_pc: Vec<magnetar_constraint::VarId>,
    relation: BitRelation,
    one: magnetar_constraint::VarId,
}

impl DivPcRow {
    fn new(width: usize) -> Self {
        use magnetar_constraint::VarId;
        let instr = crate::div_row::GatedDivRow::new(width);
        let pc_add = crate::simd_f2::GatedBitAdder::new(width);
        let mut relation = instr.relation.clone();
        let add_offset = relation.num_vars;
        relation.num_vars += pc_add.relation.num_vars;
        for row in &pc_add.relation.rows {
            let shift =
                |vars: &[VarId]| vars.iter().map(|var| *var + add_offset).collect::<Vec<_>>();
            relation.add(BitRow::new(shift(&row.a), shift(&row.b), shift(&row.c)));
        }
        let pc = (relation.num_vars..relation.num_vars + width)
            .map(|var| var as VarId)
            .collect::<Vec<_>>();
        relation.num_vars += width;
        let next_pc = (relation.num_vars..relation.num_vars + width)
            .map(|var| var as VarId)
            .collect::<Vec<_>>();
        relation.num_vars += width;
        let one = (instr.add_offset + instr.add_alu.one) as VarId;
        for bit in 0..width {
            relation.add(BitRow::new(vec![pc[bit]], vec![pc[bit]], vec![pc[bit]]));
            relation.add(BitRow::new(
                vec![next_pc[bit]],
                vec![next_pc[bit]],
                vec![next_pc[bit]],
            ));
            relation.add(BitRow::new(
                vec![pc[bit]],
                vec![one],
                vec![add_offset as VarId + pc_add.a[bit]],
            ));
            relation.add(BitRow::new(
                vec![next_pc[bit]],
                vec![one],
                vec![add_offset as VarId + pc_add.out[bit]],
            ));
            let constant = add_offset as VarId + pc_add.b[bit];
            if bit == 2 {
                relation.add(BitRow::new(vec![constant], vec![one], vec![one]));
            } else {
                relation.add(BitRow::new(vec![constant], vec![one], Vec::new()));
            }
        }
        relation.add(BitRow::new(
            vec![add_offset as VarId + pc_add.gate],
            vec![one],
            vec![one],
        ));
        Self {
            width,
            instr,
            pc_add,
            pc,
            next_pc,
            relation,
            one,
        }
    }

    fn witness_at(&self, pc: u64, num: u64, den: u64) -> Vec<bool> {
        let mut bits = self.instr.witness(num, den);
        let addition = self.pc_add.witness(pc, 4, true);
        bits.extend(addition);
        bits.resize(self.relation.num_vars, false);
        for bit in 0..self.width {
            bits[self.pc[bit]] = (pc >> bit) & 1 == 1;
            bits[self.next_pc[bit]] = ((pc + 4) >> bit) & 1 == 1;
        }
        bits
    }
}

impl GatedRowLike for DivPcRow {
    fn relation(&self) -> &BitRelation {
        &self.relation
    }
    fn packed_companion_system(&self) -> magnetar_constraint::ConstraintSystem {
        self.relation.to_system()
    }
    fn width(&self) -> usize {
        self.width
    }
    fn pc(&self) -> &[magnetar_constraint::VarId] {
        &self.pc
    }
    fn next_pc(&self) -> &[magnetar_constraint::VarId] {
        &self.next_pc
    }
    fn one(&self) -> magnetar_constraint::VarId {
        self.one
    }
}

pub fn prove_div_pc_batch_bits<B: magnetar_proof::BitPcs>(
    width: usize,
    cycles: usize,
    initial_pc: u64,
    final_pc: u64,
    backend: &B,
) -> Result<LockstepBatch<B>, RuntimeError> {
    use magnetar_proof::prove_lockstep_bits;

    let row = DivPcRow::new(width);
    let system = row.relation.to_system();
    let witness = row
        .relation
        .to_witness(&row.witness_at(initial_pc, 0x60, 3));
    system
        .check(&witness)
        .map_err(|error| RuntimeError::Proof(format!("div+PC row witness: {error}")))?;
    let (base_cols, s1, s2) = gated_shared_matrices(&row, cycles, Some((initial_pc, final_pc)))?;
    let mut bits = Vec::with_capacity(cycles * base_cols);
    for index in 0..cycles {
        let pc = initial_pc + 4 * index as u64;
        let mut witness = row.witness_at(pc, 0x60 + (index as u64 % 16), 3);
        witness.resize(base_cols, false);
        bits.extend(witness);
    }
    let layout = segment_layout(bits.len())?;
    let proof = prove_lockstep_bits(
        &bits, &s1[0], &s1[1], &s1[2], &s2[0], &s2[1], &s2[2], &layout, backend,
    )
    .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    Ok((proof, layout))
}

pub fn verify_div_pc_batch_bits<B: magnetar_proof::BitPcs>(
    width: usize,
    cycles: usize,
    initial_pc: u64,
    final_pc: u64,
    proof: &LockstepProof<B::Commitment, B::Opening>,
    layout: &WitnessLayout,
    backend: &B,
) -> Result<(), RuntimeError> {
    use magnetar_proof::verify_lockstep_bits;

    let row = DivPcRow::new(width);
    let (_, s1, s2) = gated_shared_matrices(&row, cycles, Some((initial_pc, final_pc)))?;
    verify_lockstep_bits(
        &s1[0], &s1[1], &s1[2], &s2[0], &s2[1], &s2[2], layout, proof, backend,
    )
    .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    Ok(())
}

struct SDivPcRow {
    width: usize,
    instr: crate::signed_div_row::SignedDivRow,
    pc_add: crate::simd_f2::GatedBitAdder,
    pc: Vec<magnetar_constraint::VarId>,
    next_pc: Vec<magnetar_constraint::VarId>,
    relation: BitRelation,
    one: magnetar_constraint::VarId,
}

impl SDivPcRow {
    fn new(width: usize) -> Self {
        use magnetar_constraint::VarId;
        let instr = crate::signed_div_row::SignedDivRow::new(width);
        let pc_add = crate::simd_f2::GatedBitAdder::new(width);
        let mut relation = instr.relation.clone();
        let add_offset = relation.num_vars;
        relation.num_vars += pc_add.relation.num_vars;
        for row in &pc_add.relation.rows {
            let shift =
                |vars: &[VarId]| vars.iter().map(|var| *var + add_offset).collect::<Vec<_>>();
            relation.add(BitRow::new(shift(&row.a), shift(&row.b), shift(&row.c)));
        }
        let pc = (relation.num_vars..relation.num_vars + width)
            .map(|var| var as VarId)
            .collect::<Vec<_>>();
        relation.num_vars += width;
        let next_pc = (relation.num_vars..relation.num_vars + width)
            .map(|var| var as VarId)
            .collect::<Vec<_>>();
        relation.num_vars += width;
        let one = instr.one;
        for bit in 0..width {
            relation.add(BitRow::new(vec![pc[bit]], vec![pc[bit]], vec![pc[bit]]));
            relation.add(BitRow::new(
                vec![next_pc[bit]],
                vec![next_pc[bit]],
                vec![next_pc[bit]],
            ));
            relation.add(BitRow::new(
                vec![pc[bit]],
                vec![one],
                vec![add_offset as VarId + pc_add.a[bit]],
            ));
            relation.add(BitRow::new(
                vec![next_pc[bit]],
                vec![one],
                vec![add_offset as VarId + pc_add.out[bit]],
            ));
            let constant = add_offset as VarId + pc_add.b[bit];
            if bit == 2 {
                relation.add(BitRow::new(vec![constant], vec![one], vec![one]));
            } else {
                relation.add(BitRow::new(vec![constant], vec![one], Vec::new()));
            }
        }
        relation.add(BitRow::new(
            vec![add_offset as VarId + pc_add.gate],
            vec![one],
            vec![one],
        ));
        Self {
            width,
            instr,
            pc_add,
            pc,
            next_pc,
            relation,
            one,
        }
    }

    fn witness_at(&self, pc: u64, num: u64, den: u64) -> Vec<bool> {
        let mut bits = self.instr.witness(num, den);
        let addition = self.pc_add.witness(pc, 4, true);
        bits.extend(addition);
        bits.resize(self.relation.num_vars, false);
        for bit in 0..self.width {
            bits[self.pc[bit]] = (pc >> bit) & 1 == 1;
            bits[self.next_pc[bit]] = ((pc + 4) >> bit) & 1 == 1;
        }
        bits
    }
}

impl GatedRowLike for SDivPcRow {
    fn relation(&self) -> &BitRelation {
        &self.relation
    }
    fn packed_companion_system(&self) -> magnetar_constraint::ConstraintSystem {
        self.relation.to_system()
    }
    fn width(&self) -> usize {
        self.width
    }
    fn pc(&self) -> &[magnetar_constraint::VarId] {
        &self.pc
    }
    fn next_pc(&self) -> &[magnetar_constraint::VarId] {
        &self.next_pc
    }
    fn one(&self) -> magnetar_constraint::VarId {
        self.one
    }
}

pub fn prove_sdiv_pc_batch_bits<B: magnetar_proof::BitPcs>(
    width: usize,
    cycles: usize,
    initial_pc: u64,
    final_pc: u64,
    backend: &B,
) -> Result<LockstepBatch<B>, RuntimeError> {
    use magnetar_proof::prove_lockstep_bits;

    let row = SDivPcRow::new(width);
    let system = row.relation.to_system();
    let witness = row
        .relation
        .to_witness(&row.witness_at(initial_pc, 0x20, 3));
    system
        .check(&witness)
        .map_err(|error| RuntimeError::Proof(format!("sdiv+PC row witness: {error}")))?;
    let (base_cols, s1, s2) = gated_shared_matrices(&row, cycles, Some((initial_pc, final_pc)))?;
    let mut bits = Vec::with_capacity(cycles * base_cols);
    for index in 0..cycles {
        let pc = initial_pc + 4 * index as u64;
        let mut witness = row.witness_at(pc, 0x20 + (index as u64 % 16), 3);
        witness.resize(base_cols, false);
        bits.extend(witness);
    }
    let layout = segment_layout(bits.len())?;
    let proof = prove_lockstep_bits(
        &bits, &s1[0], &s1[1], &s1[2], &s2[0], &s2[1], &s2[2], &layout, backend,
    )
    .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    Ok((proof, layout))
}

pub fn verify_sdiv_pc_batch_bits<B: magnetar_proof::BitPcs>(
    width: usize,
    cycles: usize,
    initial_pc: u64,
    final_pc: u64,
    proof: &LockstepProof<B::Commitment, B::Opening>,
    layout: &WitnessLayout,
    backend: &B,
) -> Result<(), RuntimeError> {
    use magnetar_proof::verify_lockstep_bits;

    let row = SDivPcRow::new(width);
    let (_, s1, s2) = gated_shared_matrices(&row, cycles, Some((initial_pc, final_pc)))?;
    verify_lockstep_bits(
        &s1[0], &s1[1], &s1[2], &s2[0], &s2[1], &s2[2], layout, proof, backend,
    )
    .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    Ok(())
}

struct BranchPcRow {
    width: usize,
    instr: crate::branch_row::GatedBranchRow,
    pc: Vec<magnetar_constraint::VarId>,
    next_pc: Vec<magnetar_constraint::VarId>,
    relation: BitRelation,
}

impl BranchPcRow {
    fn new(width: usize) -> Self {
        use magnetar_constraint::VarId;
        let instr = crate::branch_row::GatedBranchRow::new(width);
        let mut relation = instr.relation.clone();
        let pc = (relation.num_vars..relation.num_vars + width)
            .map(|var| var as VarId)
            .collect::<Vec<_>>();
        relation.num_vars += width;
        let next_pc = (relation.num_vars..relation.num_vars + width)
            .map(|var| var as VarId)
            .collect::<Vec<_>>();
        relation.num_vars += width;
        let one = instr.one;
        for bit in 0..width {
            relation.add(BitRow::new(vec![pc[bit]], vec![pc[bit]], vec![pc[bit]]));
            relation.add(BitRow::new(
                vec![next_pc[bit]],
                vec![next_pc[bit]],
                vec![next_pc[bit]],
            ));
            relation.add(BitRow::new(
                vec![pc[bit]],
                vec![one],
                vec![(instr.target_offset + instr.target_alu.a[bit]) as VarId],
            ));
            relation.add(BitRow::new(
                vec![pc[bit]],
                vec![one],
                vec![(instr.seq_offset + instr.seq_alu.a[bit]) as VarId],
            ));
            relation.add(BitRow::new(
                vec![next_pc[bit]],
                vec![one],
                vec![instr.next[bit]],
            ));
        }
        Self {
            width,
            instr,
            pc,
            next_pc,
            relation,
        }
    }

    fn witness_at(
        &self,
        pc: u64,
        imm: u64,
        rs1: u64,
        rs2: u64,
        kind: crate::branch_row::BranchKind,
    ) -> Vec<bool> {
        let bits = self.instr.witness(pc, imm, rs1, rs2, kind);
        let mut out = bits.clone();
        out.resize(self.relation.num_vars, false);
        for bit in 0..self.width {
            out[self.pc[bit]] = (pc >> bit) & 1 == 1;
            out[self.next_pc[bit]] = bits[self.instr.next[bit]];
        }
        out
    }
}

impl GatedRowLike for BranchPcRow {
    fn relation(&self) -> &BitRelation {
        &self.relation
    }
    fn packed_companion_system(&self) -> magnetar_constraint::ConstraintSystem {
        self.relation.to_system()
    }
    fn width(&self) -> usize {
        self.width
    }
    fn pc(&self) -> &[magnetar_constraint::VarId] {
        &self.pc
    }
    fn next_pc(&self) -> &[magnetar_constraint::VarId] {
        &self.next_pc
    }
    fn one(&self) -> magnetar_constraint::VarId {
        self.instr.one
    }
}

pub fn prove_branch_pc_batch_bits<B: magnetar_proof::BitPcs>(
    width: usize,
    cycles: usize,
    initial_pc: u64,
    final_pc: u64,
    backend: &B,
) -> Result<LockstepBatch<B>, RuntimeError> {
    use magnetar_proof::prove_lockstep_bits;

    let row = BranchPcRow::new(width);
    let system = row.relation.to_system();
    let witness = row.relation.to_witness(&row.witness_at(
        initial_pc,
        8,
        0x12,
        0x12,
        crate::branch_row::BranchKind::Beq,
    ));
    system
        .check(&witness)
        .map_err(|error| RuntimeError::Proof(format!("branch+PC row witness: {error}")))?;
    let (base_cols, s1, s2) = gated_shared_matrices(&row, cycles, Some((initial_pc, final_pc)))?;
    let mut bits = Vec::with_capacity(cycles * base_cols);
    for index in 0..cycles {
        let pc = initial_pc + 8 * index as u64;
        let mut witness = row.witness_at(
            pc,
            8,
            0x12 + index as u64,
            0x12 + index as u64,
            crate::branch_row::BranchKind::Beq,
        );
        witness.resize(base_cols, false);
        bits.extend(witness);
    }
    let layout = segment_layout(bits.len())?;
    let proof = prove_lockstep_bits(
        &bits, &s1[0], &s1[1], &s1[2], &s2[0], &s2[1], &s2[2], &layout, backend,
    )
    .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    Ok((proof, layout))
}

pub fn verify_branch_pc_batch_bits<B: magnetar_proof::BitPcs>(
    width: usize,
    cycles: usize,
    initial_pc: u64,
    final_pc: u64,
    proof: &LockstepProof<B::Commitment, B::Opening>,
    layout: &WitnessLayout,
    backend: &B,
) -> Result<(), RuntimeError> {
    use magnetar_proof::verify_lockstep_bits;

    let row = BranchPcRow::new(width);
    let (_, s1, s2) = gated_shared_matrices(&row, cycles, Some((initial_pc, final_pc)))?;
    verify_lockstep_bits(
        &s1[0], &s1[1], &s1[2], &s2[0], &s2[1], &s2[2], layout, proof, backend,
    )
    .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    Ok(())
}

fn pc_row_virtual_specs(
    width: usize,
    cycles: usize,
    base_cols: usize,
    instr_len: usize,
    pc_start: usize,
) -> Vec<crate::VirtualSegmentSpec> {
    let mut specs = Vec::with_capacity(cycles * 4);
    for cycle in 0..cycles {
        let base = cycle * base_cols;
        let mut push = |name: String, start: usize, len: usize, owner: SegmentOwner| {
            if len > 0 {
                specs.push(crate::VirtualSegmentSpec {
                    name,
                    sources: vec![(base + start, len)],
                    owner,
                    projection: owner.projection(),
                });
            }
        };
        push(format!("instr{cycle}"), 0, instr_len, SegmentOwner::Cpu);
        push(
            format!("pc_add{cycle}"),
            instr_len,
            pc_start.saturating_sub(instr_len),
            SegmentOwner::Cpu,
        );
        push(format!("pc{cycle}"), pc_start, 2 * width, SegmentOwner::Pcs);
        let tail = pc_start + 2 * width;
        push(
            format!("padding{cycle}"),
            tail,
            base_cols.saturating_sub(tail),
            SegmentOwner::Cpu,
        );
    }
    specs
}

pub fn alu_pc_virtual_specs(
    width: usize,
    cycles: usize,
) -> Result<Vec<crate::VirtualSegmentSpec>, RuntimeError> {
    let row = AluPcRow::new(width);
    let (base_cols, _, _) = gated_shared_matrices(&row, cycles, None)?;
    Ok(pc_row_virtual_specs(
        width,
        cycles,
        base_cols,
        row.instr.relation.num_vars,
        row.pc[0],
    ))
}

pub fn shift_pc_virtual_specs(
    width: usize,
    cycles: usize,
) -> Result<Vec<crate::VirtualSegmentSpec>, RuntimeError> {
    let row = ShiftPcRow::new(width);
    let (base_cols, _, _) = gated_shared_matrices(&row, cycles, None)?;
    Ok(pc_row_virtual_specs(
        width,
        cycles,
        base_cols,
        row.instr.relation.num_vars,
        row.pc[0],
    ))
}

pub fn mem_pc_virtual_specs(
    width: usize,
    cycles: usize,
) -> Result<Vec<crate::VirtualSegmentSpec>, RuntimeError> {
    let row = MemPcRow::new(width);
    let (base_cols, _, _) = gated_shared_matrices(&row, cycles, None)?;
    Ok(pc_row_virtual_specs(
        width,
        cycles,
        base_cols,
        row.instr.relation.num_vars,
        row.pc[0],
    ))
}

pub fn mul_pc_virtual_specs(
    width: usize,
    cycles: usize,
) -> Result<Vec<crate::VirtualSegmentSpec>, RuntimeError> {
    let row = MulPcRow::new(width);
    let (base_cols, _, _) = gated_shared_matrices(&row, cycles, None)?;
    Ok(pc_row_virtual_specs(
        width,
        cycles,
        base_cols,
        row.instr.relation.num_vars,
        row.pc[0],
    ))
}

pub fn div_pc_virtual_specs(
    width: usize,
    cycles: usize,
) -> Result<Vec<crate::VirtualSegmentSpec>, RuntimeError> {
    let row = DivPcRow::new(width);
    let (base_cols, _, _) = gated_shared_matrices(&row, cycles, None)?;
    Ok(pc_row_virtual_specs(
        width,
        cycles,
        base_cols,
        row.instr.relation.num_vars,
        row.pc[0],
    ))
}

pub fn branch_pc_virtual_specs(
    width: usize,
    cycles: usize,
) -> Result<Vec<crate::VirtualSegmentSpec>, RuntimeError> {
    let row = BranchPcRow::new(width);
    let (base_cols, _, _) = gated_shared_matrices(&row, cycles, None)?;
    Ok(pc_row_virtual_specs(
        width,
        cycles,
        base_cols,
        row.instr.relation.num_vars,
        row.pc[0],
    ))
}

struct SegmentedPcRow {
    width: usize,
    relation: BitRelation,
    pc: Vec<magnetar_constraint::VarId>,
    next_pc: Vec<magnetar_constraint::VarId>,
    one: magnetar_constraint::VarId,
}

impl GatedRowLike for SegmentedPcRow {
    fn relation(&self) -> &BitRelation {
        &self.relation
    }
    fn packed_companion_system(&self) -> magnetar_constraint::ConstraintSystem {
        self.relation.to_system()
    }
    fn width(&self) -> usize {
        self.width
    }
    fn pc(&self) -> &[magnetar_constraint::VarId] {
        &self.pc
    }
    fn next_pc(&self) -> &[magnetar_constraint::VarId] {
        &self.next_pc
    }
    fn one(&self) -> magnetar_constraint::VarId {
        self.one
    }
}

fn segmented_pc_row<R: GatedRowLike>(
    original: &R,
    instr_len: usize,
    width: usize,
    cycles: usize,
) -> Result<
    (
        SegmentedPcRow,
        Vec<usize>,
        magnetar_constraint::WitnessLayout,
    ),
    RuntimeError,
> {
    use magnetar_constraint::{Segment, SegmentKind, SegmentOwner, WitnessLayout};

    let (original_cols, _, _) = gated_shared_matrices(original, cycles, None)?;
    let pc_start = original.pc()[0];
    let pc_len = 2 * width;
    let instr_size = instr_len.next_power_of_two();
    let add_len = pc_start - instr_len;
    let add_size = if add_len == 0 {
        0
    } else {
        add_len.next_power_of_two()
    };
    let pc_size = pc_len.next_power_of_two();
    let base_cols = (instr_size + add_size + pc_size)
        .next_power_of_two()
        .max(original_cols);
    let mut mapping = vec![usize::MAX; original.relation().num_vars];
    let mut blocks = Vec::new();
    let mut cursor = 0usize;
    for (index, target) in mapping.iter_mut().take(instr_len).enumerate() {
        *target = index;
    }
    blocks.push(("instr".to_string(), cursor, instr_size, SegmentOwner::Cpu));
    cursor += instr_size;
    if add_size > 0 {
        for index in 0..add_len {
            mapping[instr_len + index] = cursor + index;
        }
        blocks.push(("pc_add".to_string(), cursor, add_size, SegmentOwner::Cpu));
        cursor += add_size;
    }
    for index in 0..pc_len {
        mapping[pc_start + index] = cursor + index;
    }
    blocks.push(("pc".to_string(), cursor, pc_size, SegmentOwner::Pcs));
    cursor += pc_size;
    let mut padding_index = 0usize;
    while cursor < base_cols {
        let remaining = base_cols - cursor;
        let mut size = 1usize << (usize::BITS - 1 - remaining.leading_zeros());
        while size > 1 && !cursor.is_multiple_of(size) {
            size >>= 1;
        }
        blocks.push((
            format!("padding{padding_index}"),
            cursor,
            size,
            SegmentOwner::Cpu,
        ));
        padding_index += 1;
        cursor += size;
    }
    let mut relation = BitRelation::new(base_cols - 1);
    for row in &original.relation().rows {
        let map = |vars: &[magnetar_constraint::VarId]| {
            vars.iter().map(|var| mapping[*var]).collect::<Vec<_>>()
        };
        relation.add(BitRow::new(map(&row.a), map(&row.b), map(&row.c)));
    }
    let pc = original
        .pc()
        .iter()
        .map(|var| mapping[*var])
        .collect::<Vec<_>>();
    let next_pc = original
        .next_pc()
        .iter()
        .map(|var| mapping[*var])
        .collect::<Vec<_>>();
    let one = mapping[original.one()];
    let row = SegmentedPcRow {
        width,
        relation,
        pc,
        next_pc,
        one,
    };
    let mut segments = Vec::with_capacity(cycles * blocks.len());
    for cycle in 0..cycles {
        for (name, offset, size, owner) in &blocks {
            segments.push(Segment::new(
                format!("{name}{cycle}"),
                cycle * base_cols + offset,
                *size,
                SegmentKind::Direct,
                *owner,
            ));
        }
    }
    let layout =
        WitnessLayout::new(segments).map_err(|error| RuntimeError::Proof(error.to_string()))?;
    Ok((row, mapping, layout))
}

#[allow(clippy::too_many_arguments)]
fn prove_segmented_pc_batch<B, R, F>(
    original: &R,
    instr_len: usize,
    width: usize,
    cycles: usize,
    initial_pc: u64,
    final_pc: u64,
    pc_step: u64,
    witness: F,
    backend: &B,
) -> Result<LockstepBatch<B>, RuntimeError>
where
    B: magnetar_proof::BitPcs,
    R: GatedRowLike,
    F: Fn(u64) -> Vec<bool>,
{
    use magnetar_proof::prove_lockstep_bits;

    let (row, mapping, layout) = segmented_pc_row(original, instr_len, width, cycles)?;
    let (base_cols, s1, s2) = gated_shared_matrices(&row, cycles, Some((initial_pc, final_pc)))?;
    if base_cols * cycles != layout.total_bits {
        return Err(RuntimeError::Proof(format!(
            "segmented layout mismatch: base={base_cols} cycles={cycles} total={}",
            layout.total_bits
        )));
    }
    let mut bits = Vec::with_capacity(cycles * base_cols);
    for index in 0..cycles {
        let pc = initial_pc + pc_step * index as u64;
        let instance = witness(pc);
        let mut block = vec![false; base_cols];
        for (source, target) in mapping.iter().enumerate() {
            if instance[source] {
                block[*target] = true;
            }
        }
        bits.extend(block);
    }
    let proof = prove_lockstep_bits(
        &bits, &s1[0], &s1[1], &s1[2], &s2[0], &s2[1], &s2[2], &layout, backend,
    )
    .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    Ok((proof, layout))
}

#[allow(clippy::too_many_arguments)]
fn verify_segmented_pc_batch<B, R>(
    original: &R,
    instr_len: usize,
    width: usize,
    cycles: usize,
    initial_pc: u64,
    final_pc: u64,
    proof: &LockstepProof<B::Commitment, B::Opening>,
    layout: &magnetar_constraint::WitnessLayout,
    backend: &B,
) -> Result<(), RuntimeError>
where
    B: magnetar_proof::BitPcs,
    R: GatedRowLike,
{
    use magnetar_proof::verify_lockstep_bits;

    let (row, _, expected) = segmented_pc_row(original, instr_len, width, cycles)?;
    if expected.total_bits != layout.total_bits || expected.segments.len() != layout.segments.len()
    {
        return Err(RuntimeError::Proof("segmented layout mismatch".into()));
    }
    let (_, s1, s2) = gated_shared_matrices(&row, cycles, Some((initial_pc, final_pc)))?;
    verify_lockstep_bits(
        &s1[0], &s1[1], &s1[2], &s2[0], &s2[1], &s2[2], layout, proof, backend,
    )
    .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    Ok(())
}

pub fn prove_alu_pc_segmented_batch_bits<B: magnetar_proof::BitPcs>(
    width: usize,
    cycles: usize,
    initial_pc: u64,
    final_pc: u64,
    backend: &B,
) -> Result<LockstepBatch<B>, RuntimeError> {
    let row = AluPcRow::new(width);
    prove_segmented_pc_batch(
        &row,
        row.instr.relation.num_vars,
        width,
        cycles,
        initial_pc,
        final_pc,
        4,
        |pc| row.witness_at(pc, 0x12, 0x34, crate::simd_f2::GatedAluOp::Add),
        backend,
    )
}

pub fn verify_alu_pc_segmented_batch_bits<B: magnetar_proof::BitPcs>(
    width: usize,
    cycles: usize,
    initial_pc: u64,
    final_pc: u64,
    proof: &LockstepProof<B::Commitment, B::Opening>,
    layout: &magnetar_constraint::WitnessLayout,
    backend: &B,
) -> Result<(), RuntimeError> {
    let row = AluPcRow::new(width);
    verify_segmented_pc_batch(
        &row,
        row.instr.relation.num_vars,
        width,
        cycles,
        initial_pc,
        final_pc,
        proof,
        layout,
        backend,
    )
}

pub fn prove_shift_pc_segmented_batch_bits<B: magnetar_proof::BitPcs>(
    width: usize,
    cycles: usize,
    initial_pc: u64,
    final_pc: u64,
    backend: &B,
) -> Result<LockstepBatch<B>, RuntimeError> {
    let row = ShiftPcRow::new(width);
    prove_segmented_pc_batch(
        &row,
        row.instr.relation.num_vars,
        width,
        cycles,
        initial_pc,
        final_pc,
        4,
        |pc| row.witness_at(pc, 0x12, 2, crate::simd_f2::BitShiftKind::Sll),
        backend,
    )
}

pub fn verify_shift_pc_segmented_batch_bits<B: magnetar_proof::BitPcs>(
    width: usize,
    cycles: usize,
    initial_pc: u64,
    final_pc: u64,
    proof: &LockstepProof<B::Commitment, B::Opening>,
    layout: &magnetar_constraint::WitnessLayout,
    backend: &B,
) -> Result<(), RuntimeError> {
    let row = ShiftPcRow::new(width);
    verify_segmented_pc_batch(
        &row,
        row.instr.relation.num_vars,
        width,
        cycles,
        initial_pc,
        final_pc,
        proof,
        layout,
        backend,
    )
}

pub fn prove_mem_pc_segmented_batch_bits<B: magnetar_proof::BitPcs>(
    width: usize,
    cycles: usize,
    initial_pc: u64,
    final_pc: u64,
    backend: &B,
) -> Result<LockstepBatch<B>, RuntimeError> {
    let row = MemPcRow::new(width);
    prove_segmented_pc_batch(
        &row,
        row.instr.relation.num_vars,
        width,
        cycles,
        initial_pc,
        final_pc,
        4,
        |pc| row.witness_at(pc, 0x10, 0, 0x40),
        backend,
    )
}

pub fn verify_mem_pc_segmented_batch_bits<B: magnetar_proof::BitPcs>(
    width: usize,
    cycles: usize,
    initial_pc: u64,
    final_pc: u64,
    proof: &LockstepProof<B::Commitment, B::Opening>,
    layout: &magnetar_constraint::WitnessLayout,
    backend: &B,
) -> Result<(), RuntimeError> {
    let row = MemPcRow::new(width);
    verify_segmented_pc_batch(
        &row,
        row.instr.relation.num_vars,
        width,
        cycles,
        initial_pc,
        final_pc,
        proof,
        layout,
        backend,
    )
}

pub fn prove_mul_pc_segmented_batch_bits<B: magnetar_proof::BitPcs>(
    width: usize,
    cycles: usize,
    initial_pc: u64,
    final_pc: u64,
    backend: &B,
) -> Result<LockstepBatch<B>, RuntimeError> {
    let row = MulPcRow::new(width);
    prove_segmented_pc_batch(
        &row,
        row.instr.relation.num_vars,
        width,
        cycles,
        initial_pc,
        final_pc,
        4,
        |pc| row.witness_at(pc, 0x12, 0x34),
        backend,
    )
}

pub fn verify_mul_pc_segmented_batch_bits<B: magnetar_proof::BitPcs>(
    width: usize,
    cycles: usize,
    initial_pc: u64,
    final_pc: u64,
    proof: &LockstepProof<B::Commitment, B::Opening>,
    layout: &magnetar_constraint::WitnessLayout,
    backend: &B,
) -> Result<(), RuntimeError> {
    let row = MulPcRow::new(width);
    verify_segmented_pc_batch(
        &row,
        row.instr.relation.num_vars,
        width,
        cycles,
        initial_pc,
        final_pc,
        proof,
        layout,
        backend,
    )
}

pub fn prove_div_pc_segmented_batch_bits<B: magnetar_proof::BitPcs>(
    width: usize,
    cycles: usize,
    initial_pc: u64,
    final_pc: u64,
    backend: &B,
) -> Result<LockstepBatch<B>, RuntimeError> {
    let row = DivPcRow::new(width);
    prove_segmented_pc_batch(
        &row,
        row.instr.relation.num_vars,
        width,
        cycles,
        initial_pc,
        final_pc,
        4,
        |pc| row.witness_at(pc, 0x60, 3),
        backend,
    )
}

pub fn verify_div_pc_segmented_batch_bits<B: magnetar_proof::BitPcs>(
    width: usize,
    cycles: usize,
    initial_pc: u64,
    final_pc: u64,
    proof: &LockstepProof<B::Commitment, B::Opening>,
    layout: &magnetar_constraint::WitnessLayout,
    backend: &B,
) -> Result<(), RuntimeError> {
    let row = DivPcRow::new(width);
    verify_segmented_pc_batch(
        &row,
        row.instr.relation.num_vars,
        width,
        cycles,
        initial_pc,
        final_pc,
        proof,
        layout,
        backend,
    )
}

pub fn prove_branch_pc_segmented_batch_bits<B: magnetar_proof::BitPcs>(
    width: usize,
    cycles: usize,
    initial_pc: u64,
    final_pc: u64,
    backend: &B,
) -> Result<LockstepBatch<B>, RuntimeError> {
    let row = BranchPcRow::new(width);
    prove_segmented_pc_batch(
        &row,
        row.instr.relation.num_vars,
        width,
        cycles,
        initial_pc,
        final_pc,
        8,
        |pc| row.witness_at(pc, 8, 0x12, 0x12, crate::branch_row::BranchKind::Beq),
        backend,
    )
}

pub fn verify_branch_pc_segmented_batch_bits<B: magnetar_proof::BitPcs>(
    width: usize,
    cycles: usize,
    initial_pc: u64,
    final_pc: u64,
    proof: &LockstepProof<B::Commitment, B::Opening>,
    layout: &magnetar_constraint::WitnessLayout,
    backend: &B,
) -> Result<(), RuntimeError> {
    let row = BranchPcRow::new(width);
    verify_segmented_pc_batch(
        &row,
        row.instr.relation.num_vars,
        width,
        cycles,
        initial_pc,
        final_pc,
        proof,
        layout,
        backend,
    )
}

struct MixedAluBranchRow {
    width: usize,
    alu: AluPcRow,
    branch: BranchPcRow,
    mem: MemPcRow,
    shift: ShiftPcRow,
    mul: MulPcRow,
    div: DivPcRow,
    sdiv: SDivPcRow,
    branch_offset: usize,
    mem_offset: usize,
    shift_offset: usize,
    mul_offset: usize,
    div_offset: usize,
    sdiv_offset: usize,
    pc: Vec<magnetar_constraint::VarId>,
    next_pc: Vec<magnetar_constraint::VarId>,
    select_alu: magnetar_constraint::VarId,
    select_branch: magnetar_constraint::VarId,
    select_mem: magnetar_constraint::VarId,
    select_shift: magnetar_constraint::VarId,
    select_mul: magnetar_constraint::VarId,
    select_div: magnetar_constraint::VarId,
    select_sdiv: magnetar_constraint::VarId,
    and_alu: Vec<magnetar_constraint::VarId>,
    and_branch: Vec<magnetar_constraint::VarId>,
    and_mem: Vec<magnetar_constraint::VarId>,
    and_shift: Vec<magnetar_constraint::VarId>,
    and_mul: Vec<magnetar_constraint::VarId>,
    and_div: Vec<magnetar_constraint::VarId>,
    and_sdiv: Vec<magnetar_constraint::VarId>,
    one: magnetar_constraint::VarId,
    relation: BitRelation,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MixedAluBranchInput {
    Alu {
        left: u64,
        right: u64,
        op: crate::simd_f2::GatedAluOp,
    },
    Fetch {
        left: u64,
        right: u64,
        imm: u64,
        kind: crate::branch_row::BranchKind,
    },
    Memory {
        rs1: u64,
        imm: u64,
        value: u64,
    },
    Shift {
        left: u64,
        shamt: u64,
        kind: crate::simd_f2::BitShiftKind,
    },
    Multiply {
        left: u64,
        right: u64,
        high: bool,
        signed_a: bool,
        signed_b: bool,
    },
    Divide {
        num: u64,
        den: u64,
        is_rem: bool,
    },
    SignedDivide {
        num: u64,
        den: u64,
        is_rem: bool,
    },
    Jump {
        target: u64,
    },
}

impl MixedAluBranchInput {
    fn kind(&self) -> u8 {
        match self {
            Self::Alu { .. } => MIXED_ALU,
            Self::Fetch { .. } => MIXED_BRANCH,
            Self::Memory { .. } => MIXED_MEMORY,
            Self::Shift { .. } => MIXED_SHIFT,
            Self::Multiply { .. } => MIXED_MULTIPLY,
            Self::Divide { .. } => MIXED_DIVIDE,
            Self::SignedDivide { .. } => MIXED_SDIV,
            Self::Jump { .. } => MIXED_JUMP,
        }
    }
}

impl MixedAluBranchRow {
    fn new(width: usize) -> Self {
        use magnetar_constraint::VarId;
        let alu = AluPcRow::new(width);
        let branch = BranchPcRow::new(width);
        let mem = MemPcRow::new(width);
        let shift = ShiftPcRow::new(width);
        let mul = MulPcRow::new(width);
        let div = DivPcRow::new(width);
        let sdiv = SDivPcRow::new(width);
        let branch_offset = alu.relation.num_vars;
        let mem_offset = branch_offset + branch.relation.num_vars;
        let shift_offset = mem_offset + mem.relation.num_vars;
        let mul_offset = shift_offset + shift.relation.num_vars;
        let div_offset = mul_offset + mul.relation.num_vars;
        let sdiv_offset = div_offset + div.relation.num_vars;
        let mut relation = alu.relation.clone();
        relation.num_vars += branch.relation.num_vars
            + mem.relation.num_vars
            + shift.relation.num_vars
            + mul.relation.num_vars
            + div.relation.num_vars
            + sdiv.relation.num_vars;
        for (source, offset) in [
            (&branch.relation, branch_offset),
            (&mem.relation, mem_offset),
            (&shift.relation, shift_offset),
            (&mul.relation, mul_offset),
            (&div.relation, div_offset),
            (&sdiv.relation, sdiv_offset),
        ] {
            for row in &source.rows {
                let shift =
                    |vars: &[VarId]| vars.iter().map(|var| *var + offset).collect::<Vec<_>>();
                relation.add(BitRow::new(shift(&row.a), shift(&row.b), shift(&row.c)));
            }
        }
        let take = |relation: &mut BitRelation, n: usize| {
            let start = relation.num_vars;
            relation.num_vars += n;
            (start..start + n).map(|v| v as VarId).collect::<Vec<_>>()
        };
        let pc = take(&mut relation, width);
        let next_pc = take(&mut relation, width);
        let select_alu = relation.num_vars as VarId;
        let select_branch = select_alu + 1;
        let select_mem = select_alu + 2;
        let select_shift = select_alu + 3;
        let select_mul = select_alu + 4;
        let select_div = select_alu + 5;
        let select_sdiv = select_alu + 6;
        relation.num_vars += 7;
        let and_alu = take(&mut relation, width);
        let and_branch = take(&mut relation, width);
        let and_mem = take(&mut relation, width);
        let and_shift = take(&mut relation, width);
        let and_mul = take(&mut relation, width);
        let and_div = take(&mut relation, width);
        let and_sdiv = take(&mut relation, width);
        let one = alu.instr.one;
        for bit in 0..width {
            relation.add(BitRow::new(vec![pc[bit]], vec![pc[bit]], vec![pc[bit]]));
            relation.add(BitRow::new(
                vec![next_pc[bit]],
                vec![next_pc[bit]],
                vec![next_pc[bit]],
            ));
            relation.add(BitRow::new(vec![alu.pc[bit]], vec![one], vec![pc[bit]]));
            relation.add(BitRow::new(
                vec![branch.pc[bit] + branch_offset],
                vec![one],
                vec![pc[bit]],
            ));
            relation.add(BitRow::new(
                vec![mem.pc[bit] + mem_offset],
                vec![one],
                vec![pc[bit]],
            ));
            relation.add(BitRow::new(
                vec![shift.pc[bit] + shift_offset],
                vec![one],
                vec![pc[bit]],
            ));
            relation.add(BitRow::new(
                vec![mul.pc[bit] + mul_offset],
                vec![one],
                vec![pc[bit]],
            ));
            relation.add(BitRow::new(
                vec![div.pc[bit] + div_offset],
                vec![one],
                vec![pc[bit]],
            ));
            relation.add(BitRow::new(
                vec![sdiv.pc[bit] + sdiv_offset],
                vec![one],
                vec![pc[bit]],
            ));
            relation.add(BitRow::new(
                vec![select_alu],
                vec![alu.next_pc[bit]],
                vec![and_alu[bit]],
            ));
            relation.add(BitRow::new(
                vec![select_branch],
                vec![branch.next_pc[bit] + branch_offset],
                vec![and_branch[bit]],
            ));
            relation.add(BitRow::new(
                vec![select_mem],
                vec![mem.next_pc[bit] + mem_offset],
                vec![and_mem[bit]],
            ));
            relation.add(BitRow::new(
                vec![select_shift],
                vec![shift.next_pc[bit] + shift_offset],
                vec![and_shift[bit]],
            ));
            relation.add(BitRow::new(
                vec![select_mul],
                vec![mul.next_pc[bit] + mul_offset],
                vec![and_mul[bit]],
            ));
            relation.add(BitRow::new(
                vec![select_div],
                vec![div.next_pc[bit] + div_offset],
                vec![and_div[bit]],
            ));
            relation.add(BitRow::new(
                vec![select_sdiv],
                vec![sdiv.next_pc[bit] + sdiv_offset],
                vec![and_sdiv[bit]],
            ));
            relation.add(BitRow::new(
                vec![next_pc[bit]],
                vec![one],
                vec![
                    and_alu[bit],
                    and_branch[bit],
                    and_mem[bit],
                    and_shift[bit],
                    and_mul[bit],
                    and_div[bit],
                    and_sdiv[bit],
                ],
            ));
        }
        for selector in [
            select_alu,
            select_branch,
            select_mem,
            select_shift,
            select_mul,
            select_div,
            select_sdiv,
        ] {
            relation.add(BitRow::new(vec![selector], vec![selector], vec![selector]));
        }
        relation.add(BitRow::new(
            vec![
                select_alu,
                select_branch,
                select_mem,
                select_shift,
                select_mul,
                select_div,
                select_sdiv,
            ],
            vec![one],
            vec![one],
        ));
        Self {
            width,
            alu,
            branch,
            mem,
            shift,
            mul,
            div,
            sdiv,
            branch_offset,
            mem_offset,
            shift_offset,
            mul_offset,
            div_offset,
            sdiv_offset,
            pc,
            next_pc,
            select_alu,
            select_branch,
            select_mem,
            select_shift,
            select_mul,
            select_div,
            select_sdiv,
            and_alu,
            and_branch,
            and_mem,
            and_shift,
            and_mul,
            and_div,
            and_sdiv,
            one,
            relation,
        }
    }

    fn witness_at(&self, pc: u64, input: &MixedAluBranchInput) -> Vec<bool> {
        let (left, right, op) = match input {
            MixedAluBranchInput::Alu { left, right, op } => (*left, *right, *op),
            _ => (0, 0, crate::simd_f2::GatedAluOp::Add),
        };
        let (bl, br, imm, kind) = match input {
            MixedAluBranchInput::Fetch {
                left,
                right,
                imm,
                kind,
            } => (*left, *right, *imm, *kind),
            _ => (0, 1, 0, crate::branch_row::BranchKind::Beq),
        };
        let (rs1, mem_imm, value) = match input {
            MixedAluBranchInput::Memory { rs1, imm, value } => (*rs1, *imm, *value),
            _ => (0x10, 0, 0x40),
        };
        let (shift_left, shamt, shift_kind) = match input {
            MixedAluBranchInput::Shift { left, shamt, kind } => (*left, *shamt, *kind),
            _ => (0x12, 2, crate::simd_f2::BitShiftKind::Sll),
        };
        let (mul_left, mul_right) = match input {
            MixedAluBranchInput::Multiply { left, right, .. } => (*left, *right),
            _ => (0x12, 0x34),
        };
        let (num, den) = match input {
            MixedAluBranchInput::Divide { num, den, .. } => (*num, *den),
            _ => (0x60, 3),
        };
        let (snum, sden) = match input {
            MixedAluBranchInput::SignedDivide { num, den, .. } => (*num, *den),
            _ => (0x20, 3),
        };
        let mut bits = self.alu.witness_at(pc, left, right, op);
        bits.extend(self.branch.witness_at(pc, imm, bl, br, kind));
        bits.extend(self.mem.witness_at(pc, rs1, mem_imm, value));
        bits.extend(self.shift.witness_at(pc, shift_left, shamt, shift_kind));
        bits.extend(self.mul.witness_at(pc, mul_left, mul_right));
        bits.extend(self.div.witness_at(pc, num, den));
        bits.extend(self.sdiv.witness_at(pc, snum, sden));
        bits.resize(self.relation.num_vars, false);
        let selected = match input {
            MixedAluBranchInput::Alu { .. } => 0usize,
            MixedAluBranchInput::Fetch { .. } => 1,
            MixedAluBranchInput::Memory { .. } => 2,
            MixedAluBranchInput::Shift { .. } => 3,
            MixedAluBranchInput::Multiply { .. } => 4,
            MixedAluBranchInput::Divide { .. } => 5,
            MixedAluBranchInput::SignedDivide { .. } => 6,
            MixedAluBranchInput::Jump { .. } => 0,
        };
        let next = match selected {
            0 => self.alu.next_pc.clone(),
            1 => self
                .branch
                .next_pc
                .iter()
                .map(|v| *v + self.branch_offset)
                .collect(),
            2 => self
                .mem
                .next_pc
                .iter()
                .map(|v| *v + self.mem_offset)
                .collect(),
            3 => self
                .shift
                .next_pc
                .iter()
                .map(|v| *v + self.shift_offset)
                .collect(),
            4 => self
                .mul
                .next_pc
                .iter()
                .map(|v| *v + self.mul_offset)
                .collect(),
            5 => self
                .div
                .next_pc
                .iter()
                .map(|v| *v + self.div_offset)
                .collect(),
            _ => self
                .sdiv
                .next_pc
                .iter()
                .map(|v| *v + self.sdiv_offset)
                .collect(),
        };
        for bit in 0..self.width {
            bits[self.pc[bit]] = (pc >> bit) & 1 == 1;
            bits[self.next_pc[bit]] = bits[next[bit]];
        }
        bits[self.select_alu] = selected == 0;
        bits[self.select_branch] = selected == 1;
        bits[self.select_mem] = selected == 2;
        bits[self.select_shift] = selected == 3;
        bits[self.select_mul] = selected == 4;
        bits[self.select_div] = selected == 5;
        bits[self.select_sdiv] = selected == 6;
        for bit in 0..self.width {
            bits[self.and_alu[bit]] = bits[self.select_alu] && bits[self.alu.next_pc[bit]];
            bits[self.and_branch[bit]] =
                bits[self.select_branch] && bits[self.branch.next_pc[bit] + self.branch_offset];
            bits[self.and_mem[bit]] =
                bits[self.select_mem] && bits[self.mem.next_pc[bit] + self.mem_offset];
            bits[self.and_shift[bit]] =
                bits[self.select_shift] && bits[self.shift.next_pc[bit] + self.shift_offset];
            bits[self.and_mul[bit]] =
                bits[self.select_mul] && bits[self.mul.next_pc[bit] + self.mul_offset];
            bits[self.and_div[bit]] =
                bits[self.select_div] && bits[self.div.next_pc[bit] + self.div_offset];
            bits[self.and_sdiv[bit]] =
                bits[self.select_sdiv] && bits[self.sdiv.next_pc[bit] + self.sdiv_offset];
        }
        bits
    }
}

impl GatedRowLike for MixedAluBranchRow {
    fn relation(&self) -> &BitRelation {
        &self.relation
    }
    fn packed_companion_system(&self) -> magnetar_constraint::ConstraintSystem {
        self.relation.to_system()
    }
    fn width(&self) -> usize {
        self.width
    }
    fn pc(&self) -> &[magnetar_constraint::VarId] {
        &self.pc
    }
    fn next_pc(&self) -> &[magnetar_constraint::VarId] {
        &self.next_pc
    }
    fn one(&self) -> magnetar_constraint::VarId {
        self.one
    }
}

pub fn prove_alu_branch_pc_batch_bits<B: magnetar_proof::BitPcs>(
    width: usize,
    cycles: usize,
    initial_pc: u64,
    final_pc: u64,
    backend: &B,
) -> Result<LockstepBatch<B>, RuntimeError> {
    use magnetar_proof::prove_lockstep_bits;

    let row = MixedAluBranchRow::new(width);
    let system = row.relation.to_system();
    let witness = row.relation.to_witness(&row.witness_at(
        initial_pc,
        &MixedAluBranchInput::Fetch {
            left: 0,
            right: 1,
            imm: 0,
            kind: crate::branch_row::BranchKind::Beq,
        },
    ));
    system
        .check(&witness)
        .map_err(|error| RuntimeError::Proof(format!("mixed row witness: {error}")))?;
    let (base_cols, s1, s2) = gated_shared_matrices(&row, cycles, Some((initial_pc, final_pc)))?;
    let mut bits = Vec::with_capacity(cycles * base_cols);
    for index in 0..cycles {
        let pc = initial_pc + 4 * index as u64;
        let input = if index % 2 == 0 {
            MixedAluBranchInput::Fetch {
                left: index as u64,
                right: index as u64 + 1,
                imm: 0,
                kind: crate::branch_row::BranchKind::Beq,
            }
        } else {
            MixedAluBranchInput::Alu {
                left: index as u64,
                right: 3,
                op: crate::simd_f2::GatedAluOp::Add,
            }
        };
        let mut witness = row.witness_at(pc, &input);
        witness.resize(base_cols, false);
        bits.extend(witness);
    }
    let layout = segment_layout(bits.len())?;
    let proof = prove_lockstep_bits(
        &bits, &s1[0], &s1[1], &s1[2], &s2[0], &s2[1], &s2[2], &layout, backend,
    )
    .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    Ok((proof, layout))
}

pub fn verify_alu_branch_pc_batch_bits<B: magnetar_proof::BitPcs>(
    width: usize,
    cycles: usize,
    initial_pc: u64,
    final_pc: u64,
    proof: &LockstepProof<B::Commitment, B::Opening>,
    layout: &magnetar_constraint::WitnessLayout,
    backend: &B,
) -> Result<(), RuntimeError> {
    use magnetar_proof::verify_lockstep_bits;

    let row = MixedAluBranchRow::new(width);
    let (_, s1, s2) = gated_shared_matrices(&row, cycles, Some((initial_pc, final_pc)))?;
    verify_lockstep_bits(
        &s1[0], &s1[1], &s1[2], &s2[0], &s2[1], &s2[2], layout, proof, backend,
    )
    .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    Ok(())
}

pub const MIXED_ALU: u8 = 1 << 0;
pub const MIXED_BRANCH: u8 = 1 << 1;
pub const MIXED_MEMORY: u8 = 1 << 2;
pub const MIXED_SHIFT: u8 = 1 << 3;
pub const MIXED_MULTIPLY: u8 = 1 << 4;
pub const MIXED_DIVIDE: u8 = 1 << 5;
pub const MIXED_SDIV: u8 = 1 << 6;
pub const MIXED_JUMP: u8 = 1 << 7;

pub fn mixed_rows_component_mask(rows: &[(u64, MixedAluBranchInput)]) -> u8 {
    rows.iter().fold(0u8, |mask, (_, input)| {
        mask | match input {
            MixedAluBranchInput::Alu { .. } => MIXED_ALU,
            MixedAluBranchInput::Fetch { .. } => MIXED_BRANCH,
            MixedAluBranchInput::Memory { .. } => MIXED_MEMORY,
            MixedAluBranchInput::Shift { .. } => MIXED_SHIFT,
            MixedAluBranchInput::Multiply { .. } => MIXED_MULTIPLY,
            MixedAluBranchInput::Divide { .. } => MIXED_DIVIDE,
            MixedAluBranchInput::SignedDivide { .. } => MIXED_SDIV,
            MixedAluBranchInput::Jump { .. } => MIXED_JUMP,
        }
    })
}

/// Number of witness variables in a dynamic mixed row for diagnostics.
pub fn mixed_row_relation_vars(mask: u8, width: usize) -> Result<usize, RuntimeError> {
    Ok(DynamicMixedRow::build(mask, width)?.relation.num_vars)
}

pub fn mixed_trace_component_mask(
    trace: &magnetar_spec::Trace,
    width: usize,
) -> Result<u8, RuntimeError> {
    Ok(mixed_rows_component_mask(
        &mixed_alu_branch_rows_from_trace(trace, width)?,
    ))
}

fn branch_taken(input: &MixedAluBranchInput) -> bool {
    let MixedAluBranchInput::Fetch {
        left,
        right,
        kind,
        ..
    } = input
    else {
        return false;
    };
    match kind {
        crate::branch_row::BranchKind::Beq => left == right,
        crate::branch_row::BranchKind::Bne => left != right,
        crate::branch_row::BranchKind::Blt => (*left as i64) < (*right as i64),
        crate::branch_row::BranchKind::Bge => (*left as i64) >= (*right as i64),
        crate::branch_row::BranchKind::Bltu => left < right,
        crate::branch_row::BranchKind::Bgeu => left >= right,
    }
}

pub(crate) fn row_pc_correction(
    row: Option<&magnetar_spec::TraceRow>,
    input: &MixedAluBranchInput,
) -> bool {
    let Some(row) = row else {
        return false;
    };
    if row.instruction_len != 2 {
        return false;
    }
    match input {
        MixedAluBranchInput::Jump { .. } => false,
        MixedAluBranchInput::Fetch { .. } => !branch_taken(input),
        _ => true,
    }
}

/// Bits of `value`, lowest first.
fn claim_bits(value: u64, width: usize) -> impl Iterator<Item = bool> {
    (0..width).map(move |bit| (value >> bit) & 1 == 1)
}

fn push_bits(
    out: &mut Vec<(magnetar_constraint::VarId, bool)>,
    vars: &[magnetar_constraint::VarId],
    value: u64,
) {
    for (var, bit) in vars.iter().zip(claim_bits(value, vars.len())) {
        out.push((*var, bit));
    }
}

/// PC correction for a row decoded from claim data (the trace version only
/// reads `instruction_len` and the decoded input).
pub(crate) fn row_pc_correction_from_input(instruction_len: u8, input: &MixedAluBranchInput) -> bool {
    if instruction_len != 2 {
        return false;
    }
    match input {
        MixedAluBranchInput::Jump { .. } => false,
        MixedAluBranchInput::Fetch { .. } => !branch_taken(input),
        _ => true,
    }
}

pub fn mixed_alu_branch_rows_from_trace(
    trace: &magnetar_spec::Trace,
    width: usize,
) -> Result<Vec<(u64, MixedAluBranchInput)>, RuntimeError> {
    mixed_alu_branch_rows_from_trace_mode(trace, width, false)
}

/// Dynamic-row mapping that encodes the halt/ecall row as a jump so the
/// smaller MIXED_JUMP component replaces the branch component.
pub fn mixed_alu_branch_rows_from_trace_dynamic(
    trace: &magnetar_spec::Trace,
    width: usize,
) -> Result<Vec<(u64, MixedAluBranchInput)>, RuntimeError> {
    mixed_alu_branch_rows_from_trace_mode(trace, width, true)
}

fn dynamic_padding_input(mask: u8, final_pc: u64) -> MixedAluBranchInput {
    if mask & MIXED_BRANCH != 0 {
        MixedAluBranchInput::Fetch {
            left: 0,
            right: 0,
            imm: 0,
            kind: crate::branch_row::BranchKind::Beq,
        }
    } else if mask & MIXED_JUMP != 0 {
        MixedAluBranchInput::Jump { target: final_pc }
    } else {
        MixedAluBranchInput::Alu {
            left: 0,
            right: 0,
            op: crate::simd_f2::GatedAluOp::Add,
        }
    }
}

/// Proof-only counterpart of [`mixed_alu_branch_rows_from_trace_dynamic`].
///
/// Decodes the per-cycle CPU row inputs from the authenticated claim rows the
/// proof already carries (instruction word/length, register values, memory
/// accesses) instead of a `Trace`. Returns `None` when a row cannot be decoded
/// from claim data alone (the claim does not record the micro-op kind, so a
/// fetch row is indistinguishable), letting callers fall back to the trace
/// path.
/// Like [`mixed_alu_branch_rows_from_claims`], but also reports whether the
/// row's `rd` is produced by the decoded row circuit (the claim layer binds it
/// only then; syscall and other fallback rows write `rd` outside the ALU).
pub(crate) fn mixed_alu_branch_rows_and_flags_from_claims(
    claims: &[crate::trace_claims::TraceClaim],
) -> Option<Vec<(u64, MixedAluBranchInput, bool)>> {
    let workers = std::thread::available_parallelism()
        .map(|count| count.get())
        .unwrap_or(1)
        .clamp(1, 32)
        .min(claims.len().max(1));
    if workers <= 1 || claims.len() < 4096 {
        return claims.iter().map(claim_row_input).collect();
    }
    let chunk = claims.len().div_ceil(workers);
    let parts = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for start in (0..claims.len()).step_by(chunk) {
            let end = (start + chunk).min(claims.len());
            let slice = &claims[start..end];
            handles.push(scope.spawn(move || {
                slice
                    .iter()
                    .map(claim_row_input)
                    .collect::<Option<Vec<_>>>()
            }));
        }
        handles
            .into_iter()
            .map(|handle| handle.join().expect("claim row worker"))
            .collect::<Vec<_>>()
    });
    let mut rows = Vec::with_capacity(claims.len());
    for part in parts {
        rows.extend(part?);
    }
    Some(rows)
}

/// Decode one claim row into its row-circuit input; `None` when the claim data
/// cannot reproduce the row (the caller then falls back to the trace).
fn claim_row_input(
    claim: &crate::trace_claims::TraceClaim,
) -> Option<(u64, MixedAluBranchInput, bool)> {
    use crate::simd_f2::{GatedAluOp, GatedCpuRowInput};

    let instruction = if claim.instruction_len == 4 {
        magnetar_spec::decode(claim.instruction_word).ok()?
    } else {
        magnetar_spec::decode_compressed((claim.instruction_word & 0xffff) as u16).ok()?
    };
    let op = instruction.op;
    let input = if matches!(op, magnetar_spec::Op::Ecall | magnetar_spec::Op::Ebreak)
        && claim.next_pc == claim.pc
    {
        GatedCpuRowInput::Branch {
            left: 0,
            right: 0,
            imm: 0,
            kind: crate::branch_row::BranchKind::Beq,
        }
    } else if op == magnetar_spec::Op::Auipc {
        GatedCpuRowInput::Alu {
            left: claim.pc,
            right: instruction.imm as u64,
            op: GatedAluOp::Auipc,
        }
    } else if op == magnetar_spec::Op::Jal {
        GatedCpuRowInput::Alu {
            left: claim.pc,
            right: instruction.imm as u64,
            op: GatedAluOp::Jal,
        }
    } else if op == magnetar_spec::Op::Jalr {
        GatedCpuRowInput::Alu {
            left: claim.rs1_value,
            right: instruction.imm as u64,
            op: GatedAluOp::Jalr,
        }
    } else if matches!(op, magnetar_spec::Op::Div | magnetar_spec::Op::Rem) {
        GatedCpuRowInput::SDiv {
            num: claim.rs1_value,
            den: claim.rs2_value,
            out: claim.rd_value,
            is_rem: op == magnetar_spec::Op::Rem,
        }
    } else if matches!(op, magnetar_spec::Op::Divu | magnetar_spec::Op::Remu) {
        GatedCpuRowInput::Div {
            num: claim.rs1_value,
            den: claim.rs2_value,
            out: claim.rd_value,
            is_rem: op == magnetar_spec::Op::Remu,
        }
    } else if matches!(
        op,
        magnetar_spec::Op::Mul
            | magnetar_spec::Op::Mulhu
            | magnetar_spec::Op::Mulh
            | magnetar_spec::Op::Mulhsu
    ) {
        GatedCpuRowInput::Mul {
            left: claim.rs1_value,
            right: claim.rs2_value,
            out: claim.rd_value,
            high: matches!(
                op,
                magnetar_spec::Op::Mulhu | magnetar_spec::Op::Mulh | magnetar_spec::Op::Mulhsu
            ),
            signed_a: matches!(op, magnetar_spec::Op::Mulh | magnetar_spec::Op::Mulhsu),
            signed_b: op == magnetar_spec::Op::Mulh,
        }
    } else if matches!(
        op,
        magnetar_spec::Op::Beq
            | magnetar_spec::Op::Bne
            | magnetar_spec::Op::Blt
            | magnetar_spec::Op::Bge
            | magnetar_spec::Op::Bltu
            | magnetar_spec::Op::Bgeu
    ) {
        GatedCpuRowInput::Branch {
            left: claim.rs1_value,
            right: claim.rs2_value,
            imm: instruction.imm as u64,
            kind: match op {
                magnetar_spec::Op::Beq => crate::branch_row::BranchKind::Beq,
                magnetar_spec::Op::Bne => crate::branch_row::BranchKind::Bne,
                magnetar_spec::Op::Blt => crate::branch_row::BranchKind::Blt,
                magnetar_spec::Op::Bge => crate::branch_row::BranchKind::Bge,
                magnetar_spec::Op::Bltu => crate::branch_row::BranchKind::Bltu,
                _ => crate::branch_row::BranchKind::Bgeu,
            },
        }
    } else if let Some(kind) = match op {
        magnetar_spec::Op::Sll | magnetar_spec::Op::Slli => {
            Some(crate::simd_f2::BitShiftKind::Sll)
        }
        magnetar_spec::Op::Srl | magnetar_spec::Op::Srli => {
            Some(crate::simd_f2::BitShiftKind::Srl)
        }
        magnetar_spec::Op::Sra | magnetar_spec::Op::Srai => {
            Some(crate::simd_f2::BitShiftKind::Sra)
        }
        _ => None,
    } {
        let shamt = match op {
            magnetar_spec::Op::Slli | magnetar_spec::Op::Srli | magnetar_spec::Op::Srai => {
                u64::from(instruction.shamt)
            }
            _ => claim.rs2_value,
        };
        GatedCpuRowInput::Shift {
            left: claim.rs1_value,
            shamt,
            kind,
        }
    } else if let Some(access) = claim.memory.first() {
        let imm = instruction.imm as u64;
        let value = if access.is_write {
            access.value
        } else {
            claim.rd_value
        };
        GatedCpuRowInput::Memory {
            rs1: claim.rs1_value,
            imm,
            value,
            is_mem: true,
        }
    } else {
        let Some(step) = crate::step_op_for(op) else {
            return Some((
                claim.pc,
                MixedAluBranchInput::Alu {
                    left: 0,
                    right: 0,
                    op: GatedAluOp::Add,
                },
                false,
            ));
        };
        if crate::w_step_op_for(op).is_some()
            || op.amo_width().is_some()
            || crate::branch_op_for(op).is_some()
        {
            return Some((
                claim.pc,
                MixedAluBranchInput::Alu {
                    left: 0,
                    right: 0,
                    op: GatedAluOp::Add,
                },
                false,
            ));
        }
        let imm = instruction.imm as u64;
        let (gated_op, right) = match step {
            magnetar_cpu::StepOp::Xor => (GatedAluOp::Xor, claim.rs2_value),
            magnetar_cpu::StepOp::And => (GatedAluOp::And, claim.rs2_value),
            magnetar_cpu::StepOp::Or => (GatedAluOp::Or, claim.rs2_value),
            magnetar_cpu::StepOp::Add => (GatedAluOp::Add, claim.rs2_value),
            magnetar_cpu::StepOp::Sub => (GatedAluOp::Sub, claim.rs2_value),
            magnetar_cpu::StepOp::Sltu => (GatedAluOp::Sltu, claim.rs2_value),
            magnetar_cpu::StepOp::Slt => (GatedAluOp::Slt, claim.rs2_value),
            magnetar_cpu::StepOp::Lui => (GatedAluOp::Lui, claim.rs2_value),
            magnetar_cpu::StepOp::Addi => (GatedAluOp::Add, imm),
            magnetar_cpu::StepOp::Xori => (GatedAluOp::Xor, imm),
            magnetar_cpu::StepOp::Ori => (GatedAluOp::Or, imm),
            magnetar_cpu::StepOp::Andi => (GatedAluOp::And, imm),
            magnetar_cpu::StepOp::Slti => (GatedAluOp::Slt, imm),
            magnetar_cpu::StepOp::Sltiu => (GatedAluOp::Sltu, imm),
            // The trace decoder stops here; the claim cannot reproduce the
            // remaining rows, so the caller falls back.
            _ => return None,
        };
        GatedCpuRowInput::Alu {
            left: claim.rs1_value,
            right,
            op: gated_op,
        }
    };
    Some((claim.pc, mixed_input_from_gated(claim.pc, input, true)?, true))
}

fn mixed_input_from_gated(
    pc: u64,
    input: crate::simd_f2::GatedCpuRowInput,
    halt_as_jump: bool,
) -> Option<MixedAluBranchInput> {
    use crate::simd_f2::GatedCpuRowInput;
    Some(match input {
        GatedCpuRowInput::Alu {
            left,
            right,
            op: crate::simd_f2::GatedAluOp::Jal,
        }
        | GatedCpuRowInput::Alu {
            left,
            right,
            op: crate::simd_f2::GatedAluOp::Jalr,
        } => MixedAluBranchInput::Jump {
            target: left.wrapping_add(right) & !1,
        },
        GatedCpuRowInput::Alu { left, right, op } => {
            MixedAluBranchInput::Alu { left, right, op }
        }
        GatedCpuRowInput::Branch {
            left,
            right,
            imm,
            kind,
        } => {
            if halt_as_jump
                && left == 0
                && right == 0
                && imm == 0
                && kind == crate::branch_row::BranchKind::Beq
            {
                MixedAluBranchInput::Jump { target: pc }
            } else {
                MixedAluBranchInput::Fetch {
                    left,
                    right,
                    imm,
                    kind,
                }
            }
        }
        GatedCpuRowInput::Memory {
            rs1,
            imm,
            value,
            is_mem: true,
        } => MixedAluBranchInput::Memory { rs1, imm, value },
        GatedCpuRowInput::Shift { left, shamt, kind } => {
            MixedAluBranchInput::Shift { left, shamt, kind }
        }
        GatedCpuRowInput::Mul {
            left,
            right,
            high,
            signed_a,
            signed_b,
            ..
        } => MixedAluBranchInput::Multiply {
            left,
            right,
            high,
            signed_a,
            signed_b,
        },
        GatedCpuRowInput::Div { num, den, is_rem, .. } => {
            MixedAluBranchInput::Divide { num, den, is_rem }
        }
        GatedCpuRowInput::SDiv { num, den, .. } => MixedAluBranchInput::SignedDivide {
            num,
            den,
            is_rem: false,
        },
        _ => return None,
    })
}

fn mixed_alu_branch_rows_from_trace_mode(
    trace: &magnetar_spec::Trace,
    width: usize,
    halt_as_jump: bool,
) -> Result<Vec<(u64, MixedAluBranchInput)>, RuntimeError> {
    use crate::simd_f2::GatedCpuRowInput;

    let rows = crate::simd_full::gated_rows_from_trace_full(trace, width)?;
    rows.into_iter()
        .map(|(pc, input)| match input {
            GatedCpuRowInput::Alu {
                left,
                right,
                op: crate::simd_f2::GatedAluOp::Jal,
            }
            | GatedCpuRowInput::Alu {
                left,
                right,
                op: crate::simd_f2::GatedAluOp::Jalr,
            } => Ok((
                pc,
                MixedAluBranchInput::Jump {
                    target: left.wrapping_add(right) & !1,
                },
            )),
            GatedCpuRowInput::Alu { left, right, op } => {
                Ok((pc, MixedAluBranchInput::Alu { left, right, op }))
            }
            GatedCpuRowInput::Branch {
                left,
                right,
                imm,
                kind,
            } => {
                // The halt/ecall row is represented as a zero-condition branch
                // with a zero offset: its next PC is the current PC. Encode it
                // as a jump so the smaller MIXED_JUMP component is used instead
                // of the full branch component for the whole trace.
                if halt_as_jump
                    && left == 0
                    && right == 0
                    && imm == 0
                    && kind == crate::branch_row::BranchKind::Beq
                {
                    Ok((pc, MixedAluBranchInput::Jump { target: pc }))
                } else {
                    Ok((
                        pc,
                        MixedAluBranchInput::Fetch {
                            left,
                            right,
                            imm,
                            kind,
                        },
                    ))
                }
            }
            GatedCpuRowInput::Memory {
                rs1,
                imm,
                value,
                is_mem: true,
            } => Ok((pc, MixedAluBranchInput::Memory { rs1, imm, value })),
            GatedCpuRowInput::Shift { left, shamt, kind } => {
                Ok((pc, MixedAluBranchInput::Shift { left, shamt, kind }))
            }
            GatedCpuRowInput::Mul {
                left,
                right,
                high,
                signed_a,
                signed_b,
                ..
            } => Ok((
                pc,
                MixedAluBranchInput::Multiply {
                    left,
                    right,
                    high,
                    signed_a,
                    signed_b,
                },
            )),
            GatedCpuRowInput::Div { num, den, .. } => {
                Ok((
                    pc,
                    MixedAluBranchInput::Divide {
                        num,
                        den,
                        is_rem: false,
                    },
                ))
            }
            GatedCpuRowInput::SDiv { num, den, .. } => {
                Ok((
                    pc,
                    MixedAluBranchInput::SignedDivide {
                        num,
                        den,
                        is_rem: false,
                    },
                ))
            }
            other => Err(RuntimeError::Proof(format!(
                "mixed ALU+branch+memory row does not support {other:?}"
            ))),
        })
        .collect()
}

fn mixed_trace_bits(
    width: usize,
    rows: &[(u64, MixedAluBranchInput)],
    final_pc: u64,
) -> Result<(Vec<bool>, usize, usize, u64, u64), RuntimeError> {
    if rows.is_empty() {
        return Err(RuntimeError::Proof("empty mixed trace".into()));
    }
    let row = MixedAluBranchRow::new(width);
    let cycles = rows.len().next_power_of_two().max(2);
    let initial_pc = rows[0].0;
    let (base_cols, _, _) = gated_shared_matrices(&row, cycles, None)?;
    let mut bits = Vec::with_capacity(cycles * base_cols);
    for index in 0..cycles {
        let (pc, mut input) = if index < rows.len() {
            rows[index]
        } else {
            (
                final_pc,
                MixedAluBranchInput::Fetch {
                    left: 0,
                    right: 0,
                    imm: 0,
                    kind: crate::branch_row::BranchKind::Beq,
                },
            )
        };
        if index + 1 == rows.len() && final_pc == pc {
            input = MixedAluBranchInput::Fetch {
                left: 0,
                right: 0,
                imm: 0,
                kind: crate::branch_row::BranchKind::Beq,
            };
        }
        let mut instance = row.witness_at(pc, &input);
        instance.resize(base_cols, false);
        bits.extend(instance);
    }
    Ok((bits, cycles, row.relation.num_vars, initial_pc, final_pc))
}

pub fn prove_alu_branch_trace<B: magnetar_proof::BitPcs>(
    trace: &magnetar_spec::Trace,
    width: usize,
    backend: &B,
) -> Result<LockstepBatch<B>, RuntimeError> {
    use magnetar_proof::prove_lockstep_bits;

    let rows = mixed_alu_branch_rows_from_trace(trace, width)?;
    let final_pc = trace.final_state.pc;
    let (bits, cycles, _, initial_pc, _) = mixed_trace_bits(width, &rows, final_pc)?;
    let row = MixedAluBranchRow::new(width);
    let (base_cols, s1, s2) = gated_shared_matrices(&row, cycles, Some((initial_pc, final_pc)))?;
    let layout = segment_layout(cycles * base_cols)?;
    let proof = prove_lockstep_bits(
        &bits, &s1[0], &s1[1], &s1[2], &s2[0], &s2[1], &s2[2], &layout, backend,
    )
    .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    Ok((proof, layout))
}

pub fn verify_alu_branch_trace<B: magnetar_proof::BitPcs>(
    trace: &magnetar_spec::Trace,
    proof: &LockstepProof<B::Commitment, B::Opening>,
    layout: &magnetar_constraint::WitnessLayout,
    width: usize,
    backend: &B,
) -> Result<(), RuntimeError> {
    use magnetar_proof::verify_lockstep_bits;

    let rows = mixed_alu_branch_rows_from_trace(trace, width)?;
    let (bits, cycles, _, initial_pc, _) = mixed_trace_bits(width, &rows, trace.final_state.pc)?;
    let packed = magnetar_proof::PackedBits::from_bools(&bits);
    let expected = backend
        .commit(&packed)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    if backend.commitment_bytes(&expected) != backend.commitment_bytes(&proof.commitment) {
        return Err(RuntimeError::Proof(
            "mixed selected CPU witness does not match the proof commitment".into(),
        ));
    }
    let final_pc = trace.final_state.pc;
    let row = MixedAluBranchRow::new(width);
    let (_, s1, s2) = gated_shared_matrices(&row, cycles, Some((initial_pc, final_pc)))?;
    verify_lockstep_bits(
        &s1[0], &s1[1], &s1[2], &s2[0], &s2[1], &s2[2], layout, proof, backend,
    )
    .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    Ok(())
}

struct SmallAluBranchRow {
    width: usize,
    alu: AluPcRow,
    branch: BranchPcRow,
    mem: Option<MemPcRow>,
    branch_offset: usize,
    mem_offset: usize,
    pc: Vec<magnetar_constraint::VarId>,
    next_pc: Vec<magnetar_constraint::VarId>,
    select_alu: magnetar_constraint::VarId,
    select_branch: magnetar_constraint::VarId,
    select_mem: Option<magnetar_constraint::VarId>,
    and_alu: Vec<magnetar_constraint::VarId>,
    and_branch: Vec<magnetar_constraint::VarId>,
    and_mem: Option<Vec<magnetar_constraint::VarId>>,
    one: magnetar_constraint::VarId,
    relation: BitRelation,
}

impl SmallAluBranchRow {
    fn new(width: usize, with_memory: bool) -> Self {
        use magnetar_constraint::VarId;
        let alu = AluPcRow::new(width);
        let branch = BranchPcRow::new(width);
        let mem = with_memory.then(|| MemPcRow::new(width));
        let branch_offset = alu.relation.num_vars;
        let mem_offset = branch_offset + branch.relation.num_vars;
        let mut relation = alu.relation.clone();
        relation.num_vars += branch.relation.num_vars;
        if let Some(mem) = &mem {
            relation.num_vars += mem.relation.num_vars;
        }
        for (source, offset) in [
            (&branch.relation, branch_offset),
            #[allow(clippy::unnecessary_lazy_evaluations)]
            (
                mem.as_ref()
                    .map(|m| &m.relation)
                    .unwrap_or(&branch.relation),
                mem_offset,
            ),
        ] {
            if !with_memory && offset == mem_offset {
                continue;
            }
            for row in &source.rows {
                let shift = |vars: &[VarId]| vars.iter().map(|v| *v + offset).collect::<Vec<_>>();
                relation.add(BitRow::new(shift(&row.a), shift(&row.b), shift(&row.c)));
            }
        }
        let take = |relation: &mut BitRelation, n: usize| {
            let start = relation.num_vars;
            relation.num_vars += n;
            (start..start + n).map(|v| v as VarId).collect::<Vec<_>>()
        };
        let pc = take(&mut relation, width);
        let next_pc = take(&mut relation, width);
        let select_alu = relation.num_vars as VarId;
        let select_branch = select_alu + 1;
        let select_mem = with_memory.then_some(select_alu + 2);
        relation.num_vars += if with_memory { 3 } else { 2 };
        let and_alu = take(&mut relation, width);
        let and_branch = take(&mut relation, width);
        let and_mem = with_memory.then(|| take(&mut relation, width));
        let one = alu.instr.one;
        for bit in 0..width {
            relation.add(BitRow::new(vec![pc[bit]], vec![pc[bit]], vec![pc[bit]]));
            relation.add(BitRow::new(
                vec![next_pc[bit]],
                vec![next_pc[bit]],
                vec![next_pc[bit]],
            ));
            relation.add(BitRow::new(vec![alu.pc[bit]], vec![one], vec![pc[bit]]));
            relation.add(BitRow::new(
                vec![branch.pc[bit] + branch_offset],
                vec![one],
                vec![pc[bit]],
            ));
            relation.add(BitRow::new(
                vec![select_alu],
                vec![alu.next_pc[bit]],
                vec![and_alu[bit]],
            ));
            relation.add(BitRow::new(
                vec![select_branch],
                vec![branch.next_pc[bit] + branch_offset],
                vec![and_branch[bit]],
            ));
            let mut next_terms = vec![and_alu[bit], and_branch[bit]];
            if let (Some(mem), Some(select), Some(and)) = (&mem, select_mem, &and_mem) {
                relation.add(BitRow::new(
                    vec![mem.pc[bit] + mem_offset],
                    vec![one],
                    vec![pc[bit]],
                ));
                relation.add(BitRow::new(
                    vec![select],
                    vec![mem.next_pc[bit] + mem_offset],
                    vec![and[bit]],
                ));
                next_terms.push(and[bit]);
            }
            relation.add(BitRow::new(vec![next_pc[bit]], vec![one], next_terms));
        }
        relation.add(BitRow::new(
            vec![select_alu],
            vec![select_alu],
            vec![select_alu],
        ));
        relation.add(BitRow::new(
            vec![select_branch],
            vec![select_branch],
            vec![select_branch],
        ));
        if let Some(select) = select_mem {
            relation.add(BitRow::new(vec![select], vec![select], vec![select]));
        }
        let mut selectors = vec![select_alu, select_branch];
        if let Some(select) = select_mem {
            selectors.push(select);
        }
        relation.add(BitRow::new(selectors, vec![one], vec![one]));
        Self {
            width,
            alu,
            branch,
            mem,
            branch_offset,
            mem_offset,
            pc,
            next_pc,
            select_alu,
            select_branch,
            select_mem,
            and_alu,
            and_branch,
            and_mem,
            one,
            relation,
        }
    }

    fn witness_at(
        &self,
        pc: u64,
        input: &MixedAluBranchInput,
        _pc_correction: bool,
    ) -> Result<Vec<bool>, RuntimeError> {
        let (left, right, op) = match input {
            MixedAluBranchInput::Alu { left, right, op } => (*left, *right, *op),
            _ => (0, 0, crate::simd_f2::GatedAluOp::Add),
        };
        let (bl, br, imm, kind) = match input {
            MixedAluBranchInput::Fetch {
                left,
                right,
                imm,
                kind,
            } => (*left, *right, *imm, *kind),
            _ => (0, 1, 0, crate::branch_row::BranchKind::Beq),
        };
        let (rs1, mem_imm, value) = match input {
            MixedAluBranchInput::Memory { rs1, imm, value } => (*rs1, *imm, *value),
            _ => (0x10, 0, 0x40),
        };
        if matches!(input, MixedAluBranchInput::Memory { .. }) && self.mem.is_none() {
            return Err(RuntimeError::Proof(
                "small row was built without a memory component".into(),
            ));
        }
        let mut bits = self.alu.witness_at(pc, left, right, op);
        bits.extend(self.branch.witness_at(pc, imm, bl, br, kind));
        if let Some(mem) = &self.mem {
            bits.extend(mem.witness_at(pc, rs1, mem_imm, value));
        }
        bits.resize(self.relation.num_vars, false);
        let selected = match input {
            MixedAluBranchInput::Alu { .. } => 0usize,
            MixedAluBranchInput::Fetch { .. } => 1,
            MixedAluBranchInput::Memory { .. } => 2,
            _ => {
                return Err(RuntimeError::Proof(
                    "small row only supports ALU/branch/memory".into(),
                ))
            }
        };
        bits[self.select_alu] = selected == 0;
        bits[self.select_branch] = selected == 1;
        if let Some(select) = self.select_mem {
            bits[select] = selected == 2;
        }
        for bit in 0..self.width {
            bits[self.pc[bit]] = (pc >> bit) & 1 == 1;
        }
        for bit in 0..self.width {
            bits[self.and_alu[bit]] = bits[self.select_alu] && bits[self.alu.next_pc[bit]];
            bits[self.and_branch[bit]] =
                bits[self.select_branch] && bits[self.branch.next_pc[bit] + self.branch_offset];
            if let (Some(mem), Some(and), Some(select)) =
                (&self.mem, &self.and_mem, self.select_mem)
            {
                bits[and[bit]] = bits[select] && bits[mem.next_pc[bit] + self.mem_offset];
            }
        }
        let mut next_value = vec![false; self.width];
        for bit in 0..self.width {
            next_value[bit] = bits[self.and_alu[bit]] ^ bits[self.and_branch[bit]];
            if let Some(and) = &self.and_mem {
                next_value[bit] ^= bits[and[bit]];
            }
            bits[self.next_pc[bit]] = next_value[bit];
        }
        Ok(bits)
    }
}

impl GatedRowLike for SmallAluBranchRow {
    fn relation(&self) -> &BitRelation {
        &self.relation
    }
    fn packed_companion_system(&self) -> magnetar_constraint::ConstraintSystem {
        self.relation.to_system()
    }
    fn width(&self) -> usize {
        self.width
    }
    fn pc(&self) -> &[magnetar_constraint::VarId] {
        &self.pc
    }
    fn next_pc(&self) -> &[magnetar_constraint::VarId] {
        &self.next_pc
    }
    fn one(&self) -> magnetar_constraint::VarId {
        self.one
    }
}

fn small_trace_bits(
    width: usize,
    rows: &[(u64, MixedAluBranchInput)],
    final_pc: u64,
    with_memory: bool,
) -> Result<(Vec<bool>, usize, u64), RuntimeError> {
    let row = SmallAluBranchRow::new(width, with_memory);
    let cycles = rows.len().next_power_of_two().max(2);
    let initial_pc = rows[0].0;
    let (base_cols, _, _) = gated_shared_matrices(&row, cycles, None)?;
    let mut bits = Vec::with_capacity(cycles * base_cols);
    for index in 0..cycles {
        let (pc, mut input) = if index < rows.len() {
            rows[index]
        } else {
            (
                final_pc,
                MixedAluBranchInput::Fetch {
                    left: 0,
                    right: 0,
                    imm: 0,
                    kind: crate::branch_row::BranchKind::Beq,
                },
            )
        };
        if index + 1 == rows.len() && final_pc == pc {
            input = MixedAluBranchInput::Fetch {
                left: 0,
                right: 0,
                imm: 0,
                kind: crate::branch_row::BranchKind::Beq,
            };
        }
        let mut instance = row.witness_at(pc, &input, false)?;
        instance.resize(base_cols, false);
        bits.extend(instance);
    }
    Ok((bits, cycles, initial_pc))
}

pub fn prove_small_alu_branch_trace<B: magnetar_proof::BitPcs>(
    trace: &magnetar_spec::Trace,
    width: usize,
    backend: &B,
) -> Result<LockstepBatch<B>, RuntimeError> {
    use magnetar_proof::prove_lockstep_bits;

    let rows = mixed_alu_branch_rows_from_trace(trace, width)?;
    let mask = mixed_rows_component_mask(&rows);
    if mask & !(MIXED_ALU | MIXED_BRANCH | MIXED_MEMORY) != 0 {
        return Err(RuntimeError::Proof(
            "small row only supports ALU/branch/memory rows".into(),
        ));
    }
    let with_memory = mask & MIXED_MEMORY != 0;
    let final_pc = trace.final_state.pc;
    let (bits, cycles, initial_pc) = small_trace_bits(width, &rows, final_pc, with_memory)?;
    let row = SmallAluBranchRow::new(width, with_memory);
    let (base_cols, s1, s2) = gated_shared_matrices(&row, cycles, Some((initial_pc, final_pc)))?;
    let layout = segment_layout(cycles * base_cols)?;
    let proof = prove_lockstep_bits(
        &bits, &s1[0], &s1[1], &s1[2], &s2[0], &s2[1], &s2[2], &layout, backend,
    )
    .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    Ok((proof, layout))
}

pub fn verify_small_alu_branch_trace<B: magnetar_proof::BitPcs>(
    trace: &magnetar_spec::Trace,
    proof: &LockstepProof<B::Commitment, B::Opening>,
    layout: &magnetar_constraint::WitnessLayout,
    width: usize,
    backend: &B,
) -> Result<(), RuntimeError> {
    use magnetar_proof::verify_lockstep_bits;

    let rows = mixed_alu_branch_rows_from_trace(trace, width)?;
    let mask = mixed_rows_component_mask(&rows);
    if mask & !(MIXED_ALU | MIXED_BRANCH | MIXED_MEMORY) != 0 {
        return Err(RuntimeError::Proof(
            "small row only supports ALU/branch/memory rows".into(),
        ));
    }
    let with_memory = mask & MIXED_MEMORY != 0;
    let final_pc = trace.final_state.pc;
    let (bits, cycles, initial_pc) = small_trace_bits(width, &rows, final_pc, with_memory)?;
    let packed = magnetar_proof::PackedBits::from_bools(&bits);
    let expected = backend
        .commit(&packed)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    if backend.commitment_bytes(&expected) != backend.commitment_bytes(&proof.commitment) {
        return Err(RuntimeError::Proof(
            "small ALU+branch witness does not match the proof commitment".into(),
        ));
    }
    let row = SmallAluBranchRow::new(width, with_memory);
    let (_, s1, s2) = gated_shared_matrices(&row, cycles, Some((initial_pc, final_pc)))?;
    verify_lockstep_bits(
        &s1[0], &s1[1], &s1[2], &s2[0], &s2[1], &s2[2], layout, proof, backend,
    )
    .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    Ok(())
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SelectedSegmentClaim {
    pub name: String,
    pub owner: SegmentOwner,
    pub value: magnetar_constraint::F2_128,
}

pub fn selected_segment_claims<C, O>(
    layout: &magnetar_constraint::WitnessLayout,
    proof: &LockstepProof<C, O>,
) -> Result<Vec<SelectedSegmentClaim>, RuntimeError>
where
    C: Clone + std::fmt::Debug,
    O: Clone + std::fmt::Debug,
{
    if layout.segments.len() != proof.segments.len() {
        return Err(RuntimeError::Proof(format!(
            "selected segment claim count mismatch: layout={} proof={}",
            layout.segments.len(),
            proof.segments.len()
        )));
    }
    Ok(layout
        .segments
        .iter()
        .zip(&proof.segments)
        .map(|(segment, claim)| SelectedSegmentClaim {
            name: segment.name.clone(),
            owner: segment.owner,
            value: claim.value,
        })
        .collect())
}

pub fn selected_claim_values_by_owner<C, O>(
    layout: &magnetar_constraint::WitnessLayout,
    proof: &LockstepProof<C, O>,
    owner: SegmentOwner,
) -> Result<Vec<magnetar_constraint::F2_128>, RuntimeError>
where
    C: Clone + std::fmt::Debug,
    O: Clone + std::fmt::Debug,
{
    Ok(selected_segment_claims(layout, proof)?
        .into_iter()
        .filter(|claim| claim.owner == owner)
        .map(|claim| claim.value)
        .collect())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum SelectedOp {
    Alu,
    Shift,
    Memory,
    Multiply,
    Divide,
    Branch,
    Dynamic,
}

type SelectedLayoutTuple = (
    usize,
    Vec<(
        usize,
        usize,
        magnetar_constraint::SegmentKind,
        magnetar_constraint::SegmentOwner,
    )>,
);

fn serialize_selected_layout<S>(
    layout: &magnetar_constraint::WitnessLayout,
    serializer: S,
) -> Result<S::Ok, S::Error>
where
    S: serde::Serializer,
{
    let segments = layout
        .segments
        .iter()
        .map(|segment| (segment.offset, segment.len, segment.kind, segment.owner))
        .collect::<Vec<_>>();
    (layout.total_bits, segments).serialize(serializer)
}

fn deserialize_selected_layout<'de, D>(
    deserializer: D,
) -> Result<magnetar_constraint::WitnessLayout, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let (total_bits, segments) = SelectedLayoutTuple::deserialize(deserializer)?;
    let segments = segments
        .into_iter()
        .enumerate()
        .map(|(index, (offset, len, kind, owner))| {
            magnetar_constraint::Segment::new(format!("s{index}"), offset, len, kind, owner)
        })
        .collect();
    Ok(magnetar_constraint::WitnessLayout {
        total_bits,
        segments,
    })
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(
    bound = "C: serde::Serialize + serde::de::DeserializeOwned, O: serde::Serialize + serde::de::DeserializeOwned"
)]
pub struct SelectedCpuClaims<C: Clone + std::fmt::Debug, O: Clone + std::fmt::Debug> {
    pub op: SelectedOp,
    pub width: usize,
    pub cycles: usize,
    #[serde(default)]
    pub matrix_cycles: usize,
    #[serde(default)]
    pub mask: u8,
    pub initial_pc: u64,
    pub final_pc: u64,
    #[serde(
        serialize_with = "serialize_selected_layout",
        deserialize_with = "deserialize_selected_layout"
    )]
    pub layout: magnetar_constraint::WitnessLayout,
    #[serde(skip)]
    pub segments: Vec<SelectedSegmentClaim>,
    /// Claim target folded into the proof's inner sum-check. The verifier
    /// recomputes the target from the authenticated rows and compares.
    #[serde(default)]
    pub claim_binding: Option<DynamicClaimBinding>,
    /// `MAGNETAR_BASE_COLS_SPLIT=1`: the per-class split's own segment proofs.
    /// When present, the verifier checks these **instead of** `proof`, which is
    /// the contract change that lets the split replace the union witness
    /// (`docs/BASE_COLS_REDESIGN.md` §22).
    #[serde(default)]
    pub split: Option<Box<SplitSelectedClaims>>,
    pub proof: LockstepProof<C, O>,
}

/// The split's selected-CPU claim bundle.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct SplitSelectedClaims {
    pub mask: u8,
    pub width: usize,
    pub cycles: usize,
    pub chain: SplitSegmentProof,
    pub classes: Vec<SplitSegmentProof>,
    /// `(class, base_cols, cycles_c)` per class, in `classes` order.
    pub shapes: Vec<(u8, usize, usize)>,
    /// `MAGNETAR_SPLIT_CLAIM=1`: the segments above were proved with their
    /// per-block claims folded in, and this carries the claim data + block
    /// tables (no second copy of the segment proofs).
    #[serde(default)]
    pub claim: Option<Box<SplitClaimBindingData>>,
}

/// Proof-only claim binding carried by a dynamic selected proof.
///
/// The witness is bound to this target through the inner sum-check and the
/// single PCS opening, so no separate claim proof or opening is needed.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct DynamicClaimBinding {
    pub target: F2_128,
    pub columns_root: [u8; 32],
}

/// Check that authenticated row claims agree with the selected CPU claim
/// statement: row count, initial/final PC and consecutive PC linkage.
pub fn verify_selected_claim_consistency<C: Clone + std::fmt::Debug, O: Clone + std::fmt::Debug>(
    claims: &SelectedCpuClaims<C, O>,
    rows: &[crate::trace_claims::TraceClaim],
) -> Result<(), RuntimeError> {
    if rows.is_empty() {
        return Err(RuntimeError::Proof("claim rows are empty".into()));
    }
    let cycles = rows.len().next_power_of_two().max(2);
    if claims.cycles != cycles {
        return Err(RuntimeError::Proof("claim cycle count mismatch".into()));
    }
    if claims.initial_pc != rows[0].pc || claims.final_pc != rows[rows.len() - 1].next_pc {
        return Err(RuntimeError::Proof("claim PC statement mismatch".into()));
    }
    for pair in rows.windows(2) {
        if pair[0].next_pc != pair[1].pc {
            return Err(RuntimeError::Proof("claim PC linkage mismatch".into()));
        }
    }
    if rows.iter().any(|row| !matches!(row.instruction_len, 2 | 4)) {
        return Err(RuntimeError::Proof(
            "claim instruction length mismatch".into(),
        ));
    }
    Ok(())
}

pub fn prove_selected_cpu_claims<B: magnetar_proof::BitPcs>(
    op: SelectedOp,
    width: usize,
    cycles: usize,
    initial_pc: u64,
    final_pc: u64,
    backend: &B,
) -> Result<SelectedCpuClaims<B::Commitment, B::Opening>, RuntimeError> {
    let (proof, layout) = match op {
        SelectedOp::Alu => {
            prove_alu_pc_segmented_batch_bits(width, cycles, initial_pc, final_pc, backend)?
        }
        SelectedOp::Shift => {
            prove_shift_pc_segmented_batch_bits(width, cycles, initial_pc, final_pc, backend)?
        }
        SelectedOp::Memory => {
            prove_mem_pc_segmented_batch_bits(width, cycles, initial_pc, final_pc, backend)?
        }
        SelectedOp::Multiply => {
            prove_mul_pc_segmented_batch_bits(width, cycles, initial_pc, final_pc, backend)?
        }
        SelectedOp::Divide => {
            prove_div_pc_segmented_batch_bits(width, cycles, initial_pc, final_pc, backend)?
        }
        SelectedOp::Branch => {
            prove_branch_pc_segmented_batch_bits(width, cycles, initial_pc, final_pc, backend)?
        }
        SelectedOp::Dynamic => {
            return Err(RuntimeError::Proof(
                "dynamic selected claims must be built from a trace".into(),
            ))
        }
    };
    let segments = selected_segment_claims(&layout, &proof)?;
    Ok(SelectedCpuClaims {
        split: None,
        op,
        width,
        cycles,
        matrix_cycles: cycles,
        mask: 0,
        initial_pc,
        final_pc,
        layout,
        segments,
        claim_binding: None,
        proof,
    })
}

pub fn verify_selected_cpu_claims<B: magnetar_proof::BitPcs>(
    claims: &SelectedCpuClaims<B::Commitment, B::Opening>,
    backend: &B,
) -> Result<(), RuntimeError> {
    if !claims.segments.is_empty() {
        let expected = selected_segment_claims(&claims.layout, &claims.proof)?;
        let matches = expected.len() == claims.segments.len()
            && expected
                .iter()
                .zip(&claims.segments)
                .all(|(left, right)| left.owner == right.owner && left.value == right.value);
        if !matches {
            return Err(RuntimeError::Proof(
                "selected CPU claim segments do not match the proof".into(),
            ));
        }
    }
    let (width, cycles) = (claims.width, claims.cycles);
    match claims.op {
        SelectedOp::Alu => verify_alu_pc_segmented_batch_bits(
            width,
            cycles,
            claims.initial_pc,
            claims.final_pc,
            &claims.proof,
            &claims.layout,
            backend,
        ),
        SelectedOp::Shift => verify_shift_pc_segmented_batch_bits(
            width,
            cycles,
            claims.initial_pc,
            claims.final_pc,
            &claims.proof,
            &claims.layout,
            backend,
        ),
        SelectedOp::Memory => verify_mem_pc_segmented_batch_bits(
            width,
            cycles,
            claims.initial_pc,
            claims.final_pc,
            &claims.proof,
            &claims.layout,
            backend,
        ),
        SelectedOp::Multiply => verify_mul_pc_segmented_batch_bits(
            width,
            cycles,
            claims.initial_pc,
            claims.final_pc,
            &claims.proof,
            &claims.layout,
            backend,
        ),
        SelectedOp::Divide => verify_div_pc_segmented_batch_bits(
            width,
            cycles,
            claims.initial_pc,
            claims.final_pc,
            &claims.proof,
            &claims.layout,
            backend,
        ),
        SelectedOp::Branch => verify_branch_pc_segmented_batch_bits(
            width,
            cycles,
            claims.initial_pc,
            claims.final_pc,
            &claims.proof,
            &claims.layout,
            backend,
        ),
        SelectedOp::Dynamic => Err(RuntimeError::Proof(
            "dynamic selected claims require the trace to verify".into(),
        )),
    }
}

/// Canonical claim schema: the column set, a dense column → slot table and the
/// column-set root. It depends only on the layout (mask, width, cycles), because
/// every row claims the same columns; only the values differ per row.
pub(crate) struct DynamicClaimSchema {
    pub columns: Vec<usize>,
    pub block_cols: usize,
    /// Block column -> index in `columns`, or `u32::MAX` when not claimed.
    /// The row sums accumulate in this compact index space so their working
    /// set (one field per slot) stays in L1 instead of the `block_cols`-sized
    /// column array.
    slot_of: Vec<u32>,
    pub root: [u8; 32],
}

pub(crate) fn dynamic_claim_schema(
    mask: u8,
    width: usize,
    matrix_cycles: usize,
) -> Result<DynamicClaimSchema, RuntimeError> {
    let original = DynamicMixedRow::build(mask, width)?;
    let (_, mapping, layout) = segmented_dynamic_row(mask, width, matrix_cycles)?;
    dynamic_claim_schema_with(&original, &mapping, layout.total_bits / matrix_cycles, matrix_cycles)
}

/// One representative input per kind: a component's claimed columns do not
/// depend on the operands, the flags or which one is selected.
fn claim_representatives() -> [MixedAluBranchInput; 8] {
    [
        MixedAluBranchInput::Alu {
            left: 0,
            right: 0,
            op: crate::simd_f2::GatedAluOp::Add,
        },
        MixedAluBranchInput::Fetch {
            left: 0,
            right: 1,
            imm: 0,
            kind: crate::branch_row::BranchKind::Beq,
        },
        MixedAluBranchInput::Memory {
            rs1: 0x10,
            imm: 0,
            value: 0x40,
        },
        MixedAluBranchInput::Shift {
            left: 0x12,
            shamt: 2,
            kind: crate::simd_f2::BitShiftKind::Sll,
        },
        MixedAluBranchInput::Multiply {
            left: 0x12,
            right: 0x34,
            high: false,
            signed_a: false,
            signed_b: false,
        },
        MixedAluBranchInput::Divide {
            num: 0x60,
            den: 3,
            is_rem: false,
        },
        MixedAluBranchInput::SignedDivide {
            num: 0x20,
            den: 3,
            is_rem: false,
        },
        MixedAluBranchInput::Jump { target: 0 },
    ]
}

/// The per-segment claim columns of a split bundle, in the segments' own
/// column spaces.
///
/// The chain segment's claim is `pc || next_pc || 1` (its witness layout); a
/// class segment's claim columns are its component's claim interface, in the
/// projected component's local variable order. The split claim table scatters
/// these columns into the block layout of
/// [`crate::claim_table::split_claim_layout`].
#[allow(dead_code)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SplitClaimClassShape {
    pub class: u8,
    /// Padded class row count (`fill_class_bits` pads to a power of two).
    pub cycles: usize,
    /// Witness row stride of the class segment.
    pub stride: usize,
    pub columns: Vec<usize>,
}

#[allow(dead_code)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SplitClaimShape {
    pub mask: u8,
    pub cycles: usize,
    pub chain_stride: usize,
    pub chain_columns: Vec<usize>,
    pub classes: Vec<SplitClaimClassShape>,
}

/// One class's claim columns and witness row stride, from the mix mask alone.
///
/// This is the public half of [`split_claim_shape`]: a statement-only verifier
/// knows `mask`, the class and the width, but not the trace.
pub(crate) fn split_claim_class_columns(
    mask: u8,
    class: u8,
    width: usize,
) -> Result<(usize, Vec<usize>), RuntimeError> {
    let original = DynamicMixedRow::build(mask, width)?;
    let layout = class_column_layout(mask, width)?;
    let index = layout
        .classes
        .iter()
        .position(|(bit, _, _)| *bit == class)
        .ok_or_else(|| RuntimeError::Proof("split claim class missing".into()))?;
    let (_, _, len) = layout.classes[index];
    let component = original
        .components
        .get(index)
        .ok_or_else(|| RuntimeError::Proof("split claim component missing".into()))?;
    let kind = component.kind();
    let representative = claim_representatives()
        .iter()
        .find(|input| input.kind() == kind)
        .cloned()
        .ok_or_else(|| RuntimeError::Proof("split claim representative missing".into()))?;
    let mut emissions = Vec::new();
    component.claim_interface_into(&mut emissions, &representative, true);
    let mut columns = emissions
        .iter()
        .map(|(variable, _)| *variable)
        .collect::<Vec<_>>();
    columns.sort_unstable();
    columns.dedup();
    if columns.iter().any(|column| *column >= len) {
        return Err(RuntimeError::Proof(
            "split claim column outside the class slice".into(),
        ));
    }
    Ok(((len + 1).next_power_of_two(), columns))
}

/// Derive the split segments' claim columns from the trace and the split plan.
#[allow(dead_code)]
pub(crate) fn split_claim_shape(
    trace: &magnetar_spec::Trace,
    width: usize,
) -> Result<SplitClaimShape, RuntimeError> {
    let rows = mixed_alu_branch_rows_from_trace_dynamic(trace, width)?;
    let cycles = rows.len().next_power_of_two().max(2);
    let mask = dynamic_mask(&rows, &trace);
    let plan = class_split_plan_for_trace(trace, width)?;
    let original = DynamicMixedRow::build(mask, width)?;
    let layout = class_column_layout(mask, width)?;
    let mut classes = Vec::with_capacity(plan.classes.len());
    for (index, (class, _)) in plan.classes.iter().enumerate() {
        let (stride, columns) = split_claim_class_columns(mask, *class, width)?;
        classes.push(SplitClaimClassShape {
            class: *class,
            cycles: plan.cycles[index].next_power_of_two().max(2),
            stride,
            columns,
        });
    }
    let chain_stride = (2 * width + 1).next_power_of_two();
    Ok(SplitClaimShape {
        mask,
        cycles,
        chain_stride,
        chain_columns: (0..2 * width).chain(std::iter::once(2 * width)).collect(),
        classes,
    })
}

/// Claim schema from an already-built row and column mapping. The verifier
/// builds both once and reuses them for the row sums, which is why this is
/// separate from [`dynamic_claim_schema`].
fn dynamic_claim_schema_with(
    original: &DynamicMixedRow,
    mapping: &[usize],
    block_cols: usize,
    matrix_cycles: usize,
) -> Result<DynamicClaimSchema, RuntimeError> {
    if !matrix_cycles.is_power_of_two() || block_cols == 0 {
        return Err(RuntimeError::Proof("dynamic claim shape".into()));
    }
    let representatives = claim_representatives();
    let mut columns = Vec::new();
    let mut emissions = Vec::new();
    for input in &representatives {
        let kind = input.kind();
        for (index, component) in original.components.iter().enumerate() {
            emissions.clear();
            let selected = component.kind() == kind;
            component.claim_interface_into(&mut emissions, input, selected);
            let offset = original.offsets[index];
            columns.extend(emissions.iter().map(|(var, _)| mapping[offset + *var]));
        }
    }
    for bit in 0..original.width {
        columns.push(mapping[original.pc[bit]]);
        columns.push(mapping[original.next_pc[bit]]);
    }
    columns.push(mapping[original.one]);
    columns.push(mapping[original.pc_correction]);
    columns.sort_unstable();
    columns.dedup();
    let mut root_bytes = Vec::with_capacity(16 + columns.len() * 8);
    root_bytes.extend_from_slice(&(matrix_cycles as u64).to_le_bytes());
    root_bytes.extend_from_slice(&(block_cols as u64).to_le_bytes());
    let mut slot_of = vec![u32::MAX; block_cols];
    for (slot, column) in columns.iter().enumerate() {
        if *column >= block_cols {
            return Err(RuntimeError::Proof("claim column outside the block".into()));
        }
        slot_of[*column] = slot as u32;
        root_bytes.extend_from_slice(&(*column as u64).to_le_bytes());
    }
    Ok(DynamicClaimSchema {
        columns,
        block_cols,
        slot_of,
        root: magnetar_transcript::sha256(&root_bytes),
    })
}

/// Row-weighted column sums `Σ_cycle eq(row_point, cycle) · value(cycle, col)`,
/// accumulated in one parallel pass over the claim rows.

/// Row sums from an already-built row and column mapping (see
/// [`dynamic_claim_schema_with`]).
#[allow(clippy::too_many_arguments)]
fn dynamic_claim_sums_with(
    original: &DynamicMixedRow,
    mapping: &[usize],
    rows: &[crate::trace_claims::TraceClaim],
    mask: u8,
    matrix_cycles: usize,
    schema: &DynamicClaimSchema,
    row_point: &[F2_128],
) -> Result<Vec<F2_128>, RuntimeError> {
    if rows.is_empty() {
        return Err(RuntimeError::Proof("dynamic claim shape".into()));
    }
    let inputs = mixed_alu_branch_rows_and_flags_from_claims(rows)
        .ok_or_else(|| RuntimeError::Proof("dynamic claim row decode".into()))?;
    if inputs.len() != rows.len() {
        return Err(RuntimeError::Proof("dynamic claim row count".into()));
    }
    let final_pc = rows[rows.len() - 1].next_pc;
    let weights = eq_table(row_point);
    if weights.len() != matrix_cycles {
        return Err(RuntimeError::Proof("dynamic claim point length".into()));
    }
    let workers = std::env::var("MAGNETAR_CLAIM_WORKERS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|count| count.get())
                .unwrap_or(1)
        })
        .clamp(1, 32)
        .min(matrix_cycles);
    let chunk = matrix_cycles.div_ceil(workers);
    let sums_started = std::time::Instant::now();
    let partials = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for start in (0..matrix_cycles).step_by(chunk) {
            let end = (start + chunk).min(matrix_cycles);
            let weights = &weights;
            let inputs = &inputs;
            let slot_of = &schema.slot_of;
            handles.push(scope.spawn(move || {
                // One accumulator per claimed slot: a few KB, so the sums and
                // the stamps stay in L1 (the block-column arrays are 128 KB and
                // 32 KB and miss it on every emission).
                let mut col_sum = vec![F2_128::from(0u64); schema.columns.len()];
                // A few columns are emitted by more than one field; each column
                // contributes once per row. The stamp is the row index, so no
                // per-row reset is needed.
                let mut seen_row = vec![u32::MAX; schema.columns.len()];
                let mut emissions = Vec::new();
                for index in start..end {
                    let (pc, next_pc, instruction_len, input) = if index < rows.len() {
                        (
                            inputs[index].0,
                            rows[index].next_pc,
                            rows[index].instruction_len,
                            inputs[index].1,
                        )
                    } else {
                        (final_pc, final_pc, 4, dynamic_padding_input(mask, final_pc))
                    };
                    claim_emission(
                        original,
                        mapping,
                        &input,
                        pc,
                        next_pc,
                        instruction_len,
                        &mut emissions,
                    );
                    let weight = weights[index];
                    let stamp = index as u32;
                    for &(column, value) in &emissions {
                        let slot = slot_of[column] as usize;
                        // Columns outside the schema are not part of the
                        // batched claim; skip them exactly like the previous
                        // block-column accumulator did.
                        if slot == u32::MAX as usize {
                            continue;
                        }
                        if seen_row[slot] == stamp {
                            continue;
                        }
                        seen_row[slot] = stamp;
                        if value {
                            col_sum[slot] = col_sum[slot] + weight;
                        }
                    }
                }
                Some(col_sum)
            }));
        }
        handles
            .into_iter()
            .map(|handle| handle.join().expect("claim worker"))
            .collect::<Vec<_>>()
    });
    if std::env::var_os("MAGNETAR_PROFILE_VERIFY").is_some() {
        eprintln!(
            "dynamic claim row sums: {:?} ({} workers, {} rows)",
            sums_started.elapsed(),
            workers,
            matrix_cycles
        );
    }
    let mut col_sum = vec![F2_128::from(0u64); schema.columns.len()];
    for partial in partials {
        let Some(partial) = partial else {
            return Err(RuntimeError::Proof(
                "dynamic claim row decode".into(),
            ));
        };
        for (slot, value) in col_sum.iter_mut().zip(partial) {
            *slot = *slot + value;
        }
    }
    Ok(col_sum)
}

/// Per-row claim emission: the mapped block column and value of every bit the
/// *selected* component claims, plus the row-level PC/next-PC bits, the unit
/// constant and the PC-correction flag. Non-selected components claim fixed
/// values for a given input kind, which the schema folds into one per-kind
/// constant instead of visiting per row.
fn claim_emission(
    original: &DynamicMixedRow,
    mapping: &[usize],
    input: &MixedAluBranchInput,
    pc: u64,
    next_pc: u64,
    instruction_len: u8,
    out: &mut Vec<(usize, bool)>,
) {
    out.clear();
    let kind = input.kind();
    for (index, component) in original.components.iter().enumerate() {
        let selected = component.kind() == kind;
        let begin = out.len();
        component.claim_interface_into(out, input, selected);
        let offset = original.offsets[index];
        for pair in &mut out[begin..] {
            pair.0 = mapping[offset + pair.0];
        }
    }
    for bit in 0..original.width {
        out.push((mapping[original.pc[bit]], (pc >> bit) & 1 == 1));
        out.push((mapping[original.next_pc[bit]], (next_pc >> bit) & 1 == 1));
    }
    out.push((mapping[original.one], true));
    out.push((
        mapping[original.pc_correction],
        row_pc_correction_from_input(instruction_len, input),
    ));
}

/// Batched linear claim from the schema column set and the claim target.
pub(crate) fn dynamic_claim_structure(
    schema: &DynamicClaimSchema,
    row_point: &[F2_128],
    alpha: F2_128,
    target: F2_128,
) -> magnetar_proof::stream::LinearClaim {
    let mut alpha_power = F2_128::from(1u64);
    let mut columns = Vec::with_capacity(schema.columns.len());
    for column in &schema.columns {
        columns.push((*column, alpha_power));
        alpha_power = alpha_power * alpha;
    }
    magnetar_proof::stream::LinearClaim {
        row_point: row_point.to_vec(),
        columns,
        target,
    }
}

/// Batched linear claim from the schema, the row-weighted column sums and the
/// batching coefficient.
pub(crate) fn dynamic_claim_from_sums(
    schema: &DynamicClaimSchema,
    row_point: &[F2_128],
    alpha: F2_128,
    col_sum: &[F2_128],
) -> magnetar_proof::stream::LinearClaim {
    let mut target = F2_128::from(0u64);
    let mut alpha_power = F2_128::from(1u64);
    for sum in col_sum {
        target = target + alpha_power * *sum;
        alpha_power = alpha_power * alpha;
    }
    dynamic_claim_structure(schema, row_point, alpha, target)
}

/// Claim point, batching coefficient and inner-sum-check fold weight, derived
/// from the commitment and the claim column set (identical on both sides).
pub(crate) fn dynamic_claim_challenges(
    commitment_bytes: &[u8],
    columns_root: &[u8; 32],
    row_bits: usize,
) -> (Vec<F2_128>, F2_128, F2_128) {
    use magnetar_transcript::Sha256Transcript;
    let mut transcript = Sha256Transcript::new("magnetar-dynamic-claim-v1");
    transcript.absorb("commitment", commitment_bytes);
    transcript.absorb("columns", columns_root);
    let row_point = (0..row_bits)
        .map(|_| {
            let bytes = transcript.challenge_bytes("row", 16);
            F2_128::from(u128::from_le_bytes(bytes.try_into().expect("16 bytes")))
        })
        .collect::<Vec<_>>();
    let bytes = transcript.challenge_bytes("alpha", 16);
    let alpha = F2_128::from(u128::from_le_bytes(bytes.try_into().expect("16 bytes")));
    let bytes = transcript.challenge_bytes("fold", 16);
    let gamma = F2_128::from(u128::from_le_bytes(bytes.try_into().expect("16 bytes")));
    (row_point, alpha, gamma)
}

/// A dynamic claim folded into the lockstep inner sum-check.
pub(crate) struct DynamicClaim {
    pub claim: magnetar_proof::stream::LinearClaim,
    pub gamma: F2_128,
    pub columns_root: [u8; 32],
}

/// Build the folded claim from authenticated (or trace-derived) claim rows.
pub(crate) fn dynamic_claim_for_rows(
    mask: u8,
    width: usize,
    matrix_cycles: usize,
    rows: &[crate::trace_claims::TraceClaim],
    commitment_bytes: &[u8],
) -> Result<DynamicClaim, RuntimeError> {
    let original = DynamicMixedRow::build(mask, width)?;
    let (_, mapping, layout) = segmented_dynamic_row(mask, width, matrix_cycles)?;
    let schema = dynamic_claim_schema_with(
        &original,
        &mapping,
        layout.total_bits / matrix_cycles,
        matrix_cycles,
    )?;
    let row_bits = matrix_cycles.trailing_zeros() as usize;
    let (row_point, alpha, gamma) =
        dynamic_claim_challenges(commitment_bytes, &schema.root, row_bits);
    let sums = dynamic_claim_sums_with(
        &original,
        &mapping,
        rows,
        mask,
        matrix_cycles,
        &schema,
        &row_point,
    )?;
    let claim = dynamic_claim_from_sums(&schema, &row_point, alpha, &sums);
    Ok(DynamicClaim {
        claim,
        gamma,
        columns_root: schema.root,
    })
}

/// The folded claim for a dynamic segment setup, derived from the trace.
fn dynamic_claim_for_trace<B: magnetar_proof::BitPcs>(
    setup: &DynamicSegmentSetup,
    trace: &magnetar_spec::Trace,
    commitment: &B::Commitment,
    backend: &B,
) -> Result<DynamicClaim, RuntimeError> {
    let rows = trace
        .rows
        .iter()
        .map(crate::trace_claims::TraceClaim::from_row)
        .collect::<Vec<_>>();
    dynamic_claim_for_rows(
        setup.mask,
        setup.row.width,
        setup.cycles,
        &rows,
        &backend.commitment_bytes(commitment),
    )
}

/// Verify the proof-only claim binding against the authenticated claim rows.
///
/// The folded claim for a selected dynamic proof, computed from the
/// authenticated claim rows and the witness commitment.
pub(crate) fn dynamic_claim_for_selected<B: magnetar_proof::BitPcs + Sync>(
    selected: &SelectedCpuClaims<B::Commitment, B::Opening>,
    rows: &[crate::trace_claims::TraceClaim],
    backend: &B,
) -> Result<DynamicClaim, RuntimeError>
where
    B::Commitment: Sync,
    B::Opening: Sync,
{
    let matrix_cycles = if selected.matrix_cycles == 0 {
        selected.cycles
    } else {
        selected.matrix_cycles
    };
    dynamic_claim_for_rows(
        selected.mask,
        selected.width,
        matrix_cycles,
        rows,
        &backend.commitment_bytes(&selected.proof.commitment),
    )
}

/// Check a prepared claim against the binding and verify the selected lockstep
/// proof with the claim folded in.
pub(crate) fn verify_dynamic_claim_binding_prepared<B: magnetar_proof::BitPcs + Sync>(
    selected: &SelectedCpuClaims<B::Commitment, B::Opening>,
    claim: &DynamicClaim,
    backend: &B,
) -> Result<(), RuntimeError>
where
    B::Commitment: Sync,
    B::Opening: Sync,
{
    let binding = selected
        .claim_binding
        .as_ref()
        .ok_or_else(|| RuntimeError::Proof("dynamic proof carries no claim binding".into()))?;
    if claim.columns_root != binding.columns_root {
        return Err(RuntimeError::Proof(
            "dynamic claim column set mismatch".into(),
        ));
    }
    if claim.claim.target != binding.target {
        return Err(RuntimeError::Proof("dynamic claim target mismatch".into()));
    }
    verify_dynamic_segments_public_claim_point(
        selected,
        Some((&claim.claim, claim.gamma)),
        backend,
    )
    .map(|_| ())
    .map_err(|error| RuntimeError::Proof(error.to_string()))
}

pub fn prove_dynamic_cpu_claims<B: magnetar_proof::BitPcs>(
    trace: &magnetar_spec::Trace,
    width: usize,
    backend: &B,
) -> Result<SelectedCpuClaims<B::Commitment, B::Opening>, RuntimeError> {
    prove_dynamic_cpu_claims_gated(trace, width, backend, None)
}

/// `MAGNETAR_BASE_COLS_SPLIT=1`: route the dynamic selected path to the split's
/// own segment proofs (`docs/NEXT_ROUND_PLAN.md` T5).
pub fn split_mode_enabled() -> bool {
    std::env::var_os("MAGNETAR_BASE_COLS_SPLIT").is_some()
}

/// The selected backend's concrete claim types, so the split prover entry
/// points can name their return type without repeating the associated types.
pub type SplitSelectedCpuClaims = SelectedCpuClaims<
    <magnetar_proof::RingSwitchPackedBitPcs<magnetar_pcs::P3BinaryPcs> as magnetar_proof::BitPcs>::Commitment,
    <magnetar_proof::RingSwitchPackedBitPcs<magnetar_pcs::P3BinaryPcs> as magnetar_proof::BitPcs>::Opening,
>;

/// Split-mode selected claims: the split's own segment proofs, with the **chain
/// segment's** proof occupying the bundle's single-proof slot.
///
/// Step 3 of `docs/BASE_COLS_REDESIGN.md` §22: the union witness is never built or
/// committed here, so the peak pays for the split segments only. The chain proof
/// carries the commitment that the claim flows bind (`claim_shout`/`claim_table`
/// hash `selected.proof.commitment`), and the chain's segment claims stand in for
/// the union segment claims.
#[allow(dead_code)]
pub fn prove_dynamic_cpu_claims_split(
    trace: &magnetar_spec::Trace,
    width: usize,
) -> Result<SplitSelectedCpuClaims, RuntimeError> {
    prove_dynamic_cpu_claims_split_gated(trace, width, None, false)
}

/// Split-mode selected prover that waits for `gate` before its first witness
/// commit, mirroring the union path's overlap control.
pub fn prove_dynamic_cpu_claims_split_after(
    trace: &magnetar_spec::Trace,
    width: usize,
    gate: std::sync::mpsc::Receiver<()>,
    claimed: bool,
) -> Result<SplitSelectedCpuClaims, RuntimeError> {
    prove_dynamic_cpu_claims_split_gated(trace, width, Some(gate), claimed)
}

fn prove_dynamic_cpu_claims_split_gated(
    trace: &magnetar_spec::Trace,
    width: usize,
    gate: Option<std::sync::mpsc::Receiver<()>>,
    claimed: bool,
) -> Result<SplitSelectedCpuClaims, RuntimeError> {
    let (mask, _width, cycles, chain, classes, shapes, claim) =
        prove_split_segments_gated(trace, width, gate.as_ref(), claimed)?;
    let segments = selected_segment_claims(&chain.layout, &chain.proof)?;
    let split = SplitSelectedClaims {
        mask,
        width,
        cycles,
        chain: chain.clone(),
        classes,
        shapes,
        claim: claim.map(Box::new),
    };
    Ok(SelectedCpuClaims {
        split: Some(Box::new(split)),
        op: SelectedOp::Dynamic,
        width,
        cycles: trace.rows.len().next_power_of_two().max(2),
        matrix_cycles: cycles,
        mask,
        initial_pc: trace.rows[0].pc,
        final_pc: trace.final_state.pc,
        layout: chain.layout.clone(),
        segments,
        claim_binding: None,
        proof: chain.proof.clone(),
    })
}

/// Selected CPU prover that waits for `gate` before committing the witness.
///
/// The commit allocates a codeword and Merkle tree proportional to the packed
/// witness (1.5 GiB at RV64 `2^16`). Running it while the unified mosaic commit
/// holds its own codeword sums the two transients; waiting until that stage is
/// done keeps the process peak at the larger single transient instead.
pub(crate) fn prove_dynamic_cpu_claims_after<B: magnetar_proof::BitPcs>(
    trace: &magnetar_spec::Trace,
    width: usize,
    backend: &B,
    gate: std::sync::mpsc::Receiver<()>,
) -> Result<SelectedCpuClaims<B::Commitment, B::Opening>, RuntimeError> {
    prove_dynamic_cpu_claims_gated(trace, width, backend, Some(gate))
}

fn prove_dynamic_cpu_claims_gated<B: magnetar_proof::BitPcs>(
    trace: &magnetar_spec::Trace,
    width: usize,
    backend: &B,
    gate: Option<std::sync::mpsc::Receiver<()>>,
) -> Result<SelectedCpuClaims<B::Commitment, B::Opening>, RuntimeError> {
    let setup = dynamic_segment_setup(trace, width)?;
    if std::env::var_os("MAGNETAR_PROFILE_SELECTED").is_some() {
        eprintln!("selected after setup: {}", crate::memory_gib());
    }
    let (_, s1, s2) = gated_shared_matrices_lazy(
        &setup.row,
        setup.cycles,
        Some((setup.initial_pc, setup.final_pc)),
    )?;
    if std::env::var_os("MAGNETAR_PROFILE_SELECTED").is_some() {
        eprintln!("selected after matrices: {}", crate::memory_gib());
    }
    if let Some(gate) = gate {
        let _ = gate.recv();
    }
    let commit_started = std::time::Instant::now();
    let commitment = backend
        .commit(&setup.bits)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    if std::env::var_os("MAGNETAR_PROFILE_SELECTED").is_some() {
        eprintln!(
            "selected witness commit: {:?} {}",
            commit_started.elapsed(),
            crate::memory_gib()
        );
    }
    // The padded field copy the commit needed has been dropped; the committed
    // batch itself stays live for the opening. No-op unless
    // MAGNETAR_RELEASE_TRANSIENTS=1.
    magnetar_proof::alloc_release::release("selected commit");
    let claim_started = std::time::Instant::now();
    let claim = dynamic_claim_for_trace(&setup, trace, &commitment, backend)?;
    if std::env::var_os("MAGNETAR_PROFILE_SELECTED").is_some() {
        eprintln!("selected claim target: {:?}", claim_started.elapsed());
    }
    if std::env::var_os("MAGNETAR_PROFILE_SELECTED").is_some() {
        eprintln!("selected before proof: {}", crate::memory_gib());
    }
    let proof = prove_dynamic_segment_proof(
        &setup,
        &s1,
        &s2,
        backend,
        None,
        Some((&claim, &commitment)),
    )?;
    if std::env::var_os("MAGNETAR_PROFILE_SELECTED").is_some() {
        eprintln!("selected after proof: {}", crate::memory_gib());
    }
    // The selected opening is done: its prepared data and the product level
    // arrays have been dropped.
    magnetar_proof::alloc_release::release("selected opening");
    let (layout, mask, cycles) = (setup.layout.clone(), setup.mask, setup.cycles);
    let segments = selected_segment_claims(&layout, &proof)?;
    // The layout is reconstructed by the verifier from the trace, so do not
    // serialize the per-cycle layout in the dynamic proof.
    let layout = magnetar_constraint::WitnessLayout {
        total_bits: 0,
        segments: Vec::new(),
    };
    let claim_binding = Some(DynamicClaimBinding {
        target: claim.claim.target,
        columns_root: claim.columns_root,
    });
    // Step 2 of the split contract (`docs/BASE_COLS_REDESIGN.md` §22): attach the
    // per-class segment proofs behind the flag. The union witness is still
    // committed at this step, so the peak does not move yet.
    let split = if std::env::var_os("MAGNETAR_BASE_COLS_SPLIT").is_some() {
        let (split_mask, split_width, split_cycles, chain, classes, shapes) =
            prove_split_segments(trace, width)?;
        Some(Box::new(SplitSelectedClaims {
            mask: split_mask,
            width: split_width,
            cycles: split_cycles,
            chain,
            classes,
            shapes,
            claim: None,
        }))
    } else {
        None
    };
    Ok(SelectedCpuClaims {
        split,
        op: SelectedOp::Dynamic,
        width,
        cycles: trace.rows.len().next_power_of_two().max(2),
        matrix_cycles: cycles,
        mask,
        initial_pc: trace.rows[0].pc,
        final_pc: trace.final_state.pc,
        layout,
        segments,
        claim_binding,
        proof,
    })
}

pub fn verify_dynamic_cpu_claims<B: magnetar_proof::BitPcs + Sync>(
    trace: &magnetar_spec::Trace,
    claims: &SelectedCpuClaims<B::Commitment, B::Opening>,
    backend: &B,
) -> Result<(), RuntimeError>
where
    B::Commitment: Sync,
    B::Opening: Sync,
{
    if claims.op != SelectedOp::Dynamic {
        return Err(RuntimeError::Proof(
            "not a dynamic selected claim bundle".into(),
        ));
    }
    // Step 2 of the `base_cols` split: when the bundle carries the split's own
    // segment proofs, verify those **instead of** the union lockstep proof. This
    // is the contract hook that lets the split replace the union witness without
    // changing any consumer's type (`docs/BASE_COLS_REDESIGN.md` §22).
    if let Some(split) = claims.split.as_deref() {
        if split.width != claims.width {
            return Err(RuntimeError::Proof(
                "split selected bundle: width mismatch".into(),
            ));
        }
        crate::simd_dual::verify_split_segments_against_trace(trace, split.width, split)?;
        return Ok(());
    }
    if !claims.layout.segments.is_empty() && !claims.segments.is_empty() {
        let expected = selected_segment_claims(&claims.layout, &claims.proof)?;
        if expected != claims.segments {
            return Err(RuntimeError::Proof(
                "dynamic selected claim segments do not match the proof".into(),
            ));
        }
    }
    verify_dynamic_segmented_trace(trace, &claims.proof, &claims.layout, claims.width, backend)
}

struct JumpPcRow {
    width: usize,
    pc_add: crate::simd_f2::GatedBitAdder,
    pc: Vec<magnetar_constraint::VarId>,
    next_pc: Vec<magnetar_constraint::VarId>,
    target: Vec<magnetar_constraint::VarId>,
    link: Vec<magnetar_constraint::VarId>,
    one: magnetar_constraint::VarId,
    relation: BitRelation,
}

impl JumpPcRow {
    fn new(width: usize) -> Self {
        use magnetar_constraint::VarId;
        let pc_add = crate::simd_f2::GatedBitAdder::new(width);
        let mut relation = pc_add.relation.clone();
        let take = |relation: &mut BitRelation, n: usize| {
            let start = relation.num_vars;
            relation.num_vars += n;
            (start..start + n)
                .map(|var| var as VarId)
                .collect::<Vec<_>>()
        };
        let pc = take(&mut relation, width);
        let next_pc = take(&mut relation, width);
        let target = take(&mut relation, width);
        let link = take(&mut relation, width);
        let one = (3 * width + 1) as VarId;
        for bit in 0..width {
            relation.add(BitRow::new(vec![pc[bit]], vec![pc[bit]], vec![pc[bit]]));
            relation.add(BitRow::new(
                vec![next_pc[bit]],
                vec![next_pc[bit]],
                vec![next_pc[bit]],
            ));
            relation.add(BitRow::new(
                vec![target[bit]],
                vec![target[bit]],
                vec![target[bit]],
            ));
            relation.add(BitRow::new(
                vec![link[bit]],
                vec![link[bit]],
                vec![link[bit]],
            ));
            relation.add(BitRow::new(
                vec![pc[bit]],
                vec![one],
                vec![pc_add.a[bit] as VarId],
            ));
            relation.add(BitRow::new(
                vec![link[bit]],
                vec![one],
                vec![pc_add.out[bit] as VarId],
            ));
            let constant = pc_add.b[bit] as VarId;
            if bit == 2 {
                relation.add(BitRow::new(vec![constant], vec![one], vec![one]));
            } else {
                relation.add(BitRow::new(vec![constant], vec![one], Vec::new()));
            }
            relation.add(BitRow::new(
                vec![next_pc[bit]],
                vec![one],
                vec![target[bit]],
            ));
        }
        relation.add(BitRow::new(
            vec![pc_add.gate as VarId],
            vec![one],
            vec![one],
        ));
        Self {
            width,
            pc_add,
            pc,
            next_pc,
            target,
            link,
            one,
            relation,
        }
    }

    fn witness_bits(&self, pc: u64, target: u64) -> Vec<bool> {
        // Always drive the adder gate high so the relation holds for inactive
        // rows too; inactive rows are ignored by the selector/PC mux.
        let mut bits = self.pc_add.witness(pc, 4, true);
        bits.resize(self.relation.num_vars, false);
        for bit in 0..self.width {
            bits[self.pc[bit]] = (pc >> bit) & 1 == 1;
            bits[self.link[bit]] = ((pc + 4) >> bit) & 1 == 1;
            bits[self.target[bit]] = (target >> bit) & 1 == 1;
            bits[self.next_pc[bit]] = (target >> bit) & 1 == 1;
        }
        bits
    }

    fn witness_at(&self, pc: u64, target: u64) -> Vec<bool> {
        self.witness_bits(pc, target)
    }
}

impl PcComponent for JumpPcRow {
    fn kind(&self) -> u8 {
        MIXED_JUMP
    }
    fn relation(&self) -> &BitRelation {
        &self.relation
    }
    fn pc(&self) -> &[magnetar_constraint::VarId] {
        &self.pc
    }
    fn next_pc(&self) -> &[magnetar_constraint::VarId] {
        &self.next_pc
    }
    fn one(&self) -> magnetar_constraint::VarId {
        self.one
    }
    fn witness(&self, pc: u64, input: &MixedAluBranchInput) -> Result<Vec<bool>, RuntimeError> {
        match input {
            MixedAluBranchInput::Jump { target } => Ok(self.witness_at(pc, *target)),
            _ => Ok(self.witness_bits(pc, 0)),
        }
    }

    fn claim_interface_into(
        &self,
        out: &mut Vec<(magnetar_constraint::VarId, bool)>,
        input: &MixedAluBranchInput,
        _selected: bool,
    ) {
        let target = match input {
            MixedAluBranchInput::Jump { target } => *target,
            _ => 0,
        };
        push_bits(out, &self.target, target);
        out.push((self.one, true));
    }
}

trait PcComponent: Sync {
    fn kind(&self) -> u8;
    fn relation(&self) -> &BitRelation;
    fn pc(&self) -> &[magnetar_constraint::VarId];
    fn next_pc(&self) -> &[magnetar_constraint::VarId];
    fn one(&self) -> magnetar_constraint::VarId;
    fn witness(&self, pc: u64, input: &MixedAluBranchInput) -> Result<Vec<bool>, RuntimeError>;

    /// The row's interface with the rest of the machine: the operand and
    /// selector columns it takes from the input, plus the columns that carry
    /// its result (bound to `rd_value`). The verified CPU relation determines
    /// every other row column.
    fn claim_interface_into(
        &self,
        out: &mut Vec<(magnetar_constraint::VarId, bool)>,
        input: &MixedAluBranchInput,
        _selected: bool,
    );

}

impl PcComponent for AluPcRow {
    fn kind(&self) -> u8 {
        MIXED_ALU
    }
    fn relation(&self) -> &BitRelation {
        &self.relation
    }
    fn pc(&self) -> &[magnetar_constraint::VarId] {
        &self.pc
    }
    fn next_pc(&self) -> &[magnetar_constraint::VarId] {
        &self.next_pc
    }
    fn one(&self) -> magnetar_constraint::VarId {
        self.instr.one
    }
    fn witness(&self, pc: u64, input: &MixedAluBranchInput) -> Result<Vec<bool>, RuntimeError> {
        Ok(match input {
            MixedAluBranchInput::Alu { left, right, op } => self.witness_at(pc, *left, *right, *op),
            _ => self.witness_at(pc, 0, 0, crate::simd_f2::GatedAluOp::Inactive),
        })
    }

    fn claim_interface_into(
        &self,
        out: &mut Vec<(magnetar_constraint::VarId, bool)>,
        input: &MixedAluBranchInput,
        _selected: bool,
    ) {
        use crate::simd_f2::GatedAluOp;
        let (left, right, op) = match input {
            MixedAluBranchInput::Alu { left, right, op } => (*left, *right, *op),
            _ => (0, 0, GatedAluOp::Inactive),
        };
        let instr = &self.instr;
        push_bits(out, &instr.a, left);
        push_bits(out, &instr.b, right);
        let (xor, and, or, add, sub, slt, slts, lui, auipc, jal, jalr) = match op {
            GatedAluOp::Xor => (true, false, false, false, false, false, false, false, false, false, false),
            GatedAluOp::And => (false, true, false, false, false, false, false, false, false, false, false),
            GatedAluOp::Or => (false, false, true, false, false, false, false, false, false, false, false),
            GatedAluOp::Add => (false, false, false, true, false, false, false, false, false, false, false),
            GatedAluOp::Sub => (false, false, false, false, true, false, false, false, false, false, false),
            GatedAluOp::Sltu => (false, false, false, false, false, true, false, false, false, false, false),
            GatedAluOp::Slt => (false, false, false, false, false, false, true, false, false, false, false),
            GatedAluOp::Lui => (false, false, false, false, false, false, false, true, false, false, false),
            GatedAluOp::Auipc => (false, false, false, true, false, false, false, false, true, false, false),
            GatedAluOp::Jal => (false, false, false, true, false, false, false, false, false, true, false),
            GatedAluOp::Jalr => (false, false, false, true, false, false, false, false, false, false, true),
            GatedAluOp::Inactive => (false, false, false, false, false, false, false, false, false, false, false),
        };
        for (var, value) in [
            (instr.is_alu, xor || and || or || add || sub || slt || slts || lui || auipc || jal || jalr),
            (instr.is_xor, xor),
            (instr.is_and, and),
            (instr.is_or, or),
            (instr.is_add, add),
            (instr.is_sub, sub),
            (instr.is_slt, slt),
            (instr.is_slts, slts),
            (instr.is_lui, lui),
            (instr.is_auipc, auipc),
            (instr.is_jal, jal),
            (instr.is_jalr, jalr),
            (instr.slt_mode, slt || slts),
            (instr.one, true),
        ] {
            out.push((var, value));
        }
        // The relation derives `out` from the claimed operands and selectors,
        // so the result columns are not claimed here.
    }
}

impl PcComponent for BranchPcRow {
    fn kind(&self) -> u8 {
        MIXED_BRANCH
    }
    fn relation(&self) -> &BitRelation {
        &self.relation
    }
    fn pc(&self) -> &[magnetar_constraint::VarId] {
        &self.pc
    }
    fn next_pc(&self) -> &[magnetar_constraint::VarId] {
        &self.next_pc
    }
    fn one(&self) -> magnetar_constraint::VarId {
        self.instr.one
    }
    fn witness(&self, pc: u64, input: &MixedAluBranchInput) -> Result<Vec<bool>, RuntimeError> {
        Ok(match input {
            MixedAluBranchInput::Fetch {
                left,
                right,
                imm,
                kind,
            } => self.witness_at(pc, *imm, *left, *right, *kind),
            _ => self.witness_at(pc, 0, 0, 1, crate::branch_row::BranchKind::Beq),
        })
    }

    fn claim_interface_into(
        &self,
        out: &mut Vec<(magnetar_constraint::VarId, bool)>,
        input: &MixedAluBranchInput,
        _selected: bool,
    ) {
        let (left, right, kind) = match input {
            MixedAluBranchInput::Fetch {
                left,
                right,
                kind,
                ..
            } => (*left, *right, *kind),
            _ => (0, 1, crate::branch_row::BranchKind::Beq),
        };
        use crate::branch_row::BranchKind;
        let instr = &self.instr;
        push_bits(out, &instr.rs1, left);
        push_bits(out, &instr.rs2, right);
        for (var, value) in [
            (instr.is_beq, kind == BranchKind::Beq),
            (instr.is_bne, kind == BranchKind::Bne),
            (instr.is_blt, kind == BranchKind::Blt),
            (instr.is_bge, kind == BranchKind::Bge),
            (instr.is_bltu, kind == BranchKind::Bltu),
            (instr.is_bgeu, kind == BranchKind::Bgeu),
            (instr.is_branch, true),
            (instr.one, true),
        ] {
            out.push((var, value));
        }
    }
}

impl PcComponent for MemPcRow {
    fn kind(&self) -> u8 {
        MIXED_MEMORY
    }
    fn relation(&self) -> &BitRelation {
        &self.relation
    }
    fn pc(&self) -> &[magnetar_constraint::VarId] {
        &self.pc
    }
    fn next_pc(&self) -> &[magnetar_constraint::VarId] {
        &self.next_pc
    }
    fn one(&self) -> magnetar_constraint::VarId {
        self.instr.adder.gate
    }
    fn witness(&self, pc: u64, input: &MixedAluBranchInput) -> Result<Vec<bool>, RuntimeError> {
        Ok(match input {
            MixedAluBranchInput::Memory { rs1, imm, value } => {
                self.witness_at(pc, *rs1, *imm, *value)
            }
            _ => self.witness_at(pc, 0x10, 0, 0x40),
        })
    }

    fn claim_interface_into(
        &self,
        out: &mut Vec<(magnetar_constraint::VarId, bool)>,
        input: &MixedAluBranchInput,
        _selected: bool,
    ) {
        let (rs1, imm, value) = match input {
            MixedAluBranchInput::Memory { rs1, imm, value } => (*rs1, *imm, *value),
            _ => (0x10, 0, 0x40),
        };
        let instr = &self.instr;
        push_bits(out, &instr.adder.a, rs1);
        push_bits(out, &instr.adder.b, imm);
        out.push((instr.adder.gate, true));
        push_bits(out, &instr.data_in, value);
    }
}

impl PcComponent for ShiftPcRow {
    fn kind(&self) -> u8 {
        MIXED_SHIFT
    }
    fn relation(&self) -> &BitRelation {
        &self.relation
    }
    fn pc(&self) -> &[magnetar_constraint::VarId] {
        &self.pc
    }
    fn next_pc(&self) -> &[magnetar_constraint::VarId] {
        &self.next_pc
    }
    fn one(&self) -> magnetar_constraint::VarId {
        self.instr.one
    }
    fn witness(&self, pc: u64, input: &MixedAluBranchInput) -> Result<Vec<bool>, RuntimeError> {
        Ok(match input {
            MixedAluBranchInput::Shift { left, shamt, kind } => {
                self.witness_at(pc, *left, *shamt, *kind)
            }
            _ => self.witness_at(pc, 0x12, 2, crate::simd_f2::BitShiftKind::Sll),
        })
    }

    fn claim_interface_into(
        &self,
        out: &mut Vec<(magnetar_constraint::VarId, bool)>,
        input: &MixedAluBranchInput,
        _selected: bool,
    ) {
        use crate::simd_f2::BitShiftKind;
        let (left, shamt, kind) = match input {
            MixedAluBranchInput::Shift { left, shamt, kind } => (*left, *shamt, *kind),
            _ => (0x12, 2, BitShiftKind::Sll),
        };
        let instr = &self.instr;
        // All three barrel-shift relations hold the same operands in the
        // witness, so every one of them is claimed; the selectors carry the
        // instruction choice and the verified relation derives the result.
        for (relation, offset) in [
            (&instr.sll, 0usize),
            (&instr.srl, instr.srl_offset),
            (&instr.sra, instr.sra_offset),
        ] {
            out.extend(relation.rs1.iter().zip(claim_bits(left, relation.rs1.len())).map(|(var, bit)| (*var + offset, bit)));
            out.extend(relation.shamt.iter().zip(claim_bits(shamt, relation.shamt.len())).map(|(var, bit)| (*var + offset, bit)));
        }
        for (var, value) in [
            (instr.is_sll, kind == BitShiftKind::Sll),
            (instr.is_srl, kind == BitShiftKind::Srl),
            (instr.is_sra, kind == BitShiftKind::Sra),
            (instr.is_shift, true),
            (instr.one, true),
        ] {
            out.push((var, value));
        }
    }
}

impl PcComponent for MulPcRow {
    fn kind(&self) -> u8 {
        MIXED_MULTIPLY
    }
    fn relation(&self) -> &BitRelation {
        &self.relation
    }
    fn pc(&self) -> &[magnetar_constraint::VarId] {
        &self.pc
    }
    fn next_pc(&self) -> &[magnetar_constraint::VarId] {
        &self.next_pc
    }
    fn one(&self) -> magnetar_constraint::VarId {
        self.instr.one
    }
    fn witness(&self, pc: u64, input: &MixedAluBranchInput) -> Result<Vec<bool>, RuntimeError> {
        Ok(match input {
            MixedAluBranchInput::Multiply {
                left,
                right,
                high,
                signed_a,
                signed_b,
            } => self.witness_with_flags(pc, *left, *right, *high, *signed_a, *signed_b),
            _ => self.witness_at(pc, 0x12, 0x34),
        })
    }

    fn claim_interface_into(
        &self,
        out: &mut Vec<(magnetar_constraint::VarId, bool)>,
        input: &MixedAluBranchInput,
        _selected: bool,
    ) {
        let (left, right, signed_a, signed_b) = match input {
            MixedAluBranchInput::Multiply {
                left,
                right,
                signed_a,
                signed_b,
                ..
            } => (*left, *right, *signed_a, *signed_b),
            _ => (0x12, 0x34, false, false),
        };
        let instr = &self.instr;
        push_bits(out, &instr.a, left);
        push_bits(out, &instr.b, right);
        for (var, value) in [
            (instr.is_mul, true),
            (instr.signed_a, signed_a),
            (instr.signed_b, signed_b),
            (instr.one, true),
        ] {
            out.push((var, value));
        }
        // `product` follows from the claimed operands and sign flags.
    }
}

impl PcComponent for DivPcRow {
    fn kind(&self) -> u8 {
        MIXED_DIVIDE
    }
    fn relation(&self) -> &BitRelation {
        &self.relation
    }
    fn pc(&self) -> &[magnetar_constraint::VarId] {
        &self.pc
    }
    fn next_pc(&self) -> &[magnetar_constraint::VarId] {
        &self.next_pc
    }
    fn one(&self) -> magnetar_constraint::VarId {
        self.one
    }
    fn witness(&self, pc: u64, input: &MixedAluBranchInput) -> Result<Vec<bool>, RuntimeError> {
        Ok(match input {
            MixedAluBranchInput::Divide { num, den, .. } => self.witness_at(pc, *num, *den),
            _ => self.witness_at(pc, 0x60, 3),
        })
    }

    fn claim_interface_into(
        &self,
        out: &mut Vec<(magnetar_constraint::VarId, bool)>,
        input: &MixedAluBranchInput,
        _selected: bool,
    ) {
        let (num, den, is_rem) = match input {
            MixedAluBranchInput::Divide { num, den, is_rem } => (*num, *den, *is_rem),
            _ => (0x60, 3, false),
        };
        let instr = &self.instr;
        push_bits(out, &instr.num, num);
        push_bits(out, &instr.den, den);
        out.push((instr.is_div, true));
        let (quotient, remainder) = if den == 0 {
            (u64::MAX, num)
        } else {
            (num / den, num % den)
        };
        let _ = (quotient, remainder, is_rem);
    }
}

impl PcComponent for SDivPcRow {
    fn kind(&self) -> u8 {
        MIXED_SDIV
    }
    fn relation(&self) -> &BitRelation {
        &self.relation
    }
    fn pc(&self) -> &[magnetar_constraint::VarId] {
        &self.pc
    }
    fn next_pc(&self) -> &[magnetar_constraint::VarId] {
        &self.next_pc
    }
    fn one(&self) -> magnetar_constraint::VarId {
        self.one
    }
    fn witness(&self, pc: u64, input: &MixedAluBranchInput) -> Result<Vec<bool>, RuntimeError> {
        Ok(match input {
            MixedAluBranchInput::SignedDivide { num, den, .. } => self.witness_at(pc, *num, *den),
            _ => self.witness_at(pc, 0x20, 3),
        })
    }

    fn claim_interface_into(
        &self,
        out: &mut Vec<(magnetar_constraint::VarId, bool)>,
        input: &MixedAluBranchInput,
        _selected: bool,
    ) {
        let (num, den, is_rem) = match input {
            MixedAluBranchInput::SignedDivide { num, den, is_rem } => (*num, *den, *is_rem),
            _ => (0x20, 3, false),
        };
        let instr = &self.instr;
        push_bits(out, &instr.num, num);
        push_bits(out, &instr.den, den);
        out.push((instr.is_sdiv, true));
        let (a, b) = (num as i64, den as i64);
        let (quotient, remainder) = if b == 0 {
            (u64::MAX, num)
        } else {
            let q = a.wrapping_div(b) as u64;
            let r = a.wrapping_rem(b) as u64;
            (q, r)
        };
        let _ = (quotient, remainder, is_rem);
        out.push((instr.one, true));
    }
}

/// Reusable row-witness buffer: `clear` only resets the indices the previous
/// row wrote, so rebuilding a witness costs `O(row support)` instead of
/// `O(relation.num_vars)`.
struct WitnessScratch {
    bits: Vec<bool>,
    touched: Vec<usize>,
}

impl WitnessScratch {
    fn new(len: usize) -> Self {
        Self {
            bits: vec![false; len],
            touched: Vec::new(),
        }
    }

    fn clear(&mut self) {
        for index in self.touched.drain(..) {
            self.bits[index] = false;
        }
    }
}

struct DynamicMixedRow {
    width: usize,
    components: Vec<Box<dyn PcComponent>>,
    offsets: Vec<usize>,
    pc: Vec<magnetar_constraint::VarId>,
    next_pc: Vec<magnetar_constraint::VarId>,
    raw_next: Vec<magnetar_constraint::VarId>,
    pc_correction: magnetar_constraint::VarId,
    pc_step_add: crate::simd_f2::GatedBitAdder,
    pc_step_offset: usize,
    selectors: Vec<magnetar_constraint::VarId>,
    ands: Vec<Vec<magnetar_constraint::VarId>>,
    one: magnetar_constraint::VarId,
    relation: BitRelation,
}

impl DynamicMixedRow {
    fn build(mask: u8, width: usize) -> Result<Self, RuntimeError> {
        use magnetar_constraint::VarId;
        let mut components: Vec<Box<dyn PcComponent>> = Vec::new();
        if mask & MIXED_ALU != 0 {
            components.push(Box::new(AluPcRow::new(width)));
        }
        if mask & MIXED_BRANCH != 0 {
            components.push(Box::new(BranchPcRow::new(width)));
        }
        if mask & MIXED_MEMORY != 0 {
            components.push(Box::new(MemPcRow::new(width)));
        }
        if mask & MIXED_SHIFT != 0 {
            components.push(Box::new(ShiftPcRow::new(width)));
        }
        if mask & MIXED_MULTIPLY != 0 {
            components.push(Box::new(MulPcRow::new(width)));
        }
        if mask & MIXED_DIVIDE != 0 {
            components.push(Box::new(DivPcRow::new(width)));
        }
        if mask & MIXED_SDIV != 0 {
            components.push(Box::new(SDivPcRow::new(width)));
        }
        if mask & MIXED_JUMP != 0 {
            components.push(Box::new(JumpPcRow::new(width)));
        }
        if components.is_empty() {
            return Err(RuntimeError::Proof("empty component mask".into()));
        }
        let mut relation = BitRelation::new(0);
        let mut offsets = Vec::with_capacity(components.len());
        for component in &components {
            let offset = relation.num_vars;
            offsets.push(offset);
            relation.num_vars += component.relation().num_vars;
            for row in &component.relation().rows {
                let shift = |vars: &[VarId]| vars.iter().map(|v| *v + offset).collect::<Vec<_>>();
                relation.add(BitRow::new(shift(&row.a), shift(&row.b), shift(&row.c)));
            }
        }
        let pc_step_add = crate::simd_f2::GatedBitAdder::new(width);
        let pc_step_offset = relation.num_vars;
        relation.num_vars += pc_step_add.relation.num_vars;
        for row in &pc_step_add.relation.rows {
            let shift = |vars: &[VarId]| vars.iter().map(|v| *v + pc_step_offset).collect::<Vec<_>>();
            relation.add(BitRow::new(shift(&row.a), shift(&row.b), shift(&row.c)));
        }
        let take = |relation: &mut BitRelation, n: usize| {
            let start = relation.num_vars;
            relation.num_vars += n;
            (start..start + n).map(|v| v as VarId).collect::<Vec<_>>()
        };
        let pc = take(&mut relation, width);
        let next_pc = take(&mut relation, width);
        let raw_next = take(&mut relation, width);
        let pc_correction = take(&mut relation, 1)[0];
        let selectors = take(&mut relation, components.len());
        let mut ands = Vec::with_capacity(components.len());
        for _ in 0..components.len() {
            ands.push(take(&mut relation, width));
        }
        let one = offsets[0] + components[0].one();
        for bit in 0..width {
            relation.add(BitRow::new(vec![pc[bit]], vec![pc[bit]], vec![pc[bit]]));
            relation.add(BitRow::new(
                vec![next_pc[bit]],
                vec![next_pc[bit]],
                vec![next_pc[bit]],
            ));
            relation.add(BitRow::new(
                vec![raw_next[bit]],
                vec![raw_next[bit]],
                vec![raw_next[bit]],
            ));
            let mut next_terms = Vec::with_capacity(components.len());
            for (index, component) in components.iter().enumerate() {
                relation.add(BitRow::new(
                    vec![component.pc()[bit] + offsets[index]],
                    vec![one],
                    vec![pc[bit]],
                ));
                relation.add(BitRow::new(
                    vec![selectors[index]],
                    vec![component.next_pc()[bit] + offsets[index]],
                    vec![ands[index][bit]],
                ));
                next_terms.push(ands[index][bit]);
            }
            relation.add(BitRow::new(vec![raw_next[bit]], vec![one], next_terms));
        }
        // raw_next = next_pc + 2 * pc_correction:
        // next_pc is corrected by 2 for compressed rows.
        for bit in 0..width {
            relation.add(BitRow::new(
                vec![next_pc[bit]],
                vec![one],
                vec![pc_step_offset as VarId + pc_step_add.a[bit]],
            ));
            relation.add(BitRow::new(
                vec![raw_next[bit]],
                vec![one],
                vec![pc_step_offset as VarId + pc_step_add.out[bit]],
            ));
            if bit == 1 {
                relation.add(BitRow::new(
                    vec![pc_correction],
                    vec![one],
                    vec![pc_step_offset as VarId + pc_step_add.b[bit]],
                ));
            } else {
                relation.add(BitRow::new(
                    vec![pc_step_offset as VarId + pc_step_add.b[bit]],
                    vec![one],
                    Vec::new(),
                ));
            }
        }
        relation.add(BitRow::new(
            vec![pc_step_offset as VarId + pc_step_add.gate],
            vec![one],
            vec![one],
        ));
        for selector in &selectors {
            relation.add(BitRow::new(
                vec![*selector],
                vec![*selector],
                vec![*selector],
            ));
        }
        relation.add(BitRow::new(selectors.clone(), vec![one], vec![one]));
        Ok(Self {
            width,
            components,
            offsets,
            pc,
            next_pc,
            raw_next,
            pc_correction,
            pc_step_add,
            pc_step_offset,
            selectors,
            ands,
            one,
            relation,
        })
    }

    fn witness_at(
        &self,
        pc: u64,
        input: &MixedAluBranchInput,
        pc_correction: bool,
    ) -> Result<Vec<bool>, RuntimeError> {
        let mut scratch = WitnessScratch::new(self.relation.num_vars);
        self.witness_at_scratch(&mut scratch, pc, input, pc_correction)?;
        Ok(std::mem::take(&mut scratch.bits))
    }

    /// Build the row witness into a reusable scratch buffer.
    ///
    /// `witness_at` is called once per cycle on the verifier and prover paths;
    /// allocating and zeroing a `relation.num_vars` (8192 at RV64) vector every
    /// time dominated segment binding, so the scratch clears only the indices
    /// that were set by the previous row.
    fn witness_at_scratch(
        &self,
        scratch: &mut WitnessScratch,
        pc: u64,
        input: &MixedAluBranchInput,
        pc_correction: bool,
    ) -> Result<(), RuntimeError> {
        scratch.clear();
        if scratch.bits.len() < self.relation.num_vars {
            scratch.bits.resize(self.relation.num_vars, false);
        }
        let mut touched = std::mem::take(&mut scratch.touched);
        let mut offset = 0usize;
        for component in &self.components {
            let instance = component.witness(pc, input)?;
            for (local, value) in instance.into_iter().enumerate() {
                if value {
                    scratch.bits[offset + local] = true;
                    touched.push(offset + local);
                }
            }
            offset += component.relation().num_vars;
        }
        let bits = &mut scratch.bits;
        let kind = input.kind();
        if !self
            .components
            .iter()
            .any(|component| component.kind() == kind)
        {
            return Err(RuntimeError::Proof(
                "trace row needs a component missing from the selected mask".into(),
            ));
        }
        for (index, selector) in self.selectors.iter().enumerate() {
            let value = self.components[index].kind() == kind;
            bits[*selector] = value;
            touched.push(*selector);
        }
        for bit in 0..self.width {
            bits[self.pc[bit]] = (pc >> bit) & 1 == 1;
            touched.push(self.pc[bit]);
        }
        for bit in 0..self.width {
            let mut next_value = false;
            for (index, component) in self.components.iter().enumerate() {
                let value = bits[component.next_pc()[bit] + self.offsets[index]];
                let and = &self.ands[index][bit];
                bits[*and] = bits[self.selectors[index]] && value;
                touched.push(*and);
                next_value ^= bits[*and];
            }
            bits[self.raw_next[bit]] = next_value;
            touched.push(self.raw_next[bit]);
        }
        bits[self.pc_correction] = pc_correction;
        touched.push(self.pc_correction);
        let raw = (0..self.width).fold(0u64, |value, bit| {
            if bits[self.raw_next[bit]] {
                value | (1 << bit)
            } else {
                value
            }
        });
        let next = raw.wrapping_sub(if pc_correction { 2 } else { 0 });
        for bit in 0..self.width {
            bits[self.next_pc[bit]] = ((next >> bit) & 1) == 1;
            touched.push(self.next_pc[bit]);
        }
        let addition = self
            .pc_step_add
            .witness(next, if pc_correction { 2 } else { 0 }, true);
        for (local, value) in addition.into_iter().enumerate() {
            bits[self.pc_step_offset + local] = value;
            touched.push(self.pc_step_offset + local);
        }
        scratch.touched = touched;
        Ok(())
    }
}

impl GatedRowLike for DynamicMixedRow {
    fn relation(&self) -> &BitRelation {
        &self.relation
    }
    fn packed_companion_system(&self) -> magnetar_constraint::ConstraintSystem {
        self.relation.to_system()
    }
    fn width(&self) -> usize {
        self.width
    }
    fn pc(&self) -> &[magnetar_constraint::VarId] {
        &self.pc
    }
    fn next_pc(&self) -> &[magnetar_constraint::VarId] {
        &self.next_pc
    }
    fn one(&self) -> magnetar_constraint::VarId {
        self.one
    }
}

fn dynamic_trace_bits(
    width: usize,
    rows: &[(u64, MixedAluBranchInput)],
    final_pc: u64,
    mask: u8,
) -> Result<(Vec<bool>, usize, u64), RuntimeError> {
    let row = DynamicMixedRow::build(mask, width)?;
    let cycles = rows.len().next_power_of_two().max(2);
    let initial_pc = rows[0].0;
    let (base_cols, _, _) = gated_shared_matrices(&row, cycles, None)?;
    let mut bits = Vec::with_capacity(cycles * base_cols);
    for index in 0..cycles {
        let (pc, mut input) = if index < rows.len() {
            rows[index]
        } else {
            (final_pc, dynamic_padding_input(mask, final_pc))
        };
        if index + 1 == rows.len() && final_pc == pc && mask & MIXED_JUMP == 0 {
            input = MixedAluBranchInput::Fetch {
                left: 0,
                right: 0,
                imm: 0,
                kind: crate::branch_row::BranchKind::Beq,
            };
        }
        let mut instance = row.witness_at(pc, &input, false)?;
        instance.resize(base_cols, false);
        bits.extend(instance);
    }
    Ok((bits, cycles, initial_pc))
}

pub fn prove_dynamic_selected_trace<B: magnetar_proof::BitPcs>(
    trace: &magnetar_spec::Trace,
    width: usize,
    backend: &B,
) -> Result<LockstepBatch<B>, RuntimeError> {
    use magnetar_proof::prove_lockstep_bits;

    let rows = mixed_alu_branch_rows_from_trace_dynamic(trace, width)?;
    let final_pc = trace.final_state.pc;
    let mut mask = mixed_rows_component_mask(&rows);
    if rows.len() < rows.len().next_power_of_two().max(2) {
        mask |= MIXED_BRANCH;
    }
    if rows.last().map(|(pc, _)| *pc) == Some(final_pc) && mask & MIXED_JUMP == 0 {
        mask |= MIXED_BRANCH;
    }
    let (bits, cycles, initial_pc) = dynamic_trace_bits(width, &rows, final_pc, mask)?;
    let row = DynamicMixedRow::build(mask, width)?;
    let (base_cols, s1, s2) = gated_shared_matrices(&row, cycles, Some((initial_pc, final_pc)))?;
    let layout = segment_layout(cycles * base_cols)?;
    let proof = prove_lockstep_bits(
        &bits, &s1[0], &s1[1], &s1[2], &s2[0], &s2[1], &s2[2], &layout, backend,
    )
    .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    Ok((proof, layout))
}

pub fn verify_dynamic_selected_trace<B: magnetar_proof::BitPcs>(
    trace: &magnetar_spec::Trace,
    proof: &LockstepProof<B::Commitment, B::Opening>,
    layout: &magnetar_constraint::WitnessLayout,
    width: usize,
    backend: &B,
) -> Result<(), RuntimeError> {
    use magnetar_proof::verify_lockstep_bits;

    let rows = mixed_alu_branch_rows_from_trace_dynamic(trace, width)?;
    let final_pc = trace.final_state.pc;
    let mut mask = mixed_rows_component_mask(&rows);
    if rows.len() < rows.len().next_power_of_two().max(2) {
        mask |= MIXED_BRANCH;
    }
    if rows.last().map(|(pc, _)| *pc) == Some(final_pc) && mask & MIXED_JUMP == 0 {
        mask |= MIXED_BRANCH;
    }
    let (bits, cycles, initial_pc) = dynamic_trace_bits(width, &rows, final_pc, mask)?;
    let packed = magnetar_proof::PackedBits::from_bools(&bits);
    let expected = backend
        .commit(&packed)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    if backend.commitment_bytes(&expected) != backend.commitment_bytes(&proof.commitment) {
        return Err(RuntimeError::Proof(
            "dynamic selected witness does not match the proof commitment".into(),
        ));
    }
    let row = DynamicMixedRow::build(mask, width)?;
    let (_, s1, s2) = gated_shared_matrices(&row, cycles, Some((initial_pc, final_pc)))?;
    verify_lockstep_bits(
        &s1[0], &s1[1], &s1[2], &s2[0], &s2[1], &s2[2], layout, proof, backend,
    )
    .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    Ok(())
}

struct SegmentedDynamicRow {
    width: usize,
    relation: BitRelation,
    pc: Vec<magnetar_constraint::VarId>,
    next_pc: Vec<magnetar_constraint::VarId>,
    one: magnetar_constraint::VarId,
}

impl GatedRowLike for SegmentedDynamicRow {
    fn relation(&self) -> &BitRelation {
        &self.relation
    }
    fn packed_companion_system(&self) -> magnetar_constraint::ConstraintSystem {
        self.relation.to_system()
    }
    fn width(&self) -> usize {
        self.width
    }
    fn pc(&self) -> &[magnetar_constraint::VarId] {
        &self.pc
    }
    fn next_pc(&self) -> &[magnetar_constraint::VarId] {
        &self.next_pc
    }
    fn one(&self) -> magnetar_constraint::VarId {
        self.one
    }
}

/// Segment group size for the selected-CPU lockstep layout.
///
/// The proof carries one segment claim per group, so the group size trades
/// proof size and verifier work (O(cycles/group)) against the per-segment
/// lockstep cost. The default is 4096 (measured best at 2^18/2^19);
/// `MAGNETAR_SEGMENT_GROUP` overrides it for A/B.
fn segment_group(cycles: usize) -> usize {
    let requested = std::env::var("MAGNETAR_SEGMENT_GROUP")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|value| value.is_power_of_two() && *value > 0)
        .unwrap_or(4096);
    requested.min(cycles).max(1)
}

/// Cached uniform segment layout for the selected-CPU verifier.
///
/// The layout is a pure function of `(mask, width, cycles, block_cols)` and is
/// built from `cycles/64` uniform segments, so rebuilding it on every
/// verification is O(cycles) allocations. The verifier is often run repeatedly
/// on the same shape (benchmarks, batched verification), so the layout is
/// cached process-wide; the first verification still pays the O(cycles) build.
fn cached_segment_layout(
    mask: u8,
    width: usize,
    cycles: usize,
    block_cols: usize,
) -> Result<magnetar_constraint::WitnessLayout, RuntimeError> {
    use std::sync::{Mutex, OnceLock};
    static CACHE: OnceLock<
        Mutex<
            std::collections::HashMap<
                (u8, usize, usize, usize, usize),
                magnetar_constraint::WitnessLayout,
            >,
        >,
    > = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(std::collections::HashMap::new()));
    let group = segment_group(cycles);
    let key = (mask, width, cycles, block_cols, group);
    if let Some(layout) = cache.lock().expect("layout cache").get(&key) {
        return Ok(layout.clone());
    }
    use magnetar_constraint::{Segment, SegmentKind, SegmentOwner, WitnessLayout};
    let mut segments = Vec::with_capacity(cycles / group);
    for start in (0..cycles).step_by(group) {
        segments.push(Segment::new(
            format!("group{start}"),
            start * block_cols,
            group * block_cols,
            SegmentKind::Direct,
            SegmentOwner::Cpu,
        ));
    }
    let layout =
        WitnessLayout::new(segments).map_err(|error| RuntimeError::Proof(error.to_string()))?;
    cache
        .lock()
        .expect("layout cache")
        .insert(key, layout.clone());
    Ok(layout)
}

fn segmented_dynamic_row(
    mask: u8,
    width: usize,
    cycles: usize,
) -> Result<
    (
        SegmentedDynamicRow,
        Vec<usize>,
        magnetar_constraint::WitnessLayout,
    ),
    RuntimeError,
> {
    use magnetar_constraint::{Segment, SegmentKind, SegmentOwner, WitnessLayout};
    let original = DynamicMixedRow::build(mask, width)?;
    let mut mapping = vec![usize::MAX; original.relation.num_vars];
    let mut cursor = 0usize;
    for (index, component) in original.components.iter().enumerate() {
        let len = component.relation().num_vars;
        for local in 0..len {
            mapping[original.offsets[index] + local] = cursor + local;
        }
        cursor += len;
    }
    let step_len = original.pc_step_add.relation.num_vars;
    for local in 0..step_len {
        mapping[original.pc_step_offset + local] = cursor + local;
    }
    cursor += step_len;
    for selector in &original.selectors {
        mapping[*selector] = cursor;
        cursor += 1;
    }
    for and in &original.ands {
        for var in and {
            mapping[*var] = cursor;
            cursor += 1;
        }
    }
    for var in &original.raw_next {
        mapping[*var] = cursor;
        cursor += 1;
    }
    mapping[original.pc_correction] = cursor;
    cursor += 1;
    for bit in 0..width {
        mapping[original.pc[bit]] = cursor;
        cursor += 1;
        mapping[original.next_pc[bit]] = cursor;
        cursor += 1;
    }
    if cursor != original.relation.num_vars {
        return Err(RuntimeError::Proof(
            "dynamic segmented mapping size mismatch".into(),
        ));
    }
    let block_cols = (cursor + 1).next_power_of_two().max(2);
    if mapping.contains(&usize::MAX) {
        return Err(RuntimeError::Proof(
            "dynamic segmented mapping is incomplete".into(),
        ));
    }
    let mut relation = BitRelation::new(block_cols - 1);
    let map = |vars: &[magnetar_constraint::VarId]| {
        vars.iter().map(|var| mapping[*var]).collect::<Vec<_>>()
    };
    for row in &original.relation.rows {
        relation.add(BitRow::new(map(&row.a), map(&row.b), map(&row.c)));
    }
    let pc = original
        .pc
        .iter()
        .map(|var| mapping[*var])
        .collect::<Vec<_>>();
    let next_pc = original
        .next_pc
        .iter()
        .map(|var| mapping[*var])
        .collect::<Vec<_>>();
    let one = mapping[original.one];
    let row = SegmentedDynamicRow {
        width,
        relation,
        pc,
        next_pc,
        one,
    };
    let layout = cached_segment_layout(mask, width, cycles, block_cols)?;
    Ok((row, mapping, layout))
}

type DynamicSegmentProof<C, O> = (
    LockstepProof<C, O>,
    magnetar_constraint::WitnessLayout,
    u8,
    usize,
);

struct DynamicSegmentSetup {
    bits: magnetar_proof::PackedBits,
    layout: magnetar_constraint::WitnessLayout,
    mask: u8,
    cycles: usize,
    row: SegmentedDynamicRow,
    initial_pc: u64,
    final_pc: u64,
}

fn fill_input(
    index: usize,
    rows: &[(u64, MixedAluBranchInput)],
    final_pc: u64,
    mask: u8,
) -> (u64, MixedAluBranchInput) {
    let (pc, mut input) = if index < rows.len() {
        rows[index]
    } else {
        (final_pc, dynamic_padding_input(mask, final_pc))
    };
    if index + 1 == rows.len() && final_pc == pc && mask & MIXED_JUMP == 0 {
        input = MixedAluBranchInput::Fetch {
            left: 0,
            right: 0,
            imm: 0,
            kind: crate::branch_row::BranchKind::Beq,
        };
    }
    (pc, input)
}

/// Fill the witness bits of cycles `start..end`, writing each instance's
/// `base_cols`-bit block as whole words.
#[allow(clippy::too_many_arguments)]
fn fill_dynamic_instances(
    words: &mut [u64],
    start: usize,
    end: usize,
    per_instance: usize,
    rows: &[(u64, MixedAluBranchInput)],
    final_pc: u64,
    mask: u8,
    trace: &magnetar_spec::Trace,
    original: &DynamicMixedRow,
    row: &SegmentedDynamicRow,
    mapping: &[usize],
    base_cols: usize,
) -> Result<(), RuntimeError> {
    let mut scratch = WitnessScratch::new(original.relation.num_vars);
    let mut block = vec![false; base_cols];
    for (offset, index) in (start..end).enumerate() {
        let (pc, input) = fill_input(index, rows, final_pc, mask);
        let correction = row_pc_correction(trace.rows.get(index), &input);
        original.witness_at_scratch(&mut scratch, pc, &input, correction)?;
        block.fill(false);
        for (from, to) in mapping.iter().enumerate() {
            if scratch.bits[from] {
                block[*to] = true;
            }
        }
        if !row.relation.check(&block) {
            return Err(RuntimeError::Proof(format!(
                "dynamic row {index} relation fail"
            )));
        }
        let target = &mut words[offset * per_instance..(offset + 1) * per_instance];
        for (word, chunk) in target.iter_mut().zip(block.chunks(64)) {
            let mut packed = 0u64;
            for (bit, value) in chunk.iter().enumerate() {
                if *value {
                    packed |= 1u64 << bit;
                }
            }
            *word = packed;
        }
    }
    Ok(())
}

/// Per-class bit-plan for a dynamic mix (spike for the `base_cols` split,
/// `docs/BASE_COLS_REDESIGN.md`).
///
/// The shipped layout commits one `cycles x base_cols_union` bit matrix, where
/// `base_cols_union` is the padded variable count of the **union** of every
/// opcode class in the mix. A cycle only instantiates one class, so the union
/// row is mostly structural zeros. This plan records, for every class present in
/// the mix, its own column count and the cycles that run it -- the data the split
/// layout would need. It is a pure function of the mask, the cycle count and the
/// per-cycle class, so the verifier can derive the same plan from the ROM.
#[allow(dead_code)]
pub struct ClassSplitPlan {
    /// `(class mask bit, base_cols for that class alone)`.
    pub classes: Vec<(u8, usize)>,
    /// Cycles per class, in `classes` order.
    pub cycles: Vec<usize>,
    /// Union `base_cols` the shipped layout uses.
    pub union_base_cols: usize,
}

/// Build the per-class plan for a mix mask and the per-cycle class vector.
#[allow(dead_code)]
pub(crate) fn class_split_plan(
    mask: u8,
    width: usize,
    cycle_classes: &[u8],
) -> Result<ClassSplitPlan, RuntimeError> {
    let mut classes = Vec::new();
    for bit in 0..8u8 {
        let class = 1u8 << bit;
        if mask & class == 0 {
            continue;
        }
        let vars = mixed_row_relation_vars(class, width)?;
        classes.push((class, (vars + 1).next_power_of_two()));
    }
    let mut cycles = vec![0usize; classes.len()];
    for class in cycle_classes {
        match classes.iter().position(|(bit, _)| bit == class) {
            Some(index) => cycles[index] += 1,
            None => {
                return Err(RuntimeError::Proof(format!(
                    "cycle class {class} is outside the mix mask {mask}"
                )))
            }
        }
    }
    let union_base_cols = (mixed_row_relation_vars(mask, width)? + 1).next_power_of_two();
    Ok(ClassSplitPlan {
        classes,
        cycles,
        union_base_cols,
    })
}

/// The class a per-cycle input belongs to, as a mask bit.
#[allow(dead_code)]
pub(crate) fn input_class(input: &MixedAluBranchInput) -> u8 {
    match input {
        MixedAluBranchInput::Alu { .. } => MIXED_ALU,
        MixedAluBranchInput::Fetch { .. } => MIXED_BRANCH,
        MixedAluBranchInput::Memory { .. } => MIXED_MEMORY,
        MixedAluBranchInput::Shift { .. } => MIXED_SHIFT,
        MixedAluBranchInput::Multiply { .. } => MIXED_MULTIPLY,
        MixedAluBranchInput::Divide { .. } => MIXED_DIVIDE,
        MixedAluBranchInput::SignedDivide { .. } => MIXED_SDIV,
        MixedAluBranchInput::Jump { .. } => MIXED_JUMP,
    }
}

/// Fill the **union** bit matrix for an explicit mask (single-threaded).
///
/// Test-only mirror of `dynamic_segment_setup`'s fill stage, kept separate so the
/// spike can compare a mask-restricted fill against the shipped union fill
/// without touching the production path.
#[cfg(test)]
pub(crate) fn union_bits_for_mask(
    trace: &magnetar_spec::Trace,
    rows: &[(u64, MixedAluBranchInput)],
    final_pc: u64,
    mask: u8,
    cycles: usize,
    width: usize,
) -> Result<magnetar_proof::PackedBits, RuntimeError> {
    let original = DynamicMixedRow::build(mask, width)?;
    let (row, mapping, _layout) = segmented_dynamic_row(mask, width, cycles)?;
    let base_cols = (row.relation.num_vars + 1).next_power_of_two().max(2);
    let mut bits = magnetar_proof::PackedBits::zeroed(cycles * base_cols);
    let mut scratch = WitnessScratch::new(original.relation.num_vars);
    let mut block = vec![false; base_cols];
    for index in 0..cycles {
        let (pc, input) = fill_input(index, rows, final_pc, mask);
        let correction = row_pc_correction(trace.rows.get(index), &input);
        original.witness_at_scratch(&mut scratch, pc, &input, correction)?;
        block.fill(false);
        for (from, to) in mapping.iter().enumerate() {
            if scratch.bits[from] {
                block[*to] = true;
            }
        }
        for (column, value) in block.iter().enumerate() {
            if *value {
                bits.set(index * base_cols + column, true);
            }
        }
    }
    Ok(bits)
}

/// Fill one class's bit matrix from the cycles that run it.
///
/// `rows` is the whole (padded) cycle list; the cycles whose class equals
/// `class` are laid out densely in the returned matrix, in cycle order. The
/// result must equal the corresponding rows of the union matrix, which is the
/// equivalence the spike gate checks.
/// Convenience wrappers for the step-4 measurement example: derive the plan and
/// the split witnesses from a trace, using the same mask rules the prover uses.
#[allow(dead_code)]
pub fn class_split_plan_for_trace(
    trace: &magnetar_spec::Trace,
    width: usize,
) -> Result<ClassSplitPlan, RuntimeError> {
    let rows = mixed_alu_branch_rows_from_trace_dynamic(trace, width)?;
    let mask = dynamic_mask(&rows, trace);
    let cycles = rows.len().next_power_of_two().max(2);
    let final_pc = trace.final_state.pc;
    let classes: Vec<u8> = (0..cycles)
        .map(|index| input_class(&fill_input(index, &rows, final_pc, mask).1))
        .collect();
    class_split_plan(mask, width, &classes)
}

#[allow(dead_code)]
pub fn union_bits_for_trace(
    trace: &magnetar_spec::Trace,
    width: usize,
) -> Result<magnetar_proof::PackedBits, RuntimeError> {
    let rows = mixed_alu_branch_rows_from_trace_dynamic(trace, width)?;
    let mask = dynamic_mask(&rows, trace);
    let cycles = rows.len().next_power_of_two().max(2);
    let final_pc = trace.final_state.pc;
    let setup = dynamic_segment_setup(trace, width)?;
    let _ = (mask, cycles, final_pc);
    Ok(setup.bits)
}

#[allow(dead_code)]
pub fn chain_bits_for_trace(
    trace: &magnetar_spec::Trace,
    width: usize,
) -> Result<magnetar_proof::PackedBits, RuntimeError> {
    let rows = mixed_alu_branch_rows_from_trace_dynamic(trace, width)?;
    let mask = dynamic_mask(&rows, trace);
    let cycles = rows.len().next_power_of_two().max(2);
    Ok(chain_row_bits(
        &rows,
        trace.final_state.pc,
        mask,
        cycles,
        width,
    ))
}

#[allow(dead_code)]
pub fn class_bits_for_trace(
    trace: &magnetar_spec::Trace,
    width: usize,
    class: u8,
) -> Result<magnetar_proof::PackedBits, RuntimeError> {
    let rows = mixed_alu_branch_rows_from_trace_dynamic(trace, width)?;
    let mask = dynamic_mask(&rows, trace);
    let cycles = rows.len().next_power_of_two().max(2);
    fill_class_bits(trace, &rows, trace.final_state.pc, mask, class, cycles, width)
}

/// The mix mask the prover derives for a trace (same rules as
/// `dynamic_segment_setup`).
#[allow(dead_code)]
pub fn dynamic_mask(rows: &[(u64, MixedAluBranchInput)], trace: &magnetar_spec::Trace) -> u8 {
    let mut mask = mixed_rows_component_mask(rows);
    if rows.len() < rows.len().next_power_of_two().max(2) {
        mask |= MIXED_BRANCH;
    }
    if rows.last().map(|(pc, _)| *pc) == Some(trace.final_state.pc) && mask & MIXED_JUMP == 0 {
        mask |= MIXED_BRANCH;
    }
    mask
}

/// Position keys for the segment binding (`BASE_COLS_REDESIGN.md` §13/§17).
///
/// Each class segment carries, per row, the **global cycle index** of that row.
/// The chain's key for cycle `j` is `j + class(j) * 2^index_bits`, and a class
/// row's key is the same encoding for its own cycle. A multiset equality between
/// the chain's `C` keys and the concatenation of the class segments' keys then
/// proves that every cycle appears in exactly one class segment, at the right
/// position, with the right class.
#[allow(dead_code)]
pub struct PositionKeys {
    /// `log2(cycles)`.
    pub index_bits: usize,
    /// One key per cycle, in cycle order.
    pub chain: Vec<F2_128>,
    /// One key per class, in `plan.classes` order, in that class's row order.
    pub classes: Vec<Vec<F2_128>>,
}

/// Build the position keys for a trace.
#[allow(dead_code)]
pub fn position_keys(
    trace: &magnetar_spec::Trace,
    width: usize,
) -> Result<PositionKeys, RuntimeError> {
    let rows = mixed_alu_branch_rows_from_trace_dynamic(trace, width)?;
    let cycles = rows.len().next_power_of_two().max(2);
    let final_pc = trace.final_state.pc;
    let mask = dynamic_mask(&rows, trace);
    let index_bits = cycles.trailing_zeros() as usize;
    let mut chain = Vec::with_capacity(cycles);
    for index in 0..cycles {
        let (_, input) = fill_input(index, &rows, final_pc, mask);
        let class = input_class(&input);
        chain.push(F2_128::from((index as u64) | (u64::from(class) << index_bits)));
    }
    let plan = class_split_plan_for_trace(trace, width)?;
    let mut classes = vec![Vec::new(); plan.classes.len()];
    for index in 0..cycles {
        let (_, input) = fill_input(index, &rows, final_pc, mask);
        let class = input_class(&input);
        let position = plan
            .classes
            .iter()
            .position(|(bit, _)| *bit == class)
            .ok_or_else(|| RuntimeError::Proof(format!("class {class} is not in the plan")))?;
        classes[position].push(F2_128::from((index as u64) | (u64::from(class) << index_bits)));
    }
    Ok(PositionKeys {
        index_bits,
        chain,
        classes,
    })
}

impl PositionKeys {
    /// Clone for the tampering test.
    #[allow(dead_code)]
    fn clone_for_test(&self) -> Self {
        Self {
            index_bits: self.index_bits,
            chain: self.chain.clone(),
            classes: self.classes.clone(),
        }
    }
}

/// Check the multiset equality locally (the witness-level half of the binding;
/// the proof version is a `logup_star` reduction, see §17).
#[allow(dead_code)]
pub fn position_keys_cover_all_cycles(keys: &PositionKeys) -> bool {
    let mut class_keys = Vec::new();
    for segment in &keys.classes {
        class_keys.extend(segment.iter().copied());
    }
    if class_keys.len() != keys.chain.len() {
        return false;
    }
    // Both sides sorted: equality of multisets without a map allocation.
    let mut expected = keys.chain.clone();
    expected.sort_by_key(|value| value.value());
    class_keys.sort_by_key(|value| value.value());
    expected == class_keys
}

/// One segment's lockstep proof plus the shape the verifier rebuilds its matrices
/// from (no witness needed).
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(
    bound = "<magnetar_proof::RingSwitchPackedBitPcs<magnetar_pcs::P3BinaryPcs> as magnetar_proof::BitPcs>::Commitment: serde::Serialize + serde::de::DeserializeOwned, <magnetar_proof::RingSwitchPackedBitPcs<magnetar_pcs::P3BinaryPcs> as magnetar_proof::BitPcs>::Opening: serde::Serialize + serde::de::DeserializeOwned"
)]
pub struct SplitSegmentProof {
    pub base_cols: usize,
    pub cycles: usize,
    /// Statement bounds the matrices were built with (chain segment only).
    pub statement: Option<(u64, u64)>,
    pub layout: magnetar_constraint::WitnessLayout,
    pub proof: magnetar_proof::LockstepProof<
        <magnetar_proof::RingSwitchPackedBitPcs<magnetar_pcs::P3BinaryPcs> as magnetar_proof::BitPcs>::Commitment,
        <magnetar_proof::RingSwitchPackedBitPcs<magnetar_pcs::P3BinaryPcs> as magnetar_proof::BitPcs>::Opening,
    >,
}

/// Prove the split's selected segments: the chain segment (with statement bounds)
/// and one projected component segment per class (no chain rows, no bounds).
///
/// The temporary union witness is used only to fill the segments and is dropped
/// before this returns, so the caller can decide what stays committed.
#[allow(dead_code)]
pub fn prove_split_segments(
    trace: &magnetar_spec::Trace,
    width: usize,
) -> Result<(u8, usize, usize, SplitSegmentProof, Vec<SplitSegmentProof>, Vec<(u8, usize, usize)>), RuntimeError> {
    prove_split_segments_gated(trace, width, None, false)
        .map(|(mask, width, cycles, chain, classes, shapes, _)| {
            (mask, width, cycles, chain, classes, shapes)
        })
}

#[allow(clippy::type_complexity)]
fn prove_split_segments_gated(
    trace: &magnetar_spec::Trace,
    width: usize,
    gate: Option<&std::sync::mpsc::Receiver<()>>,
    claim: bool,
) -> Result<
    (
        u8,
        usize,
        usize,
        SplitSegmentProof,
        Vec<SplitSegmentProof>,
        Vec<(u8, usize, usize)>,
        Option<SplitClaimBindingData>,
    ),
    RuntimeError,
> {
    use magnetar_pcs::P3BinaryPcs;
    use magnetar_proof::{prove_lockstep_bits_streaming, RingSwitchPackedBitPcs};

    let rows = mixed_alu_branch_rows_from_trace_dynamic(trace, width)?;
    let cycles = rows.len().next_power_of_two().max(2);
    let final_pc = trace.final_state.pc;
    let mask = dynamic_mask(&rows, trace);
    let plan = class_split_plan_for_trace(trace, width)?;
    let backend = RingSwitchPackedBitPcs::new(P3BinaryPcs::with_params(100, 2, 19, 3));
    let profile = std::env::var_os("MAGNETAR_PROFILE_SELECTED").is_some();
    let started = std::time::Instant::now();
    let table_columns = if claim {
        Some(crate::claim_table::claim_table_columns_split(trace, width)?)
    } else {
        None
    };
    let mut claim_blocks = Vec::new();

    // Chain segment. Streamed: the dense `Vec<F2_128>` copy of the witness
    // (`cycles * base_cols` field elements) is what made step 3 reach 64.7 GiB
    // (`docs/BASE_COLS_REDESIGN.md` §23.2); the streaming prover folds the
    // packed bits directly.
    let chain_row = PcChainRow::new(width);
    let chain_witness = chain_row_bits(&rows, final_pc, mask, cycles, width);
    let (chain_cols, s1, s2) =
        gated_shared_matrices_lazy(&chain_row, cycles, Some((rows[0].0, final_pc)))?;
    let chain_layout = segment_layout(cycles * chain_cols)?;
    // The caller's mosaic commit may still hold its codeword; wait before this
    // proof's own commit so the two transients do not overlap.
    if let Some(gate) = gate {
        let _ = gate.recv();
    }
    let (chain_proof, chain_claim) = if let Some(table_columns) = table_columns.as_ref() {
        let chain_columns = (0..2 * width)
            .chain(std::iter::once(2 * width))
            .collect::<Vec<_>>();
        let chain_index = table_columns
            .layout
            .blocks
            .iter()
            .position(|block| block.class == 0)
            .ok_or_else(|| RuntimeError::Proof("split claim chain block missing".into()))?;
        let (proof, data) = prove_claimed_split_segment(
            &backend, 0, mask, width, cycles, &chain_witness, &s1, &s2, &chain_layout,
            chain_cols, Some((rows[0].0, final_pc)), table_columns, chain_index, &chain_columns,
        )?;
        (proof, Some(data))
    } else {
        let (proof, _) = prove_lockstep_bits_streaming(
            &chain_witness,
            &s1[0], &s1[1], &s1[2],
            &s2[0], &s2[1], &s2[2],
            &chain_layout,
            &backend,
        )?;
        (proof, None)
    };
    if let Some(data) = chain_claim {
        claim_blocks.push(data);
    }
    let chain = SplitSegmentProof {
        base_cols: chain_cols,
        cycles,
        statement: Some((rows[0].0, final_pc)),
        layout: chain_layout,
        proof: chain_proof,
    };
    if profile {
        eprintln!(
            "split chain: {:?} {} base_cols={chain_cols} cycles={cycles}",
            started.elapsed(),
            crate::memory_gib()
        );
    }

    // Class segments.
    let mut classes = Vec::with_capacity(plan.classes.len());
    let mut shapes = Vec::with_capacity(plan.classes.len());
    for (index, (class, _)) in plan.classes.iter().enumerate() {
        let class_cycles = plan.cycles[index].next_power_of_two().max(2);
        let row = ProjectedClassRow::new(mask, *class, width)?;
        let witness = fill_class_bits(trace, &rows, final_pc, mask, *class, cycles, width)?;
        let built = std::time::Instant::now();
        let (base_cols, s1, s2) =
            gated_shared_matrices_with_chain(&row, class_cycles, None, false)?;
        let layout = segment_layout(class_cycles * base_cols)?;
        if profile {
            eprintln!(
                "split class {class}: fill+matrices {:?} {} base_cols={base_cols} cycles_c={class_cycles}",
                built.elapsed(),
                crate::memory_gib()
            );
        }
        // Streamed for the same reason as the chain segment: a class witness is
        // `cycles_c * base_cols_c` bits, and the eager prover would turn that
        // into a field vector four times as large per segment.
        let proved = std::time::Instant::now();
        let (proof, class_claim) = if let Some(table_columns) = table_columns.as_ref() {
            let (_, class_columns) = split_claim_class_columns(mask, *class, width)?;
            let class_index = table_columns
                .layout
                .blocks
                .iter()
                .position(|block| block.class == *class)
                .ok_or_else(|| RuntimeError::Proof("split claim class block missing".into()))?;
            let (proof, data) = prove_claimed_split_segment(
                &backend, *class, mask, width, class_cycles, &witness, &s1, &s2, &layout,
                base_cols, None, table_columns, class_index, &class_columns,
            )?;
            (proof, Some(data))
        } else {
            let (proof, _) = prove_lockstep_bits_streaming(
                &witness, &s1[0], &s1[1], &s1[2], &s2[0], &s2[1], &s2[2], &layout, &backend,
            )?;
            (proof, None)
        };
        if let Some(data) = class_claim {
            claim_blocks.push(data);
        }
        if profile {
            eprintln!(
                "split class {class}: prove {:?} {}",
                proved.elapsed(),
                crate::memory_gib()
            );
        }
        classes.push(SplitSegmentProof {
            base_cols,
            cycles: class_cycles,
            statement: None,
            layout,
            proof,
        });
        shapes.push((*class, base_cols, class_cycles));
    }
    let claim = if claim {
        Some(SplitClaimBindingData {
            mask,
            width,
            cycles,
            blocks: claim_blocks,
        })
    } else {
        None
    };
    Ok((mask, width, cycles, chain, classes, shapes, claim))
}

/// Verify the split's selected segments against the statement alone.
#[allow(dead_code)]
pub fn verify_split_segments(
    mask: u8,
    width: usize,
    chain: &SplitSegmentProof,
    classes: &[SplitSegmentProof],
    shapes: &[(u8, usize, usize)],
) -> Result<(), RuntimeError> {
    verify_split_segments_with_points(mask, width, chain, classes, shapes).map(|_| ())
}

/// Verify every segment proof and return the inner point each one was checked
/// at, so a caller that also has the trace can recompute the segment claims
/// from it (the trace-bound check in [`verify_split_segments_against_trace`]).
#[allow(dead_code)]
pub fn verify_split_segments_with_points(
    mask: u8,
    width: usize,
    chain: &SplitSegmentProof,
    classes: &[SplitSegmentProof],
    shapes: &[(u8, usize, usize)],
) -> Result<(Vec<F2_128>, Vec<Vec<F2_128>>), RuntimeError> {
    use magnetar_pcs::P3BinaryPcs;
    use magnetar_proof::{verify_lockstep_bits_with_replacements_point, RingSwitchPackedBitPcs};

    let backend = RingSwitchPackedBitPcs::new(P3BinaryPcs::with_params(100, 2, 19, 3));
    let chain_row = PcChainRow::new(width);
    let (chain_cols, s1, s2) =
        gated_shared_matrices_lazy(&chain_row, chain.cycles, chain.statement)?;
    if chain_cols != chain.base_cols {
        return Err(RuntimeError::Proof("split: chain shape mismatch".into()));
    }
    let chain_point = verify_lockstep_bits_with_replacements_point(
        &s1[0], &s1[1], &s1[2], &s2[0], &s2[1], &s2[2], &chain.layout, &chain.proof, &backend, &[],
    )
    .map_err(|error| RuntimeError::Proof(format!("split: chain segment rejected: {error}")))?;
    if classes.len() != shapes.len() {
        return Err(RuntimeError::Proof("split: class shape count mismatch".into()));
    }
    let mut class_points = Vec::with_capacity(classes.len());
    for (segment, (class, base_cols, cycles)) in classes.iter().zip(shapes) {
        if segment.base_cols != *base_cols || segment.cycles != *cycles {
            return Err(RuntimeError::Proof("split: class shape mismatch".into()));
        }
        let row = ProjectedClassRow::new(mask, *class, width)?;
        let (cols, s1, s2) = gated_shared_matrices_with_chain(&row, *cycles, None, false)?;
        if cols != *base_cols {
            return Err(RuntimeError::Proof("split: class stride mismatch".into()));
        }
        let point = verify_lockstep_bits_with_replacements_point(
            &s1[0], &s1[1], &s1[2], &s2[0], &s2[1], &s2[2], &segment.layout, &segment.proof,
            &backend, &[],
        )
        .map_err(|error| {
            RuntimeError::Proof(format!("split: class {class} segment rejected: {error}"))
        })?;
        class_points.push(point);
    }
    Ok((chain_point, class_points))
}

/// One block's claim binding: the segment proof with the claim folded in, the
/// commitment-derived claim data, and the block's claim-table relation.
#[allow(dead_code)]
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(
    bound = "<magnetar_proof::RingSwitchPackedBitPcs<magnetar_pcs::P3BinaryPcs> as magnetar_proof::BitPcs>::Commitment: serde::Serialize + serde::de::DeserializeOwned, <magnetar_proof::RingSwitchPackedBitPcs<magnetar_pcs::P3BinaryPcs> as magnetar_proof::BitPcs>::Opening: serde::Serialize + serde::de::DeserializeOwned"
)]
pub struct SplitClaimBlockProof {
    /// `0` for the chain block, otherwise the class mask bit.
    pub class: u8,
    /// Padded segment rows (power of two).
    pub rows: usize,
    pub segment: SplitSegmentProof,
    pub row_point: Vec<F2_128>,
    pub alpha: F2_128,
    pub gamma: F2_128,
    pub target: F2_128,
    pub schema_root: [u8; 32],
    pub table: crate::claim_table::ClaimTableProof,
}

/// The split's per-block statement-only claim binding (prototype; the statement
/// root and v4 wiring are not attached yet).
#[allow(dead_code)]
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(
    bound = "<magnetar_proof::RingSwitchPackedBitPcs<magnetar_pcs::P3BinaryPcs> as magnetar_proof::BitPcs>::Commitment: serde::Serialize + serde::de::DeserializeOwned, <magnetar_proof::RingSwitchPackedBitPcs<magnetar_pcs::P3BinaryPcs> as magnetar_proof::BitPcs>::Opening: serde::Serialize + serde::de::DeserializeOwned"
)]
pub struct SplitClaimBindingProof {
    pub mask: u8,
    pub width: usize,
    pub cycles: usize,
    pub blocks: Vec<SplitClaimBlockProof>,
}

/// One block's claim data (no segment proof): the commitment-derived claim
/// point, the target and the block's claim-table relation. This is what travels
/// next to `selected_cpu.split` in a claimed-segment split proof.
#[allow(dead_code)]
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct SplitClaimBlockData {
    /// `0` for the chain block, otherwise the class mask bit.
    pub class: u8,
    pub rows: usize,
    pub row_point: Vec<F2_128>,
    pub alpha: F2_128,
    pub gamma: F2_128,
    pub target: F2_128,
    pub schema_root: [u8; 32],
    pub table: crate::claim_table::ClaimTableProof,
}

/// The data-only half of the split claim binding: everything the statement and
/// the verifier need, without a second copy of the segment proofs.
#[allow(dead_code)]
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct SplitClaimBindingData {
    pub mask: u8,
    pub width: usize,
    pub cycles: usize,
    pub blocks: Vec<SplitClaimBlockData>,
}

impl SplitClaimBindingProof {
    /// The data-only view (drops the segment proofs).
    #[allow(dead_code)]
    pub fn data(&self) -> SplitClaimBindingData {
        SplitClaimBindingData {
            mask: self.mask,
            width: self.width,
            cycles: self.cycles,
            blocks: self
                .blocks
                .iter()
                .map(|block| SplitClaimBlockData {
                    class: block.class,
                    rows: block.rows,
                    row_point: block.row_point.clone(),
                    alpha: block.alpha,
                    gamma: block.gamma,
                    target: block.target,
                    schema_root: block.schema_root,
                    table: block.table.clone(),
                })
                .collect(),
        }
    }
}

/// Prove one split segment with its block claim folded in, and the block's
/// claim-table relation. The table bits come from the host-built columns, so the
/// statement root and the proof cannot disagree.
#[allow(clippy::too_many_arguments)]
fn prove_claimed_split_segment(
    backend: &SplitClaimBackend,
    class: u8,
    mask: u8,
    width: usize,
    rows: usize,
    bits: &magnetar_proof::PackedBits,
    s1: &[magnetar_proof::SharedBlockMatrix; 3],
    s2: &[magnetar_proof::SharedBlockMatrix; 3],
    layout: &magnetar_constraint::WitnessLayout,
    base_cols: usize,
    statement: Option<(u64, u64)>,
    table_columns: &crate::claim_table::SplitClaimColumns,
    block_index: usize,
    columns: &[usize],
) -> Result<
    (
        magnetar_proof::LockstepProof<
            <SplitClaimBackend as magnetar_proof::BitPcs>::Commitment,
            <SplitClaimBackend as magnetar_proof::BitPcs>::Opening,
        >,
        SplitClaimBlockData,
    ),
    RuntimeError,
> {
    use magnetar_proof::{prove_lockstep_bits_streaming_claim, BitPcs};
    let _ = (base_cols, statement);
    let commitment = backend
        .commit(bits)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    let bytes = backend.commitment_bytes(&commitment);
    let row_bits = rows.trailing_zeros() as usize;
    let schema_root = split_claim_schema_root(mask, class, width, columns);
    let (row_point, alpha, gamma) = dynamic_claim_challenges(&bytes, &schema_root, row_bits);
    let table_bits =
        crate::claim_table::split_claim_block_table(table_columns, block_index, rows)?;
    let slots = crate::claim_table::split_claim_block_slots(table_columns, block_index, rows);
    let coeffs = split_claim_coeffs(slots, columns.len(), alpha);
    let mut h = vec![F2_128::from(0u64); slots];
    for (slot, value) in h.iter_mut().enumerate() {
        let values = (0..rows)
            .map(|row| F2_128::from(u64::from(table_bits.get(slot * rows + row))))
            .collect::<Vec<_>>();
        *value = crate::claim_table::eval_mle_f2(&values, &row_point);
    }
    let target = coeffs
        .iter()
        .zip(&h)
        .fold(F2_128::from(0u64), |sum, (coeff, value)| {
            sum + *coeff * *value
        });
    let claim = magnetar_proof::stream::LinearClaim {
        row_point: row_point.clone(),
        columns: columns
            .iter()
            .enumerate()
            .map(|(slot, column)| (*column, coeffs[slot]))
            .collect(),
        target,
    };
    let (proof, _) = prove_lockstep_bits_streaming_claim(
        bits, &s1[0], &s1[1], &s1[2], &s2[0], &s2[1], &s2[2], layout, backend, (&claim, gamma),
        &commitment,
    )
    .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    let spec = crate::claim_table::ClaimRelationSpec {
        schema_root: &schema_root,
        row_point: &row_point,
        alpha,
        gamma,
        target,
        commitment_bytes: &bytes,
        coeffs: &coeffs,
    };
    let table = crate::claim_table::prove_claim_relation(&table_bits, &spec)?;
    Ok((
        proof,
        SplitClaimBlockData {
            class,
            rows,
            row_point,
            alpha,
            gamma,
            target,
            schema_root,
            table,
        },
    ))
}

/// Domain-separated schema root of one block's claim columns. Both sides derive
/// it from public data (mask, class, width, columns).
pub(crate) fn split_claim_schema_root(
    mask: u8,
    class: u8,
    width: usize,
    columns: &[usize],
) -> [u8; 32] {
    let mut bytes = b"magnetar-split-claim-schema-v1".to_vec();
    bytes.push(mask);
    bytes.push(class);
    bytes.extend_from_slice(&(width as u64).to_le_bytes());
    for column in columns {
        bytes.extend_from_slice(&(*column as u64).to_le_bytes());
    }
    magnetar_transcript::sha256(&bytes)
}

type SplitClaimBackend =
    magnetar_proof::RingSwitchPackedBitPcs<magnetar_pcs::P3BinaryPcs>;

fn split_claim_backend() -> SplitClaimBackend {
    SplitClaimBackend::new(magnetar_pcs::P3BinaryPcs::with_params(100, 2, 19, 3))
}

/// Padded slot count: like the union claim table, keep the table at least 1024
/// bits so tiny blocks remain provable.
fn split_claim_slots(columns: usize, rows: usize) -> usize {
    let mut slots = columns.next_power_of_two().max(2);
    while slots.saturating_mul(rows) < 1024 {
        slots *= 2;
    }
    slots
}

fn split_claim_coeffs(slots: usize, column_count: usize, alpha: F2_128) -> Vec<F2_128> {
    let mut coeffs = vec![F2_128::from(0u64); slots];
    let mut power = F2_128::from(1u64);
    for coeff in coeffs.iter_mut().take(column_count) {
        *coeff = power;
        power = power * alpha;
    }
    coeffs
}

/// Prove the split's per-block claim binding for a trace (standalone form that
/// carries its own segment proofs; the production split prover stores the
/// data-only [`SplitClaimBindingData`] next to `selected.split` instead).
#[allow(dead_code)]
pub fn prove_split_claim_binding(
    trace: &magnetar_spec::Trace,
    width: usize,
) -> Result<SplitClaimBindingProof, RuntimeError> {
    let backend = split_claim_backend();
    let rows = mixed_alu_branch_rows_from_trace_dynamic(trace, width)?;
    let final_pc = trace.final_state.pc;
    let cycles = rows.len().next_power_of_two().max(2);
    let mask = dynamic_mask(&rows, trace);
    let plan = class_split_plan_for_trace(trace, width)?;
    let table_columns = crate::claim_table::claim_table_columns_split(trace, width)?;
    let mut blocks = Vec::with_capacity(1 + plan.classes.len());

    // Chain block.
    let chain_index = table_columns
        .layout
        .blocks
        .iter()
        .position(|block| block.class == 0)
        .ok_or_else(|| RuntimeError::Proof("split claim chain block missing".into()))?;
    let chain_columns = (0..2 * width)
        .chain(std::iter::once(2 * width))
        .collect::<Vec<_>>();
    let chain_row = PcChainRow::new(width);
    let chain_bits = chain_row_bits(&rows, final_pc, mask, cycles, width);
    let (chain_cols, s1, s2) =
        gated_shared_matrices_lazy(&chain_row, cycles, Some((rows[0].0, final_pc)))?;
    let layout = segment_layout(cycles * chain_cols)?;
    let (chain_proof, data) = prove_claimed_split_segment(
        &backend, 0, mask, width, cycles, &chain_bits, &s1, &s2, &layout, chain_cols,
        Some((rows[0].0, final_pc)), &table_columns, chain_index, &chain_columns,
    )?;
    blocks.push(SplitClaimBlockProof {
        class: 0,
        rows: cycles,
        segment: SplitSegmentProof {
            base_cols: chain_cols,
            cycles,
            statement: Some((rows[0].0, final_pc)),
            layout: layout.clone(),
            proof: chain_proof,
        },
        row_point: data.row_point,
        alpha: data.alpha,
        gamma: data.gamma,
        target: data.target,
        schema_root: data.schema_root,
        table: data.table,
    });

    // Class blocks.
    for (index, (class, _)) in plan.classes.iter().enumerate() {
        let class_cycles = plan.cycles[index].next_power_of_two().max(2);
        let (_, class_columns) = split_claim_class_columns(mask, *class, width)?;
        let class_index = table_columns
            .layout
            .blocks
            .iter()
            .position(|block| block.class == *class)
            .ok_or_else(|| RuntimeError::Proof("split claim class block missing".into()))?;
        let row = ProjectedClassRow::new(mask, *class, width)?;
        let class_bits = fill_class_bits(trace, &rows, final_pc, mask, *class, cycles, width)?;
        let (base_cols, s1, s2) =
            gated_shared_matrices_with_chain(&row, class_cycles, None, false)?;
        let layout = segment_layout(class_cycles * base_cols)?;
        let (class_proof, data) = prove_claimed_split_segment(
            &backend, *class, mask, width, class_cycles, &class_bits, &s1, &s2, &layout,
            base_cols, None, &table_columns, class_index, &class_columns,
        )?;
        blocks.push(SplitClaimBlockProof {
            class: *class,
            rows: class_cycles,
            segment: SplitSegmentProof {
                base_cols,
                cycles: class_cycles,
                statement: None,
                layout,
                proof: class_proof,
            },
            row_point: data.row_point,
            alpha: data.alpha,
            gamma: data.gamma,
            target: data.target,
            schema_root: data.schema_root,
            table: data.table,
        });
    }
    Ok(SplitClaimBindingProof {
        mask,
        width,
        cycles,
        blocks,
    })
}

/// One block of the split claim statement: its class, row count and the root of
/// its committed claim table.
#[allow(dead_code)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SplitClaimStatementBlock {
    pub class: u8,
    pub rows: usize,
    pub table_root: [u8; 32],
}

/// The split claim statement the host commits and the verifier recomposes.
#[allow(dead_code)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SplitClaimStatement {
    pub mask: u8,
    pub width: usize,
    pub cycles: usize,
    pub blocks: Vec<SplitClaimStatementBlock>,
    pub root: [u8; 32],
}

fn compose_split_claim_statement(
    mask: u8,
    width: usize,
    cycles: usize,
    blocks: Vec<SplitClaimStatementBlock>,
) -> SplitClaimStatement {
    let mut bytes = b"magnetar-split-claim-root-v1".to_vec();
    bytes.push(mask);
    bytes.extend_from_slice(&(width as u64).to_le_bytes());
    bytes.extend_from_slice(&(cycles as u64).to_le_bytes());
    for block in &blocks {
        bytes.push(block.class);
        bytes.extend_from_slice(&(block.rows as u64).to_le_bytes());
        bytes.extend_from_slice(&block.table_root);
    }
    SplitClaimStatement {
        mask,
        width,
        cycles,
        blocks,
        root: magnetar_transcript::sha256(&bytes),
    }
}

/// Host side: build every split block's claim table from the trace and commit
/// it, giving the roots the statement publishes.
#[allow(dead_code)]
pub(crate) fn split_claim_statement(
    trace: &magnetar_spec::Trace,
    width: usize,
) -> Result<SplitClaimStatement, RuntimeError> {
    use magnetar_proof::BitPcs;
    // The tables are committed by the claim-table backend (the same one
    // `prove_claim_relation` uses), not the segment backend.
    let backend = crate::claim_table::claim_table_backend();
    let rows = mixed_alu_branch_rows_from_trace_dynamic(trace, width)?;
    let cycles = rows.len().next_power_of_two().max(2);
    let mask = dynamic_mask(&rows, trace);
    let plan = class_split_plan_for_trace(trace, width)?;
    let columns = crate::claim_table::claim_table_columns_split(trace, width)?;
    // Same order as the prover: chain first, then the plan's classes.
    let mut specs = Vec::with_capacity(1 + plan.classes.len());
    specs.push((0u8, cycles));
    for (index, (class, _)) in plan.classes.iter().enumerate() {
        specs.push((*class, plan.cycles[index].next_power_of_two().max(2)));
    }
    let mut blocks = Vec::with_capacity(specs.len());
    for (class, rows_here) in specs {
        let block_index = columns
            .layout
            .blocks
            .iter()
            .position(|block| block.class == class)
            .ok_or_else(|| RuntimeError::Proof("split claim block missing".into()))?;
        let bits =
            crate::claim_table::split_claim_block_table(&columns, block_index, rows_here)?;
        let commitment = backend
            .commit(&bits)
            .map_err(|error| RuntimeError::Proof(error.to_string()))?;
        blocks.push(SplitClaimStatementBlock {
            class,
            rows: rows_here,
            table_root: crate::claim_table::claim_table_root(&commitment),
        });
    }
    Ok(compose_split_claim_statement(mask, width, cycles, blocks))
}

/// Verifier side: recompose the split claim statement from the proof's block
/// tables and compare it with the statement root.
#[allow(dead_code)]
pub(crate) fn split_claim_binding_statement(
    data: &SplitClaimBindingData,
) -> SplitClaimStatement {
    let blocks = data
        .blocks
        .iter()
        .map(|block| SplitClaimStatementBlock {
            class: block.class,
            rows: block.rows,
            table_root: crate::claim_table::claim_table_root(&block.table.commitment),
        })
        .collect::<Vec<_>>();
    compose_split_claim_statement(data.mask, data.width, data.cycles, blocks)
}

/// Verify one claimed split block: re-derive the claim point from the segment
/// commitment, rebuild the claim from the public columns, check the folded
/// segment claim, then the block table relation at the same point and target.
fn verify_claimed_split_block(
    mask: u8,
    width: usize,
    class: u8,
    segment: &SplitSegmentProof,
    data: &SplitClaimBlockData,
) -> Result<(), RuntimeError> {
    use magnetar_proof::{verify_lockstep_bits_with_replacements_claim_point, BitPcs};
    if data.class != class {
        return Err(RuntimeError::Proof("split claim block class mismatch".into()));
    }
    let rows = segment.cycles;
    if data.rows != rows {
        return Err(RuntimeError::Proof("split claim block row mismatch".into()));
    }
    let backend = split_claim_backend();
    let (s1, s2, columns): (
        [magnetar_proof::SharedBlockMatrix; 3],
        [magnetar_proof::SharedBlockMatrix; 3],
        Vec<usize>,
    ) = if class == 0 {
        let chain_row = PcChainRow::new(width);
        let (base_cols, s1, s2) = gated_shared_matrices_lazy(&chain_row, rows, segment.statement)?;
        if base_cols != segment.base_cols {
            return Err(RuntimeError::Proof("split claim stride mismatch".into()));
        }
        (
            s1,
            s2,
            (0..2 * width)
                .chain(std::iter::once(2 * width))
                .collect::<Vec<_>>(),
        )
    } else {
        let row = ProjectedClassRow::new(mask, class, width)?;
        let (base_cols, s1, s2) = gated_shared_matrices_with_chain(&row, rows, None, false)?;
        if base_cols != segment.base_cols {
            return Err(RuntimeError::Proof("split claim stride mismatch".into()));
        }
        let (_, columns) = split_claim_class_columns(mask, class, width)?;
        (s1, s2, columns)
    };
    let commitment_bytes = backend.commitment_bytes(&segment.proof.commitment);
    let row_bits = rows.trailing_zeros() as usize;
    let schema_root = split_claim_schema_root(mask, class, width, &columns);
    if schema_root != data.schema_root {
        return Err(RuntimeError::Proof("split claim schema mismatch".into()));
    }
    let (row_point, alpha, gamma) =
        dynamic_claim_challenges(&commitment_bytes, &schema_root, row_bits);
    if row_point != data.row_point || alpha != data.alpha || gamma != data.gamma {
        return Err(RuntimeError::Proof("split claim challenge mismatch".into()));
    }
    let slots = split_claim_slots(columns.len(), rows);
    let coeffs = split_claim_coeffs(slots, columns.len(), alpha);
    let claim = magnetar_proof::stream::LinearClaim {
        row_point: row_point.clone(),
        columns: columns
            .iter()
            .enumerate()
            .map(|(slot, column)| (*column, coeffs[slot]))
            .collect(),
        target: data.target,
    };
    verify_lockstep_bits_with_replacements_claim_point(
        &s1[0], &s1[1], &s1[2], &s2[0], &s2[1], &s2[2], &segment.layout, &segment.proof,
        &backend, &[], Some((&claim, gamma)),
    )
    .map_err(|error| RuntimeError::Proof(format!("split claim segment: {error}")))?;
    let spec = crate::claim_table::ClaimRelationSpec {
        schema_root: &schema_root,
        row_point: &row_point,
        alpha,
        gamma,
        target: data.target,
        commitment_bytes: &commitment_bytes,
        coeffs: &coeffs,
    };
    crate::claim_table::verify_claim_relation(&data.table, &spec)?;
    Ok(())
}

/// Verify the claimed segments of a split selected proof against the data-only
/// binding (no trace): `data.blocks` is `[chain, classes...]`.
#[allow(dead_code)]
pub fn verify_claimed_split_segments(
    mask: u8,
    width: usize,
    chain: &SplitSegmentProof,
    classes: &[SplitSegmentProof],
    shapes: &[(u8, usize, usize)],
    data: &SplitClaimBindingData,
) -> Result<(), RuntimeError> {
    if data.mask != mask || data.width != width {
        return Err(RuntimeError::Proof("split claim mask/width mismatch".into()));
    }
    if data.cycles != chain.cycles {
        return Err(RuntimeError::Proof("split claim cycle mismatch".into()));
    }
    if classes.len() != shapes.len() || data.blocks.len() != classes.len() + 1 {
        return Err(RuntimeError::Proof("split claim block count mismatch".into()));
    }
    verify_claimed_split_block(mask, width, 0, chain, &data.blocks[0])?;
    for (index, (segment, (class, base_cols, cycles))) in
        classes.iter().zip(shapes).enumerate()
    {
        if segment.base_cols != *base_cols || segment.cycles != *cycles {
            return Err(RuntimeError::Proof("split claim class shape mismatch".into()));
        }
        verify_claimed_split_block(mask, width, *class, segment, &data.blocks[index + 1])?;
    }
    Ok(())
}

/// Verify the standalone binding form (segments + data) without the trace.
#[allow(dead_code)]
pub fn verify_split_claim_binding(
    proof: &SplitClaimBindingProof,
    width: usize,
) -> Result<(), RuntimeError> {
    if proof.width != width {
        return Err(RuntimeError::Proof("split claim width mismatch".into()));
    }
    let data = proof.data();
    let chain = &proof.blocks[0].segment;
    let classes = proof.blocks[1..]
        .iter()
        .map(|block| block.segment.clone())
        .collect::<Vec<_>>();
    let shapes = proof.blocks[1..]
        .iter()
        .map(|block| (block.class, block.segment.base_cols, block.rows))
        .collect::<Vec<_>>();
    verify_claimed_split_segments(proof.mask, width, chain, &classes, &shapes, &data)
}

/// Verify the split's segments **and** bind their witnesses to `trace`.
///
/// `verify_split_segments` checks the proofs against the statement alone, which
/// leaves the segment contents free: the chain row is fixed by the PC
/// endpoints, but a class row could carry any component-satisfying values. When
/// the verifier has the trace (the `verify_unified_trace` path), it recomputes
/// each segment's claim from the trace-derived bits at the point the proof was
/// verified at and compares it with the claims the prover sent. This is the
/// trace-path replacement for the union path's folded claim binding, and it is
/// what the trace-free (v4) verifier cannot do yet.
#[allow(dead_code)]
pub fn verify_split_segments_against_trace(
    trace: &magnetar_spec::Trace,
    width: usize,
    split: &SplitSelectedClaims,
) -> Result<(), RuntimeError> {
    use magnetar_proof::virtual_spartan::split_segment_claims_bits;
    use magnetar_proof::BitPcs;

    // Claimed segments: verify the folded claims and the block tables, then bind
    // those tables to the trace (the statement-only verifier cannot do this; it
    // trusts the statement root instead).
    if let Some(data) = split.claim.as_deref() {
        verify_claimed_split_segments(
            split.mask,
            width,
            &split.chain,
            &split.classes,
            &split.shapes,
            data,
        )?;
        let table_columns = crate::claim_table::claim_table_columns_split(trace, width)?;
        let backend = crate::claim_table::claim_table_backend();
        for block in &data.blocks {
            let columns_len = if block.class == 0 {
                2 * width + 1
            } else {
                split_claim_class_columns(split.mask, block.class, width)?
                    .1
                    .len()
            };
            let index = table_columns
                .layout
                .blocks
                .iter()
                .position(|layout| layout.class == block.class)
                .ok_or_else(|| {
                    RuntimeError::Proof("split claim table block missing".into())
                })?;
            let table_bits =
                crate::claim_table::split_claim_block_table(&table_columns, index, block.rows)?;
            let commitment = backend
                .commit(&table_bits)
                .map_err(|error| RuntimeError::Proof(error.to_string()))?;
            if crate::claim_table::claim_table_root(&commitment)
                != crate::claim_table::claim_table_root(&block.table.commitment)
            {
                return Err(RuntimeError::Proof(
                    "split claim table does not match the trace".into(),
                ));
            }
            let slots =
                crate::claim_table::split_claim_block_slots(&table_columns, index, block.rows);
            let coeffs = split_claim_coeffs(slots, columns_len, block.alpha);
            let mut h = vec![F2_128::from(0u64); slots];
            for (slot, value) in h.iter_mut().enumerate() {
                let values = (0..block.rows)
                    .map(|row| {
                        F2_128::from(u64::from(table_bits.get(slot * block.rows + row)))
                    })
                    .collect::<Vec<_>>();
                *value = crate::claim_table::eval_mle_f2(&values, &block.row_point);
            }
            let target = coeffs
                .iter()
                .zip(&h)
                .fold(F2_128::from(0u64), |sum, (coeff, value)| {
                    sum + *coeff * *value
                });
            if target != block.target {
                return Err(RuntimeError::Proof(
                    "split claim target does not match the trace".into(),
                ));
            }
        }
        return Ok(());
    }

    let (chain_point, class_points) = verify_split_segments_with_points(
        split.mask,
        split.width,
        &split.chain,
        &split.classes,
        &split.shapes,
    )?;
    let rows = mixed_alu_branch_rows_from_trace_dynamic(trace, width)?;
    let final_pc = trace.final_state.pc;
    let chain_bits = chain_row_bits(&rows, final_pc, split.mask, split.cycles, width);
    let expected = split_segment_claims_bits(&split.chain.layout, &chain_bits, &chain_point)
        .map_err(|error| RuntimeError::Proof(format!("split: chain claim rebuild: {error}")))?;
    if expected != split.chain.proof.segments {
        return Err(RuntimeError::Proof(
            "split: chain witness does not match the trace".into(),
        ));
    }
    for ((segment, (class, _base_cols, _cycles)), point) in
        split.classes.iter().zip(&split.shapes).zip(&class_points)
    {
        let bits = fill_class_bits(trace, &rows, final_pc, split.mask, *class, split.cycles, width)?;
        let expected = split_segment_claims_bits(&segment.layout, &bits, point)
            .map_err(|error| RuntimeError::Proof(format!("split: class claim rebuild: {error}")))?;
        if expected != segment.proof.segments {
            return Err(RuntimeError::Proof(format!(
                "split: class {class} witness does not match the trace"
            )));
        }
    }
    Ok(())
}

/// The committed key columns for the position binding: one table holding the
/// chain's keys and one per class segment, each padded to a power of two.
///
/// These are the columns the §17 `logup_star` instance needs (the table's key
/// column and each reader's key column). They are one field column each, so the
/// tables are small: `C` cells for the chain and `cycles_c` for each class.
#[allow(dead_code)]
pub fn position_key_tables(keys: &PositionKeys) -> Vec<magnetar_pcs::P3MosaicTable> {
    let pad = |values: &[F2_128]| -> Vec<F2_128> {
        let len = values.len().next_power_of_two().max(2);
        let mut column = values.to_vec();
        column.resize(len, F2_128::from(0u64));
        column
    };
    let mut tables = vec![magnetar_pcs::P3MosaicTable {
        columns: vec![pad(&keys.chain)],
    }];
    for segment in &keys.classes {
        tables.push(magnetar_pcs::P3MosaicTable {
            columns: vec![pad(segment)],
        });
    }
    tables
}

/// Logup sums for the position binding (`BASE_COLS_REDESIGN.md` §17).
///
/// This is the **statement** the `logup_star` reduction proves: with a random
/// challenge `beta`, the reader side and the table side must satisfy
///
/// ```text
/// sum over class rows   1 / (key + beta)  ==  sum over cycles 1 / (key + beta)
/// ```
///
/// Equal entry counts make the reading a permutation. The function returns both
/// sums so a caller can compare them; the sound proof wraps these same columns in
/// `logup_star` (see §17.5 for the exact call sites to mirror).
#[allow(dead_code)]
pub struct PositionLogupSums {
    /// `log2(cycles)`.
    pub index_bits: usize,
    /// Sum over the chain's keys.
    pub table: F2_128,
    /// Sum over the class segments' keys.
    pub readers: F2_128,
    /// Number of entries on each side.
    pub entries: usize,
}

#[allow(dead_code)]
pub fn position_logup_sums(keys: &PositionKeys, beta: F2_128) -> Result<PositionLogupSums, RuntimeError> {
    use magnetar_constraint::Field as _;
    let invert = |value: F2_128| -> Result<F2_128, RuntimeError> {
        let denominator = value + beta;
        denominator
            .inv()
            .ok_or_else(|| RuntimeError::Proof("position binding: degenerate challenge".into()))
    };
    let mut table = F2_128::from(0u64);
    for key in &keys.chain {
        table = table + invert(*key)?;
    }
    let mut readers = F2_128::from(0u64);
    let mut entries = 0usize;
    for segment in &keys.classes {
        for key in segment {
            readers = readers + invert(*key)?;
            entries += 1;
        }
    }
    Ok(PositionLogupSums {
        index_bits: keys.index_bits,
        table,
        readers,
        entries,
    })
}

/// Statement-level binding of the split layout (step 3).
///
/// The verifier must not trust the segment shapes from the proof: the class
/// order, each class's `base_cols` and its cycle count all change the polynomial,
/// so they are hashed into a digest that the statement commits to. The verifier
/// derives the same digest from the ROM and compares.
#[allow(dead_code)]
pub(crate) fn class_split_digest(plan: &ClassSplitPlan, width: usize) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    hasher.update(b"magnetar-class-split-v1");
    hasher.update((width as u64).to_le_bytes());
    hasher.update((plan.union_base_cols as u64).to_le_bytes());
    hasher.update((plan.classes.len() as u64).to_le_bytes());
    for ((class, cols), cycles) in plan.classes.iter().zip(&plan.cycles) {
        hasher.update([*class]);
        hasher.update((*cols as u64).to_le_bytes());
        hasher.update((*cycles as u64).to_le_bytes());
    }
    hasher.finalize().into()
}

/// Column partition of the union row for the `base_cols` split (step 2).
///
/// The union row (one `segmented_dynamic_row`) lays its columns out as
/// `[class component vars, ..., shared tail]`, where the tail holds the PC-chain
/// adder, the selectors, the AND rows, the raw-next columns, the PC correction
/// and finally the `pc`/`next_pc` pairs. A split that gave every class its own
/// segment would break PC continuity (cycle `i` of class A and cycle `i+1` of
/// class B are adjacent in the trace but not in a per-class segment), so the
/// split keeps the **tail as one shared chain segment** covering every cycle and
/// splits only the per-class component columns.
#[allow(dead_code)]
pub struct ClassColumnLayout {
    /// `(class bit, start column, column count)` for each class in the mix.
    pub classes: Vec<(u8, usize, usize)>,
    /// Shared chain segment: `(start column, column count)`.
    pub tail: (usize, usize),
    /// Total union columns (`relation.num_vars`).
    pub total: usize,
}

/// Compute the column partition for a mix mask.
#[allow(dead_code)]
pub fn class_column_layout(
    mask: u8,
    width: usize,
) -> Result<ClassColumnLayout, RuntimeError> {
    let original = DynamicMixedRow::build(mask, width)?;
    let mut classes = Vec::new();
    let mut cursor = 0usize;
    let mut bit = 0u8;
    while bit < 8 {
        let class = 1u8 << bit;
        bit += 1;
        if mask & class == 0 {
            continue;
        }
        // Components are pushed in mask-bit order, so the next component is this
        // class's.
        let index = classes.len();
        let len = original
            .components
            .get(index)
            .map(|component| component.relation().num_vars)
            .ok_or_else(|| RuntimeError::Proof("class/component count mismatch".into()))?;
        classes.push((class, cursor, len));
        cursor += len;
    }
    if classes.len() != original.components.len() {
        return Err(RuntimeError::Proof(
            "class/component count mismatch".into(),
        ));
    }
    Ok(ClassColumnLayout {
        classes,
        tail: (cursor, original.relation.num_vars - cursor),
        total: original.relation.num_vars,
    })
}

/// The dedicated PC-chain row for the `base_cols` split (step 4b).
///
/// The union row's relation spans the class components as well as the chain
/// columns, so it cannot prove a chain-only segment. This row carries just
/// `{pc, next_pc, one}`: its in-row relation is empty and the lockstep prover's
/// chain extra rows enforce `next_pc(i) == pc(i+1)` plus the statement bounds, so
/// the segment is provable on its own.
#[allow(dead_code)]
pub struct PcChainRow {
    width: usize,
    pc: Vec<magnetar_constraint::VarId>,
    next_pc: Vec<magnetar_constraint::VarId>,
    one: magnetar_constraint::VarId,
    relation: magnetar_proof::dual_field::BitRelation,
}

impl PcChainRow {
    #[allow(dead_code)]
    pub fn new(width: usize) -> Self {
        let pc: Vec<magnetar_constraint::VarId> = (0..width).collect();
        let next_pc: Vec<magnetar_constraint::VarId> = (width..2 * width).collect();
        let one: magnetar_constraint::VarId = 2 * width;
        let relation = magnetar_proof::dual_field::BitRelation::new(2 * width + 1);
        Self {
            width,
            pc,
            next_pc,
            one,
            relation,
        }
    }

    /// Bits per cycle in the chain segment.
    #[allow(dead_code)]
    pub fn base_cols(&self) -> usize {
        2 * self.width + 1
    }
}

impl GatedRowLike for PcChainRow {
    fn relation(&self) -> &magnetar_proof::dual_field::BitRelation {
        &self.relation
    }
    fn packed_companion_system(&self) -> magnetar_constraint::ConstraintSystem {
        self.relation.to_system()
    }
    fn width(&self) -> usize {
        self.width
    }
    fn pc(&self) -> &[magnetar_constraint::VarId] {
        &self.pc
    }
    fn next_pc(&self) -> &[magnetar_constraint::VarId] {
        &self.next_pc
    }
    fn one(&self) -> magnetar_constraint::VarId {
        self.one
    }
}

/// A per-class segment's row: the union row's class component, exposed through
/// `GatedRowLike` so it can be proven with the existing lockstep machinery.
///
/// The component's relation uses the component's own local variables, and the
/// component's `pc`/`next_pc`/`one` come from its own interface. The segment is
/// proven **without** chain extra rows (`gated_shared_matrices_with_chain(..,
/// false)`), because its rows are a subsequence of the cycles: continuity is a
/// property of the chain segment, and the class rows are tied to it by the
/// multiset binding.
#[allow(dead_code)]
pub struct ProjectedClassRow {
    width: usize,
    relation: magnetar_proof::dual_field::BitRelation,
    pc: Vec<magnetar_constraint::VarId>,
    next_pc: Vec<magnetar_constraint::VarId>,
    one: magnetar_constraint::VarId,
}

impl ProjectedClassRow {
    /// Build the projection for `class` out of the union row for `mask`.
    #[allow(dead_code)]
    pub fn new(mask: u8, class: u8, width: usize) -> Result<Self, RuntimeError> {
        let original = DynamicMixedRow::build(mask, width)?;
        let index = (0..8u8)
            .filter(|bit| mask & (1 << bit) != 0)
            .position(|bit| 1 << bit == class)
            .ok_or_else(|| RuntimeError::Proof(format!("class {class} is not in the mix")))?;
        let component = original
            .components
            .get(index)
            .ok_or_else(|| RuntimeError::Proof("class/component count mismatch".into()))?;
        Ok(Self {
            width,
            relation: component.relation().clone(),
            pc: component.pc().to_vec(),
            next_pc: component.next_pc().to_vec(),
            one: component.one(),
        })
    }
}

impl GatedRowLike for ProjectedClassRow {
    fn relation(&self) -> &magnetar_proof::dual_field::BitRelation {
        &self.relation
    }
    fn packed_companion_system(&self) -> magnetar_constraint::ConstraintSystem {
        self.relation.to_system()
    }
    fn width(&self) -> usize {
        self.width
    }
    fn pc(&self) -> &[magnetar_constraint::VarId] {
        &self.pc
    }
    fn next_pc(&self) -> &[magnetar_constraint::VarId] {
        &self.next_pc
    }
    fn one(&self) -> magnetar_constraint::VarId {
        self.one
    }
}

/// The chain segment's witness: `pc(i) || next_pc(i) || 1` for every cycle.
#[allow(dead_code)]
pub(crate) fn chain_row_bits(
    rows: &[(u64, MixedAluBranchInput)],
    final_pc: u64,
    mask: u8,
    cycles: usize,
    width: usize,
) -> magnetar_proof::PackedBits {
    // The gated matrices pad the row to a power of two, so the witness must use
    // the padded stride.
    let base_cols = (2 * width + 1).next_power_of_two();
    let mut bits = magnetar_proof::PackedBits::zeroed(cycles * base_cols);
    for index in 0..cycles {
        let (pc, _) = fill_input(index, rows, final_pc, mask);
        let next_pc = fill_input(index + 1, rows, final_pc, mask).0;
        for bit in 0..width {
            if (pc >> bit) & 1 == 1 {
                bits.set(index * base_cols + bit, true);
            }
            if (next_pc >> bit) & 1 == 1 {
                bits.set(index * base_cols + width + bit, true);
            }
        }
        bits.set(index * base_cols + 2 * width, true);
    }
    bits
}

/// The shared chain segment's bit matrix: for every cycle, the union row's
/// **tail** columns (PC-chain adder, selectors, AND/raw-next, PC correction and
/// the `pc`/`next_pc` pairs).
///
/// This is the step-2 design's answer to PC continuity: the chain segment keeps
/// every cycle in order, and the per-class segments hold only the component
/// columns. Together they must reproduce the union matrix exactly, which is what
/// the step-3 gate checks.
#[allow(dead_code)]
pub(crate) fn chain_bits(
    trace: &magnetar_spec::Trace,
    rows: &[(u64, MixedAluBranchInput)],
    final_pc: u64,
    mask: u8,
    cycles: usize,
    width: usize,
) -> Result<magnetar_proof::PackedBits, RuntimeError> {
    let original = DynamicMixedRow::build(mask, width)?;
    let (row, mapping, _layout) = segmented_dynamic_row(mask, width, cycles)?;
    let base_cols = (row.relation.num_vars + 1).next_power_of_two().max(2);
    let layout = class_column_layout(mask, width)?;
    let tail_cols = layout.tail.1;
    let mut bits = magnetar_proof::PackedBits::zeroed(cycles * tail_cols);
    let mut scratch = WitnessScratch::new(original.relation.num_vars);
    let mut block = vec![false; base_cols];
    for index in 0..cycles {
        let (pc, input) = fill_input(index, rows, final_pc, mask);
        let correction = row_pc_correction(trace.rows.get(index), &input);
        original.witness_at_scratch(&mut scratch, pc, &input, correction)?;
        block.fill(false);
        for (from, to) in mapping.iter().enumerate() {
            if scratch.bits[from] {
                block[*to] = true;
            }
        }
        for column in 0..tail_cols {
            if block[layout.tail.0 + column] {
                bits.set(index * tail_cols + column, true);
            }
        }
    }
    Ok(bits)
}

#[allow(dead_code)]
pub(crate) fn fill_class_bits(
    trace: &magnetar_spec::Trace,
    rows: &[(u64, MixedAluBranchInput)],
    final_pc: u64,
    mask: u8,
    class: u8,
    span: usize,
    width: usize,
) -> Result<magnetar_proof::PackedBits, RuntimeError> {
    // `span` is the whole (padded) cycle window to scan; padded cycles use the
    // runtime's padding input, which has its own class.
    let cycles = (0..span)
        .filter(|index| {
            input_class(&fill_input(*index, rows, final_pc, mask).1) == class
        })
        .count();
    if cycles == 0 {
        return Err(RuntimeError::Proof(format!(
            "class {class} has no cycles in the mix"
        )));
    }
    // A class segment is the **projection** of the union row onto that class's
    // component: the union's column range `[start, start + len)` and the
    // component's own relation (whose variables are local to the component).
    // Building `DynamicMixedRow::build(class)` instead would re-introduce the
    // component's own PC chain and a different variable order, which is not the
    // same polynomial.
    let original = DynamicMixedRow::build(mask, width)?;
    let (row, mapping, _layout) = segmented_dynamic_row(mask, width, cycles.next_power_of_two().max(2))?;
    let base_cols = (row.relation.num_vars + 1).next_power_of_two().max(2);
    let layout = class_column_layout(mask, width)?;
    let (index, (_, start, class_cols)) = layout
        .classes
        .iter()
        .enumerate()
        .find(|(_, (bit, _, _))| *bit == class)
        .ok_or_else(|| RuntimeError::Proof(format!("class {class} is not in the mix")))?;
    let component = original
        .components
        .get(index)
        .ok_or_else(|| RuntimeError::Proof("class/component count mismatch".into()))?;
    let padded = cycles.next_power_of_two().max(2);
    // The lockstep layout requires the witness to be a power-of-two multiple of
    // the padded row stride, so each cycle pays `base_cols` columns.
    let stride = (class_cols + 1).next_power_of_two();
    let mut bits = magnetar_proof::PackedBits::zeroed(padded * stride);
    let mut scratch = WitnessScratch::new(original.relation.num_vars);
    let mut block = vec![false; base_cols];
    let mut slot = 0usize;
    for row_index in 0..span {
        let (pc, input) = fill_input(row_index, rows, final_pc, mask);
        if input_class(&input) != class {
            continue;
        }
        let correction = row_pc_correction(trace.rows.get(row_index), &input);
        original.witness_at_scratch(&mut scratch, pc, &input, correction)?;
        block.fill(false);
        for (from, to) in mapping.iter().enumerate() {
            if scratch.bits[from] {
                block[*to] = true;
            }
        }
        let slice = &block[*start..*start + *class_cols];
        // The projected component must accept the cycle: that is what makes the
        // class's segment provable on its own.
        if !component.relation().check(slice) {
            return Err(RuntimeError::Proof(format!(
                "class {class} component relation fail at cycle {row_index}"
            )));
        }
        for (column, value) in slice.iter().enumerate() {
            if *value {
                bits.set(slot * stride + column, true);
            }
        }
        slot += 1;
    }
    if slot != cycles {
        return Err(RuntimeError::Proof(format!(
            "class fill saw {slot} cycles, expected {cycles}"
        )));
    }
    Ok(bits)
}

fn dynamic_segment_setup(
    trace: &magnetar_spec::Trace,
    width: usize,
) -> Result<DynamicSegmentSetup, RuntimeError> {
    let setup_started = std::time::Instant::now();
    let rows = mixed_alu_branch_rows_from_trace_dynamic(trace, width)?;
    if std::env::var_os("MAGNETAR_PROFILE_SELECTED").is_some() { eprintln!("setup rows decode: {:?} {}", setup_started.elapsed(), crate::memory_gib()); }
    let final_pc = trace.final_state.pc;
    let mut mask = mixed_rows_component_mask(&rows);
    if rows.len() < rows.len().next_power_of_two().max(2) {
        mask |= MIXED_BRANCH;
    }
    if rows.last().map(|(pc, _)| *pc) == Some(final_pc) && mask & MIXED_JUMP == 0 {
        mask |= MIXED_BRANCH;
    }
    let cycles = rows.len().next_power_of_two().max(2);
    let initial_pc = rows[0].0;
    let original = DynamicMixedRow::build(mask, width)?;
    let (row, mapping, layout) = segmented_dynamic_row(mask, width, cycles)?;
    if std::env::var_os("MAGNETAR_PROFILE_SELECTED").is_some() { eprintln!("setup layout build: {:?} {}", setup_started.elapsed(), crate::memory_gib()); }
    if std::env::var_os("MAGNETAR_PROBE_GEOM").is_some() {
        eprintln!(
            "geom: vars={} constraints={} padded_rows={} base_cols={}",
            row.relation.num_vars,
            row.relation.rows.len(),
            row.relation.rows.len().next_power_of_two(),
            (row.relation.num_vars + 1).next_power_of_two().max(2),
        );
    }
    let base_cols = (row.relation.num_vars + 1).next_power_of_two().max(2);
    if layout.total_bits != cycles * base_cols {
        return Err(RuntimeError::Proof(format!(
            "dynamic segmented layout mismatch: layout={} cycles={} base_cols={}",
            layout.total_bits, cycles, base_cols
        )));
    }
    let mut bits = magnetar_proof::PackedBits::zeroed(cycles * base_cols);
    if std::env::var_os("MAGNETAR_PROFILE_SELECTED").is_some() { eprintln!("setup before witness fill: {}", crate::memory_gib()); }
    // Reuse one witness scratch and one block buffer: allocating ~16 KB per
    // cycle retained 0.7 GiB of allocator pages at RV64 `2^16` (the setup RSS
    // jumped 0.43 -> 1.16 GiB in this loop). Fill the word-aligned instance
    // blocks in parallel: each worker owns one contiguous run of cycles and
    // writes its own `base_cols`-bit slice, so no two workers share a word.
    let mut fill_error: Option<RuntimeError> = None;
    if base_cols % 64 == 0 {
        let per_instance = base_cols / 64;
        let workers = std::thread::available_parallelism()
            .map(|count| count.get())
            .unwrap_or(1)
            .clamp(1, cycles.max(1));
        if workers == 1 {
            fill_dynamic_instances(
                &mut bits.words_mut()[..],
                0,
                cycles,
                per_instance,
                &rows,
                final_pc,
                mask,
                trace,
                &original,
                &row,
                &mapping,
                base_cols,
            )?;
        } else {
            let chunk = cycles.div_ceil(workers);
            let mut rest: &mut [u64] = bits.words_mut();
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(workers);
                for worker in 0..workers {
                    let start = worker * chunk;
                    let end = (start + chunk).min(cycles);
                    if start >= end {
                        break;
                    }
                    let (head, tail) = rest.split_at_mut((end - start) * per_instance);
                    rest = tail;
                    let rows = &rows;
                    let mapping = &mapping[..];
                    let original = &original;
                    let row = &row;
                    handles.push(scope.spawn(move || {
                        fill_dynamic_instances(
                            head,
                            start,
                            end,
                            per_instance,
                            rows,
                            final_pc,
                            mask,
                            trace,
                            original,
                            row,
                            mapping,
                            base_cols,
                        )
                    }));
                }
                for handle in handles {
                    match handle.join() {
                        Ok(Ok(())) => {}
                        Ok(Err(error)) => {
                            if fill_error.is_none() {
                                fill_error = Some(error);
                            }
                        }
                        Err(_) => {
                            if fill_error.is_none() {
                                fill_error = Some(RuntimeError::Proof(
                                    "dynamic witness fill worker panicked".into(),
                                ));
                            }
                        }
                    }
                }
            });
        }
    } else {
        let mut scratch = WitnessScratch::new(original.relation.num_vars);
        let mut block = vec![false; base_cols];
        for index in 0..cycles {
            let (pc, input) = fill_input(index, &rows, final_pc, mask);
            let correction = row_pc_correction(trace.rows.get(index), &input);
            original.witness_at_scratch(&mut scratch, pc, &input, correction)?;
            block.fill(false);
            for (from, to) in mapping.iter().enumerate() {
                if scratch.bits[from] {
                    block[*to] = true;
                }
            }
            if !row.relation.check(&block) {
                return Err(RuntimeError::Proof(format!("dynamic row {index} relation fail")));
            }
            for (to, value) in block.iter().enumerate() {
                if *value {
                    bits.set(index * base_cols + to, true);
                }
            }
        }
    }
    if let Some(error) = fill_error {
        return Err(error);
    }
    if std::env::var_os("MAGNETAR_PROFILE_SELECTED").is_some() {
        eprintln!(
            "setup fill: {:?} {}",
            setup_started.elapsed(),
            crate::memory_gib()
        );
    }
    for instance in 0..cycles.saturating_sub(1) {
        for bit in 0..width {
            let from = bits.get(instance * base_cols + row.next_pc()[bit]);
            let to = bits.get((instance + 1) * base_cols + row.pc()[bit]);
            if from != to {
                return Err(RuntimeError::Proof(format!(
                    "dynamic row {instance} pc chain fail at bit {bit} from={from} to={to} pcvar={} nextvar={} base={base_cols}",
                    row.pc()[bit], row.next_pc()[bit]
                )));
            }
        }
    }
    for (instance, pc) in [(0usize, initial_pc), (cycles - 1, final_pc)] {
        for bit in 0..width {
            let observed = if instance == 0 {
                bits.get(instance * base_cols + row.pc()[bit])
            } else {
                bits.get(instance * base_cols + row.next_pc()[bit])
            };
            if observed != ((pc >> bit) & 1 == 1) {
                return Err(RuntimeError::Proof(format!(
                    "dynamic statement pc fail at bit {bit}"
                )));
            }
        }
    }
    if std::env::var_os("MAGNETAR_PROFILE_SELECTED").is_some() {
        eprintln!(
            "setup fill+check: {:?} {}",
            setup_started.elapsed(),
            crate::memory_gib()
        );
    }
    // The decoded rows are dead once the bit vector is filled (nothing after
    // setup reads them), so drop them before returning: that keeps them out of
    // the commit/opening transient window. Measured at `2^18`: rss_peak after
    // setup falls `1.82 -> 1.08 GiB`; the physical *footprint* is unchanged
    // because those pages were never dirty, so this is an RSS/VM improvement,
    // not a peak-footprint one (see TRACE_FREE_VERIFY_GAP.md §34.1).
    drop(rows);
    Ok(DynamicSegmentSetup {
        bits,
        layout,
        mask,
        cycles,
        row,
        initial_pc,
        final_pc,
    })
}

pub fn prove_dynamic_segmented_trace<B: magnetar_proof::BitPcs>(
    trace: &magnetar_spec::Trace,
    width: usize,
    backend: &B,
) -> Result<DynamicSegmentProof<B::Commitment, B::Opening>, RuntimeError> {
    let setup = dynamic_segment_setup(trace, width)?;
    if std::env::var_os("MAGNETAR_PROFILE_SELECTED").is_some() {
        eprintln!("selected after setup: {}", crate::memory_gib());
    }
    let (_, s1, s2) = gated_shared_matrices_lazy(
        &setup.row,
        setup.cycles,
        Some((setup.initial_pc, setup.final_pc)),
    )?;
    if std::env::var_os("MAGNETAR_PROFILE_SELECTED").is_some() {
        eprintln!("selected after matrices: {}", crate::memory_gib());
    }
    let commit_started = std::time::Instant::now();
    let commitment = backend
        .commit(&setup.bits)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    if std::env::var_os("MAGNETAR_PROFILE_SELECTED").is_some() {
        eprintln!(
            "selected witness commit: {:?} {}",
            commit_started.elapsed(),
            crate::memory_gib()
        );
    }
    // The padded field copy the commit needed has been dropped; the committed
    // batch itself stays live for the opening. No-op unless
    // MAGNETAR_RELEASE_TRANSIENTS=1.
    magnetar_proof::alloc_release::release("selected commit");
    let claim_started = std::time::Instant::now();
    let claim = dynamic_claim_for_trace(&setup, trace, &commitment, backend)?;
    if std::env::var_os("MAGNETAR_PROFILE_SELECTED").is_some() {
        eprintln!("selected claim target: {:?}", claim_started.elapsed());
    }
    if std::env::var_os("MAGNETAR_PROFILE_SELECTED").is_some() {
        eprintln!("selected before proof: {}", crate::memory_gib());
    }
    let proof = prove_dynamic_segment_proof(
        &setup,
        &s1,
        &s2,
        backend,
        None,
        Some((&claim, &commitment)),
    )?;
    if std::env::var_os("MAGNETAR_PROFILE_SELECTED").is_some() {
        eprintln!("selected after proof: {}", crate::memory_gib());
    }
    // The selected opening is done: its prepared data and the product level
    // arrays have been dropped.
    magnetar_proof::alloc_release::release("selected opening");
    Ok((proof, setup.layout, setup.mask, setup.cycles))
}

type SharedMatrices = [magnetar_proof::SharedBlockMatrix; 3];

/// Prove a dynamic segment setup with an explicit streaming level (`None`
/// selects the automatic memory-bounded level).
fn prove_dynamic_segment_proof<B: magnetar_proof::BitPcs>(
    setup: &DynamicSegmentSetup,
    s1: &SharedMatrices,
    s2: &SharedMatrices,
    backend: &B,
    level: Option<usize>,
    claim: Option<(&DynamicClaim, &B::Commitment)>,
) -> Result<LockstepProof<B::Commitment, B::Opening>, RuntimeError> {
    let proof = match (level, claim) {
        (Some(level), Some((claim, commitment))) => {
            magnetar_proof::prove_lockstep_bits_streaming_claim_with_level(
                &setup.bits,
                &s1[0],
                &s1[1],
                &s1[2],
                &s2[0],
                &s2[1],
                &s2[2],
                &setup.layout,
                backend,
                (&claim.claim, claim.gamma),
                commitment,
                level,
                level,
            )
        }
        (Some(level), None) => magnetar_proof::prove_lockstep_bits_streaming_with_level(
            &setup.bits,
            &s1[0],
            &s1[1],
            &s1[2],
            &s2[0],
            &s2[1],
            &s2[2],
            &setup.layout,
            backend,
            level,
            level,
        ),
        (None, Some((claim, commitment))) => magnetar_proof::prove_lockstep_bits_streaming_claim(
            &setup.bits,
            &s1[0],
            &s1[1],
            &s1[2],
            &s2[0],
            &s2[1],
            &s2[2],
            &setup.layout,
            backend,
            (&claim.claim, claim.gamma),
            commitment,
        ),
        (None, None) => magnetar_proof::prove_lockstep_bits_streaming(
            &setup.bits,
            &s1[0],
            &s1[1],
            &s1[2],
            &s2[0],
            &s2[1],
            &s2[2],
            &setup.layout,
            backend,
        ),
    }
    .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    Ok(proof.0)
}

/// Virtual-Spartan-style selected verifier: check the public CPU matrices/PCS
/// from the proof, reconstruct the expected witness MLE from the claim rows,
/// Bind every dynamic segment claim to the witness derived from the trace.
///
/// Each segment is evaluated on its own from the per-cycle row witnesses, and
/// only the columns that can be nonzero are visited. The previous aggregate
/// check materialized the whole `cycles * base_cols` bit witness and evaluated
/// its MLE in one pass (`2^29` bits at RV64 `2^16`), which dominated proof
/// verification; the per-segment form is also strictly stronger, because every
/// claim is checked individually instead of once after summing with `eq` weights.
fn bind_dynamic_segments<B: magnetar_proof::BitPcs + Sync>(
    trace: &magnetar_spec::Trace,
    claims: &SelectedCpuClaims<B::Commitment, B::Opening>,
    backend: &B,
    width: usize,
) -> Result<(), RuntimeError>
where
    B::Commitment: Sync,
    B::Opening: Sync,
{
    let profile = std::env::var_os("MAGNETAR_PROFILE_VERIFY").is_some();
    let started = std::time::Instant::now();
    let rows = mixed_alu_branch_rows_from_trace_dynamic(trace, width)?;
    let final_pc = trace.final_state.pc;
    let mut mask = mixed_rows_component_mask(&rows);
    if rows.len() < rows.len().next_power_of_two().max(2) {
        mask |= MIXED_BRANCH;
    }
    if rows.last().map(|(pc, _)| *pc) == Some(final_pc) && mask & MIXED_JUMP == 0 {
        mask |= MIXED_BRANCH;
    }
    let cycles = rows.len().next_power_of_two().max(2);
    let original = DynamicMixedRow::build(mask, width)?;
    let (row, mapping, layout) = segmented_dynamic_row(mask, width, cycles)?;
    let ry = verify_dynamic_segments_public_point(claims, backend)?;
    if ry.len() != layout.total_bits.trailing_zeros() as usize {
        return Err(RuntimeError::Proof("dynamic segment point length".into()));
    }
    if claims.proof.segments.len() != layout.segments.len() {
        return Err(RuntimeError::Proof("dynamic segment claim count".into()));
    }
    let block_cols = layout.total_bits / cycles;
    if block_cols == 0 || !block_cols.is_power_of_two() {
        return Err(RuntimeError::Proof("dynamic segment block shape".into()));
    }
    let log_block = block_cols.trailing_zeros() as usize;

    // Columns that can ever be set: the relation's variables plus the PC
    // columns. Everything else in a row is zero and contributes nothing.
    let mut support = Vec::new();
    for relation_row in &row.relation.rows {
        support.extend(relation_row.a.iter().copied());
        support.extend(relation_row.b.iter().copied());
        support.extend(relation_row.c.iter().copied());
    }
    support.extend(row.pc.iter().copied());
    support.extend(row.next_pc.iter().copied());
    support.push(row.one);
    support.sort_unstable();
    support.dedup();
    if let Some(last) = support.last() {
        if *last >= original.relation.num_vars || *last >= mapping.len() {
            return Err(RuntimeError::Proof("dynamic segment support shape".into()));
        }
    }
    let to_of: Vec<usize> = support.iter().map(|from| mapping[*from]).collect();

    let evaluate_segment = |segment_index: usize,
                            low: &[F2_128],
                            high: &[F2_128],
                            phase_shift: usize|
     -> Result<F2_128, RuntimeError> {
        let segment = &layout.segments[segment_index];
        if segment.offset % block_cols != 0 || segment.len % block_cols != 0 {
            return Err(RuntimeError::Proof("dynamic segment layout shape".into()));
        }
        let start = segment.offset / block_cols;
        let count = segment.len / block_cols;
        if count == 0 || start + count > cycles {
            return Err(RuntimeError::Proof("dynamic segment layout shape".into()));
        }
        let phase_mask = (1usize << phase_shift) - 1;
        let mut scratch = WitnessScratch::new(original.relation.num_vars);
        let mut value = F2_128::from(0u64);
        for within in 0..count {
            let index = start + within;
            let (pc, mut input) = if index < rows.len() {
                rows[index]
            } else {
                (final_pc, dynamic_padding_input(mask, final_pc))
            };
            if index + 1 == rows.len() && final_pc == pc && mask & MIXED_JUMP == 0 {
                input = MixedAluBranchInput::Fetch {
                    left: 0,
                    right: 0,
                    imm: 0,
                    kind: crate::branch_row::BranchKind::Beq,
                };
            }
            let correction = row_pc_correction(trace.rows.get(index), &input);
            original.witness_at_scratch(&mut scratch, pc, &input, correction)?;
            let source = &scratch.bits;
            let low_phase = (within & phase_mask) << log_block;
            let mut inner = F2_128::from(0u64);
            for (slot, from) in support.iter().enumerate() {
                if source[*from] {
                    inner = inner + low[low_phase | to_of[slot]];
                }
            }
            let weight = high[(index - start) >> phase_shift];
            value = value + weight * inner;
        }
        Ok(value)
    };

    // All segments of a dynamic layout share one size, so the two-level
    // equality tables and the cycle/column split are computed once.
    let size_bits = layout.segments[0].len.trailing_zeros() as usize;
    if size_bits < log_block || layout.segments.iter().any(|segment| segment.len != layout.segments[0].len) {
        return Err(RuntimeError::Proof("dynamic segment shape".into()));
    }
    let low_bits = size_bits.min(16);
    let phase_shift = low_bits - log_block;
    let low = eq_table(&ry[..low_bits]);
    let high = eq_table(&ry[low_bits..size_bits]);
    let workers = std::env::var("MAGNETAR_VERIFY_WORKERS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|count| count.get())
                .unwrap_or(1)
        })
        .max(1)
        .min(layout.segments.len().max(1));
    if workers > 1 {
        let segment_count = layout.segments.len();
        let names = &layout.segments;
        let chunk = segment_count.div_ceil(workers);
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            for first in (0..segment_count).step_by(chunk) {
                let last = (first + chunk).min(segment_count);
                let evaluate_segment = &evaluate_segment;
                let low = &low;
                let high = &high;
                handles.push(scope.spawn(move || {
                    for index in first..last {
                        let expected = evaluate_segment(index, low, high, phase_shift)?;
                        if claims.proof.segments[index].value != expected {
                            return Err(RuntimeError::Proof(format!(
                                "dynamic segment {} does not match claim witness",
                                names[index].name
                            )));
                        }
                    }
                    Ok::<(), RuntimeError>(())
                }));
            }
            for handle in handles {
                handle.join().expect("dynamic segment worker")?;
            }
            Ok::<(), RuntimeError>(())
        })
    } else {
        for index in 0..layout.segments.len() {
            let expected = evaluate_segment(index, &low, &high, phase_shift)?;
            if claims.proof.segments[index].value != expected {
                return Err(RuntimeError::Proof(format!(
                    "dynamic segment {} does not match claim witness",
                    layout.segments[index].name
                )));
            }
        }
        Ok::<(), RuntimeError>(())
    }?;
    if profile {
        eprintln!("dynamic segment binding: {:?}", started.elapsed());
    }
    Ok(())
}

fn eq_table(point: &[F2_128]) -> Vec<F2_128> {
    let mut values = vec![F2_128::from(1u64)];
    for challenge in point.iter().rev() {
        let one_plus = F2_128::from(1u64) + *challenge;
        let mut next = Vec::with_capacity(values.len() * 2);
        for value in &values {
            next.push(*value * one_plus);
            next.push(*value * *challenge);
        }
        values = next;
    }
    values
}

pub fn verify_dynamic_segments_against_rows<B: magnetar_proof::BitPcs + Sync>(
    trace: &magnetar_spec::Trace,
    claims: &SelectedCpuClaims<B::Commitment, B::Opening>,
    backend: &B,
    width: usize,
) -> Result<(), RuntimeError>
where
    B::Commitment: Sync,
    B::Opening: Sync,
{
    bind_dynamic_segments(trace, claims, backend, width)
}

/// Verify a dynamic selected proof from its serialized-mask/layout metadata,
/// without rebuilding a trace. Segment-to-claim routing is still performed by
/// the caller; this checks the public CPU matrices, layout and PCS opening.
pub fn verify_dynamic_segments_public<B: magnetar_proof::BitPcs + Sync>(
    claims: &SelectedCpuClaims<B::Commitment, B::Opening>,
    backend: &B,
) -> Result<(), RuntimeError>
where
    B::Commitment: Sync,
    B::Opening: Sync,
{
    verify_dynamic_segments_public_point(claims, backend).map(|_| ())
}

pub fn verify_dynamic_segments_public_point<B: magnetar_proof::BitPcs + Sync>(
    claims: &SelectedCpuClaims<B::Commitment, B::Opening>,
    backend: &B,
) -> Result<Vec<F2_128>, RuntimeError>
where
    B::Commitment: Sync,
    B::Opening: Sync,
{
    // The proof's inner sum-check carries the folded claim; reconstruct its
    // coefficient from the commitment and use the target stated in the proof.
    // The target itself is authenticated by the claim layer (see
    // `verify_dynamic_claim_binding`).
    let context = match &claims.claim_binding {
        Some(binding) => {
            let matrix_cycles = if claims.matrix_cycles == 0 {
                claims.cycles
            } else {
                claims.matrix_cycles
            };
            let schema = dynamic_claim_schema(claims.mask, claims.width, matrix_cycles)?;
            if schema.root != binding.columns_root {
                return Err(RuntimeError::Proof(
                    "dynamic claim column set mismatch".into(),
                ));
            }
            let (row_point, alpha, gamma) = dynamic_claim_challenges(
                &backend.commitment_bytes(&claims.proof.commitment),
                &schema.root,
                matrix_cycles.trailing_zeros() as usize,
            );
            Some((
                dynamic_claim_structure(&schema, &row_point, alpha, binding.target),
                gamma,
            ))
        }
        None => None,
    };
    verify_dynamic_segments_public_claim_point(
        claims,
        context.as_ref().map(|(claim, gamma)| (claim, *gamma)),
        backend,
    )
}

/// Claim-aware form of [`verify_dynamic_segments_public_point`]: the caller
/// supplies the folded claim and its batching coefficient.
/// M6: the selected verifier's segment row/layout, built ahead of the lockstep
/// check.
///
/// The construction is independent of the claim table and of the transcript, so
/// the v4 verifier builds it on a worker thread while the access / claim-table /
/// Shout / core checks run. The matrix construction is deferred to
/// [`verify_prepared_dynamic_segments`], where it overlaps the PCS opening
/// check. Plain data, so it moves between the worker and the verifier thread.
pub(crate) struct PreparedDynamicSegments {
    row: SegmentedDynamicRow,
    matrix_cycles: usize,
    rows: usize,
    cols: usize,
    layout: magnetar_constraint::WitnessLayout,
}

/// Shape of the shared block matrices `gated_shared_matrices_lazy` builds, without
/// materializing them: `SPARSE_ROWS` are the padded constraint rows per
/// instance and `extra` matches its extra-row count for a statement-bounded
/// matrix. Used by the M6 prepared path to run the challenge phase before the
/// matrices exist.
fn gated_lazy_matrix_shape<R: GatedRowLike>(row: &R, cycles: usize) -> (usize, usize) {
    let system = row.relation().to_system();
    let base_rows = system.constraints.len().next_power_of_two().max(1);
    let base_cols = (system.num_vars + 1).next_power_of_two().max(1);
    let extra = cycles.saturating_sub(1) * row.width() + 2 * row.width();
    ((base_rows * cycles + extra).next_power_of_two(), base_cols * cycles)
}

/// Build the selected segment row/layout (M6 prepare phase).
pub(crate) fn prepare_dynamic_segments<C: Clone + std::fmt::Debug, O: Clone + std::fmt::Debug>(
    claims: &SelectedCpuClaims<C, O>,
) -> Result<PreparedDynamicSegments, RuntimeError> {
    if claims.op != SelectedOp::Dynamic {
        return Err(RuntimeError::Proof(
            "public dynamic verifier requires a dynamic claim bundle".into(),
        ));
    }
    let matrix_cycles = if claims.matrix_cycles == 0 {
        claims.cycles
    } else {
        claims.matrix_cycles
    };
    let stage = crate::verify_profile::Stage::new("selected segments row");
    let (row, _mapping, layout) = segmented_dynamic_row(claims.mask, claims.width, matrix_cycles)?;
    stage.finish();
    let stage = crate::verify_profile::Stage::new("selected segments shape");
    let (rows, cols) = gated_lazy_matrix_shape(&row, matrix_cycles);
    stage.finish();
    Ok(PreparedDynamicSegments {
        row,
        matrix_cycles,
        rows,
        cols,
        layout,
    })
}

/// Run the lockstep verifier on prebuilt segment data (M6 verify phase).
///
/// The challenge phase runs first (it only needs the matrix shape); then the
/// PCS opening check runs on a worker thread while the segment matrices are
/// built and their six MLE evaluations run here. Results are checked in the
/// straight-line order (inner checks, then the PCS rejection).
pub(crate) fn verify_prepared_dynamic_segments<B: magnetar_proof::BitPcs + Sync>(
    claims: &SelectedCpuClaims<B::Commitment, B::Opening>,
    prepared: &PreparedDynamicSegments,
    claim: Option<(&magnetar_proof::stream::LinearClaim, F2_128)>,
    backend: &B,
) -> Result<Vec<F2_128>, RuntimeError>
where
    B::Commitment: Sync,
    B::Opening: Sync,
{
    let stage = crate::verify_profile::Stage::new("selected lockstep challenges");
    let challenges = magnetar_proof::lockstep_bits_challenges(
        prepared.rows,
        prepared.cols,
        &prepared.layout,
        &claims.proof,
        backend,
        &[],
        claim,
    )
    .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    stage.finish();
    let stage = crate::verify_profile::Stage::new("selected lockstep bits");
    let (evaluations, pcs_ok) = std::thread::scope(|scope| -> Result<_, RuntimeError> {
        let pcs = scope.spawn(|| {
            magnetar_proof::lockstep_bits_pcs(&claims.proof, backend, &challenges)
        });
        let stage = crate::verify_profile::Stage::new("selected segment matrices");
        let (_, s1, s2) = gated_shared_matrices_lazy(
            &prepared.row,
            prepared.matrix_cycles,
            Some((claims.initial_pc, claims.final_pc)),
        )?;
        stage.finish();
        let evaluations = magnetar_proof::lockstep_bits_evaluations(
            &s1[0],
            &s1[1],
            &s1[2],
            &s2[0],
            &s2[1],
            &s2[2],
            &challenges,
        )
        .map_err(|error| RuntimeError::Proof(error.to_string()))?;
        let pcs_ok = pcs
            .join()
            .map_err(|_| RuntimeError::Proof("selected PCS worker panicked".into()))?
            .map_err(|error| RuntimeError::Proof(error.to_string()))?;
        Ok((evaluations, pcs_ok))
    })?;
    magnetar_proof::lockstep_bits_finalize(&challenges, evaluations, claim, None)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    if !pcs_ok {
        return Err(RuntimeError::Proof(
            "lockstep PCS opening rejected".into(),
        ));
    }
    stage.finish();
    Ok(challenges.row_point().to_vec())
}

/// Claim-binding checks plus the lockstep verifier, on prebuilt matrices.
pub(crate) fn verify_prepared_dynamic_claim_binding<B: magnetar_proof::BitPcs + Sync>(
    selected: &SelectedCpuClaims<B::Commitment, B::Opening>,
    claim: &DynamicClaim,
    backend: &B,
    prepared: &PreparedDynamicSegments,
) -> Result<(), RuntimeError>
where
    B::Commitment: Sync,
    B::Opening: Sync,
{
    let binding = selected
        .claim_binding
        .as_ref()
        .ok_or_else(|| RuntimeError::Proof("dynamic proof carries no claim binding".into()))?;
    if claim.columns_root != binding.columns_root {
        return Err(RuntimeError::Proof(
            "dynamic claim column set mismatch".into(),
        ));
    }
    if claim.claim.target != binding.target {
        return Err(RuntimeError::Proof("dynamic claim target mismatch".into()));
    }
    verify_prepared_dynamic_segments(
        selected,
        prepared,
        Some((&claim.claim, claim.gamma)),
        backend,
    )
    .map(|_| ())
}

pub fn verify_dynamic_segments_public_claim_point<B: magnetar_proof::BitPcs + Sync>(
    claims: &SelectedCpuClaims<B::Commitment, B::Opening>,
    claim: Option<(&magnetar_proof::stream::LinearClaim, F2_128)>,
    backend: &B,
) -> Result<Vec<F2_128>, RuntimeError>
where
    B::Commitment: Sync,
    B::Opening: Sync,
{
    let prepared = prepare_dynamic_segments(claims)?;
    verify_prepared_dynamic_segments(claims, &prepared, claim, backend)
}

fn eq_bits(point: &[F2_128], bits: &[F2_128]) -> F2_128 {
    point
        .iter()
        .zip(bits)
        .fold(F2_128::from(1u64), |value, (r, bit)| {
            value * (F2_128::from(1u64) + *r + *bit)
        })
}

/// Route the `pc{cycle}` segment claims back to authenticated claim rows.
/// This binds the proof's PC/next-PC virtual segments to ClaimProof rows.
pub fn verify_dynamic_pc_segments<B: magnetar_proof::BitPcs + Sync>(
    claims: &SelectedCpuClaims<B::Commitment, B::Opening>,
    rows: &[crate::trace_claims::TraceClaim],
    backend: &B,
) -> Result<(), RuntimeError>
where
    B::Commitment: Sync,
    B::Opening: Sync,
{
    let matrix_cycles = if claims.matrix_cycles == 0 {
        claims.cycles
    } else {
        claims.matrix_cycles
    };
    let (_, _, layout) = segmented_dynamic_row(claims.mask, claims.width, matrix_cycles)?;
    let ry = verify_dynamic_segments_public_point(claims, backend)?;
    if claims.proof.segments.len() != layout.segments.len() {
        return Err(RuntimeError::Proof("dynamic segment count mismatch".into()));
    }
    for (segment, value) in layout.segments.iter().zip(&claims.proof.segments) {
        let Some(cycle) = segment
            .name
            .strip_prefix("pc")
            .and_then(|rest| rest.parse::<usize>().ok())
        else {
            continue;
        };
        if cycle >= rows.len() {
            continue;
        }
        let size_bits = segment.len.trailing_zeros() as usize;
        if size_bits == 0 || size_bits > ry.len() {
            return Err(RuntimeError::Proof("invalid pc segment size".into()));
        }
        let row = &rows[cycle];
        let mut bits = Vec::with_capacity(1usize << size_bits);
        for bit in 0..claims.width {
            bits.push(F2_128::from((row.pc >> bit) & 1));
        }
        for bit in 0..claims.width {
            bits.push(F2_128::from((row.next_pc >> bit) & 1));
        }
        bits.resize(1usize << size_bits, F2_128::from(0u64));
        let expected = bits
            .iter()
            .enumerate()
            .fold(F2_128::from(0u64), |sum, (index, bit)| {
                let index_bits = (0..size_bits)
                    .map(|bit| F2_128::from(((index >> bit) & 1) as u64))
                    .collect::<Vec<_>>();
                sum + *bit * eq_bits(&ry[..size_bits], &index_bits)
            });
        if value.value != expected {
            return Err(RuntimeError::Proof(
                "dynamic pc segment does not match claim rows".into(),
            ));
        }
    }
    Ok(())
}

/// Bind every dynamic segment claim to a trace-derived witness source using the
/// public verifier's `ry` point. This is the segment-claim router; the caller
/// should pass a trace rebuilt from the authenticated ClaimProof.
pub fn verify_dynamic_segments_against_trace<B: magnetar_proof::BitPcs + Sync>(
    claims: &SelectedCpuClaims<B::Commitment, B::Opening>,
    trace: &magnetar_spec::Trace,
    backend: &B,
) -> Result<(), RuntimeError>
where
    B::Commitment: Sync,
    B::Opening: Sync,
{
    bind_dynamic_segments(trace, claims, backend, claims.width)
}

/// Proof-only dynamic claim verification: authenticate the ClaimProof rows,
/// rebuild the synthetic trace from them, and run the public segment router.
pub fn verify_dynamic_claim_bundle<B: magnetar_proof::BitPcs + Sync>(
    statement: &crate::Statement,
    claim_proof: &crate::trace_claims::ClaimProof,
    claims: &SelectedCpuClaims<B::Commitment, B::Opening>,
    backend: &B,
) -> Result<(), RuntimeError>
where
    B::Commitment: Sync,
    B::Opening: Sync,
{
    // Native proofs bind the committed claim table in a composed root; legacy
    // proofs (and the claim-native fast path without the table) carry the row
    // root directly. Same rule as `verify_unified_trace`.
    let expected_root = match claim_proof.table.as_ref() {
        Some(table) => crate::claim_table::claim_binding_root_from_parts(
            claim_proof.root,
            &table.root,
        ),
        None => claim_proof.root,
    };
    if expected_root != statement.trace_claim_root {
        return Err(RuntimeError::Proof(
            "claim proof root does not match the statement".into(),
        ));
    }
    let rows = claim_proof
        .verify()
        .ok_or_else(|| RuntimeError::Proof("claim proof opening mismatch".into()))?;
    if rows.len() as u64 != statement.trace_len {
        return Err(RuntimeError::Proof("claim count mismatch".into()));
    }
    let synthetic = crate::trace_claims::claims_to_trace(statement, &rows)?;
    if statement.initial_state != synthetic.initial_state
        || statement.final_state != synthetic.final_state
        || statement.rom != synthetic.rom
        || statement.initial_ram != synthetic.initial_ram
    {
        return Err(RuntimeError::Proof(
            "claim-derived trace does not match the statement".into(),
        ));
    }
    verify_selected_claim_consistency(claims, &rows)?;
    verify_dynamic_segments_against_trace(claims, &synthetic, backend)
}

pub fn selected_layout_from_claims<C: Clone + std::fmt::Debug, O: Clone + std::fmt::Debug>(
    claims: &SelectedCpuClaims<C, O>,
) -> Result<magnetar_constraint::WitnessLayout, RuntimeError> {
    let matrix_cycles = if claims.matrix_cycles == 0 {
        claims.cycles
    } else {
        claims.matrix_cycles
    };
    let (_, _, layout) = segmented_dynamic_row(claims.mask, claims.width, matrix_cycles)?;
    Ok(layout)
}

pub fn verify_dynamic_segmented_trace<B: magnetar_proof::BitPcs + Sync>(
    trace: &magnetar_spec::Trace,
    proof: &LockstepProof<B::Commitment, B::Opening>,
    _layout: &magnetar_constraint::WitnessLayout,
    width: usize,
    backend: &B,
) -> Result<(), RuntimeError>
where
    B::Commitment: Sync,
    B::Opening: Sync,
{
    use magnetar_proof::verify_lockstep_bits_with_witness_claim;

    let rows = mixed_alu_branch_rows_from_trace_dynamic(trace, width)?;
    let final_pc = trace.final_state.pc;
    let mut mask = mixed_rows_component_mask(&rows);
    if rows.len() < rows.len().next_power_of_two().max(2) {
        mask |= MIXED_BRANCH;
    }
    if rows.last().map(|(pc, _)| *pc) == Some(final_pc) && mask & MIXED_JUMP == 0 {
        mask |= MIXED_BRANCH;
    }
    let cycles = rows.len().next_power_of_two().max(2);
    let initial_pc = rows[0].0;
    let original = DynamicMixedRow::build(mask, width)?;
    let (row, mapping, expected_layout) = segmented_dynamic_row(mask, width, cycles)?;
    let (base_cols, s1, s2) = gated_shared_matrices(&row, cycles, Some((initial_pc, final_pc)))?;
    let profile = std::env::var_os("MAGNETAR_PROFILE_VERIFY").is_some();
    let bits_started = std::time::Instant::now();
    let mut bits = Vec::with_capacity(cycles * base_cols);
    for index in 0..cycles {
        let (pc, mut input) = if index < rows.len() {
            rows[index]
        } else {
            (
                final_pc,
                MixedAluBranchInput::Fetch {
                    left: 0,
                    right: 0,
                    imm: 0,
                    kind: crate::branch_row::BranchKind::Beq,
                },
            )
        };
        if index + 1 == rows.len() && final_pc == pc && mask & MIXED_JUMP == 0 {
            input = MixedAluBranchInput::Fetch {
                left: 0,
                right: 0,
                imm: 0,
                kind: crate::branch_row::BranchKind::Beq,
            };
        }
        let correction = row_pc_correction(trace.rows.get(index), &input);
        let source = original.witness_at(pc, &input, correction)?;
        let mut block = vec![false; base_cols];
        for (from, to) in mapping.iter().enumerate() {
            if source[from] {
                block[*to] = true;
            }
        }
        bits.extend(block);
    }
    if profile {
        eprintln!("selected verify bits: {:?}", bits_started.elapsed());
    }
    let claim_started = std::time::Instant::now();
    let claim_rows = trace
        .rows
        .iter()
        .map(crate::trace_claims::TraceClaim::from_row)
        .collect::<Vec<_>>();
    let claim = dynamic_claim_for_rows(
        mask,
        width,
        cycles,
        &claim_rows,
        &backend.commitment_bytes(&proof.commitment),
    )?;
    if profile {
        eprintln!("selected verify claim: {:?}", claim_started.elapsed());
    }
    let started = std::time::Instant::now();
    verify_lockstep_bits_with_witness_claim(
        &s1[0],
        &s1[1],
        &s1[2],
        &s2[0],
        &s2[1],
        &s2[2],
        &expected_layout,
        proof,
        backend,
        &magnetar_proof::PackedBits::from_bools(&bits),
        Some((&claim.claim, claim.gamma)),
    )
    .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    if profile {
        eprintln!("selected verify lockstep: {:?}", started.elapsed());
    }
    Ok(())
}

pub fn prove_gated_dual_batch_bits<B: magnetar_proof::BitPcs>(
    width: usize,
    rows: &[(u64, GatedCpuRowInput)],
    backend: &B,
) -> Result<LockstepBatch<B>, RuntimeError> {
    use magnetar_proof::prove_lockstep_bits;

    if rows.is_empty() || !rows.len().is_power_of_two() {
        return Err(RuntimeError::Proof(
            "gated dual batch must be a nonzero power of two".into(),
        ));
    }
    let row = GatedCpuRow::new(width);
    let (base_cols, s1, s2) = gated_shared_matrices(&row, rows.len(), None)?;
    let bits = gated_batch_bits(&row, base_cols, rows);
    let layout = segment_layout(bits.len())?;
    let proof = prove_lockstep_bits(
        &bits, &s1[0], &s1[1], &s1[2], &s2[0], &s2[1], &s2[2], &layout, backend,
    )
    .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    Ok((proof, layout))
}

pub fn verify_gated_dual_batch_bits<B: magnetar_proof::BitPcs>(
    width: usize,
    rows: &[(u64, GatedCpuRowInput)],
    proof: &LockstepProof<B::Commitment, B::Opening>,
    layout: &WitnessLayout,
    backend: &B,
) -> Result<(), RuntimeError> {
    use magnetar_proof::verify_lockstep_bits;

    let row = GatedCpuRow::new(width);
    let (base_cols, s1, s2) = gated_shared_matrices(&row, rows.len(), None)?;
    let bits = gated_batch_bits(&row, base_cols, rows);
    let expected = backend
        .commit(&magnetar_proof::PackedBits::from_bools(&bits))
        .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    if backend.commitment_bytes(&expected) != backend.commitment_bytes(&proof.commitment) {
        return Err(RuntimeError::Proof(
            "gated batch witness does not match the proof commitment".into(),
        ));
    }
    verify_lockstep_bits(
        &s1[0], &s1[1], &s1[2], &s2[0], &s2[1], &s2[2], layout, proof, backend,
    )
    .map_err(|error| RuntimeError::Proof(error.to_string()))
}

#[allow(clippy::type_complexity)]
pub fn prove_gated_dual_batch_bits_with_pc<B: magnetar_proof::BitPcs>(
    width: usize,
    rows: &[(u64, GatedCpuRowInput)],
    backend: &B,
    initial_pc: u64,
    final_pc: u64,
) -> Result<LockstepBatch<B>, RuntimeError> {
    use magnetar_proof::prove_lockstep_bits;

    if rows.is_empty() || !rows.len().is_power_of_two() {
        return Err(RuntimeError::Proof(
            "gated dual batch must be a nonzero power of two".into(),
        ));
    }
    let row = GatedCpuRow::new(width);
    let (base_cols, s1, s2) =
        gated_shared_matrices(&row, rows.len(), Some((initial_pc, final_pc)))?;
    let bits = gated_batch_bits(&row, base_cols, rows);
    let layout = segment_layout(bits.len())?;
    let proof = prove_lockstep_bits(
        &bits, &s1[0], &s1[1], &s1[2], &s2[0], &s2[1], &s2[2], &layout, backend,
    )
    .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    Ok((proof, layout))
}

pub fn verify_gated_dual_batch_bits_with_pc<B: magnetar_proof::BitPcs>(
    width: usize,
    rows: &[(u64, GatedCpuRowInput)],
    proof: &LockstepProof<B::Commitment, B::Opening>,
    layout: &WitnessLayout,
    backend: &B,
    initial_pc: u64,
    final_pc: u64,
) -> Result<(), RuntimeError> {
    use magnetar_proof::verify_lockstep_bits;

    let row = GatedCpuRow::new(width);
    let (base_cols, s1, s2) =
        gated_shared_matrices(&row, rows.len(), Some((initial_pc, final_pc)))?;
    let bits = gated_batch_bits(&row, base_cols, rows);
    let expected = backend
        .commit(&magnetar_proof::PackedBits::from_bools(&bits))
        .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    if backend.commitment_bytes(&expected) != backend.commitment_bytes(&proof.commitment) {
        return Err(RuntimeError::Proof(
            "gated batch witness does not match the proof commitment".into(),
        ));
    }
    verify_lockstep_bits(
        &s1[0], &s1[1], &s1[2], &s2[0], &s2[1], &s2[2], layout, proof, backend,
    )
    .map_err(|error| RuntimeError::Proof(error.to_string()))
}

#[cfg(test)]
mod shared_claim_tests {
    use super::*;
    use magnetar_pcs::{P3BinaryPcs, P3MosaicTable, P3SharedPcs};
    use magnetar_proof::spartan::{
        prove_lockstep_claims_bits, verify_lockstep_claims_with_matrices,
    };
    use magnetar_proof::DirectBitPcs;

    #[test]
    fn gated_claims_use_shared_commitment() {
        let rows = [
            (
                0x1000,
                GatedCpuRowInput::Alu {
                    left: 5,
                    right: 3,
                    op: crate::simd_f2::GatedAluOp::Add,
                },
            ),
            (
                0x1004,
                GatedCpuRowInput::Alu {
                    left: 7,
                    right: 2,
                    op: crate::simd_f2::GatedAluOp::Xor,
                },
            ),
        ];
        let (z, a0, a1, layout) = gated_claim_inputs(8, &rows).unwrap();
        let commitment = P3BinaryPcs::new(100)
            .commit_mosaic(&[P3MosaicTable {
                columns: vec![z.clone()],
            }])
            .unwrap();
        let backend = DirectBitPcs::new(P3SharedPcs::new(100, Vec::new(), Vec::new(), Vec::new()));
        let (claims, _ry) = prove_lockstep_claims_bits(
            &z,
            &a0[0],
            &a0[1],
            &a0[2],
            &a1[0],
            &a1[1],
            &a1[2],
            &layout,
            &backend,
            commitment.clone(),
        )
        .unwrap();
        assert_eq!(claims.commitment, commitment);
        assert!(!claims.segments.is_empty());
        let verifier = P3SharedPcs::new(100, Vec::new(), Vec::new(), Vec::new());
        let (_ry, segments, value) = verify_lockstep_claims_with_matrices(
            &a0[0], &a0[1], &a0[2], &a1[0], &a1[1], &a1[2], &layout, &claims, &verifier,
        )
        .unwrap();
        assert!(!segments.is_empty());
        let _ = value;
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    /// Position-binding gate: the class segments' `(index, class)` keys are a
    /// permutation of the chain's, and any single relabelling breaks it. This is
    /// the witness-level statement that the §17 logup reduction proves.
    #[test]
    fn position_keys_are_a_permutation_of_the_chain() {
        use magnetar_executor::execute;
        use magnetar_spec::{Instruction, MachineConfig, Op, ProgramImage};

        let config = MachineConfig {
            entry: 0x1000,
            rom_base: 0x1000,
            ram_base: 0x1000_0000,
            ram_size: 0x40,
            stack_top: 0x1000_0040,
            max_cycles: 64,
        };
        let addi = |rd: u8, rs1: u8, imm: i64| Instruction {
            op: Op::Addi,
            rd,
            rs1,
            rs2: 0,
            imm,
            shamt: 0,
        };
        let program = ProgramImage::new(
            0x1000,
            vec![
                addi(1, 0, 5).encode(),
                addi(2, 1, 7).encode(),
                addi(3, 2, 9).encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        );
        let trace = execute(&program, config).expect("trace");
        let width = 64;
        let keys = position_keys(&trace, width).expect("keys");
        assert!(keys.index_bits >= 1);
        assert_eq!(keys.chain.len(), 1usize << keys.index_bits);
        assert!(
            position_keys_cover_all_cycles(&keys),
            "class keys must be a permutation of the chain keys"
        );

        // Relabelling one class row's index must break the permutation.
        let mut tampered = keys.clone_for_test();
        assert!(!tampered.classes.is_empty() && !tampered.classes[0].is_empty());
        let first = tampered.classes[0][0];
        let mask = (1u128 << keys.index_bits) - 1;
        let bumped = (first.value() & mask).wrapping_add(1) & mask;
        tampered.classes[0][0] = F2_128::from(
            bumped | (first.value() & !mask),
        );
        assert!(
            !position_keys_cover_all_cycles(&tampered),
            "a relabelled index must break the multiset equality"
        );
    }

    /// Position-binding statement gate: the logup sums of the chain keys and the
    /// class keys agree at a random challenge, and any relabelling breaks them.
    #[test]
    fn position_logup_sums_agree() {
        use magnetar_executor::execute;
        use magnetar_spec::{Instruction, MachineConfig, Op, ProgramImage};

        let config = MachineConfig {
            entry: 0x1000,
            rom_base: 0x1000,
            ram_base: 0x1000_0000,
            ram_size: 0x40,
            stack_top: 0x1000_0040,
            max_cycles: 64,
        };
        let addi = |rd: u8, rs1: u8, imm: i64| Instruction {
            op: Op::Addi,
            rd,
            rs1,
            rs2: 0,
            imm,
            shamt: 0,
        };
        let program = ProgramImage::new(
            0x1000,
            vec![
                addi(1, 0, 5).encode(),
                addi(2, 1, 7).encode(),
                addi(3, 2, 9).encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        );
        let trace = execute(&program, config).expect("trace");
        let width = 64;
        let keys = position_keys(&trace, width).expect("keys");
        let beta = F2_128::from(0x9e37_79b9_7f4a_7c15u64);
        let sums = position_logup_sums(&keys, beta).expect("sums");
        assert_eq!(sums.entries, keys.chain.len());
        assert_eq!(
            sums.table, sums.readers,
            "chain and class logup sums must agree"
        );

        // A relabelled index changes the reader sum.
        let mut tampered = keys.clone_for_test();
        let masked = (1u128 << keys.index_bits) - 1;
        let first = tampered.classes[0][0];
        let bumped = (first.value() & masked).wrapping_add(1) & masked;
        tampered.classes[0][0] = F2_128::from(bumped | (first.value() & !masked));
        let bad = position_logup_sums(&tampered, beta).expect("sums");
        assert_ne!(bad.readers, sums.readers, "relabelling must change the sum");
    }

    /// The position-binding key columns are emit-able as mosaic tables whose
    /// padded sizes match the segment strides.
    #[test]
    fn position_key_tables_are_power_of_two_tables() {
        use magnetar_executor::execute;
        use magnetar_spec::{Instruction, MachineConfig, Op, ProgramImage};

        let config = MachineConfig {
            entry: 0x1000,
            rom_base: 0x1000,
            ram_base: 0x1000_0000,
            ram_size: 0x40,
            stack_top: 0x1000_0040,
            max_cycles: 64,
        };
        let addi = |rd: u8, rs1: u8, imm: i64| Instruction {
            op: Op::Addi,
            rd,
            rs1,
            rs2: 0,
            imm,
            shamt: 0,
        };
        let program = ProgramImage::new(
            0x1000,
            vec![
                addi(1, 0, 5).encode(),
                addi(2, 1, 7).encode(),
                addi(3, 2, 9).encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        );
        let trace = execute(&program, config).expect("trace");
        let width = 64;
        let keys = position_keys(&trace, width).expect("keys");
        let tables = position_key_tables(&keys);
        assert_eq!(tables.len(), 1 + keys.classes.len());
        for table in &tables {
            let column = &table.columns[0];
            assert!(column.len().is_power_of_two());
            assert!(column.len() >= 2);
        }
        // The chain table's live prefix must be exactly the chain keys.
        let chain_table = &tables[0].columns[0];
        for (index, key) in keys.chain.iter().enumerate() {
            assert_eq!(chain_table[index], *key);
        }
        // Each class table's live prefix must be that class's keys.
        for (segment, table) in keys.classes.iter().zip(tables.iter().skip(1)) {
            for (index, key) in segment.iter().enumerate() {
                assert_eq!(table.columns[0][index], *key);
            }
        }
    }

    /// End-to-end split gate: chain segment + every per-class segment each prove
    /// and verify, using the dedicated `${chain, projected}` rows and no cross-step
    /// chain rows on the class segments.
    #[test]
    fn split_segments_each_prove_and_verify() {
        use magnetar_executor::execute;
        use magnetar_pcs::P3SharedPcs;
        use magnetar_proof::{
            prove_lockstep_bits, verify_lockstep_bits, BitPcs, RingSwitchPackedBitPcs,
        };
        use magnetar_spec::{Instruction, MachineConfig, Op, ProgramImage};

        let config = MachineConfig {
            entry: 0x1000,
            rom_base: 0x1000,
            ram_base: 0x1000_0000,
            ram_size: 0x40,
            stack_top: 0x1000_0040,
            max_cycles: 64,
        };
        let addi = |rd: u8, rs1: u8, imm: i64| Instruction {
            op: Op::Addi,
            rd,
            rs1,
            rs2: 0,
            imm,
            shamt: 0,
        };
        let program = ProgramImage::new(
            0x1000,
            vec![
                addi(1, 0, 5).encode(),
                addi(2, 1, 7).encode(),
                addi(3, 2, 9).encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        );
        let trace = execute(&program, config).expect("trace");
        let width = 64;
        let rows = mixed_alu_branch_rows_from_trace_dynamic(&trace, width).expect("rows");
        let cycles = rows.len().next_power_of_two().max(2);
        let final_pc = trace.final_state.pc;
        let mask = dynamic_mask(&rows, &trace);
        let backend =
            RingSwitchPackedBitPcs::new(P3SharedPcs::new(100, Vec::new(), Vec::new(), Vec::new()));

        // Chain segment: with the statement bounds, which is what ties the chain
        // to the machine's entry/exit PCs.
        let chain_row = PcChainRow::new(width);
        let chain_cols = chain_row.base_cols().next_power_of_two();
        let chain_witness = chain_row_bits(&rows, final_pc, mask, cycles, width);
        let (base_cols, s1, s2) =
            gated_shared_matrices_lazy(&chain_row, cycles, Some((rows[0].0, final_pc)))
                .expect("chain matrices");
        assert_eq!(base_cols, chain_cols);
        let layout = segment_layout(cycles * base_cols).expect("layout");
        let chain_bools: Vec<bool> = (0..chain_witness.len())
            .map(|index| chain_witness.get(index))
            .collect();
        let chain_proof = prove_lockstep_bits(
            &chain_bools, &s1[0], &s1[1], &s1[2], &s2[0], &s2[1], &s2[2], &layout, &backend,
        )
        .expect("chain proof");
        verify_lockstep_bits(
            &s1[0], &s1[1], &s1[2], &s2[0], &s2[1], &s2[2], &layout, &chain_proof, &backend,
        )
        .expect("chain verification");

        // Per-class segments: projected component row, no chain rows.
        let plan = class_split_plan_for_trace(&trace, width).expect("plan");
        assert!(plan.classes.len() >= 2, "the addi mix has at least two classes");
        for (class, _) in &plan.classes {
            let row = ProjectedClassRow::new(mask, *class, width).expect("projected row");
            let class_cycles = class_split_plan_for_trace(&trace, width)
                .expect("plan")
                .cycles[plan.classes.iter().position(|(c, _)| c == class).unwrap()]
            .next_power_of_two()
            .max(2);
            let witness = class_bits_for_trace(&trace, width, *class).expect("class bits");
            assert_eq!(
                witness.len(),
                class_cycles * row.relation().num_vars.next_power_of_two()
            );
            let (base_cols, s1, s2) =
                gated_shared_matrices_with_chain(&row, class_cycles, None, false)
                    .expect("class matrices");
            let layout = segment_layout(class_cycles * base_cols).expect("layout");
            let bools: Vec<bool> = (0..witness.len()).map(|index| witness.get(index)).collect();
            let proof = prove_lockstep_bits(
                &bools, &s1[0], &s1[1], &s1[2], &s2[0], &s2[1], &s2[2], &layout, &backend,
            )
            .expect("class proof");
            verify_lockstep_bits(
                &s1[0], &s1[1], &s1[2], &s2[0], &s2[1], &s2[2], &layout, &proof, &backend,
            )
            .unwrap_or_else(|error| panic!("class {class} verification failed: {error}"));
        }
    }

    /// Step-4b gate: the chain segment is provable **on its own** with the
    /// dedicated `PcChainRow`, and the verifier accepts it. This is the component
    /// the redesign was missing: the union row's relation spans the class
    /// components, so it cannot prove a chain-only segment.
    #[test]
    fn pc_chain_row_proves_and_verifies_the_chain_segment() {
        use magnetar_executor::execute;
        use magnetar_pcs::P3SharedPcs;
        use magnetar_proof::{prove_lockstep_bits, verify_lockstep_bits, BitPcs, RingSwitchPackedBitPcs};
        use magnetar_spec::{Instruction, MachineConfig, Op, ProgramImage};

        let config = MachineConfig {
            entry: 0x1000,
            rom_base: 0x1000,
            ram_base: 0x1000_0000,
            ram_size: 0x40,
            stack_top: 0x1000_0040,
            max_cycles: 64,
        };
        let addi = |rd: u8, rs1: u8, imm: i64| Instruction {
            op: Op::Addi,
            rd,
            rs1,
            rs2: 0,
            imm,
            shamt: 0,
        };
        let program = ProgramImage::new(
            0x1000,
            vec![
                addi(1, 0, 5).encode(),
                addi(2, 1, 7).encode(),
                addi(3, 2, 9).encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        );
        let trace = execute(&program, config).expect("trace");
        let width = 64;
        let rows = mixed_alu_branch_rows_from_trace_dynamic(&trace, width).expect("rows");
        let cycles = rows.len().next_power_of_two().max(2);
        let final_pc = trace.final_state.pc;
        let mask = dynamic_mask(&rows, &trace);

        let row = PcChainRow::new(width);
        let base_cols = row.base_cols().next_power_of_two();
        let bits = chain_row_bits(&rows, final_pc, mask, cycles, width);
        assert_eq!(bits.len(), cycles * base_cols);

        let (base_cols_checked, s1, s2) = gated_shared_matrices_lazy(
            &row,
            cycles,
            Some((rows[0].0, final_pc)),
        )
        .expect("matrices");
        assert_eq!(base_cols_checked, base_cols);
        let layout = segment_layout(cycles * base_cols).expect("layout");
        let backend = RingSwitchPackedBitPcs::new(P3SharedPcs::new(
            100,
            Vec::new(),
            Vec::new(),
            Vec::new(),
        ));
        let bools: Vec<bool> = (0..bits.len()).map(|index| bits.get(index)).collect();
        let proof = prove_lockstep_bits(
            &bools,
            &s1[0], &s1[1], &s1[2],
            &s2[0], &s2[1], &s2[2],
            &layout,
            &backend,
        )
        .expect("chain proof");
        verify_lockstep_bits(
            &s1[0], &s1[1], &s1[2],
            &s2[0], &s2[1], &s2[2],
            &layout,
            &proof,
            &backend,
        )
        .expect("chain verification must accept");
    }

    /// T1 of `docs/NEXT_ROUND_PLAN.md`: the union configuration reproduced for
    /// one segment.
    ///
    /// The chain segment's matrices come from `gated_shared_matrices_lazy` (the
    /// lazy `Gated` extra rows, `bare = false`), its layout is the union path's
    /// grouped `cached_segment_layout`, and it is proved with the **plain**
    /// streaming prover (no folded claim). Acceptance: the statement-only
    /// verifier accepts, i.e. streaming does accept this configuration at all.
    ///
    /// Two shapes are exercised on purpose. The toy shape keeps the matrix
    /// `rows()` below the 4096-row fast-evaluation threshold, which used to
    /// take the `eval_mle_with_eq` fallback that ignored the lazy extra rows;
    /// the wide shape exercises the `eval_mle_fast` / chain-misalignment path.
    /// Both must reproduce the same proof as the eager prover.
    #[test]
    fn streaming_union_like_segment_proves_and_verifies() {
        for adds in [3usize, 64] {
            streaming_union_like_segment_roundtrip(adds);
        }
    }

    fn streaming_union_like_segment_roundtrip(adds: usize) {
        use magnetar_executor::execute;
        use magnetar_pcs::P3BinaryPcs;
        use magnetar_proof::{
            prove_lockstep_bits, prove_lockstep_bits_streaming, verify_lockstep_bits,
            verify_lockstep_bits_with_witness, RingSwitchPackedBitPcs,
        };
        use magnetar_spec::{Instruction, MachineConfig, Op, ProgramImage};

        let config = MachineConfig {
            entry: 0x1000,
            rom_base: 0x1000,
            ram_base: 0x1000_0000,
            ram_size: 0x40,
            stack_top: 0x1000_0040,
            max_cycles: (4 * adds + 8) as u64,
        };
        let addi = |rd: u8, rs1: u8, imm: i64| Instruction {
            op: Op::Addi,
            rd,
            rs1,
            rs2: 0,
            imm,
            shamt: 0,
        };
        let mut program = (0..adds as u8)
            .map(|index| addi(1, index, 3).encode())
            .collect::<Vec<_>>();
        program.push(Instruction::new(Op::Ecall).encode());
        let trace = execute(&ProgramImage::new(0x1000, program), config).expect("trace");
        let width = 64;
        let rows = mixed_alu_branch_rows_from_trace_dynamic(&trace, width).expect("rows");
        let cycles = rows.len().next_power_of_two().max(2);
        let final_pc = trace.final_state.pc;
        let mask = dynamic_mask(&rows, &trace);

        let row = PcChainRow::new(width);
        let bits = chain_row_bits(&rows, final_pc, mask, cycles, width);
        let (base_cols, s1, s2) =
            gated_shared_matrices_lazy(&row, cycles, Some((rows[0].0, final_pc)))
                .expect("chain matrices");
        let layout = cached_segment_layout(mask, width, cycles, base_cols).expect("grouped layout");

        let backend = RingSwitchPackedBitPcs::new(P3BinaryPcs::with_params(100, 2, 19, 3));
        let (proof, _) = prove_lockstep_bits_streaming(
            &bits, &s1[0], &s1[1], &s1[2], &s2[0], &s2[1], &s2[2], &layout, &backend,
        )
        .expect("streaming chain proof");
        verify_lockstep_bits(
            &s1[0], &s1[1], &s1[2], &s2[0], &s2[1], &s2[2], &layout, &proof, &backend,
        )
        .expect("streaming chain verification must accept");
        let witness_point = verify_lockstep_bits_with_witness(
            &s1[0], &s1[1], &s1[2], &s2[0], &s2[1], &s2[2], &layout, &proof, &backend, &bits,
        )
        .expect("streaming chain witness check must accept");

        // The eager prover consumes the same matrices and witness, so it must
        // produce exactly the same proof (same commitment, transcript, claims).
        let bools = (0..bits.len()).map(|index| bits.get(index)).collect::<Vec<_>>();
        let eager = prove_lockstep_bits(
            &bools, &s1[0], &s1[1], &s1[2], &s2[0], &s2[1], &s2[2], &layout, &backend,
        )
        .expect("eager chain proof");
        assert_eq!(
            eager.v_a0, proof.v_a0,
            "adds={adds}: eager/streaming claim mismatch"
        );
        assert_eq!(eager.inner.claimed_sum, proof.inner.claimed_sum);
        assert_eq!(eager.segments, proof.segments);
        assert!(!witness_point.is_empty());
    }

    /// T2 of `docs/NEXT_ROUND_PLAN.md`: flip difference #3, the folded claim.
    ///
    /// Same union-like chain segment as T1, but proved with
    /// `prove_lockstep_bits_streaming_claim` and a genuine linear claim over the
    /// segment's constant-one column, then verified with the claim-aware
    /// verifier. If this passes, the claim plumbing is not what rejected the
    /// segment proofs; if it fails, the failure is isolated to that path.
    #[test]
    fn streaming_union_like_segment_with_claim_proves_and_verifies() {
        use magnetar_executor::execute;
        use magnetar_pcs::P3BinaryPcs;
        use magnetar_proof::stream::LinearClaim;
        use magnetar_proof::{
            prove_lockstep_bits_streaming_claim, verify_lockstep_bits_with_replacements_claim_point,
            BitPcs as _, RingSwitchPackedBitPcs,
        };
        use magnetar_spec::{Instruction, MachineConfig, Op, ProgramImage};

        let config = MachineConfig {
            entry: 0x1000,
            rom_base: 0x1000,
            ram_base: 0x1000_0000,
            ram_size: 0x40,
            stack_top: 0x1000_0040,
            max_cycles: 128,
        };
        let addi = |rd: u8, rs1: u8, imm: i64| Instruction {
            op: Op::Addi,
            rd,
            rs1,
            rs2: 0,
            imm,
            shamt: 0,
        };
        let mut program = (0..16u8).map(|index| addi(1, index, 3).encode()).collect::<Vec<_>>();
        program.push(Instruction::new(Op::Ecall).encode());
        let trace = execute(&ProgramImage::new(0x1000, program), config).expect("trace");
        let width = 64;
        let rows = mixed_alu_branch_rows_from_trace_dynamic(&trace, width).expect("rows");
        let cycles = rows.len().next_power_of_two().max(2);
        let final_pc = trace.final_state.pc;
        let mask = dynamic_mask(&rows, &trace);
        let row = PcChainRow::new(width);
        let bits = chain_row_bits(&rows, final_pc, mask, cycles, width);
        let (base_cols, s1, s2) =
            gated_shared_matrices_lazy(&row, cycles, Some((rows[0].0, final_pc)))
                .expect("chain matrices");
        let layout = cached_segment_layout(mask, width, cycles, base_cols).expect("grouped layout");
        let backend = RingSwitchPackedBitPcs::new(P3BinaryPcs::with_params(100, 2, 19, 3));
        let commitment = backend.commit(&bits).expect("commitment");

        // A genuine claim on the segment's constant-one column: the target is
        // the equality weight this claim assigns to the witness.
        let instance_bits = cycles.trailing_zeros() as usize;
        let row_point = (0..instance_bits)
            .map(|bit| F2_128::from(0x9e37u64 + bit as u64))
            .collect::<Vec<_>>();
        let mut target = F2_128::from(0u64);
        for instance in 0..cycles {
            let mut weight = F2_128::from(1u64);
            for (bit, challenge) in row_point.iter().enumerate() {
                weight = if (instance >> bit) & 1 == 1 {
                    weight * *challenge
                } else {
                    weight * (F2_128::from(1u64) + *challenge)
                };
            }
            target = target + weight;
        }
        let claim = LinearClaim {
            row_point,
            columns: vec![(2 * width, F2_128::from(1u64))],
            target,
        };
        let gamma = F2_128::from(0x1234u64);

        let (proof, _) = prove_lockstep_bits_streaming_claim(
            &bits, &s1[0], &s1[1], &s1[2], &s2[0], &s2[1], &s2[2], &layout, &backend,
            (&claim, gamma), &commitment,
        )
        .expect("streaming claim proof");
        verify_lockstep_bits_with_replacements_claim_point(
            &s1[0], &s1[1], &s1[2], &s2[0], &s2[1], &s2[2], &layout, &proof, &backend, &[],
            Some((&claim, gamma)),
        )
        .expect("claim-folded streaming chain verification must accept");
    }

    /// Step-3 binding gate: the layout digest must depend on the class order,
    /// each class's column count and its cycle count. If any of those could change
    /// without changing the digest, the verifier could be handed a different
    /// polynomial than the statement commits to.
    #[test]
    fn class_split_digest_binds_the_layout() {
        let width = 64;
        let base = class_split_plan(MIXED_ALU | MIXED_JUMP, width, &[MIXED_ALU; 5])
            .expect("plan");
        let digest = class_split_digest(&base, width);

        // Same plan -> same digest (deterministic, no hidden state).
        let again = class_split_plan(MIXED_ALU | MIXED_JUMP, width, &[MIXED_ALU; 5])
            .expect("plan");
        assert_eq!(class_split_digest(&again, width), digest);

        // More cycles of the same class -> different digest.
        let more_cycles = class_split_plan(MIXED_ALU | MIXED_JUMP, width, &[MIXED_ALU; 6])
            .expect("plan");
        assert_ne!(class_split_digest(&more_cycles, width), digest);

        // A different width -> different digest.
        assert_ne!(class_split_digest(&base, 32), digest);

        // A different mix -> different digest.
        let other_mix = class_split_plan(MIXED_ALU | MIXED_MEMORY, width, &[MIXED_ALU; 5])
            .expect("plan");
        assert_ne!(class_split_digest(&other_mix, width), digest);
    }

    /// Step-3 gate: chain segment + per-class segments must **recompose the union
    /// matrix exactly**. Every union column is either a class component column
    /// (present in that class's segment, for the cycles that run it) or a tail
    /// column (present in the chain segment, for every cycle); no bit may be lost
    /// and none duplicated.
    #[test]
    fn split_segments_recompose_the_union_matrix() {
        use magnetar_executor::execute;
        use magnetar_spec::{Instruction, MachineConfig, Op, ProgramImage};

        let config = MachineConfig {
            entry: 0x1000,
            rom_base: 0x1000,
            ram_base: 0x1000_0000,
            ram_size: 0x40,
            stack_top: 0x1000_0040,
            max_cycles: 64,
        };
        let addi = |rd: u8, rs1: u8, imm: i64| Instruction {
            op: Op::Addi,
            rd,
            rs1,
            rs2: 0,
            imm,
            shamt: 0,
        };
        let program = ProgramImage::new(
            0x1000,
            vec![
                addi(1, 0, 5).encode(),
                addi(2, 1, 7).encode(),
                addi(3, 2, 9).encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        );
        let trace = execute(&program, config).expect("trace");
        let width = 64;
        let rows = mixed_alu_branch_rows_from_trace_dynamic(&trace, width).expect("rows");
        let cycles = rows.len().next_power_of_two().max(2);
        let final_pc = trace.final_state.pc;
        let mut mask = mixed_rows_component_mask(&rows);
        if rows.len() < cycles {
            mask |= MIXED_BRANCH;
        }
        let union = union_bits_for_mask(&trace, &rows, final_pc, mask, cycles, width)
            .expect("union fill");
        let layout = class_column_layout(mask, width).expect("layout");
        let base_cols = (layout.total + 1).next_power_of_two().max(2);

        // Chain segment: every cycle's tail columns must equal the union's.
        let chain = chain_bits(&trace, &rows, final_pc, mask, cycles, width).expect("chain");
        for index in 0..cycles {
            for column in 0..layout.tail.1 {
                assert_eq!(
                    chain.get(index * layout.tail.1 + column),
                    union.get(index * base_cols + layout.tail.0 + column),
                    "chain bit ({index},{column}) differs from the union tail"
                );
            }
        }

        // Per-class segments: cycle slot `s` of class `c` must equal the union's
        // block for that class's block-columns, and the class's own row must
        // accept it (checked inside `fill_class_bits`).
        let cycle_classes = rows
            .iter()
            .map(|(_, input)| input_class(input))
            .collect::<Vec<_>>();
        let plan = class_split_plan(mask, width, &cycle_classes).expect("plan");
        for (index, (class, _)) in plan.classes.iter().enumerate() {
            let filled =
                fill_class_bits(&trace, &rows, final_pc, mask, *class, rows.len(), width)
                    .expect("class fill");
            let (_, start, class_cols) = layout.classes[index];
            let stride = (class_cols + 1).next_power_of_two();
            let mut slot = 0usize;
            for (row_index, (_, input)) in rows.iter().enumerate() {
                if input_class(input) != *class {
                    continue;
                }
                for column in 0..class_cols {
                    assert_eq!(
                        filled.get(slot * stride + column),
                        union.get(row_index * base_cols + start + column),
                        "class {class} bit (cycle {row_index}, col {column}) differs"
                    );
                }
                slot += 1;
            }
            assert_eq!(slot, plan.cycles[index]);
        }
    }

    /// Step-2 gate: the union row's columns split into per-class component
    /// ranges plus one shared tail, with **no gap and no overlap**, and the tail
    /// is exactly the PC-chain machinery (`pc`, `next_pc`, the chain adder, the
    /// selectors and the AND/raw-next columns). That partition is what lets a
    /// per-class segment exist without breaking PC continuity.
    #[test]
    fn class_columns_partition_the_union_row() {
        let width = 64;
        for mask in [MIXED_ALU, MIXED_MEMORY, MIXED_ALU | MIXED_JUMP, MIXED_ALU | MIXED_BRANCH | MIXED_MEMORY] {
            let layout = class_column_layout(mask, width).expect("layout");
            let total: usize = layout.classes.iter().map(|(_, _, len)| *len).sum::<usize>()
                + layout.tail.1;
            assert_eq!(total, layout.total, "mask {mask}: partition covers the row");

            // Walk the ranges in column order: each must start where the previous
            // ended, and the tail must close the row.
            let mut cursor = 0usize;
            for (class, start, len) in &layout.classes {
                assert_eq!(*start, cursor, "mask {mask}: class {class} starts at a gap");
                assert!(*len > 0, "mask {mask}: class {class} has no columns");
                cursor += *len;
            }
            assert_eq!(layout.tail.0, cursor, "mask {mask}: tail starts at a gap");
            assert_eq!(layout.tail.0 + layout.tail.1, layout.total);
            assert!(
                layout.tail.1 >= 2 * width + 1,
                "mask {mask}: the tail must hold pc, next_pc and one ({} < {})",
                layout.tail.1,
                2 * width + 1
            );
        }
    }

    /// Spike gate for the `base_cols` split (`docs/BASE_COLS_REDESIGN.md` §4).
    ///
    /// A real trace never has a single-class mix: the addi benchmark is
    /// `MIXED_ALU | MIXED_JUMP` (mask 129), because the terminating fetch is its
    /// own class. So the meaningful step-1 gate is per class: filtering the trace's
    /// cycles down to one class and filling **that class's own row** must
    /// (a) pass the class's own row relation for every cycle, and (b) cover every
    /// cycle exactly once across the classes. If that holds, the split layout is
    /// mechanically sound and steps 2-3 are wiring.
    #[test]
    fn class_split_fills_each_class_row() {
        use magnetar_executor::execute;
        use magnetar_spec::{Instruction, MachineConfig, Op, ProgramImage};

        let config = MachineConfig {
            entry: 0x1000,
            rom_base: 0x1000,
            ram_base: 0x1000_0000,
            ram_size: 0x40,
            stack_top: 0x1000_0040,
            max_cycles: 64,
        };
        let addi = |rd: u8, rs1: u8, imm: i64| Instruction {
            op: Op::Addi,
            rd,
            rs1,
            rs2: 0,
            imm,
            shamt: 0,
        };
        let program = ProgramImage::new(
            0x1000,
            vec![
                addi(1, 0, 5).encode(),
                addi(2, 1, 7).encode(),
                addi(3, 2, 9).encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        );
        let trace = execute(&program, config).expect("trace");
        let width = 64;
        let rows = mixed_alu_branch_rows_from_trace_dynamic(&trace, width).expect("rows");
        let cycles = rows.len().next_power_of_two().max(2);
        let final_pc = trace.final_state.pc;
        let mut mask = mixed_rows_component_mask(&rows);
        if rows.len() < cycles {
            mask |= MIXED_BRANCH;
        }
        if rows.last().map(|(pc, _)| *pc) == Some(final_pc) && mask & MIXED_JUMP == 0 {
            mask |= MIXED_BRANCH;
        }
        assert_ne!(mask, 0, "the trace must select at least one class");

        // Per-cycle class, as the split layout would derive it from the real
        // trace rows (the padded cycles are synthetic and are not classified).
        let cycle_classes = rows
            .iter()
            .map(|(_, input)| input_class(input))
            .collect::<Vec<_>>();
        let plan = class_split_plan(mask, width, &cycle_classes).expect("plan");
        assert_eq!(
            plan.cycles.iter().sum::<usize>(),
            rows.len(),
            "the plan must cover every real cycle exactly once"
        );

        // Each class's own row must accept its own cycles, and the split must be
        // smaller than the union whenever a class is smaller than the union.
        for (index, (class, _class_cols)) in plan.classes.iter().enumerate() {
            let class_cycles = plan.cycles[index];
            assert!(class_cycles > 0, "class {class} appears in the mix but not the trace");
            let layout = class_column_layout(mask, width).expect("layout");
            let class_cols = layout.classes[index].2;
            let stride = (class_cols + 1).next_power_of_two();
            let filled =
                fill_class_bits(&trace, &rows, final_pc, mask, *class, cycles, width)
                    .expect("class fill must satisfy the projected component relation");
            assert_eq!(
                filled.len(),
                class_cycles.next_power_of_two().max(2) * stride
            );
        }
        let split_cells: usize = plan
            .classes
            .iter()
            .zip(&plan.cycles)
            .map(|((_, cols), count)| cols * count.next_power_of_two().max(2))
            .sum();
        let union_cells = rows.len() * plan.union_base_cols;
        eprintln!(
            "class split spike: mask={mask} cycles={} classes={:?} class_cycles={:?} union_base_cols={} split_cells={split_cells} union_cells={union_cells} ratio={:.2}x",
            rows.len(),
            plan.classes.iter().map(|(c, cols)| (*c, *cols)).collect::<Vec<_>>(),
            plan.cycles,
            plan.union_base_cols,
            union_cells as f64 / split_cells as f64
        );
        assert!(
            split_cells <= union_cells,
            "split ({split_cells}) must not exceed the union ({union_cells})"
        );
    }

    #[test]
    fn dynamic_segmented_trace_binds_witness() {
        use magnetar_executor::execute;
        use magnetar_pcs::P3SharedPcs;
        use magnetar_proof::{BitPcs, RingSwitchPackedBitPcs};
        use magnetar_spec::{Instruction, MachineConfig, Op, ProgramImage};

        let backend =
            RingSwitchPackedBitPcs::new(P3SharedPcs::new(100, Vec::new(), Vec::new(), Vec::new()));
        let config = MachineConfig {
            entry: 0x1000,
            rom_base: 0x1000,
            ram_base: 0x1000_0000,
            ram_size: 0x40,
            stack_top: 0x1000_0040,
            max_cycles: 100,
        };
        let programs = [
            ProgramImage::new(
                0x1000,
                vec![
                    Instruction {
                        op: Op::Addi,
                        rd: 1,
                        rs1: 0,
                        rs2: 0,
                        imm: 7,
                        shamt: 0,
                    }
                    .encode(),
                    Instruction::new(Op::Ecall).encode(),
                ],
            ),
            ProgramImage::new(
                0x1000,
                vec![
                    Instruction {
                        op: Op::Lui,
                        rd: 1,
                        rs1: 0,
                        rs2: 0,
                        imm: 0x10,
                        shamt: 0,
                    }
                    .encode(),
                    Instruction {
                        op: Op::Slli,
                        rd: 1,
                        rs1: 1,
                        rs2: 0,
                        imm: 0,
                        shamt: 2,
                    }
                    .encode(),
                    Instruction::new(Op::Ecall).encode(),
                ],
            ),
            ProgramImage::new(
                0x1000,
                vec![
                    Instruction {
                        op: Op::Lui,
                        rd: 20,
                        rs1: 0,
                        rs2: 0,
                        imm: 0x1000_0000,
                        shamt: 0,
                    }
                    .encode(),
                    Instruction {
                        op: Op::Lw,
                        rd: 6,
                        rs1: 20,
                        rs2: 0,
                        imm: 2,
                        shamt: 0,
                    }
                    .encode(),
                    Instruction::new(Op::Ecall).encode(),
                ],
            ),
        ];
        for program in programs {
            let trace = execute(&program, config.clone()).unwrap();
            let (proof, layout, mask, cycles) =
                prove_dynamic_segmented_trace(&trace, 64, &backend).unwrap();
            assert!(!layout.segments.is_empty());
            let claims = selected_segment_claims(&layout, &proof).unwrap();
            assert_eq!(claims.len(), layout.segments.len());
            verify_dynamic_segmented_trace(&trace, &proof, &layout, 64, &backend).unwrap();
            let claim_rows = trace
                .rows
                .iter()
                .map(crate::trace_claims::TraceClaim::from_row)
                .collect::<Vec<_>>();
            let claim = dynamic_claim_for_rows(
                mask,
                64,
                cycles,
                &claim_rows,
                &backend.commitment_bytes(&proof.commitment),
            )
            .unwrap();
            let selected = SelectedCpuClaims {
                split: None,
                op: SelectedOp::Dynamic,
                width: 64,
                cycles: trace.rows.len().next_power_of_two().max(2),
                matrix_cycles: cycles,
                mask,
                initial_pc: trace.rows[0].pc,
                final_pc: trace.final_state.pc,
                layout: magnetar_constraint::WitnessLayout::default(),
                segments: claims,
                                claim_binding: Some(DynamicClaimBinding {
                    target: claim.claim.target,
                    columns_root: claim.columns_root,
                }),
                proof: proof.clone(),
            };
            verify_dynamic_segments_public(&selected, &backend).unwrap();
            verify_dynamic_segments_against_trace(&selected, &trace, &backend).unwrap();
            let mut bad_trace = trace.clone();
            bad_trace.rows[0].rs1_val ^= 1;
            assert!(
                verify_dynamic_segments_against_trace(&selected, &bad_trace, &backend).is_err()
            );
            let mut tampered = selected;
            tampered.proof.segments[0].value =
                tampered.proof.segments[0].value + magnetar_constraint::F2_128::from(1u64);
            assert!(verify_dynamic_segments_public(&tampered, &backend).is_err());
        }
    }

    #[test]
    fn claim_emission_stays_inside_the_schema() {
        use magnetar_executor::execute;
        use magnetar_spec::{Instruction, MachineConfig, Op, ProgramImage};

        let config = MachineConfig {
            entry: 0x1000,
            rom_base: 0x1000,
            ram_base: 0x1000_0000,
            ram_size: 0x200,
            stack_top: 0x1000_0200,
            max_cycles: 100,
        };
        let programs = vec![
            vec![
                Instruction { op: Op::Addi, rd: 1, rs1: 1, rs2: 0, imm: 5, shamt: 0 }.encode(),
                Instruction { op: Op::Slli, rd: 1, rs1: 1, rs2: 0, imm: 0, shamt: 2 }.encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
            vec![
                Instruction { op: Op::Lui, rd: 20, rs1: 0, rs2: 0, imm: 0x1000_0000, shamt: 0 }.encode(),
                Instruction { op: Op::Lw, rd: 6, rs1: 20, rs2: 0, imm: 2, shamt: 0 }.encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
            vec![
                Instruction { op: Op::Addi, rd: 1, rs1: 0, rs2: 0, imm: 3, shamt: 0 }.encode(),
                Instruction { op: Op::Mul, rd: 3, rs1: 1, rs2: 1, imm: 0, shamt: 0 }.encode(),
                Instruction { op: Op::Beq, rd: 0, rs1: 1, rs2: 1, imm: 4, shamt: 0 }.encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        ];
        for rom in programs {
            let trace = execute(&ProgramImage::new(0x1000, rom), config.clone()).unwrap();
            let setup = dynamic_segment_setup(&trace, 64).unwrap();
            let schema = dynamic_claim_schema(setup.mask, 64, setup.cycles).unwrap();
            let original = DynamicMixedRow::build(setup.mask, 64).unwrap();
            let (_, mapping, _) = segmented_dynamic_row(setup.mask, 64, setup.cycles).unwrap();
            let claims = trace
                .rows
                .iter()
                .map(crate::trace_claims::TraceClaim::from_row)
                .collect::<Vec<_>>();
            let inputs = mixed_alu_branch_rows_and_flags_from_claims(&claims).unwrap();
            let mut emissions = Vec::new();
            for (index, (pc, input, _)) in inputs.iter().enumerate() {
                claim_emission(
                    &original,
                    &mapping,
                    input,
                    *pc,
                    claims[index].next_pc,
                    claims[index].instruction_len,
                    &mut emissions,
                );
                let mut seen = vec![false; schema.block_cols];
                let mut emitted_value = vec![false; schema.block_cols];
                for &(column, value) in &emissions {
                    assert!(
                        schema.columns.binary_search(&column).is_ok(),
                        "column {column} missing from the claim schema"
                    );
                    // A column can be claimed by several fields; the dedupe in
                    // the row sums keeps the first value, so duplicates must
                    // agree.
                    if seen[column] {
                        assert!(
                            emitted_value[column] == value,
                            "column {column} emitted twice with different values"
                        );
                        continue;
                    }
                    seen[column] = true;
                    emitted_value[column] = value;
                }
            }
        }
    }

    #[test]
    fn dynamic_claim_binding_verifies_without_the_witness() {
        use magnetar_executor::execute;
        use magnetar_pcs::P3SharedPcs;
        use magnetar_proof::{BitPcs, RingSwitchPackedBitPcs};
        use magnetar_spec::{Instruction, MachineConfig, Op, ProgramImage};

        let backend =
            RingSwitchPackedBitPcs::new(P3SharedPcs::new(100, Vec::new(), Vec::new(), Vec::new()));
        let config = MachineConfig {
            entry: 0x1000,
            rom_base: 0x1000,
            ram_base: 0x1000_0000,
            ram_size: 0x100,
            stack_top: 0x1000_0100,
            max_cycles: 10_000,
        };
        let mut rom = Vec::new();
        for index in 0..8u64 {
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
        let trace = execute(&ProgramImage::new(0x1000, rom), config).unwrap();
        let claims = prove_dynamic_cpu_claims(&trace, 64, &backend).unwrap();
        let rows = trace
            .rows
            .iter()
            .map(crate::trace_claims::TraceClaim::from_row)
            .collect::<Vec<_>>();
        // Cross-check: the claim target must equal sum(coeff * witness).
        {
            let setup = dynamic_segment_setup(&trace, 64).unwrap();
            let schema = dynamic_claim_schema(setup.mask, 64, setup.cycles).unwrap();
            let (row_point, alpha, _gamma) = dynamic_claim_challenges(
                &backend.commitment_bytes(&claims.proof.commitment),
                &schema.root,
                setup.cycles.trailing_zeros() as usize,
            );
            let original = DynamicMixedRow::build(setup.mask, 64).unwrap();
            let (_, mapping, _) = segmented_dynamic_row(setup.mask, 64, setup.cycles).unwrap();
            let col_sum = dynamic_claim_sums_with(
                &original,
                &mapping,
                &rows,
                setup.mask,
                setup.cycles,
                &schema,
                &row_point,
            )
            .unwrap();
            let claim = dynamic_claim_from_sums(&schema, &row_point, alpha, &col_sum);
            let dense = claim.slot_weights(schema.block_cols);
            let log_block = schema.block_cols.trailing_zeros() as usize;
            let weights = eq_table(&row_point);
            let mut total = F2_128::from(0u64);
            for index in setup.bits.iter_set() {
                total = total
                    + weights[index >> log_block] * dense[index & (schema.block_cols - 1)];
            }
            assert_eq!(total, claim.target, "claim target vs witness dot product");
        }
        let claim = dynamic_claim_for_selected(&claims, &rows, &backend).unwrap();
        verify_dynamic_claim_binding_prepared(&claims, &claim, &backend).unwrap();

        let mut tampered_target = claims.clone();
        if let Some(binding) = tampered_target.claim_binding.as_mut() {
            binding.target = binding.target + F2_128::from(1u64);
        }
        let prepared = dynamic_claim_for_selected(&tampered_target, &rows, &backend).unwrap();
        assert!(verify_dynamic_claim_binding_prepared(&tampered_target, &prepared, &backend).is_err());

        // `pc`/operands are claimed (the register values are bound by the
        // register-claim layer), so a tampered PC must be rejected.
        let mut tampered_rows = rows.clone();
        tampered_rows[2].pc ^= 4;
        let prepared = dynamic_claim_for_selected(&claims, &tampered_rows, &backend).unwrap();
        assert!(verify_dynamic_claim_binding_prepared(&claims, &prepared, &backend).is_err());

        let mut tampered_operands = rows.clone();
        tampered_operands[2].rs1_value ^= 1;
        let prepared = dynamic_claim_for_selected(&claims, &tampered_operands, &backend).unwrap();
        assert!(verify_dynamic_claim_binding_prepared(&claims, &prepared, &backend).is_err());

        let mut tampered_opening = claims.clone();
        tampered_opening.proof.opening.s_hat_v[0] =
            tampered_opening.proof.opening.s_hat_v[0] + F2_128::from(1u64);
        let prepared = dynamic_claim_for_selected(&tampered_opening, &rows, &backend).unwrap();
        assert!(verify_dynamic_claim_binding_prepared(&tampered_opening, &prepared, &backend).is_err());

        let mut tampered_witness_bit = claims.clone();
        tampered_witness_bit.proof.inner.round_polys[0][0] =
            tampered_witness_bit.proof.inner.round_polys[0][0] + F2_128::from(1u64);
        let prepared = dynamic_claim_for_selected(&tampered_witness_bit, &rows, &backend).unwrap();
        assert!(verify_dynamic_claim_binding_prepared(&tampered_witness_bit, &prepared, &backend).is_err());
    }

    #[test]
    fn claim_rows_decode_matches_the_trace_decoder() {
        use magnetar_executor::execute;
        use magnetar_spec::{Instruction, MachineConfig, Op, ProgramImage};

        let config = MachineConfig {
            entry: 0x1000,
            rom_base: 0x1000,
            ram_base: 0x1000_0000,
            ram_size: 0x100,
            stack_top: 0x1000_0100,
            max_cycles: 10_000,
        };
        let programs = vec![
            {
                let mut rom = Vec::new();
                for index in 0..8u64 {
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
                rom
            },
            vec![
                Instruction {
                    op: Op::Lui,
                    rd: 20,
                    rs1: 0,
                    rs2: 0,
                    imm: 0x1000_0000,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Lw,
                    rd: 6,
                    rs1: 20,
                    rs2: 0,
                    imm: 2,
                    shamt: 0,
                }
                .encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
            vec![
                Instruction {
                    op: Op::Addi,
                    rd: 1,
                    rs1: 0,
                    rs2: 0,
                    imm: 1,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Addi,
                    rd: 2,
                    rs1: 0,
                    rs2: 0,
                    imm: 0,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Slli,
                    rd: 3,
                    rs1: 1,
                    rs2: 0,
                    imm: 0,
                    shamt: 3,
                }
                .encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        ];
        for (index, rom) in programs.into_iter().enumerate() {
            let trace = execute(&ProgramImage::new(0x1000, rom), config.clone()).unwrap();
            let from_trace = mixed_alu_branch_rows_from_trace_dynamic(&trace, 64).unwrap();
            let claims = trace
                .rows
                .iter()
                .map(crate::trace_claims::TraceClaim::from_row)
                .collect::<Vec<_>>();
            let decoded = mixed_alu_branch_rows_and_flags_from_claims(&claims)
                .map(|rows| rows.into_iter().map(|(pc, input, _)| (pc, input)).collect::<Vec<_>>());
            assert_eq!(decoded.as_ref(), Some(&from_trace), "program {index}");
        }
    }

    #[test]
    fn streaming_lockstep_proof_matches_the_eager_proof_bytes() {
        use magnetar_executor::execute;
        use magnetar_pcs::P3SharedPcs;
        use magnetar_proof::{prove_lockstep_bits_with_point, BitPcs, RingSwitchPackedBitPcs};
        use magnetar_spec::{Instruction, MachineConfig, Op, ProgramImage};

        let backend =
            RingSwitchPackedBitPcs::new(P3SharedPcs::new(100, Vec::new(), Vec::new(), Vec::new()));
        let config = MachineConfig {
            entry: 0x1000,
            rom_base: 0x1000,
            ram_base: 0x1000_0000,
            ram_size: 0x100,
            stack_top: 0x1000_0100,
            max_cycles: 10_000,
        };
        let mut rom = Vec::new();
        for index in 0..8u64 {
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
        let trace = execute(&program, config).unwrap();

        for width in [64usize] {
            let setup = dynamic_segment_setup(&trace, width).unwrap();
            let statement = Some((setup.initial_pc, setup.final_pc));
            let (_, eager1, eager2) =
                gated_shared_matrices(&setup.row, setup.cycles, statement).unwrap();
            let (eager, eager_ry) = prove_lockstep_bits_with_point(
                &setup.bits,
                &eager1[0],
                &eager1[1],
                &eager1[2],
                &eager2[0],
                &eager2[1],
                &eager2[2],
                &setup.layout,
                &backend,
            )
            .unwrap();
            let eager_bytes = bincode::serialize(&eager).unwrap();
            let (_, lazy1, lazy2) =
                gated_shared_matrices_lazy(&setup.row, setup.cycles, statement).unwrap();
            let auto =
                prove_dynamic_segment_proof(&setup, &lazy1, &lazy2, &backend, None, None).unwrap();
            assert_eq!(bincode::serialize(&auto).unwrap(), eager_bytes, "width {width}");
            let mut levels = vec![0usize, 1, 2, 3, 5, 7];
            let max_rows = magnetar_proof::SpartanMatrix::rows(&lazy1[0]);
            levels.push(max_rows.trailing_zeros() as usize);
            levels.push(usize::MAX / 2);
            for level in levels {
                let streamed =
                    prove_dynamic_segment_proof(&setup, &lazy1, &lazy2, &backend, Some(level), None)
                        .unwrap_or_else(|error| panic!("width {width} level {level}: {error}"));
                assert_eq!(
                    bincode::serialize(&streamed).unwrap(),
                    eager_bytes,
                    "width {width} level {level}"
                );
                magnetar_proof::verify_lockstep_bits_with_witness(
                    &eager1[0],
                    &eager1[1],
                    &eager1[2],
                    &eager2[0],
                    &eager2[1],
                    &eager2[2],
                    &setup.layout,
                    &streamed,
                    &backend,
                    &setup.bits,
                )
                .unwrap();
            }
            let _ = eager_ry;

            // The folded claim must also be level-independent and verify
            // against the same witness.
            let commitment = backend.commit(&setup.bits).unwrap();
            let claim = dynamic_claim_for_trace(&setup, &trace, &commitment, &backend).unwrap();
            let claimed = prove_dynamic_segment_proof(
                &setup,
                &lazy1,
                &lazy2,
                &backend,
                None,
                Some((&claim, &commitment)),
            )
            .unwrap();
            let claimed_bytes = bincode::serialize(&claimed).unwrap();
            for level in [0usize, 1, 2, 3, 5, 7, usize::MAX / 2] {
                let streamed = prove_dynamic_segment_proof(
                    &setup,
                    &lazy1,
                    &lazy2,
                    &backend,
                    Some(level),
                    Some((&claim, &commitment)),
                )
                .unwrap_or_else(|error| panic!("claim width {width} level {level}: {error}"));
                assert_eq!(
                    bincode::serialize(&streamed).unwrap(),
                    claimed_bytes,
                    "claim width {width} level {level}"
                );
            }
            verify_dynamic_segmented_trace(&trace, &claimed, &setup.layout, width, &backend)
                .unwrap();
        }
    }

    #[test]
    fn dynamic_selected_trace_binds_witness() {
        use magnetar_executor::execute;
        use magnetar_pcs::P3SharedPcs;
        use magnetar_proof::RingSwitchPackedBitPcs;
        use magnetar_spec::{Instruction, MachineConfig, Op, ProgramImage};
        let backend =
            RingSwitchPackedBitPcs::new(P3SharedPcs::new(100, Vec::new(), Vec::new(), Vec::new()));
        let config = MachineConfig {
            entry: 0x1000,
            rom_base: 0x1000,
            ram_base: 0x1000_0000,
            ram_size: 0x40,
            stack_top: 0x1000_0040,
            max_cycles: 100,
        };
        let programs = [
            ProgramImage::new(
                0x1000,
                vec![
                    Instruction {
                        op: Op::Addi,
                        rd: 1,
                        rs1: 0,
                        rs2: 0,
                        imm: 7,
                        shamt: 0,
                    }
                    .encode(),
                    Instruction::new(Op::Ecall).encode(),
                ],
            ),
            ProgramImage::new(
                0x1000,
                vec![
                    Instruction {
                        op: Op::Lui,
                        rd: 1,
                        rs1: 0,
                        rs2: 0,
                        imm: 0x10,
                        shamt: 0,
                    }
                    .encode(),
                    Instruction {
                        op: Op::Slli,
                        rd: 1,
                        rs1: 1,
                        rs2: 0,
                        imm: 0,
                        shamt: 2,
                    }
                    .encode(),
                    Instruction::new(Op::Ecall).encode(),
                ],
            ),
            ProgramImage::new(
                0x1000,
                vec![
                    Instruction {
                        op: Op::Lui,
                        rd: 20,
                        rs1: 0,
                        rs2: 0,
                        imm: 0x1000_0000,
                        shamt: 0,
                    }
                    .encode(),
                    Instruction {
                        op: Op::Lw,
                        rd: 6,
                        rs1: 20,
                        rs2: 0,
                        imm: 2,
                        shamt: 0,
                    }
                    .encode(),
                    Instruction::new(Op::Ecall).encode(),
                ],
            ),
        ];
        for program in programs {
            let trace = execute(&program, config.clone()).unwrap();
            let (proof, layout) = prove_dynamic_selected_trace(&trace, 64, &backend).unwrap();
            verify_dynamic_selected_trace(&trace, &proof, &layout, 64, &backend).unwrap();
        }
    }

    #[test]
    fn virtual_segment_claims_bind_to_dynamic_witness() {
        use magnetar_executor::execute;
        use magnetar_pcs::P3SharedPcs;
        use magnetar_proof::RingSwitchPackedBitPcs;
        use magnetar_spec::{Instruction, MachineConfig, Op, ProgramImage};
        let backend =
            RingSwitchPackedBitPcs::new(P3SharedPcs::new(100, Vec::new(), Vec::new(), Vec::new()));
        let program = ProgramImage::new(
            0x1000,
            vec![
                Instruction {
                    op: Op::Addi,
                    rd: 1,
                    rs1: 0,
                    rs2: 0,
                    imm: 7,
                    shamt: 0,
                }
                .encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        );
        let trace = execute(
            &program,
            MachineConfig {
                entry: 0x1000,
                rom_base: 0x1000,
                ram_base: 0x1000_0000,
                ram_size: 0x40,
                stack_top: 0x1000_0040,
                max_cycles: 10,
            },
        )
        .unwrap();
        let claims = prove_dynamic_cpu_claims(&trace, 64, &backend).unwrap();
        verify_dynamic_segments_against_rows(&trace, &claims, &backend, 64).unwrap();
        let mut tampered = claims.clone();
        tampered.proof.segments[0].value =
            tampered.proof.segments[0].value + magnetar_constraint::F2_128::from(1u64);
        assert!(verify_dynamic_segments_against_rows(&trace, &tampered, &backend, 64).is_err());
    }

    #[test]
    fn f2_xor_and_packed_cpu_run_in_lockstep() {
        let (proof, layout) =
            prove_dual_cpu(8, StepOp::Xor, 0b1010_1010, 0b1100_1100).expect("prove");
        verify_dual_cpu(8, StepOp::Xor, &proof, &layout).expect("verify");
    }

    #[test]
    fn f2_add_parity_and_packed_cpu_run_in_lockstep() {
        let (proof, layout) =
            prove_dual_cpu(8, StepOp::Add, 0b1010_1010, 0b1100_1100).expect("prove");
        verify_dual_cpu(8, StepOp::Add, &proof, &layout).expect("verify");
    }

    #[test]
    fn gated_dual_backends_share_the_same_test() {
        use magnetar_proof::spartan::MatrixPart;
        use magnetar_proof::{
            prove_lockstep_bits, verify_lockstep_bits, BitPcs, DirectBitPcs, RevealingPackedBitPcs,
            SparseMatrix,
        };

        let row = GatedCpuRow::new(4);
        let bits = row.alu_witness_at(0, 5, 3, crate::simd_f2::GatedAluOp::Add);
        let base_cols = (row.relation.num_vars + 1).next_power_of_two();
        let mut packed_bits = vec![false; base_cols];
        packed_bits[..bits.len()].copy_from_slice(&bits);
        let s1 = row.relation.to_system();
        let mut s2 = row.packed_companion_system();
        for _ in s2.constraints.len()..s1.constraints.len() {
            s2.add_constraint(
                magnetar_constraint::Expr::constant(0u64),
                magnetar_constraint::Expr::constant(1u64),
                magnetar_constraint::Expr::constant(0u64),
            );
        }
        let a0 = SparseMatrix::from_system(&s1, MatrixPart::A).unwrap();
        let b0 = SparseMatrix::from_system(&s1, MatrixPart::B).unwrap();
        let c0 = SparseMatrix::from_system(&s1, MatrixPart::C).unwrap();
        let a1 = SparseMatrix::from_system(&s2, MatrixPart::A).unwrap();
        let b1 = SparseMatrix::from_system(&s2, MatrixPart::B).unwrap();
        let c1 = SparseMatrix::from_system(&s2, MatrixPart::C).unwrap();
        let layout = segment_layout(base_cols).unwrap();
        let pcs = P3SharedPcs::new(100, Vec::new(), Vec::new(), Vec::new());
        let direct = DirectBitPcs::new(pcs.clone());
        let proof =
            prove_lockstep_bits(&packed_bits, &a0, &b0, &c0, &a1, &b1, &c1, &layout, &direct)
                .unwrap();
        verify_lockstep_bits(&a0, &b0, &c0, &a1, &b1, &c1, &layout, &proof, &direct).unwrap();

        let packed = RevealingPackedBitPcs::new(pcs);
        let packed_view = magnetar_proof::PackedBits::from_bools(&packed_bits);
        let p3_commitment = packed.commit(&packed_view).unwrap();
        let p3_point = (0..8)
            .map(|bit| magnetar_constraint::F2_128::from((bit % 2) as u64))
            .collect::<Vec<_>>();
        let (p3_value, p3_opening) = packed.open(&packed_view, &p3_point).unwrap();
        assert!(packed
            .verify(&p3_commitment, &p3_point, p3_value, &p3_opening)
            .unwrap());
        let commitment = packed.commit(&packed_view).unwrap();
        let point = (0..6)
            .map(|bit| magnetar_constraint::F2_128::from((bit % 2) as u64))
            .collect::<Vec<_>>();
        let (value, opening) = packed.open(&packed_view, &point).unwrap();
        assert!(packed.verify(&commitment, &point, value, &opening).unwrap());
        let proof =
            prove_lockstep_bits(&packed_bits, &a0, &b0, &c0, &a1, &b1, &c1, &layout, &packed)
                .unwrap();
        verify_lockstep_bits(&a0, &b0, &c0, &a1, &b1, &c1, &layout, &proof, &packed).unwrap();
    }

    #[test]
    fn gated_dual_combines_ring_switch_and_mosaic() {
        use magnetar_pcs::mosaic::PackedSharedPcs;
        use magnetar_proof::RingSwitchPackedBitPcs;

        let rows = [
            (
                0x1000,
                GatedCpuRowInput::Alu {
                    left: 5,
                    right: 3,
                    op: crate::simd_f2::GatedAluOp::Add,
                },
            ),
            (
                0x1004,
                GatedCpuRowInput::Memory {
                    rs1: 0x10,
                    imm: 2,
                    value: 0x34,
                    is_mem: true,
                },
            ),
        ];
        let pcs = PackedSharedPcs::new(100, Vec::new(), Vec::new(), Vec::new()).unwrap();
        let backend = RingSwitchPackedBitPcs::new(pcs);
        let (proof, layout) = prove_gated_dual_batch_bits(8, &rows, &backend).unwrap();
        verify_gated_dual_batch_bits(8, &rows, &proof, &layout, &backend).unwrap();
    }

    #[test]
    fn gated_dual_uses_mosaic_pcs_adapter() {
        use magnetar_pcs::mosaic::PackedSharedPcs;
        use magnetar_proof::DirectBitPcs;

        let rows = [
            (
                0x1000,
                GatedCpuRowInput::Alu {
                    left: 5,
                    right: 3,
                    op: crate::simd_f2::GatedAluOp::Add,
                },
            ),
            (
                0x1004,
                GatedCpuRowInput::Memory {
                    rs1: 0x10,
                    imm: 2,
                    value: 0x34,
                    is_mem: true,
                },
            ),
        ];
        let pcs = PackedSharedPcs::new(100, Vec::new(), Vec::new(), Vec::new()).unwrap();
        let backend = DirectBitPcs::new(pcs);
        let (proof, layout) = prove_gated_dual_batch_bits(8, &rows, &backend).unwrap();
        verify_gated_dual_batch_bits(8, &rows, &proof, &layout, &backend).unwrap();
    }

    #[test]
    fn gated_dual_binds_public_pc_statement() {
        use magnetar_proof::DirectBitPcs;

        let rows = [
            (
                0x1000,
                GatedCpuRowInput::Alu {
                    left: 5,
                    right: 3,
                    op: crate::simd_f2::GatedAluOp::Add,
                },
            ),
            (
                0x1004,
                GatedCpuRowInput::Alu {
                    left: 7,
                    right: 2,
                    op: crate::simd_f2::GatedAluOp::Xor,
                },
            ),
        ];
        let pcs = P3SharedPcs::new(100, Vec::new(), Vec::new(), Vec::new());
        let direct = DirectBitPcs::new(pcs);
        let (proof, layout) =
            prove_gated_dual_batch_bits_with_pc(8, &rows, &direct, 0x1000, 0x1008).unwrap();
        verify_gated_dual_batch_bits_with_pc(8, &rows, &proof, &layout, &direct, 0x1000, 0x1008)
            .unwrap();
        assert!(verify_gated_dual_batch_bits_with_pc(
            8, &rows, &proof, &layout, &direct, 0x1000, 0x100c,
        )
        .is_err());
    }

    #[test]
    fn alu_branch_sdiv_trace_binds_witness() {
        use magnetar_executor::execute;
        use magnetar_pcs::P3SharedPcs;
        use magnetar_proof::RingSwitchPackedBitPcs;
        use magnetar_spec::{Instruction, MachineConfig, Op, ProgramImage};

        let addi = |rd, imm| {
            Instruction {
                op: Op::Addi,
                rd,
                rs1: 0,
                rs2: 0,
                imm,
                shamt: 0,
            }
            .encode()
        };
        let program = ProgramImage::new(
            0x1000,
            vec![
                addi(1, 32),
                addi(2, 3),
                Instruction {
                    op: Op::Div,
                    rd: 3,
                    rs1: 1,
                    rs2: 2,
                    imm: 0,
                    shamt: 0,
                }
                .encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        );
        let trace = execute(
            &program,
            MachineConfig {
                entry: 0x1000,
                rom_base: 0x1000,
                ram_base: 0x1000_0000,
                ram_size: 0x40,
                stack_top: 0x1000_0040,
                max_cycles: 100,
            },
        )
        .unwrap();
        let backend =
            RingSwitchPackedBitPcs::new(P3SharedPcs::new(100, Vec::new(), Vec::new(), Vec::new()));
        let (proof, layout) = prove_alu_branch_trace(&trace, 64, &backend).unwrap();
        verify_alu_branch_trace(&trace, &proof, &layout, 64, &backend).unwrap();
    }

    #[test]
    fn alu_branch_div_trace_binds_witness() {
        use magnetar_executor::execute;
        use magnetar_pcs::P3SharedPcs;
        use magnetar_proof::RingSwitchPackedBitPcs;
        use magnetar_spec::{Instruction, MachineConfig, Op, ProgramImage};

        let addi = |rd, imm| {
            Instruction {
                op: Op::Addi,
                rd,
                rs1: 0,
                rs2: 0,
                imm,
                shamt: 0,
            }
            .encode()
        };
        let program = ProgramImage::new(
            0x1000,
            vec![
                addi(1, 96),
                addi(2, 3),
                Instruction {
                    op: Op::Divu,
                    rd: 3,
                    rs1: 1,
                    rs2: 2,
                    imm: 0,
                    shamt: 0,
                }
                .encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        );
        let trace = execute(
            &program,
            MachineConfig {
                entry: 0x1000,
                rom_base: 0x1000,
                ram_base: 0x1000_0000,
                ram_size: 0x40,
                stack_top: 0x1000_0040,
                max_cycles: 100,
            },
        )
        .unwrap();
        let backend =
            RingSwitchPackedBitPcs::new(P3SharedPcs::new(100, Vec::new(), Vec::new(), Vec::new()));
        let (proof, layout) = prove_alu_branch_trace(&trace, 64, &backend).unwrap();
        verify_alu_branch_trace(&trace, &proof, &layout, 64, &backend).unwrap();
    }

    #[test]
    fn alu_branch_mul_trace_binds_witness() {
        use magnetar_executor::execute;
        use magnetar_pcs::P3SharedPcs;
        use magnetar_proof::RingSwitchPackedBitPcs;
        use magnetar_spec::{Instruction, MachineConfig, Op, ProgramImage};

        let addi = |rd, imm| {
            Instruction {
                op: Op::Addi,
                rd,
                rs1: 0,
                rs2: 0,
                imm,
                shamt: 0,
            }
            .encode()
        };
        let program = ProgramImage::new(
            0x1000,
            vec![
                addi(1, 5),
                addi(2, 3),
                Instruction {
                    op: Op::Mul,
                    rd: 3,
                    rs1: 1,
                    rs2: 2,
                    imm: 0,
                    shamt: 0,
                }
                .encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        );
        let trace = execute(
            &program,
            MachineConfig {
                entry: 0x1000,
                rom_base: 0x1000,
                ram_base: 0x1000_0000,
                ram_size: 0x40,
                stack_top: 0x1000_0040,
                max_cycles: 100,
            },
        )
        .unwrap();
        let backend =
            RingSwitchPackedBitPcs::new(P3SharedPcs::new(100, Vec::new(), Vec::new(), Vec::new()));
        let (proof, layout) = prove_alu_branch_trace(&trace, 64, &backend).unwrap();
        verify_alu_branch_trace(&trace, &proof, &layout, 64, &backend).unwrap();
    }

    #[test]
    fn alu_branch_shift_trace_binds_witness() {
        use magnetar_executor::execute;
        use magnetar_pcs::P3SharedPcs;
        use magnetar_proof::RingSwitchPackedBitPcs;
        use magnetar_spec::{Instruction, MachineConfig, Op, ProgramImage};

        let program = ProgramImage::new(
            0x1000,
            vec![
                Instruction {
                    op: Op::Lui,
                    rd: 1,
                    rs1: 0,
                    rs2: 0,
                    imm: 0x10,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Slli,
                    rd: 1,
                    rs1: 1,
                    rs2: 0,
                    imm: 0,
                    shamt: 2,
                }
                .encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        );
        let trace = execute(
            &program,
            MachineConfig {
                entry: 0x1000,
                rom_base: 0x1000,
                ram_base: 0x1000_0000,
                ram_size: 0x40,
                stack_top: 0x1000_0040,
                max_cycles: 100,
            },
        )
        .unwrap();
        let backend =
            RingSwitchPackedBitPcs::new(P3SharedPcs::new(100, Vec::new(), Vec::new(), Vec::new()));
        let (proof, layout) = prove_alu_branch_trace(&trace, 64, &backend).unwrap();
        verify_alu_branch_trace(&trace, &proof, &layout, 64, &backend).unwrap();
    }

    #[test]
    fn alu_branch_mem_trace_binds_witness() {
        use magnetar_executor::execute;
        use magnetar_pcs::P3SharedPcs;
        use magnetar_proof::RingSwitchPackedBitPcs;
        use magnetar_spec::{Instruction, MachineConfig, Op, ProgramImage};

        let program = ProgramImage::new(
            0x1000,
            vec![
                Instruction {
                    op: Op::Lui,
                    rd: 20,
                    rs1: 0,
                    rs2: 0,
                    imm: 0x1000_0000,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Lw,
                    rd: 6,
                    rs1: 20,
                    rs2: 0,
                    imm: 2,
                    shamt: 0,
                }
                .encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        );
        let trace = execute(
            &program,
            MachineConfig {
                entry: 0x1000,
                rom_base: 0x1000,
                ram_base: 0x1000_0000,
                ram_size: 0x40,
                stack_top: 0x1000_0040,
                max_cycles: 100,
            },
        )
        .unwrap();
        let backend =
            RingSwitchPackedBitPcs::new(P3SharedPcs::new(100, Vec::new(), Vec::new(), Vec::new()));
        let (proof, layout) = prove_alu_branch_trace(&trace, 64, &backend).unwrap();
        verify_alu_branch_trace(&trace, &proof, &layout, 64, &backend).unwrap();
    }

    #[test]
    fn mixed_trace_component_mask_tracks_used_ops() {
        use magnetar_executor::execute;
        use magnetar_spec::{Instruction, MachineConfig, Op, ProgramImage};

        let config = MachineConfig {
            entry: 0x1000,
            rom_base: 0x1000,
            ram_base: 0x1000_0000,
            ram_size: 0x40,
            stack_top: 0x1000_0040,
            max_cycles: 100,
        };
        let alu_program = ProgramImage::new(
            0x1000,
            vec![
                Instruction {
                    op: Op::Addi,
                    rd: 1,
                    rs1: 0,
                    rs2: 0,
                    imm: 7,
                    shamt: 0,
                }
                .encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        );
        let alu_trace = execute(&alu_program, config.clone()).unwrap();
        assert_eq!(
            mixed_trace_component_mask(&alu_trace, 8).unwrap(),
            MIXED_ALU | MIXED_BRANCH
        );

        let mem_program = ProgramImage::new(
            0x1000,
            vec![
                Instruction {
                    op: Op::Lui,
                    rd: 20,
                    rs1: 0,
                    rs2: 0,
                    imm: 0x1000_0000,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Lw,
                    rd: 6,
                    rs1: 20,
                    rs2: 0,
                    imm: 2,
                    shamt: 0,
                }
                .encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        );
        let mem_trace = execute(&mem_program, config).unwrap();
        assert_eq!(
            mixed_trace_component_mask(&mem_trace, 8).unwrap(),
            MIXED_ALU | MIXED_MEMORY | MIXED_BRANCH
        );
    }

    #[test]
    fn dynamic_compressed_witness_satisfies_relation() {
        use magnetar_executor::execute;
        use magnetar_spec::{Instruction, MachineConfig, Op, ProgramImage};
        let trace = execute(
            &ProgramImage::new(
                0x1000,
                vec![0x008d_4095, Instruction::new(Op::Ecall).encode()],
            ),
            MachineConfig {
                entry: 0x1000,
                rom_base: 0x1000,
                ram_base: 0x1000_0000,
                ram_size: 0x40,
                stack_top: 0x1000_0040,
                max_cycles: 100,
            },
        )
        .unwrap();
        let rows = mixed_alu_branch_rows_from_trace_dynamic(&trace, 64).unwrap();
        let mask = mixed_rows_component_mask(&rows);
        let original = DynamicMixedRow::build(mask, 64).unwrap();
        let cycles = rows.len().next_power_of_two().max(2);
        let final_pc = trace.final_state.pc;
        for cycle in 0..cycles {
            let (pc, mut input) = if cycle < rows.len() {
                rows[cycle]
            } else {
                (final_pc, dynamic_padding_input(mask, final_pc))
            };
            if cycle + 1 == rows.len() && final_pc == pc && mask & MIXED_JUMP == 0 {
                input = MixedAluBranchInput::Fetch {
                    left: 0,
                    right: 0,
                    imm: 0,
                    kind: crate::branch_row::BranchKind::Beq,
                };
            }
            let correction = row_pc_correction(trace.rows.get(cycle), &input);
            let bits = original.witness_at(pc, &input, correction).unwrap();
            if !original.relation.check(&bits) {
                let parity = |terms: &[usize]| {
                    terms.iter().filter(|term| bits[**term]).count() % 2 == 1
                };
                for (index, row) in original.relation.rows.iter().enumerate() {
                    let a = parity(&row.a);
                    let b = parity(&row.b);
                    let c = parity(&row.c);
                    if (a && b) != c {
                        eprintln!(
                            "row {index} a={:?} b={:?} c={:?} pc={pc:#x} corr={correction}",
                            row.a, row.b, row.c
                        );
                        eprintln!(
                            "num_vars={} pc={:?} next={:?} raw={:?} corr_var={:?}",
                            original.relation.num_vars,
                            original.pc,
                            original.next_pc,
                            original.raw_next,
                            original.pc_correction
                        );
                        break;
                    }
                }
                panic!(
                    "compressed row {cycle} correction={correction} pc={pc:#x} input_kind={}",
                    input.kind()
                );
            }
        }
    }

    #[test]
    fn dynamic_jump_witness_satisfies_relation() {
        use magnetar_executor::execute;
        use magnetar_spec::{Instruction, MachineConfig, Op, ProgramImage};
        let trace = execute(
            &ProgramImage::new(
                0x1000,
                vec![
                    Instruction {
                        op: Op::Jal,
                        rd: 1,
                        rs1: 0,
                        rs2: 0,
                        imm: 8,
                        shamt: 0,
                    }
                    .encode(),
                    Instruction {
                        op: Op::Addi,
                        rd: 2,
                        rs1: 0,
                        rs2: 0,
                        imm: 1,
                        shamt: 0,
                    }
                    .encode(),
                    Instruction::new(Op::Ecall).encode(),
                ],
            ),
            MachineConfig {
                entry: 0x1000,
                rom_base: 0x1000,
                ram_base: 0x1000_0000,
                ram_size: 0x40,
                stack_top: 0x1000_0040,
                max_cycles: 100,
            },
        )
        .unwrap();
        let rows = mixed_alu_branch_rows_from_trace(&trace, 64).unwrap();
        let mask = mixed_rows_component_mask(&rows);
        let original = DynamicMixedRow::build(mask, 64).unwrap();
        for (pc, input) in rows {
            let bits = original.witness_at(pc, &input, false).unwrap();
            if !original.relation.check(&bits) {
                let parity =
                    |terms: &[usize]| terms.iter().filter(|term| bits[**term]).count() % 2 == 1;
                for (index, row) in original.relation.rows.iter().enumerate() {
                    let a = parity(&row.a);
                    let b = parity(&row.b);
                    let c = parity(&row.c);
                    if (a && b) != c {
                        eprintln!(
                            "fail row {index} a={:?} b={:?} c={:?} pc={pc:#x}",
                            row.a, row.b, row.c
                        );
                        break;
                    }
                }
                eprintln!(
                    "num_vars={} offsets={:?} pc={:?} next={:?} selectors={:?}",
                    original.relation.num_vars,
                    original.offsets,
                    original.pc,
                    original.next_pc,
                    original.selectors
                );
                panic!("dynamic jump row relation mask={mask}");
            }
        }
    }

    #[test]
    fn jump_relation_check() {
        let row = JumpPcRow::new(8);
        let active = row.witness_at(0x1000, 0x1008);
        assert!(row.relation.check(&active), "active jump relation");
        let inactive = row.witness_bits(0, 0);
        assert!(row.relation.check(&inactive), "inactive jump relation");
    }

    #[test]
    fn small_alu_branch_mem_trace_binds_witness() {
        use magnetar_executor::execute;
        use magnetar_pcs::P3SharedPcs;
        use magnetar_proof::RingSwitchPackedBitPcs;
        use magnetar_spec::{Instruction, MachineConfig, Op, ProgramImage};

        let program = ProgramImage::new(
            0x1000,
            vec![
                Instruction {
                    op: Op::Lui,
                    rd: 20,
                    rs1: 0,
                    rs2: 0,
                    imm: 0x1000_0000,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Lw,
                    rd: 6,
                    rs1: 20,
                    rs2: 0,
                    imm: 2,
                    shamt: 0,
                }
                .encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        );
        let trace = execute(
            &program,
            MachineConfig {
                entry: 0x1000,
                rom_base: 0x1000,
                ram_base: 0x1000_0000,
                ram_size: 0x40,
                stack_top: 0x1000_0040,
                max_cycles: 100,
            },
        )
        .unwrap();
        let backend =
            RingSwitchPackedBitPcs::new(P3SharedPcs::new(100, Vec::new(), Vec::new(), Vec::new()));
        let (proof, layout) = prove_small_alu_branch_trace(&trace, 64, &backend).unwrap();
        verify_small_alu_branch_trace(&trace, &proof, &layout, 64, &backend).unwrap();
    }

    #[test]
    fn small_alu_branch_rejects_shift_trace() {
        use magnetar_executor::execute;
        use magnetar_pcs::P3SharedPcs;
        use magnetar_proof::RingSwitchPackedBitPcs;
        use magnetar_spec::{Instruction, MachineConfig, Op, ProgramImage};

        let program = ProgramImage::new(
            0x1000,
            vec![
                Instruction {
                    op: Op::Lui,
                    rd: 1,
                    rs1: 0,
                    rs2: 0,
                    imm: 0x10,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Slli,
                    rd: 1,
                    rs1: 1,
                    rs2: 0,
                    imm: 0,
                    shamt: 2,
                }
                .encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        );
        let trace = execute(
            &program,
            MachineConfig {
                entry: 0x1000,
                rom_base: 0x1000,
                ram_base: 0x1000_0000,
                ram_size: 0x40,
                stack_top: 0x1000_0040,
                max_cycles: 100,
            },
        )
        .unwrap();
        let backend =
            RingSwitchPackedBitPcs::new(P3SharedPcs::new(100, Vec::new(), Vec::new(), Vec::new()));
        assert!(prove_small_alu_branch_trace(&trace, 64, &backend).is_err());
    }

    #[test]
    fn alu_branch_trace_binds_witness() {
        use magnetar_executor::execute;
        use magnetar_pcs::P3SharedPcs;
        use magnetar_proof::RingSwitchPackedBitPcs;
        use magnetar_spec::{Instruction, MachineConfig, Op, ProgramImage};

        let program = ProgramImage::new(
            0x1000,
            vec![
                Instruction {
                    op: Op::Addi,
                    rd: 1,
                    rs1: 0,
                    rs2: 0,
                    imm: 11,
                    shamt: 0,
                }
                .encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        );
        let trace = execute(
            &program,
            MachineConfig {
                entry: 0x1000,
                rom_base: 0x1000,
                ram_base: 0x1000_0000,
                ram_size: 0x40,
                stack_top: 0x1000_0040,
                max_cycles: 100,
            },
        )
        .unwrap();
        let backend =
            RingSwitchPackedBitPcs::new(P3SharedPcs::new(100, Vec::new(), Vec::new(), Vec::new()));
        for row in &trace.rows {
            eprintln!(
                "row pc={:x} micro={:?} op={}",
                row.pc,
                row.micro_op,
                row.instruction.op.name()
            );
        }
        eprintln!("final pc={:x}", trace.final_state.pc);
        let (proof, layout) = prove_alu_branch_trace(&trace, 64, &backend).unwrap();
        verify_alu_branch_trace(&trace, &proof, &layout, 64, &backend).unwrap();
    }

    #[test]
    fn alu_branch_pc_batch_round_trips() {
        use magnetar_pcs::P3SharedPcs;
        use magnetar_proof::RingSwitchPackedBitPcs;

        let backend =
            RingSwitchPackedBitPcs::new(P3SharedPcs::new(100, Vec::new(), Vec::new(), Vec::new()));
        let initial = 0x1000;
        let final_pc = initial + 4 * 16;
        let (proof, layout) =
            prove_alu_branch_pc_batch_bits(8, 16, initial, final_pc, &backend).unwrap();
        verify_alu_branch_pc_batch_bits(8, 16, initial, final_pc, &proof, &layout, &backend)
            .unwrap();
    }

    #[test]
    fn branch_pc_batch_round_trips() {
        use magnetar_pcs::P3SharedPcs;
        use magnetar_proof::RingSwitchPackedBitPcs;

        let backend =
            RingSwitchPackedBitPcs::new(P3SharedPcs::new(100, Vec::new(), Vec::new(), Vec::new()));
        let initial = 0x1000;
        let final_pc = initial + 8 * 16;
        let (proof, layout) =
            prove_branch_pc_batch_bits(8, 16, initial, final_pc, &backend).unwrap();
        verify_branch_pc_batch_bits(8, 16, initial, final_pc, &proof, &layout, &backend).unwrap();
    }

    #[test]
    fn sdiv_pc_batch_round_trips() {
        use magnetar_pcs::P3SharedPcs;
        use magnetar_proof::RingSwitchPackedBitPcs;

        let backend =
            RingSwitchPackedBitPcs::new(P3SharedPcs::new(100, Vec::new(), Vec::new(), Vec::new()));
        let initial = 0x1000;
        let final_pc = initial + 4 * 16;
        let (proof, layout) = prove_sdiv_pc_batch_bits(8, 16, initial, final_pc, &backend).unwrap();
        verify_sdiv_pc_batch_bits(8, 16, initial, final_pc, &proof, &layout, &backend).unwrap();
    }

    #[test]
    fn div_pc_batch_round_trips() {
        use magnetar_pcs::P3SharedPcs;
        use magnetar_proof::RingSwitchPackedBitPcs;

        let backend =
            RingSwitchPackedBitPcs::new(P3SharedPcs::new(100, Vec::new(), Vec::new(), Vec::new()));
        let initial = 0x1000;
        let final_pc = initial + 4 * 16;
        let (proof, layout) = prove_div_pc_batch_bits(8, 16, initial, final_pc, &backend).unwrap();
        verify_div_pc_batch_bits(8, 16, initial, final_pc, &proof, &layout, &backend).unwrap();
    }

    #[test]
    fn mem_pc_batch_round_trips() {
        use magnetar_pcs::P3SharedPcs;
        use magnetar_proof::RingSwitchPackedBitPcs;

        let backend =
            RingSwitchPackedBitPcs::new(P3SharedPcs::new(100, Vec::new(), Vec::new(), Vec::new()));
        let initial = 0x1000;
        let final_pc = initial + 4 * 16;
        let (proof, layout) = prove_mem_pc_batch_bits(8, 16, initial, final_pc, &backend).unwrap();
        verify_mem_pc_batch_bits(8, 16, initial, final_pc, &proof, &layout, &backend).unwrap();
        assert!(
            verify_mem_pc_batch_bits(8, 16, initial, final_pc + 4, &proof, &layout, &backend)
                .is_err()
        );
    }

    #[test]
    fn mul_pc_batch_round_trips() {
        use magnetar_pcs::P3SharedPcs;
        use magnetar_proof::RingSwitchPackedBitPcs;

        let backend =
            RingSwitchPackedBitPcs::new(P3SharedPcs::new(100, Vec::new(), Vec::new(), Vec::new()));
        let initial = 0x1000;
        let final_pc = initial + 4 * 16;
        let (proof, layout) = prove_mul_pc_batch_bits(8, 16, initial, final_pc, &backend).unwrap();
        verify_mul_pc_batch_bits(8, 16, initial, final_pc, &proof, &layout, &backend).unwrap();
        assert!(
            verify_mul_pc_batch_bits(8, 16, initial, final_pc + 4, &proof, &layout, &backend)
                .is_err()
        );
    }

    #[test]
    fn shift_pc_batch_round_trips() {
        use magnetar_pcs::P3SharedPcs;
        use magnetar_proof::RingSwitchPackedBitPcs;

        let backend =
            RingSwitchPackedBitPcs::new(P3SharedPcs::new(100, Vec::new(), Vec::new(), Vec::new()));
        let initial = 0x1000;
        let final_pc = initial + 4 * 16;
        let (proof, layout) =
            prove_shift_pc_batch_bits(8, 16, initial, final_pc, &backend).unwrap();
        verify_shift_pc_batch_bits(8, 16, initial, final_pc, &proof, &layout, &backend).unwrap();
        assert!(verify_shift_pc_batch_bits(
            8,
            16,
            initial,
            final_pc + 4,
            &proof,
            &layout,
            &backend
        )
        .is_err());
    }

    #[test]
    fn selected_pc_virtual_specs_partition_their_layouts() {
        let batches = [
            alu_pc_virtual_specs(8, 16),
            shift_pc_virtual_specs(8, 16),
            mem_pc_virtual_specs(8, 16),
            mul_pc_virtual_specs(8, 16),
            div_pc_virtual_specs(8, 16),
            branch_pc_virtual_specs(8, 16),
        ];
        for specs in batches {
            let specs = specs.unwrap();
            let mut ranges = specs
                .iter()
                .flat_map(|spec| spec.sources.iter().copied())
                .collect::<Vec<_>>();
            ranges.sort_by_key(|(start, _)| *start);
            let mut cursor = 0usize;
            for (start, len) in ranges {
                assert_eq!(start, cursor);
                assert!(len > 0);
                cursor += len;
            }
            assert!(cursor > 0);
        }
    }

    #[test]
    fn alu_pc_virtual_specs_partition_the_layout() {
        let specs = alu_pc_virtual_specs(8, 16).unwrap();
        let mut ranges = specs
            .iter()
            .flat_map(|spec| spec.sources.iter().copied())
            .collect::<Vec<_>>();
        ranges.sort_by_key(|(start, _)| *start);
        let mut cursor = 0usize;
        for (start, len) in ranges {
            assert_eq!(start, cursor);
            assert!(len > 0);
            cursor += len;
        }
        assert!(cursor > 0);
    }

    #[test]
    fn selected_pc_segmented_batches_round_trip() {
        use magnetar_pcs::P3SharedPcs;
        use magnetar_proof::RingSwitchPackedBitPcs;

        let backend =
            RingSwitchPackedBitPcs::new(P3SharedPcs::new(100, Vec::new(), Vec::new(), Vec::new()));
        let initial = 0x1000;
        let final_pc = initial + 4 * 16;
        let (proof, layout) =
            prove_shift_pc_segmented_batch_bits(8, 16, initial, final_pc, &backend).unwrap();
        assert!(layout.segments.len() > 2);
        verify_shift_pc_segmented_batch_bits(8, 16, initial, final_pc, &proof, &layout, &backend)
            .unwrap();

        let (proof, layout) =
            prove_mem_pc_segmented_batch_bits(8, 16, initial, final_pc, &backend).unwrap();
        assert!(layout.segments.len() > 2);
        verify_mem_pc_segmented_batch_bits(8, 16, initial, final_pc, &proof, &layout, &backend)
            .unwrap();

        let branch_final = initial + 8 * 16;
        let (proof, layout) =
            prove_branch_pc_segmented_batch_bits(8, 16, initial, branch_final, &backend).unwrap();
        assert!(layout.segments.len() > 2);
        verify_branch_pc_segmented_batch_bits(
            8,
            16,
            initial,
            branch_final,
            &proof,
            &layout,
            &backend,
        )
        .unwrap();
    }

    #[test]
    fn selected_cpu_claims_round_trip() {
        use magnetar_pcs::P3SharedPcs;
        use magnetar_proof::RingSwitchPackedBitPcs;

        let backend =
            RingSwitchPackedBitPcs::new(P3SharedPcs::new(100, Vec::new(), Vec::new(), Vec::new()));
        let initial = 0x1000;
        let final_pc = initial + 4 * 16;
        let claims =
            prove_selected_cpu_claims(SelectedOp::Alu, 64, 16, initial, final_pc, &backend).unwrap();
        assert_eq!(claims.segments.len(), claims.layout.segments.len());
        verify_selected_cpu_claims(&claims, &backend).unwrap();
        let bytes = bincode::serialize(&claims).unwrap();
        let decoded: SelectedCpuClaims<_, _> = bincode::deserialize(&bytes).unwrap();
        verify_selected_cpu_claims(&decoded, &backend).unwrap();
    }

    #[test]
    fn segmented_claims_route_by_owner() {
        use magnetar_pcs::P3SharedPcs;
        use magnetar_proof::RingSwitchPackedBitPcs;

        let backend =
            RingSwitchPackedBitPcs::new(P3SharedPcs::new(100, Vec::new(), Vec::new(), Vec::new()));
        let initial = 0x1000;
        let final_pc = initial + 4 * 16;
        let (proof, layout) =
            prove_alu_pc_segmented_batch_bits(8, 16, initial, final_pc, &backend).unwrap();
        let claims = selected_segment_claims(&layout, &proof).unwrap();
        assert_eq!(claims.len(), layout.segments.len());
        assert!(claims.iter().any(|claim| claim.owner == SegmentOwner::Pcs));
        assert!(claims.iter().any(|claim| claim.owner == SegmentOwner::Cpu));
        let pc_claims = selected_claim_values_by_owner(&layout, &proof, SegmentOwner::Pcs).unwrap();
        assert_eq!(
            pc_claims.len(),
            layout
                .segments
                .iter()
                .filter(|segment| segment.owner == SegmentOwner::Pcs)
                .count()
        );
    }

    #[test]
    fn alu_pc_segmented_batch_round_trips() {
        use magnetar_pcs::P3SharedPcs;
        use magnetar_proof::RingSwitchPackedBitPcs;

        let backend =
            RingSwitchPackedBitPcs::new(P3SharedPcs::new(100, Vec::new(), Vec::new(), Vec::new()));
        let initial = 0x1000;
        let final_pc = initial + 4 * 16;
        let (proof, layout) =
            prove_alu_pc_segmented_batch_bits(8, 16, initial, final_pc, &backend).unwrap();
        assert!(layout.segments.len() > 2);
        verify_alu_pc_segmented_batch_bits(8, 16, initial, final_pc, &proof, &layout, &backend)
            .unwrap();
    }

    #[test]
    fn alu_pc_batch_round_trips() {
        use magnetar_pcs::P3SharedPcs;
        use magnetar_proof::RingSwitchPackedBitPcs;

        let backend =
            RingSwitchPackedBitPcs::new(P3SharedPcs::new(100, Vec::new(), Vec::new(), Vec::new()));
        let initial = 0x1000;
        let final_pc = initial + 4 * 16;
        let (proof, layout) = prove_alu_pc_batch_bits(8, 16, initial, final_pc, &backend).unwrap();
        verify_alu_pc_batch_bits(8, 16, initial, final_pc, &proof, &layout, &backend).unwrap();
        assert!(
            verify_alu_pc_batch_bits(8, 16, initial, final_pc + 4, &proof, &layout, &backend)
                .is_err()
        );
    }

    #[test]
    fn alu_only_batch_round_trips() {
        use magnetar_pcs::P3SharedPcs;
        use magnetar_proof::RingSwitchPackedBitPcs;

        let backend =
            RingSwitchPackedBitPcs::new(P3SharedPcs::new(100, Vec::new(), Vec::new(), Vec::new()));
        let (proof, layout) = prove_alu_only_batch_bits(8, 16, &backend).unwrap();
        verify_alu_only_batch_bits(8, 16, &proof, &layout, &backend).unwrap();
    }

    #[test]
    fn gated_dual_batch_runs_with_both_backends_on_q2_q4_q8() {
        use magnetar_proof::{DirectBitPcs, RingSwitchPackedBitPcs};

        for cycles in [2usize, 4, 8] {
            let rows = (0..cycles)
                .map(|index| {
                    (
                        0x1000 + 4 * index as u64,
                        if index % 5 == 4 {
                            GatedCpuRowInput::Shift {
                                left: 0x12 + index as u64,
                                shamt: 2,
                                kind: crate::simd_f2::BitShiftKind::Sll,
                            }
                        } else {
                            GatedCpuRowInput::Alu {
                                left: 0x12 + index as u64,
                                right: 0x34 + index as u64,
                                op: match index % 4 {
                                    0 => crate::simd_f2::GatedAluOp::Add,
                                    1 => crate::simd_f2::GatedAluOp::Sub,
                                    2 => crate::simd_f2::GatedAluOp::Sltu,
                                    _ => crate::simd_f2::GatedAluOp::Slt,
                                },
                            }
                        },
                    )
                })
                .collect::<Vec<_>>();
            let pcs = P3SharedPcs::new(100, Vec::new(), Vec::new(), Vec::new());
            let direct = DirectBitPcs::new(pcs.clone());
            let (proof, layout) = prove_gated_dual_batch_bits(8, &rows, &direct).unwrap();
            verify_gated_dual_batch_bits(8, &rows, &proof, &layout, &direct).unwrap();

            let ring = RingSwitchPackedBitPcs::new(pcs);
            let (proof, layout) = prove_gated_dual_batch_bits(8, &rows, &ring).unwrap();
            verify_gated_dual_batch_bits(8, &rows, &proof, &layout, &ring).unwrap();
        }
    }

    #[test]
    fn gated_dual_ring_switch_handles_width8() {
        use magnetar_proof::spartan::MatrixPart;
        use magnetar_proof::{
            prove_lockstep_bits, verify_lockstep_bits, RingSwitchPackedBitPcs, SparseMatrix,
        };

        let row = GatedCpuRow::new(8);
        let bits = row.alu_witness_at(0x1004, 5, 3, crate::simd_f2::GatedAluOp::Add);
        let base_cols = (row.relation.num_vars + 1).next_power_of_two();
        let mut packed_bits = vec![false; base_cols];
        packed_bits[..bits.len()].copy_from_slice(&bits);
        let s1 = row.relation.to_system();
        let mut s2 = row.packed_companion_system();
        for _ in s2.constraints.len()..s1.constraints.len() {
            s2.add_constraint(
                magnetar_constraint::Expr::constant(0u64),
                magnetar_constraint::Expr::constant(1u64),
                magnetar_constraint::Expr::constant(0u64),
            );
        }
        let a0 = SparseMatrix::from_system(&s1, MatrixPart::A).unwrap();
        let b0 = SparseMatrix::from_system(&s1, MatrixPart::B).unwrap();
        let c0 = SparseMatrix::from_system(&s1, MatrixPart::C).unwrap();
        let a1 = SparseMatrix::from_system(&s2, MatrixPart::A).unwrap();
        let b1 = SparseMatrix::from_system(&s2, MatrixPart::B).unwrap();
        let c1 = SparseMatrix::from_system(&s2, MatrixPart::C).unwrap();
        let layout = segment_layout(base_cols).unwrap();
        let pcs = P3SharedPcs::new(100, Vec::new(), Vec::new(), Vec::new());
        let backend = RingSwitchPackedBitPcs::new(pcs);
        let proof = prove_lockstep_bits(
            &packed_bits,
            &a0,
            &b0,
            &c0,
            &a1,
            &b1,
            &c1,
            &layout,
            &backend,
        )
        .unwrap();
        verify_lockstep_bits(&a0, &b0, &c0, &a1, &b1, &c1, &layout, &proof, &backend).unwrap();
    }

    #[test]
    fn gated_dual_revealing_backend_handles_width8() {
        use magnetar_proof::spartan::MatrixPart;
        use magnetar_proof::{
            prove_lockstep_bits, verify_lockstep_bits, RevealingPackedBitPcs, SparseMatrix,
        };

        let row = GatedCpuRow::new(8);
        let bits = row.alu_witness_at(0x1004, 5, 3, crate::simd_f2::GatedAluOp::Add);
        let base_cols = (row.relation.num_vars + 1).next_power_of_two();
        let mut packed_bits = vec![false; base_cols];
        packed_bits[..bits.len()].copy_from_slice(&bits);
        let s1 = row.relation.to_system();
        let mut s2 = row.packed_companion_system();
        for _ in s2.constraints.len()..s1.constraints.len() {
            s2.add_constraint(
                magnetar_constraint::Expr::constant(0u64),
                magnetar_constraint::Expr::constant(1u64),
                magnetar_constraint::Expr::constant(0u64),
            );
        }
        let a0 = SparseMatrix::from_system(&s1, MatrixPart::A).unwrap();
        let b0 = SparseMatrix::from_system(&s1, MatrixPart::B).unwrap();
        let c0 = SparseMatrix::from_system(&s1, MatrixPart::C).unwrap();
        let a1 = SparseMatrix::from_system(&s2, MatrixPart::A).unwrap();
        let b1 = SparseMatrix::from_system(&s2, MatrixPart::B).unwrap();
        let c1 = SparseMatrix::from_system(&s2, MatrixPart::C).unwrap();
        let layout = segment_layout(base_cols).unwrap();
        let pcs = P3SharedPcs::new(100, Vec::new(), Vec::new(), Vec::new());
        let backend = RevealingPackedBitPcs::new(pcs);
        let proof = prove_lockstep_bits(
            &packed_bits,
            &a0,
            &b0,
            &c0,
            &a1,
            &b1,
            &c1,
            &layout,
            &backend,
        )
        .unwrap();
        verify_lockstep_bits(&a0, &b0, &c0, &a1, &b1, &c1, &layout, &proof, &backend).unwrap();
    }

    #[test]
    fn gated_dual_batch_runs_in_lockstep() {
        let rows = [
            (
                0x1000,
                GatedCpuRowInput::Alu {
                    left: 5,
                    right: 3,
                    op: crate::simd_f2::GatedAluOp::Add,
                },
            ),
            (
                0x1004,
                GatedCpuRowInput::Memory {
                    rs1: 0x10,
                    imm: 2,
                    value: 0x34,
                    is_mem: true,
                },
            ),
        ];
        let (proof, layout) = prove_gated_dual_batch(8, &rows).expect("prove");
        verify_gated_dual_batch(8, &rows, &proof, &layout).expect("verify");
    }

    #[test]
    fn gated_dual_batch_scales_to_eight_cycles() {
        let rows = (0..8usize)
            .map(|index| {
                (
                    0x1000 + 4 * index as u64,
                    GatedCpuRowInput::Alu {
                        left: 0x12 + index as u64,
                        right: 0x34 + index as u64,
                        op: match index % 4 {
                            0 => crate::simd_f2::GatedAluOp::Add,
                            1 => crate::simd_f2::GatedAluOp::Sub,
                            2 => crate::simd_f2::GatedAluOp::Sltu,
                            _ => crate::simd_f2::GatedAluOp::Slt,
                        },
                    },
                )
            })
            .collect::<Vec<_>>();
        let (proof, layout) = prove_gated_dual_batch(8, &rows).expect("prove");
        verify_gated_dual_batch(8, &rows, &proof, &layout).expect("verify");
    }

    #[test]
    fn dual_shared_batch_runs_in_lockstep() {
        for op in [
            StepOp::Xor,
            StepOp::Add,
            StepOp::Sub,
            StepOp::Sll,
            StepOp::Srl,
            StepOp::Sra,
        ] {
            let (proof, layout) = prove_dual_batch(8, op, 2).expect("prove");
            verify_dual_batch(8, op, 2, &proof, &layout).expect("verify");
        }
    }

    #[test]
    fn f2_sub_parity_and_packed_cpu_run_in_lockstep() {
        let (proof, layout) =
            prove_dual_cpu(8, StepOp::Sub, 0b1010_1010, 0b0000_1100).expect("prove");
        verify_dual_cpu(8, StepOp::Sub, &proof, &layout).expect("verify");
    }

    #[test]
    fn shared_matrix_cpu_claims_verify() {
        use crate::simd_f2::{GatedAluOp, GatedCpuRowInput};
        use magnetar_pcs::P3SharedPcs;
        use magnetar_proof::spartan::prove_lockstep_claims_with_matrices;
        use magnetar_proof::spartan::verify_lockstep_claims_with_matrices;
        use magnetar_proof::Pcs;

        let rows = vec![
            (
                0x1000,
                GatedCpuRowInput::Alu {
                    left: 1,
                    right: 2,
                    op: GatedAluOp::Add,
                },
            ),
            (
                0x1004,
                GatedCpuRowInput::Alu {
                    left: 3,
                    right: 1,
                    op: GatedAluOp::Xor,
                },
            ),
            (
                0x1008,
                GatedCpuRowInput::Alu {
                    left: 5,
                    right: 2,
                    op: GatedAluOp::Sub,
                },
            ),
            (
                0x100c,
                GatedCpuRowInput::Alu {
                    left: 6,
                    right: 3,
                    op: GatedAluOp::And,
                },
            ),
        ];
        let (z, a0, a1, layout) = gated_claim_inputs(8, &rows).unwrap();
        let pcs = P3SharedPcs::new(100, Vec::new(), Vec::new(), Vec::new());
        let commitment = pcs.commit(&z).unwrap();
        let (claims, _ry) = prove_lockstep_claims_with_matrices(
            &z, &a0[0], &a0[1], &a0[2], &a1[0], &a1[1], &a1[2], &layout, &pcs, commitment,
        )
        .unwrap();
        verify_lockstep_claims_with_matrices(
            &a0[0], &a0[1], &a0[2], &a1[0], &a1[1], &a1[2], &layout, &claims, &pcs,
        )
        .unwrap();
    }
}

/// A matrix view over a virtual (padded/gathered) witness layout.
///
/// `mapping[original] = virtual` places each original column in the virtual
/// witness; unused virtual columns are padding.
pub struct ScatterMatrix<M: magnetar_proof::SpartanMatrix> {
    pub inner: M,
    pub mapping: Vec<usize>,
    pub cols: usize,
}

impl<M: magnetar_proof::SpartanMatrix> magnetar_proof::SpartanMatrix for ScatterMatrix<M> {
    fn rows(&self) -> usize {
        self.inner.rows()
    }

    fn cols(&self) -> usize {
        self.cols
    }

    fn mul_vec(&self, z: &[F2_128]) -> Result<Vec<F2_128>, magnetar_proof::SpartanError> {
        let mut original = vec![F2_128::from(0u64); self.mapping.len()];
        for (index, virtual_index) in self.mapping.iter().enumerate() {
            original[index] = z[*virtual_index];
        }
        self.inner.mul_vec(&original)
    }

    fn row_combination(
        &self,
        row_point: &[F2_128],
    ) -> Result<Vec<F2_128>, magnetar_proof::SpartanError> {
        let original = self.inner.row_combination(row_point)?;
        let mut virtual_values = vec![F2_128::from(0u64); self.cols];
        for (index, value) in original.into_iter().enumerate() {
            virtual_values[self.mapping[index]] = value;
        }
        Ok(virtual_values)
    }

    fn eval_mle(
        &self,
        row_point: &[F2_128],
        col_point: &[F2_128],
    ) -> Result<F2_128, magnetar_proof::SpartanError> {
        let values = self.row_combination(row_point)?;
        magnetar_proof::Mle::new(values)
            .and_then(|mle| mle.eval(col_point))
            .map_err(magnetar_proof::SpartanError::Proof)
    }
}

/// Per-row values of the canonical claim column set, laid out column-major.
///
/// This is the polylog claim-table source (`docs/POLYLOG_CLAIM_VERIFIER.md`):
/// the same emission logic as `dynamic_claim_sums_with`, but returning the raw
/// bit of every claimed block column instead of a row-weighted field sum. The
/// returned `slots` are indexed by the position of the block column in
/// `columns` (the canonical claim schema order), so a packed claim table is
/// `slots[slot][row]`.
///
/// The mask/padding rules must match `dynamic_segment_setup` exactly, because
/// the claim table has to agree with the committed selected witness on the
/// claimed columns.
pub(crate) fn dynamic_claim_column_bits(
    trace: &magnetar_spec::Trace,
    width: usize,
) -> Result<(u8, usize, Vec<usize>, Vec<Vec<bool>>), RuntimeError> {
    let claims = trace
        .rows
        .iter()
        .map(crate::trace_claims::TraceClaim::from_row)
        .collect::<Vec<_>>();
    let inputs = mixed_alu_branch_rows_and_flags_from_claims(&claims)
        .ok_or_else(|| RuntimeError::Proof("dynamic claim row decode".into()))?;
    if inputs.len() != claims.len() {
        return Err(RuntimeError::Proof("dynamic claim row count".into()));
    }
    // Mask and cycle count follow `dynamic_segment_setup`.
    let mask_rows = mixed_alu_branch_rows_from_trace_dynamic(trace, width)?;
    let final_pc = trace.final_state.pc;
    let mut mask = mixed_rows_component_mask(&mask_rows);
    if mask_rows.len() < mask_rows.len().next_power_of_two().max(2) {
        mask |= MIXED_BRANCH;
    }
    if mask_rows.last().map(|(pc, _)| *pc) == Some(final_pc) && mask & MIXED_JUMP == 0 {
        mask |= MIXED_BRANCH;
    }
    let matrix_cycles = mask_rows.len().next_power_of_two().max(2);
    let original = DynamicMixedRow::build(mask, width)?;
    let (_, mapping, layout) = segmented_dynamic_row(mask, width, matrix_cycles)?;
    let block_cols = layout.total_bits / matrix_cycles;
    let schema = dynamic_claim_schema_with(&original, &mapping, block_cols, matrix_cycles)?;
    let mut slots = vec![vec![false; matrix_cycles]; schema.columns.len()];
    let mut emitted = vec![false; schema.columns.len()];
    let mut emissions = Vec::new();
    for index in 0..matrix_cycles {
        let (pc, next_pc, instruction_len, input) = if index < claims.len() {
            (
                inputs[index].0,
                claims[index].next_pc,
                claims[index].instruction_len,
                inputs[index].1,
            )
        } else {
            (final_pc, final_pc, 4, dynamic_padding_input(mask, final_pc))
        };
        claim_emission(
            &original,
            &mapping,
            &input,
            pc,
            next_pc,
            instruction_len,
            &mut emissions,
        );
        for &(column, value) in &emissions {
            let slot = schema.slot_of[column] as usize;
            if slot == u32::MAX as usize {
                continue;
            }
            if emitted[slot] && slots[slot][index] != value {
                return Err(RuntimeError::Proof(
                    "dynamic claim column emitted twice with different values".into(),
                ));
            }
            emitted[slot] = true;
            slots[slot][index] = value;
        }
        // Reset the per-row duplicate detection for the next row.
        emitted.fill(false);
    }
    Ok((mask, matrix_cycles, schema.columns, slots))
}

/// Frame columns of the canonical claim schema (block-column ids of pc,
/// next_pc, the constant one and the pc-correction flag) plus the block-column
/// mapping they were derived through. Used by the committed-Shout claim
/// relations (M4a) to locate pc bits inside the claim-table slot layout.
pub(crate) fn dynamic_claim_frame_columns(
    mask: u8,
    width: usize,
    matrix_cycles: usize,
) -> Result<(Vec<usize>, Vec<usize>, usize, usize), RuntimeError> {
    let original = DynamicMixedRow::build(mask, width)?;
    let (_, mapping, _) = segmented_dynamic_row(mask, width, matrix_cycles)?;
    let pc = original
        .pc
        .iter()
        .map(|var| mapping[*var])
        .collect::<Vec<_>>();
    let next_pc = original
        .next_pc
        .iter()
        .map(|var| mapping[*var])
        .collect::<Vec<_>>();
    Ok((
        pc,
        next_pc,
        mapping[original.one],
        mapping[original.pc_correction],
    ))
}

#[cfg(test)]
mod virtual_spec_tests {
    use super::*;
    use magnetar_executor::execute;
    use magnetar_spec::{Instruction, MachineConfig, Op, ProgramImage};

    fn config() -> MachineConfig {
        MachineConfig {
            entry: 0x10,
            rom_base: 0x10,
            ram_base: 0x40,
            ram_size: 0x40,
            stack_top: 0x80,
            max_cycles: 8,
        }
    }

    fn simple_trace() -> magnetar_spec::Trace {
        let program = ProgramImage::new(
            0x10,
            vec![
                Instruction {
                    op: Op::Addi,
                    rd: 1,
                    rs1: 0,
                    rs2: 0,
                    imm: 7,
                    shamt: 0,
                }
                .encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        );
        execute(&program, config()).unwrap()
    }

    fn load_trace() -> magnetar_spec::Trace {
        let mut data = vec![0u8; 8];
        data.copy_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());
        let program = ProgramImage::new(
            0x10,
            vec![
                Instruction {
                    op: Op::Addi,
                    rd: 1,
                    rs1: 0,
                    rs2: 0,
                    imm: 0x40,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Ld,
                    rd: 2,
                    rs1: 1,
                    rs2: 0,
                    imm: 0,
                    shamt: 0,
                }
                .encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        )
        .with_data(data);
        execute(&program, config()).unwrap()
    }

    fn shift_trace() -> magnetar_spec::Trace {
        let program = ProgramImage::new(
            0x10,
            vec![
                Instruction {
                    op: Op::Slli,
                    rd: 1,
                    rs1: 0,
                    rs2: 0,
                    imm: 0,
                    shamt: 5,
                }
                .encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        );
        execute(&program, config()).unwrap()
    }

    #[test]
    fn shift_subsegment_is_filled_from_router() {
        let width = 16usize;
        let trace = shift_trace();
        let rows = crate::reservation_cpu_row::reservation_cpu_rows_from_trace_full(&trace, width)
            .unwrap();
        let cycles = rows.len();
        let (_, _, layout) = reservation_claim_matrices(width, cycles).unwrap();
        let base_cols = layout.total_bits / cycles;
        let specs = reservation_virtual_specs(width, cycles, base_cols);
        let padded = crate::build_padded_virtual_layout(&specs).unwrap();
        let (z, _, _, _) = reservation_claim_inputs(width, &rows).unwrap();
        let router = crate::binary_router::BinaryRouterWitness::from_trace_mode(
            &trace,
            crate::binary_router::RouterMode::Shifts,
        )
        .unwrap();
        let mut virtual_values = vec![F2_128::from(0u64); padded.layout.total_bits];
        for spec in &specs {
            let map = padded
                .mapping
                .iter()
                .find(|map| map.sources == spec.sources)
                .unwrap();
            let mut cursor = map.padded_offset;
            for (original, len) in &spec.sources {
                virtual_values[cursor..cursor + len]
                    .copy_from_slice(&z[*original..*original + len]);
                cursor += len;
            }
            let target = match spec.name.as_str() {
                "shift_sll" => Some(crate::simd_f2::BitShiftKind::Sll),
                "shift_srl" => Some(crate::simd_f2::BitShiftKind::Srl),
                "shift_sra" => Some(crate::simd_f2::BitShiftKind::Sra),
                _ => None,
            };
            if let Some(target) = target {
                let mut cursor = map.padded_offset;
                for (cycle, (_, len)) in spec.sources.iter().enumerate() {
                    if let crate::simd_f2::GatedCpuRowInput::Shift { kind, .. } = &rows[cycle].1.cpu
                    {
                        if *kind == target {
                            let shamt = (0..64)
                                .find(|value| router.shift_q[*value][cycle].value() == 1)
                                .unwrap_or(0);
                            for bit in 0..*len {
                                virtual_values[cursor + bit] =
                                    F2_128::from(((shamt as u64) >> bit) & 1);
                            }
                        }
                    }
                    cursor += len;
                }
            }
        }
        assert_eq!(padded.unpad_values(&virtual_values), z);
    }

    /// Prototype of the split statement-only binding: one segment's witness is
    /// bound to a host-built claim table at a commitment-derived point.
    ///
    /// The claim point comes from the segment commitment (public), the claim
    /// target is the alpha-folded column MLE there, the lockstep proof folds the
    /// claim into its inner sum-check, and the same target is proved against the
    /// block's claim table. This is the chain-block half of the per-block design
    /// in `docs/NEXT_ROUND_PLAN.md` §0.7.
    #[test]
    fn split_chain_claim_binds_segment_and_table() {
        use magnetar_pcs::P3BinaryPcs;
        use magnetar_proof::{
            prove_lockstep_bits_streaming_claim, verify_lockstep_bits_with_replacements_claim_point,
            BitPcs, RingSwitchPackedBitPcs,
        };
        // A 1024-cycle trace keeps the ring-switch folding factor valid and
        // still proves in a couple of seconds.
        let mut rom = (0..1023u64)
            .map(|index| {
                Instruction {
                    op: Op::Addi,
                    rd: 1,
                    rs1: 1,
                    rs2: 0,
                    imm: index as i64 + 1,
                    shamt: 0,
                }
                .encode()
            })
            .collect::<Vec<_>>();
        rom.push(Instruction::new(Op::Ecall).encode());
        let config = magnetar_spec::MachineConfig {
            entry: 0x10,
            rom_base: 0x10,
            ram_base: 0x1000_0000,
            ram_size: 0x40,
            stack_top: 0x1000_0040,
            max_cycles: 2048,
        };
        let trace = execute(&ProgramImage::new(0x10, rom), config).unwrap();
        let width = 64;
        let rows = mixed_alu_branch_rows_from_trace_dynamic(&trace, width).unwrap();
        let cycles = rows.len().next_power_of_two().max(2);
        let final_pc = trace.final_state.pc;
        let mask = dynamic_mask(&rows, &trace);
        let chain_row = PcChainRow::new(width);
        let bits = chain_row_bits(&rows, final_pc, mask, cycles, width);
        let (chain_cols, s1, s2) =
            gated_shared_matrices_lazy(&chain_row, cycles, Some((rows[0].0, final_pc))).unwrap();
        let layout = segment_layout(cycles * chain_cols).unwrap();
        let backend = RingSwitchPackedBitPcs::new(P3BinaryPcs::with_params(100, 2, 19, 3));
        let commitment = backend.commit(&bits).unwrap();
        let commitment_bytes = backend.commitment_bytes(&commitment);
        let shape = split_claim_shape(&trace, width).unwrap();
        let columns = shape.chain_columns.clone();
        let column_count = columns.len();
        let slot_bits = column_count.next_power_of_two().trailing_zeros() as usize;
        let slots = 1usize << slot_bits;
        let row_bits = cycles.trailing_zeros() as usize;
        let mut schema_root = [0u8; 32];
        schema_root[..8].copy_from_slice(b"split-ch");
        let (row_point, alpha, gamma) =
            dynamic_claim_challenges(&commitment_bytes, &schema_root, row_bits);
        let mut coeffs = vec![F2_128::from(0u64); slots];
        let mut power = F2_128::from(1u64);
        for coeff in coeffs.iter_mut().take(column_count) {
            *coeff = power;
            power = power * alpha;
        }
        let column_bits = |column: usize| {
            (0..cycles)
                .map(|row| F2_128::from(u64::from(bits.get(row * chain_cols + column))))
                .collect::<Vec<_>>()
        };
        let mut h = vec![F2_128::from(0u64); slots];
        for (slot, column) in columns.iter().enumerate() {
            h[slot] = crate::claim_table::eval_mle_f2(&column_bits(*column), &row_point);
        }
        let target = coeffs
            .iter()
            .zip(&h)
            .fold(F2_128::from(0u64), |sum, (coeff, value)| {
                sum + *coeff * *value
            });
        let claim = magnetar_proof::stream::LinearClaim {
            row_point: row_point.clone(),
            columns: columns
                .iter()
                .enumerate()
                .map(|(slot, column)| (*column, coeffs[slot]))
                .collect(),
            target,
        };
        let (proof, _) = prove_lockstep_bits_streaming_claim(
            &bits, &s1[0], &s1[1], &s1[2], &s2[0], &s2[1], &s2[2], &layout, &backend,
            (&claim, gamma), &commitment,
        )
        .expect("prove with claim");
        let _point = verify_lockstep_bits_with_replacements_claim_point(
            &s1[0], &s1[1], &s1[2], &s2[0], &s2[1], &s2[2], &layout, &proof, &backend, &[],
            Some((&claim, gamma)),
        )
        .expect("verify with claim");
        // Tampering the target must reject the segment.
        let mut tampered = claim.clone();
        tampered.target = tampered.target + F2_128::from(1u64);
        assert!(verify_lockstep_bits_with_replacements_claim_point(
            &s1[0], &s1[1], &s1[2], &s2[0], &s2[1], &s2[2], &layout, &proof, &backend, &[],
            Some((&tampered, gamma)),
        )
        .is_err());

        // The same target against the host-built chain claim table.
        let split_columns = crate::claim_table::claim_table_columns_split(&trace, width)
            .expect("split columns");
        let chain_slots = split_columns
            .slots
            .iter()
            .filter(|slot| slot.block == 0)
            .collect::<Vec<_>>();
        assert_eq!(chain_slots.len(), column_count);
        let table_rows = split_columns.layout.blocks[0].len.max(256);
        let mut table_bits = magnetar_proof::PackedBits::zeroed(slots * table_rows);
        for (slot, slot_data) in chain_slots.iter().enumerate() {
            for (row, value) in slot_data.bits.iter().enumerate() {
                if *value {
                    table_bits.set(slot * table_rows + row, true);
                }
            }
        }
        let table_row_point = (0..table_rows.trailing_zeros() as usize)
            .map(|index| row_point.get(index).copied().unwrap_or(F2_128::from(0u64)))
            .collect::<Vec<_>>();
        let table_h = {
            let mut h = vec![F2_128::from(0u64); slots];
            for (slot, value) in h.iter_mut().enumerate() {
                let values = (0..table_rows)
                    .map(|row| F2_128::from(u64::from(table_bits.get(slot * table_rows + row))))
                    .collect::<Vec<_>>();
                *value = crate::claim_table::eval_mle_f2(&values, &table_row_point);
            }
            h
        };
        let table_target = coeffs
            .iter()
            .zip(&table_h)
            .fold(F2_128::from(0u64), |sum, (coeff, value)| {
                sum + *coeff * *value
            });
        assert_eq!(table_target, target, "table and segment targets disagree");
        let spec = crate::claim_table::ClaimRelationSpec {
            schema_root: &schema_root,
            row_point: &table_row_point,
            alpha,
            gamma,
            target: table_target,
            commitment_bytes: &commitment_bytes,
            coeffs: &coeffs,
        };
        let table_proof = crate::claim_table::prove_claim_relation(&table_bits, &spec)
            .expect("prove table relation");
        crate::claim_table::verify_claim_relation(&table_proof, &spec).expect("verify table relation");
    }

    /// Class-block half of the per-block binding: the same construction as the
    /// chain block, but over the projected component witness and the class's
    /// claim-interface columns.
    #[test]
    fn split_class_claim_binds_segment_and_table() {
        use magnetar_pcs::P3BinaryPcs;
        use magnetar_proof::{
            prove_lockstep_bits_streaming_claim, verify_lockstep_bits_with_replacements_claim_point,
            BitPcs, RingSwitchPackedBitPcs,
        };
        let mut rom = (0..1023u64)
            .map(|index| {
                Instruction {
                    op: Op::Addi,
                    rd: 1,
                    rs1: 1,
                    rs2: 0,
                    imm: index as i64 + 1,
                    shamt: 0,
                }
                .encode()
            })
            .collect::<Vec<_>>();
        rom.push(Instruction::new(Op::Ecall).encode());
        let config = magnetar_spec::MachineConfig {
            entry: 0x10,
            rom_base: 0x10,
            ram_base: 0x1000_0000,
            ram_size: 0x40,
            stack_top: 0x1000_0040,
            max_cycles: 2048,
        };
        let trace = execute(&ProgramImage::new(0x10, rom), config).unwrap();
        let width = 64;
        let rows = mixed_alu_branch_rows_from_trace_dynamic(&trace, width).unwrap();
        let cycles = rows.len().next_power_of_two().max(2);
        let final_pc = trace.final_state.pc;
        let mask = dynamic_mask(&rows, &trace);
        let plan = class_split_plan_for_trace(&trace, width).unwrap();
        let class = plan.classes[0].0;
        let class_cycles = plan.cycles[0].next_power_of_two().max(2);
        let row = ProjectedClassRow::new(mask, class, width).unwrap();
        let bits = fill_class_bits(&trace, &rows, final_pc, mask, class, cycles, width).unwrap();
        let (base_cols, s1, s2) =
            gated_shared_matrices_with_chain(&row, class_cycles, None, false).unwrap();
        let layout = segment_layout(class_cycles * base_cols).unwrap();
        let backend = RingSwitchPackedBitPcs::new(P3BinaryPcs::with_params(100, 2, 19, 3));
        let commitment = backend.commit(&bits).unwrap();
        let commitment_bytes = backend.commitment_bytes(&commitment);
        let shape = split_claim_shape(&trace, width).unwrap();
        let class_shape = shape
            .classes
            .iter()
            .find(|shape| shape.class == class)
            .expect("class shape");
        let columns = class_shape.columns.clone();
        let column_count = columns.len();
        let slot_bits = column_count.next_power_of_two().trailing_zeros() as usize;
        let slots = 1usize << slot_bits;
        let row_bits = class_cycles.trailing_zeros() as usize;
        let mut schema_root = [0u8; 32];
        schema_root[..8].copy_from_slice(b"split-cl");
        let (row_point, alpha, gamma) =
            dynamic_claim_challenges(&commitment_bytes, &schema_root, row_bits);
        let mut coeffs = vec![F2_128::from(0u64); slots];
        let mut power = F2_128::from(1u64);
        for coeff in coeffs.iter_mut().take(column_count) {
            *coeff = power;
            power = power * alpha;
        }
        let stride = class_shape.stride;
        let column_bits = |column: usize| {
            (0..class_cycles)
                .map(|row| F2_128::from(u64::from(bits.get(row * stride + column))))
                .collect::<Vec<_>>()
        };
        let mut h = vec![F2_128::from(0u64); slots];
        for (slot, column) in columns.iter().enumerate() {
            h[slot] = crate::claim_table::eval_mle_f2(&column_bits(*column), &row_point);
        }
        let target = coeffs
            .iter()
            .zip(&h)
            .fold(F2_128::from(0u64), |sum, (coeff, value)| {
                sum + *coeff * *value
            });
        let claim = magnetar_proof::stream::LinearClaim {
            row_point: row_point.clone(),
            columns: columns
                .iter()
                .enumerate()
                .map(|(slot, column)| (*column, coeffs[slot]))
                .collect(),
            target,
        };
        let (proof, _) = prove_lockstep_bits_streaming_claim(
            &bits, &s1[0], &s1[1], &s1[2], &s2[0], &s2[1], &s2[2], &layout, &backend,
            (&claim, gamma), &commitment,
        )
        .expect("prove with claim");
        verify_lockstep_bits_with_replacements_claim_point(
            &s1[0], &s1[1], &s1[2], &s2[0], &s2[1], &s2[2], &layout, &proof, &backend, &[],
            Some((&claim, gamma)),
        )
        .expect("verify with claim");
        let mut tampered = claim.clone();
        tampered.target = tampered.target + F2_128::from(1u64);
        assert!(verify_lockstep_bits_with_replacements_claim_point(
            &s1[0], &s1[1], &s1[2], &s2[0], &s2[1], &s2[2], &layout, &proof, &backend, &[],
            Some((&tampered, gamma)),
        )
        .is_err());

        // Same target against the host-built class claim table.
        let split_columns =
            crate::claim_table::claim_table_columns_split(&trace, width).expect("split columns");
        let block_index = split_columns
            .layout
            .blocks
            .iter()
            .position(|block| block.class == class)
            .expect("class block");
        let block_slots = split_columns
            .slots
            .iter()
            .filter(|slot| slot.block == block_index)
            .collect::<Vec<_>>();
        assert_eq!(block_slots.len(), column_count);
        let table_rows = split_columns.layout.blocks[block_index].len;
        let mut table_bits = magnetar_proof::PackedBits::zeroed(slots * table_rows);
        for (slot, slot_data) in block_slots.iter().enumerate() {
            for (row, value) in slot_data.bits.iter().enumerate() {
                if *value {
                    table_bits.set(slot * table_rows + row, true);
                }
            }
        }
        let table_h = {
            let mut h = vec![F2_128::from(0u64); slots];
            for (slot, value) in h.iter_mut().enumerate() {
                let values = (0..table_rows)
                    .map(|row| F2_128::from(u64::from(table_bits.get(slot * table_rows + row))))
                    .collect::<Vec<_>>();
                *value = crate::claim_table::eval_mle_f2(&values, &row_point);
            }
            h
        };
        let table_target = coeffs
            .iter()
            .zip(&table_h)
            .fold(F2_128::from(0u64), |sum, (coeff, value)| {
                sum + *coeff * *value
            });
        assert_eq!(table_target, target, "table and segment targets disagree");
        let spec = crate::claim_table::ClaimRelationSpec {
            schema_root: &schema_root,
            row_point: &row_point,
            alpha,
            gamma,
            target: table_target,
            commitment_bytes: &commitment_bytes,
            coeffs: &coeffs,
        };
        let table_proof = crate::claim_table::prove_claim_relation(&table_bits, &spec)
            .expect("prove table relation");
        crate::claim_table::verify_claim_relation(&table_proof, &spec)
            .expect("verify table relation");
    }

    /// The combined per-block binding: every segment's claim and every block's
    /// table relation, proved and verified without the trace.
    #[test]
    fn split_claim_binding_proves_and_verifies_all_blocks() {
        let mut rom = (0..1023u64)
            .map(|index| {
                Instruction {
                    op: Op::Addi,
                    rd: 1,
                    rs1: 1,
                    rs2: 0,
                    imm: index as i64 + 1,
                    shamt: 0,
                }
                .encode()
            })
            .collect::<Vec<_>>();
        rom.push(Instruction::new(Op::Ecall).encode());
        let config = magnetar_spec::MachineConfig {
            entry: 0x10,
            rom_base: 0x10,
            ram_base: 0x1000_0000,
            ram_size: 0x40,
            stack_top: 0x1000_0040,
            max_cycles: 2048,
        };
        let trace = execute(&ProgramImage::new(0x10, rom), config).unwrap();
        let width = 64;
        let proof = prove_split_claim_binding(&trace, width).expect("prove binding");
        assert_eq!(proof.blocks[0].class, 0);
        assert!(proof.blocks.len() >= 2, "chain plus at least one class");
        verify_split_claim_binding(&proof, width).expect("verify binding");

        let mut tampered = proof.clone();
        tampered.blocks[0].target = tampered.blocks[0].target + F2_128::from(1u64);
        assert!(verify_split_claim_binding(&tampered, width).is_err());

        let mut bad_table = proof.clone();
        bad_table.blocks[1].table = proof.blocks[0].table.clone();
        assert!(verify_split_claim_binding(&bad_table, width).is_err());
    }

    /// The host-built split claim statement equals the one recomposed from the
    /// proof's block tables, and a swapped table changes the root.
    #[test]
    fn split_claim_statement_matches_the_binding() {
        let mut rom = (0..1023u64)
            .map(|index| {
                Instruction {
                    op: Op::Addi,
                    rd: 1,
                    rs1: 1,
                    rs2: 0,
                    imm: index as i64 + 1,
                    shamt: 0,
                }
                .encode()
            })
            .collect::<Vec<_>>();
        rom.push(Instruction::new(Op::Ecall).encode());
        let config = magnetar_spec::MachineConfig {
            entry: 0x10,
            rom_base: 0x10,
            ram_base: 0x1000_0000,
            ram_size: 0x40,
            stack_top: 0x1000_0040,
            max_cycles: 2048,
        };
        let trace = execute(&ProgramImage::new(0x10, rom), config).unwrap();
        let width = 64;
        let host = split_claim_statement(&trace, width).expect("host statement");
        let proof = prove_split_claim_binding(&trace, width).expect("prove binding");
        let recomposed = split_claim_binding_statement(&proof.data());
        assert_eq!(host, recomposed, "host and proof statements disagree");
        assert_eq!(host.blocks.len(), proof.blocks.len());
        let mut tampered = proof.clone();
        tampered.blocks[0].table.commitment = proof.blocks[1].table.commitment.clone();
        assert_ne!(
            split_claim_binding_statement(&tampered.data()).root,
            host.root,
            "a swapped table must change the statement root"
        );
    }

    #[test]
    fn grouped_gated_system_links_consecutive_cycles() {
        let width = 8usize;
        let trace = simple_trace();
        let rows = crate::reservation_cpu_row::reservation_cpu_rows_from_trace_full(&trace, width)
            .unwrap();
        let (system, system2, witness, base_cols) =
            super::grouped_gated_system(width, &rows, 2).unwrap();
        magnetar_constraint::Witness::new(witness.clone());
        system
            .check(&magnetar_constraint::Witness::new(witness.clone()))
            .unwrap();
        system2
            .check(&magnetar_constraint::Witness::new(witness.clone()))
            .unwrap();
        let row = crate::reservation_cpu_row::ReservationCpuRow::new(width);
        let mut broken = witness;
        let index = base_cols + row.cpu.pc[0];
        broken[index] = broken[index] + F2_128::from(1u64);
        assert!(system2
            .check(&magnetar_constraint::Witness::new(broken))
            .is_err());
    }

    #[test]
    fn grouped_simd_lockstep_proves() {
        use magnetar_constraint::{Segment, SegmentKind, SegmentOwner, WitnessLayout};
        use magnetar_pcs::P3BinaryPcs;
        use magnetar_proof::spartan::MatrixPart;
        use magnetar_proof::{
            prove_lockstep_bits, verify_lockstep_bits, DirectBitPcs, SharedBlockMatrix,
        };
        let width = 8usize;
        let program = magnetar_spec::ProgramImage::new(
            0x10,
            vec![
                magnetar_spec::Instruction {
                    op: magnetar_spec::Op::Addi,
                    rd: 1,
                    rs1: 0,
                    rs2: 0,
                    imm: 1,
                    shamt: 0,
                }
                .encode(),
                magnetar_spec::Instruction {
                    op: magnetar_spec::Op::Addi,
                    rd: 2,
                    rs1: 0,
                    rs2: 0,
                    imm: 2,
                    shamt: 0,
                }
                .encode(),
                magnetar_spec::Instruction {
                    op: magnetar_spec::Op::Addi,
                    rd: 3,
                    rs1: 0,
                    rs2: 0,
                    imm: 3,
                    shamt: 0,
                }
                .encode(),
                magnetar_spec::Instruction::new(magnetar_spec::Op::Ecall).encode(),
            ],
        );
        let trace = magnetar_executor::execute(
            &program,
            magnetar_spec::MachineConfig {
                entry: 0x10,
                rom_base: 0x10,
                ram_base: 0x1000_0000,
                ram_size: 0x1000,
                stack_top: 0x1000_1000,
                max_cycles: 100,
            },
        )
        .unwrap();
        let rows = crate::reservation_cpu_row::reservation_cpu_rows_from_trace_full(&trace, width)
            .unwrap();
        let cycles = rows.len();
        let group = 2usize;
        let groups = cycles / group;
        let (system, system2, z, row_cols) =
            super::grouped_gated_system(width, &rows, group).unwrap();
        let block_cols = (system.num_vars + 1).next_power_of_two();
        let row = crate::reservation_cpu_row::ReservationCpuRow::new(width);
        let mut extra_a = Vec::new();
        let mut extra_b = Vec::new();
        let mut extra_c = Vec::new();
        for instance in 0..groups - 1 {
            for bit in 0..width {
                extra_a.push(vec![(
                    instance * block_cols + (group - 1) * row_cols + row.cpu.next_pc[bit],
                    F2_128::from(1u64),
                )]);
                extra_b.push(vec![(
                    instance * block_cols + (group - 1) * row_cols + row.cpu.alu.one,
                    F2_128::from(1u64),
                )]);
                extra_c.push(vec![(
                    (instance + 1) * block_cols + row.cpu.pc[bit],
                    F2_128::from(1u64),
                )]);
            }
        }
        let zero = vec![Vec::new(); extra_a.len()];
        let a0 = SharedBlockMatrix::from_system(&system, MatrixPart::A, groups)
            .unwrap()
            .with_extra_rows(zero.clone());
        let b0 = SharedBlockMatrix::from_system(&system, MatrixPart::B, groups)
            .unwrap()
            .with_extra_rows(zero.clone());
        let c0 = SharedBlockMatrix::from_system(&system, MatrixPart::C, groups)
            .unwrap()
            .with_extra_rows(zero);
        let a1 = SharedBlockMatrix::from_system(&system2, MatrixPart::A, groups)
            .unwrap()
            .with_extra_rows(extra_a);
        let b1 = SharedBlockMatrix::from_system(&system2, MatrixPart::B, groups)
            .unwrap()
            .with_extra_rows(extra_b);
        let c1 = SharedBlockMatrix::from_system(&system2, MatrixPart::C, groups)
            .unwrap()
            .with_extra_rows(extra_c);
        let layout = WitnessLayout::new(vec![Segment::new(
            "cpu",
            0,
            z.len(),
            SegmentKind::Direct,
            SegmentOwner::Cpu,
        )])
        .unwrap();
        let bits = z.iter().map(|value| value.value() == 1).collect::<Vec<_>>();
        let backend = DirectBitPcs::new(P3BinaryPcs::new(100));
        let proof =
            prove_lockstep_bits(&bits, &a0, &b0, &c0, &a1, &b1, &c1, &layout, &backend).unwrap();
        verify_lockstep_bits(&a0, &b0, &c0, &a1, &b1, &c1, &layout, &proof, &backend).unwrap();
        let mut broken = z;
        let boundary = block_cols + row.cpu.pc[0];
        broken[boundary] = broken[boundary] + F2_128::from(1u64);
        let bits = broken
            .iter()
            .map(|value| value.value() == 1)
            .collect::<Vec<_>>();
        assert!(
            prove_lockstep_bits(&bits, &a0, &b0, &c0, &a1, &b1, &c1, &layout, &backend,).is_err()
        );
    }

    #[test]
    fn grouped_lockstep_layout_round_trips() {
        use magnetar_pcs::P3BinaryPcs;
        use magnetar_proof::{prove_lockstep_bits, verify_lockstep_bits, DirectBitPcs};
        let width = 8usize;
        let program = magnetar_spec::ProgramImage::new(
            0x10,
            vec![
                magnetar_spec::Instruction {
                    op: magnetar_spec::Op::Addi,
                    rd: 1,
                    rs1: 0,
                    rs2: 0,
                    imm: 1,
                    shamt: 0,
                }
                .encode(),
                magnetar_spec::Instruction {
                    op: magnetar_spec::Op::Addi,
                    rd: 2,
                    rs1: 0,
                    rs2: 0,
                    imm: 2,
                    shamt: 0,
                }
                .encode(),
                magnetar_spec::Instruction {
                    op: magnetar_spec::Op::Addi,
                    rd: 3,
                    rs1: 0,
                    rs2: 0,
                    imm: 3,
                    shamt: 0,
                }
                .encode(),
                magnetar_spec::Instruction::new(magnetar_spec::Op::Ecall).encode(),
            ],
        );
        let trace = magnetar_executor::execute(
            &program,
            magnetar_spec::MachineConfig {
                entry: 0x10,
                rom_base: 0x10,
                ram_base: 0x1000_0000,
                ram_size: 0x1000,
                stack_top: 0x1000_1000,
                max_cycles: 100,
            },
        )
        .unwrap();
        let rows = crate::reservation_cpu_row::reservation_cpu_rows_from_trace_full(&trace, width)
            .unwrap();
        let (z, a0, a1, layout) = super::reservation_grouped_lockstep(width, &rows, 2).unwrap();
        assert_eq!(z.len(), layout.total_bits);
        let bits = z.iter().map(|value| value.value() == 1).collect::<Vec<_>>();
        let backend = DirectBitPcs::new(P3BinaryPcs::new(100));
        let proof = prove_lockstep_bits(
            &bits, &a0[0], &a0[1], &a0[2], &a1[0], &a1[1], &a1[2], &layout, &backend,
        )
        .unwrap();
        verify_lockstep_bits(
            &a0[0], &a0[1], &a0[2], &a1[0], &a1[1], &a1[2], &layout, &proof, &backend,
        )
        .unwrap();
    }

    #[test]
    fn grouped_lockstep_supports_four_cycles_per_instance() {
        use magnetar_pcs::P3BinaryPcs;
        use magnetar_proof::{prove_lockstep_bits, verify_lockstep_bits, DirectBitPcs};
        let width = 8usize;
        let mut rom = (1..=8)
            .map(|index| {
                magnetar_spec::Instruction {
                    op: magnetar_spec::Op::Addi,
                    rd: (index % 8) as u8,
                    rs1: 0,
                    rs2: 0,
                    imm: index,
                    shamt: 0,
                }
                .encode()
            })
            .collect::<Vec<_>>();
        rom.push(magnetar_spec::Instruction::new(magnetar_spec::Op::Ecall).encode());
        let program = magnetar_spec::ProgramImage::new(0x10, rom);
        let trace = magnetar_executor::execute(
            &program,
            magnetar_spec::MachineConfig {
                entry: 0x10,
                rom_base: 0x10,
                ram_base: 0x1000_0000,
                ram_size: 0x1000,
                stack_top: 0x1000_1000,
                max_cycles: 100,
            },
        )
        .unwrap();
        let rows = crate::reservation_cpu_row::reservation_cpu_rows_from_trace_full(&trace, width)
            .unwrap();
        let (z, a0, a1, layout) = super::reservation_grouped_lockstep(width, &rows, 4).unwrap();
        assert_eq!(z.len(), layout.total_bits);
        let bits = z.iter().map(|value| value.value() == 1).collect::<Vec<_>>();
        let backend = DirectBitPcs::new(P3BinaryPcs::new(100));
        let proof = prove_lockstep_bits(
            &bits, &a0[0], &a0[1], &a0[2], &a1[0], &a1[1], &a1[2], &layout, &backend,
        )
        .unwrap();
        verify_lockstep_bits(
            &a0[0], &a0[1], &a0[2], &a1[0], &a1[1], &a1[2], &layout, &proof, &backend,
        )
        .unwrap();
    }

    #[test]
    fn grouped_virtual_layout_round_trips() {
        let width = 8usize;
        let program = magnetar_spec::ProgramImage::new(
            0x10,
            vec![
                magnetar_spec::Instruction {
                    op: magnetar_spec::Op::Addi,
                    rd: 1,
                    rs1: 0,
                    rs2: 0,
                    imm: 1,
                    shamt: 0,
                }
                .encode(),
                magnetar_spec::Instruction {
                    op: magnetar_spec::Op::Addi,
                    rd: 2,
                    rs1: 0,
                    rs2: 0,
                    imm: 2,
                    shamt: 0,
                }
                .encode(),
                magnetar_spec::Instruction {
                    op: magnetar_spec::Op::Addi,
                    rd: 3,
                    rs1: 0,
                    rs2: 0,
                    imm: 3,
                    shamt: 0,
                }
                .encode(),
                magnetar_spec::Instruction::new(magnetar_spec::Op::Ecall).encode(),
            ],
        );
        let trace = magnetar_executor::execute(
            &program,
            magnetar_spec::MachineConfig {
                entry: 0x10,
                rom_base: 0x10,
                ram_base: 0x1000_0000,
                ram_size: 0x1000,
                stack_top: 0x1000_1000,
                max_cycles: 100,
            },
        )
        .unwrap();
        let rows = crate::reservation_cpu_row::reservation_cpu_rows_from_trace_full(&trace, width)
            .unwrap();
        let cycles = rows.len();
        let group = 2usize;
        let (z_group, a0, _, _) = super::reservation_grouped_lockstep(width, &rows, group).unwrap();
        let block_cols = a0[0].cols() / (cycles / group);
        let (_, _, layout) = reservation_claim_matrices(width, cycles).unwrap();
        let base_cols = layout.total_bits / cycles;
        let row_vars = crate::reservation_cpu_row::ReservationCpuRow::new(width)
            .cpu
            .relation
            .num_vars;
        let specs = reservation_virtual_specs(width, cycles, base_cols);
        let grouped =
            super::group_virtual_specs(&specs, cycles, base_cols, row_vars, block_cols, group);
        let padded = crate::build_padded_virtual_layout(&grouped).unwrap();
        let virtual_values = padded.pad_values(&z_group);
        assert_eq!(virtual_values.len(), padded.layout.total_bits);
        assert_eq!(padded.unpad_values(&virtual_values), z_group);
    }

    #[test]
    fn grouped_virtual_lockstep_proves() {
        use magnetar_pcs::P3BinaryPcs;
        use magnetar_proof::{prove_lockstep_bits, verify_lockstep_bits, DirectBitPcs};
        let width = 8usize;
        let program = magnetar_spec::ProgramImage::new(
            0x10,
            vec![
                magnetar_spec::Instruction {
                    op: magnetar_spec::Op::Addi,
                    rd: 1,
                    rs1: 0,
                    rs2: 0,
                    imm: 1,
                    shamt: 0,
                }
                .encode(),
                magnetar_spec::Instruction {
                    op: magnetar_spec::Op::Addi,
                    rd: 2,
                    rs1: 0,
                    rs2: 0,
                    imm: 2,
                    shamt: 0,
                }
                .encode(),
                magnetar_spec::Instruction {
                    op: magnetar_spec::Op::Addi,
                    rd: 3,
                    rs1: 0,
                    rs2: 0,
                    imm: 3,
                    shamt: 0,
                }
                .encode(),
                magnetar_spec::Instruction::new(magnetar_spec::Op::Ecall).encode(),
            ],
        );
        let trace = magnetar_executor::execute(
            &program,
            magnetar_spec::MachineConfig {
                entry: 0x10,
                rom_base: 0x10,
                ram_base: 0x1000_0000,
                ram_size: 0x1000,
                stack_top: 0x1000_1000,
                max_cycles: 100,
            },
        )
        .unwrap();
        let rows = crate::reservation_cpu_row::reservation_cpu_rows_from_trace_full(&trace, width)
            .unwrap();
        let cycles = rows.len();
        let group = 2usize;
        let (z_group, a0, a1, _) =
            super::reservation_grouped_lockstep(width, &rows, group).unwrap();
        let block_cols = a0[0].cols() / (cycles / group);
        let (_, _, layout) = reservation_claim_matrices(width, cycles).unwrap();
        let base_cols = layout.total_bits / cycles;
        let row = crate::reservation_cpu_row::ReservationCpuRow::new(width);
        let specs = reservation_virtual_specs(width, cycles, base_cols);
        let grouped = super::group_virtual_specs(
            &specs,
            cycles,
            base_cols,
            row.cpu.relation.num_vars,
            block_cols,
            group,
        );
        let padded = crate::build_padded_virtual_layout(&grouped).unwrap();
        let mut mapping = vec![0usize; z_group.len()];
        for map in &padded.mapping {
            let mut cursor = map.padded_offset;
            for (original, len) in &map.sources {
                for offset in 0..*len {
                    mapping[original + offset] = cursor + offset;
                }
                cursor += len;
            }
        }
        let wrap = |matrix| super::ScatterMatrix {
            inner: matrix,
            mapping: mapping.clone(),
            cols: padded.layout.total_bits,
        };
        let va0 = [
            wrap(a0[0].clone()),
            wrap(a0[1].clone()),
            wrap(a0[2].clone()),
        ];
        let va1 = [
            wrap(a1[0].clone()),
            wrap(a1[1].clone()),
            wrap(a1[2].clone()),
        ];
        let virtual_values = padded.pad_values(&z_group);
        let bits = virtual_values
            .iter()
            .map(|value| value.value() == 1)
            .collect::<Vec<_>>();
        let backend = DirectBitPcs::new(P3BinaryPcs::new(100));
        let proof = prove_lockstep_bits(
            &bits,
            &va0[0],
            &va0[1],
            &va0[2],
            &va1[0],
            &va1[1],
            &va1[2],
            &padded.layout,
            &backend,
        )
        .unwrap();
        verify_lockstep_bits(
            &va0[0],
            &va0[1],
            &va0[2],
            &va1[0],
            &va1[1],
            &va1[2],
            &padded.layout,
            &proof,
            &backend,
        )
        .unwrap();
        let boundary = mapping[block_cols + row.cpu.pc[0]];
        let mut broken = bits;
        broken[boundary] = !broken[boundary];
        assert!(prove_lockstep_bits(
            &broken,
            &va0[0],
            &va0[1],
            &va0[2],
            &va1[0],
            &va1[1],
            &va1[2],
            &padded.layout,
            &backend,
        )
        .is_err());
    }

    #[test]
    fn grouped_component_claims_match_virtual_segments() {
        use magnetar_pcs::P3BinaryPcs;
        use magnetar_proof::{prove_lockstep_bits_with_point, DirectBitPcs};
        let width = 8usize;
        let program = magnetar_spec::ProgramImage::new(
            0x10,
            vec![
                magnetar_spec::Instruction {
                    op: magnetar_spec::Op::Lui,
                    rd: 20,
                    rs1: 0,
                    rs2: 0,
                    imm: 0x1000_0000,
                    shamt: 0,
                }
                .encode(),
                magnetar_spec::Instruction {
                    op: magnetar_spec::Op::Addi,
                    rd: 1,
                    rs1: 0,
                    rs2: 0,
                    imm: 1,
                    shamt: 0,
                }
                .encode(),
                magnetar_spec::Instruction {
                    op: magnetar_spec::Op::Sd,
                    rd: 0,
                    rs1: 20,
                    rs2: 1,
                    imm: 8,
                    shamt: 0,
                }
                .encode(),
                magnetar_spec::Instruction::new(magnetar_spec::Op::Ecall).encode(),
            ],
        );
        let trace = magnetar_executor::execute(
            &program,
            magnetar_spec::MachineConfig {
                entry: 0x10,
                rom_base: 0x10,
                ram_base: 0x1000_0000,
                ram_size: 0x1000,
                stack_top: 0x1000_1000,
                max_cycles: 100,
            },
        )
        .unwrap();
        let rows = crate::reservation_cpu_row::reservation_cpu_rows_from_trace_full(&trace, width)
            .unwrap();
        let cycles = rows.len();
        let group = 2usize;
        let (z_group, a0, a1, _) =
            super::reservation_grouped_lockstep(width, &rows, group).unwrap();
        let block_cols = a0[0].cols() / (cycles / group);
        let (_, _, layout) = reservation_claim_matrices(width, cycles).unwrap();
        let base_cols = layout.total_bits / cycles;
        let row = crate::reservation_cpu_row::ReservationCpuRow::new(width);
        let specs = reservation_virtual_specs(width, cycles, base_cols);
        let grouped = super::group_virtual_specs(
            &specs,
            cycles,
            base_cols,
            row.cpu.relation.num_vars,
            block_cols,
            group,
        );
        let padded = crate::build_padded_virtual_layout(&grouped).unwrap();
        let mut mapping = vec![0usize; z_group.len()];
        for map in &padded.mapping {
            let mut cursor = map.padded_offset;
            for (original, len) in &map.sources {
                for offset in 0..*len {
                    mapping[original + offset] = cursor + offset;
                }
                cursor += len;
            }
        }
        let wrap = |matrix| super::ScatterMatrix {
            inner: matrix,
            mapping: mapping.clone(),
            cols: padded.layout.total_bits,
        };
        let va0 = [
            wrap(a0[0].clone()),
            wrap(a0[1].clone()),
            wrap(a0[2].clone()),
        ];
        let va1 = [
            wrap(a1[0].clone()),
            wrap(a1[1].clone()),
            wrap(a1[2].clone()),
        ];
        let virtual_values = padded.pad_values(&z_group);
        let bits = virtual_values
            .iter()
            .map(|value| value.value() == 1)
            .collect::<Vec<_>>();
        let backend = DirectBitPcs::new(P3BinaryPcs::new(100));
        let (_, ry) = prove_lockstep_bits_with_point(
            &magnetar_proof::PackedBits::from_bools(&bits),
            &va0[0],
            &va0[1],
            &va0[2],
            &va1[0],
            &va1[1],
            &va1[2],
            &padded.layout,
            &backend,
        )
        .unwrap();
        let (claims, _) =
            crate::protocol::gated_component_claims(&trace, width, cycles, &padded.layout, &ry)
                .unwrap();
        let mut checked = 0usize;
        for (index, claim) in claims.iter().enumerate() {
            let Some(claim) = claim else { continue };
            let segment = &padded.layout.segments[index];
            let values = virtual_values[segment.offset..segment.end()].to_vec();
            let bits = segment.len.trailing_zeros() as usize;
            let expected = magnetar_proof::Mle::new(values)
                .unwrap()
                .eval(&ry[..bits])
                .unwrap();
            assert_eq!(*claim, expected);
            checked += 1;
        }
        assert!(checked > 0);
    }

    #[test]
    fn grouped_virtual_inputs_prove() {
        use magnetar_pcs::P3BinaryPcs;
        use magnetar_proof::{prove_lockstep_bits, verify_lockstep_bits, DirectBitPcs};
        let width = 8usize;
        let program = magnetar_spec::ProgramImage::new(
            0x10,
            vec![
                magnetar_spec::Instruction {
                    op: magnetar_spec::Op::Addi,
                    rd: 1,
                    rs1: 0,
                    rs2: 0,
                    imm: 1,
                    shamt: 0,
                }
                .encode(),
                magnetar_spec::Instruction {
                    op: magnetar_spec::Op::Addi,
                    rd: 2,
                    rs1: 0,
                    rs2: 0,
                    imm: 2,
                    shamt: 0,
                }
                .encode(),
                magnetar_spec::Instruction {
                    op: magnetar_spec::Op::Addi,
                    rd: 3,
                    rs1: 0,
                    rs2: 0,
                    imm: 3,
                    shamt: 0,
                }
                .encode(),
                magnetar_spec::Instruction::new(magnetar_spec::Op::Ecall).encode(),
            ],
        );
        let trace = magnetar_executor::execute(
            &program,
            magnetar_spec::MachineConfig {
                entry: 0x10,
                rom_base: 0x10,
                ram_base: 0x1000_0000,
                ram_size: 0x1000,
                stack_top: 0x1000_1000,
                max_cycles: 100,
            },
        )
        .unwrap();
        let rows = crate::reservation_cpu_row::reservation_cpu_rows_from_trace_full(&trace, width)
            .unwrap();
        let (z_virtual, a0, a1, layout, mapping, inner) =
            super::reservation_grouped_virtual_inputs(width, &rows, 2).unwrap();
        assert!(inner <= z_virtual.len());
        let wrap = |matrix| super::ScatterMatrix {
            inner: matrix,
            mapping: mapping.clone(),
            cols: layout.total_bits,
        };
        let va0 = [
            wrap(a0[0].clone()),
            wrap(a0[1].clone()),
            wrap(a0[2].clone()),
        ];
        let va1 = [
            wrap(a1[0].clone()),
            wrap(a1[1].clone()),
            wrap(a1[2].clone()),
        ];
        let bits = z_virtual
            .iter()
            .map(|value| value.value() == 1)
            .collect::<Vec<_>>();
        let backend = DirectBitPcs::new(P3BinaryPcs::new(100));
        let proof = prove_lockstep_bits(
            &bits, &va0[0], &va0[1], &va0[2], &va1[0], &va1[1], &va1[2], &layout, &backend,
        )
        .unwrap();
        verify_lockstep_bits(
            &va0[0], &va0[1], &va0[2], &va1[0], &va1[1], &va1[2], &layout, &proof, &backend,
        )
        .unwrap();
    }

    #[test]
    fn reservation_specs_cover_each_gated_instance() {
        let width = 8usize;
        let rows = crate::reservation_cpu_row::reservation_cpu_rows_from_trace_full(
            &simple_trace(),
            width,
        )
        .unwrap();
        let cycles = rows.len();
        let (_, _, layout) = reservation_claim_matrices(width, cycles).unwrap();
        let base_cols = layout.total_bits / cycles;
        let specs = reservation_virtual_specs(width, cycles, base_cols);
        let covered = specs
            .iter()
            .map(|spec| spec.sources.iter().map(|(_, len)| *len).sum::<usize>())
            .sum::<usize>();
        assert_eq!(covered, cycles * base_cols);
        assert!(specs
            .iter()
            .any(|spec| spec.owner == SegmentOwner::Memory(MemoryKind::Ram)));
        assert!(specs
            .iter()
            .any(|spec| spec.owner == SegmentOwner::Routing(RoutingKind::Shifts)));
        assert!(specs.iter().any(|spec| spec.owner == SegmentOwner::Pcs));

        let (z, _, _, _) = reservation_claim_inputs(width, &rows).unwrap();
        let padded = crate::build_padded_virtual_layout(&specs).unwrap();
        let mut virtual_values = vec![F2_128::from(0u64); padded.layout.total_bits];
        let pc_row = crate::pc_transition_row::PcTransitionRow::new(width);
        for spec in &specs {
            let map = padded
                .mapping
                .iter()
                .find(|map| map.sources == spec.sources)
                .unwrap();
            let mut cursor = map.padded_offset;
            for (original, len) in &spec.sources {
                virtual_values[cursor..cursor + len]
                    .copy_from_slice(&z[*original..*original + len]);
                cursor += len;
            }
            if let Some(cycle) = spec
                .name
                .strip_prefix("pc")
                .and_then(|suffix| suffix.parse::<usize>().ok())
            {
                let (pc, _) = &rows[cycle];
                let component = pc_row.witness(*pc, *pc, true);
                for bit in 0..spec.sources.iter().map(|(_, len)| *len).sum::<usize>() {
                    virtual_values[map.padded_offset + bit] =
                        F2_128::from(u64::from(component[pc_row.pc[bit]]));
                }
            }
        }
        assert_eq!(padded.unpad_values(&virtual_values), z);
    }

    #[test]
    fn virtual_witness_lockstep_proves() {
        use magnetar_pcs::P3BinaryPcs;
        use magnetar_proof::{prove_lockstep_bits, verify_lockstep_bits, DirectBitPcs};
        let width = 8usize;
        let trace = simple_trace();
        let rows = crate::reservation_cpu_row::reservation_cpu_rows_from_trace_full(&trace, width)
            .unwrap();
        let cycles = rows.len();
        let (a0, a1, _) = reservation_claim_matrices(width, cycles).unwrap();
        let (z, _, _, _) = reservation_claim_inputs(width, &rows).unwrap();
        let base_cols = a0[0].cols() / cycles;
        let specs = reservation_virtual_specs(width, cycles, base_cols);
        let padded = crate::build_padded_virtual_layout(&specs).unwrap();
        let z_virtual = padded.pad_values(&z);
        assert_eq!(z_virtual.len(), padded.layout.total_bits);
        let mut mapping = vec![0usize; z.len()];
        for map in &padded.mapping {
            let mut cursor = map.padded_offset;
            for (original, len) in &map.sources {
                for offset in 0..*len {
                    mapping[original + offset] = cursor + offset;
                }
                cursor += len;
            }
        }
        let wrap = |matrix| ScatterMatrix {
            inner: matrix,
            mapping: mapping.clone(),
            cols: padded.layout.total_bits,
        };
        let va0 = [
            wrap(a0[0].clone()),
            wrap(a0[1].clone()),
            wrap(a0[2].clone()),
        ];
        let va1 = [
            wrap(a1[0].clone()),
            wrap(a1[1].clone()),
            wrap(a1[2].clone()),
        ];
        let bits = z_virtual
            .iter()
            .map(|value| value.value() == 1)
            .collect::<Vec<_>>();
        let backend = DirectBitPcs::new(P3BinaryPcs::new(100));
        let proof = prove_lockstep_bits(
            &bits,
            &va0[0],
            &va0[1],
            &va0[2],
            &va1[0],
            &va1[1],
            &va1[2],
            &padded.layout,
            &backend,
        )
        .unwrap();
        verify_lockstep_bits(
            &va0[0],
            &va0[1],
            &va0[2],
            &va1[0],
            &va1[1],
            &va1[2],
            &padded.layout,
            &proof,
            &backend,
        )
        .unwrap();
    }

    #[test]
    fn memory_subsegment_is_filled_from_twist() {
        let width = 16usize;
        let trace = load_trace();
        let rows = crate::reservation_cpu_row::reservation_cpu_rows_from_trace_full(&trace, width)
            .unwrap();
        let cycles = rows.len();
        let (_, _, layout) = reservation_claim_matrices(width, cycles).unwrap();
        let base_cols = layout.total_bits / cycles;
        let specs = reservation_virtual_specs(width, cycles, base_cols);
        let padded = crate::build_padded_virtual_layout(&specs).unwrap();
        let (z, _, _, _) = reservation_claim_inputs(width, &rows).unwrap();
        let twist = magnetar_memory::BinaryTwistWitness::from_trace(&trace).unwrap();
        let mut virtual_values = vec![F2_128::from(0u64); padded.layout.total_bits];
        for spec in &specs {
            let map = padded
                .mapping
                .iter()
                .find(|map| map.sources == spec.sources)
                .unwrap();
            let mut cursor = map.padded_offset;
            for (original, len) in &spec.sources {
                virtual_values[cursor..cursor + len]
                    .copy_from_slice(&z[*original..*original + len]);
                cursor += len;
            }
            if spec.name == "memory_addr" {
                let mut cursor = map.padded_offset;
                let mut event = 0usize;
                for (cycle, (_, len)) in spec.sources.iter().enumerate() {
                    if matches!(
                        rows[cycle].1.cpu,
                        crate::simd_f2::GatedCpuRowInput::Memory { .. }
                    ) {
                        let word = twist.read_address.one_hot_or_zero(event);
                        let address = trace.config.ram_base + 8 * word as u64;
                        for bit in 0..*len {
                            virtual_values[cursor + bit] = F2_128::from((address >> bit) & 1);
                        }
                        event += 1;
                    }
                    cursor += len;
                }
            } else if spec.name == "memory_data" {
                let mut cursor = map.padded_offset;
                let mut event = 0usize;
                for (cycle, (_, len)) in spec.sources.iter().enumerate() {
                    if matches!(
                        rows[cycle].1.cpu,
                        crate::simd_f2::GatedCpuRowInput::Memory { .. }
                    ) {
                        let value = twist.read_value[event].value();
                        for bit in 0..*len {
                            virtual_values[cursor + bit] = F2_128::from((value >> bit) & 1);
                        }
                        event += 1;
                    }
                    cursor += len;
                }
            }
        }
        assert_eq!(padded.unpad_values(&virtual_values), z);
    }
}

#[cfg(test)]
mod projection_tests {
    use super::*;
    use crate::simd_f2::GatedCpuRowInput;
    use magnetar_executor::execute;
    use magnetar_spec::{Instruction, MachineConfig, Op, ProgramImage};

    #[test]
    fn router_shift_bits_match_gated_shift_subsegment() {
        let program = ProgramImage::new(
            0x10,
            vec![
                Instruction {
                    op: Op::Slli,
                    rd: 1,
                    rs1: 0,
                    rs2: 0,
                    imm: 0,
                    shamt: 5,
                }
                .encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        );
        let config = MachineConfig {
            entry: 0x10,
            rom_base: 0x10,
            ram_base: 0x40,
            ram_size: 0x40,
            stack_top: 0x80,
            max_cycles: 8,
        };
        let trace = execute(&program, config).unwrap();
        let router = crate::binary_router::BinaryRouterWitness::from_trace_mode(
            &trace,
            crate::binary_router::RouterMode::Shifts,
        )
        .unwrap();
        let rows =
            crate::reservation_cpu_row::reservation_cpu_rows_from_trace_full(&trace, 16).unwrap();
        let cpu = crate::reservation_cpu_row::ReservationCpuRow::new(16);
        for (index, (pc, input)) in rows.iter().enumerate() {
            let gated_bits = cpu.witness(*pc, *input);
            let is_shift = gated_bits[cpu.cpu.shift_offset + cpu.cpu.shift.is_shift];
            assert_eq!(
                is_shift,
                router.is_shift[index].value() == 1,
                "is_shift mismatch at {index}"
            );
            if is_shift {
                let mut shamt = 0u64;
                for bit in 0..4 {
                    if gated_bits[cpu.cpu.shift_offset + cpu.cpu.shift.sll.shamt[bit]] {
                        shamt |= 1 << bit;
                    }
                }
                let router_shamt = (0..64)
                    .find(|value| router.shift_q[*value][index].value() == 1)
                    .unwrap_or(0) as u64;
                assert_eq!(shamt, router_shamt, "shift shamt mismatch at {index}");
            }
        }
    }

    #[test]
    fn ram_read_value_eval_matches_gated_data_subsegment() {
        use magnetar_proof::Mle;
        let mut data = vec![0u8; 8];
        data.copy_from_slice(&0x7788u64.to_le_bytes());
        let program = ProgramImage::new(
            0x10,
            vec![
                Instruction {
                    op: Op::Addi,
                    rd: 1,
                    rs1: 0,
                    rs2: 0,
                    imm: 0x40,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Ld,
                    rd: 2,
                    rs1: 1,
                    rs2: 0,
                    imm: 0,
                    shamt: 0,
                }
                .encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        )
        .with_data(data);
        let config = MachineConfig {
            entry: 0x10,
            rom_base: 0x10,
            ram_base: 0x40,
            ram_size: 0x40,
            stack_top: 0x80,
            max_cycles: 8,
        };
        let trace = execute(&program, config).unwrap();
        let width = 16usize;
        let rows = crate::reservation_cpu_row::reservation_cpu_rows_from_trace_full(&trace, width)
            .unwrap();
        let cycles = rows.len();
        let (_, _, layout) = reservation_claim_matrices(width, cycles).unwrap();
        let base_cols = layout.total_bits / cycles;
        let (z, _, _, _) = reservation_claim_inputs(width, &rows).unwrap();
        let cpu = crate::reservation_cpu_row::ReservationCpuRow::new(width);
        let mut gated_values = Vec::with_capacity(cycles);
        for cycle in 0..cycles {
            let mut value = 0u64;
            for bit in 0..width {
                let index = cycle * base_cols + cpu.cpu.memory_offset + cpu.cpu.memory.data[bit];
                if z[index].value() == 1 {
                    value |= 1 << bit;
                }
            }
            gated_values.push(F2_128::from(value));
        }
        let full = magnetar_memory::BinaryTwistWitness::from_trace_full_cycles(&trace).unwrap();
        let tables = crate::binary_twist::batch_tables(&full).unwrap();
        let point = (0..cycles.trailing_zeros() as usize)
            .map(|bit| F2_128::from((bit * 7 + 3) as u64))
            .collect::<Vec<_>>();
        let gated_eval = Mle::new(gated_values).unwrap().eval(&point).unwrap();
        let twist_eval = Mle::new(tables.read_value.columns[0].clone())
            .unwrap()
            .eval(&point)
            .unwrap();
        assert_eq!(gated_eval, twist_eval);
    }

    #[test]
    fn aggregate_ram_claim_matches_component_bit_columns() {
        use magnetar_proof::{eq, Mle};
        let mut data = vec![0u8; 8];
        data.copy_from_slice(&0x7788u64.to_le_bytes());
        let program = ProgramImage::new(
            0x10,
            vec![
                Instruction {
                    op: Op::Addi,
                    rd: 1,
                    rs1: 0,
                    rs2: 0,
                    imm: 0x40,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Ld,
                    rd: 2,
                    rs1: 1,
                    rs2: 0,
                    imm: 0,
                    shamt: 0,
                }
                .encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        )
        .with_data(data);
        let config = MachineConfig {
            entry: 0x10,
            rom_base: 0x10,
            ram_base: 0x40,
            ram_size: 0x40,
            stack_top: 0x80,
            max_cycles: 8,
        };
        let trace = execute(&program, config).unwrap();
        let width = 16usize;
        let rows = crate::reservation_cpu_row::reservation_cpu_rows_from_trace_full(&trace, width)
            .unwrap();
        let cycles = rows.len();
        let (_, _, layout) = reservation_claim_matrices(width, cycles).unwrap();
        let base_cols = layout.total_bits / cycles;
        let (z, _, _, _) = reservation_claim_inputs(width, &rows).unwrap();
        let cpu = crate::reservation_cpu_row::ReservationCpuRow::new(width);
        let mut aggregate = Vec::with_capacity(cycles * width);
        for cycle in 0..cycles {
            for bit in 0..width {
                let index = cycle * base_cols + cpu.cpu.memory_offset + cpu.cpu.memory.data[bit];
                aggregate.push(z[index]);
            }
        }
        let bit_bits = width.trailing_zeros() as usize;
        let cycle_bits = cycles.trailing_zeros() as usize;
        let bit_point = (0..bit_bits)
            .map(|bit| F2_128::from((bit * 5 + 1) as u64))
            .collect::<Vec<_>>();
        let cycle_point = (0..cycle_bits)
            .map(|bit| F2_128::from((bit * 7 + 3) as u64))
            .collect::<Vec<_>>();
        let mut point = bit_point.clone();
        point.extend(cycle_point.iter().copied());
        let aggregate_eval = Mle::new(aggregate).unwrap().eval(&point).unwrap();
        let full = magnetar_memory::BinaryTwistWitness::from_trace_full_cycles(&trace).unwrap();
        let tables = crate::binary_twist::batch_tables(&full).unwrap();
        let mut component_eval = F2_128::from(0u64);
        for bit in 0..width {
            let value = Mle::new(tables.read_value_bits[bit].columns[0].clone())
                .unwrap()
                .eval(&cycle_point)
                .unwrap();
            let bits = (0..bit_bits)
                .map(|index| F2_128::from(((bit >> index) & 1) as u64))
                .collect::<Vec<_>>();
            component_eval = component_eval + eq(&bit_point, &bits) * value;
        }
        assert_eq!(aggregate_eval, component_eval);
    }

    #[test]
    fn ram_bit_columns_commit_and_open() {
        use magnetar_pcs::{P3BinaryPcs, P3MosaicPoint};
        use magnetar_proof::Mle;
        let mut data = vec![0u8; 8];
        data.copy_from_slice(&0x7788u64.to_le_bytes());
        let program = ProgramImage::new(
            0x10,
            vec![
                Instruction {
                    op: Op::Addi,
                    rd: 1,
                    rs1: 0,
                    rs2: 0,
                    imm: 0x40,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Ld,
                    rd: 2,
                    rs1: 1,
                    rs2: 0,
                    imm: 0,
                    shamt: 0,
                }
                .encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        )
        .with_data(data);
        let config = MachineConfig {
            entry: 0x10,
            rom_base: 0x10,
            ram_base: 0x40,
            ram_size: 0x40,
            stack_top: 0x80,
            max_cycles: 8,
        };
        let trace = execute(&program, config).unwrap();
        let full = magnetar_memory::BinaryTwistWitness::from_trace_full_cycles(&trace).unwrap();
        let tables = crate::binary_twist::batch_tables(&full).unwrap();
        let mut bit_tables = tables.read_value_bits.clone();
        bit_tables.extend(tables.read_address_bits.clone());
        let columns = bit_tables
            .iter()
            .flat_map(|table| table.columns.clone())
            .collect::<Vec<_>>();
        let table = magnetar_pcs::P3MosaicTable { columns };
        let cycle_bits = full.cycles.trailing_zeros() as usize;
        let point = (0..cycle_bits)
            .map(|bit| F2_128::from((bit * 11 + 5) as u64))
            .collect::<Vec<_>>();
        let pcs = P3BinaryPcs::new(100);
        let commitment = pcs.commit_mosaic(std::slice::from_ref(&table)).unwrap();
        let expected = table
            .columns
            .iter()
            .map(|column| Mle::new(column.clone()).unwrap().eval(&point).unwrap())
            .collect::<Vec<_>>();
        let points = [P3MosaicPoint {
            table: 0,
            point: point.clone(),
            columns: (0..table.columns.len()).collect(),
            next_columns: Vec::new(),
        }];
        let opening = pcs
            .open_mosaic(std::slice::from_ref(&table), &points)
            .unwrap();
        assert!(pcs.verify_mosaic(&opening, &points, &[expected]).unwrap());
        let _ = commitment;
    }

    #[test]
    fn aggregate_ram_address_claim_matches_component_bit_columns() {
        use magnetar_proof::{eq, Mle};
        let mut data = vec![0u8; 8];
        data.copy_from_slice(&0x7788u64.to_le_bytes());
        let program = ProgramImage::new(
            0x10,
            vec![
                Instruction {
                    op: Op::Addi,
                    rd: 1,
                    rs1: 0,
                    rs2: 0,
                    imm: 0x40,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Ld,
                    rd: 2,
                    rs1: 1,
                    rs2: 0,
                    imm: 0,
                    shamt: 0,
                }
                .encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        )
        .with_data(data);
        let config = MachineConfig {
            entry: 0x10,
            rom_base: 0x10,
            ram_base: 0x40,
            ram_size: 0x40,
            stack_top: 0x80,
            max_cycles: 8,
        };
        let trace = execute(&program, config).unwrap();
        let width = 16usize;
        let rows = crate::reservation_cpu_row::reservation_cpu_rows_from_trace_full(&trace, width)
            .unwrap();
        let cycles = rows.len();
        let (_, _, layout) = reservation_claim_matrices(width, cycles).unwrap();
        let base_cols = layout.total_bits / cycles;
        let (z, _, _, _) = reservation_claim_inputs(width, &rows).unwrap();
        let cpu = crate::reservation_cpu_row::ReservationCpuRow::new(width);
        let mut aggregate = Vec::with_capacity(cycles * width);
        for cycle in 0..cycles {
            for bit in 0..width {
                let index =
                    cycle * base_cols + cpu.cpu.memory_offset + cpu.cpu.memory.adder.out[bit];
                aggregate.push(z[index]);
            }
        }
        let bit_bits = width.trailing_zeros() as usize;
        let cycle_bits = cycles.trailing_zeros() as usize;
        let bit_point = (0..bit_bits)
            .map(|bit| F2_128::from((bit * 5 + 1) as u64))
            .collect::<Vec<_>>();
        let cycle_point = (0..cycle_bits)
            .map(|bit| F2_128::from((bit * 7 + 3) as u64))
            .collect::<Vec<_>>();
        let mut point = bit_point.clone();
        point.extend(cycle_point.iter().copied());
        let aggregate_eval = Mle::new(aggregate).unwrap().eval(&point).unwrap();
        let full = magnetar_memory::BinaryTwistWitness::from_trace_full_cycles(&trace).unwrap();
        let tables = crate::binary_twist::batch_tables(&full).unwrap();
        let mut component_eval = F2_128::from(0u64);
        for bit in 0..tables.address_bits {
            let value = Mle::new(tables.read_address_bits[bit].columns[0].clone())
                .unwrap()
                .eval(&cycle_point)
                .unwrap();
            let bits = (0..bit_bits)
                .map(|index| F2_128::from(((bit >> index) & 1) as u64))
                .collect::<Vec<_>>();
            component_eval = component_eval + eq(&bit_point, &bits) * value;
        }
        assert_eq!(aggregate_eval, component_eval);
    }

    #[test]
    fn ram_data_bits_match_twist_read_value() {
        let mut data = vec![0u8; 8];
        data.copy_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());
        let program = ProgramImage::new(
            0x10,
            vec![
                Instruction {
                    op: Op::Addi,
                    rd: 1,
                    rs1: 0,
                    rs2: 0,
                    imm: 0x40,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Ld,
                    rd: 2,
                    rs1: 1,
                    rs2: 0,
                    imm: 0,
                    shamt: 0,
                }
                .encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        )
        .with_data(data);
        let config = MachineConfig {
            entry: 0x10,
            rom_base: 0x10,
            ram_base: 0x40,
            ram_size: 0x40,
            stack_top: 0x80,
            max_cycles: 8,
        };
        let trace = execute(&program, config).unwrap();
        let twist = magnetar_memory::BinaryTwistWitness::from_trace(&trace).unwrap();
        let rows =
            crate::reservation_cpu_row::reservation_cpu_rows_from_trace_full(&trace, 16).unwrap();
        let cpu = crate::reservation_cpu_row::ReservationCpuRow::new(16);
        let (pc, input) = rows
            .iter()
            .find(|(_, input)| matches!(input.cpu, GatedCpuRowInput::Memory { .. }))
            .unwrap();
        let gated_bits = cpu.witness(*pc, *input);
        let twist_value = twist.read_value[0].value();
        for bit in 0..16 {
            assert_eq!(
                gated_bits[cpu.cpu.memory_offset + cpu.cpu.memory.data[bit]],
                ((twist_value >> bit) & 1) == 1,
                "RAM data bit {bit} projection mismatch"
            );
        }
        let mut gated_addr = 0u64;
        for bit in 0..16 {
            if gated_bits[cpu.cpu.memory_offset + cpu.cpu.memory.adder.out[bit]] {
                gated_addr |= 1 << bit;
            }
        }
        let twist_word = twist.read_address.one_hot_or_zero(0);
        assert_eq!(
            gated_addr,
            trace.config.ram_base + 8 * twist_word as u64,
            "RAM address affine projection mismatch"
        );
    }

    #[test]
    fn pc_component_witness_matches_gated_pc_subsegment() {
        let program = ProgramImage::new(
            0x10,
            vec![
                Instruction {
                    op: Op::Addi,
                    rd: 1,
                    rs1: 0,
                    rs2: 0,
                    imm: 9,
                    shamt: 0,
                }
                .encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        );
        let config = MachineConfig {
            entry: 0x10,
            rom_base: 0x10,
            ram_base: 0x40,
            ram_size: 0x40,
            stack_top: 0x80,
            max_cycles: 8,
        };
        let trace = execute(&program, config).unwrap();
        let rows =
            crate::reservation_cpu_row::reservation_cpu_rows_from_trace_full(&trace, 64).unwrap();
        let cpu = crate::reservation_cpu_row::ReservationCpuRow::new(8);
        let pc_row = crate::pc_transition_row::PcTransitionRow::new(8);
        for (pc, input) in &rows {
            let gated_bits = cpu.witness(*pc, *input);
            let pc_bits = pc_row.witness(*pc, *pc, true);
            for bit in 0..8 {
                assert_eq!(
                    gated_bits[cpu.cpu.pc[bit]], pc_bits[pc_row.pc[bit]],
                    "PC bit {bit} projection mismatch"
                );
            }
        }
    }
    #[test]
    fn p3_component_table_multi_column_point() {
        use magnetar_pcs::{P3BinaryPcs, P3MosaicPoint, P3MosaicTable};
        use magnetar_proof::Mle;
        let cycles = 4usize;
        let width = 8usize;
        let len = cycles * width;
        let data = (0..len)
            .map(|index| F2_128::from((index as u64 * 3 + 1) & 1))
            .collect::<Vec<_>>();
        let address = (0..len)
            .map(|index| F2_128::from((index as u64 * 5 + 2) & 1))
            .collect::<Vec<_>>();
        let table = P3MosaicTable {
            columns: vec![data.clone(), address.clone()],
        };
        let other = P3MosaicTable {
            columns: vec![vec![F2_128::from(7u64); len]],
        };
        let point = (0..len.trailing_zeros() as usize)
            .map(|bit| F2_128::from((bit * 9 + 3) as u64))
            .collect::<Vec<_>>();
        let values = vec![
            Mle::new(data).unwrap().eval(&point).unwrap(),
            Mle::new(address).unwrap().eval(&point).unwrap(),
        ];
        let pcs = P3BinaryPcs::with_params(100, 4, 16, 3);
        let commitment = pcs.commit_mosaic(&[other.clone(), table.clone()]).unwrap();
        let points = [P3MosaicPoint {
            table: 1,
            point: point.clone(),
            columns: vec![0, 1],
            next_columns: Vec::new(),
        }];
        let opening = pcs.open_mosaic(&[other, table], &points).unwrap();
        assert!(pcs.verify_mosaic(&opening, &points, &[values]).unwrap());
        let _ = commitment;
    }
    #[test]
    fn p3_component_point_with_many_tables() {
        use magnetar_pcs::{P3BinaryPcs, P3MosaicPoint, P3MosaicTable};
        use magnetar_proof::Mle;
        let len = 64usize;
        let mut tables = Vec::new();
        for table in 0..12 {
            tables.push(P3MosaicTable {
                columns: vec![(0..len)
                    .map(|index| F2_128::from(((index + table * 3) & 1) as u64))
                    .collect()],
            });
        }
        let data = (0..len)
            .map(|index| F2_128::from(((index * 3 + 1) & 1) as u64))
            .collect::<Vec<_>>();
        let address = (0..len)
            .map(|index| F2_128::from(((index * 5 + 2) & 1) as u64))
            .collect::<Vec<_>>();
        tables.push(P3MosaicTable {
            columns: vec![data.clone(), address.clone()],
        });
        let mut points = Vec::new();
        let mut values = Vec::new();
        for (table, table_data) in tables.iter().take(12).enumerate() {
            let point = (0..len.trailing_zeros() as usize)
                .map(|bit| F2_128::from(((bit + table) & 1) as u64))
                .collect::<Vec<_>>();
            values.push(vec![Mle::new(table_data.columns[0].clone())
                .unwrap()
                .eval(&point)
                .unwrap()]);
            points.push(P3MosaicPoint {
                table,
                point,
                columns: vec![0],
                next_columns: Vec::new(),
            });
        }
        let point = (0..len.trailing_zeros() as usize)
            .map(|bit| F2_128::from(((bit * 9 + 3) & 1) as u64))
            .collect::<Vec<_>>();
        values.push(vec![
            Mle::new(data).unwrap().eval(&point).unwrap(),
            Mle::new(address).unwrap().eval(&point).unwrap(),
        ]);
        points.push(P3MosaicPoint {
            table: 12,
            point,
            columns: vec![0, 1],
            next_columns: Vec::new(),
        });
        let pcs = P3BinaryPcs::with_params(100, 4, 16, 3);
        let commitment = pcs.commit_mosaic(&tables).unwrap();
        let opening = pcs.open_mosaic(&tables, &points).unwrap();
        assert!(pcs.verify_mosaic(&opening, &points, &values).unwrap());
        let _ = commitment;
    }
}
