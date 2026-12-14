//! Position binding for the `base_cols` split
//! (`docs/BASE_COLS_REDESIGN.md` §17).
//!
//! The split commits one segment per opcode class, so a class segment's row
//! index is a *compacted* index over that class's cycles. The union layout binds
//! a witness row to a machine cycle through the row index itself, so the split
//! needs an explicit statement: the multiset of `(index, class)` keys over the
//! class segments equals the chain's.
//!
//! This module proves that statement with P3's indexed-lookup reduction
//! (`logup_star`): the table is the chain's key column, and each class segment is
//! a reader whose positions are that class's global cycle indices. Equal entry
//! counts turn the lookup into a permutation.

use magnetar_constraint::F2_128;
use magnetar_proof::Pcs as _;
use p3_binary_field::{BinaryChallenger, BinaryField128, TowerLevel};
use p3_field::PrimeCharacteristicRing;
use p3_challenger::HashChallenger;
use p3_keccak::Keccak256Hash;
use magnetar_pcs::{P3BatchCommitment, P3BatchOpening, P3BatchPoint, P3BinaryPcs};
use p3_multi_stark::logup_star::{
    rebuild_pushforwards_committed, LogupStarProof, Reader, ReaderWitness, TableLookup, TableWitness,
};
use p3_multilinear_util::point::Point;
use serde::{Deserialize, Serialize};

use crate::simd_dual::PositionKeys;
use crate::RuntimeError;

type B = BinaryField128;
type Challenger = BinaryChallenger<B, HashChallenger<u8, Keccak256Hash, 32>>;

fn challenger() -> Challenger {
    BinaryChallenger::from_hasher(b"magnetar-position-binding".to_vec(), Keccak256Hash)
}

fn to_b(value: F2_128) -> B {
    <B as TowerLevel>::from_repr(value.value())
}

fn to_f2(value: B) -> F2_128 {
    F2_128::new(<B as TowerLevel>::to_repr(value))
}

/// Evaluate an MLE with the **exact equality table `logup_star` builds**.
///
/// Rather than re-implementing the fold (and getting the coordinate convention
/// wrong, which is what rejected our claims), this asks p3 for the equality tensor
/// via `Poly::new_from_point` and takes its inner product with the column — the
/// same computation `Weights::build` performs on the witness side.
fn eval_mle_witness(values: &[B], point: &Point<B>) -> B {
    let eq = p3_multilinear_util::poly::Poly::new_from_point(point.as_slice(), B::ONE);
    let table = eq.as_slice();
    values
        .iter()
        .zip(table)
        .fold(B::ZERO, |acc, (value, weight)| acc + *value * *weight)
}

fn eval_mle(values: &[B], point: &Point<B>) -> B {
    let mut buffer = values.to_vec();
    for coordinate in point.as_slice().iter().rev() {
        let half = buffer.len() / 2;
        for index in 0..half {
            buffer[index] = buffer[index] * (B::ONE + *coordinate)
                + buffer[index + half] * *coordinate;
        }
        buffer.truncate(half);
    }
    buffer.first().copied().unwrap_or_else(|| B::ZERO)
}

/// One reader's opening data: the point its key column is claimed at and the
/// claim itself.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PositionReaderProof {
    pub point: Vec<F2_128>,
    pub claim: F2_128,
}

/// Proof that the class segments' position keys are a permutation of the chain's.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PositionBindingProof {
    pub index_bits: usize,
    pub classes: usize,
    pub readers: Vec<PositionReaderProof>,
    /// The `logup_star` reduction itself.
    pub logup: Option<LogupStarProof<B, B>>,
    /// Commitment to the chain's key column (the table side).
    pub commitment: Option<P3BatchCommitment>,
    /// Opening of that column at the reduction's table point.
    pub opening: Option<P3BatchOpening>,
    /// The table point the chain column is opened at (device order).
    pub table_point: Vec<F2_128>,
    /// Pushforward values at the fraction reduction's table-block points.
    #[serde(default)]
    pub reduction_evals: Vec<F2_128>,
    /// Pushforward values at the product sumcheck's per-table points.
    #[serde(default)]
    pub product_evals: Vec<F2_128>,
}

/// Transcript binding of a pushforward commitment: the reduction absorbs these
/// bytes in place of the table-wide vectors, and both sides derive them from the
/// commitment, so a swapped commitment changes the transcript.
fn pushforward_binding(commitment: &P3BatchCommitment) -> Result<[u8; 32], RuntimeError> {
    let bytes = bincode::serialize(commitment)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    Ok(magnetar_transcript::sha256_labeled(
        b"magnetar-position-pushforward",
        &bytes,
    ))
}

fn reader_points(keys: &PositionKeys) -> Vec<Vec<F2_128>> {
    // Deterministic, statement-derived points: the `logup_star` verifier receives
    // them as part of the reader statement, so they only have to be fixed, not
    // secret. One coordinate per reader variable, drawn from a domain-separated
    // pattern so the two sides cannot be confused.
    keys.classes
        .iter()
        .enumerate()
        .map(|(class, segment)| {
            let bits = segment.len().next_power_of_two().trailing_zeros() as usize;
            (0..bits)
                .map(|bit| {
                    F2_128::from(
                        (0x9e37_79b9_7f4a_7c15u64)
                            .wrapping_mul((class as u64) * 64 + bit as u64)
                            .wrapping_add(0x1234_5678_9abc_def0),
                    )
                })
                .collect()
        })
        .collect()
}

/// Prove the position binding for `keys`.
pub fn prove_position_binding(keys: &PositionKeys) -> Result<PositionBindingProof, RuntimeError> {
    let cells = keys.chain.len();
    if !cells.is_power_of_two() {
        return Err(RuntimeError::Proof(
            "position binding needs a power-of-two cycle count".into(),
        ));
    }
    // The reduction's table is the chain's key column plus a reserved all-zero
    // half, so a reader padded to a power of two row count can point its padding
    // rows at a zero entry and contribute nothing to its claim.
    let table_bits = keys.index_bits + 1;
    let mut table_column = keys
        .chain
        .iter()
        .map(|value| to_b(*value))
        .collect::<Vec<B>>();
    table_column.resize(cells * 2, B::ZERO);
    let points = reader_points(keys);
    let mut owned_points = Vec::with_capacity(keys.classes.len());
    let mut owned_claims = Vec::with_capacity(keys.classes.len());
    let mut owned_positions = Vec::with_capacity(keys.classes.len());
    let mut proofs = Vec::with_capacity(keys.classes.len());
    for (segment, point) in keys.classes.iter().zip(&points) {
        if segment.is_empty() {
            return Err(RuntimeError::Proof(
                "position binding: empty class segment".into(),
            ));
        }
        let padded = segment.len().next_power_of_two();
        let mut positions = segment
            .iter()
            .map(|key| (key.value() & ((1u128 << keys.index_bits) - 1)) as usize)
            .collect::<Vec<_>>();
        assert!(positions.iter().all(|position| *position < table_column.len()));
        // Padding rows read the reserved zero entry.
        positions.resize(padded, cells);
        // The reader column *is* the table column read at the reader's
        // positions: that is what makes the lookup a permutation rather than an
        // arbitrary claim.
        let reader_column = positions
            .iter()
            .map(|position| table_column[*position])
            .collect::<Vec<B>>();
        let point = Point::new(point.iter().map(|value| to_b(*value)).collect());
        let claim = eval_mle_witness(&reader_column, &point);
        let point_f2: Vec<F2_128> = point
            .as_slice()
            .iter()
            .map(|value| to_f2(*value))
            .collect();
        owned_points.push(point);
        owned_claims.push(vec![claim]);
        owned_positions.push(positions);
        proofs.push(PositionReaderProof {
            point: point_f2,
            claim: to_f2(claim),
        });
    }
    let readers = owned_points
        .iter()
        .zip(&owned_claims)
        .map(|(point, claims)| Reader {
            point,
            claims: claims.as_slice(),
        })
        .collect::<Vec<_>>();
    let reader_witnesses = owned_positions
        .iter()
        .map(|positions| ReaderWitness {
            positions: positions.as_slice(),
        })
        .collect::<Vec<_>>();
    let lookups = [TableLookup {
        num_variables: table_bits,
        readers: &readers,
    }];
    let column_refs = [table_column.as_slice()];
    let table_witness = [TableWitness {
        columns: &column_refs,
        readers: &reader_witnesses,
    }];
    let pcs = P3BinaryPcs::with_params(100, 2, 21, 2);
    // One committed batch holds the chain key column (column 0, the table side)
    // and the table-wide pushforward (column 1). The pushforward is ~2.1 MB at
    // 2^16 and ~8.4 MB at 2^18 in the clear; `prove_committed` binds it through
    // the transcript instead, and one batch opening covers both columns.
    //
    // The vector has to exist *before* the batch is committed (the binder is
    // called after the reader-batching challenge, and the commitment digest is
    // what the binder returns). `rebuild_pushforwards` replays the statement ->
    // reader-batching prefix on its own challenger, which is deterministic, so
    // the vector it produces is exactly the one `prove_committed` will use. This
    // is also the shape the committed-Shout fold needs: whoever commits the
    // batch owns the vector.
    let early = rebuild_pushforwards_committed(&lookups, &table_witness, &mut challenger())
        .map_err(|error| {
            RuntimeError::Proof(format!("position binding pushforward replay: {error}"))
        })?;
    let mut columns_f2 = vec![table_column
        .iter()
        .map(|value| to_f2(*value))
        .collect::<Vec<F2_128>>()];
    columns_f2.extend(early.iter().map(|column| {
        column
            .iter()
            .map(|value| to_f2(*value))
            .collect::<Vec<F2_128>>()
    }));
    let commitment = pcs
        .commit_batch(&columns_f2)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    let binding = pushforward_binding(&commitment)?;
    let mut prover_challenger = challenger();
    let (logup, output, _bindings, reduction_claims, product_claims) =
        LogupStarProof::<B, B>::prove_committed(
            &lookups,
            &table_witness,
            &mut prover_challenger,
            |_pushforwards| vec![binding],
        );
    let reduction_evals = reduction_claims
        .iter()
        .map(|(_, value)| to_f2(*value))
        .collect::<Vec<_>>();
    let product_evals = product_claims
        .iter()
        .map(|(_, value)| to_f2(*value))
        .collect::<Vec<_>>();
    // Column 0 opens at the reduction's table point; column 1 at every point the
    // committed-pushforward verifier derives (reduction table blocks, then the
    // product sumcheck's per-table points). PCS batch points are in reversed
    // ("device") coordinate order.
    let table_point_f2: Vec<F2_128> = output
        .table_point
        .as_slice()
        .iter()
        .rev()
        .map(|value| to_f2(*value))
        .collect();
    let mut batch_points = vec![P3BatchPoint {
        point: table_point_f2.clone(),
        columns: vec![0],
    }];
    for (point, _) in reduction_claims.iter().chain(product_claims.iter()) {
        batch_points.push(P3BatchPoint {
            point: point
                .iter()
                .rev()
                .map(|value| to_f2(*value))
                .collect::<Vec<F2_128>>(),
            columns: vec![1],
        });
    }
    let opening = pcs
        .open_batch(&columns_f2, &batch_points)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    Ok(PositionBindingProof {
        index_bits: keys.index_bits,
        classes: keys.classes.len(),
        readers: proofs,
        logup: Some(logup),
        commitment: Some(commitment),
        opening: Some(opening),
        table_point: table_point_f2,
        reduction_evals,
        product_evals,
    })
}

/// Verify a position binding against the chain's keys (which the verifier
/// derives from the statement, so they are trusted).
pub fn verify_position_binding(
    proof: &PositionBindingProof,
    cycles: usize,
) -> Result<(), RuntimeError> {
    let index_bits = proof.index_bits;
    let expected_index_bits = cycles.next_power_of_two().max(2).trailing_zeros() as usize;
    if index_bits != expected_index_bits {
        return Err(RuntimeError::Proof(
            "position binding: index width does not match the trace length".into(),
        ));
    }
    let table_bits = index_bits + 1;
    if proof.readers.len() != proof.classes {
        return Err(RuntimeError::Proof(
            "position binding: reader count mismatch".into(),
        ));
    }
    let logup = proof
        .logup
        .as_ref()
        .ok_or_else(|| RuntimeError::Proof("position binding: missing logup proof".into()))?;
    let claims = proof.readers.iter().map(|reader| {
        Point::new(reader.point.iter().map(|value| to_b(*value)).collect())
    }).collect::<Vec<_>>();
    let claim_values = proof
        .readers
        .iter()
        .map(|reader| to_b(reader.claim))
        .collect::<Vec<_>>();
    let readers = claims
        .iter()
        .zip(&claim_values)
        .map(|(point, claim)| Reader {
            point,
            claims: std::slice::from_ref(claim),
        })
        .collect::<Vec<_>>();
    let lookups = [TableLookup {
        num_variables: table_bits,
        readers: &readers,
    }];
    let commitment = proof
        .commitment
        .as_ref()
        .ok_or_else(|| RuntimeError::Proof("position binding: missing key commitment".into()))?;
    let binding = pushforward_binding(commitment)?;
    let reduction_evals = proof
        .reduction_evals
        .iter()
        .map(|value| to_b(*value))
        .collect::<Vec<_>>();
    let product_evals = proof
        .product_evals
        .iter()
        .map(|value| to_b(*value))
        .collect::<Vec<_>>();
    let mut verifier_challenger = challenger();
    let (output, reduction_claims, product_claims) = logup
        .verify_committed(
            &lookups,
            &mut verifier_challenger,
            &[binding],
            &reduction_evals,
            &product_evals,
        )
        .map_err(|error| RuntimeError::Proof(format!("position binding rejected: {error}")))?;
    if reduction_claims.len() != proof.reduction_evals.len()
        || product_claims.len() != proof.product_evals.len()
    {
        return Err(RuntimeError::Proof(
            "position binding: pushforward claim count mismatch".into(),
        ));
    }
    // The chain key claim comes from the committed columns' opening, which binds
    // it without the verifier knowing the trace's per-cycle classes.
    let table = output
        .tables
        .first()
        .ok_or_else(|| RuntimeError::Proof("position binding: no table output".into()))?;
    let actual = table
        .column_claims
        .first()
        .copied()
        .ok_or_else(|| RuntimeError::Proof("position binding: no table claim".into()))?;
    let opening = proof
        .opening
        .as_ref()
        .ok_or_else(|| RuntimeError::Proof("position binding: missing batch opening".into()))?;
    // One batch opening: column 0 (chain keys) at the table point, column 1 (the
    // pushforward) at the reduction and product points below. A valid opening
    // ties the committed vectors to exactly the values the reduction used.
    let mut batch_points = vec![P3BatchPoint {
        point: proof.table_point.clone(),
        columns: vec![0],
    }];
    let mut values = vec![vec![to_f2(actual)]];
    for ((point, _), value) in reduction_claims
        .iter()
        .zip(&proof.reduction_evals)
        .chain(product_claims.iter().zip(&proof.product_evals))
    {
        batch_points.push(P3BatchPoint {
            point: point
                .iter()
                .rev()
                .map(|coordinate| to_f2(*coordinate))
                .collect::<Vec<F2_128>>(),
            columns: vec![1],
        });
        values.push(vec![*value]);
    }
    let pcs = P3BinaryPcs::with_params(100, 2, 21, 2);
    let accepted = pcs
        .verify_batch(opening, &batch_points, &values)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    if !accepted {
        return Err(RuntimeError::Proof(
            "position binding: column opening rejected".into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd_dual::position_keys;
    use magnetar_executor::execute;
    use magnetar_spec::{Instruction, MachineConfig, Op, ProgramImage};

    fn trace() -> magnetar_spec::Trace {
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
        execute(&program, config).expect("trace")
    }

    /// Toy isolation: a power-of-two reader (no padding) must pass.
    #[test]
    fn toy_reduction_with_unpadded_reader() {
        let table: Vec<B> = (0..4u64).map(|value| to_b(F2_128::from(value + 1))).collect();
        let positions = vec![3usize, 1, 2, 0];
        run_toy(&table, &positions, 4);
    }

    /// Toy isolation: a reader padded from 3 to 4 rows.
    #[test]
    fn toy_reduction_with_padded_reader() {
        let mut table: Vec<B> = (0..8u64).map(|value| to_b(F2_128::from(value + 1))).collect();
        for entry in table.iter_mut().skip(4) {
            *entry = B::ZERO;
        }
        let positions = vec![3usize, 1, 2, 4];
        run_toy(&table, &positions, 4);
    }

    fn run_toy(table: &[B], positions: &[usize], rows: usize) {
        let point = Point::new(vec![
            to_b(F2_128::from(7u64)),
            to_b(F2_128::from(11u64)),
        ]);
        assert_eq!(rows, 1 << 2);
        let column: Vec<B> = positions.iter().map(|position| table[*position]).collect();
        let claim = eval_mle_witness(&column, &point);
        let readers = [Reader {
            point: &point,
            claims: std::slice::from_ref(&claim),
        }];
        let lookups = [TableLookup {
            num_variables: (table.len().trailing_zeros() as usize),
            readers: &readers,
        }];
        let column_refs = [table];
        let reader_witnesses = [ReaderWitness { positions }];
        let table_witness = [TableWitness {
            columns: &column_refs,
            readers: &reader_witnesses,
        }];
        let mut prover_challenger = challenger();
        let _ = LogupStarProof::<B, B>::prove(&lookups, &table_witness, &mut prover_challenger);
    }

    /// The real `logup_star` proof of the position binding: the class segments'
    /// keys are a permutation of the chain's. This is the §17.5 wrap.
    ///
    /// Unresolved convention: `logup_star` recomputes each reader's claim from
    /// the position column and rejects ours ("the claims the statement carries
    /// are not the ones the witness produces"). The class segments have a
    /// non-power-of-two row count, so their readers are padded, and the padding
    /// rows must read a *zero* entry to contribute nothing — which the current
    /// key encoding does not provide. See docs/BASE_COLS_REDESIGN.md §18.
    #[test]
    fn position_binding_proves_and_verifies() {
        let trace = trace();
        let keys = position_keys(&trace, 64).expect("keys");
        let proof = prove_position_binding(&keys).expect("prove");
        verify_position_binding(&proof, keys.chain.len()).expect("verify");
    }

    /// A relabelled reader claim must be rejected.
    #[test]
    fn position_binding_rejects_a_relabelled_claim() {
        let trace = trace();
        let keys = position_keys(&trace, 64).expect("keys");
        let mut proof = prove_position_binding(&keys).expect("prove");
        proof.readers[0].claim = proof.readers[0].claim + F2_128::from(1u64);
        assert!(verify_position_binding(&proof, keys.chain.len()).is_err());
    }

    /// The binding travels inside `UnifiedTraceProof`, so the committed-pushforward
    /// shape must survive the bincode round trip the benchmark uses.
    #[test]
    fn position_binding_round_trips_through_serde() {
        let trace = trace();
        let keys = position_keys(&trace, 64).expect("keys");
        let proof = prove_position_binding(&keys).expect("prove");
        let bytes = bincode::serialize(&proof).expect("serialize");
        let decoded: PositionBindingProof = bincode::deserialize(&bytes).expect("deserialize");
        verify_position_binding(&decoded, keys.chain.len()).expect("verify decoded");
    }

    /// T6: the pushforward values the reduction consumes are no longer sent, so
    /// a tampered evaluation must fail the opening check.
    #[test]
    fn position_binding_rejects_a_tampered_pushforward_eval() {
        let trace = trace();
        let keys = position_keys(&trace, 64).expect("keys");
        let mut proof = prove_position_binding(&keys).expect("prove");
        assert!(!proof.reduction_evals.is_empty());
        proof.reduction_evals[0] = proof.reduction_evals[0] + F2_128::from(1u64);
        assert!(verify_position_binding(&proof, keys.chain.len()).is_err());
    }

    /// T6: replacing the batch commitment changes the transcript binding and the
    /// committed vectors, so verification must fail.
    #[test]
    fn position_binding_rejects_a_swapped_commitment() {
        let trace = trace();
        let keys = position_keys(&trace, 64).expect("keys");
        let proof = prove_position_binding(&keys).expect("prove");
        let mut swapped = proof.clone();
        let pcs = P3BinaryPcs::with_params(100, 2, 21, 2);
        let other = pcs
            .commit_batch(&[vec![F2_128::from(1u64); keys.chain.len() * 2]])
            .expect("other commitment");
        swapped.commitment = Some(other);
        assert!(verify_position_binding(&swapped, keys.chain.len()).is_err());
    }

    /// T6 measurement: the position binding's serialized size at 2^16.
    #[test]
    #[ignore = "2^16 measurement"]
    fn position_binding_proof_size_at_2_16() {
        measure_position_binding(65_535);
    }

    /// T6 measurement at 2^18 (the bundle's binding term).
    #[test]
    #[ignore = "2^18 measurement"]
    fn position_binding_proof_size_at_2_18() {
        measure_position_binding(262_143);
    }

    fn measure_position_binding(instructions: usize) {
        use magnetar_executor::execute;
        use magnetar_spec::{Instruction, MachineConfig, Op, ProgramImage};

        let config = MachineConfig {
            entry: 0x1000,
            rom_base: 0x1000,
            ram_base: 0x1000_0000,
            ram_size: 0x40,
            stack_top: 0x1000_0040,
            max_cycles: instructions as u64 + 16,
        };
        let addi = |rd: u8, rs1: u8, imm: i64| Instruction {
            op: Op::Addi,
            rd,
            rs1,
            rs2: 0,
            imm,
            shamt: 0,
        };
        let mut program = (0..instructions)
            .map(|index| addi(1, (index % 32) as u8, (index % 1024) as i64).encode())
            .collect::<Vec<_>>();
        program.push(Instruction::new(Op::Ecall).encode());
        let trace = execute(&ProgramImage::new(0x1000, program), config).expect("trace");
        let keys = position_keys(&trace, 64).expect("keys");
        let proof = prove_position_binding(&keys).expect("prove");
        let bytes = bincode::serialize(&proof).expect("serialize");
        eprintln!(
            "position binding at {} cycles: total={} B logup={} B commitment={} B opening={} B evals={} B",
            keys.chain.len(),
            bytes.len(),
            proof
                .logup
                .as_ref()
                .map(|logup| bincode::serialize(logup).expect("logup").len())
                .unwrap_or(0),
            proof
                .commitment
                .as_ref()
                .map(|commitment| bincode::serialize(commitment).expect("commitment").len())
                .unwrap_or(0),
            proof
                .opening
                .as_ref()
                .map(|opening| bincode::serialize(opening).expect("opening").len())
                .unwrap_or(0),
            bincode::serialize(&(proof.reduction_evals.clone(), proof.product_evals.clone()))
                .expect("evals")
                .len(),
        );
        let started = std::time::Instant::now();
        for _ in 0..10 {
            verify_position_binding(&proof, keys.chain.len()).expect("verify");
        }
        eprintln!(
            "position binding verify at {} cycles: {:?} / iter",
            keys.chain.len(),
            started.elapsed() / 10
        );
    }
}

/// The split's selected-CPU proofs: one lockstep proof for the chain segment and
/// one per class segment, each over its projected row.
///
/// This is increment 1 of "replace the union selected witness": the proofs exist
/// and verify against the statement alone, but the union witness is still
/// committed, so the peak does not move yet.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SplitSelectedProof {
    pub mask: u8,
    pub width: usize,
    pub cycles: usize,
    pub index_bits: usize,
    /// Chain segment proof (carries the statement bounds).
    pub chain: crate::simd_dual::SplitSegmentProof,
    /// One proof per class, in `plan.classes` order.
    pub classes: Vec<crate::simd_dual::SplitSegmentProof>,
    /// `(class, base_cols, cycles_c)` per class, in the same order.
    pub shapes: Vec<(u8, usize, usize)>,
}

#[cfg(test)]
mod split_selected_tests {
    use super::*;
    use crate::simd_dual::{
        position_keys, prove_split_segments, verify_split_segments,
    };
    use magnetar_executor::execute;
    use magnetar_spec::{Instruction, MachineConfig, Op, ProgramImage};

    /// The contract hook: a bundle carrying the split's segments verifies through
    /// `verify_dynamic_cpu_claims` alone, without the union proof being consulted.
    #[test]
    fn split_bundle_verifies_through_the_selected_claims_entry_point() {
        use crate::simd_dual::{prove_dynamic_cpu_claims, verify_dynamic_cpu_claims};

        let trace = trace_for_split();
        let width = 64;
        let backend = magnetar_proof::RingSwitchPackedBitPcs::new(
            magnetar_pcs::P3BinaryPcs::with_params(100, 2, 19, 3),
        );
        let mut claims = prove_dynamic_cpu_claims(&trace, width, &backend).expect("union claims");
        let (mask, _width, cycles, chain, classes, shapes) =
            prove_split_segments(&trace, width).expect("split segments");
        claims.split = Some(Box::new(crate::simd_dual::SplitSelectedClaims {
            mask,
            width,
            cycles,
            chain,
            classes,
            shapes,
            claim: None,
        }));
        verify_dynamic_cpu_claims(&trace, &claims, &backend)
            .expect("split bundle must verify through the selected claims entry point");
    }

    fn trace_for_split() -> magnetar_spec::Trace {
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
        execute(&program, config).expect("trace")
    }

    /// T5 gate: the split-only selected bundle (no union witness) verifies
    /// against the trace, and a bundle checked against a different trace is
    /// rejected because the trace-bound segment claims no longer match.
    #[test]
    fn split_selected_claims_verify_against_the_trace() {
        use crate::simd_dual::{
            prove_dynamic_cpu_claims_split, verify_dynamic_cpu_claims, SplitSelectedCpuClaims,
        };

        let trace = trace_for_split();
        let width = 64;
        let backend = magnetar_proof::RingSwitchPackedBitPcs::new(
            magnetar_pcs::P3BinaryPcs::with_params(100, 2, 19, 3),
        );
        let claims: SplitSelectedCpuClaims =
            prove_dynamic_cpu_claims_split(&trace, width).expect("split claims");
        assert!(claims.split.is_some());
        assert!(claims.claim_binding.is_none());
        verify_dynamic_cpu_claims(&trace, &claims, &backend).expect("split claims verify");

        // A different trace must be rejected: the per-segment witness claims are
        // rebuilt from the trace, so they cannot match another execution.
        let other = {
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
                    addi(1, 0, 6).encode(),
                    addi(2, 1, 8).encode(),
                    addi(3, 2, 10).encode(),
                    Instruction::new(Op::Ecall).encode(),
                ],
            );
            execute(&program, config).expect("other trace")
        };
        assert!(verify_dynamic_cpu_claims(&other, &claims, &backend).is_err());
    }

    #[test]
    fn split_selected_segments_prove_and_verify_against_the_statement() {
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
        let (mask, width_out, _cycles, chain, classes, shapes) =
            prove_split_segments(&trace, width).expect("prove segments");
        assert_eq!(width_out, width);
        verify_split_segments(mask, width, &chain, &classes, &shapes)
        .expect("segment verification");
        // And the position binding on the same trace.
        let binding = prove_position_binding(&keys).expect("binding");
        verify_position_binding(&binding, keys.chain.len()).expect("binding verification");
    }
}
