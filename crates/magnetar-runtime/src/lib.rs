//! Reference runtime and proof-backend boundary.
//!
//! `ReferencePipeline` executes and checks a trace end to end. It is not a
//! prover: `UnimplementedBackend` makes the missing cryptographic backend
//! explicit rather than returning a misleading "proof".

pub mod bound_rows;
pub mod univariate_skip;
pub mod zerocheck;

pub mod access_statement;
pub mod amo_add_row;
pub mod amo_bundle;
pub mod amo_logic_row;
pub mod amo_minmax_row;
pub mod aux_statement;
pub mod binary_router;
pub mod binary_shout;
pub mod binary_twist;
pub mod binary_twist_address;
pub mod branch_row;
pub mod claim_native;
pub mod claim_shout;
pub mod access_table;
pub mod access_verify;
pub mod v4_verify;
pub mod claim_table;
pub mod linear_twist;
pub mod local_shared;
pub mod local_twist;
pub mod logup_shout;
pub mod cpu_shape;
pub mod div_row;
pub mod gated_aux;
pub mod gated_bundle;
pub mod gated_recursion;
pub mod gated_register;
pub mod gated_shift;
pub mod lr_row;
pub mod mul_row;
pub mod packed_router;
pub mod packed_select;
pub mod packed_shout;
pub mod pc_row;
pub mod pc_target_row;
pub mod pc_transition_row;
pub mod protocol;
pub mod register_twist;
pub mod reservation_cpu_row;
pub mod reservation_row;
pub mod sc_row;
pub mod signed_div_row;
pub mod simd_cpu;
pub mod shared_twist;
pub mod simd_dual;
pub mod simd_f2;
pub mod simd_full;
pub mod simd_memory;
pub mod trace_claims;
pub mod virtual_onehot;
pub mod trace_commitment;
pub mod unified_gated;
pub mod virtual_claims;
pub mod word_div_row;

mod verify_profile;

use crate::binary_router::{
    prove_binary_router_claims, verify_binary_router_claims, BinaryRouterWitness, RouterMode,
};
use crate::binary_shout::{
    prove_binary_shout_claims, verify_binary_shout_claims, BinaryShoutWitness,
};
use crate::binary_twist::{
    prove_binary_twist_claims, prove_binary_twist_ram, verify_binary_twist_claims,
    verify_binary_twist_ram, BatchTables, BinaryTwistRamProof, MosaicClaims,
};

use magnetar_constraint::{
    Constraint, ConstraintSystem, Expr, LayoutError, MemoryKind, RoutingKind, Segment, SegmentKind,
    SegmentOwner, Witness, WitnessLayout, F2_128,
};
use magnetar_cpu::{check_trace, CpuError};
use magnetar_executor::{execute_with_io, ExecError, ExecutionIo};
use magnetar_memory::{check_memory, BinaryTwistWitness, MemoryError, MemoryReport};
use magnetar_pcs::{
    MerklePath, MerkleTree, NaiveCommitment, NaiveMerklePcs, P3BinaryPcs, P3Commitment,
    P3MosaicCommitment, P3MosaicOpening, P3Opening,
};
use magnetar_preprocess::{preprocess, PreprocessError, PreprocessedProgram};
use magnetar_proof::{
    prove_lockstep, prove_spartan, verify_lockstep, verify_spartan, witness_vector, LockstepClaims,
    LockstepProof, Pcs, SpartanError, SpartanProof,
};
use magnetar_recursion::{ChainedChunk, ChainedProof, ChainedRecursion, ChunkPlan, RecursionError};
use magnetar_spec::{decode, decode_compressed, MachineConfig, MachineState, ProgramImage, Trace};
use magnetar_transcript::sha256;
use thiserror::Error;

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Statement {
    pub program_hash: [u8; 32],
    pub rom: Vec<u32>,
    pub trace_commitment: [u8; 32],
    pub trace_claim_root: [u8; 32],
    pub access_statement_digest: [u8; 32],
    pub config: MachineConfig,
    pub initial_state: MachineState,
    pub initial_ram: Vec<u8>,
    pub final_state: MachineState,
    pub trace_len: u64,
    pub output: Vec<u8>,
    pub input: Vec<u8>,
    pub halted: bool,
    pub exit_code: Option<u64>,
}

#[derive(Clone, Debug)]
pub struct ReferenceOutcome {
    pub preprocessed: PreprocessedProgram,
    pub trace: Trace,
    pub memory: MemoryReport,
    pub layout: WitnessLayout,
    pub chunk_plan: ChunkPlan,
    pub statement: Statement,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ReferencePipeline;

impl ReferencePipeline {
    pub fn run(
        image: &ProgramImage,
        config: MachineConfig,
        chunk_size: usize,
    ) -> Result<ReferenceOutcome, RuntimeError> {
        Self::run_with_io(image, config, chunk_size, &mut ExecutionIo::default())
    }

    /// Run the reference pipeline after applying the fixed register-shift
    /// expansion. Programs that cannot be expanded run unchanged.
    pub fn run_expanded(
        image: &ProgramImage,
        config: MachineConfig,
        chunk_size: usize,
    ) -> Result<ReferenceOutcome, RuntimeError> {
        Self::run_expanded_with_io(image, config, chunk_size, &mut ExecutionIo::default())
    }

    pub fn run_expanded_with_io(
        image: &ProgramImage,
        config: MachineConfig,
        chunk_size: usize,
        io: &mut ExecutionIo,
    ) -> Result<ReferenceOutcome, RuntimeError> {
        let expanded = magnetar_executor::shift_expand::expand_register_shifts(image)
            .unwrap_or_else(|| image.clone());
        let preprocessed = preprocess(&expanded, config)?;
        let trace = execute_with_io(&expanded, preprocessed.config.clone(), io)?;
        check_trace(&trace)?;
        let memory = check_memory(&trace)?;
        let layout = preprocessed.layout(trace.len())?;
        let chunk_plan = ChunkPlan::new(trace.len(), chunk_size)?;
        let statement = Statement {
            program_hash: program_hash(&expanded),
            rom: trace.rom.clone(),
            trace_commitment: trace_digest(&trace),
            trace_claim_root: crate::claim_table::statement_claim_root(&trace),
            access_statement_digest: statement_access_digest(&trace),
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
        Ok(ReferenceOutcome {
            preprocessed,
            trace,
            memory,
            layout,
            chunk_plan,
            statement,
        })
    }

    pub fn run_with_io(
        image: &ProgramImage,
        config: MachineConfig,
        chunk_size: usize,
        io: &mut ExecutionIo,
    ) -> Result<ReferenceOutcome, RuntimeError> {
        let preprocessed = preprocess(image, config)?;
        let trace = execute_with_io(image, preprocessed.config.clone(), io)?;
        check_trace(&trace)?;
        let memory = check_memory(&trace)?;
        let layout = preprocessed.layout(trace.len())?;
        let chunk_plan = ChunkPlan::new(trace.len(), chunk_size)?;
        let statement = Statement {
            program_hash: program_hash(image),
            rom: trace.rom.clone(),
            trace_commitment: trace_digest(&trace),
            trace_claim_root: crate::claim_table::statement_claim_root(&trace),
            access_statement_digest: statement_access_digest(&trace),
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
        Ok(ReferenceOutcome {
            preprocessed,
            trace,
            memory,
            layout,
            chunk_plan,
            statement,
        })
    }
}

/// Load a statically linked RV64 ELF into the Harvard image and run the
/// reference pipeline over it.
pub fn run_guest_elf(
    bytes: &[u8],
    config: MachineConfig,
    chunk_size: usize,
    io: &mut ExecutionIo,
) -> Result<ReferenceOutcome, RuntimeError> {
    let loaded = magnetar_guest::load_elf(bytes, config)?;
    ReferencePipeline::run_with_io(&loaded.image, loaded.config, chunk_size, io)
}

/// Preprocess a program after applying the fixed register-shift expansion.
pub fn preprocess_expanded(
    image: &ProgramImage,
    config: MachineConfig,
) -> Result<PreprocessedProgram, RuntimeError> {
    let expanded = magnetar_executor::shift_expand::expand_register_shifts(image)
        .unwrap_or_else(|| image.clone());
    preprocess(&expanded, config).map_err(Into::into)
}

pub fn program_hash(image: &ProgramImage) -> [u8; 32] {
    rom_hash(&image.rom)
}

pub fn rom_hash(rom: &[u32]) -> [u8; 32] {
    let mut bytes = Vec::with_capacity(rom.len() * 4);
    for word in rom {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    sha256(&bytes)
}

/// Access statement digest for M5b (`H("magnetar-access-v4" || table_root)`)
/// when the committed access columns are enabled; otherwise the classic O(rows)
/// digest from the trace claims (default path unchanged).
///
/// Public so the testkit statement constructors derive the same digest as the
/// runtime instead of hard-coding the classic one.
pub fn statement_access_digest(trace: &Trace) -> [u8; 32] {
    if crate::access_table::access_columns_enabled() && crate::claim_table::claims_v4_enabled() {
        // M5c: the digest must derive from the SAME claim-table commitment the
        // v4 statement root binds. In split mode that component is the split
        // claim root, not the union table root.
        if crate::simd_dual::split_mode_enabled() {
            if let Ok(split) =
                crate::simd_dual::split_claim_statement(trace, crate::claim_table::CLAIM_TABLE_WIDTH)
            {
                return crate::access_table::access_statement_digest(&split.root);
            }
        }
        // The host-side `T_access` columns worked out
        // in M5b phase 1 are not part of that commitment yet, so deriving from
        // the combined table would leave the digest unbound.
        if let Ok(schema) = crate::claim_table::claim_table_columns(trace) {
            let bits = crate::claim_table::claim_table_bits(&schema);
            if let Ok(commitment) = crate::claim_table::commit_claim_table(&bits) {
                let table_root = crate::claim_table::claim_table_root(&commitment);
                return crate::access_table::access_statement_digest(&table_root);
            }
        }
    }
    crate::access_statement::AccessStatement::from_trace(trace).digest()
}

/// Canonical digest of every row field used by the CPU and access proofs.
pub fn trace_digest(trace: &Trace) -> [u8; 32] {
    let mut bytes = Vec::with_capacity(160 + trace.rows.len() * 80);
    bytes.extend_from_slice(b"magnetar-trace-v6");
    bytes.extend_from_slice(&trace.config.entry.to_le_bytes());
    bytes.extend_from_slice(&trace.config.rom_base.to_le_bytes());
    bytes.extend_from_slice(&trace.config.ram_base.to_le_bytes());
    bytes.extend_from_slice(&(trace.config.ram_size as u64).to_le_bytes());
    bytes.extend_from_slice(&trace.config.stack_top.to_le_bytes());
    bytes.extend_from_slice(&trace.config.max_cycles.to_le_bytes());
    bytes.extend_from_slice(&(trace.rom.len() as u64).to_le_bytes());
    for word in &trace.rom {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    for state in [&trace.initial_state, &trace.final_state] {
        bytes.extend_from_slice(&state.pc.to_le_bytes());
        for register in state.regs {
            bytes.extend_from_slice(&register.to_le_bytes());
        }
    }
    bytes.extend_from_slice(&(trace.initial_ram.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&trace.initial_ram);
    bytes.extend_from_slice(&(trace.rows.len() as u64).to_le_bytes());
    for row in &trace.rows {
        bytes.extend_from_slice(&row.cycle.to_le_bytes());
        bytes.extend_from_slice(&row.pc.to_le_bytes());
        bytes.extend_from_slice(&row.next_pc.to_le_bytes());
        bytes.extend_from_slice(&row.instruction_word.to_le_bytes());
        bytes.push(row.instruction_len);
        bytes.extend_from_slice(&row.rs1_val.to_le_bytes());
        bytes.extend_from_slice(&row.rs2_val.to_le_bytes());
        bytes.extend_from_slice(&row.rd_val.to_le_bytes());
        for slot in [row.rs1, row.rs2, row.rd] {
            match slot {
                Some(index) => {
                    bytes.push(1);
                    bytes.push(index as u8);
                }
                None => bytes.push(0),
            }
        }
        match row.mem {
            Some(access) => {
                bytes.push(1);
                bytes.extend_from_slice(&access.addr.to_le_bytes());
                bytes.extend_from_slice(&access.value.to_le_bytes());
                bytes.push(access.width);
                bytes.push(u8::from(access.is_write));
            }
            None => bytes.push(0),
        }
        bytes.extend_from_slice(&(row.extra_mem.len() as u64).to_le_bytes());
        for access in &row.extra_mem {
            bytes.extend_from_slice(&access.addr.to_le_bytes());
            bytes.extend_from_slice(&access.value.to_le_bytes());
            bytes.push(access.width);
            bytes.push(u8::from(access.is_write));
        }
        for reservation in [row.reservation_before, row.reservation_after] {
            match reservation {
                Some(addr) => {
                    bytes.push(1);
                    bytes.extend_from_slice(&addr.to_le_bytes());
                }
                None => bytes.push(0),
            }
        }
        match row.syscall {
            Some(syscall) => {
                bytes.push(1);
                bytes.extend_from_slice(&syscall.number.to_le_bytes());
                for arg in syscall.args {
                    bytes.extend_from_slice(&arg.to_le_bytes());
                }
            }
            None => bytes.push(0),
        }
    }
    bytes.push(u8::from(trace.halted));
    match trace.exit_code {
        Some(code) => {
            bytes.push(1);
            bytes.extend_from_slice(&code.to_le_bytes());
        }
        None => bytes.push(0),
    }
    bytes.extend_from_slice(&(trace.io_output.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&trace.io_output);
    bytes.extend_from_slice(&(trace.io_input.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&trace.io_input);
    sha256(&bytes)
}

pub trait Prover {
    type Statement;
    type Witness;
    type Proof;
    type Error;

    fn prove(
        &self,
        statement: &Self::Statement,
        witness: &Self::Witness,
    ) -> Result<Self::Proof, Self::Error>;
}

pub trait Verifier {
    type Statement;
    type Proof;
    type Error;

    fn verify(&self, statement: &Self::Statement, proof: &Self::Proof)
        -> Result<bool, Self::Error>;
}

pub type CpuSpartanProof = SpartanProof<P3Commitment, P3Opening>;

/// A CPU Spartan proof whose PCS opening also carries auxiliary tables.
pub type MosaicSpartanProof = LockstepProof<P3MosaicCommitment, P3MosaicOpening>;

/// Reference proof backend: Spartan over the constraint IR with the P3
/// multilinear binary-field PCS.
#[derive(Clone, Copy, Debug, Default)]
pub struct ConstraintProofBackend;

impl ConstraintProofBackend {
    fn pcs_for(system: &ConstraintSystem) -> P3BinaryPcs {
        if system.num_vars >= 1 << 12 {
            P3BinaryPcs::with_params(100, 4, 20, 3)
        } else if system.num_vars >= 1 << 10 {
            P3BinaryPcs::with_params(100, 3, 22, 2)
        } else if system.num_vars >= 1 << 9 {
            P3BinaryPcs::with_params(100, 3, 21, 2)
        } else {
            P3BinaryPcs::with_params(100, 3, 18, 1)
        }
    }
}

impl Prover for ConstraintProofBackend {
    type Statement = ConstraintSystem;
    type Witness = Witness;
    type Proof = CpuSpartanProof;
    type Error = RuntimeError;

    fn prove(
        &self,
        statement: &ConstraintSystem,
        witness: &Witness,
    ) -> Result<Self::Proof, Self::Error> {
        Ok(prove_spartan(
            statement,
            witness,
            &Self::pcs_for(statement),
        )?)
    }
}

impl Verifier for ConstraintProofBackend {
    type Statement = ConstraintSystem;
    type Proof = CpuSpartanProof;
    type Error = RuntimeError;

    fn verify(
        &self,
        statement: &ConstraintSystem,
        proof: &Self::Proof,
    ) -> Result<bool, Self::Error> {
        verify_spartan(statement, proof, &Self::pcs_for(statement))?;
        Ok(true)
    }
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct CommittedMemory {
    pub addr_bits: usize,
    pub values: Vec<F2_128>,
    pub commitment: NaiveCommitment,
    pub pcs: NaiveMerklePcs,
    #[serde(skip)]
    pub tree: Option<MerkleTree>,
}

impl CommittedMemory {
    pub fn new(addr_bits: usize, values: Vec<F2_128>) -> Result<Self, RuntimeError> {
        let len = 1usize
            .checked_shl(addr_bits as u32)
            .ok_or(RuntimeError::InvalidMemoryTable)?;
        if values.len() != len {
            return Err(RuntimeError::InvalidMemoryTable);
        }
        let leaves = values
            .iter()
            .map(|value| value.value().to_le_bytes().to_vec())
            .collect();
        let tree = MerkleTree::from_leaves(leaves)
            .map_err(|error| RuntimeError::Proof(error.to_string()))?;
        let pcs = NaiveMerklePcs;
        let commitment =
            Pcs::commit(&pcs, &values).map_err(|error| RuntimeError::Proof(error.to_string()))?;
        Ok(Self {
            addr_bits,
            values,
            commitment,
            pcs,
            tree: Some(tree),
        })
    }

    pub fn value(&self, addr: u64) -> Option<F2_128> {
        usize::try_from(addr)
            .ok()
            .and_then(|index| self.values.get(index))
            .copied()
    }

    fn tree(&self) -> Result<&MerkleTree, RuntimeError> {
        self.tree
            .as_ref()
            .ok_or_else(|| RuntimeError::Proof("committed table has no Merkle tree".into()))
    }

    /// Replace one cell and update only the affected Merkle path.
    pub fn updated(&self, index: usize, value: F2_128) -> Result<Self, RuntimeError> {
        if index >= self.values.len() {
            return Err(RuntimeError::AddressOutOfTable(index as u64));
        }
        let mut values = self.values.clone();
        values[index] = value;
        let mut tree = self
            .tree
            .clone()
            .ok_or_else(|| RuntimeError::Proof("committed table has no Merkle tree".into()))?;
        tree.update(index, &value.value().to_le_bytes())
            .map_err(|error| RuntimeError::Proof(error.to_string()))?;
        let commitment = NaiveCommitment {
            root: tree.root(),
            num_vars: self.addr_bits,
            len: values.len(),
        };
        Ok(Self {
            addr_bits: self.addr_bits,
            values,
            commitment,
            pcs: NaiveMerklePcs,
            tree: Some(tree),
        })
    }
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct LoadProof {
    pub path: MerklePath,
    pub addr: u64,
    pub value: F2_128,
}

pub fn prove_load(memory: &CommittedMemory, rs1: u64, imm: u64) -> Result<LoadProof, RuntimeError> {
    let addr = rs1.wrapping_add(imm);
    let value = memory
        .value(addr)
        .ok_or(RuntimeError::AddressOutOfTable(addr))?;
    let index = usize::try_from(addr).map_err(|_| RuntimeError::AddressOutOfTable(addr))?;
    let path = memory
        .tree()?
        .proof(index)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    Ok(LoadProof { path, addr, value })
}

pub fn verify_load(memory: &CommittedMemory, proof: &LoadProof) -> Result<(), RuntimeError> {
    let index =
        usize::try_from(proof.addr).map_err(|_| RuntimeError::AddressOutOfTable(proof.addr))?;
    let leaf = proof.value.value().to_le_bytes();
    if proof.path.index != index || !MerkleTree::verify(memory.commitment.root, &leaf, &proof.path)
    {
        return Err(RuntimeError::Proof("memory opening rejected".into()));
    }
    Ok(())
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct StoreProof {
    pub old_path: MerklePath,
    pub new_path: MerklePath,
    pub new_commitment: NaiveCommitment,
    pub addr: u64,
    pub old_value: F2_128,
    pub new_value: F2_128,
}

pub fn prove_store(
    memory: &CommittedMemory,
    rs1: u64,
    imm: u64,
    new_value: F2_128,
) -> Result<StoreProof, RuntimeError> {
    let addr = rs1.wrapping_add(imm);
    let old_value = memory
        .value(addr)
        .ok_or(RuntimeError::AddressOutOfTable(addr))?;
    let index = usize::try_from(addr).map_err(|_| RuntimeError::AddressOutOfTable(addr))?;
    let old_path = memory
        .tree()?
        .proof(index)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    let new_memory = memory.updated(index, new_value)?;
    let new_path = new_memory
        .tree()?
        .proof(index)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?;

    Ok(StoreProof {
        old_path,
        new_path,
        new_commitment: new_memory.commitment,
        addr,
        old_value,
        new_value,
    })
}

pub fn verify_store(memory: &CommittedMemory, proof: &StoreProof) -> Result<(), RuntimeError> {
    let index =
        usize::try_from(proof.addr).map_err(|_| RuntimeError::AddressOutOfTable(proof.addr))?;
    if proof.old_path.index != index || proof.new_path.index != index {
        return Err(RuntimeError::Proof("store path index mismatch".into()));
    }
    if proof.old_path.siblings != proof.new_path.siblings {
        return Err(RuntimeError::Proof(
            "store changed more than one cell".into(),
        ));
    }
    if proof.new_commitment.num_vars != memory.commitment.num_vars
        || proof.new_commitment.len != memory.commitment.len
    {
        return Err(RuntimeError::Proof("memory table shape mismatch".into()));
    }
    let old_leaf = proof.old_value.value().to_le_bytes();
    let new_leaf = proof.new_value.value().to_le_bytes();
    if !MerkleTree::verify(memory.commitment.root, &old_leaf, &proof.old_path)
        || !MerkleTree::verify(proof.new_commitment.root, &new_leaf, &proof.new_path)
    {
        return Err(RuntimeError::Proof("memory opening rejected".into()));
    }

    Ok(())
}

#[derive(Clone, Debug)]
pub enum MemoryStepProof {
    Load(LoadProof),
    Store(StoreProof),
}

#[derive(Clone, Copy, Debug)]
pub enum MemoryAccess {
    Load { rs1: u64, imm: u64 },
    Store { rs1: u64, imm: u64, value: F2_128 },
}

#[derive(Clone, Debug)]
pub struct MemoryChainProof {
    pub initial: CommittedMemory,
    pub steps: Vec<MemoryStepProof>,
    pub final_commitment: NaiveCommitment,
}

pub fn prove_memory_chain(
    initial: &CommittedMemory,
    accesses: &[MemoryAccess],
) -> Result<MemoryChainProof, RuntimeError> {
    let mut current = initial.clone();
    let mut steps = Vec::with_capacity(accesses.len());
    for access in accesses {
        match *access {
            MemoryAccess::Load { rs1, imm } => {
                let proof = prove_load(&current, rs1, imm)?;
                steps.push(MemoryStepProof::Load(proof));
            }
            MemoryAccess::Store { rs1, imm, value } => {
                let proof = prove_store(&current, rs1, imm, value)?;
                let index = usize::try_from(proof.addr)
                    .map_err(|_| RuntimeError::AddressOutOfTable(proof.addr))?;
                current = current.updated(index, value)?;
                if current.commitment != proof.new_commitment {
                    return Err(RuntimeError::Proof(
                        "store proof commitment mismatch".into(),
                    ));
                }
                steps.push(MemoryStepProof::Store(proof));
            }
        }
    }
    Ok(MemoryChainProof {
        initial: initial.clone(),
        steps,
        final_commitment: current.commitment,
    })
}

pub fn verify_memory_chain(proof: &MemoryChainProof) -> Result<(), RuntimeError> {
    let mut current = proof.initial.clone();
    for (step_index, step) in proof.steps.iter().enumerate() {
        match step {
            MemoryStepProof::Load(load) => {
                verify_load(&current, load)?;
                let _ = step_index;
            }
            MemoryStepProof::Store(store) => {
                verify_store(&current, store)?;
                current.commitment = store.new_commitment.clone();
            }
        }
    }
    if current.commitment != proof.final_commitment {
        return Err(RuntimeError::Proof(
            "final memory commitment mismatch".into(),
        ));
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
pub enum RegisterOp {
    Read { index: u64, expected: F2_128 },
    Write { index: u64, value: F2_128 },
}

#[derive(Clone, Debug)]
pub enum RegisterStepProof {
    Read { proof: LoadProof, expected: F2_128 },
    Write(StoreProof),
}

#[derive(Clone, Debug)]
pub struct RegisterChainProof {
    pub initial: CommittedMemory,
    pub steps: Vec<RegisterStepProof>,
    pub final_commitment: NaiveCommitment,
    pub final_values: Vec<F2_128>,
}

pub fn prove_register_chain(
    initial: &CommittedMemory,
    operations: &[RegisterOp],
) -> Result<RegisterChainProof, RuntimeError> {
    let mut current = initial.clone();
    let mut steps = Vec::with_capacity(operations.len());
    for operation in operations {
        match *operation {
            RegisterOp::Read { index, expected } => {
                let proof = prove_load(&current, 0, index)?;
                if proof.value != expected {
                    return Err(RuntimeError::Proof(format!(
                        "register x{index} read mismatch"
                    )));
                }
                steps.push(RegisterStepProof::Read { proof, expected });
            }
            RegisterOp::Write { index, value } => {
                let proof = prove_store(&current, 0, index, value)?;
                let cell =
                    usize::try_from(index).map_err(|_| RuntimeError::AddressOutOfTable(index))?;
                current = current.updated(cell, value)?;
                if current.commitment != proof.new_commitment {
                    return Err(RuntimeError::Proof(
                        "register proof commitment mismatch".into(),
                    ));
                }
                steps.push(RegisterStepProof::Write(proof));
            }
        }
    }
    Ok(RegisterChainProof {
        initial: initial.clone(),
        steps,
        final_commitment: current.commitment,
        final_values: current.values,
    })
}

pub fn verify_register_chain(proof: &RegisterChainProof) -> Result<(), RuntimeError> {
    let mut current = proof.initial.clone();
    for (step_index, step) in proof.steps.iter().enumerate() {
        match step {
            RegisterStepProof::Read { proof, expected } => {
                verify_load(&current, proof)?;
                if proof.value != *expected {
                    return Err(RuntimeError::Proof(format!(
                        "register step {step_index} read mismatch"
                    )));
                }
            }
            RegisterStepProof::Write(proof) => {
                verify_store(&current, proof)?;
                current.commitment = proof.new_commitment.clone();
            }
        }
    }
    if current.commitment != proof.final_commitment {
        return Err(RuntimeError::Proof(
            "final register commitment mismatch".into(),
        ));
    }
    let final_commitment = Pcs::commit(&proof.initial.pcs, &proof.final_values)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    if final_commitment != proof.final_commitment
        || proof.final_values.len() != current.values.len()
    {
        return Err(RuntimeError::Proof(
            "final register values do not match commitment".into(),
        ));
    }
    Ok(())
}

pub fn register_ops_from_trace(trace: &Trace) -> Vec<RegisterOp> {
    let mut operations = Vec::new();
    for row in &trace.rows {
        if let Some(index) = row.rs1 {
            operations.push(RegisterOp::Read {
                index: index as u64,
                expected: F2_128::from(row.rs1_val),
            });
        }
        if let Some(index) = row.rs2 {
            operations.push(RegisterOp::Read {
                index: index as u64,
                expected: F2_128::from(row.rs2_val),
            });
        }
        if let Some(index) = row.rd {
            if index != 0 {
                operations.push(RegisterOp::Write {
                    index: index as u64,
                    value: F2_128::from(row.rd_val),
                });
            }
        }
    }
    operations
}

pub fn prove_trace_registers(trace: &Trace) -> Result<RegisterChainProof, RuntimeError> {
    let initial_values = trace
        .initial_state
        .regs
        .iter()
        .map(|value| F2_128::from(*value))
        .collect::<Vec<_>>();
    let registers = CommittedMemory::new(5, initial_values)?;
    let operations = register_ops_from_trace(trace);
    prove_register_chain(&registers, &operations)
}

pub fn verify_trace_registers(
    trace: &Trace,
    proof: &RegisterChainProof,
) -> Result<(), RuntimeError> {
    verify_register_chain(proof)?;
    let initial_values = trace
        .initial_state
        .regs
        .iter()
        .map(|value| F2_128::from(*value))
        .collect::<Vec<_>>();
    let final_values = trace
        .final_state
        .regs
        .iter()
        .map(|value| F2_128::from(*value))
        .collect::<Vec<_>>();
    if proof.initial.values != initial_values || proof.final_values != final_values {
        return Err(RuntimeError::Proof(
            "register boundary values do not match trace".into(),
        ));
    }
    Ok(())
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct TraceAccessProof {
    pub registers: BinaryTwistRamProof,
    pub ram: BinaryTwistRamProof,
}

fn memory_span(
    trace: &Trace,
    access: magnetar_spec::MemoryAccess,
) -> Result<(u64, u8, u8), RuntimeError> {
    if !matches!(access.width, 1 | 2 | 4 | 8) {
        return Err(RuntimeError::Proof(format!(
            "unsupported memory access width {}",
            access.width
        )));
    }
    let offset = access
        .addr
        .checked_sub(trace.config.ram_base)
        .ok_or(RuntimeError::AddressOutOfTable(access.addr))?;
    let word = offset / 8;
    let lane = (offset % 8) as u8;
    if word >= (trace.config.ram_size / 8) as u64 {
        return Err(RuntimeError::AddressOutOfTable(access.addr));
    }
    if u64::from(lane) + u64::from(access.width) > 8 {
        return Err(RuntimeError::Proof(
            "trace access proof does not support accesses crossing an aligned word".into(),
        ));
    }
    Ok((word, lane, access.width))
}

fn load_result(raw_word: u64, lane: u8, width: u8, signed: bool) -> u64 {
    if width == 8 {
        return raw_word;
    }
    let bits = u32::from(width) * 8;
    let mask = (1u64 << bits) - 1;
    let raw = (raw_word >> (u32::from(lane) * 8)) & mask;
    if signed {
        let shift = 64 - bits;
        (((raw << shift) as i64) >> shift) as u64
    } else {
        raw
    }
}

fn store_word(old_word: u64, lane: u8, width: u8, value: u64) -> u64 {
    if width == 8 {
        return value;
    }
    let bits = u32::from(width) * 8;
    let mask = (1u64 << bits) - 1;
    let shifted_mask = mask << (u32::from(lane) * 8);
    (old_word & !shifted_mask) | ((value & mask) << (u32::from(lane) * 8))
}

fn twist_word(witness: &BinaryTwistWitness, event: usize, word: u64) -> Result<u64, RuntimeError> {
    witness
        .value_row(event)
        .get(word as usize)
        .copied()
        .ok_or_else(|| RuntimeError::Proof("BinaryTwist history is missing an event".into()))
}

fn twist_read_value(witness: &BinaryTwistWitness, event: usize) -> Result<u64, RuntimeError> {
    witness
        .read_value
        .get(event)
        .map(|value| value.value() as u64)
        .ok_or_else(|| RuntimeError::Proof("BinaryTwist read value is missing".into()))
}

fn twist_write_value(witness: &BinaryTwistWitness, event: usize) -> Result<u64, RuntimeError> {
    witness
        .write_value
        .get(event)
        .map(|value| value.value() as u64)
        .ok_or_else(|| RuntimeError::Proof("BinaryTwist write value is missing".into()))
}

fn check_trace_access_bindings(
    trace: &Trace,
    witness: &BinaryTwistWitness,
) -> Result<(), RuntimeError> {
    let mut event = 0usize;

    for row in &trace.rows {
        if let Some(access) = row.mem {
            let (word, lane, width) = memory_span(trace, access)?;
            let memory_event = event;
            event += 1;
            let old_word = twist_word(witness, memory_event, word)?;
            if access.is_write {
                let is_amo = row.instruction.op.amo_width().is_some();
                let is_read = row.instruction.op == magnetar_spec::Op::Ecall
                    && matches!(row.syscall, Some(syscall) if syscall.number == magnetar_spec::syscall::SYS_READ);
                if is_amo {
                    let observed = load_result(old_word, lane, width, width == 4);
                    if observed != row.rd_val {
                        return Err(RuntimeError::Proof("atomic read mismatch".into()));
                    }
                }
                let write_value = if is_amo || is_read {
                    access.value
                } else {
                    row.rs2_val
                };
                let new_word = store_word(old_word, lane, width, write_value);
                if twist_write_value(witness, memory_event)? != new_word {
                    return Err(RuntimeError::Proof(
                        "memory write does not match BinaryTwist".into(),
                    ));
                }
            } else {
                let read_word = twist_read_value(witness, memory_event)?;
                let signed = matches!(
                    row.instruction.op,
                    magnetar_spec::Op::Lb
                        | magnetar_spec::Op::Lh
                        | magnetar_spec::Op::Lw
                        | magnetar_spec::Op::LrW
                );
                let value = load_result(read_word, lane, width, signed);
                if value != row.rd_val {
                    return Err(RuntimeError::Proof("memory read mismatch".into()));
                }
            }
        }
        for access in &row.extra_mem {
            if !access.is_write {
                return Err(RuntimeError::Proof(
                    "syscall extra memory access is not a write".into(),
                ));
            }
            let (word, lane, width) = memory_span(trace, *access)?;
            let memory_event = event;
            event += 1;
            let old_word = twist_word(witness, memory_event, word)?;
            let new_word = store_word(old_word, lane, width, access.value);
            if twist_write_value(witness, memory_event)? != new_word {
                return Err(RuntimeError::Proof(
                    "syscall write does not match BinaryTwist".into(),
                ));
            }
        }
    }

    Ok(())
}

pub fn prove_trace_access(trace: &Trace) -> Result<TraceAccessProof, RuntimeError> {
    let witness = BinaryTwistWitness::from_trace(trace)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    check_trace_access_bindings(trace, &witness)?;
    let ram =
        prove_binary_twist_ram(&witness).map_err(|error| RuntimeError::Proof(error.to_string()))?;
    let register_witness = crate::register_twist::register_twist_witness(trace)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    let registers = prove_binary_twist_ram(&register_witness)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    Ok(TraceAccessProof { registers, ram })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn prove_trace_access_shared(
    trace: &Trace,
    witness: &BinaryTwistWitness,
    tables: &BatchTables,
    commitment: &P3MosaicCommitment,
    register_witness: &BinaryTwistWitness,
    register_tables: &BatchTables,
    ram_index: usize,
    register_index: usize,
    register_dedup: bool,
) -> Result<(TraceAccessProof, MosaicClaims, MosaicClaims), RuntimeError> {
    check_trace_access_bindings(trace, witness)?;
    let profile = std::env::var_os("MAGNETAR_PROFILE_ACCESS").is_some();
    let started = std::time::Instant::now();
    if profile {
        eprintln!("access start: {}", crate::memory_gib());
    }
    let (ram, ram_claims) = prove_binary_twist_claims(tables, witness, commitment, ram_index, false)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    if profile {
        eprintln!(
            "access ram claims: {:?} {}",
            started.elapsed(),
            crate::memory_gib()
        );
    }
    let started = std::time::Instant::now();
    let (registers, register_claims) = prove_binary_twist_claims(
        register_tables,
        register_witness,
        commitment,
        register_index,
        register_dedup,
    )
    .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    if profile {
        eprintln!(
            "access register claims: {:?} {}",
            started.elapsed(),
            crate::memory_gib()
        );
    }
    Ok((
        TraceAccessProof { registers, ram },
        ram_claims,
        register_claims,
    ))
}

/// Linear-twist variant of [`prove_trace_access_shared`].
///
/// The linear twist reduction reads only the witness and the two bit widths, so
/// the unified context moves the five committed tables into the mosaic and
/// keeps just the widths instead of a full `BatchTables` (memory route (d)).
pub(crate) fn prove_trace_access_shared_linear(
    trace: &Trace,
    witness: &BinaryTwistWitness,
    ram_shape: (usize, usize),
    register_witness: &BinaryTwistWitness,
    register_shape: (usize, usize),
    ram_index: usize,
    register_index: usize,
) -> Result<(TraceAccessProof, MosaicClaims, MosaicClaims), RuntimeError> {
    check_trace_access_bindings(trace, witness)?;
    let (ram, ram_claims) = crate::binary_twist::prove_binary_twist_claims_linear_shape(
        witness,
        ram_shape.0,
        ram_shape.1,
        ram_index,
        false,
    )
    .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    let (registers, register_claims) =
        crate::binary_twist::prove_binary_twist_claims_linear_shape(
            register_witness,
            register_shape.0,
            register_shape.1,
            register_index,
            crate::binary_twist::m4a_addr_dedup(),
        )
        .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    Ok((
        TraceAccessProof { registers, ram },
        ram_claims,
        register_claims,
    ))
}

pub fn verify_trace_access(trace: &Trace, proof: &TraceAccessProof) -> Result<(), RuntimeError> {
    let witness = BinaryTwistWitness::from_trace(trace)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    if !verify_binary_twist_ram(&witness, &proof.ram)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?
    {
        return Err(RuntimeError::Proof("BinaryTwist RAM proof rejected".into()));
    }
    let register_witness = crate::register_twist::register_twist_witness(trace)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    if !verify_binary_twist_ram(&register_witness, &proof.registers)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?
    {
        return Err(RuntimeError::Proof(
            "BinaryTwist register proof rejected".into(),
        ));
    }
    check_trace_access_bindings(trace, &witness)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_trace_access_shared(
    trace: &Trace,
    proof: &TraceAccessProof,
    witness: &BinaryTwistWitness,
    commitment: &P3MosaicCommitment,
    register_witness: &BinaryTwistWitness,
    ram_index: usize,
    register_index: usize,
) -> Result<(MosaicClaims, MosaicClaims), RuntimeError> {
    if proof.ram.opening.is_some() {
        return Err(RuntimeError::Proof(
            "shared access proof carries a standalone RAM opening".into(),
        ));
    }
    if proof.registers.opening.is_some() {
        return Err(RuntimeError::Proof(
            "shared access proof carries a standalone register opening".into(),
        ));
    }
    check_trace_access_bindings(trace, witness)?;
    let Some(ram_claims) = verify_binary_twist_claims(witness, &proof.ram, commitment, ram_index)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?
    else {
        return Err(RuntimeError::Proof(
            "BinaryTwist RAM claims rejected against the shared commitment".into(),
        ));
    };
    let Some(register_claims) = verify_binary_twist_claims(
        register_witness,
        &proof.registers,
        commitment,
        register_index,
    )
    .map_err(|error| RuntimeError::Proof(error.to_string()))?
    else {
        return Err(RuntimeError::Proof(
            "BinaryTwist register claims rejected against the shared commitment".into(),
        ));
    };
    Ok((ram_claims, register_claims))
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub enum RowCpuProof {
    Alu(CpuSpartanProof),
    Mul(CpuSpartanProof),
    Mulh(CpuSpartanProof),
    Mulhsu(CpuSpartanProof),
    Mulhu(CpuSpartanProof),
    Divu(CpuSpartanProof),
    Remu(CpuSpartanProof),
    Div(CpuSpartanProof),
    Rem(CpuSpartanProof),
    W(CpuSpartanProof),
    Amo(CpuSpartanProof),
    Load(CpuSpartanProof),
    Store(CpuSpartanProof),
    Jal(CpuSpartanProof),
    Jalr(CpuSpartanProof),
    Auipc(CpuSpartanProof),
    Branch(CpuSpartanProof),
    Skip,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct TraceProof {
    pub access: TraceAccessProof,
    pub trace_commitment: [u8; 32],
    pub rows: Vec<RowCpuProof>,
}

/// A single CPU proof for every row, obtained by merging the row systems.
///
/// This removes the per-row proof overhead but keeps the same reference trust
/// model: the verifier reconstructs the merged system from the trace.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct TableBatchProof {
    pub table: usize,
    pub row_point: Vec<F2_128>,
    pub values: Vec<F2_128>,
    pub batch: magnetar_pcs::mosaic::MosaicBatchingProof,
}

/// One ring-switched PackedMosaic opening plus the claim batching proof.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct E5Opening {
    pub batch: magnetar_pcs::mosaic::MosaicBatchingProof,
    pub ring: magnetar_proof::RingSwitchOpening<magnetar_pcs::P3Opening>,
}

pub type SelectedCpuProof = crate::simd_dual::SelectedCpuClaims<
    <magnetar_proof::RingSwitchPackedBitPcs<P3BinaryPcs> as magnetar_proof::BitPcs>::Commitment,
    <magnetar_proof::RingSwitchPackedBitPcs<P3BinaryPcs> as magnetar_proof::BitPcs>::Opening,
>;

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct UnifiedTraceProof {
    pub access: TraceAccessProof,
    pub trace_commitment: [u8; 32],
    #[serde(default)]
    pub trace_claim_root: [u8; 32],
    #[serde(default)]
    pub claim_proof: Option<crate::trace_claims::ClaimProof>,
    pub cpu: Option<LockstepClaims<P3MosaicCommitment>>,
    pub gated: Option<GatedCpuClaims>,
    #[serde(default)]
    pub selected_cpu: Option<SelectedCpuProof>,
    #[serde(default)]
    pub virtual_claim_root: [u8; 32],
    pub opening: Option<P3MosaicOpening>,
    pub e5_opening: Option<E5Opening>,
    /// `MAGNETAR_BASE_COLS_SPLIT=1`: the per-class split's position binding, i.e.
    /// the proof that the class segments' `(index, class)` keys are a permutation
    /// of the chain's (`docs/BASE_COLS_REDESIGN.md` §17-§19).
    #[serde(default)]
    pub split_binding: Option<crate::position_binding::PositionBindingProof>,
    pub field_opening: Option<P3MosaicOpening>,
    pub field_pcs_commitment: Option<P3MosaicCommitment>,
    pub field_tables: Vec<usize>,
    pub shout: Option<crate::binary_shout::BinaryShoutProof>,
    pub shift_router: Option<crate::binary_router::BinaryRouterProof>,
    pub store_router: Option<crate::binary_router::BinaryRouterProof>,
    pub amo: Option<crate::amo_bundle::AmoBundleProof>,
    pub shape: crate::cpu_shape::CpuShape,
    pub register_index: usize,
    pub ram_index: usize,
    pub rom_index: usize,
    pub shout_index: Option<usize>,
    pub shift_router_index: Option<usize>,
    pub store_router_index: Option<usize>,
    pub trace_index: usize,
    pub trace_claims: Vec<(magnetar_pcs::P3MosaicPoint, Vec<F2_128>)>,
    /// Packed-mosaic descriptor when the prover committed the packed plan.
    #[serde(default)]
    pub packed_mosaic: Option<magnetar_pcs::packed_mosaic::PackedMosaicDescriptor>,
    /// Ring-switch proof for the packed ROM bit claims.
    #[serde(default)]
    pub rom_ring_switch: Option<magnetar_proof::RingSwitchClaimsProof>,
    /// Ring-switch proof for the packed address bit claims.
    #[serde(default)]
    pub address_ring_switch: Option<magnetar_proof::RingSwitchClaimsProof>,
    /// M4b bit-sliced trace commitment proof.
    #[serde(default)]
    pub trace_slice: Option<crate::m4b_trace_bits::TraceSliceProof>,
    pub table_batches: Vec<TableBatchProof>,
    pub width: usize,
    pub commitment: P3MosaicCommitment,
    pub packed_shout: Option<crate::packed_shout::PackedShoutProof>,
    #[serde(default)]
    pub logup_shout: Option<crate::logup_shout::LogupShoutProof>,
    #[serde(default)]
    pub trace_logup_shout: Option<crate::logup_shout::TraceLogupShoutProof>,
    /// M4 v3 committed-pushforward linear Shout (opt-in, see
    /// `docs/POLYLOG_CLAIM_VERIFIER.md` §C.9.1-S).
    #[serde(default)]
    pub committed_logup_shout: Option<crate::logup_shout::CommittedLogupShoutProof>,
    /// M5b-2b: committed final-RAM cell table binding the witness-free access
    /// layer (`None` unless `MAGNETAR_ACCESS_COLUMNS=1` + `MAGNETAR_CLAIM_V4=1`).
    #[serde(default)]
    pub access_final: Option<crate::access_verify::AccessFinalProof>,
}

/// Serialize a unified proof with varint bincode encoding.
pub fn serialize_unified_proof(proof: &UnifiedTraceProof) -> Result<Vec<u8>, RuntimeError> {
    use bincode::Options;
    bincode::DefaultOptions::new()
        .with_varint_encoding()
        .serialize(proof)
        .map_err(|error| RuntimeError::Proof(format!("proof serialize: {error}")))
}

/// Deserialize a varint-encoded unified proof.
pub fn deserialize_unified_proof(bytes: &[u8]) -> Result<UnifiedTraceProof, RuntimeError> {
    use bincode::Options;
    bincode::DefaultOptions::new()
        .with_varint_encoding()
        .deserialize(bytes)
        .map_err(|error| RuntimeError::Proof(format!("proof deserialize: {error}")))
}

/// Serialize a unified proof with DEFLATE compression.
pub fn serialize_unified_proof_compressed(
    proof: &UnifiedTraceProof,
) -> Result<Vec<u8>, RuntimeError> {
    use bincode::Options;
    let bytes = bincode::DefaultOptions::new()
        .with_varint_encoding()
        .serialize(proof)
        .map_err(|error| RuntimeError::Proof(format!("proof serialize: {error}")))?;
    Ok(miniz_oxide::deflate::compress_to_vec_zlib(&bytes, 6))
}

/// Deserialize a DEFLATE-compressed unified proof.
pub fn deserialize_unified_proof_compressed(
    bytes: &[u8],
) -> Result<UnifiedTraceProof, RuntimeError> {
    use bincode::Options;
    let decompressed = miniz_oxide::inflate::decompress_to_vec_zlib(bytes)
        .map_err(|error| RuntimeError::Proof(format!("proof inflate: {error:?}")))?;
    bincode::DefaultOptions::new()
        .with_varint_encoding()
        .deserialize(&decompressed)
        .map_err(|error| RuntimeError::Proof(format!("proof deserialize: {error}")))
}


pub(crate) struct GatedProveInput {
    pub z: Vec<F2_128>,
    pub a0: [magnetar_proof::SharedBlockMatrix; 3],
    pub a1: [magnetar_proof::SharedBlockMatrix; 3],
    pub layout: magnetar_constraint::WitnessLayout,
    pub mapping: Vec<usize>,
    pub table: usize,
    pub cycles: usize,
    pub group: usize,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct GatedCpuClaims {
    pub proof:
        LockstepProof<P3MosaicCommitment, magnetar_proof::RingSwitchOpening<P3MosaicOpening>>,
    pub cycles: usize,
    /// Optional per-segment claim overrides from component proofs.
    pub component_claims: Vec<Option<F2_128>>,
    pub component_columns: Vec<(usize, usize)>,
    pub component_index: Option<usize>,
    pub group: usize,
    pub shift_claims: Vec<Option<F2_128>>,
    pub shift_columns: Vec<(usize, usize)>,
    pub shift_index: Option<usize>,
    pub active_claims: Vec<Option<F2_128>>,
    pub active_index: Option<usize>,
}

fn step_op_for(op: magnetar_spec::Op) -> Option<magnetar_cpu::StepOp> {
    use magnetar_cpu::StepOp;
    use magnetar_spec::Op;
    match op {
        Op::Add => Some(StepOp::Add),
        Op::Sub => Some(StepOp::Sub),
        Op::Addi => Some(StepOp::Addi),
        Op::Xor => Some(StepOp::Xor),
        Op::Lui => Some(StepOp::Lui),
        Op::And => Some(StepOp::And),
        Op::Or => Some(StepOp::Or),
        Op::Slt => Some(StepOp::Slt),
        Op::Sltu => Some(StepOp::Sltu),
        Op::Slti => Some(StepOp::Slti),
        Op::Sltiu => Some(StepOp::Sltiu),
        Op::Sll => Some(StepOp::Sll),
        Op::Srl => Some(StepOp::Srl),
        Op::Sra => Some(StepOp::Sra),
        Op::Slli => Some(StepOp::Slli),
        Op::Srli => Some(StepOp::Srli),
        Op::Srai => Some(StepOp::Srai),
        Op::Xori => Some(StepOp::Xori),
        Op::Ori => Some(StepOp::Ori),
        Op::Andi => Some(StepOp::Andi),
        _ => None,
    }
}

fn w_step_op_for(op: magnetar_spec::Op) -> Option<magnetar_cpu::StepOp> {
    use magnetar_cpu::StepOp;
    use magnetar_spec::Op;
    match op {
        Op::Addiw => Some(StepOp::Addi),
        Op::Addw => Some(StepOp::Add),
        Op::Subw => Some(StepOp::Sub),
        Op::Slliw => Some(StepOp::Slli),
        Op::Sllw => Some(StepOp::Sll),
        Op::Srliw => Some(StepOp::Srli),
        Op::Srlw => Some(StepOp::Srl),
        Op::Sraiw => Some(StepOp::Srai),
        Op::Sraw => Some(StepOp::Sra),
        _ => None,
    }
}

fn branch_op_for(op: magnetar_spec::Op) -> Option<magnetar_cpu::BranchOp> {
    use magnetar_cpu::BranchOp;
    use magnetar_spec::Op;
    match op {
        Op::Beq => Some(BranchOp::Beq),
        Op::Bne => Some(BranchOp::Bne),
        Op::Blt => Some(BranchOp::Blt),
        Op::Bge => Some(BranchOp::Bge),
        Op::Bltu => Some(BranchOp::Bltu),
        Op::Bgeu => Some(BranchOp::Bgeu),
        _ => None,
    }
}

pub(crate) fn row_cpu_relation(
    row: &magnetar_spec::TraceRow,
    width: usize,
) -> Result<Option<(ConstraintSystem, Witness)>, RuntimeError> {
    if row.micro_op == magnetar_spec::MicroOpKind::Fetch {
        let (system, layout) = magnetar_cpu::uniform_branch_layout(width);
        return Ok(Some((
            system,
            layout.witness(magnetar_cpu::BranchOp::Beq, row.pc, 0, 0, 0),
        )));
    }
    let imm = row.instruction.imm as u64;
    if row.instruction.op.amo_width().is_some() {
        let access = row
            .mem
            .ok_or_else(|| RuntimeError::UnsupportedRow(row.instruction.op.name()))?;
        return magnetar_cpu::uniform_amo_row_relation(
            width,
            row.instruction.op,
            access.addr,
            row.rd_val,
            row.rs2_val,
            access.value,
            row.rs1_val,
            imm,
        )
        .map(Some)
        .ok_or_else(|| RuntimeError::UnsupportedRow(row.instruction.op.name()));
    }
    if matches!(row.instruction.op, magnetar_spec::Op::Mul) {
        let (system, layout) = magnetar_cpu::uniform_mul_relation(width);
        return Ok(Some((system, layout.witness(row.rs1_val, row.rs2_val))));
    }
    if matches!(row.instruction.op, magnetar_spec::Op::Mulh) {
        let (system, layout) = magnetar_cpu::uniform_mulh_relation(width, true, true);
        return Ok(Some((system, layout.witness(row.rs1_val, row.rs2_val))));
    }
    if matches!(row.instruction.op, magnetar_spec::Op::Mulhsu) {
        let (system, layout) = magnetar_cpu::uniform_mulh_relation(width, true, false);
        return Ok(Some((system, layout.witness(row.rs1_val, row.rs2_val))));
    }
    if matches!(row.instruction.op, magnetar_spec::Op::Mulhu) {
        let (system, layout) = magnetar_cpu::uniform_mulh_relation(width, false, false);
        return Ok(Some((system, layout.witness(row.rs1_val, row.rs2_val))));
    }
    if matches!(
        row.instruction.op,
        magnetar_spec::Op::Divu | magnetar_spec::Op::Remu
    ) {
        let (system, layout) = magnetar_cpu::uniform_div_relation(width);
        return Ok(Some((system, layout.witness(row.rs1_val, row.rs2_val))));
    }
    if matches!(
        row.instruction.op,
        magnetar_spec::Op::Div | magnetar_spec::Op::Rem
    ) {
        let (system, layout) = magnetar_cpu::uniform_signed_div_relation(width);
        return Ok(Some((system, layout.witness(row.rs1_val, row.rs2_val))));
    }
    if let Some(step_op) = w_step_op_for(row.instruction.op) {
        let imm = match row.instruction.op {
            magnetar_spec::Op::Slliw | magnetar_spec::Op::Srliw | magnetar_spec::Op::Sraiw => {
                u64::from(row.instruction.shamt)
            }
            _ => imm,
        };
        let (system, witness) = magnetar_cpu::uniform_w_row_relation(
            step_op,
            row.rs1_val,
            row.rs2_val,
            row.rd_val,
            imm,
        );
        return Ok(Some((system, witness)));
    }
    if let Some(step_op) = step_op_for(row.instruction.op) {
        let alu_imm = match row.instruction.op {
            magnetar_spec::Op::Slli | magnetar_spec::Op::Srli | magnetar_spec::Op::Srai => {
                u64::from(row.instruction.shamt)
            }
            _ => imm,
        };
        let (system, layout) = magnetar_cpu::uniform_alu_relation(width);
        return Ok(Some((
            system,
            layout.witness(step_op, row.rs1_val, row.rs2_val, alu_imm),
        )));
    }
    if let Some(branch_op) = branch_op_for(row.instruction.op) {
        let (system, layout) = magnetar_cpu::uniform_branch_layout(width);
        return Ok(Some((
            system,
            layout.witness(branch_op, row.pc, row.rs1_val, row.rs2_val, imm),
        )));
    }
    if matches!(
        row.instruction.op,
        magnetar_spec::Op::ScW | magnetar_spec::Op::ScD
    ) {
        let Some(access) = row.mem else {
            return Ok(None);
        };
        let (system, layout) = magnetar_cpu::simd::uniform_memory_row_layout(64);
        return Ok(Some((
            system,
            layout.witness(row.pc, row.rs1_val, imm, access.value, false),
        )));
    }
    if matches!(
        row.instruction.op,
        magnetar_spec::Op::Ecall | magnetar_spec::Op::Ebreak | magnetar_spec::Op::Fence
    ) {
        return Ok(None);
    }
    if let Some(access) = row.mem {
        if access.is_write {
            let (system, layout) = magnetar_cpu::simd::uniform_memory_row_layout(64);
            return Ok(Some((
                system,
                layout.witness(row.pc, row.rs1_val, imm, access.value, false),
            )));
        }
        let (system, layout) = magnetar_cpu::simd::uniform_memory_row_layout(64);
        return Ok(Some((
            system,
            layout.witness(row.pc, row.rs1_val, imm, row.rd_val, true),
        )));
    }
    match row.instruction.op {
        magnetar_spec::Op::Jal => {
            let (system, layout) =
                magnetar_cpu::uniform_jal_layout(width, u64::from(row.instruction_len));
            Ok(Some((system, layout.witness(row.pc, imm))))
        }
        magnetar_spec::Op::Jalr => {
            let (system, layout) =
                magnetar_cpu::uniform_jalr_layout(width, u64::from(row.instruction_len));
            Ok(Some((system, layout.witness_at(row.pc, row.rs1_val, imm))))
        }
        magnetar_spec::Op::Auipc => {
            let (system, layout) = magnetar_cpu::uniform_auipc_layout(width);
            Ok(Some((system, layout.witness_at(row.pc, imm))))
        }
        magnetar_spec::Op::Ecall | magnetar_spec::Op::Ebreak | magnetar_spec::Op::Fence => Ok(None),
        other => Err(RuntimeError::UnsupportedRow(other.name())),
    }
}

/// One contiguous variable range contributed by a trace row to the merged CPU
/// system. This is the metadata hook for component-aware Virtual Spartan
/// segments; the initial version tags each row as CPU-owned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuRowKind {
    Alu,
    MulDiv,
    Load,
    Store,
    Amo,
    Branch,
    Jump,
    Auipc,
    System,
}

#[derive(Clone, Debug)]
pub struct CpuWitnessSegment {
    pub cycle: u64,
    pub offset: usize,
    pub len: usize,
    pub owner: SegmentOwner,
    pub kind: SegmentKind,
    pub row_kind: CpuRowKind,
    pub vars: Vec<magnetar_cpu::CpuVarGroup>,
    pub fetch_pc: u64,
    pub rom_word: Option<u32>,
}

fn segment_owner_for(row_kind: CpuRowKind, op: magnetar_spec::Op) -> SegmentOwner {
    use magnetar_spec::Op;
    match row_kind {
        CpuRowKind::Load | CpuRowKind::Amo => SegmentOwner::Memory(MemoryKind::Ram),
        CpuRowKind::Store => SegmentOwner::Routing(RoutingKind::Stores),
        CpuRowKind::Branch | CpuRowKind::Jump => SegmentOwner::Pcs,
        _ if matches!(
            op,
            Op::Sll | Op::Srl | Op::Sra | Op::Slli | Op::Srli | Op::Srai
        ) =>
        {
            SegmentOwner::Routing(RoutingKind::Shifts)
        }
        _ => SegmentOwner::Cpu,
    }
}

fn cpu_row_kind(op: magnetar_spec::Op) -> CpuRowKind {
    use magnetar_spec::Op;
    match op {
        Op::Mul | Op::Mulh | Op::Mulhsu | Op::Mulhu | Op::Div | Op::Divu | Op::Rem | Op::Remu => {
            CpuRowKind::MulDiv
        }
        Op::Lb | Op::Lbu | Op::Lh | Op::Lhu | Op::Lw | Op::Lwu | Op::Ld => CpuRowKind::Load,
        Op::Sb | Op::Sh | Op::Sw | Op::Sd => CpuRowKind::Store,
        Op::AmoswapW
        | Op::AmoswapD
        | Op::AmoaddW
        | Op::AmoaddD
        | Op::AmoxorW
        | Op::AmoxorD
        | Op::AmoandW
        | Op::AmoandD
        | Op::AmoorW
        | Op::AmoorD
        | Op::AmominW
        | Op::AmominD
        | Op::AmomaxW
        | Op::AmomaxD
        | Op::AmominuW
        | Op::AmominuD
        | Op::AmomaxuW
        | Op::AmomaxuD => CpuRowKind::Amo,
        Op::Beq | Op::Bne | Op::Blt | Op::Bge | Op::Bltu | Op::Bgeu => CpuRowKind::Branch,
        Op::Jal | Op::Jalr => CpuRowKind::Jump,
        Op::Auipc => CpuRowKind::Auipc,
        Op::Ecall | Op::Ebreak => CpuRowKind::System,
        _ => CpuRowKind::Alu,
    }
}

#[derive(Clone, Debug, Default)]
pub struct CpuWitnessMetadata {
    pub segments: Vec<CpuWitnessSegment>,
}

#[derive(Clone, Debug)]
pub struct VirtualSegmentSpec {
    pub name: String,
    pub sources: Vec<(usize, usize)>,
    pub owner: SegmentOwner,
    pub projection: magnetar_constraint::ProjectionKind,
}

#[derive(Clone, Debug)]
pub struct VirtualSegmentMap {
    pub sources: Vec<(usize, usize)>,
    pub padded_offset: usize,
    pub len: usize,
    pub owner: SegmentOwner,
    pub projection: magnetar_constraint::ProjectionKind,
}

#[derive(Clone, Debug)]
pub struct PaddedVirtualLayout {
    pub layout: WitnessLayout,
    pub mapping: Vec<VirtualSegmentMap>,
}

pub fn build_padded_virtual_layout(
    specs: &[VirtualSegmentSpec],
) -> Result<PaddedVirtualLayout, RuntimeError> {
    let mut segments = Vec::with_capacity(specs.len());
    let mut mapping = Vec::with_capacity(specs.len());
    let mut offset = 0usize;
    for spec in specs {
        let len = spec.sources.iter().map(|(_, len)| *len).sum::<usize>();
        let size = len.next_power_of_two();
        let aligned = (offset + size - 1) & !(size - 1);
        segments.push(Segment::new(
            spec.name.clone(),
            aligned,
            size,
            SegmentKind::Direct,
            spec.owner,
        ));
        mapping.push(VirtualSegmentMap {
            sources: spec.sources.clone(),
            padded_offset: aligned,
            len,
            owner: spec.owner,
            projection: spec.projection,
        });
        offset = aligned + size;
    }
    Ok(PaddedVirtualLayout {
        layout: WitnessLayout::new(segments)
            .map_err(|error| RuntimeError::Proof(error.to_string()))?,
        mapping,
    })
}

impl PaddedVirtualLayout {
    pub fn unpad_values(&self, padded: &[F2_128]) -> Vec<F2_128> {
        let original_len = self
            .mapping
            .iter()
            .flat_map(|map| map.sources.iter().map(|(offset, len)| offset + len))
            .max()
            .unwrap_or(0);
        let mut values = vec![F2_128::from(0u64); original_len];
        for map in &self.mapping {
            let mut cursor = map.padded_offset;
            for (original, len) in &map.sources {
                if cursor + len <= padded.len() {
                    values[*original..*original + len]
                        .copy_from_slice(&padded[cursor..cursor + len]);
                }
                cursor += len;
            }
        }
        values
    }

    pub fn pad_values(&self, values: &[F2_128]) -> Vec<F2_128> {
        let mut padded = vec![F2_128::from(0u64); self.layout.total_bits];
        for map in &self.mapping {
            let mut cursor = map.padded_offset;
            for (original, len) in &map.sources {
                let end = original + len;
                if end <= values.len() {
                    padded[cursor..cursor + len].copy_from_slice(&values[*original..end]);
                }
                cursor += len;
            }
        }
        padded
    }
}

impl CpuWitnessMetadata {
    /// Build a virtual segment layout with power-of-two, aligned segments.
    ///
    /// Row CPU systems have non-power-of-two sizes (for example 511), so each
    /// row segment is padded to the next power of two and placed at an aligned
    /// offset. `pad_values` transfers the merged witness into this layout.
    pub fn padded_virtual_layout(&self) -> Result<PaddedVirtualLayout, RuntimeError> {
        let specs = self
            .segments
            .iter()
            .enumerate()
            .map(|(index, segment)| VirtualSegmentSpec {
                name: format!("virtual{index}_{:?}", segment.row_kind),
                sources: vec![(segment.offset, segment.len)],
                owner: segment.owner,
                projection: segment.owner.projection(),
            })
            .collect::<Vec<_>>();
        build_padded_virtual_layout(&specs)
    }

    pub fn total_len(&self) -> usize {
        self.segments
            .last()
            .map(|segment| segment.offset + segment.len)
            .unwrap_or(0)
    }
}

fn row_cpu_var_groups(
    row: &magnetar_spec::TraceRow,
    width: usize,
) -> Vec<magnetar_cpu::CpuVarGroup> {
    if row.instruction.op.amo_width().is_some() {
        let Some(access) = row.mem else {
            return Vec::new();
        };
        return magnetar_cpu::uniform_amo_row_groups(
            access.addr,
            access.value,
            row.rs1_val,
            row.instruction.imm as u64,
        );
    }
    if let Some(access) = row.mem {
        let imm = row.instruction.imm as u64;
        if access.is_write {
            let (_system, layout) = magnetar_cpu::uniform_store_row_relation(
                64,
                access.addr,
                row.rs2_val,
                row.rs1_val,
                imm,
            );
            return layout.var_groups();
        }
        let (_system, layout) =
            magnetar_cpu::uniform_load_row_relation(64, access.addr, row.rd_val, row.rs1_val, imm);
        return layout.var_groups();
    }
    if let Some(branch_op) = branch_op_for(row.instruction.op) {
        let imm = row.instruction.imm as u64;
        let (_system, layout) = magnetar_cpu::uniform_branch_row_relation(
            width,
            branch_op,
            row.pc,
            imm,
            row.rs1_val,
            row.rs2_val,
            row.next_pc,
        );
        return layout.var_groups();
    }
    if row.instruction.op == magnetar_spec::Op::Jal {
        let imm = row.instruction.imm as u64;
        let (_system, layout) =
            magnetar_cpu::uniform_jal_row_relation(width, row.pc, imm, row.next_pc, row.rd_val);
        return layout.var_groups();
    }
    if row.instruction.op == magnetar_spec::Op::Jalr {
        let imm = row.instruction.imm as u64;
        let (_system, layout) = magnetar_cpu::uniform_jalr_row_relation(
            width,
            row.pc,
            row.rs1_val,
            imm,
            row.next_pc,
            row.rd_val,
        );
        return layout.var_groups();
    }
    let Some(step_op) = step_op_for(row.instruction.op) else {
        return Vec::new();
    };
    let imm = match row.instruction.op {
        magnetar_spec::Op::Slli | magnetar_spec::Op::Srli | magnetar_spec::Op::Srai => {
            u64::from(row.instruction.shamt)
        }
        _ => row.instruction.imm as u64,
    };
    if let Some((_system, _witness, layout)) = magnetar_cpu::simple_alu_row_relation_with_layout(
        width,
        step_op,
        row.rs1_val,
        row.rs2_val,
        row.rd_val,
        imm,
    ) {
        return layout.var_groups();
    }
    let (_system, layout) = magnetar_cpu::uniform_alu_row_relation(
        width,
        step_op,
        row.rs1_val,
        row.rs2_val,
        row.rd_val,
        imm,
    );
    if matches!(
        row.instruction.op,
        magnetar_spec::Op::Sll
            | magnetar_spec::Op::Srl
            | magnetar_spec::Op::Sra
            | magnetar_spec::Op::Slli
            | magnetar_spec::Op::Srli
            | magnetar_spec::Op::Srai
    ) {
        layout.shift_var_groups()
    } else {
        layout.var_groups()
    }
}

pub(crate) fn merged_cpu_system_with_metadata(
    trace: &Trace,
    width: usize,
) -> Result<(ConstraintSystem, Witness, CpuWitnessMetadata), RuntimeError> {
    let mut merged = ConstraintSystem::new(0);
    let mut values = Vec::new();
    let mut metadata = CpuWitnessMetadata::default();
    for row in &trace.rows {
        if let Some((system, witness)) = row_cpu_relation(row, width)? {
            let offset = merged.merge(system);
            if values.len() != offset {
                return Err(RuntimeError::Proof(
                    "row witness layout does not match the merged system".into(),
                ));
            }
            let len = witness.values().len();
            values.extend_from_slice(witness.values());
            if len != 0 {
                let vars = row_cpu_var_groups(row, width)
                    .into_iter()
                    .map(|group| magnetar_cpu::CpuVarGroup {
                        kind: group.kind,
                        vars: group.vars.iter().map(|var| var + offset).collect(),
                    })
                    .collect();
                let word_index = ((row.pc.saturating_sub(trace.config.rom_base)) / 4) as usize;
                metadata.segments.push(CpuWitnessSegment {
                    cycle: row.cycle,
                    offset,
                    len,
                    owner: segment_owner_for(cpu_row_kind(row.instruction.op), row.instruction.op),
                    kind: SegmentKind::Direct,
                    row_kind: cpu_row_kind(row.instruction.op),
                    vars,
                    fetch_pc: row.pc,
                    rom_word: trace.rom.get(word_index).copied(),
                });
            }
        }
    }
    Ok((merged, Witness::new(values), metadata))
}

pub(crate) fn merged_cpu_system(
    trace: &Trace,
    width: usize,
) -> Result<(ConstraintSystem, Witness), RuntimeError> {
    let (system, witness, _metadata) = merged_cpu_system_with_metadata(trace, width)?;
    Ok((system, witness))
}

fn merged_cpu_system_for_rows(
    rows: &[magnetar_spec::TraceRow],
    width: usize,
) -> Result<(ConstraintSystem, Witness), RuntimeError> {
    let mut merged = ConstraintSystem::new(0);
    let mut values = Vec::new();
    for row in rows {
        if let Some((system, witness)) = row_cpu_relation(row, width)? {
            let offset = merged.merge(system);
            if values.len() != offset {
                return Err(RuntimeError::Proof(
                    "row witness layout does not match the merged system".into(),
                ));
            }
            values.extend_from_slice(witness.values());
        }
    }
    Ok((merged, Witness::new(values)))
}

/// Constraint-system size of one CPU row (zero for rows without a CPU relation).
#[derive(Clone, Debug, Default)]
pub struct RowCpuStats {
    pub cycle: u64,
    pub pc: u64,
    pub op: &'static str,
    pub variables: usize,
    pub constraints: usize,
}

/// Merged CPU constraint-system size for a whole trace at a witness width.
#[derive(Clone, Debug, Default)]
pub struct TraceCpuStats {
    pub width: usize,
    pub variables: usize,
    pub constraints: usize,
    pub rows: Vec<RowCpuStats>,
}

/// Report per-row and total CPU constraint sizes without constructing a proof.
pub fn trace_cpu_stats(trace: &Trace, width: usize) -> Result<TraceCpuStats, RuntimeError> {
    let mut stats = TraceCpuStats {
        width,
        ..TraceCpuStats::default()
    };
    for row in &trace.rows {
        let (variables, constraints) = match row_cpu_relation(row, width)? {
            Some((system, _)) => (system.num_vars, system.constraints.len()),
            None => (0, 0),
        };
        stats.variables = stats
            .variables
            .checked_add(variables)
            .ok_or_else(|| RuntimeError::Proof("constraint statistics overflow".into()))?;
        stats.constraints = stats
            .constraints
            .checked_add(constraints)
            .ok_or_else(|| RuntimeError::Proof("constraint statistics overflow".into()))?;
        stats.rows.push(RowCpuStats {
            cycle: row.cycle,
            pc: row.pc,
            op: row.instruction.op.name(),
            variables,
            constraints,
        });
    }
    Ok(stats)
}

fn apply_trace_write(
    trace: &Trace,
    ram: &mut [u8],
    access: magnetar_spec::MemoryAccess,
) -> Result<(), RuntimeError> {
    let width = usize::from(access.width);
    let start = trace
        .config
        .ram_index(access.addr, width)
        .ok_or(RuntimeError::AddressOutOfTable(access.addr))?;
    let bytes = access.value.to_le_bytes();
    let target = ram
        .get_mut(start..start + width)
        .ok_or_else(|| RuntimeError::Proof("trace RAM is too short".into()))?;
    target.copy_from_slice(&bytes[..width]);
    Ok(())
}

fn check_io_reads(trace: &Trace) -> Result<(), RuntimeError> {
    let mut ram = trace.initial_ram.clone();
    let mut cursor = 0usize;
    for (index, row) in trace.rows.iter().enumerate() {
        if let Some(access) = row.mem {
            if access.is_write {
                apply_trace_write(trace, &mut ram, access)?;
            }
        }
        if row.instruction.op != magnetar_spec::Op::Ecall && row.syscall.is_some() {
            return Err(RuntimeError::Proof(format!(
                "row {index} records syscall metadata on a non-ecall row"
            )));
        }
        let Some(syscall) = row.syscall else {
            if !row.extra_mem.is_empty() {
                return Err(RuntimeError::Proof(format!(
                    "row {index} has extra memory writes without a syscall"
                )));
            }
            continue;
        };
        if syscall.number != magnetar_spec::syscall::SYS_READ {
            if row.mem.is_some() || !row.extra_mem.is_empty() {
                return Err(RuntimeError::Proof(format!(
                    "row {index} non-read syscall wrote memory"
                )));
            }
            continue;
        }
        if syscall.args[0] != 0 || row.rd != Some(10) || row.mem.is_some() {
            return Err(RuntimeError::Proof(format!(
                "row {index} has an unsupported read shape"
            )));
        }
        let requested = syscall.args[2];
        let actual = row.rd_val;
        if actual > requested {
            return Err(RuntimeError::Proof(format!(
                "row {index} short read returned more than requested"
            )));
        }
        let remaining = trace.io_input.len().saturating_sub(cursor);
        if actual == 0 {
            if requested != 0 && remaining != 0 {
                return Err(RuntimeError::Proof(format!(
                    "row {index} read returned zero while input remained"
                )));
            }
            if !row.extra_mem.is_empty() {
                return Err(RuntimeError::Proof(format!(
                    "row {index} zero-length read wrote memory"
                )));
            }
            continue;
        }
        if actual < requested && usize::try_from(actual).ok() != Some(remaining) {
            return Err(RuntimeError::Proof(format!(
                "row {index} short read did not consume the remaining input"
            )));
        }
        let len = usize::try_from(actual)
            .map_err(|_| RuntimeError::Proof(format!("row {index} read length is too large")))?;
        if row.extra_mem.is_empty() {
            continue;
        }
        let ptr = syscall.args[1];
        let end = ptr
            .checked_add(actual)
            .ok_or_else(|| RuntimeError::Proof(format!("row {index} read pointer overflow")))?;
        let lane = usize::try_from(ptr & 7).expect("lane fits");
        let first = ptr & !7;
        let words = lane
            .checked_add(len)
            .and_then(|value| value.checked_add(7))
            .map(|value| value / 8)
            .ok_or_else(|| RuntimeError::Proof(format!("row {index} read length overflow")))?;
        if row.extra_mem.len() != words {
            return Err(RuntimeError::Proof(format!(
                "row {index} read write-back count does not match its length"
            )));
        }
        let input = trace
            .io_input
            .get(cursor..cursor + len)
            .ok_or_else(|| RuntimeError::Proof("trace read input is truncated".into()))?;
        for (chunk, access) in row.extra_mem.iter().enumerate() {
            let expected_addr = first
                .checked_add(8 * chunk as u64)
                .ok_or_else(|| RuntimeError::Proof(format!("row {index} read address overflow")))?;
            if access.addr != expected_addr || !access.is_write || access.width != 8 {
                return Err(RuntimeError::Proof(format!(
                    "row {index} read write-back does not match its arguments"
                )));
            }
            let start = trace
                .config
                .ram_index(expected_addr, 8)
                .ok_or(RuntimeError::AddressOutOfTable(expected_addr))?;
            let mut expected = [0u8; 8];
            expected.copy_from_slice(
                ram.get(start..start + 8)
                    .ok_or_else(|| RuntimeError::Proof("trace RAM is too short".into()))?,
            );
            for (offset, byte) in expected.iter_mut().enumerate() {
                let address = expected_addr
                    .checked_add(offset as u64)
                    .ok_or_else(|| RuntimeError::Proof(format!("row {index} read overflow")))?;
                if address >= ptr && address < end {
                    *byte = input[(address - ptr) as usize];
                }
            }
            if access.value.to_le_bytes() != expected {
                return Err(RuntimeError::Proof(format!(
                    "row {index} read write-back does not preserve surrounding bytes"
                )));
            }
        }
        for access in &row.extra_mem {
            apply_trace_write(trace, &mut ram, *access)?;
        }
        cursor += len;
    }
    if cursor != trace.io_input.len() {
        return Err(RuntimeError::Proof(
            "trace read data does not match consumed input".into(),
        ));
    }
    Ok(())
}

fn check_io_writes(trace: &Trace) -> Result<(), RuntimeError> {
    let mut ram = trace.initial_ram.clone();
    let mut cursor = 0usize;
    for (index, row) in trace.rows.iter().enumerate() {
        if let Some(access) = row.mem {
            if access.is_write {
                let width = usize::from(access.width);
                let start = trace
                    .config
                    .ram_index(access.addr, width)
                    .ok_or(RuntimeError::AddressOutOfTable(access.addr))?;
                let bytes = access.value.to_le_bytes();
                let target = ram
                    .get_mut(start..start + width)
                    .ok_or_else(|| RuntimeError::Proof("trace RAM is too short".into()))?;
                target.copy_from_slice(&bytes[..width]);
            }
        }
        for access in &row.extra_mem {
            let width = usize::from(access.width);
            let start = trace
                .config
                .ram_index(access.addr, width)
                .ok_or(RuntimeError::AddressOutOfTable(access.addr))?;
            let bytes = access.value.to_le_bytes();
            let target = ram
                .get_mut(start..start + width)
                .ok_or_else(|| RuntimeError::Proof("trace RAM is too short".into()))?;
            target.copy_from_slice(&bytes[..width]);
        }
        let Some(syscall) = row.syscall else {
            continue;
        };
        if syscall.number != magnetar_spec::syscall::SYS_WRITE {
            continue;
        }
        if syscall.args[0] != 1 && syscall.args[0] != 2 {
            return Err(RuntimeError::Proof(format!(
                "row {index} write syscall has an unsupported fd"
            )));
        }
        let len = usize::try_from(syscall.args[2]).map_err(|_| {
            RuntimeError::Proof(format!("row {index} write syscall length is too large"))
        })?;
        let start = trace
            .config
            .ram_index(syscall.args[1], len)
            .ok_or(RuntimeError::AddressOutOfTable(syscall.args[1]))?;
        let end = cursor
            .checked_add(len)
            .ok_or_else(|| RuntimeError::Proof("write syscall output overflow".into()))?;
        let written = trace
            .io_output
            .get(cursor..end)
            .ok_or_else(|| RuntimeError::Proof("write syscall output is truncated".into()))?;
        let buffer = ram
            .get(start..start + len)
            .ok_or_else(|| RuntimeError::Proof("trace RAM is too short".into()))?;
        if written != buffer {
            return Err(RuntimeError::Proof(format!(
                "row {index} write syscall output does not match RAM"
            )));
        }
        cursor = end;
    }
    if cursor != trace.io_output.len() {
        return Err(RuntimeError::Proof(
            "trace output contains bytes from an unknown syscall".into(),
        ));
    }
    Ok(())
}

/// Expand each executed row with a preceding `Fetch` micro-op row.
///
/// This is the opt-in C1 expansion path: it does not change architectural
/// state, but doubles the trace rows and gives every instruction a fetch row
/// with `next_pc = pc`. The current default executor still emits the identity
/// micro-op encoding.
pub fn expand_trace_fetch_micro_ops(trace: &Trace) -> Trace {
    let mut rows = Vec::with_capacity(trace.rows.len() * 2);
    for row in &trace.rows {
        let mut fetch = row.clone();
        fetch.micro_op = magnetar_spec::MicroOpKind::Fetch;
        fetch.next_pc = fetch.pc;
        fetch.micro_pc = fetch.pc;
        fetch.rs1 = None;
        fetch.rs2 = None;
        fetch.rd = None;
        fetch.rs1_val = 0;
        fetch.rs2_val = 0;
        fetch.rd_val = 0;
        fetch.mem = None;
        fetch.extra_mem.clear();
        fetch.reservation_after = fetch.reservation_before;
        fetch.syscall = None;
        rows.push(fetch);
        rows.push(row.clone());
    }
    let mut expanded = trace.clone();
    expanded.rows = rows;
    expanded
}

pub(crate) fn check_trace_linkage(trace: &Trace) -> Result<(), RuntimeError> {
    check_trace(trace)?;
    check_io_reads(trace)?;
    check_io_writes(trace)?;
    let mut expected_pc = trace.config.entry;
    let mut expected_reservation = None;
    for (index, row) in trace.rows.iter().enumerate() {
        if row.pc != expected_pc {
            return Err(RuntimeError::Proof(format!(
                "row {index} pc {:#x} does not follow the previous row",
                row.pc
            )));
        }
        let offset = row
            .pc
            .checked_sub(trace.config.rom_base)
            .ok_or_else(|| RuntimeError::Proof(format!("row {index} pc is below ROM base")))?;
        if !offset.is_multiple_of(2) {
            return Err(RuntimeError::Proof(format!(
                "row {index} pc is not 2-byte aligned"
            )));
        }
        let rom_index = usize::try_from(offset / 4)
            .map_err(|_| RuntimeError::Proof(format!("row {index} pc is out of ROM range")))?;
        let word =
            trace.rom.get(rom_index).copied().ok_or_else(|| {
                RuntimeError::Proof(format!("row {index} pc is out of ROM range"))
            })?;
        let raw = if offset % 4 == 2 {
            (word >> 16) & 0xffff
        } else {
            word & 0xffff
        };
        let expected_len = if offset % 4 == 0 && raw & 0x3 == 0x3 {
            4
        } else {
            2
        };
        let expected_word = if expected_len == 4 { word } else { raw };
        let decoded = if expected_len == 4 {
            decode(word).map_err(|_| {
                RuntimeError::Proof(format!("row {index} has an illegal instruction"))
            })?
        } else {
            decode_compressed(raw as u16).map_err(|_| {
                RuntimeError::Proof(format!(
                    "row {index} has an unsupported compressed instruction"
                ))
            })?
        };
        if row.instruction_len != expected_len
            || row.instruction_word != expected_word
            || row.instruction != decoded
        {
            return Err(RuntimeError::Proof(format!(
                "row {index} instruction does not match the ROM image"
            )));
        }
        if row.reservation_before != expected_reservation {
            return Err(RuntimeError::Proof(format!(
                "row {index} reservation does not follow the previous row"
            )));
        }
        expected_pc = row.next_pc;
        expected_reservation = row.reservation_after;
    }
    if let Some(last) = trace.rows.last() {
        if last.next_pc != trace.final_state.pc {
            return Err(RuntimeError::Proof(
                "last row does not link to the final machine pc".into(),
            ));
        }
    }
    Ok(())
}

pub fn prove_trace_proof(trace: &Trace, width: usize) -> Result<TraceProof, RuntimeError> {
    check_trace_linkage(trace)?;
    let access = prove_trace_access(trace)?;
    let mut rows = Vec::with_capacity(trace.rows.len());
    let backend = ConstraintProofBackend;

    for row in &trace.rows {
        let Some((system, witness)) = row_cpu_relation(row, width)? else {
            rows.push(RowCpuProof::Skip);
            continue;
        };
        let proof = backend.prove(&system, &witness)?;
        let row_proof = if matches!(row.instruction.op, magnetar_spec::Op::Mul) {
            RowCpuProof::Mul(proof)
        } else if matches!(row.instruction.op, magnetar_spec::Op::Mulh) {
            RowCpuProof::Mulh(proof)
        } else if matches!(row.instruction.op, magnetar_spec::Op::Mulhsu) {
            RowCpuProof::Mulhsu(proof)
        } else if matches!(row.instruction.op, magnetar_spec::Op::Mulhu) {
            RowCpuProof::Mulhu(proof)
        } else if matches!(row.instruction.op, magnetar_spec::Op::Divu) {
            RowCpuProof::Divu(proof)
        } else if matches!(row.instruction.op, magnetar_spec::Op::Remu) {
            RowCpuProof::Remu(proof)
        } else if matches!(row.instruction.op, magnetar_spec::Op::Div) {
            RowCpuProof::Div(proof)
        } else if matches!(row.instruction.op, magnetar_spec::Op::Rem) {
            RowCpuProof::Rem(proof)
        } else if w_step_op_for(row.instruction.op).is_some() {
            RowCpuProof::W(proof)
        } else if row.instruction.op.amo_width().is_some() {
            RowCpuProof::Amo(proof)
        } else if step_op_for(row.instruction.op).is_some() {
            RowCpuProof::Alu(proof)
        } else if branch_op_for(row.instruction.op).is_some() {
            RowCpuProof::Branch(proof)
        } else if let Some(access) = row.mem {
            if access.is_write {
                RowCpuProof::Store(proof)
            } else {
                RowCpuProof::Load(proof)
            }
        } else {
            match row.instruction.op {
                magnetar_spec::Op::Jal => RowCpuProof::Jal(proof),
                magnetar_spec::Op::Jalr => RowCpuProof::Jalr(proof),
                magnetar_spec::Op::Auipc => RowCpuProof::Auipc(proof),
                _ => {
                    return Err(RuntimeError::Proof(
                        "row has a CPU relation but no proof variant".into(),
                    ))
                }
            }
        };
        rows.push(row_proof);
    }

    Ok(TraceProof {
        access,
        trace_commitment: trace_digest(trace),
        rows,
    })
}

pub fn verify_trace_proof(
    trace: &Trace,
    proof: &TraceProof,
    width: usize,
) -> Result<(), RuntimeError> {
    check_trace_linkage(trace)?;
    if proof.trace_commitment != trace_digest(trace) {
        return Err(RuntimeError::Proof(
            "trace proof does not match the supplied trace".into(),
        ));
    }
    verify_trace_access(trace, &proof.access)?;
    if proof.rows.len() != trace.rows.len() {
        return Err(RuntimeError::Proof("trace row count mismatch".into()));
    }
    let backend = ConstraintProofBackend;
    for (index, (row, row_proof)) in trace.rows.iter().zip(proof.rows.iter()).enumerate() {
        let Some((system, _)) = row_cpu_relation(row, width)? else {
            if !matches!(row_proof, RowCpuProof::Skip) {
                return Err(RuntimeError::Proof(format!(
                    "row {index} expected skip proof"
                )));
            }
            continue;
        };
        let verified = if matches!(row.instruction.op, magnetar_spec::Op::Mul) {
            matches!(row_proof, RowCpuProof::Mul(_))
        } else if matches!(row.instruction.op, magnetar_spec::Op::Mulh) {
            matches!(row_proof, RowCpuProof::Mulh(_))
        } else if matches!(row.instruction.op, magnetar_spec::Op::Mulhsu) {
            matches!(row_proof, RowCpuProof::Mulhsu(_))
        } else if matches!(row.instruction.op, magnetar_spec::Op::Mulhu) {
            matches!(row_proof, RowCpuProof::Mulhu(_))
        } else if matches!(row.instruction.op, magnetar_spec::Op::Divu) {
            matches!(row_proof, RowCpuProof::Divu(_))
        } else if matches!(row.instruction.op, magnetar_spec::Op::Remu) {
            matches!(row_proof, RowCpuProof::Remu(_))
        } else if matches!(row.instruction.op, magnetar_spec::Op::Div) {
            matches!(row_proof, RowCpuProof::Div(_))
        } else if matches!(row.instruction.op, magnetar_spec::Op::Rem) {
            matches!(row_proof, RowCpuProof::Rem(_))
        } else if w_step_op_for(row.instruction.op).is_some() {
            matches!(row_proof, RowCpuProof::W(_))
        } else if row.instruction.op.amo_width().is_some() {
            matches!(row_proof, RowCpuProof::Amo(_))
        } else if step_op_for(row.instruction.op).is_some() {
            matches!(row_proof, RowCpuProof::Alu(_))
        } else if branch_op_for(row.instruction.op).is_some() {
            matches!(row_proof, RowCpuProof::Branch(_))
        } else if let Some(access) = row.mem {
            if access.is_write {
                matches!(row_proof, RowCpuProof::Store(_))
            } else {
                matches!(row_proof, RowCpuProof::Load(_))
            }
        } else {
            match row.instruction.op {
                magnetar_spec::Op::Jal => matches!(row_proof, RowCpuProof::Jal(_)),
                magnetar_spec::Op::Jalr => matches!(row_proof, RowCpuProof::Jalr(_)),
                magnetar_spec::Op::Auipc => matches!(row_proof, RowCpuProof::Auipc(_)),
                _ => false,
            }
        };
        if !verified {
            return Err(RuntimeError::Proof(format!(
                "row {index} has the wrong CPU proof variant"
            )));
        }
        match row_proof {
            RowCpuProof::Alu(spartan)
            | RowCpuProof::Mul(spartan)
            | RowCpuProof::Mulh(spartan)
            | RowCpuProof::Mulhsu(spartan)
            | RowCpuProof::Mulhu(spartan)
            | RowCpuProof::Divu(spartan)
            | RowCpuProof::Remu(spartan)
            | RowCpuProof::Div(spartan)
            | RowCpuProof::Rem(spartan)
            | RowCpuProof::W(spartan)
            | RowCpuProof::Amo(spartan)
            | RowCpuProof::Branch(spartan)
            | RowCpuProof::Store(spartan)
            | RowCpuProof::Load(spartan)
            | RowCpuProof::Jal(spartan)
            | RowCpuProof::Jalr(spartan)
            | RowCpuProof::Auipc(spartan) => {
                backend.verify(&system, spartan)?;
            }
            RowCpuProof::Skip => {
                return Err(RuntimeError::Proof(format!(
                    "row {index} expected a CPU proof"
                )))
            }
        }
    }
    Ok(())
}

pub(crate) fn split_cpu_relations(
    system: &ConstraintSystem,
) -> (ConstraintSystem, ConstraintSystem) {
    let mut even = ConstraintSystem::new(system.num_vars);
    let mut odd = ConstraintSystem::new(system.num_vars);
    even.public_inputs = system.public_inputs.clone();
    odd.public_inputs = system.public_inputs.clone();
    for (index, constraint) in system.constraints.iter().enumerate() {
        if index % 2 == 0 {
            even.constraints.push(constraint.clone());
        } else {
            odd.constraints.push(constraint.clone());
        }
    }
    let rows = even.constraints.len().max(odd.constraints.len());
    let zero = || {
        Constraint::new(
            Expr::constant(0u64),
            Expr::constant(0u64),
            Expr::constant(0u64),
        )
    };
    while even.constraints.len() < rows {
        even.constraints.push(zero());
    }
    while odd.constraints.len() < rows {
        odd.constraints.push(zero());
    }
    (even, odd)
}

pub(crate) fn cpu_segment_layout(len: usize) -> Result<WitnessLayout, RuntimeError> {
    let chunk = if len >= 2 { len / 2 } else { len };
    let mut segments = Vec::new();
    let mut offset = 0;
    let mut index = 0;
    while offset < len {
        let size = chunk.min(len - offset);
        segments.push(Segment::new(
            format!("cpu{index}"),
            offset,
            size,
            SegmentKind::Direct,
            SegmentOwner::Cpu,
        ));
        offset += size;
        index += 1;
    }
    WitnessLayout::new(segments).map_err(|error| RuntimeError::Proof(error.to_string()))
}

/// Standalone lockstep CPU proof over the merged row system.
///
/// The reference has one packed relation, so both sides use the same system;
/// this exercises the lockstep outer/inner path and segment claim routing on
/// the real CPU witness.
pub fn prove_cpu_lockstep(
    trace: &Trace,
    width: usize,
) -> Result<LockstepProof<P3Commitment, P3Opening>, RuntimeError> {
    let (system, witness) = merged_cpu_system(trace, width)?;
    let (system_a, system_b) = split_cpu_relations(&system);
    let z = witness_vector(&system, &witness)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    let layout = cpu_segment_layout(z.len())?;
    let pcs = P3BinaryPcs::new(100);
    prove_lockstep(&system_a, &system_b, &witness, &layout, &pcs)
        .map_err(|error| RuntimeError::Proof(error.to_string()))
}

pub fn verify_cpu_lockstep(
    trace: &Trace,
    proof: &LockstepProof<P3Commitment, P3Opening>,
    width: usize,
) -> Result<(), RuntimeError> {
    let (system, witness) = merged_cpu_system(trace, width)?;
    let (system_a, system_b) = split_cpu_relations(&system);
    let z = witness_vector(&system, &witness)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    let layout = cpu_segment_layout(z.len())?;
    let pcs = P3BinaryPcs::new(100);
    verify_lockstep(&system_a, &system_b, &layout, proof, &pcs)
        .map_err(|error| RuntimeError::Proof(error.to_string()))
}

pub(crate) fn prove_unified_with_plan(
    trace: &Trace,
    width: usize,
    plan: &crate::protocol::ProtocolPlan,
) -> Result<UnifiedTraceProof, RuntimeError> {
    prove_unified_with_plan_group(trace, width, plan, None)
}

pub(crate) fn prove_unified_with_plan_group(
    trace: &Trace,
    width: usize,
    plan: &crate::protocol::ProtocolPlan,
    group: Option<usize>,
) -> Result<UnifiedTraceProof, RuntimeError> {
    let mut context = crate::protocol::UnifiedProveContext::new_with_group(trace, width, group)?;
    for stage in plan.execution() {
        match stage {
            crate::protocol::ExecutionStage::Commit => context.commit()?,
            crate::protocol::ExecutionStage::Access => context.prove_access()?,
            crate::protocol::ExecutionStage::Shout => context.prove_shout()?,
            crate::protocol::ExecutionStage::ShiftRouter => context.prove_shift_router()?,
            crate::protocol::ExecutionStage::StoreRouter => context.prove_store_router()?,
            crate::protocol::ExecutionStage::RegisterAndTrace => {
                context.prove_register_and_trace()?
            }
            crate::protocol::ExecutionStage::Cpu => context.prove_cpu()?,
            crate::protocol::ExecutionStage::Opening => context.prove_opening()?,
        }
    }
    context.finish()
}

#[allow(dead_code)]
pub(crate) fn prove_unified_inner(
    trace: &Trace,
    width: usize,
) -> Result<UnifiedTraceProof, RuntimeError> {
    prove_unified_with_plan(trace, width, &crate::protocol::ProtocolPlan::unified())
}

pub fn prove_unified_trace(trace: &Trace, width: usize) -> Result<UnifiedTraceProof, RuntimeError> {
    crate::protocol::Orchestrator::default().prove(trace, width)
}

pub fn prove_unified_trace_group(
    trace: &Trace,
    width: usize,
    group: usize,
) -> Result<UnifiedTraceProof, RuntimeError> {
    crate::protocol::Orchestrator::default().prove_group(trace, width, group)
}

/// One measured prover stage.
#[derive(Clone, Debug)]
pub struct StageTiming {
    pub stage: String,
    pub duration: std::time::Duration,
}

/// Prove the default unified plan and return per-stage wall-clock timings.
pub fn prove_unified_trace_profile(
    trace: &Trace,
    width: usize,
) -> Result<(UnifiedTraceProof, Vec<StageTiming>), RuntimeError> {
    let plan = crate::protocol::ProtocolPlan::unified();
    let mut context = crate::protocol::UnifiedProveContext::new(trace, width)?;
    let mut timings = Vec::new();
    for stage in plan.execution() {
        let started = std::time::Instant::now();
        match stage {
            crate::protocol::ExecutionStage::Commit => context.commit()?,
            crate::protocol::ExecutionStage::Access => context.prove_access()?,
            crate::protocol::ExecutionStage::Shout => context.prove_shout()?,
            crate::protocol::ExecutionStage::ShiftRouter => context.prove_shift_router()?,
            crate::protocol::ExecutionStage::StoreRouter => context.prove_store_router()?,
            crate::protocol::ExecutionStage::RegisterAndTrace => {
                context.prove_register_and_trace()?
            }
            crate::protocol::ExecutionStage::Cpu => context.prove_cpu()?,
            crate::protocol::ExecutionStage::Opening => context.prove_opening()?,
        }
        timings.push(StageTiming {
            stage: format!("{stage:?}"),
            duration: started.elapsed(),
        });
    }
    let started = std::time::Instant::now();
    let proof = context.finish()?;
    timings.push(StageTiming {
        stage: "Finish".into(),
        duration: started.elapsed(),
    });
    Ok((proof, timings))
}

pub fn logup_shout_router_link_claims(
    proof: &UnifiedTraceProof,
    logup: &crate::logup_shout::LogupShoutProof,
) -> Result<Vec<(magnetar_pcs::P3MosaicPoint, Vec<F2_128>)>, RuntimeError> {
    if logup.link_claims.len() != 12 {
        return Err(RuntimeError::Proof("missing logup Shout link claims".into()));
    }
    let link = &logup.link_claims;
    let width = link[..4].to_vec();
    let mut code = F2_128::from(0u64);
    for (bit, value) in link[4..].iter().enumerate() {
        if value.value() == 1 {
            code = code + F2_128::from(1u128 << bit);
        }
    }
    let point = logup.link_point.clone();
    let mut out = Vec::new();
    if proof.commitment.tables.len() > proof.rom_index {
        if let (Some(descriptor), Some(ring_switch)) =
            (&proof.packed_mosaic, &proof.rom_ring_switch)
        {
            // Packed path: split the ROM claim into the packed bit table and
            // the scalar table.
            let mapping = descriptor.mapping.get(proof.rom_index).ok_or_else(|| {
                RuntimeError::Proof("packed mosaic descriptor lacks the ROM table".into())
            })?;
            let bit_values: Vec<F2_128> = mapping
                .bit_columns
                .iter()
                .map(|index| logup.rom_claims[*index])
                .collect();
            let backend = magnetar_pcs::P3BatchColumnPcs::new(
                magnetar_pcs::P3BinaryPcs::with_params(100, 2, 21, 2),
            );
            let switch = magnetar_proof::BatchedRingSwitch::new(backend);
            let claims = switch
                .verify_claims(&logup.rom_point, &bit_values, ring_switch)
                .map_err(|error| RuntimeError::Proof(error.to_string()))?
                .ok_or_else(|| {
                    RuntimeError::Proof("packed ROM ring-switch claims rejected".into())
                })?;
            if let Some(table) = mapping.packed_table {
                out.push((
                    magnetar_pcs::P3MosaicPoint {
                        table,
                        point: claims.ry.clone(),
                        columns: (0..claims.packed_values.len()).collect(),
                        next_columns: Vec::new(),
                    },
                    claims.packed_values.clone(),
                ));
            }
            if let Some(table) = mapping.scalar_table {
                let scalar_values: Vec<F2_128> = mapping
                    .scalar_columns
                    .iter()
                    .map(|index| logup.rom_claims[*index])
                    .collect();
                out.push((
                    magnetar_pcs::P3MosaicPoint {
                        table,
                        point: logup.rom_point.clone(),
                        columns: (0..scalar_values.len()).collect(),
                        next_columns: Vec::new(),
                    },
                    scalar_values,
                ));
            }
        } else {
            out.push((
                magnetar_pcs::P3MosaicPoint {
                    table: proof.rom_index,
                    point: logup.rom_point.clone(),
                    columns: (0..logup.rom_claims.len()).collect(),
                    next_columns: Vec::new(),
                },
                logup.rom_claims.clone(),
            ));
        }
    }
    if let Some(index) = proof.shift_router_index {
        let total = proof.commitment.tables[index].num_columns;
        if total >= 10 {
            out.push((
                magnetar_pcs::P3MosaicPoint {
                    table: index,
                    point: point.clone(),
                    columns: vec![total - 8],
                    next_columns: Vec::new(),
                },
                vec![code],
            ));
        }
    }
    if let Some(index) = proof.store_router_index {
        let total = proof.commitment.tables[index].num_columns;
        if total >= 10 {
            out.push((
                magnetar_pcs::P3MosaicPoint {
                    table: index,
                    point,
                    columns: (total - 7..total - 3).collect(),
                    next_columns: Vec::new(),
                },
                width,
            ));
        }
    }
    Ok(out)
}

pub(crate) fn verify_unified_with_plan(
    trace: &Trace,
    proof: &UnifiedTraceProof,
    width: usize,
    plan: &crate::protocol::ProtocolPlan,
) -> Result<(), RuntimeError> {
    verify_unified_with_plan_impl(trace, proof, width, plan, true)
}

pub(crate) fn verify_unified_with_plan_impl(
    trace: &Trace,
    proof: &UnifiedTraceProof,
    width: usize,
    plan: &crate::protocol::ProtocolPlan,
    verify_selected: bool,
) -> Result<(), RuntimeError> {
    let profile = std::env::var_os("MAGNETAR_PROFILE_VERIFY").is_some();
    if let Some(logup_shout) = &proof.logup_shout {
        let witness = crate::binary_shout::BinaryShoutWitness::from_trace(trace)
            .map_err(|error| RuntimeError::Proof(error.to_string()))?;
        crate::logup_shout::verify_logup_shout_against_witness(logup_shout, &witness)?;
    }
    if let Some(committed) = &proof.committed_logup_shout {
        let started = std::time::Instant::now();
        let witness_time = std::time::Instant::now();
        // Trace-carrying verifier: the committed Shout tables (reader word
        // column, position column, pushforward) are host-derived from the
        // trace, and the statement-only verifier binds them through the v3
        // statement root. Here the trace itself is the anchor, so recompute the
        // host tables commitment and require the proof's batch commitment to
        // match. The logup* argument alone does not bind `T_pos` or the
        // pushforward table, so without this check this entry point would accept
        // a forged Shout argument (the classic path is bound by rebuilding the
        // witness from the trace instead).
        let expected_tables = crate::logup_shout::committed_statement_data(trace)?.table_root;
        if crate::logup_shout::committed_tables_root(&committed.table_commitment) != expected_tables
        {
            return Err(RuntimeError::Proof(
                "committed logup Shout tables do not match the trace".into(),
            ));
        }
        let rom_binding = crate::rom_hash(&trace.rom);
        let trace_len = trace.rows.len() as u64;
        let verify_started = std::time::Instant::now();
        crate::logup_shout::verify_committed_logup_shout(
            committed,
            &trace.rom,
            &rom_binding,
            trace_len,
        )?;
        if profile {
            eprintln!(
                "verify_unified committed logup: bind {:?} verify {:?} (rom hash {:?})",
                verify_started.duration_since(witness_time),
                started.elapsed(),
                witness_time.elapsed(),
            );
        }
    } else if crate::logup_shout::linear_shout_enabled()
        && !crate::logup_shout::classic_logup_enabled()
    {
        return Err(RuntimeError::Proof(
            crate::logup_shout::PRE_M4V3_ERROR.into(),
        ));
    } else if let Some(trace_logup) = &proof.trace_logup_shout {
        let started = std::time::Instant::now();
        let witness = crate::binary_shout::BinaryShoutWitness::from_trace(trace)
            .map_err(|error| RuntimeError::Proof(error.to_string()))?;
        let witness_time = started.elapsed();
        let verify_started = std::time::Instant::now();
        crate::logup_shout::verify_trace_logup_shout(
            trace_logup,
            &witness,
            &crate::rom_hash(&trace.rom),
        )?;
        if profile {
            eprintln!(
                "trace logup witness: {witness_time:?} verify: {:?}",
                verify_started.elapsed()
            );
        }
    }

    if proof.virtual_claim_root != [0u8; 32] {
        if let Some(selected) = &proof.selected_cpu {
            let set = crate::virtual_claims::VirtualClaimSet::from_selected(selected)
                .map_err(|error| RuntimeError::Proof(error.to_string()))?;
            if set.root != proof.virtual_claim_root {
                return Err(RuntimeError::Proof(
                    "virtual claim root does not match selected CPU proof".into(),
                ));
            }
        } else {
            return Err(RuntimeError::Proof(
                "virtual claim root without selected CPU proof".into(),
            ));
        }
    }
    let context_started = std::time::Instant::now();
    let mut context = crate::protocol::UnifiedVerifyContext::new(trace, proof, width)?;
    if profile {
        eprintln!("unified context: {:?}", context_started.elapsed());
    }
    for stage in plan.execution() {
        let started = std::time::Instant::now();
        match stage {
            crate::protocol::ExecutionStage::Commit => {}
            crate::protocol::ExecutionStage::Access => context.verify_access()?,
            crate::protocol::ExecutionStage::Shout => context.verify_shout()?,
            crate::protocol::ExecutionStage::ShiftRouter => context.verify_shift_router()?,
            crate::protocol::ExecutionStage::StoreRouter => context.verify_store_router()?,
            crate::protocol::ExecutionStage::RegisterAndTrace => {
                context.verify_register_and_trace()?
            }
            crate::protocol::ExecutionStage::Cpu => {
                let dynamic_selected = proof
                    .selected_cpu
                    .as_ref()
                    .is_some_and(|selected| selected.op == crate::simd_dual::SelectedOp::Dynamic);
                if !(dynamic_selected && proof.gated.is_none()) {
                    context.verify_cpu()?
                }
            }
            crate::protocol::ExecutionStage::Opening => context.verify_opening()?,
        }
        if profile {
            eprintln!("verify stage {stage:?}: {:?}", started.elapsed());
        }
    }
    if verify_selected {
        if let Some(selected) = &proof.selected_cpu {
            if selected.op == crate::simd_dual::SelectedOp::Dynamic {
                crate::simd_dual::verify_dynamic_cpu_claims(
                    trace,
                    selected,
                    &crate::protocol::selected_backend(),
                )?;
            } else {
                crate::simd_dual::verify_selected_cpu_claims(
                    selected,
                    &crate::protocol::selected_backend(),
                )?;
            }
        }
    }
    let has_amo = crate::amo_bundle::has_amo_events(trace);
    if has_amo != proof.amo.is_some() {
        return Err(RuntimeError::Proof(
            "AMO bundle presence does not match the trace".into(),
        ));
    }
    if let Some(amo) = &proof.amo {
        crate::amo_bundle::verify_amo_bundle(trace, width, amo)?;
    }
    if let Some(mut routed) = context.take_routed_claims() {
        plan.check_virtual_claims(&routed)
            .map_err(|error| RuntimeError::Proof(error.to_string()))?;
        plan.consume_virtual_claims(&mut routed)
            .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    }
    Ok(())
}

#[allow(dead_code)]
pub(crate) fn verify_unified_inner(
    trace: &Trace,
    proof: &UnifiedTraceProof,
    width: usize,
) -> Result<(), RuntimeError> {
    verify_unified_with_plan(
        trace,
        proof,
        width,
        &crate::protocol::ProtocolPlan::unified(),
    )
}

/// Verify a unified proof against the public statement before rebuilding the
/// row systems. Program identity is bound through the ROM carried by the trace.
/// Pick the native dynamic selected CPU path when the trace is expressible by
/// the dynamic component row; otherwise fall back to the reference prover.
pub fn prove_unified_trace_auto(
    trace: &Trace,
    width: usize,
) -> Result<UnifiedTraceProof, RuntimeError> {
    match crate::simd_dual::mixed_trace_component_mask(trace, width) {
        Ok(_) => prove_unified_trace_dynamic_native(trace, width),
        Err(_) => prove_unified_trace(trace, width),
    }
}

/// Peak RSS in GiB (in-process `getrusage` high-water mark; the earlier
/// `resident_gib()` helper shelled out to `ps`, which the sandbox blocks, so
/// every stage print reported 0.00 and MEMORY_PATH.md §3.1's attribution was
/// blind -- the stage prints now use `memory_gib()` below).
pub(crate) fn peak_rss_gib() -> f64 {
    magnetar_proof::peak_rss_bytes()
        .map(|bytes| bytes as f64 / (1u64 << 30) as f64)
        .unwrap_or(0.0)
}

/// Current physical footprint in GiB (macOS `phys_footprint`; 0 elsewhere).
pub(crate) fn footprint_gib() -> f64 {
    magnetar_proof::alloc_release::phys_footprint_bytes()
        .map(|bytes| bytes as f64 / (1u64 << 30) as f64)
        .unwrap_or(0.0)
}

/// Both memory metrics formatted for a stage print.
///
/// RSS counts pages the allocator has freed but not returned (libmalloc's
/// `MADV_FREE_REUSABLE`), the footprint does not; MEMORY_PATH.md §3 requires
/// quoting both.
pub(crate) fn memory_gib() -> String {
    format!(
        "rss_peak={:.2} GiB footprint={:.2} GiB",
        peak_rss_gib(),
        footprint_gib()
    )
}

pub fn prove_unified_trace_dynamic_native(
    trace: &Trace,
    width: usize,
) -> Result<UnifiedTraceProof, RuntimeError> {
    prove_unified_trace_dynamic_native_with_split(
        trace,
        width,
        crate::simd_dual::split_mode_enabled(),
        std::env::var_os("MAGNETAR_SPLIT_CLAIM").is_some(),
    )
}

/// [`prove_unified_trace_dynamic_native`] with an explicit split decision.
pub(crate) fn prove_unified_trace_dynamic_native_with_split(
    trace: &Trace,
    width: usize,
    split: bool,
    claimed: bool,
) -> Result<UnifiedTraceProof, RuntimeError> {
    let mut proof =
        prove_unified_trace_dynamic_native_profile_with_split(trace, width, split, claimed)?.0;
    if crate::m4a_binding::dedup_enabled() {
        // M4a dedup: the statement root carries the packed-bits commitment; the
        // prover must bind the same trace-derived root.
        proof.trace_claim_root = crate::claim_table::statement_claim_root(trace);
    }
    Ok(proof)
}

/// Native trace-verifier mode: the caller supplies the trace, so the O(rows)
/// complete claim proof is not carried in the proof. The claim root and trace
/// commitment still bind the statement.
pub fn prove_unified_trace_dynamic_native_trace(
    trace: &Trace,
    width: usize,
) -> Result<UnifiedTraceProof, RuntimeError> {
    let mut proof = prove_unified_trace_dynamic_native_profile(trace, width)?.0;
    proof.claim_proof = None;
    proof.trace_claim_root = crate::trace_claims::TraceClaimTree::build(trace).root();
        if crate::m4a_binding::dedup_enabled() {
        proof.trace_claim_root = crate::paper_statement_claim_root(trace, width);
    }
    Ok(proof)
}

/// M4b paper-path default: committed-pushforward linear Shout.
///
/// The paper path no longer needs `MAGNETAR_LINEAR_SHOUT=1` on the non-v4 path:
/// the committed linear Shout is the default because it is strictly better on
/// all four metrics at `2^16` (proof -30 KB, verify CPU -9.5 %, peak -0.62 GiB,
/// and it closes the paper verifier's "Shout carried but not verified" gap;
/// POLYLOG_CLAIM_VERIFIER.md §C.13.1). `MAGNETAR_CLASSIC_LOGUP=1` restores the
/// classic paper wire (`logup_shout` + `shout`/`packed_shout`) for a same-binary
/// A/B.
///
/// The native trace path keeps its own `MAGNETAR_LINEAR_SHOUT=1` opt-in (M4v3
/// trades +151 KB of proof for -36 % verify CPU, §C.13.1). M5 v4 mode keeps its
/// explicit three-env gate: `claim_table::statement_claim_root_v4` composes the
/// shout component of the v4 root from `MAGNETAR_LINEAR_SHOUT`, so under v4 the
/// prover must keep honouring that env (and keep producing classic fields when
/// it is unset) instead of silently taking the paper default.
pub fn paper_committed_logup_enabled() -> bool {
    !crate::logup_shout::classic_logup_enabled()
        && (crate::logup_shout::linear_shout_enabled()
            || !crate::claim_table::claims_v4_enabled())
}

/// Statement `trace_claim_root` for paper-path proofs under the current
/// switches.
///
/// Paper proofs default to the M4b committed linear Shout, whose v3 root is
/// `H("claim-shout-v3" || claim_binding_v1 || host-derived Shout tables root)`.
/// [`crate::claim_table::statement_claim_root`] keeps its legacy/native meaning
/// (v1, or v3 only under `MAGNETAR_LINEAR_SHOUT=1`), so paper statements must be
/// built with this helper. It mirrors the prover exactly: classic wire, M5 v4
/// mode (whose root composes its own shout component) and every fallback
/// delegate to `statement_claim_root`.
pub fn paper_statement_claim_root(trace: &Trace, width: usize) -> [u8; 32] {
    if crate::claim_table::claims_v4_enabled() || !paper_committed_logup_enabled() {
        return crate::claim_table::statement_claim_root(trace);
    }
    let Ok(data) = crate::logup_shout::committed_statement_data(trace) else {
        return crate::claim_table::statement_claim_root(trace);
    };
    // At width 64 the dynamic prover always builds the claim table, so the v1
    // component is the composed claim binding. Other widths fall back to the
    // legacy row root, exactly like the prover's `_inner` else-branch.
    if crate::claim_table::claim_table_enabled()
        && width == crate::claim_table::CLAIM_TABLE_WIDTH
    {
        return data.statement_root;
    }
    crate::claim_table::claim_shout_v3_root(
        &crate::claim_table::claim_rows_root(trace),
        &data.table_root,
    )
}

/// Paper-path baseline: committed Shout + committed selected CPU + complete
/// claim proof. The proof-only verifier rebuilds the trace from claims and
/// checks the committed Shout claims against that witness.
pub fn prove_unified_trace_paper(
    trace: &Trace,
    width: usize,
) -> Result<UnifiedTraceProof, RuntimeError> {
    // M4b is the paper-path default: the committed-pushforward linear Shout
    // replaces the classic `logup_shout` (whose 25-column mosaic opening
    // dominated the paper proof) and the classic Shout stage proofs.
    // `MAGNETAR_CLASSIC_LOGUP=1` restores the classic wire for the A/B.
    let linear_shout = paper_committed_logup_enabled();
    let classic_shout = if linear_shout {
        None
    } else {
        let witness = crate::binary_shout::BinaryShoutWitness::from_trace(trace)
            .map_err(|error| RuntimeError::Proof(error.to_string()))?;
        let mut logup = crate::logup_shout::prove_logup_shout(&witness)
            .map_err(|error| RuntimeError::Proof(error.to_string()))?;
        logup.logup.pushforwards.clear();
        Some(logup)
    };
    // The committed Shout's ROM claim is opened with the mosaic, so the prover
    // folds it in before the opening; the trace Logup-Shout worker is skipped.
    let shout_rom = classic_shout
        .as_ref()
        .map(|logup| (&logup.rom_point[..], &logup.rom_claims[..]));
    let mut proof = prove_unified_trace_dynamic_native_profile_inner(
        trace,
        width,
        shout_rom,
        false,
        linear_shout,
        false,
        false,
    )?
    .0;
    proof.logup_shout = classic_shout;
    proof.trace_logup_shout = None;
    let claim_table = proof
        .claim_proof
        .as_ref()
        .and_then(|claims| claims.table.clone());
    if !crate::claim_table::claims_v4_enabled() {
        proof.claim_proof = Some(crate::trace_claims::ClaimProof::from_trace_reg(trace));
        if let Some(claims) = proof.claim_proof.as_mut() {
            claims.table = claim_table;
        }
    }
    if let Some(selected) = &proof.selected_cpu {
        if let Ok(set) = crate::virtual_claims::VirtualClaimSet::from_selected(selected) {
            proof.virtual_claim_root = set.root;
        }
    }
    crate::m4a_binding::bind_proof_root(&mut proof);
    if crate::m4a_binding::dedup_enabled() {
        proof.trace_claim_root = crate::paper_statement_claim_root(trace, width);
    }
    Ok(proof)
}

/// Native dynamic prover with per-stage wall-clock timings.
pub fn prove_unified_trace_dynamic_native_profile(
    trace: &Trace,
    width: usize,
) -> Result<(UnifiedTraceProof, Vec<StageTiming>), RuntimeError> {
    prove_unified_trace_dynamic_native_profile_with_split(
        trace,
        width,
        crate::simd_dual::split_mode_enabled(),
        std::env::var_os("MAGNETAR_SPLIT_CLAIM").is_some(),
    )
}

/// [`prove_unified_trace_dynamic_native_profile`] with the split decision taken
/// from the caller instead of `MAGNETAR_BASE_COLS_SPLIT`. Tests use this to
/// exercise the split verifier path without mutating process-wide env flags.
pub(crate) fn prove_unified_trace_dynamic_native_profile_with_split(
    trace: &Trace,
    width: usize,
    split: bool,
    claimed: bool,
) -> Result<(UnifiedTraceProof, Vec<StageTiming>), RuntimeError> {
    let (mut proof, timings) = prove_unified_trace_dynamic_native_profile_inner(
        trace,
        width,
        None,
        true,
        crate::logup_shout::linear_shout_enabled()
            && !crate::logup_shout::classic_logup_enabled(),
        split,
        claimed,
    )?;
    // Attach the per-class split's position binding so the verifier can check it
    // against the statement alone.
    if split {
        let keys = crate::simd_dual::position_keys(trace, width)?;
        proof.split_binding = Some(crate::position_binding::prove_position_binding(&keys)?);
    }
    return Ok((proof, timings));
    #[allow(unreachable_code)]
    {
    // M4v3 stays a measured opt-in on the native path: the committed proof is
    // pure addition there (+151 KB) in exchange for verify CPU -36 %.
    let linear_shout = crate::logup_shout::linear_shout_enabled()
        && !crate::logup_shout::classic_logup_enabled();
    prove_unified_trace_dynamic_native_profile_inner(
        trace,
        width,
        None,
        true,
        linear_shout,
        crate::simd_dual::split_mode_enabled(),
        std::env::var_os("MAGNETAR_SPLIT_CLAIM").is_some(),
    )
    }
}

/// Shared native profile prover. `shout_rom` folds an externally computed
/// committed-Shout ROM claim into the mosaic opening instead of running the
/// trace Logup-Shout worker. `linear_shout` is the caller's path-specific
/// decision: M4b defaults on for the paper path, M4v3 stays opt-in on the
/// native path, and `MAGNETAR_CLASSIC_LOGUP=1` forces both back to classic.
fn prove_unified_trace_dynamic_native_profile_inner(
    trace: &Trace,
    width: usize,
    shout_rom: Option<(&[F2_128], &[F2_128])>,
    with_trace_logup: bool,
    linear_shout: bool,
    split: bool,
    claimed: bool,
) -> Result<(UnifiedTraceProof, Vec<StageTiming>), RuntimeError> {
    let selected_started = std::time::Instant::now();
    let backend = crate::protocol::selected_backend();
    let packed_witness = if with_trace_logup || linear_shout {
        crate::binary_shout::BinaryShoutWitness::from_trace(trace).ok()
    } else {
        None
    };
    // M4b: on the paper path (`with_trace_logup == false`) the classic Shout
    // stage proof is replaced by the committed linear Shout.
    let skip_classic_shout = linear_shout && !with_trace_logup;
    // Memory switches. The selected thread's commit/products overlap the main
    // thread's stages and the process peak is the sum of the two working sets,
    // so delay the selected commit by one or two stages:
    //
    // * `MAGNETAR_SERIALIZE_ACCESS=1`: release after the Access stage, so the
    //   selected commit/products no longer overlap the Access prover's dense
    //   factor arrays.
    // * `MAGNETAR_SERIALIZE_PRODUCTS=1`: release after the mosaic Opening, so
    //   the products no longer overlap it either (implies the Access gate).
    //
    // Both only move the gate: the transcript, the proof and the verifier are
    // unchanged. The cost is prove wall, because the selected products (the
    // long pole) start that much later.
    let serialize_products = std::env::var_os("MAGNETAR_SERIALIZE_PRODUCTS").is_some();
    let serialize_access =
        serialize_products || std::env::var_os("MAGNETAR_SERIALIZE_ACCESS").is_some();
    std::thread::scope(|scope| {
        // Hold the selected witness commit until the mosaic commit is done:
        // two codeword+Merkle transients would otherwise overlap and double
        // the process peak.
        let (commit_done, commit_gate) = std::sync::mpsc::channel::<()>();
        let selected = scope.spawn(move || {
            // `MAGNETAR_BASE_COLS_SPLIT=1` (T5): the split's own segment proofs
            // replace the union selected witness, so the union bit matrix and
            // its codeword are never allocated.
            if split {
                crate::simd_dual::prove_dynamic_cpu_claims_split_after(
                    trace,
                    width,
                    commit_gate,
                    claimed,
                )
            } else {
                crate::simd_dual::prove_dynamic_cpu_claims_after(
                    trace,
                    width,
                    &backend,
                    commit_gate,
                )
            }
        });
        let mut committed_logup_shout = if linear_shout {
            packed_witness.as_ref().map(|witness| {
                let rom_binding = crate::rom_hash(&trace.rom);
                let trace_len = trace.rows.len() as u64;
                scope.spawn(move || {
                    crate::logup_shout::prove_committed_logup_shout(
                        witness,
                        &rom_binding,
                        trace_len,
                    )
                })
            })
        } else {
            None
        };
        let mut trace_logup_shout = if linear_shout {
            None
        } else {
            packed_witness.as_ref().map(|witness| {
                scope.spawn(|| {
                    crate::logup_shout::prove_trace_logup_shout(witness, crate::rom_hash(&trace.rom))
                })
            })
        };
        let mut committed_logup = None;
        let plan = crate::protocol::ProtocolPlan::unified();
        let context_started = std::time::Instant::now();
        // The dynamic selected proof replaces the unified CPU/gated claims and
        // the caller discards their openings, so do not materialize those
        // columns (each is `cycles * base_cols` field elements at RV64 scale).
        let mut context =
            crate::protocol::UnifiedProveContext::new_without_cpu_columns(trace, width, None)?;
        context.set_skip_classic_shout(skip_classic_shout);
        let mut trace_logup = None;
        let mut timings = Vec::new();
        if std::env::var_os("MAGNETAR_PROFILE_UNIFIED").is_some() {
            eprintln!(
                "unified context: {:?} {}",
                context_started.elapsed(),
                memory_gib()
            );
        }
        for stage in plan.execution() {
            let started = std::time::Instant::now();
            match stage {
                crate::protocol::ExecutionStage::Commit => {
                    context.commit()?;
                    if !serialize_access {
                        let _ = commit_done.send(());
                    }
                }
                crate::protocol::ExecutionStage::Access => {
                    context.prove_access()?;
                    if serialize_access && !serialize_products {
                        let _ = commit_done.send(());
                    }
                }
                crate::protocol::ExecutionStage::Shout => context.prove_shout()?,
                crate::protocol::ExecutionStage::ShiftRouter => context.prove_shift_router()?,
                crate::protocol::ExecutionStage::StoreRouter => context.prove_store_router()?,
                crate::protocol::ExecutionStage::RegisterAndTrace => {
                    context.prove_register_and_trace()?
                }
                crate::protocol::ExecutionStage::Opening => {
                    // The trace Logup-Shout ROM claim is opened together with
                    // the other mosaic claims, so bind it before opening.
                    if let Some(handle) = committed_logup_shout.take() {
                        let (committed, _tables_root) = handle
                            .join()
                            .map_err(|_| {
                                RuntimeError::Proof("committed logup Shout worker panicked".into())
                            })?
                            .map_err(|error| {
                                RuntimeError::Proof(format!("committed logup prover: {error}"))
                            })?;
                        committed_logup = Some(committed);
                    }
                    if let Some(handle) = trace_logup_shout.take() {
                        let logup = handle
                            .join()
                            .map_err(|_| {
                                RuntimeError::Proof("logup Shout worker panicked".into())
                            })?
                            .map_err(|error| {
                                RuntimeError::Proof(format!("trace logup prover: {error}"))
                            })?;
                        trace_logup = Some(logup);
                    }
                    if let Some((point, values)) = shout_rom {
                        context.add_logup_shout_rom(point, values)?;
                    }
                    context.prove_opening()?;
                    if serialize_products {
                        let _ = commit_done.send(());
                    }
                }
                crate::protocol::ExecutionStage::Cpu => {}
            }
            timings.push(StageTiming {
                stage: format!("{stage:?}"),
                duration: started.elapsed(),
            });
            // Access and Opening are the unified stages that drop large
            // transients. No-op unless MAGNETAR_RELEASE_TRANSIENTS=1.
            match stage {
                crate::protocol::ExecutionStage::Access => {
                    magnetar_proof::alloc_release::release("unified Access");
                }
                crate::protocol::ExecutionStage::Opening => {
                    magnetar_proof::alloc_release::release("unified Opening");
                }
                _ => {}
            }
            if std::env::var_os("MAGNETAR_PROFILE_UNIFIED").is_some() {
                eprintln!(
                    "unified {stage:?}: {:?} {}",
                    started.elapsed(),
                    memory_gib()
                );
            }
        }
        let started = std::time::Instant::now();
        // No-op if the Commit stage already released the gate.
        let _ = commit_done.send(());
        let mut proof = context.finish()?;
        timings.push(StageTiming {
            stage: "Finish".into(),
            duration: started.elapsed(),
        });
        magnetar_proof::alloc_release::release("unified finish");
        proof.gated = None;
        proof.cpu = None;
        proof.e5_opening = None;
        proof.trace_logup_shout = trace_logup;
        proof.committed_logup_shout = committed_logup;
        proof.selected_cpu = Some(
            selected
                .join()
                .map_err(|_| RuntimeError::Proof("selected CPU worker panicked".into()))?
                .map_err(|error| RuntimeError::Proof(format!("selected prover: {error}")))?,
        );
        if let Some(selected) = &proof.selected_cpu {
            if let Ok(set) = crate::virtual_claims::VirtualClaimSet::from_selected(selected) {
                proof.virtual_claim_root = set.root;
            }
            // Commit the claim columns and prove the claim relation against the
            // selected claim target (polylog verifier, width 64 only).
            // Split mode commits per-segment witnesses, not the union one the
            // claim table opens, so it runs without that table (its trace-path
            // verifier binds the segments to the trace directly; the
            // statement-only claim binding over split segments is still open).
            if selected.op == crate::simd_dual::SelectedOp::Dynamic
                && width == crate::claim_table::CLAIM_TABLE_WIDTH
                && crate::claim_table::claim_table_enabled()
                && !crate::simd_dual::split_mode_enabled()
                && selected.split.is_none()
            {
                let (table, binding_root) =
                    crate::claim_table::prove_claim_table(trace, width, selected)?;
                if let Some(claims) = proof.claim_proof.as_mut() {
                    claims.table = Some(table);
                }
                proof.trace_claim_root = binding_root;
                // M5 v4: the row payload (blob/full openings + row Merkle root)
                // is replaced by the claim-table commitment. The verifier side of
                // v4 is dependency-gated (see `verify_native_unified`).
                if crate::claim_table::claims_v4_enabled() {
                    if let Some(claims) = proof.claim_proof.as_mut() {
                        claims.complete = false;
                        claims.openings.clear();
                        claims.reg_blob = None;
                        claims.root = [0u8; 32];
                    }
                    proof.trace_claim_root = crate::claim_table::statement_claim_root(trace);
                    // M5b-2b: commit the final-RAM cell table and bind its folds
                    // at the twist cell point to the twist's final evaluation.
                    if crate::access_table::access_columns_enabled() {
                        let witness = magnetar_memory::BinaryTwistWitness::from_trace(trace)
                            .map_err(|error| RuntimeError::Proof(error.to_string()))?;
                        let evals = crate::binary_twist::binary_twist_public_evals(
                            &proof.access.ram,
                            &proof.commitment,
                        )
                        .ok_or_else(|| {
                            RuntimeError::Proof(
                                "M5b: twist public evals unavailable for the final table".into(),
                            )
                        })?;
                        proof.access_final = Some(crate::access_verify::prove_access_final(
                            &witness.final_value,
                            &evals.cell_point,
                            evals.final_eval,
                        )?);
                    }
                }
            } else {
                proof.trace_claim_root = crate::trace_claims::TraceClaimTree::build(trace).root();
            }
            // Split statement-only (v4): the split prover owns the v4 root and the
            // final-RAM table for its claimed segments (the union claim block above
            // is skipped because there is no union witness).
            let split_present = proof
                .selected_cpu
                .as_ref()
                .and_then(|selected| selected.split.as_ref())
                .is_some();
            if split_present
                && crate::claim_table::claims_v4_enabled()
                && width == crate::claim_table::CLAIM_TABLE_WIDTH
            {
                proof.trace_claim_root = crate::claim_table::statement_claim_root(trace);
                // The claimed split replaces the union claim layer; the row-claim
                // payload the native prover would otherwise carry is dead weight
                // in v4 (and is not verified by the split branch).
                proof.claim_proof = None;
                if crate::access_table::access_columns_enabled() {
                    let witness = magnetar_memory::BinaryTwistWitness::from_trace(trace)
                        .map_err(|error| RuntimeError::Proof(error.to_string()))?;
                    let evals = crate::binary_twist::binary_twist_public_evals(
                        &proof.access.ram,
                        &proof.commitment,
                    )
                    .ok_or_else(|| {
                        RuntimeError::Proof(
                            "M5b: twist public evals unavailable for the final table".into(),
                        )
                    })?;
                    proof.access_final = Some(crate::access_verify::prove_access_final(
                        &witness.final_value,
                        &evals.cell_point,
                        evals.final_eval,
                    )?);
                }
            }
            // M4a skeleton: committed Shout replaces the per-cycle trace Logup
            // rebuild. Default off; `MAGNETAR_CLASSIC_LOGUP=1` forces the
            // legacy path (A/B regression switch).
            if crate::claim_shout::committed_shout_enabled()
                && !crate::claim_shout::classic_logup_enabled()
            {
                let selected = proof
                    .selected_cpu
                    .as_ref()
                    .ok_or_else(|| RuntimeError::Proof("committed Shout without selected CPU proof".into()))?;
                let v1_root = proof.trace_claim_root;
                let (committed, shout_root) =
                    crate::claim_shout::prove_committed_shout(trace, width, selected, &v1_root)?;
                if let Some(claims) = proof.claim_proof.as_mut() {
                    claims.committed_shout = Some(committed);
                }
                proof.trace_claim_root = shout_root;
            }
            // M4 v3: the statement root binds the committed Shout tables and the
            // committed pushforward table on top of the M2/M3 claim binding.
            // M5c: in v4 the statement root already carries the committed Shout
            // tables as its second component (the host's `statement_claim_root`
            // does the same), so wrapping the root again would disagree.
            if !crate::claim_table::claims_v4_enabled() {
                if let Some(committed) = proof.committed_logup_shout.as_ref() {
                    proof.trace_claim_root = crate::logup_shout::statement_root_from_commitments(
                        &proof.trace_claim_root,
                        committed,
                    );
                }
            }
        }
        timings.push(StageTiming {
            stage: "SelectedCpu(wall)".into(),
            duration: selected_started.elapsed(),
        });
        Ok((proof, timings))
    })
}

/// Prove a unified trace whose CPU stage is the dynamic selected CPU proof.
/// This first builds the reference proof and strips the gated/E5 CPU opening;
/// the resulting proof verifies through the selected-CPU dispatch.
pub fn prove_unified_trace_dynamic(
    trace: &Trace,
    width: usize,
) -> Result<UnifiedTraceProof, RuntimeError> {
    let mut proof = prove_unified_trace(trace, width)?;
    proof.gated = None;
    proof.cpu = None;
    proof.e5_opening = None;
    proof.opening = None;
    proof.selected_cpu = Some(crate::simd_dual::prove_dynamic_cpu_claims(
        trace,
        width,
        &crate::protocol::selected_backend(),
    )?);
    Ok(proof)
}

pub fn prove_unified_revealed(
    trace: &Trace,
    width: usize,
) -> Result<UnifiedTraceProof, RuntimeError> {
    let mut proof = prove_unified_trace(trace, width)?;
    proof.opening = None;
    Ok(proof)
}

/// Merge opening points that address the same table row point, combining their
/// column lists. This reduces the number of P3 opening batches without changing
/// the claims.
pub(crate) fn merge_point_claims(
    pairs: Vec<(magnetar_pcs::P3MosaicPoint, Vec<F2_128>)>,
    skip: &std::collections::HashSet<usize>,
) -> Vec<(magnetar_pcs::P3MosaicPoint, Vec<F2_128>)> {
    use std::collections::BTreeMap;
    let mut merged: Vec<(magnetar_pcs::P3MosaicPoint, Vec<F2_128>)> = Vec::new();
    let mut index: BTreeMap<(usize, Vec<u8>, Vec<u8>), usize> = BTreeMap::new();
    for (point, values) in pairs {
        if !point.next_columns.is_empty() || skip.contains(&point.table) {
            merged.push((point, values));
            continue;
        }
        let key = (
            point.table,
            bincode::serialize(&point.point).unwrap_or_default(),
            Vec::new(),
        );
        if let Some(position) = index.get(&key).copied() {
            let entry = &mut merged[position];
            for (column, value) in point.columns.into_iter().zip(values) {
                if let Some(offset) = entry.0.columns.iter().position(|seen| *seen == column) {
                    // Keep the first value for a repeated claim.
                    let _ = offset;
                } else {
                    entry.0.columns.push(column);
                    entry.1.push(value);
                }
            }
            let mut order = (0..entry.0.columns.len()).collect::<Vec<_>>();
            order.sort_by_key(|offset| entry.0.columns[*offset]);
            entry.0.columns = order
                .iter()
                .map(|offset| entry.0.columns[*offset])
                .collect();
            entry.1 = order.iter().map(|offset| entry.1[*offset]).collect();
        } else {
            index.insert(key, merged.len());
            merged.push((point, values));
        }
    }
    merged
}

pub(crate) fn point_sort_key(point: &magnetar_pcs::P3MosaicPoint) -> (usize, Vec<usize>, Vec<u8>) {
    (
        point.table,
        point.columns.clone(),
        bincode::serialize(&point.point).unwrap_or_default(),
    )
}

/// Verify a unified proof without a trace or caller statement.
///
/// This is the proof-only entry point for the shared CPU path: CPU/gated,
/// access, auxiliary, packed Shout, and the shared Mosaic opening all verify
/// from proof-carried data.
pub fn verify_unified_proof(proof: &UnifiedTraceProof) -> Result<(), RuntimeError> {
    verify_core_proof(proof)
}

/// Verify the selected CPU proof and its virtual claim set without the full
/// trace-claim layer. This is milestone 1 of the virtual-claim integration:
/// it authenticates the CPU segment claims and PC statement, but the access
/// statement digest and Shout row binding are not yet derived from the virtual
/// claim set.
pub fn verify_virtual_cpu_layer(
    statement: &Statement,
    proof: &UnifiedTraceProof,
    width: usize,
) -> Result<[u8; 32], RuntimeError> {
    let selected = proof
        .selected_cpu
        .as_ref()
        .ok_or_else(|| RuntimeError::Proof("missing selected CPU proof".into()))?;
    let claims = crate::virtual_claims::VirtualClaimSet::from_selected(selected)?;
    if proof.virtual_claim_root != claims.root {
        return Err(RuntimeError::Proof(
            "virtual claim root does not match selected proof".into(),
        ));
    }
    if proof.trace_commitment != statement.trace_commitment {
        return Err(RuntimeError::Proof(
            "trace commitment does not match the public statement".into(),
        ));
    }
    let virtual_cpu = crate::virtual_claims::VirtualCpuProof {
        width,
        cycles: selected.cycles,
        trace_commitment: proof.trace_commitment,
        initial_pc: selected.initial_pc,
        final_pc: selected.final_pc,
        claims: claims.clone(),
        selected_cpu: selected.clone(),
    };
    crate::virtual_claims::verify_virtual_cpu(statement, &virtual_cpu, width)?;
    Ok(claims.root)
}

pub(crate) fn verify_table_batch_claims(
    proof: &UnifiedTraceProof,
    points: &[(magnetar_pcs::P3MosaicPoint, Vec<F2_128>)],
) -> Result<(), RuntimeError> {
    for batch in &proof.table_batches {
        let shape = &proof.commitment.tables[batch.table];
        let table = magnetar_pcs::P3MosaicTable {
            columns: (0..shape.num_columns)
                .map(|_| vec![F2_128::from(0u64); 1usize << shape.num_variables])
                .collect(),
        };
        let mosaic = magnetar_pcs::mosaic::PackedMosaic::new(&table.columns)
            .map_err(|error| RuntimeError::Proof(error.to_string()))?;
        let mut claims = Vec::new();
        for (point, values) in points {
            if point.table != batch.table {
                continue;
            }
            for (offset, column) in point.columns.iter().enumerate() {
                if let Some(value) = values.get(offset) {
                    claims.push((
                        mosaic
                            .lift(*column, &point.point)
                            .map_err(|error| RuntimeError::Proof(error.to_string()))?,
                        *value,
                    ));
                }
            }
        }
        let mut transcript = magnetar_transcript::Sha256Transcript::new("table-batch");
        transcript.absorb(
            "commitment",
            &bincode::serialize(&proof.commitment).unwrap_or_default(),
        );
        transcript.absorb("table", &(batch.table as u64).to_le_bytes());
        magnetar_pcs::mosaic::verify_batching(
            &batch.batch,
            &claims,
            mosaic.total_bits,
            &mut transcript,
        )
        .map_err(|error| RuntimeError::Proof(error.to_string()))?;
        let row_bits = batch.row_point.len();
        let suffix = &batch.batch.point[row_bits..];
        let mut rebuilt = F2_128::from(0u64);
        for (column, value) in batch.values.iter().enumerate() {
            let component = &mosaic.components[column];
            rebuilt = rebuilt + magnetar_proof::eq(suffix, &component.suffix) * *value;
        }
        if rebuilt != batch.batch.value {
            return Err(RuntimeError::Proof("table batch value mismatch".into()));
        }
    }
    Ok(())
}

/// Remap the twist claims into the packed plan on the verifier side.
pub(crate) fn remap_packed_claims_verifier(
    descriptor: &magnetar_pcs::packed_mosaic::PackedMosaicDescriptor,
    ring_switch: Option<&magnetar_proof::RingSwitchClaimsProof>,
    ram_index: usize,
    points: Vec<magnetar_pcs::P3MosaicPoint>,
    values: Vec<Vec<F2_128>>,
) -> Result<(Vec<magnetar_pcs::P3MosaicPoint>, Vec<Vec<F2_128>>), RuntimeError> {
    let mut out_points = Vec::with_capacity(points.len());
    let mut out_values = Vec::with_capacity(values.len());
    let mut address_groups: Vec<(Vec<F2_128>, Vec<usize>, Vec<F2_128>)> = Vec::new();
    for (point, values) in points.into_iter().zip(values) {
        let Some(mapping) = descriptor.mapping.get(point.table) else {
            // The claim already names a packed-plan table (e.g. the trace
            // claim, which is generated with the remapped index).
            out_points.push(point);
            out_values.push(values);
            continue;
        };
        if mapping.word_pairs {
            out_points.push(point);
            out_values.push(values);
            continue;
        }
        if mapping.packed_table.is_some() && mapping.scalar_table.is_none() && point.table == ram_index
        {
            if let Some(group) = address_groups
                .iter_mut()
                .find(|(group_point, _, _)| *group_point == point.point)
            {
                group.1.extend(point.columns.iter().copied());
                group.2.extend(values.iter().copied());
            } else {
                address_groups.push((point.point.clone(), point.columns.clone(), values.clone()));
            }
            continue;
        }
        if let Some(table) = mapping.scalar_table {
            out_points.push(magnetar_pcs::P3MosaicPoint {
                table,
                point: point.point,
                columns: point.columns,
                next_columns: point.next_columns,
            });
            out_values.push(values);
        }
    }
    let backend = magnetar_pcs::P3BatchColumnPcs::new(
        magnetar_pcs::P3BinaryPcs::with_params(100, 2, 21, 2),
    );
    let switch = magnetar_proof::BatchedRingSwitch::new(backend);
    for (point, columns, values) in address_groups {
        let Some(ring_switch) = ring_switch else {
            return Err(RuntimeError::Proof(
                "packed address claims need the address ring-switch proof".into(),
            ));
        };
        let expected: Vec<F2_128> = columns.iter().map(|index| values[*index]).collect();
        let claims = switch
            .verify_claims(&point, &expected, ring_switch)
            .map_err(|error| RuntimeError::Proof(error.to_string()))?
            .ok_or_else(|| RuntimeError::Proof("packed address ring-switch rejected".into()))?;
        let packed_table = descriptor
            .mapping
            .get(ram_index)
            .and_then(|mapping| mapping.packed_table)
            .ok_or_else(|| RuntimeError::Proof("packed address table missing".into()))?;
        out_points.push(magnetar_pcs::P3MosaicPoint {
            table: packed_table,
            point: claims.ry.clone(),
            columns: (0..claims.packed_values.len()).collect(),
            next_columns: Vec::new(),
        });
        out_values.push(claims.packed_values.clone());
    }
    Ok((out_points, out_values))
}

pub(crate) fn shout_router_link_claims(
    commitment: &P3MosaicCommitment,
    rom_index: usize,
    shift_index: Option<usize>,
    store_index: Option<usize>,
    packed: &crate::packed_shout::PackedShoutProof,
    packed_mosaic: Option<(
        &magnetar_pcs::packed_mosaic::PackedMosaicDescriptor,
        &magnetar_proof::RingSwitchClaimsProof,
    )>,
) -> Result<Vec<(magnetar_pcs::P3MosaicPoint, Vec<F2_128>)>, RuntimeError> {
    let link = &packed.claims.link_evals;
    if link.len() != 12 {
        return Err(RuntimeError::Proof("missing Shout link evals".into()));
    }
    let width = link[..4].to_vec();
    let mut code = F2_128::from(0u64);
    for (bit, value) in link[4..].iter().enumerate() {
        if value.value() == 1 {
            code = code + F2_128::from(1u128 << bit);
        }
    }
    let point = packed.claims.link_point.clone();
    let mut out = Vec::new();
    if commitment.tables.len() > rom_index {
        if let Some((descriptor, ring_switch)) = packed_mosaic {
            // Packed path: the bit columns are ring-switched to the packed
            // table; the scalar columns stay on the scalar table.
            let mapping = descriptor.mapping.get(rom_index).ok_or_else(|| {
                RuntimeError::Proof("packed mosaic descriptor lacks the ROM table".into())
            })?;
            let bit_values: Vec<F2_128> = mapping
                .bit_columns
                .iter()
                .map(|index| packed.claims.column_evals[*index])
                .collect();
            let backend = magnetar_pcs::P3BatchColumnPcs::new(
                magnetar_pcs::P3BinaryPcs::with_params(100, 2, 21, 2),
            );
            let switch = magnetar_proof::BatchedRingSwitch::new(backend);
            let claims = switch
                .verify_claims(&packed.claims.read_address_point, &bit_values, ring_switch)
                .map_err(|error| RuntimeError::Proof(error.to_string()))?
                .ok_or_else(|| {
                    RuntimeError::Proof("packed ROM ring-switch claims rejected".into())
                })?;
            if let Some(table) = mapping.packed_table {
                out.push((
                    magnetar_pcs::P3MosaicPoint {
                        table,
                        point: claims.ry.clone(),
                        columns: (0..claims.packed_values.len()).collect(),
                        next_columns: Vec::new(),
                    },
                    claims.packed_values.clone(),
                ));
            }
            if let Some(table) = mapping.scalar_table {
                let scalar_values: Vec<F2_128> = mapping
                    .scalar_columns
                    .iter()
                    .map(|index| packed.claims.column_evals[*index])
                    .collect();
                out.push((
                    magnetar_pcs::P3MosaicPoint {
                        table,
                        point: packed.claims.read_address_point.clone(),
                        columns: (0..scalar_values.len()).collect(),
                        next_columns: Vec::new(),
                    },
                    scalar_values,
                ));
            }
        } else {
            out.push((
                magnetar_pcs::P3MosaicPoint {
                    table: rom_index,
                    point: packed.claims.read_address_point.clone(),
                    columns: (0..packed.claims.column_evals.len()).collect(),
                    next_columns: Vec::new(),
                },
                packed.claims.column_evals.clone(),
            ));
        }
    }
    if let Some(index) = shift_index {
        let total = commitment.tables[index].num_columns;
        if total >= 10 {
            out.push((
                magnetar_pcs::P3MosaicPoint {
                    table: index,
                    point: point.clone(),
                    columns: vec![total - 8],
                    next_columns: Vec::new(),
                },
                vec![code],
            ));
        }
    }
    if let Some(index) = store_index {
        let total = commitment.tables[index].num_columns;
        if total >= 10 {
            out.push((
                magnetar_pcs::P3MosaicPoint {
                    table: index,
                    point,
                    columns: (total - 7..total - 3).collect(),
                    next_columns: Vec::new(),
                },
                width,
            ));
        }
    }
    Ok(out)
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct CpuStatement {
    pub width: usize,
    pub shape: crate::cpu_shape::CpuShape,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct CoreStatement {
    pub width: usize,
    pub shape: crate::cpu_shape::CpuShape,
}

/// Verify the whole core proof with no trace or statement.
pub fn verify_core_proof(proof: &UnifiedTraceProof) -> Result<(), RuntimeError> {
    verify_core_proof_inner(proof, false)
}

/// Core checks, with the committed-Shout guard relaxed for the
/// statement-carrying verifier.
///
/// The committed-pushforward linear Shout needs the public ROM, which only the
/// statement verifier has; that verifier discharges it in its own stage before
/// reaching the core checks, so it calls this with `allow_committed_shout`.
pub(crate) fn verify_core_proof_inner(
    proof: &UnifiedTraceProof,
    allow_committed_shout: bool,
) -> Result<(), RuntimeError> {
    verify_core_proof_inner_with_access_claims(proof, allow_committed_shout, None)
}

/// Core checks with the access mosaic claims already derived by the access
/// verifier (M6: removes a duplicate twist-claim derivation).
pub(crate) fn verify_core_proof_inner_with_access_claims(
    proof: &UnifiedTraceProof,
    allow_committed_shout: bool,
    access_claims: Option<(MosaicClaims, MosaicClaims)>,
) -> Result<(), RuntimeError> {
    if !allow_committed_shout && proof.committed_logup_shout.is_some() {
        return Err(RuntimeError::Proof(
            "committed Shout proof requires the statement verifier".into(),
        ));
    }
    let statement = CoreStatement {
        width: proof.width,
        shape: proof.shape.clone(),
    };
    verify_core_statement_with_access_claims(proof, &statement, access_claims)
}

/// Verify CPU, gated, and access claims without a trace.
pub fn verify_core_statement(
    proof: &UnifiedTraceProof,
    statement: &CoreStatement,
) -> Result<(), RuntimeError> {
    verify_core_statement_with_access_claims(proof, statement, None)
}

/// Core checks with the access mosaic claims already derived by the access
/// verifier (M6: removes a duplicate twist-claim derivation; `None` falls back
/// to deriving them from the proof).
pub(crate) fn verify_core_statement_with_access_claims(
    proof: &UnifiedTraceProof,
    statement: &CoreStatement,
    access_claims: Option<(MosaicClaims, MosaicClaims)>,
) -> Result<(), RuntimeError> {
    let stage = crate::verify_profile::Stage::new("core cpu claims");
    let cpu = CpuStatement {
        width: statement.width,
        shape: statement.shape.clone(),
    };
    let (ry, cpu_value, gated_ry) = cpu_statement_claims(proof, &cpu)?;
    stage.finish();
    let stage = crate::verify_profile::Stage::new("core access claims");
    let (ram_claims, register_claims) = match access_claims {
        Some(claims) => claims,
        None => crate::access_statement::access_claims_from_proof(proof)?,
    };
    stage.finish();
    let stage = crate::verify_profile::Stage::new("core aux claims");
    let (mut points, mut values) = ram_claims;
    points.extend(register_claims.0);
    values.extend(register_claims.1);
    if let (Some(cpu_ry), Some(cpu_value)) = (ry, cpu_value) {
        points.push(magnetar_pcs::P3MosaicPoint {
            table: 0,
            point: cpu_ry,
            columns: vec![0],
            next_columns: Vec::new(),
        });
        values.push(vec![cpu_value]);
    }
    if let (Some(gated), Some(gated_point)) = (&proof.gated, gated_ry) {
        if let Some(index) = gated.component_index {
            let component_values = gated
                .component_claims
                .iter()
                .filter_map(|value| *value)
                .collect::<Vec<_>>();
            if let Some((_, bits)) = gated.component_columns.first() {
                let mut pairs = gated
                    .component_columns
                    .iter()
                    .copied()
                    .zip(component_values)
                    .collect::<Vec<_>>();
                pairs.sort_by_key(|(column, _)| column.0);
                points.push(magnetar_pcs::P3MosaicPoint {
                    table: index,
                    point: gated_point[..*bits].to_vec(),
                    columns: pairs.iter().map(|(column, _)| column.0).collect(),
                    next_columns: Vec::new(),
                });
                values.push(pairs.into_iter().map(|(_, value)| value).collect());
            }
        }
        if let Some(index) = gated.shift_index {
            let shift_values = gated
                .shift_claims
                .iter()
                .filter_map(|value| *value)
                .collect::<Vec<_>>();
            if let Some((_, bits)) = gated.shift_columns.first() {
                let mut pairs = gated
                    .shift_columns
                    .iter()
                    .copied()
                    .zip(shift_values)
                    .collect::<Vec<_>>();
                pairs.sort_by_key(|(column, _)| column.0);
                points.push(magnetar_pcs::P3MosaicPoint {
                    table: index,
                    point: gated_point[..*bits].to_vec(),
                    columns: pairs.iter().map(|(column, _)| column.0).collect(),
                    next_columns: Vec::new(),
                });
                values.push(pairs.into_iter().map(|(_, value)| value).collect());
            }
        }
        if let Some(index) = gated.active_index {
            if let Some(value) = gated.active_claims.iter().filter_map(|value| *value).next() {
                points.push(magnetar_pcs::P3MosaicPoint {
                    table: index,
                    point: gated_point[..gated.cycles.trailing_zeros() as usize].to_vec(),
                    columns: vec![0],
                    next_columns: Vec::new(),
                });
                values.push(vec![value]);
            }
        }
    }
    if let (Some(shout), Some(index)) = (&proof.shout, proof.shout_index) {
        let (aux_points, aux_values) = crate::binary_shout::verify_binary_shout_from_proof(
            shout,
            &proof.commitment,
            index,
            b"",
        )
        .map_err(|error| RuntimeError::Proof(error.to_string()))?
        .ok_or_else(|| RuntimeError::Proof("Shout claims rejected".into()))?;
        points.extend(aux_points);
        values.extend(aux_values);
    }
    for (router, index) in [
        (&proof.shift_router, proof.shift_router_index),
        (&proof.store_router, proof.store_router_index),
    ] {
        if let (Some(router), Some(index)) = (router, index) {
            let (aux_points, aux_values) = crate::binary_router::verify_binary_router_from_proof(
                router,
                &proof.commitment,
                index,
                b"",
            )
            .map_err(|error| RuntimeError::Proof(error.to_string()))?
            .ok_or_else(|| RuntimeError::Proof("Router claims rejected".into()))?;
            points.extend(aux_points);
            values.extend(aux_values);
        }
    }
    for (point, value) in &proof.trace_claims {
        points.push(point.clone());
        values.push(value.clone());
    }
    // M4b: the bit-sliced trace claim is one ring-switch batch over the packed
    // bit-plane table; check it and then reuse the mosaic opening for the
    // ring-switch's packed values.
    if let Some(slice) = &proof.trace_slice {
        let started = std::time::Instant::now();
        let backend = magnetar_pcs::P3BatchColumnPcs::new(
            magnetar_pcs::P3BinaryPcs::with_params(100, 2, 21, 2),
        );
        let switch = magnetar_proof::BatchedRingSwitch::new(backend);
        if slice.openings.len() != 1 || slice.points.len() != 1 || slice.plane_claims.len() != 1 {
            return Err(RuntimeError::Proof("M4b slice proof shape mismatch".into()));
        }
        let claims = switch
            .verify_claims(&slice.points[0], &slice.plane_claims[0], &slice.openings[0])
            .map_err(|error| RuntimeError::Proof(error.to_string()))?
            .ok_or_else(|| RuntimeError::Proof("M4b trace ring-switch rejected".into()))?;
        points.push(magnetar_pcs::P3MosaicPoint {
            table: slice.packed_table,
            point: claims.ry.clone(),
            columns: (0..claims.packed_values.len()).collect(),
            next_columns: Vec::new(),
        });
        values.push(claims.packed_values.clone());
        if std::env::var_os("MAGNETAR_PROFILE_VERIFY").is_some() {
            eprintln!("verify profile m4b trace ring switch: wall={:?}", started.elapsed());
        }
    }
    if let Some(packed) = &proof.packed_shout {
        crate::packed_shout::verify_packed_shout(packed)?;
        let links = crate::shout_router_link_claims(
            &proof.commitment,
            proof.rom_index,
            proof.shift_router_index,
            proof.store_router_index,
            packed,
            proof
                .packed_mosaic
                .as_ref()
                .zip(proof.rom_ring_switch.as_ref()),
        )?;
        for (point, link_values) in links {
            points.push(point);
            values.push(link_values);
        }
    }
    if let Some(logup) = &proof.logup_shout {
        let links = crate::logup_shout_router_link_claims(proof, logup)?;
        for (point, link_values) in links {
            points.push(point);
            values.push(link_values);
        }
    }
    if let Some(logup) = &proof.trace_logup_shout {
        let link = &logup.link_claims;
        if link.len() != 12 {
            return Err(RuntimeError::Proof(
                "trace logup Shout link claims".into(),
            ));
        }
        let point = logup.link_point.clone();
        let width = link[..4].to_vec();
        let mut code = F2_128::from(0u64);
        for (bit, value) in link[4..].iter().enumerate() {
            if value.value() == 1 {
                code = code + F2_128::from(1u128 << bit);
            }
        }
        if let Some(index) = proof.shift_router_index {
            let total = proof.commitment.tables[index].num_columns;
            if total >= 10 {
                points.push(magnetar_pcs::P3MosaicPoint {
                    table: index,
                    point: point.clone(),
                    columns: vec![total - 8],
                    next_columns: Vec::new(),
                });
                values.push(vec![code]);
            }
        }
        if let Some(index) = proof.store_router_index {
            let total = proof.commitment.tables[index].num_columns;
            if total >= 10 {
                points.push(magnetar_pcs::P3MosaicPoint {
                    table: index,
                    point,
                    columns: (total - 7..total - 3).collect(),
                    next_columns: Vec::new(),
                });
                values.push(width);
            }
        }
    }
    if let Some(descriptor) = &proof.packed_mosaic {
        let (remapped_points, remapped_values) = remap_packed_claims_verifier(
            descriptor,
            proof.address_ring_switch.as_ref(),
            proof.ram_index,
            points,
            values,
        )?;
        points = remapped_points;
        values = remapped_values;
    }
    stage.finish();
    let stage = crate::verify_profile::Stage::new("core claim sort/merge");
    let mut pairs = points.into_iter().zip(values).collect::<Vec<_>>();
    pairs.sort_by_key(|(point, _)| crate::point_sort_key(point));
    let selected = proof
        .table_batches
        .iter()
        .map(|batch| batch.table)
        .collect::<std::collections::HashSet<_>>();
    let mut pairs = crate::merge_point_claims(pairs, &selected);
    pairs.sort_by_key(|(point, _)| crate::point_sort_key(point));
    let original = pairs.clone();
    let (points, values): (Vec<_>, Vec<_>) = if proof.table_batches.is_empty() {
        pairs.into_iter().unzip()
    } else {
        let mut filtered = pairs
            .into_iter()
            .filter(|(point, _)| !selected.contains(&point.table))
            .collect::<Vec<_>>();
        for batch in &proof.table_batches {
            filtered.push((
                magnetar_pcs::P3MosaicPoint {
                    table: batch.table,
                    point: batch.row_point.clone(),
                    columns: (0..batch.values.len()).collect(),
                    next_columns: Vec::new(),
                },
                batch.values.clone(),
            ));
        }
        filtered.sort_by_key(|(point, _)| crate::point_sort_key(point));
        filtered.into_iter().unzip()
    };
    stage.finish();
    let stage = crate::verify_profile::Stage::new("core mosaic opening");
    if let Some(opening) = &proof.opening {
        // The opening must be for the commitment the access claims are bound
        // to, otherwise it commits to unrelated data.
        let same_commitment = bincode::serialize(&opening.commitment)
            .map_err(|error| RuntimeError::Proof(error.to_string()))?
            == bincode::serialize(&proof.commitment)
                .map_err(|error| RuntimeError::Proof(error.to_string()))?;
        if !same_commitment {
            return Err(RuntimeError::Proof(
                "core opening commitment mismatch".into(),
            ));
        }
        let pcs = crate::protocol::core_opening_pcs();
        if !pcs
            .verify_mosaic(opening, &points, &values)
            .map_err(|error| RuntimeError::Proof(error.to_string()))?
        {
            return Err(RuntimeError::Proof("core opening rejected".into()));
        }
    }
    stage.finish();
    let stage = crate::verify_profile::Stage::new("core table batches");
    crate::verify_table_batch_claims(proof, &original)?;
    stage.finish();
    Ok(())
}

/// Verify only the CPU lockstep claims, without a trace.
pub fn verify_cpu_statement(
    proof: &UnifiedTraceProof,
    statement: &CpuStatement,
) -> Result<(), RuntimeError> {
    cpu_statement_claims(proof, statement).map(|_| ())
}

#[allow(clippy::type_complexity)]
pub(crate) fn cpu_statement_claims(
    proof: &UnifiedTraceProof,
    statement: &CpuStatement,
) -> Result<(Option<Vec<F2_128>>, Option<F2_128>, Option<Vec<F2_128>>), RuntimeError> {
    if proof.shape != statement.shape {
        return Err(RuntimeError::Proof("CPU statement shape mismatch".into()));
    }
    let pcs = magnetar_pcs::P3SharedPcs::new(100, Vec::new(), Vec::new(), Vec::new());
    let (ry, value) = if let Some(cpu) = &proof.cpu {
        let (system, witness_len) = statement.shape.system_without_trace(statement.width)?;
        let (system_a, system_b) = split_cpu_relations(&system);
        let layout = cpu_segment_layout(witness_len)?;
        let (ry, _segments, value) =
            magnetar_proof::verify_lockstep_claims(&system_a, &system_b, &layout, cpu, &pcs)
                .map_err(|error| RuntimeError::Proof(error.to_string()))?;
        (Some(ry), Some(value))
    } else {
        (None, None)
    };
    let gated_ry =
        if let Some(gated) = &proof.gated {
            let (a0, a1, gated_layout, mapping) = if gated.group > 1 {
                let (a0, a1, layout, mapping, _) =
                    crate::simd_dual::reservation_grouped_virtual_view(
                        statement.width,
                        gated.cycles,
                        gated.group,
                    )?;
                (a0, a1, layout, mapping)
            } else {
                let (a0, a1, _) =
                    crate::simd_dual::reservation_claim_matrices(statement.width, gated.cycles)?;
                let base_cols = a0[0].cols() / gated.cycles;
                let (layout, mapping, _) = crate::simd_dual::reservation_virtual_view(
                    statement.width,
                    gated.cycles,
                    base_cols,
                )?;
                (a0, a1, layout, mapping)
            };
            let wrap = |matrix| crate::simd_dual::ScatterMatrix {
                inner: matrix,
                mapping: mapping.clone(),
                cols: gated_layout.total_bits,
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
            let backend = magnetar_proof::RingSwitchPackedBitPcs::new(
                magnetar_pcs::P3SharedPcs::new(100, Vec::new(), Vec::new(), Vec::new()),
            );
            let gated_point = magnetar_proof::verify_lockstep_bits_with_replacements_point(
                &va0[0],
                &va0[1],
                &va0[2],
                &va1[0],
                &va1[1],
                &va1[2],
                &gated_layout,
                &gated.proof,
                &backend,
                &gated.component_claims,
            )
            .map_err(|error| RuntimeError::Proof(error.to_string()))?;
            let groups = magnetar_proof::virtual_spartan::route_segment_claims_by_owner(
                &gated_layout,
                &gated.proof.segments,
            )
            .map_err(|error| RuntimeError::Proof(error.to_string()))?;
            magnetar_proof::virtual_spartan::VirtualClaimRouter::new(&gated_layout)
                .verify(&groups)
                .map_err(|error| RuntimeError::Proof(error.to_string()))?;
            Some(gated_point)
        } else {
            None
        };
    Ok((ry, value, gated_ry))
}

/// The `trace_claim_root` the trace-path verifier expects for `proof`, given
/// the trace's row Merkle root. Benchmark harnesses that deliberately drop the
/// claim proof (`NO_CLAIM`) must publish this composed root, not the bare row
/// root, whenever the proof also carries the committed Shout tables.
pub fn composed_trace_claim_root(proof: &UnifiedTraceProof, rows_root: [u8; 32]) -> [u8; 32] {
    composed_statement_root(proof, &rows_root)
}

/// Compose the statement root the verifier expects: the M2/M3 claim binding,
/// plus the M4 v3 committed Shout tables when the proof carries them.
fn composed_statement_root(proof: &UnifiedTraceProof, claim_binding_v1: &[u8; 32]) -> [u8; 32] {
    let base = match &proof.committed_logup_shout {
        Some(committed) => {
            crate::logup_shout::statement_root_from_commitments(claim_binding_v1, committed)
        }
        None => *claim_binding_v1,
    };
    if crate::m4a_binding::dedup_enabled() {
        let bits = crate::m4a_binding::bits_root_from_proof(proof)
            .unwrap_or(crate::m4a_binding::MISSING_BITS);
        return crate::m4a_binding::bind_root(&base, &bits);
    }
    base
}

pub fn verify_unified_trace(
    trace: &Trace,
    proof: &UnifiedTraceProof,
    width: usize,
) -> Result<(), RuntimeError> {
    if crate::trace_free::trace_free_enabled() {
        return Err(RuntimeError::Proof(
            "trace-free mode: verify with verify_native_unified(statement, proof)".into(),
        ));
    }
    let v4 = crate::claim_table::claims_v4_enabled();
    let table_only = proof
        .claim_proof
        .as_ref()
        .is_some_and(|claims| claims.is_v4_table_only());
    if v4 && !table_only {
        return Err(RuntimeError::Proof(
            "M5 v4 mode: proof carries row claims (pre-M5 proof?)".into(),
        ));
    }
    if !v4 && table_only {
        return Err(RuntimeError::Proof(
            "pre-M5 verifier mode: proof carries the M5 v4 table-only claim encoding".into(),
        ));
    }
    let rows_root = crate::trace_claims::TraceClaimTree::build(trace).root();
    // Native proofs bind the committed claim table in the composed root;
    // legacy proofs carry the row root directly.
    let claim_binding_v1 =
        match proof.claim_proof.as_ref().and_then(|claims| claims.table.as_ref()) {
            Some(table) => crate::claim_table::claim_binding_root_from_parts(rows_root, &table.root),
            None => rows_root,
        };
    let expected_root = composed_statement_root(proof, &claim_binding_v1);
    if proof.trace_claim_root != expected_root {
        return Err(RuntimeError::Proof("trace claim root mismatch".into()));
    }
    if let Some(claims) = &proof.claim_proof {
        if claims.root != rows_root {
            return Err(RuntimeError::Proof("claim proof mismatch".into()));
        }
        let Some(rows) = claims.verify() else {
            return Err(RuntimeError::Proof("claim proof opening mismatch".into()));
        };
        if !crate::trace_claims::verify_claims_against_trace(trace, &rows) {
            return Err(RuntimeError::Proof(
                "claim proof does not match the trace".into(),
            ));
        }
    }
    // A split bundle carries its position binding; authenticate it here too.
    // The trace-bound segment check already implies the binding's statement
    // (`verify_split_segments_against_trace`), but without this check the
    // binding's own logup/PCS data would be dead weight that no verifier ever
    // touches. The check is statement-only (no witness) and costs ~11 ms at
    // 2^16, i.e. under 0.1% of the trace-path verification.
    if let Some(binding) = &proof.split_binding {
        crate::position_binding::verify_position_binding(binding, trace.len())?;
    }
    // A claimed-segment split carries its claim data next to the segments: the
    // trace path authenticates the claimed segments and the statement root here.
    if let Some(split) = proof
        .selected_cpu
        .as_ref()
        .and_then(|selected| selected.split.as_ref())
    {
        if let Some(data) = split.claim.as_deref() {
            crate::simd_dual::verify_claimed_split_segments(
                split.mask,
                width,
                &split.chain,
                &split.classes,
                &split.shapes,
                data,
            )?;
            let host = crate::simd_dual::split_claim_statement(trace, width)?;
            let recomposed = crate::simd_dual::split_claim_binding_statement(data);
            if host.root != recomposed.root {
                return Err(RuntimeError::Proof(
                    "split claim statement mismatch".into(),
                ));
            }
        }
    }
    crate::protocol::Orchestrator::default().verify(trace, proof, width)
}

/// Verify the proof-carried CPU claim layer without the trace.
pub fn verify_unified_claim_proof(
    proof: &UnifiedTraceProof,
) -> Result<Vec<crate::trace_claims::TraceClaim>, RuntimeError> {
    let claims = proof
        .claim_proof
        .as_ref()
        .ok_or_else(|| RuntimeError::Proof("missing claim proof".into()))?;
    let claim_binding_v1 = match &claims.table {
        Some(table) => crate::claim_table::claim_binding_root_from_parts(claims.root, &table.root),
        None => claims.root,
    };
    let expected_root = composed_statement_root(proof, &claim_binding_v1);
    if proof.trace_claim_root != expected_root {
        return Err(RuntimeError::Proof("claim proof root mismatch".into()));
    }
    claims
        .verify()
        .ok_or_else(|| RuntimeError::Proof("claim proof opening mismatch".into()))
}

/// Verify the compact claim proof against the statement, reconstructing
/// register-read columns from the initial machine state.
pub fn verify_unified_claim_proof_with_statement(
    statement: &Statement,
    proof: &UnifiedTraceProof,
) -> Result<Vec<crate::trace_claims::TraceClaim>, RuntimeError> {
    let claims = proof
        .claim_proof
        .as_ref()
        .ok_or_else(|| RuntimeError::Proof("missing claim proof".into()))?;
    if proof.trace_claim_root != statement.trace_claim_root {
        return Err(RuntimeError::Proof(
            "claim root does not match the public statement".into(),
        ));
    }
    let claim_binding_v1 = match &claims.table {
        Some(table) => crate::claim_table::claim_binding_root_from_parts(claims.root, &table.root),
        None => claims.root,
    };
    let expected_root = composed_statement_root(proof, &claim_binding_v1);
    if proof.trace_claim_root != expected_root {
        return Err(RuntimeError::Proof(
            "claim proof root mismatch".into(),
        ));
    }
    claims
        .verify_reg(&statement.initial_state)
        .ok_or_else(|| RuntimeError::Proof("claim proof opening mismatch".into()))
}

/// Proof-only claim-layer verifier: authenticate row claims and, when a
/// dynamic selected CPU proof is present, bind it to the same claim proof and
/// check the PC statement.
pub fn verify_native_claim_layer(
    statement: &Statement,
    proof: &UnifiedTraceProof,
) -> Result<Vec<crate::trace_claims::CpuOutputClaim>, RuntimeError> {
    if proof.trace_claim_root != statement.trace_claim_root {
        return Err(RuntimeError::Proof(
            "claim root does not match the public statement".into(),
        ));
    }
    if proof.trace_commitment != statement.trace_commitment {
        return Err(RuntimeError::Proof(
            "trace commitment does not match the public statement".into(),
        ));
    }
    let claims = verify_unified_claim_proof_with_statement(statement, proof)?;
    let access = crate::access_statement::AccessStatement::from_claims(
        statement.config.clone(),
        statement.initial_ram.clone(),
        statement.initial_state.clone(),
        &claims,
    );
    if access.digest() != statement.access_statement_digest {
        return Err(RuntimeError::Proof(
            "claim access statement mismatch".into(),
        ));
    }
    if let Some(selected) = &proof.selected_cpu {
        crate::simd_dual::verify_selected_claim_consistency(selected, &claims)?;
        if selected.op == crate::simd_dual::SelectedOp::Dynamic {
            let synthetic = crate::trace_claims::claims_to_trace(statement, &claims)?;
            let backend = crate::protocol::selected_backend();
            crate::simd_dual::verify_dynamic_cpu_claims(&synthetic, selected, &backend)?;
        } else {
            crate::simd_dual::verify_selected_cpu_claims(
                selected,
                &crate::protocol::selected_backend(),
            )?;
        }
    }
    Ok(crate::trace_claims::cpu_output_claims(&claims))
}

/// Proof-only unified verifier for the native dynamic path: rebuild the trace
/// from authenticated claims and run the normal unified verifier against it.
pub fn verify_native_unified(
    statement: &Statement,
    proof: &UnifiedTraceProof,
    width: usize,
) -> Result<(), RuntimeError> {
    if proof.width != width {
        return Err(RuntimeError::Proof(
            "proof width does not match the requested width".into(),
        ));
    }
    // `MAGNETAR_BASE_COLS_SPLIT=1`: verify the per-class split's position binding
    // against the statement's trace length. The binding's table side comes from
    // its own PCS opening, so no witness is needed here.
    if std::env::var_os("MAGNETAR_BASE_COLS_SPLIT").is_some() {
        let binding = proof.split_binding.as_ref().ok_or_else(|| {
            RuntimeError::Proof("split mode: proof carries no position binding".into())
        })?;
        crate::position_binding::verify_position_binding(
            binding,
            statement.trace_len as usize,
        )?;
    } else if proof.split_binding.is_some() {
        return Err(RuntimeError::Proof(
            "split binding present but the split mode is off".into(),
        ));
    }
    // M5 v4: the claim table commitment replaces the row Merkle root/blob.
    // Mixing the two encodings is rejected explicitly so an old proof is never
    // silently interpreted under the new statement root (and vice versa).
    let v4 = crate::claim_table::claims_v4_enabled();
    let claim_payload = proof.claim_proof.as_ref();
    let table_only = claim_payload.is_some_and(|claims| claims.is_v4_table_only());
    // Split mode carries the per-block claim binding next to the selected
    // segments; the v4 verifier's split branch consumes it.
    let split_claim = proof
        .selected_cpu
        .as_ref()
        .and_then(|selected| selected.split.as_ref())
        .is_some_and(|split| split.claim.is_some());
    if v4 && !table_only && !split_claim {
        return Err(RuntimeError::Proof(
            "M5 v4 mode: proof carries row claims (pre-M5 proof?)".into(),
        ));
    }
    if !v4 && table_only {
        return Err(RuntimeError::Proof(
            "pre-M5 verifier mode: proof carries the M5 v4 table-only claim encoding".into(),
        ));
    }
    if v4 {
        // M5c: complete statement-only v4 verification (claim table relation,
        // selected lockstep, committed Shout, witness-free access, core checks,
        // O(1) endpoints). All row-derived work is gone.
        return crate::v4_verify::verify_native_unified_v4(statement, proof, width);
    }
    // M4b: the classic Shout proofs and the committed linear Shout are mutually
    // exclusive; accepting both would either double-count or skip one of them.
    let classic_shout_fields = proof.shout.is_some()
        || proof.packed_shout.is_some()
        || proof.logup_shout.is_some()
        || proof.trace_logup_shout.is_some();
    if proof.committed_logup_shout.is_some() && classic_shout_fields {
        return Err(RuntimeError::Proof(
            "committed and classic Shout proofs coexist".into(),
        ));
    }
    if proof.opening.is_none() && proof.e5_opening.is_none() && proof.field_opening.is_none() {
        return Err(RuntimeError::Proof(
            "native proof carries no mosaic opening".into(),
        ));
    }
    if proof.trace_claim_root != statement.trace_claim_root {
        return Err(RuntimeError::Proof(
            "claim root does not match the public statement".into(),
        ));
    }
    if proof.trace_commitment != statement.trace_commitment {
        return Err(RuntimeError::Proof(
            "trace commitment does not match the public statement".into(),
        ));
    }
    if proof.virtual_claim_root != [0u8; 32] {
        let selected = proof
            .selected_cpu
            .as_ref()
            .ok_or_else(|| RuntimeError::Proof("virtual claim root without selected CPU proof".into()))?;
        let set = crate::virtual_claims::VirtualClaimSet::from_selected(selected)
            .map_err(|error| RuntimeError::Proof(error.to_string()))?;
        if set.root != proof.virtual_claim_root {
            return Err(RuntimeError::Proof(
                "virtual claim root does not match selected CPU proof".into(),
            ));
        }
    }
    let profile = std::env::var_os("MAGNETAR_PROFILE_VERIFY").is_some();
    let decode_started = std::time::Instant::now();
    let claim_proof = proof
        .claim_proof
        .as_ref()
        .ok_or_else(|| RuntimeError::Proof("missing claim proof".into()))?;
    let claim_table = claim_proof.table.as_ref();
    let claim_binding_v1 = match claim_table {
        Some(table) => {
            crate::claim_table::claim_binding_root_from_parts(claim_proof.root, &table.root)
        }
        None => claim_proof.root,
    };
    let expected_root = composed_statement_root(proof, &claim_binding_v1);
    if expected_root != statement.trace_claim_root || proof.trace_claim_root != expected_root {
        return Err(RuntimeError::Proof("claim proof root mismatch".into()));
    }
    // M4a: verify the committed Shout proof when present; when the committed
    // path is enabled but the proof predates it, reject explicitly.
    if let Some(committed) = claim_proof.committed_shout.as_ref() {
        let table = claim_table
            .ok_or_else(|| RuntimeError::Proof("missing claim table".into()))?;
        let v1_root = crate::claim_table::claim_binding_root_from_parts(
            claim_proof.root,
            &table.root,
        );
        let selected = proof
            .selected_cpu
            .as_ref()
            .ok_or_else(|| RuntimeError::Proof("committed Shout without selected CPU proof".into()))?;
        crate::claim_shout::verify_committed_shout(
            committed,
            statement,
            table,
            &v1_root,
            selected,
            width,
        )?;
    } else if crate::claim_shout::committed_shout_enabled()
        && !crate::claim_shout::classic_logup_enabled()
    {
        return Err(RuntimeError::Proof(
            crate::claim_shout::CommittedShoutProof::PRE_M4_ERROR.into(),
        ));
    }
    let rows = claim_proof
        .decode_rows(&statement.initial_state)
        .ok_or_else(|| RuntimeError::Proof("claim proof decode failed".into()))?;
    if rows.first().map(|claim| claim.pc) != Some(statement.initial_state.pc) {
        return Err(RuntimeError::Proof(
            "claim proof start pc mismatch".into(),
        ));
    }
    if profile {
        eprintln!("verify_native claims decode: {:?}", decode_started.elapsed());
    }
    let claim_root = claim_proof.root;
    // Wave 1: everything that only needs the decoded rows runs together — the
    // claim leaf/tree check, the committed claim table's relation, the access
    // statement and the claim-derived trace. Wave 2 (selected lockstep + core
    // proof) then only needs wave 1's results.
    std::thread::scope(|scope| {
        let rows_ref = &rows;
        let leaves = scope.spawn(move || -> Result<(), RuntimeError> {
            let started = std::time::Instant::now();
            if !crate::trace_claims::verify_complete_leaves(claim_root, rows_ref) {
                return Err(RuntimeError::Proof(
                    "claim proof opening mismatch".into(),
                ));
            }
            if profile {
                eprintln!("verify_native claim leaves: {:?}", started.elapsed());
            }
            Ok(())
        });
        let prepared = proof
            .selected_cpu
            .as_ref()
            .filter(|selected| selected.op == crate::simd_dual::SelectedOp::Dynamic)
            .map(|selected| {
                scope.spawn(move || -> Result<crate::simd_dual::DynamicClaim, RuntimeError> {
                    let started = std::time::Instant::now();
                    // Interleaved A/B toggle: `MAGNETAR_CLAIM_ROWS=1` keeps the
                    // legacy per-row claim sums so the polylog claim table can
                    // be measured against the same binary. Both paths are
                    // sound; only the cost differs.
                    let use_rows = claim_table.is_none()
                        || std::env::var_os("MAGNETAR_CLAIM_ROWS").is_some();
                    if use_rows {
                        let backend = crate::protocol::selected_backend();
                        let claim = crate::simd_dual::dynamic_claim_for_selected(
                            selected, rows_ref, &backend,
                        )?;
                        if profile {
                            eprintln!(
                                "verify_native claim rows (legacy A/B): {:?}",
                                started.elapsed()
                            );
                        }
                        return Ok(claim);
                    }
                    // Polylog claim check: the target is verified against the
                    // committed claim columns instead of re-summing every row.
                    let claim = crate::claim_table::verify_claim_table_and_claim(
                        claim_table.expect("claim table path requires a table"),
                        selected,
                        width,
                    )?;
                    if profile {
                        eprintln!("verify_native claim table: {:?}", started.elapsed());
                    }
                    Ok(claim)
                })
            });
        let access = scope.spawn(move || -> Result<(), RuntimeError> {
            let started = std::time::Instant::now();
            let access = crate::access_statement::AccessStatement::from_claims(
                statement.config.clone(),
                statement.initial_ram.clone(),
                statement.initial_state.clone(),
                rows_ref,
            );
            if access.digest() != statement.access_statement_digest {
                return Err(RuntimeError::Proof(
                    "claim access statement mismatch".into(),
                ));
            }
            if profile {
                eprintln!("verify_native access: {:?}", started.elapsed());
            }
            Ok(())
        });
        let trace = scope.spawn(move || -> Result<magnetar_spec::Trace, RuntimeError> {
            let started = std::time::Instant::now();
            let synthetic = crate::trace_claims::claims_to_trace(statement, rows_ref)?;
            if profile {
                eprintln!("verify_native claims_to_trace: {:?}", started.elapsed());
            }
            // `claims_to_trace` copies the statement's config, states, ROM and
            // initial RAM, so the comparisons below are tautological for them.
            // The endpoints are what ties the authenticated claims to the
            // statement: the first row starts at the claimed initial PC and the
            // last row lands on the claimed final PC (the chain itself is
            // enforced by the selected lockstep).
            if rows_ref.is_empty()
                || rows_ref[0].pc != statement.initial_state.pc
                || rows_ref[rows_ref.len() - 1].next_pc != statement.final_state.pc
            {
                return Err(RuntimeError::Proof(
                    "claim endpoints do not match the statement".into(),
                ));
            }
            // `claims_to_trace` copies the statement's states, ROM and initial
            // RAM, so comparing those here would be tautological. The endpoints
            // are checked against the authenticated claims above, the ROM
            // through the trace Logup-Shout table and the initial RAM through
            // the access digest; only the row count is left to compare.
            if statement.trace_len != synthetic.rows.len() as u64 {
                return Err(RuntimeError::Proof(
                    "claim-derived trace does not match the statement".into(),
                ));
            }
            Ok(synthetic)
        });
        // The trace Logup-Shout check only needs the claim-derived trace, which
        // is ready first; it then overlaps both wave 1 and wave 2 instead of
        // serialising after them.
        let logup = scope.spawn(move || -> Result<(), RuntimeError> {
            let logup_started = std::time::Instant::now();
            let synthetic = trace
                .join()
                .map_err(|_| RuntimeError::Proof("claim trace panicked".into()))??;
            if let Some(committed) = &proof.committed_logup_shout {
                let committed_started = std::time::Instant::now();
                let claims = proof
                    .claim_proof
                    .as_ref()
                    .ok_or_else(|| RuntimeError::Proof("committed logup Shout without claim proof".into()))?;
                let table = claims
                    .table
                    .as_ref()
                    .ok_or_else(|| RuntimeError::Proof("committed logup Shout without claim table".into()))?;
                let claim_binding_v1 =
                    crate::claim_table::claim_binding_root_from_parts(claims.root, &table.root);
                crate::logup_shout::verify_committed_statement_binding(
                    committed,
                    &claim_binding_v1,
                    &statement.trace_claim_root,
                )?;
                let rom_binding = crate::rom_hash(&statement.rom);
                crate::logup_shout::verify_committed_logup_shout(
                    committed,
                    &statement.rom,
                    &rom_binding,
                    statement.trace_len,
                )?;
                if profile {
                    eprintln!(
                        "verify_native committed logup: {:?}",
                        committed_started.elapsed()
                    );
                }
            } else if crate::logup_shout::linear_shout_enabled()
                && !crate::logup_shout::classic_logup_enabled()
            {
                return Err(RuntimeError::Proof(
                    crate::logup_shout::PRE_M4V3_ERROR.into(),
                ));
            } else if let Some(trace_logup) = &proof.trace_logup_shout {
                let witness_started = std::time::Instant::now();
                let witness = crate::binary_shout::BinaryShoutWitness::from_trace(&synthetic)
                    .map_err(|error| RuntimeError::Proof(error.to_string()))?;
                if profile {
                    eprintln!(
                        "verify_native classic trace logup witness build: {:?}",
                        witness_started.elapsed()
                    );
                }
                crate::logup_shout::verify_trace_logup_shout(
                    trace_logup,
                    &witness,
                    &statement.program_hash,
                )?;
            }
            if profile {
                eprintln!("verify_native logup stage: {:?}", logup_started.elapsed());
            }
            Ok(())
        });
        // Wave 2 starts as soon as the claim sums are ready; the remaining wave-1
        // checks and the Logup-Shout verification run alongside it.
        let claim = match prepared {
            Some(handle) => Some(
                handle
                    .join()
                    .map_err(|_| RuntimeError::Proof("claim sums panicked".into()))??,
            ),
            None => None,
        };
        // Wave 2.
        std::thread::scope(|wave| {
            let selected = proof.selected_cpu.as_ref().map(|selected| {
                let rows_ref = &rows;
                let claim = claim.as_ref();
                wave.spawn(move || -> Result<(), RuntimeError> {
                    crate::simd_dual::verify_selected_claim_consistency(selected, rows_ref)?;
                    let backend = crate::protocol::selected_backend();
                    if selected.op == crate::simd_dual::SelectedOp::Dynamic {
                        // Proof-only: bind the committed witness to the
                        // authenticated claim rows; no trace or witness rebuild.
                        let claim = claim.ok_or_else(|| {
                            RuntimeError::Proof("missing prepared claim".into())
                        })?;
                        crate::simd_dual::verify_dynamic_claim_binding_prepared(
                            selected, claim, &backend,
                        )
                        .map_err(|error| {
                            RuntimeError::Proof(format!("selected verifier: {error}"))
                        })?;
                    } else {
                        crate::simd_dual::verify_selected_cpu_claims(selected, &backend).map_err(
                            |error| RuntimeError::Proof(format!("selected verifier: {error}")),
                        )?;
                    }
                    Ok(())
                })
            });
            // The mosaic opening and the trace Logup-Shout check are
            // independent (both read the proof and the claim-derived trace), so
            // they run as two waves instead of one serial thread.
            let core = wave.spawn(|| -> Result<(), RuntimeError> {
                let core_started = std::time::Instant::now();
                crate::verify_core_proof_inner(proof, true)
                    .map_err(|error| RuntimeError::Proof(format!("core verifier: {error}")))?;
                if profile {
                    eprintln!("verify_native core_proof: {:?}", core_started.elapsed());
                }
                Ok(())
            });
            if let Some(selected) = selected {
                selected
                    .join()
                    .map_err(|_| RuntimeError::Proof("selected verifier panicked".into()))??;
            }
            core.join()
                .map_err(|_| RuntimeError::Proof("core verifier panicked".into()))?
        })?;
        leaves
            .join()
            .map_err(|_| RuntimeError::Proof("claim leaf verifier panicked".into()))??;
        access
            .join()
            .map_err(|_| RuntimeError::Proof("access verifier panicked".into()))??;
        logup
            .join()
            .map_err(|_| RuntimeError::Proof("trace logup verifier panicked".into()))?
    })
}

pub fn verify_unified_trace_statement(
    statement: &Statement,
    trace: &Trace,
    proof: &UnifiedTraceProof,
    width: usize,
) -> Result<(), RuntimeError> {
    if crate::trace_free::trace_free_enabled() {
        return Err(RuntimeError::Proof(
            "trace-free mode: verify with verify_native_unified(statement, proof)".into(),
        ));
    }
    if statement.trace_len != trace.rows.len() as u64
        || statement.initial_state != trace.initial_state
        || statement.initial_ram != trace.initial_ram
        || statement.final_state != trace.final_state
        || statement.trace_commitment != proof.trace_commitment
        || statement.rom != trace.rom
        || statement.program_hash != rom_hash(&statement.rom)
        || statement.output != trace.io_output
        || statement.input != trace.io_input
    {
        return Err(RuntimeError::Proof(
            "public statement does not match the trace".into(),
        ));
    }
    // The statement carries the composed claim binding (row root + committed
    // claim table) when the trace has a claim table, and the legacy row root
    // otherwise. Legacy proofs omit the table and bind only the row root;
    // native proofs bind the composed value.
    let rows_root = crate::trace_claims::TraceClaimTree::build(trace).root();
    let composed_root = if crate::claim_table::claim_table_enabled() {
        crate::claim_table::claim_binding_root(trace).ok()
    } else {
        None
    };
    let mut expected_statement_root = composed_root.unwrap_or(rows_root);
    let table = proof.claim_proof.as_ref().and_then(|claims| claims.table.as_ref());
    let mut expected_proof_root = match table {
        Some(_) => composed_root.ok_or_else(|| {
            RuntimeError::Proof("claim proof carries a claim table the trace cannot build".into())
        })?,
        None => rows_root,
    };
    // M4b: paper proofs default to the committed linear Shout, whose v3 root
    // binds the host-derived Shout tables on top of the claim binding. Wrap both
    // expectations with the proof-carried tables commitment; `verify_unified_trace`
    // below independently binds that commitment to this trace, so the equality
    // with the statement root also pins the tables. (`paper_statement_claim_root`
    // derives the same v3 root from the trace for paper statements.)
    if let Some(committed) = &proof.committed_logup_shout {
        let tables = crate::logup_shout::committed_tables_root(&committed.table_commitment);
        expected_statement_root =
            crate::claim_table::claim_shout_v3_root(&expected_statement_root, &tables);
        expected_proof_root =
            crate::claim_table::claim_shout_v3_root(&expected_proof_root, &tables);
    }
    if crate::m4a_binding::dedup_enabled() {
        let bits = crate::m4a_binding::bits_root_from_trace(trace)
            .unwrap_or(crate::m4a_binding::MISSING_BITS);
        expected_statement_root = crate::m4a_binding::bind_root(&expected_statement_root, &bits);
        expected_proof_root = crate::m4a_binding::bind_root(&expected_proof_root, &bits);
    }
    if statement.trace_claim_root != expected_statement_root
        || proof.trace_claim_root != expected_proof_root
    {
        return Err(RuntimeError::Proof(
            "public statement does not match the trace".into(),
        ));
    }
    verify_unified_trace(trace, proof, width)
}

/// Canonical proof-format encoding for the per-row trace proof.
pub fn encode_trace_proof(proof: &TraceProof) -> Result<Vec<u8>, RuntimeError> {
    bincode::serialize(proof).map_err(|error| RuntimeError::Proof(error.to_string()))
}

pub fn decode_trace_proof(bytes: &[u8]) -> Result<TraceProof, RuntimeError> {
    bincode::deserialize(bytes).map_err(|error| RuntimeError::Proof(error.to_string()))
}

/// Canonical proof-format encoding for a unified trace proof.
pub fn encode_unified_proof(proof: &UnifiedTraceProof) -> Result<Vec<u8>, RuntimeError> {
    bincode::serialize(proof).map_err(|error| RuntimeError::Proof(error.to_string()))
}

/// Serialized size of each unified-proof component.
#[derive(Clone, Copy, Debug, Default)]
pub struct UnifiedProofSizes {
    pub access: usize,
    pub cpu: usize,
    pub gated: usize,
    pub opening: usize,
    pub commitment: usize,
    pub shape: usize,
    pub shout: usize,
    pub packed_shout: usize,
    pub logup_shout: usize,
    pub trace_logup_shout: usize,
    pub committed_logup_shout: usize,
    pub access_final: usize,
    pub shift_router: usize,
    pub store_router: usize,
    pub trace_claims: usize,
    pub table_batches: usize,
    pub claim_proof: usize,
    pub selected_cpu: usize,
    pub e5_opening: usize,
    pub field_opening: usize,
    pub field_pcs_commitment: usize,
    pub field_tables: usize,
    pub amo: usize,
    pub serialized: usize,
}

impl UnifiedProofSizes {
    pub fn total(&self) -> usize {
        self.serialized.max(
            self.access
                + self.cpu
                + self.gated
                + self.opening
                + self.commitment
                + self.shape
                + self.shout
                + self.packed_shout
                + self.logup_shout
                + self.trace_logup_shout
                + self.committed_logup_shout
                + self.shift_router
                + self.store_router
                + self.trace_claims
                + self.table_batches
                + self.claim_proof
                + self.selected_cpu
                + self.e5_opening
                + self.field_opening
                + self.field_pcs_commitment
                + self.field_tables
                + self.amo,
        )
    }
}

pub fn unified_proof_sizes(proof: &UnifiedTraceProof) -> Result<UnifiedProofSizes, RuntimeError> {
    let size = |bytes: Result<Vec<u8>, bincode::Error>| -> Result<usize, RuntimeError> {
        bytes
            .map(|bytes| bytes.len())
            .map_err(|error| RuntimeError::Proof(error.to_string()))
    };
    Ok(UnifiedProofSizes {
        access: size(bincode::serialize(&proof.access))?,
        cpu: size(bincode::serialize(&proof.cpu))?,
        gated: size(bincode::serialize(&proof.gated))?,
        opening: size(bincode::serialize(&proof.opening))?,
        commitment: size(bincode::serialize(&proof.commitment))?,
        shape: size(bincode::serialize(&proof.shape))?,
        shout: size(bincode::serialize(&proof.shout))?,
        packed_shout: size(bincode::serialize(&proof.packed_shout))?,
        logup_shout: size(bincode::serialize(&proof.logup_shout))?,
        trace_logup_shout: size(bincode::serialize(&proof.trace_logup_shout))?,
        committed_logup_shout: size(bincode::serialize(&proof.committed_logup_shout))?,
        access_final: size(bincode::serialize(&proof.access_final))?,
        shift_router: size(bincode::serialize(&proof.shift_router))?,
        store_router: size(bincode::serialize(&proof.store_router))?,
        trace_claims: size(bincode::serialize(&proof.trace_claims))?,
        table_batches: size(bincode::serialize(&proof.table_batches))?,
        claim_proof: size(bincode::serialize(&proof.claim_proof))?,
        selected_cpu: size(bincode::serialize(&proof.selected_cpu))?,
        e5_opening: size(bincode::serialize(&proof.e5_opening))?,
        field_opening: size(bincode::serialize(&proof.field_opening))?,
        field_pcs_commitment: size(bincode::serialize(&proof.field_pcs_commitment))?,
        field_tables: size(bincode::serialize(&proof.field_tables))?,
        amo: size(bincode::serialize(&proof.amo))?,
        serialized: size(bincode::serialize(proof))?,
    })
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ChunkedProofSizes {
    pub access: usize,
    pub cpu: usize,
    pub aux: usize,
    pub chain: usize,
}

impl ChunkedProofSizes {
    pub fn total(&self) -> usize {
        self.access + self.cpu + self.aux + self.chain
    }
}

/// Canonical digest of a serialized chunked proof, for chain/recursion hooks.
pub fn chunked_proof_digest(proof: &ChunkedTraceProof) -> Result<[u8; 32], RuntimeError> {
    let bytes =
        bincode::serialize(proof).map_err(|error| RuntimeError::Proof(error.to_string()))?;
    Ok(magnetar_transcript::sha256(&bytes))
}

pub fn chunked_proof_sizes(proof: &ChunkedTraceProof) -> Result<ChunkedProofSizes, RuntimeError> {
    let size = |bytes: Result<Vec<u8>, bincode::Error>| {
        bytes
            .map(|bytes| bytes.len())
            .map_err(|error| RuntimeError::Proof(error.to_string()))
    };
    Ok(ChunkedProofSizes {
        access: size(bincode::serialize(&proof.access))?
            + size(bincode::serialize(&proof.shared_access))?,
        cpu: size(bincode::serialize(&proof.chunks))? + size(bincode::serialize(&proof.whole_cpu))?,
        aux: size(bincode::serialize(&proof.aux))?,
        chain: size(bincode::serialize(&proof.chain))?,
    })
}

/// Canonical digest of a serialized unified proof, for external chains and
/// recursion-friendly verifiers that want to bind the full proof object.
pub fn unified_proof_digest(proof: &UnifiedTraceProof) -> Result<[u8; 32], RuntimeError> {
    let bytes =
        bincode::serialize(proof).map_err(|error| RuntimeError::Proof(error.to_string()))?;
    Ok(magnetar_transcript::sha256(&bytes))
}

pub fn decode_unified_proof(bytes: &[u8]) -> Result<UnifiedTraceProof, RuntimeError> {
    bincode::deserialize(bytes).map_err(|error| RuntimeError::Proof(error.to_string()))
}

pub fn encode_chunked_proof(proof: &ChunkedTraceProof) -> Result<Vec<u8>, RuntimeError> {
    bincode::serialize(proof).map_err(|error| RuntimeError::Proof(error.to_string()))
}

pub fn decode_chunked_proof(bytes: &[u8]) -> Result<ChunkedTraceProof, RuntimeError> {
    bincode::deserialize(bytes).map_err(|error| RuntimeError::Proof(error.to_string()))
}

#[allow(dead_code)]
fn trace_from_statement(
    statement: &Statement,
    rows: &[magnetar_spec::TraceRow],
    rom: &[u32],
) -> Result<Trace, RuntimeError> {
    if !statement.config.ram_size.is_multiple_of(8) {
        return Err(RuntimeError::Proof(
            "standalone verification requires an 8-byte-aligned RAM size".into(),
        ));
    }
    if statement.initial_ram.len() != statement.config.ram_size {
        return Err(RuntimeError::Proof(
            "statement initial RAM does not match the machine config".into(),
        ));
    }
    let initial_ram = statement.initial_ram.clone();
    let memory_events = rows
        .iter()
        .flat_map(|row| {
            row.mem
                .into_iter()
                .chain(row.extra_mem.iter().copied())
                .map(|access| magnetar_spec::MemoryEvent {
                    cycle: row.cycle,
                    access,
                })
        })
        .collect();
    Ok(Trace {
        config: statement.config.clone(),
        rom: rom.to_vec(),
        initial_state: statement.initial_state.clone(),
        final_state: statement.final_state.clone(),
        rows: rows.to_vec(),
        memory_events,
        initial_ram,
        halted: statement.halted,
        exit_code: statement.exit_code,
        io_output: statement.output.clone(),
        io_input: statement.input.clone(),
    })
}

/// BinaryShout/BinaryRouter claims for a chunked proof, sharing one P3
/// commitment and opening. Chunk CPU proofs keep their own P3 proofs.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct AuxTraceProof {
    pub shout: Option<crate::binary_shout::BinaryShoutProof>,
    pub shift_router: Option<crate::binary_router::BinaryRouterProof>,
    pub store_router: Option<crate::binary_router::BinaryRouterProof>,
    pub opening: P3MosaicOpening,
}

type AuxClaimBatch = (
    AuxClaims,
    Vec<magnetar_pcs::P3MosaicPoint>,
    Vec<Vec<F2_128>>,
);

struct AuxClaims {
    shout: Option<crate::binary_shout::BinaryShoutProof>,
    shift_router: Option<crate::binary_router::BinaryRouterProof>,
    store_router: Option<crate::binary_router::BinaryRouterProof>,
}

struct ChunkedAuxWitnesses {
    shout: Option<crate::binary_shout::BinaryShoutWitness>,
    shift_router: Option<crate::binary_router::BinaryRouterWitness>,
    store_router: Option<crate::binary_router::BinaryRouterWitness>,
}

impl ChunkedAuxWitnesses {
    fn from_trace(trace: &Trace) -> Self {
        Self {
            shout: BinaryShoutWitness::from_trace(trace).ok(),
            shift_router: BinaryRouterWitness::from_trace_mode(trace, RouterMode::Shifts).ok(),
            store_router: BinaryRouterWitness::from_trace_mode(trace, RouterMode::Stores).ok(),
        }
    }

    fn any(&self) -> bool {
        self.shout.is_some() || self.shift_router.is_some() || self.store_router.is_some()
    }

    fn tables(
        &self,
    ) -> (
        Vec<magnetar_pcs::P3MosaicTable>,
        Option<usize>,
        Option<usize>,
        Option<usize>,
    ) {
        let mut tables = Vec::new();
        let mut indices = [None, None, None];
        for (slot, table) in [
            self.shout.as_ref().map(BinaryShoutWitness::table),
            self.shift_router.as_ref().map(BinaryRouterWitness::table),
            self.store_router.as_ref().map(BinaryRouterWitness::table),
        ]
        .into_iter()
        .enumerate()
        {
            if let Some(table) = table {
                indices[slot] = Some(tables.len());
                tables.push(table);
            }
        }
        (tables, indices[0], indices[1], indices[2])
    }
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct ChunkCpuProof {
    pub start: usize,
    pub end: usize,
    pub cpu: Option<CpuSpartanProof>,
    #[serde(default)]
    pub selected_cpu: Option<SelectedCpuProof>,
}

/// Per-chunk CPU proofs linked by register/PC state digests.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct ChunkedTraceProof {
    pub access: TraceAccessProof,
    /// Shared P3 opening for the RAM/register Twist claims, when present.
    pub shared_access: Option<P3MosaicOpening>,
    /// One CPU proof over the whole trace (compact mode).
    pub whole_cpu: Option<CpuSpartanProof>,
    pub trace_commitment: [u8; 32],
    pub aux: Option<AuxTraceProof>,
    pub chunks: Vec<ChunkCpuProof>,
    pub chain: ChainedProof,
    #[serde(default)]
    pub selected_cpu: Option<SelectedCpuProof>,
}

fn chunk_state_digests(
    trace: &Trace,
    boundaries: &[usize],
) -> std::collections::BTreeMap<usize, [u8; 32]> {
    let wanted = boundaries
        .iter()
        .copied()
        .collect::<std::collections::BTreeSet<_>>();
    let mut digests = std::collections::BTreeMap::new();
    let mut regs = trace.initial_state.regs;
    let mut pc = trace.initial_state.pc;
    let mut reservation: Option<u64> = None;
    for index in 0..=trace.rows.len() {
        if wanted.contains(&index) {
            let mut bytes = Vec::with_capacity(8 + 32 * 8 + 9);
            bytes.extend_from_slice(&pc.to_le_bytes());
            for value in regs {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            match reservation {
                Some(addr) => {
                    bytes.push(1);
                    bytes.extend_from_slice(&addr.to_le_bytes());
                }
                None => bytes.push(0),
            }
            digests.insert(index, magnetar_transcript::sha256(&bytes));
        }
        if index == trace.rows.len() {
            break;
        }
        let row = &trace.rows[index];
        if let Some(rd) = row.rd {
            if rd != 0 {
                regs[rd] = row.rd_val;
            }
        }
        pc = row.next_pc;
        reservation = row.reservation_after;
    }
    digests
}

fn chunk_proof_digest(
    trace_commitment: &[u8; 32],
    start: usize,
    end: usize,
    proof: &CpuSpartanProof,
) -> [u8; 32] {
    let mut bytes = Vec::with_capacity(160);
    bytes.extend_from_slice(trace_commitment);
    bytes.extend_from_slice(&(start as u64).to_le_bytes());
    bytes.extend_from_slice(&(end as u64).to_le_bytes());
    bytes.extend_from_slice(
        &bincode::serialize(&proof.commitment)
            .map_err(|error| RuntimeError::Proof(error.to_string()))
            .unwrap_or_default(),
    );
    for value in [proof.v_a, proof.v_b, proof.v_c, proof.vw] {
        bytes.extend_from_slice(&value.value().to_le_bytes());
    }
    bytes.extend_from_slice(&proof.outer.claimed_sum.value().to_le_bytes());
    bytes.extend_from_slice(&proof.inner.claimed_sum.value().to_le_bytes());
    sha256(&bytes)
}

fn selected_chunk_proof_digest(
    trace_commitment: &[u8; 32],
    start: usize,
    end: usize,
    proof: &SelectedCpuProof,
) -> [u8; 32] {
    let mut bytes = Vec::with_capacity(192);
    bytes.extend_from_slice(trace_commitment);
    bytes.extend_from_slice(&(start as u64).to_le_bytes());
    bytes.extend_from_slice(&(end as u64).to_le_bytes());
    bytes.extend_from_slice(&bincode::serialize(&proof.proof.commitment).unwrap_or_default());
    for value in [
        proof.proof.v_a0,
        proof.proof.v_b0,
        proof.proof.v_c0,
        proof.proof.v_a1,
        proof.proof.v_b1,
        proof.proof.v_c1,
    ] {
        bytes.extend_from_slice(&value.value().to_le_bytes());
    }
    bytes.extend_from_slice(&proof.proof.outer.claimed_sum.value().to_le_bytes());
    bytes.extend_from_slice(&proof.proof.inner.claimed_sum.value().to_le_bytes());
    magnetar_transcript::sha256(&bytes)
}

fn prove_chunked_aux_claims(
    witnesses: &ChunkedAuxWitnesses,
    commitment: &magnetar_pcs::P3MosaicCommitment,
    base: usize,
) -> Result<Option<AuxClaimBatch>, RuntimeError> {
    if !witnesses.any() {
        return Ok(None);
    }
    let (_, shout_index, shift_index, store_index) = witnesses.tables();
    let mut points = Vec::new();
    let mut values = Vec::new();
    let shout = if let (Some(witness), Some(index)) = (&witnesses.shout, shout_index) {
        let (claim, claim_points, claim_values) =
            prove_binary_shout_claims(witness, commitment, base + index, b"")
                .map_err(|error| RuntimeError::Proof(error.to_string()))?;
        points.extend(claim_points);
        values.extend(claim_values);
        Some(claim)
    } else {
        None
    };
    let shift_router = if let (Some(witness), Some(index)) = (&witnesses.shift_router, shift_index)
    {
        let (claim, claim_points, claim_values) =
            prove_binary_router_claims(witness, commitment, base + index, b"")
                .map_err(|error| RuntimeError::Proof(error.to_string()))?;
        points.extend(claim_points);
        values.extend(claim_values);
        Some(claim)
    } else {
        None
    };
    let store_router = if let (Some(witness), Some(index)) = (&witnesses.store_router, store_index)
    {
        let (claim, claim_points, claim_values) =
            prove_binary_router_claims(witness, commitment, base + index, b"")
                .map_err(|error| RuntimeError::Proof(error.to_string()))?;
        points.extend(claim_points);
        values.extend(claim_values);
        Some(claim)
    } else {
        None
    };
    Ok(Some((
        AuxClaims {
            shout,
            shift_router,
            store_router,
        },
        points,
        values,
    )))
}

fn verify_chunked_aux_claims(
    witnesses: &ChunkedAuxWitnesses,
    aux: &AuxTraceProof,
    commitment: &magnetar_pcs::P3MosaicCommitment,
    base: usize,
) -> Result<(Vec<magnetar_pcs::P3MosaicPoint>, Vec<Vec<F2_128>>), RuntimeError> {
    match (&witnesses.shout, &aux.shout) {
        (Some(_), None) | (None, Some(_)) => {
            return Err(RuntimeError::Proof(
                "BinaryShout presence does not match the trace".into(),
            ));
        }
        _ => {}
    }
    match (&witnesses.shift_router, &aux.shift_router) {
        (Some(_), None) | (None, Some(_)) => {
            return Err(RuntimeError::Proof(
                "shift BinaryRouter presence does not match the trace".into(),
            ));
        }
        _ => {}
    }
    match (&witnesses.store_router, &aux.store_router) {
        (Some(_), None) | (None, Some(_)) => {
            return Err(RuntimeError::Proof(
                "store BinaryRouter presence does not match the trace".into(),
            ));
        }
        _ => {}
    }
    let (_, shout_index, shift_index, store_index) = witnesses.tables();
    let mut points = Vec::new();
    let mut values = Vec::new();
    if let (Some(witness), Some(claim), Some(index)) = (&witnesses.shout, &aux.shout, shout_index) {
        let Some((claim_points, claim_values)) =
            verify_binary_shout_claims(witness, claim, commitment, base + index, b"")
                .map_err(|error| RuntimeError::Proof(error.to_string()))?
        else {
            return Err(RuntimeError::Proof("BinaryShout proof rejected".into()));
        };
        points.extend(claim_points);
        values.extend(claim_values);
    }
    if let (Some(witness), Some(claim), Some(index)) =
        (&witnesses.shift_router, &aux.shift_router, shift_index)
    {
        let Some((claim_points, claim_values)) =
            verify_binary_router_claims(witness, claim, commitment, base + index, b"")
                .map_err(|error| RuntimeError::Proof(error.to_string()))?
        else {
            return Err(RuntimeError::Proof(
                "shift BinaryRouter proof rejected".into(),
            ));
        };
        points.extend(claim_points);
        values.extend(claim_values);
    }
    if let (Some(witness), Some(claim), Some(index)) =
        (&witnesses.store_router, &aux.store_router, store_index)
    {
        let Some((claim_points, claim_values)) =
            verify_binary_router_claims(witness, claim, commitment, base + index, b"")
                .map_err(|error| RuntimeError::Proof(error.to_string()))?
        else {
            return Err(RuntimeError::Proof(
                "store BinaryRouter proof rejected".into(),
            ));
        };
        points.extend(claim_points);
        values.extend(claim_values);
    }
    Ok((points, values))
}

fn prove_chunked_shared_access(
    trace: &Trace,
) -> Result<(TraceAccessProof, Option<AuxClaims>, P3MosaicOpening), RuntimeError> {
    use crate::binary_twist::batch_tables;
    let witness = BinaryTwistWitness::from_trace(trace)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    witness
        .validate()
        .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    let tables = batch_tables(&witness).map_err(|error| RuntimeError::Proof(error.to_string()))?;
    let register_witness = crate::register_twist::register_twist_witness(trace)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    let register_tables =
        batch_tables(&register_witness).map_err(|error| RuntimeError::Proof(error.to_string()))?;
    let mut mosaic = vec![
        tables.addr.clone(),
        tables.inc.clone(),
        tables.initial.clone(),
        tables.read_value.clone(),
        tables.write_value.clone(),
        register_tables.addr.clone(),
        register_tables.inc.clone(),
        register_tables.initial.clone(),
        register_tables.read_value.clone(),
        register_tables.write_value.clone(),
    ];
    let aux_witnesses = ChunkedAuxWitnesses::from_trace(trace);
    let (aux_tables, _, _, _) = aux_witnesses.tables();
    let aux_base = mosaic.len();
    mosaic.extend(aux_tables);
    let pcs = P3BinaryPcs::with_params(100, 3, 22, 2);
    let commitment = pcs
        .commit_mosaic(&mosaic)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    let (access, ram_claims, register_claims) = prove_trace_access_shared(
        trace,
        &witness,
        &tables,
        &commitment,
        &register_witness,
        &register_tables,
        0,
        5,
        false,
    )?;
    let (points, values) = ram_claims;
    let (register_points, register_values) = register_claims;
    let mut pairs = points
        .into_iter()
        .zip(values)
        .chain(register_points.into_iter().zip(register_values))
        .collect::<Vec<_>>();
    let aux = prove_chunked_aux_claims(&aux_witnesses, &commitment, aux_base)?;
    if let Some((_, aux_points, aux_values)) = &aux {
        pairs.extend(aux_points.iter().cloned().zip(aux_values.iter().cloned()));
    }
    let mut pairs = crate::merge_point_claims(pairs, &std::collections::HashSet::new());
    pairs.sort_by_key(|(point, _)| crate::point_sort_key(point));
    let (points, _values): (Vec<_>, Vec<_>) = pairs.into_iter().unzip();
    let opening = pcs
        .open_mosaic(&mosaic, &points)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    Ok((access, aux.map(|(claims, _, _)| claims), opening))
}

fn verify_chunked_combined_opening(
    trace: &Trace,
    access: &TraceAccessProof,
    aux: Option<&AuxTraceProof>,
    opening: &P3MosaicOpening,
) -> Result<(), RuntimeError> {
    let witness = BinaryTwistWitness::from_trace(trace)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    let register_witness = crate::register_twist::register_twist_witness(trace)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    let (ram_claims, register_claims) = verify_trace_access_shared(
        trace,
        access,
        &witness,
        &opening.commitment,
        &register_witness,
        0,
        5,
    )?;
    let (points, values) = ram_claims;
    let (register_points, register_values) = register_claims;
    let mut pairs = points
        .into_iter()
        .zip(values)
        .chain(register_points.into_iter().zip(register_values))
        .collect::<Vec<_>>();
    let aux_witnesses = ChunkedAuxWitnesses::from_trace(trace);
    if aux_witnesses.any() != aux.is_some() {
        return Err(RuntimeError::Proof(
            "chunked aux proof presence does not match the trace".into(),
        ));
    }
    if let Some(aux) = aux {
        let (aux_points, aux_values) =
            verify_chunked_aux_claims(&aux_witnesses, aux, &opening.commitment, 10)?;
        pairs.extend(aux_points.into_iter().zip(aux_values));
    }
    let mut pairs = crate::merge_point_claims(pairs, &std::collections::HashSet::new());
    pairs.sort_by_key(|(point, _)| crate::point_sort_key(point));
    let (points, values): (Vec<_>, Vec<_>) = pairs.into_iter().unzip();
    let pcs = P3BinaryPcs::with_params(100, 3, 22, 2);
    let verified = pcs
        .verify_mosaic(opening, &points, &values)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    if !verified {
        return Err(RuntimeError::Proof(
            "chunked combined opening rejected".into(),
        ));
    }
    Ok(())
}

fn chunk_cpu_proofs(
    trace: &Trace,
    width: usize,
    ranges: &[(usize, usize)],
    parallel: bool,
) -> Result<Vec<CpuSpartanProof>, RuntimeError> {
    let backend = ConstraintProofBackend;
    if parallel {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Mutex;

        let threads = std::thread::available_parallelism()
            .map(|threads| threads.get())
            .unwrap_or(1)
            .min(ranges.len());
        let next = AtomicUsize::new(0);
        let results = Mutex::new((0..ranges.len()).map(|_| None).collect::<Vec<_>>());
        std::thread::scope(|scope| {
            for _ in 0..threads {
                scope.spawn(|| loop {
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    if index >= ranges.len() {
                        break;
                    }
                    let (start, end) = ranges[index];
                    let result = merged_cpu_system_for_rows(&trace.rows[start..end], width)
                        .and_then(|(system, witness)| backend.prove(&system, &witness));
                    results.lock().expect("chunk result mutex")[index] = Some(result);
                });
            }
        });
        let results = results.into_inner().expect("chunk result mutex");
        results
            .into_iter()
            .map(|result| {
                result.ok_or_else(|| RuntimeError::Proof("missing chunk proof".into()))?
            })
            .collect()
    } else {
        ranges
            .iter()
            .map(|(start, end)| {
                let (system, witness) =
                    merged_cpu_system_for_rows(&trace.rows[*start..*end], width)?;
                backend.prove(&system, &witness)
            })
            .collect()
    }
}

pub fn prove_chunked_trace_streaming(
    trace: &Trace,
    width: usize,
    chunk_size: usize,
) -> Result<ChunkedTraceProof, RuntimeError> {
    prove_chunked_trace_streaming_mode(trace, width, chunk_size, true)
}

pub fn prove_chunked_trace_streaming_sequential(
    trace: &Trace,
    width: usize,
    chunk_size: usize,
) -> Result<ChunkedTraceProof, RuntimeError> {
    prove_chunked_trace_streaming_mode(trace, width, chunk_size, false)
}

fn chunk_trace(trace: &Trace, start: usize, end: usize) -> Trace {
    let mut sub = trace.clone();
    sub.rows = trace.rows[start..end].to_vec();
    if end < trace.rows.len() {
        sub.final_state.pc = trace.rows[end].pc;
    }
    sub
}

fn prove_chunked_trace_streaming_mode(
    trace: &Trace,
    width: usize,
    chunk_size: usize,
    parallel: bool,
) -> Result<ChunkedTraceProof, RuntimeError> {
    check_trace_linkage(trace)?;
    if trace.rows.is_empty() || chunk_size == 0 {
        return Err(RuntimeError::Proof(
            "chunked proofs require rows and a nonzero chunk size".into(),
        ));
    }
    let trace_commitment = trace_digest(trace);
    let mut ranges = Vec::new();
    let mut start = 0;
    while start < trace.rows.len() {
        let end = (start + chunk_size).min(trace.rows.len());
        ranges.push((start, end));
        start = end;
    }
    let (access, cpus) = if parallel {
        std::thread::scope(|scope| {
            let access = scope.spawn(|| prove_chunked_shared_access(trace));
            let cpus = chunk_cpu_proofs(trace, width, &ranges, true)?;
            let access = access
                .join()
                .map_err(|_| RuntimeError::Proof("access prover thread panicked".into()))??;
            Ok::<_, RuntimeError>((access, cpus))
        })?
    } else {
        (
            prove_chunked_shared_access(trace)?,
            chunk_cpu_proofs(trace, width, &ranges, false)?,
        )
    };
    let (access, aux_claims, opening) = access;
    let aux = aux_claims.map(|claims| AuxTraceProof {
        shout: claims.shout,
        shift_router: claims.shift_router,
        store_router: claims.store_router,
        opening: opening.clone(),
    });
    let shared_access = if aux.is_some() { None } else { Some(opening) };
    let mut boundaries = vec![0usize];
    for (_, end) in &ranges {
        boundaries.push(*end);
    }
    let digests = chunk_state_digests(trace, &boundaries);
    let mut chunks = Vec::new();
    let mut chained = Vec::new();
    for ((start, end), cpu) in ranges.into_iter().zip(cpus) {
        let proof_digest = chunk_proof_digest(&trace_commitment, start, end, &cpu);
        chained.push(ChainedChunk::new(
            chained.len(),
            (end - start) as u64,
            digests[&start],
            digests[&end],
            proof_digest,
        ));
        chunks.push(ChunkCpuProof {
            start,
            end,
            cpu: Some(cpu),
            selected_cpu: None,
        });
    }
    let chain = ChainedRecursion.aggregate(&chained)?;
    Ok(ChunkedTraceProof {
        access,
        shared_access,
        whole_cpu: None,
        trace_commitment,
        aux,
        chunks,
        chain,
        selected_cpu: None,
    })
}

/// Streaming-like chunked proof with one dynamic selected CPU proof per chunk.
pub fn prove_chunked_trace_streaming_dynamic(
    trace: &Trace,
    width: usize,
    chunk_size: usize,
) -> Result<ChunkedTraceProof, RuntimeError> {
    check_trace_linkage(trace)?;
    if trace.rows.is_empty() || chunk_size == 0 {
        return Err(RuntimeError::Proof(
            "chunked proofs require rows and a nonzero chunk size".into(),
        ));
    }
    let trace_commitment = trace_digest(trace);
    let mut ranges = Vec::new();
    let mut start = 0;
    while start < trace.rows.len() {
        let end = (start + chunk_size).min(trace.rows.len());
        ranges.push((start, end));
        start = end;
    }
    let (access, selecteds) = std::thread::scope(|scope| {
        let access = scope.spawn(|| prove_chunked_shared_access(trace));
        let handles = ranges
            .iter()
            .map(|(start, end)| {
                let sub = chunk_trace(trace, *start, *end);
                scope.spawn(move || {
                    crate::simd_dual::prove_dynamic_cpu_claims(
                        &sub,
                        width,
                        &crate::protocol::selected_backend(),
                    )
                })
            })
            .collect::<Vec<_>>();
        let access = access
            .join()
            .map_err(|_| RuntimeError::Proof("dynamic access prover thread panicked".into()))??;
        let mut selecteds = Vec::with_capacity(handles.len());
        for handle in handles {
            selecteds.push(handle.join().map_err(|_| {
                RuntimeError::Proof("dynamic chunk CPU prover thread panicked".into())
            })??);
        }
        Ok::<_, RuntimeError>((access, selecteds))
    })?;
    let (access, aux_claims, opening) = access;
    let aux = aux_claims.map(|claims| AuxTraceProof {
        shout: claims.shout,
        shift_router: claims.shift_router,
        store_router: claims.store_router,
        opening: opening.clone(),
    });
    let shared_access = if aux.is_some() { None } else { Some(opening) };
    let mut boundaries = vec![0usize];
    for (_, end) in &ranges {
        boundaries.push(*end);
    }
    let digests = chunk_state_digests(trace, &boundaries);
    let mut chunks = Vec::new();
    let mut chained = Vec::new();
    for ((start, end), selected) in ranges.into_iter().zip(selecteds) {
        let proof_digest = selected_chunk_proof_digest(&trace_commitment, start, end, &selected);
        chained.push(ChainedChunk::new(
            chained.len(),
            (end - start) as u64,
            digests[&start],
            digests[&end],
            proof_digest,
        ));
        chunks.push(ChunkCpuProof {
            start,
            end,
            cpu: None,
            selected_cpu: Some(selected),
        });
    }
    let chain = ChainedRecursion.aggregate(&chained)?;
    Ok(ChunkedTraceProof {
        access,
        shared_access,
        whole_cpu: None,
        trace_commitment,
        aux,
        chunks,
        chain,
        selected_cpu: None,
    })
}

/// Chunked proof using the dynamic selected CPU proof for the whole trace.
pub fn prove_chunked_trace_dynamic(
    trace: &Trace,
    width: usize,
    chunk_size: usize,
) -> Result<ChunkedTraceProof, RuntimeError> {
    check_trace_linkage(trace)?;
    if trace.rows.is_empty() || chunk_size == 0 {
        return Err(RuntimeError::Proof(
            "chunked proofs require rows and a nonzero chunk size".into(),
        ));
    }
    let trace_commitment = trace_digest(trace);
    let (access, selected) = std::thread::scope(|scope| {
        let access = scope.spawn(|| prove_chunked_shared_access(trace));
        let selected = scope.spawn(|| {
            crate::simd_dual::prove_dynamic_cpu_claims(
                trace,
                width,
                &crate::protocol::selected_backend(),
            )
        });
        let access = access
            .join()
            .map_err(|_| RuntimeError::Proof("dynamic access prover thread panicked".into()))??;
        let selected = selected
            .join()
            .map_err(|_| RuntimeError::Proof("dynamic CPU prover thread panicked".into()))??;
        Ok::<_, RuntimeError>((access, selected))
    })?;
    let (access, aux_claims, opening) = access;
    let aux = aux_claims.map(|claims| AuxTraceProof {
        shout: claims.shout,
        shift_router: claims.shift_router,
        store_router: claims.store_router,
        opening: opening.clone(),
    });
    let shared_access = if aux.is_some() { None } else { Some(opening) };
    let mut ranges = Vec::new();
    let mut start = 0;
    while start < trace.rows.len() {
        let end = (start + chunk_size).min(trace.rows.len());
        ranges.push((start, end));
        start = end;
    }
    let mut boundaries = vec![0usize];
    for (_, end) in &ranges {
        boundaries.push(*end);
    }
    let digests = chunk_state_digests(trace, &boundaries);
    let mut chunks = Vec::new();
    let mut chained = Vec::new();
    for (start, end) in ranges {
        let proof_digest = selected_chunk_proof_digest(&trace_commitment, start, end, &selected);
        chained.push(ChainedChunk::new(
            chained.len(),
            (end - start) as u64,
            digests[&start],
            digests[&end],
            proof_digest,
        ));
        chunks.push(ChunkCpuProof {
            start,
            end,
            cpu: None,
            selected_cpu: None,
        });
    }
    let chain = ChainedRecursion.aggregate(&chained)?;
    Ok(ChunkedTraceProof {
        access,
        shared_access,
        whole_cpu: None,
        trace_commitment,
        aux,
        chunks,
        chain,
        selected_cpu: Some(selected),
    })
}

/// Chunked proof with one CPU proof over the whole trace (compact mode).
pub fn prove_chunked_trace(
    trace: &Trace,
    width: usize,
    chunk_size: usize,
) -> Result<ChunkedTraceProof, RuntimeError> {
    prove_chunked_trace_mode(trace, width, chunk_size, true)
}

pub fn prove_chunked_trace_compact_sequential(
    trace: &Trace,
    width: usize,
    chunk_size: usize,
) -> Result<ChunkedTraceProof, RuntimeError> {
    prove_chunked_trace_mode(trace, width, chunk_size, false)
}

fn prove_chunked_trace_mode(
    trace: &Trace,
    width: usize,
    chunk_size: usize,
    parallel: bool,
) -> Result<ChunkedTraceProof, RuntimeError> {
    check_trace_linkage(trace)?;
    if trace.rows.is_empty() || chunk_size == 0 {
        return Err(RuntimeError::Proof(
            "chunked proofs require rows and a nonzero chunk size".into(),
        ));
    }
    if chunk_size >= trace.rows.len() {
        return prove_chunked_trace_streaming(trace, width, chunk_size);
    }
    let trace_commitment = trace_digest(trace);
    let backend = ConstraintProofBackend;
    let (access, whole_cpu) = if parallel {
        std::thread::scope(|scope| {
            let access = scope.spawn(|| prove_chunked_shared_access(trace));
            let cpu = scope.spawn(|| -> Result<CpuSpartanProof, RuntimeError> {
                let (system, witness) = merged_cpu_system_for_rows(&trace.rows, width)?;
                backend.prove(&system, &witness)
            });
            let access = access
                .join()
                .map_err(|_| RuntimeError::Proof("access prover thread panicked".into()))??;
            let cpu = cpu
                .join()
                .map_err(|_| RuntimeError::Proof("whole CPU prover thread panicked".into()))??;
            Ok::<_, RuntimeError>((access, cpu))
        })?
    } else {
        let (system, witness) = merged_cpu_system_for_rows(&trace.rows, width)?;
        (
            prove_chunked_shared_access(trace)?,
            backend.prove(&system, &witness)?,
        )
    };
    let (access, aux_claims, opening) = access;
    let aux = aux_claims.map(|claims| AuxTraceProof {
        shout: claims.shout,
        shift_router: claims.shift_router,
        store_router: claims.store_router,
        opening: opening.clone(),
    });
    let shared_access = if aux.is_some() { None } else { Some(opening) };
    let mut ranges = Vec::new();
    let mut start = 0;
    while start < trace.rows.len() {
        let end = (start + chunk_size).min(trace.rows.len());
        ranges.push((start, end));
        start = end;
    }
    let mut boundaries = vec![0usize];
    for (_, end) in &ranges {
        boundaries.push(*end);
    }
    let digests = chunk_state_digests(trace, &boundaries);
    let mut chunks = Vec::new();
    let mut chained = Vec::new();
    for (start, end) in ranges {
        let proof_digest = chunk_proof_digest(&trace_commitment, start, end, &whole_cpu);
        chained.push(ChainedChunk::new(
            chained.len(),
            (end - start) as u64,
            digests[&start],
            digests[&end],
            proof_digest,
        ));
        chunks.push(ChunkCpuProof {
            start,
            end,
            cpu: None,
            selected_cpu: None,
        });
    }
    let chain = ChainedRecursion.aggregate(&chained)?;
    Ok(ChunkedTraceProof {
        access,
        shared_access,
        whole_cpu: Some(whole_cpu),
        trace_commitment,
        aux,
        chunks,
        chain,
        selected_cpu: None,
    })
}

/// Compatibility alias for the compact default.
pub fn prove_chunked_trace_compact(
    trace: &Trace,
    width: usize,
    chunk_size: usize,
) -> Result<ChunkedTraceProof, RuntimeError> {
    prove_chunked_trace(trace, width, chunk_size)
}

fn verify_chunk_cpu(
    trace: &Trace,
    chunk: &ChunkCpuProof,
    width: usize,
) -> Result<(), RuntimeError> {
    if let Some(selected) = &chunk.selected_cpu {
        let sub = chunk_trace(trace, chunk.start, chunk.end);
        return crate::simd_dual::verify_dynamic_cpu_claims(
            &sub,
            selected,
            &crate::protocol::selected_backend(),
        );
    }
    let cpu = chunk.cpu.as_ref().ok_or_else(|| {
        RuntimeError::Proof(format!("chunk {} is missing its CPU proof", chunk.start))
    })?;
    let (system, witness) = merged_cpu_system_for_rows(&trace.rows[chunk.start..chunk.end], width)?;
    let shape = crate::cpu_shape::CpuShape::from_rows(&trace.rows[chunk.start..chunk.end]);
    let (shape_system, _) = shape.system_without_trace(width)?;
    let values = magnetar_proof::witness_vector(&system, &witness)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    let expected = ConstraintProofBackend::pcs_for(&system)
        .commit(&values)
        .map_err(|error| RuntimeError::Proof(error.to_string()))?;
    if bincode::serialize(&expected).unwrap_or_default()
        != bincode::serialize(&cpu.commitment).unwrap_or_default()
    {
        return Err(RuntimeError::Proof(format!(
            "chunk {} witness does not match the proof commitment",
            chunk.start
        )));
    }
    ConstraintProofBackend.verify(&shape_system, cpu)?;
    Ok(())
}

fn verify_compact_chunks_dynamic(
    trace: &Trace,
    proof: &ChunkedTraceProof,
    width: usize,
    selected: &SelectedCpuProof,
) -> Result<(), RuntimeError> {
    if proof.whole_cpu.is_some() {
        return Err(RuntimeError::Proof(
            "chunked proof has both dynamic and reference CPU proofs".into(),
        ));
    }
    if proof.chunks.len() != proof.chain.chunks.len() || proof.chunks.is_empty() {
        return Err(RuntimeError::Proof("chunked proof shape mismatch".into()));
    }
    if !ChainedRecursion.verify(&proof.chain)? {
        return Err(RuntimeError::Proof("chunk state chain mismatch".into()));
    }
    crate::simd_dual::verify_dynamic_cpu_claims(
        trace,
        selected,
        &crate::protocol::selected_backend(),
    )?;
    let _ = width;
    let mut boundaries = vec![0usize];
    for chunk in &proof.chunks {
        boundaries.push(chunk.end);
    }
    let digests = chunk_state_digests(trace, &boundaries);
    let mut expected_start = 0;
    for (index, (chunk, chained)) in proof.chunks.iter().zip(&proof.chain.chunks).enumerate() {
        if chunk.start != expected_start
            || chunk.end <= chunk.start
            || (chained.trace_len as usize) != chunk.end - chunk.start
            || chained.index != index
            || chained.state_before != digests[&chunk.start]
            || chained.state_after != digests[&chunk.end]
            || chunk.cpu.is_some()
        {
            return Err(RuntimeError::Proof(format!(
                "chunk {index} metadata mismatch"
            )));
        }
        let digest =
            selected_chunk_proof_digest(&proof.trace_commitment, chunk.start, chunk.end, selected);
        if digest != chained.proof_digest {
            return Err(RuntimeError::Proof(format!(
                "chunk {index} proof digest mismatch"
            )));
        }
        expected_start = chunk.end;
    }
    Ok(())
}

fn verify_compact_chunks(
    trace: &Trace,
    proof: &ChunkedTraceProof,
    width: usize,
    whole_cpu: &CpuSpartanProof,
) -> Result<(), RuntimeError> {
    if proof.chunks.len() != proof.chain.chunks.len() || proof.chunks.is_empty() {
        return Err(RuntimeError::Proof("chunked proof shape mismatch".into()));
    }
    if !ChainedRecursion.verify(&proof.chain)? {
        return Err(RuntimeError::Proof("chunk state chain mismatch".into()));
    }
    let mut boundaries = vec![0usize];
    for chunk in &proof.chunks {
        boundaries.push(chunk.end);
    }
    let digests = chunk_state_digests(trace, &boundaries);
    let mut expected_start = 0;
    for (index, (chunk, chained)) in proof.chunks.iter().zip(&proof.chain.chunks).enumerate() {
        if chunk.start != expected_start
            || chunk.end <= chunk.start
            || (chained.trace_len as usize) != chunk.end - chunk.start
            || chained.index != index
            || chained.state_before != digests[&chunk.start]
            || chained.state_after != digests[&chunk.end]
            || chunk.cpu.is_some()
        {
            return Err(RuntimeError::Proof(format!(
                "chunk {index} metadata mismatch"
            )));
        }
        let digest = chunk_proof_digest(&proof.trace_commitment, chunk.start, chunk.end, whole_cpu);
        if digest != chained.proof_digest {
            return Err(RuntimeError::Proof(format!(
                "chunk {index} proof digest mismatch"
            )));
        }
        expected_start = chunk.end;
    }
    let (system, _witness) = merged_cpu_system_for_rows(&trace.rows, width)?;
    let backend = ConstraintProofBackend;
    backend.verify(&system, whole_cpu)?;
    Ok(())
}

pub fn verify_chunked_trace(
    trace: &Trace,
    proof: &ChunkedTraceProof,
    width: usize,
) -> Result<(), RuntimeError> {
    check_trace_linkage(trace)?;
    if proof.trace_commitment != trace_digest(trace) {
        return Err(RuntimeError::Proof(
            "chunked proof does not match the supplied trace".into(),
        ));
    }
    let opening = proof
        .aux
        .as_ref()
        .map(|aux| &aux.opening)
        .or(proof.shared_access.as_ref())
        .ok_or_else(|| RuntimeError::Proof("chunked proof is missing its opening".into()))?;
    verify_chunked_combined_opening(trace, &proof.access, proof.aux.as_ref(), opening)?;
    if let Some(selected) = &proof.selected_cpu {
        return verify_compact_chunks_dynamic(trace, proof, width, selected);
    }
    if let Some(whole_cpu) = &proof.whole_cpu {
        return verify_compact_chunks(trace, proof, width, whole_cpu);
    }
    if proof.chunks.len() != proof.chain.chunks.len() || proof.chunks.is_empty() {
        return Err(RuntimeError::Proof("chunked proof shape mismatch".into()));
    }
    if !ChainedRecursion.verify(&proof.chain)? {
        return Err(RuntimeError::Proof("chunk state chain mismatch".into()));
    }
    let backend = ConstraintProofBackend;
    let mut boundaries = vec![0usize];
    for chunk in &proof.chunks {
        boundaries.push(chunk.end);
    }
    let digests = chunk_state_digests(trace, &boundaries);
    let mut expected_start = 0;
    for (index, (chunk, chained)) in proof
        .chunks
        .iter()
        .zip(proof.chain.chunks.iter())
        .enumerate()
    {
        if chunk.start != expected_start
            || chunk.end <= chunk.start
            || (chained.trace_len as usize) != chunk.end - chunk.start
            || chained.index != index
            || chained.state_before != digests[&chunk.start]
            || chained.state_after != digests[&chunk.end]
        {
            return Err(RuntimeError::Proof(format!(
                "chunk {index} metadata mismatch"
            )));
        }
        let digest = if let Some(selected) = &chunk.selected_cpu {
            selected_chunk_proof_digest(&proof.trace_commitment, chunk.start, chunk.end, selected)
        } else {
            let cpu = chunk.cpu.as_ref().ok_or_else(|| {
                RuntimeError::Proof(format!("chunk {index} is missing its CPU proof"))
            })?;
            chunk_proof_digest(&proof.trace_commitment, chunk.start, chunk.end, cpu)
        };
        if digest != chained.proof_digest {
            return Err(RuntimeError::Proof(format!(
                "chunk {index} proof digest mismatch"
            )));
        }
        expected_start = chunk.end;
    }
    if expected_start != trace.rows.len() {
        return Err(RuntimeError::Proof(
            "chunks do not cover the whole trace".into(),
        ));
    }
    let _ = backend;
    std::thread::scope(|scope| {
        let handles = proof
            .chunks
            .iter()
            .map(|chunk| scope.spawn(move || verify_chunk_cpu(trace, chunk, width)))
            .collect::<Vec<_>>();
        for handle in handles {
            handle
                .join()
                .map_err(|_| RuntimeError::Proof("chunk verifier thread panicked".into()))??;
        }
        Ok::<_, RuntimeError>(())
    })
}

/// Standalone verifier for chunked proofs; rows come from the proof and are

#[derive(Clone, Copy, Debug, Default)]
pub struct UnimplementedBackend;

impl Prover for UnimplementedBackend {
    type Statement = Statement;
    type Witness = Trace;
    type Proof = ();
    type Error = RuntimeError;

    fn prove(&self, _statement: &Statement, _witness: &Trace) -> Result<(), RuntimeError> {
        Err(RuntimeError::ProofBackendUnimplemented)
    }
}

impl Verifier for UnimplementedBackend {
    type Statement = Statement;
    type Proof = ();
    type Error = RuntimeError;

    fn verify(&self, _statement: &Statement, _proof: &()) -> Result<bool, RuntimeError> {
        Err(RuntimeError::ProofBackendUnimplemented)
    }
}

#[derive(Debug, Error)]
pub enum RuntimeError {
    #[error(transparent)]
    Preprocess(#[from] PreprocessError),
    #[error(transparent)]
    Exec(#[from] ExecError),
    #[error(transparent)]
    Cpu(#[from] CpuError),
    #[error(transparent)]
    Memory(#[from] MemoryError),
    #[error(transparent)]
    Layout(#[from] LayoutError),
    #[error(transparent)]
    Recursion(#[from] RecursionError),
    #[error(transparent)]
    Guest(#[from] magnetar_guest::GuestError),
    #[error(transparent)]
    Spartan(#[from] SpartanError),
    #[error("invalid memory table")]
    InvalidMemoryTable,
    #[error("address {0} is outside the memory table")]
    AddressOutOfTable(u64),
    #[error("proof error: {0}")]
    Proof(String),
    #[error("unsupported trace row: {0}")]
    UnsupportedRow(&'static str),
    #[error("proof backend is not implemented")]
    ProofBackendUnimplemented,
}

#[cfg(test)]
mod tests {
    use super::*;
    use magnetar_executor::execute;
    use magnetar_spec::{Instruction, Op};

    fn program() -> ProgramImage {
        ProgramImage::new(
            0x1000,
            vec![
                Instruction {
                    op: Op::Addi,
                    rd: 1,
                    rs1: 0,
                    rs2: 0,
                    imm: 5,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Addi,
                    rd: 2,
                    rs1: 0,
                    rs2: 0,
                    imm: 7,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Add,
                    rd: 3,
                    rs1: 1,
                    rs2: 2,
                    imm: 0,
                    shamt: 0,
                }
                .encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        )
    }

    fn config() -> MachineConfig {
        MachineConfig {
            entry: 0x1000,
            rom_base: 0x1000,
            ram_base: 0x1000_0000,
            ram_size: 0x1000,
            stack_top: 0x1000_1000,
            max_cycles: 100,
        }
    }

    #[test]
    fn segment_owners_expose_their_projection() {
        use magnetar_constraint::{MemoryKind, ProjectionKind, RoutingKind, SegmentOwner};
        assert_eq!(SegmentOwner::Cpu.projection(), ProjectionKind::Identity);
        assert_eq!(
            SegmentOwner::Memory(MemoryKind::Ram).projection(),
            ProjectionKind::RamBits
        );
        assert_eq!(
            SegmentOwner::Routing(RoutingKind::Shifts).projection(),
            ProjectionKind::RouterBits
        );
        assert_eq!(SegmentOwner::Pcs.projection(), ProjectionKind::PcBits);
    }

    #[test]
    fn cpu_segments_are_tagged_with_their_owner() {
        use magnetar_constraint::{MemoryKind, RoutingKind, SegmentOwner};
        assert_eq!(
            segment_owner_for(CpuRowKind::Load, Op::Lw),
            SegmentOwner::Memory(MemoryKind::Ram)
        );
        assert_eq!(
            segment_owner_for(CpuRowKind::Store, Op::Sd),
            SegmentOwner::Routing(RoutingKind::Stores)
        );
        assert_eq!(
            segment_owner_for(CpuRowKind::Branch, Op::Beq),
            SegmentOwner::Pcs
        );
        assert_eq!(
            segment_owner_for(CpuRowKind::Alu, Op::Sll),
            SegmentOwner::Routing(RoutingKind::Shifts)
        );
        assert_eq!(
            segment_owner_for(CpuRowKind::Alu, Op::Add),
            SegmentOwner::Cpu
        );
    }

    #[test]
    fn full_cycle_ram_twist_proves_and_verifies() {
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
        let trace = execute(
            &program,
            MachineConfig {
                entry: 0x10,
                rom_base: 0x10,
                ram_base: 0x40,
                ram_size: 0x40,
                stack_top: 0x80,
                max_cycles: 8,
            },
        )
        .unwrap();
        let witness = magnetar_memory::BinaryTwistWitness::from_trace_full_cycles(&trace).unwrap();
        let proof = crate::binary_twist::prove_binary_twist_ram(&witness).unwrap();
        assert!(crate::binary_twist::verify_binary_twist_ram(&witness, &proof).unwrap());
        let unified = prove_unified_trace(&trace, 16).unwrap();
        let gated = unified.gated.as_ref().unwrap();
        assert!(gated.component_claims.iter().any(Option::is_some));
        verify_unified_proof(&unified).unwrap();
        let mut bad = unified.clone();
        if let Some(gated) = &mut bad.gated {
            if let Some(value) = gated
                .component_claims
                .iter_mut()
                .find(|value| value.is_some())
            {
                *value = Some(value.unwrap() + F2_128::from(1u64));
            }
        }
        assert!(verify_unified_proof(&bad).is_err());
    }

    #[test]
    fn unaligned_within_word_trace_proves() {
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
        let trace = execute(&program, config()).unwrap();
        assert_eq!(trace.final_state.regs[6], 0);
        let proof = prove_unified_trace(&trace, 64).unwrap();
        verify_unified_proof(&proof).unwrap();
    }

    #[test]
    fn shift_program_unified_proof_round_trips() {
        let program = ProgramImage::new(
            0x1000,
            vec![
                Instruction {
                    op: Op::Addi,
                    rd: 1,
                    rs1: 0,
                    rs2: 0,
                    imm: 0x5a5,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Slli,
                    rd: 2,
                    rs1: 1,
                    rs2: 0,
                    imm: 0,
                    shamt: 3,
                }
                .encode(),
                Instruction {
                    op: Op::Srli,
                    rd: 3,
                    rs1: 2,
                    rs2: 0,
                    imm: 0,
                    shamt: 2,
                }
                .encode(),
                Instruction {
                    op: Op::Xor,
                    rd: 4,
                    rs1: 1,
                    rs2: 3,
                    imm: 0,
                    shamt: 0,
                }
                .encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        );
        let trace = execute(&program, config()).unwrap();
        let proof = prove_unified_trace(&trace, 64).unwrap();
        verify_unified_proof(&proof).unwrap();
    }

    #[test]
    fn group_four_unified_proof_round_trips() {
        let mut rom = (1..=8)
            .map(|index| {
                Instruction {
                    op: Op::Addi,
                    rd: (index % 8) as u8,
                    rs1: 0,
                    rs2: 0,
                    imm: index,
                    shamt: 0,
                }
                .encode()
            })
            .collect::<Vec<_>>();
        rom.push(Instruction::new(Op::Ecall).encode());
        let program = ProgramImage::new(0x1000, rom);
        let trace = execute(&program, config()).unwrap();
        let proof = prove_unified_trace_group(&trace, 64, 4).unwrap();
        verify_unified_proof(&proof).unwrap();
        verify_unified_trace(&trace, &proof, 64).unwrap();
    }

    /// A split bundle that carries the per-block claim binding is authenticated
    /// by the trace path end to end, and a tampered claim target is rejected.
    #[test]
    fn split_bundle_with_claim_binding_verifies() {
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
        let program = ProgramImage::new(0x1000, rom);
        let config = MachineConfig {
            entry: 0x1000,
            rom_base: 0x1000,
            ram_base: 0x1000_0000,
            ram_size: 0x100,
            stack_top: 0x1000_0100,
            max_cycles: 2048,
        };
        let trace = execute(&program, config).unwrap();
        let mut proof =
            prove_unified_trace_dynamic_native_with_split(&trace, 64, true, true).unwrap();
        proof.claim_proof = None;
        let rows_root = crate::trace_claims::TraceClaimTree::build(&trace).root();
        proof.trace_claim_root = composed_trace_claim_root(&proof, rows_root);
        assert!(
            proof
                .selected_cpu
                .as_ref()
                .and_then(|selected| selected.split.as_ref())
                .and_then(|split| split.claim.as_ref())
                .is_some(),
            "the claimed split prover must attach the claim data"
        );
        verify_unified_trace(&trace, &proof, 64).expect("split claim bundle must verify");
        let mut tampered = proof.clone();
        if let Some(split) = tampered
            .selected_cpu
            .as_mut()
            .and_then(|selected| selected.split.as_mut())
        {
            if let Some(data) = split.claim.as_mut() {
                data.blocks[0].target = data.blocks[0].target + F2_128::from(1u64);
            }
        }
        assert!(verify_unified_trace(&trace, &tampered, 64).is_err());
    }

    /// T5 regression: a split bundle must verify through the full Orchestrator
    /// path. `UnifiedVerifyContext::new` used to build the union gated virtual
    /// input even for split proofs (a 64 GiB allocation at 2^14), so this
    /// exercises the no-trace verifier end to end without process-wide env
    /// flags (the prover has an explicit split entry point for tests).
    #[test]
    fn split_bundle_verifies_through_the_orchestrator() {
        let mut rom = (1..=7)
            .map(|index| {
                Instruction {
                    op: Op::Addi,
                    rd: (index % 8) as u8,
                    rs1: 0,
                    rs2: 0,
                    imm: index,
                    shamt: 0,
                }
                .encode()
            })
            .collect::<Vec<_>>();
        rom.push(Instruction::new(Op::Ecall).encode());
        let trace = execute(&ProgramImage::new(0x1000, rom), config()).unwrap();
        let mut proof =
            prove_unified_trace_dynamic_native_with_split(&trace, 64, true, false).unwrap();
        assert!(
            proof
                .selected_cpu
                .as_ref()
                .and_then(|selected| selected.split.as_ref())
                .is_some(),
            "the explicit split prover did not route to the split bundle"
        );
        proof.claim_proof = None;
        let rows_root = crate::trace_claims::TraceClaimTree::build(&trace).root();
        proof.trace_claim_root = composed_trace_claim_root(&proof, rows_root);
        verify_unified_trace(&trace, &proof, 64).expect("split bundle must verify");
    }

    #[test]
    fn gated_rows_cover_supported_ops_without_truncation() {
        let alu = [
            Op::Or,
            Op::Xori,
            Op::Ori,
            Op::Andi,
            Op::Slti,
            Op::Sltiu,
            Op::Mul,
            Op::Div,
            Op::Rem,
            Op::Mulh,
        ];
        for op in alu {
            let program = ProgramImage::new(
                0x1000,
                vec![
                    Instruction {
                        op: Op::Addi,
                        rd: 1,
                        rs1: 0,
                        rs2: 0,
                        imm: 5,
                        shamt: 0,
                    }
                    .encode(),
                    Instruction {
                        op,
                        rd: 3,
                        rs1: 1,
                        rs2: 1,
                        imm: 3,
                        shamt: 0,
                    }
                    .encode(),
                    Instruction::new(Op::Ecall).encode(),
                ],
            );
            let trace = execute(&program, config()).unwrap();
            let rows = crate::reservation_cpu_row::reservation_cpu_rows_from_trace_full(&trace, 64)
                .unwrap();
            assert!(rows.len() >= trace.rows.len(), "{op:?}");
        }
        let amo = ProgramImage::new(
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
                    op: Op::Addi,
                    rd: 2,
                    rs1: 0,
                    rs2: 0,
                    imm: 5,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Sd,
                    rd: 0,
                    rs1: 20,
                    rs2: 2,
                    imm: 0,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Addi,
                    rd: 3,
                    rs1: 0,
                    rs2: 0,
                    imm: 3,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::AmoswapD,
                    rd: 4,
                    rs1: 20,
                    rs2: 3,
                    imm: 0,
                    shamt: 0,
                }
                .encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        );
        let trace = execute(&amo, config()).unwrap();
        let rows =
            crate::reservation_cpu_row::reservation_cpu_rows_from_trace_full(&trace, 64).unwrap();
        assert!(rows.len() >= trace.rows.len());
    }

    #[test]
    fn dynamic_chunked_streaming_round_trips() {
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
        let trace = execute(&program, config()).unwrap();
        let proof = prove_chunked_trace_streaming_dynamic(&trace, 64, 1).unwrap();
        assert!(proof
            .chunks
            .iter()
            .all(|chunk| chunk.selected_cpu.is_some()));
        verify_chunked_trace(&trace, &proof, 64).unwrap();
    }

    #[test]
    fn dynamic_chunked_compact_round_trips() {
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
        let trace = execute(&program, config()).unwrap();
        let proof = prove_chunked_trace_dynamic(&trace, 64, 1).unwrap();
        assert!(proof.selected_cpu.is_some());
        assert!(proof.whole_cpu.is_none());
        verify_chunked_trace(&trace, &proof, 64).unwrap();
    }

    #[test]
    fn compact_chunked_proof_is_smaller() {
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
                Instruction {
                    op: Op::Slli,
                    rd: 2,
                    rs1: 1,
                    rs2: 0,
                    imm: 0,
                    shamt: 3,
                }
                .encode(),
                Instruction {
                    op: Op::Addi,
                    rd: 3,
                    rs1: 2,
                    rs2: 0,
                    imm: 1,
                    shamt: 0,
                }
                .encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        );
        let trace = execute(&program, config()).unwrap();
        let normal = prove_chunked_trace_streaming(&trace, 64, 2).unwrap();
        let compact = prove_chunked_trace(&trace, 64, 2).unwrap();
        verify_chunked_trace(&trace, &normal, 64).unwrap();
        verify_chunked_trace(&trace, &compact, 64).unwrap();
        assert!(compact.whole_cpu.is_some());
        assert!(compact.chunks.iter().all(|chunk| chunk.cpu.is_none()));
        assert!(compact.chunks.len() > 1);
        assert!(
            bincode::serialize(&compact).unwrap().len()
                < bincode::serialize(&normal).unwrap().len()
        );
        let mut tampered_chain = compact.clone();
        tampered_chain.chain.chunks[0].state_after[0] ^= 1;
        assert!(verify_chunked_trace(&trace, &tampered_chain, 64).is_err());
        let mut tampered = compact;
        let cpu = tampered.whole_cpu.as_mut().unwrap();
        cpu.vw = cpu.vw + F2_128::from(1u64);
        assert!(verify_chunked_trace(&trace, &tampered, 64).is_err());
    }

    #[test]
    fn single_chunk_default_uses_streaming_shape() {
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
        let trace = execute(&program, config()).unwrap();
        let proof = prove_chunked_trace(&trace, 64, trace.rows.len()).unwrap();
        assert!(proof.whole_cpu.is_none());
        assert!(proof.chunks.iter().all(|chunk| chunk.cpu.is_some()));
        verify_chunked_trace(&trace, &proof, 64).unwrap();
    }

    #[test]
    fn chunked_single_chunk_covers_the_trace() {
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
                Instruction {
                    op: Op::Slli,
                    rd: 2,
                    rs1: 1,
                    rs2: 0,
                    imm: 0,
                    shamt: 3,
                }
                .encode(),
                Instruction {
                    op: Op::Addi,
                    rd: 3,
                    rs1: 2,
                    rs2: 0,
                    imm: 1,
                    shamt: 0,
                }
                .encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        );
        let trace = execute(&program, config()).unwrap();
        let proof = prove_chunked_trace(&trace, 64, trace.rows.len()).unwrap();
        assert_eq!(proof.chunks.len(), 1);
        assert_eq!(proof.chunks[0].start, 0);
        assert_eq!(proof.chunks[0].end, trace.rows.len());
        verify_chunked_trace(&trace, &proof, 64).unwrap();
    }

    #[test]
    fn chunked_proof_digest_binds_the_proof() {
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
                Instruction {
                    op: Op::Slli,
                    rd: 2,
                    rs1: 1,
                    rs2: 0,
                    imm: 0,
                    shamt: 3,
                }
                .encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        );
        let trace = execute(&program, config()).unwrap();
        let proof = prove_chunked_trace(&trace, 64, 2).unwrap();
        let digest = chunked_proof_digest(&proof).unwrap();
        let mut tampered = proof.clone();
        tampered.trace_commitment[0] ^= 1;
        assert_ne!(digest, chunked_proof_digest(&tampered).unwrap());
        verify_chunked_trace(&trace, &proof, 64).unwrap();
    }

    #[test]
    fn e5_opening_is_default_and_rejects_tampering() {
        let program = ProgramImage::new(
            0x1000,
            vec![
                Instruction {
                    op: Op::Add,
                    rd: 1,
                    rs1: 0,
                    rs2: 0,
                    imm: 0,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Xori,
                    rd: 2,
                    rs1: 1,
                    rs2: 0,
                    imm: 3,
                    shamt: 0,
                }
                .encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        );
        let trace = execute(&program, config()).unwrap();
        let proof = prove_unified_trace(&trace, 64).unwrap();
        assert!(proof.e5_opening.is_some());
        assert!(proof.opening.is_none());
        assert!(proof.field_opening.is_some());
        assert!(proof.field_tables.contains(&proof.trace_index));
        verify_unified_trace(&trace, &proof, 64).unwrap();

        let mut tampered = proof.clone();
        tampered.e5_opening.as_mut().unwrap().batch.value =
            tampered.e5_opening.as_ref().unwrap().batch.value + F2_128::from(1u64);
        assert!(verify_unified_trace(&trace, &tampered, 64).is_err());

        let mut tampered = proof.clone();
        tampered.e5_opening.as_mut().unwrap().ring.s_hat_v[0] =
            tampered.e5_opening.as_ref().unwrap().ring.s_hat_v[0] + F2_128::from(1u64);
        assert!(verify_unified_trace(&trace, &tampered, 64).is_err());

        let mut tampered = proof;
        tampered.field_pcs_commitment.as_mut().unwrap().tables[0].num_columns += 1;
        assert!(verify_unified_trace(&trace, &tampered, 64).is_err());
    }

    #[test]
    fn unified_proof_round_trips_without_trace() {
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
        let trace = execute(&program, config()).unwrap();
        let proof = prove_unified_trace(&trace, 64).unwrap();
        let bytes = bincode::serialize(&proof).unwrap();
        drop(trace);
        let decoded: UnifiedTraceProof = bincode::deserialize(&bytes).unwrap();
        verify_unified_proof(&decoded).unwrap();
    }

    #[test]
    fn unified_proof_digest_binds_the_proof() {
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
        let trace = execute(&program, config()).unwrap();
        let proof = prove_unified_trace(&trace, 64).unwrap();
        let digest = unified_proof_digest(&proof).unwrap();
        let mut tampered = proof.clone();
        tampered.trace_commitment[0] ^= 1;
        assert_ne!(digest, unified_proof_digest(&tampered).unwrap());
        verify_unified_proof(&proof).unwrap();
    }

    #[test]
    fn fence_and_ebreak_round_trip_unified() {
        let program = ProgramImage::new(
            0x1000,
            vec![
                Instruction::new(Op::Fence).encode(),
                Instruction::new(Op::Ebreak).encode(),
            ],
        );
        let trace = execute(&program, config()).unwrap();
        let proof = prove_unified_trace(&trace, 64).unwrap();
        verify_unified_proof(&proof).unwrap();
    }

    #[test]
    fn immediate_logical_ops_round_trip_unified() {
        let mut program = vec![Instruction {
            op: Op::Addi,
            rd: 1,
            rs1: 0,
            rs2: 0,
            imm: 0x5a5,
            shamt: 0,
        }
        .encode()];
        for (op, imm) in [
            (Op::Xori, 0x3c3i64),
            (Op::Ori, 0x3c3),
            (Op::Andi, 0x3c3),
            (Op::Slti, 3),
            (Op::Sltiu, 3),
        ] {
            program.push(
                Instruction {
                    op,
                    rd: 3,
                    rs1: 1,
                    rs2: 0,
                    imm,
                    shamt: 0,
                }
                .encode(),
            );
        }
        program.push(Instruction::new(Op::Ecall).encode());
        let trace = execute(&ProgramImage::new(0x1000, program), config()).unwrap();
        let proof = prove_unified_trace(&trace, 64).unwrap();
        verify_unified_proof(&proof).unwrap();
    }

    #[test]
    fn fetch_expansion_adds_no_state_change_rows() {
        let outcome = ReferencePipeline::run(&program(), config(), 2).unwrap();
        let expanded = expand_trace_fetch_micro_ops(&outcome.trace);
        assert_eq!(expanded.rows.len(), outcome.trace.rows.len() * 2);
        check_trace(&expanded).unwrap();
        check_trace_linkage(&expanded).unwrap();
        for pair in expanded.rows.chunks(2) {
            assert_eq!(pair[0].micro_op, magnetar_spec::MicroOpKind::Fetch);
            assert_eq!(pair[0].pc, pair[1].pc);
            assert_eq!(pair[0].next_pc, pair[0].pc);
            assert_eq!(pair[1].micro_op, magnetar_spec::MicroOpKind::Execute);
        }
        let rows = crate::simd_full::gated_rows_from_trace(&expanded, 64).unwrap();
        let bundle = crate::gated_bundle::prove_gated_bundle(64, &rows).unwrap();
        crate::gated_bundle::verify_gated_bundle(64, &rows, &bundle).unwrap();
        let proof = prove_unified_trace(&expanded, 64).unwrap();
        verify_unified_proof(&proof).unwrap();
        eprintln!(
            "fetch-expanded unified bytes {}",
            bincode::serialize(&proof).unwrap().len()
        );
        let default_proof = prove_unified_trace(&outcome.trace, 64).unwrap();
        eprintln!(
            "default unified bytes {}",
            bincode::serialize(&default_proof).unwrap().len()
        );
    }

    #[test]
    fn trace_rows_fetch_the_bytecode_micro_pc() {
        use magnetar_preprocess::preprocess;
        let outcome = ReferencePipeline::run(&program(), config(), 2).unwrap();
        let prepared = preprocess(&program(), config()).unwrap();
        for row in &outcome.trace.rows {
            assert_eq!(row.micro_op, magnetar_spec::MicroOpKind::Execute);
            assert_eq!(row.micro_pc, row.pc);
            let bytecode = prepared
                .bytecode_row(row.micro_pc)
                .expect("trace micro-PC must be a bytecode row");
            assert_eq!(bytecode.micro_pc, row.micro_pc);
            assert_eq!(bytecode.instruction, row.instruction);
        }
    }

    #[test]
    fn reference_pipeline_runs_end_to_end() {
        let outcome = ReferencePipeline::run(&program(), config(), 2).unwrap();
        assert_eq!(outcome.trace.final_state.reg(3), 12);
        assert_eq!(outcome.statement.trace_len, 4);
        assert_eq!(outcome.chunk_plan.num_chunks, 2);
        assert!(outcome.layout.total_bits >= 12);
        assert_eq!(outcome.memory.memory_reads, 0);
    }

    #[test]
    fn backend_is_explicitly_unimplemented() {
        let outcome = ReferencePipeline::run(&program(), config(), 2).unwrap();
        assert!(matches!(
            UnimplementedBackend.prove(&outcome.statement, &outcome.trace),
            Err(RuntimeError::ProofBackendUnimplemented)
        ));
    }

    #[test]
    fn spartan_backend_proves_and_verifies_a_64_bit_branch() {
        use magnetar_cpu::BranchOp;

        let (system, layout) = magnetar_cpu::uniform_branch_relation(64, 0x1000, 0x20);
        let witness = layout.witness(BranchOp::Blt, 0x1000, u64::MAX, 0, 0x20);
        let backend = ConstraintProofBackend;
        let proof = backend.prove(&system, &witness).unwrap();
        assert!(backend.verify(&system, &proof).unwrap());
    }

    #[test]
    fn spartan_backend_proves_and_verifies_a_64_bit_beq() {
        let (system, layout) = magnetar_cpu::uniform_beq_relation(64, 0x1000, 0x20);
        let witness = layout.witness(0x1000, u64::MAX, u64::MAX, 0x20);
        let backend = ConstraintProofBackend;
        let proof = backend.prove(&system, &witness).unwrap();
        assert!(backend.verify(&system, &proof).unwrap());
    }

    #[test]
    fn spartan_backend_proves_auipc_and_jalr() {
        let backend = ConstraintProofBackend;

        let (auipc_system, auipc) = magnetar_cpu::uniform_auipc_relation(64, 0x1000, 0x1020);
        let auipc_proof = backend.prove(&auipc_system, &auipc.witness(0x20)).unwrap();
        assert!(backend.verify(&auipc_system, &auipc_proof).unwrap());

        let (jalr_system, jalr) = magnetar_cpu::uniform_jalr_relation(64, 0x1020, 0x1004, 0x1000);
        let jalr_proof = backend
            .prove(&jalr_system, &jalr.witness(0x1000, 0x21))
            .unwrap();
        assert!(backend.verify(&jalr_system, &jalr_proof).unwrap());
    }

    #[test]
    fn spartan_backend_proves_and_verifies_a_64_bit_jal() {
        let (system, layout) = magnetar_cpu::uniform_jal_relation(64, 0x1000, 0x20);
        let witness = layout.witness(0x1000, 0x20);
        let backend = ConstraintProofBackend;
        let proof = backend.prove(&system, &witness).unwrap();
        assert!(backend.verify(&system, &proof).unwrap());
    }

    #[test]
    fn spartan_backend_proves_and_verifies_a_64_bit_step() {
        use magnetar_cpu::StepOp;

        let (system, layout) = magnetar_cpu::uniform_step_relation(64);
        let witness = layout.witness(StepOp::And, 0x1000, u64::MAX, 1, 0);
        let backend = ConstraintProofBackend;
        let proof = backend.prove(&system, &witness).unwrap();
        assert!(backend.verify(&system, &proof).unwrap());
    }

    #[test]
    fn spartan_backend_proves_and_verifies_a_64_bit_alu() {
        use magnetar_cpu::StepOp;

        let (system, layout) = magnetar_cpu::uniform_alu_relation(64);
        let witness = layout.witness(StepOp::Add, u64::MAX, 1, 0);
        let backend = ConstraintProofBackend;
        let proof = backend.prove(&system, &witness).unwrap();
        assert!(backend.verify(&system, &proof).unwrap());
    }

    #[test]
    fn load_proof_binds_committed_memory_value() {
        let values = (0..16u64)
            .map(|index| magnetar_constraint::F2_128::from(index * 10))
            .collect();
        let memory = CommittedMemory::new(4, values).unwrap();
        let proof = prove_load(&memory, 2, 3).unwrap();
        assert_eq!(proof.addr, 5);
        assert_eq!(proof.value, magnetar_constraint::F2_128::from(50u64));
        verify_load(&memory, &proof).unwrap();

        let mut tampered = proof.clone();
        tampered.value = magnetar_constraint::F2_128::from(51u64);
        assert!(verify_load(&memory, &tampered).is_err());

        let mut tampered_path = proof.clone();
        tampered_path.path.siblings[0][0] ^= 1;
        assert!(verify_load(&memory, &tampered_path).is_err());
    }

    #[test]
    fn trace_proof_binds_cpu_rows_and_access_log() {
        use magnetar_spec::{Instruction, Op};

        let program = ProgramImage::new(
            0x1000,
            vec![
                Instruction {
                    op: Op::Addi,
                    rd: 1,
                    rs1: 0,
                    rs2: 0,
                    imm: 5,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Addi,
                    rd: 2,
                    rs1: 0,
                    rs2: 0,
                    imm: 7,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Add,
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
        let trace = execute(&program, config()).unwrap();
        let proof = prove_trace_proof(&trace, 16).unwrap();
        verify_trace_proof(&trace, &proof, 16).unwrap();

        let mut tampered = proof.clone();
        if let RowCpuProof::Alu(spartan) = &mut tampered.rows[0] {
            spartan.vw = spartan.vw + F2_128::from(1u64);
        }
        assert!(verify_trace_proof(&trace, &tampered, 16).is_err());
    }

    #[test]
    fn trace_proof_covers_control_flow_rows() {
        use magnetar_spec::{Instruction, Op};

        let program = ProgramImage::new(
            0x1000,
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
                    op: Op::Beq,
                    rd: 0,
                    rs1: 1,
                    rs2: 1,
                    imm: 8,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Addi,
                    rd: 2,
                    rs1: 0,
                    rs2: 0,
                    imm: 99,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Jal,
                    rd: 3,
                    rs1: 0,
                    rs2: 0,
                    imm: 8,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Addi,
                    rd: 4,
                    rs1: 0,
                    rs2: 0,
                    imm: 99,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Auipc,
                    rd: 5,
                    rs1: 0,
                    rs2: 0,
                    imm: 0,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Jalr,
                    rd: 6,
                    rs1: 5,
                    rs2: 0,
                    imm: 8,
                    shamt: 0,
                }
                .encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        );
        let trace = execute(&program, config()).unwrap();
        let ops = trace
            .rows
            .iter()
            .map(|row| row.instruction.op)
            .collect::<Vec<_>>();
        assert_eq!(
            ops,
            vec![Op::Addi, Op::Beq, Op::Jal, Op::Auipc, Op::Jalr, Op::Ecall]
        );
        assert_eq!(trace.final_state.reg(5), 0x1014);
        assert_eq!(trace.final_state.reg(6), 0x101c);

        let proof = prove_trace_proof(&trace, 16).unwrap();
        assert!(matches!(proof.rows[1], RowCpuProof::Branch(_)));
        assert!(matches!(proof.rows[2], RowCpuProof::Jal(_)));
        assert!(matches!(proof.rows[3], RowCpuProof::Auipc(_)));
        assert!(matches!(proof.rows[4], RowCpuProof::Jalr(_)));
        verify_trace_proof(&trace, &proof, 16).unwrap();

        let mut tampered = proof.clone();
        if let RowCpuProof::Branch(spartan) = &mut tampered.rows[1] {
            spartan.vw = spartan.vw + F2_128::from(1u64);
        }
        assert!(verify_trace_proof(&trace, &tampered, 16).is_err());

        let mut wrong_variant = proof.clone();
        wrong_variant.rows[2] = RowCpuProof::Skip;
        assert!(verify_trace_proof(&trace, &wrong_variant, 16).is_err());

        let mut broken_pc = trace.clone();
        broken_pc.rows[1].pc += 4;
        assert!(verify_trace_proof(&broken_pc, &proof, 16).is_err());

        let mut broken_word = trace.clone();
        broken_word.rows[0].instruction_word ^= 1;
        assert!(verify_trace_proof(&broken_word, &proof, 16).is_err());
    }

    #[test]
    fn lane_extraction_and_update_match_rv64_semantics() {
        let word = 0x1122_3344_5566_7788u64;
        assert_eq!(load_result(word, 0, 1, false), 0x88);
        assert_eq!(load_result(word, 0, 1, true), 0xffff_ffff_ffff_ff88);
        assert_eq!(load_result(word, 7, 1, true), 0x11);
        assert_eq!(load_result(word, 6, 2, false), 0x1122);
        assert_eq!(load_result(word, 4, 4, false), 0x1122_3344);
        assert_eq!(load_result(word, 0, 8, false), word);

        assert_eq!(store_word(word, 0, 1, 0xaa), 0x1122_3344_5566_77aa);
        assert_eq!(store_word(word, 7, 1, 0xbb), 0xbb22_3344_5566_7788);
        assert_eq!(store_word(word, 6, 2, 0xccdd), 0xccdd_3344_5566_7788);
        assert_eq!(store_word(word, 4, 4, 0xdead_beef), 0xdead_beef_5566_7788);
        assert_eq!(store_word(word, 0, 8, 0x0123), 0x0123);
    }

    #[test]
    fn trace_proof_covers_immediate_logic_and_fence() {
        use magnetar_spec::{Instruction, Op};

        let instruction = |op: Op, rd: u8, rs1: u8, rs2: u8, imm: i64| Instruction {
            op,
            rd,
            rs1,
            rs2,
            imm,
            shamt: 0,
        };
        let program = ProgramImage::new(
            0x1000,
            vec![
                instruction(Op::Addi, 1, 0, 0, 5).encode(),
                instruction(Op::Addi, 2, 0, 0, 7).encode(),
                instruction(Op::Xori, 3, 1, 0, 7).encode(),
                instruction(Op::Ori, 4, 1, 0, 7).encode(),
                instruction(Op::Andi, 5, 1, 0, 3).encode(),
                Instruction::new(Op::Fence).encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        );
        let trace = execute(&program, config()).unwrap();
        assert_eq!(trace.final_state.reg(3), 2);
        assert_eq!(trace.final_state.reg(4), 7);
        assert_eq!(trace.final_state.reg(5), 1);

        let proof = prove_trace_proof(&trace, 64).unwrap();
        assert!(matches!(proof.rows[5], RowCpuProof::Skip));
        verify_trace_proof(&trace, &proof, 64).unwrap();
    }

    #[test]
    fn unified_claim_proof_verifies_without_trace() {
        let outcome = ReferencePipeline::run(
            &ProgramImage::new(
                0x1000,
                vec![magnetar_spec::Instruction::new(magnetar_spec::Op::Ecall).encode()],
            ),
            config(),
            1,
        )
        .unwrap();
        let proof = prove_unified_trace(&outcome.trace, 64).unwrap();
        let claims = verify_unified_claim_proof(&proof).unwrap();
        assert_eq!(claims.len(), outcome.trace.rows.len());
        assert_eq!(claims[0].pc, 0x1000);
        let mut tampered = proof.clone();
        tampered.claim_proof.as_mut().unwrap().openings[0]
            .claim
            .instruction_len = 2;
        assert!(verify_unified_claim_proof(&tampered).is_err());
    }

    #[test]
    fn native_claim_layer_verifies_without_trace() {
        let outcome = ReferencePipeline::run(
            &ProgramImage::new(
                0x1000,
                vec![
                    magnetar_spec::Instruction {
                        op: magnetar_spec::Op::Addi,
                        rd: 1,
                        rs1: 0,
                        rs2: 0,
                        imm: 7,
                        shamt: 0,
                    }
                    .encode(),
                    magnetar_spec::Instruction::new(magnetar_spec::Op::Ecall).encode(),
                ],
            ),
            config(),
            2,
        )
        .unwrap();
        let proof = prove_unified_trace_dynamic_native(&outcome.trace, 64).unwrap();
        let statement = outcome.statement.clone();
        let outputs = verify_native_claim_layer(&statement, &proof).unwrap();
        assert_eq!(outputs.len(), outcome.trace.rows.len());
        verify_native_unified(&statement, &proof, 64).unwrap();
        // The statement fields the claim-derived trace is compared against must
        // not be accepted when they disagree with the authenticated claims.
        let mut bad_initial = statement.clone();
        bad_initial.initial_state.pc ^= 4;
        assert!(
            verify_native_unified(&bad_initial, &proof, 64).is_err(),
            "tampered initial_state.pc accepted"
        );
        let mut bad_final = statement.clone();
        bad_final.final_state.pc ^= 4;
        assert!(
            verify_native_unified(&bad_final, &proof, 64).is_err(),
            "tampered final_state.pc accepted"
        );
        let mut bad_rom = statement.clone();
        bad_rom.rom[0] ^= 1;
        assert!(
            verify_native_unified(&bad_rom, &proof, 64).is_err(),
            "tampered rom accepted"
        );
        let mut bad_ram = statement.clone();
        bad_ram.initial_ram[0] ^= 1;
        assert!(
            verify_native_unified(&bad_ram, &proof, 64).is_err(),
            "tampered initial_ram accepted"
        );
        let decoded: UnifiedTraceProof =
            bincode::deserialize(&bincode::serialize(&proof).unwrap()).unwrap();
        verify_native_unified(&statement, &decoded, 64).unwrap();
        let mut bad_root = proof.clone();
        bad_root.trace_claim_root[0] ^= 1;
        assert!(verify_native_unified(&statement, &bad_root, 64).is_err());
        assert!(verify_native_claim_layer(&statement, &bad_root).is_err());
        let mut bad_commitment = proof.clone();
        bad_commitment.trace_commitment[0] ^= 1;
        assert!(verify_native_unified(&statement, &bad_commitment, 64).is_err());
        assert!(verify_native_claim_layer(&statement, &bad_commitment).is_err());

        // The selected lockstep proof must be checked end to end: the folded
        // claim, the segment claims, the inner sum-check and the PCS opening.
        let mut tampered_segments = proof.clone();
        if let Some(selected) = tampered_segments.selected_cpu.as_mut() {
            selected.proof.segments[0].value =
                selected.proof.segments[0].value + magnetar_constraint::F2_128::from(1u64);
        }
        assert!(verify_native_unified(&statement, &tampered_segments, 64).is_err());
        let mut tampered_inner = proof.clone();
        if let Some(selected) = tampered_inner.selected_cpu.as_mut() {
            selected.proof.inner.round_polys[0][0] = selected.proof.inner.round_polys[0][0]
                + magnetar_constraint::F2_128::from(1u64);
        }
        assert!(verify_native_unified(&statement, &tampered_inner, 64).is_err());
        let mut tampered_opening = proof.clone();
        if let Some(selected) = tampered_opening.selected_cpu.as_mut() {
            selected.proof.opening.s_hat_v[0] = selected.proof.opening.s_hat_v[0]
                + magnetar_constraint::F2_128::from(1u64);
        }
        assert!(verify_native_unified(&statement, &tampered_opening, 64).is_err());
        let mut tampered_binding = proof.clone();
        if let Some(selected) = tampered_binding.selected_cpu.as_mut() {
            if let Some(binding) = selected.claim_binding.as_mut() {
                binding.target =
                    binding.target + magnetar_constraint::F2_128::from(1u64);
            }
        }
        assert!(verify_native_unified(&statement, &tampered_binding, 64).is_err());
        assert_eq!(outputs[0].pc, 0x1000);
        assert_eq!(outputs[0].instruction_len, 4);
        let mut claim_rows = verify_unified_claim_proof(&proof).unwrap();
        let synthetic = crate::trace_claims::claims_to_trace(&statement, &claim_rows).unwrap();
        assert_eq!(synthetic.rows.len(), claim_rows.len());
        assert_eq!(synthetic.rows[0].pc, claim_rows[0].pc);
        assert_eq!(
            synthetic.rows[0].instruction_len,
            claim_rows[0].instruction_len
        );
        for (row, claim) in synthetic.rows.iter().zip(&claim_rows) {
            assert_eq!(&crate::trace_claims::TraceClaim::from_row(row), claim);
        }
        if let Some(selected) = &proof.selected_cpu {
            let backend = crate::protocol::selected_backend();
            crate::simd_dual::verify_dynamic_cpu_claims(&synthetic, selected, &backend).unwrap();
            let claim_table = proof
                .claim_proof
                .as_ref()
                .and_then(|claims| claims.table.as_ref())
                .expect("native proof carries the committed claim table");
            let claim =
                crate::claim_table::verify_claim_table_and_claim(claim_table, selected, 64)
                    .unwrap();
            crate::simd_dual::verify_dynamic_claim_binding_prepared(selected, &claim, &backend)
                .unwrap();
        }
        claim_rows[0].rd_value ^= 1;
        let access = crate::access_statement::AccessStatement::from_claims(
            statement.config.clone(),
            statement.initial_ram.clone(),
            statement.initial_state.clone(),
            &claim_rows,
        );
        assert_ne!(access.digest(), statement.access_statement_digest);
        let mut bad = proof.clone();
        bad.claim_proof.as_mut().unwrap().openings[0]
            .claim
            .instruction_len = 2;
        assert!(verify_native_claim_layer(&statement, &bad).is_err());
        // Every field the native verifier consumes must reject tampering:
        // width, the mosaic opening and its commitment binding, the virtual
        // claim root, the claim blob, the access table indices, the claim
        // column set and the trace Logup-Shout proof.
        let mut bad_width = proof.clone();
        bad_width.width = 16;
        assert!(verify_native_unified(&statement, &bad_width, 64).is_err());
        let mut no_opening = proof.clone();
        no_opening.opening = None;
        assert!(verify_native_unified(&statement, &no_opening, 64).is_err());
        let mut bad_opening_commitment = proof.clone();
        if let Some(opening) = bad_opening_commitment.opening.as_mut() {
            opening.commitment.binding[0] ^= 1;
        }
        assert!(verify_native_unified(&statement, &bad_opening_commitment, 64).is_err());
        let mut bad_virtual = proof.clone();
        bad_virtual.virtual_claim_root = [7u8; 32];
        assert!(verify_native_unified(&statement, &bad_virtual, 64).is_err());
        // The claim data is carried either as a compressed blob (register
        // path) or as decoded rows; tamper whichever representation this proof
        // uses.
        let mut bad_claim_data = proof.clone();
        let mut tampered_claim_data = false;
        if let Some(claim) = bad_claim_data.claim_proof.as_mut() {
            if let Some(blob) = claim.reg_blob.as_mut() {
                blob[0] ^= 1;
                tampered_claim_data = true;
            } else if let Some(opening) = claim.openings.first_mut() {
                opening.claim.pc ^= 1;
                tampered_claim_data = true;
            }
        }
        assert!(tampered_claim_data);
        assert!(verify_native_unified(&statement, &bad_claim_data, 64).is_err());
        let mut bad_ram_index = proof.clone();
        bad_ram_index.ram_index = usize::MAX;
        assert!(verify_native_unified(&statement, &bad_ram_index, 64).is_err());
        let mut bad_columns = proof.clone();
        if let Some(binding) = bad_columns
            .selected_cpu
            .as_mut()
            .and_then(|selected| selected.claim_binding.as_mut())
        {
            binding.columns_root[0] ^= 1;
        }
        assert!(verify_native_unified(&statement, &bad_columns, 64).is_err());
        let mut bad_logup = proof.clone();
        if let Some(logup) = bad_logup.trace_logup_shout.as_mut() {
            logup.link_claims[0] = logup.link_claims[0] + magnetar_constraint::F2_128::from(1u64);
        }
        assert!(verify_native_unified(&statement, &bad_logup, 64).is_err());

        let mut bad = proof;
        bad.claim_proof.as_mut().unwrap().root[0] ^= 1;
        assert!(verify_native_claim_layer(&statement, &bad).is_err());
        assert!(verify_native_unified(&statement, &bad, 64).is_err());
    }

    #[test]
    fn native_verifier_rejects_a_tampered_compressed_claim_blob() {
        // The paper path carries the register-derived compressed claim blob, and
        // since the M4b default flip it also carries the committed linear Shout,
        // whose PCS folding factor needs at least 2^3 committed tables: use a
        // real-size trace like the testkit paper-mode test does.
        let mut rom = (0..200)
            .map(|index| {
                magnetar_spec::Instruction {
                    op: magnetar_spec::Op::Addi,
                    rd: 1,
                    rs1: 1,
                    rs2: 0,
                    imm: index + 1,
                    shamt: 0,
                }
                .encode()
            })
            .collect::<Vec<_>>();
        rom.push(magnetar_spec::Instruction::new(magnetar_spec::Op::Ecall).encode());
        let mut pipeline_config = config();
        pipeline_config.max_cycles = 10_000;
        let outcome = ReferencePipeline::run(&ProgramImage::new(0x1000, rom), pipeline_config, 2)
            .unwrap();
        // The paper path carries the register-derived compressed claim blob.
        let proof = prove_unified_trace_paper(&outcome.trace, 64).unwrap();
        let mut statement = outcome.statement.clone();
        statement.trace_claim_root = paper_statement_claim_root(&outcome.trace, 64);
        verify_native_unified(&statement, &proof, 64).unwrap();
        let mut tampered = proof.clone();
        let blob = tampered
            .claim_proof
            .as_mut()
            .and_then(|claim| claim.reg_blob.as_mut())
            .expect("paper proof carries the compressed blob");
        blob[0] ^= 1;
        assert!(verify_native_unified(&statement, &tampered, 64).is_err());
        // The blob tamper is caught by the claim layer, not the Shout root.
        assert!(verify_native_claim_layer(&statement, &tampered).is_err());
    }

    #[test]
    fn native_claim_layer_handles_memory_rows() {
        let outcome = ReferencePipeline::run(
            &ProgramImage::new(
                0x1000,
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
                        op: magnetar_spec::Op::Lw,
                        rd: 6,
                        rs1: 20,
                        rs2: 0,
                        imm: 0,
                        shamt: 0,
                    }
                    .encode(),
                    magnetar_spec::Instruction::new(magnetar_spec::Op::Ecall).encode(),
                ],
            ),
            config(),
            3,
        )
        .unwrap();
        let proof = prove_unified_trace_dynamic_native(&outcome.trace, 64).unwrap();
        let outputs = verify_native_claim_layer(&outcome.statement, &proof).unwrap();
        verify_native_unified(&outcome.statement, &proof, 64).unwrap();
        assert_eq!(outputs.len(), outcome.trace.rows.len());
        assert_eq!(outputs[1].memory.len(), 1);
        assert_eq!(outputs[1].memory[0].addr, 0x1000_0000);
    }

    #[test]
    fn native_claim_layer_verifies_compressed_trace() {
        let outcome = ReferencePipeline::run(
            &ProgramImage::new(0x1000, vec![0x008d_4095, 0x0000_9002]),
            config(),
            2,
        )
        .unwrap();
        // The trace-free native verifier requires the committed claim table,
        // so prove through the native dynamic path (compressed instructions are
        // represented by the claim schema).
        let proof = prove_unified_trace_dynamic_native(&outcome.trace, 64).unwrap();
        verify_native_unified(&outcome.statement, &proof, 64).unwrap();
    }

    #[test]
    fn native_claim_table_polylog_binding_rejects_tampering() {
        let outcome = ReferencePipeline::run(
            &ProgramImage::new(
                0x1000,
                vec![
                    magnetar_spec::Instruction {
                        op: magnetar_spec::Op::Addi,
                        rd: 1,
                        rs1: 0,
                        rs2: 0,
                        imm: 7,
                        shamt: 0,
                    }
                    .encode(),
                    magnetar_spec::Instruction::new(magnetar_spec::Op::Ecall).encode(),
                ],
            ),
            config(),
            2,
        )
        .unwrap();
        let proof = prove_unified_trace_dynamic_native(&outcome.trace, 64).unwrap();
        let statement = outcome.statement.clone();
        verify_native_unified(&statement, &proof, 64).unwrap();
        let table = proof
            .claim_proof
            .as_ref()
            .and_then(|claims| claims.table.as_ref())
            .expect("native proof carries the committed claim table");
        assert_eq!(
            crate::claim_table::claim_table_root(&table.commitment),
            table.root
        );
        assert_eq!(
            crate::claim_table::claim_binding_root_from_parts(
                proof.claim_proof.as_ref().unwrap().root,
                &table.root,
            ),
            statement.trace_claim_root
        );

        // The composed statement root binds the claim-table commitment.
        let mut bad_statement = statement.clone();
        bad_statement.trace_claim_root[0] ^= 1;
        assert!(verify_native_unified(&bad_statement, &proof, 64).is_err());

        // Commitment and root tampering.
        let mut bad = proof.clone();
        bad.claim_proof
            .as_mut()
            .unwrap()
            .table
            .as_mut()
            .unwrap()
            .commitment
            .num_variables += 1;
        assert!(verify_native_unified(&statement, &bad, 64).is_err());
        let mut bad = proof.clone();
        bad.claim_proof
            .as_mut()
            .unwrap()
            .table
            .as_mut()
            .unwrap()
            .root[0] ^= 1;
        assert!(verify_native_unified(&statement, &bad, 64).is_err());

        // Claim relation tampering: a round polynomial, the claimed sum and the
        // ring-switch opening are each rejected.
        let mut bad = proof.clone();
        bad.claim_proof
            .as_mut()
            .unwrap()
            .table
            .as_mut()
            .unwrap()
            .relations[0]
            .sumcheck
            .round_polys[0][0] = bad.claim_proof.as_ref().unwrap().table.as_ref().unwrap()
            .relations[0]
            .sumcheck
            .round_polys[0][0]
            + F2_128::from(1u64);
        assert!(verify_native_unified(&statement, &bad, 64).is_err());
        let mut bad = proof.clone();
        bad.claim_proof
            .as_mut()
            .unwrap()
            .table
            .as_mut()
            .unwrap()
            .relations[0]
            .sumcheck
            .claimed_sum = bad.claim_proof.as_ref().unwrap().table.as_ref().unwrap().relations[0]
            .sumcheck
            .claimed_sum
            + F2_128::from(1u64);
        assert!(verify_native_unified(&statement, &bad, 64).is_err());
        let mut bad = proof.clone();
        bad.claim_proof
            .as_mut()
            .unwrap()
            .table
            .as_mut()
            .unwrap()
            .relations[0]
            .opening
            .s_hat_v[0] = bad.claim_proof.as_ref().unwrap().table.as_ref().unwrap().relations[0]
            .opening
            .s_hat_v[0]
            + F2_128::from(1u64);
        assert!(verify_native_unified(&statement, &bad, 64).is_err());

        // Serialization round-trip keeps the table binding valid.
        let bytes = encode_unified_proof(&proof).unwrap();
        let decoded = decode_unified_proof(&bytes).unwrap();
        verify_native_unified(&statement, &decoded, 64).unwrap();
    }

    #[test]
    fn trace_digest_binds_rows_and_configuration() {
        let trace = execute(&program(), config()).unwrap();
        let digest = trace_digest(&trace);
        assert_eq!(digest, trace_digest(&trace));

        let mut changed = trace.clone();
        changed.rows[0].rd_val ^= 1;
        assert_ne!(digest, trace_digest(&changed));

        let mut changed = trace.clone();
        changed.rows[1].rs1_val ^= 1;
        assert_ne!(digest, trace_digest(&changed));

        let mut changed = trace.clone();
        changed.config.max_cycles += 1;
        assert_ne!(digest, trace_digest(&changed));

        let mut changed = trace.clone();
        changed.halted = false;
        assert_ne!(digest, trace_digest(&changed));
    }

    #[test]
    fn trace_statistics_match_the_merged_cpu_system() {
        let trace = execute(&program(), config()).unwrap();
        let stats = trace_cpu_stats(&trace, 64).unwrap();
        let (system, witness) = merged_cpu_system(&trace, 64).unwrap();
        assert_eq!(stats.rows.len(), trace.rows.len());
        assert_eq!(stats.variables, system.num_vars);
        assert_eq!(stats.constraints, system.constraints.len());
        assert_eq!(witness.len(), system.num_vars);
        assert!(stats
            .rows
            .iter()
            .any(|row| row.op == "addi" && row.constraints > 0));

        let proof = prove_unified_trace(&trace, 64).unwrap();
        let sizes = unified_proof_sizes(&proof).unwrap();
        let encoded = encode_unified_proof(&proof).unwrap();
        assert!(sizes.cpu > 0 && sizes.access > 0);
        assert!(sizes.total() <= encoded.len());
    }

    #[test]
    fn unified_trace_merges_gated_cpu_claims() {
        use magnetar_spec::{Instruction, Op};

        let program = ProgramImage::new(
            0x1000,
            vec![
                Instruction {
                    op: Op::Add,
                    rd: 1,
                    rs1: 0,
                    rs2: 0,
                    imm: 0,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Add,
                    rd: 2,
                    rs1: 1,
                    rs2: 0,
                    imm: 0,
                    shamt: 0,
                }
                .encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        );
        let trace = execute(&program, config()).unwrap();
        let proof = prove_unified_trace(&trace, 64).unwrap();
        assert!(proof.gated.is_some());
        assert!(
            proof.commitment.tables.len()
                >= 7 + usize::from(proof.shout.is_some())
                    + usize::from(proof.shift_router.is_some())
                    + usize::from(proof.store_router.is_some())
        );
        verify_unified_trace(&trace, &proof, 64).unwrap();
    }

    #[test]
    fn unified_amo_bundle_round_trips() {
        use magnetar_executor::execute;
        use magnetar_spec::{Instruction, MachineConfig, Op, ProgramImage};

        let program = ProgramImage::new(
            0x1000,
            vec![
                Instruction {
                    op: Op::Lui,
                    rd: 4,
                    rs1: 0,
                    rs2: 0,
                    imm: 0x1000_0000,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Addi,
                    rd: 1,
                    rs1: 0,
                    rs2: 0,
                    imm: 10,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Sd,
                    rd: 0,
                    rs1: 4,
                    rs2: 1,
                    imm: 0,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Addi,
                    rd: 2,
                    rs1: 0,
                    rs2: 0,
                    imm: 5,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::AmoaddD,
                    rd: 3,
                    rs1: 4,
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
                ram_size: 0x100,
                stack_top: 0x1000_0080,
                max_cycles: 100,
            },
        )
        .unwrap();
        let proof = prove_unified_trace(&trace, 64).unwrap();
        assert!(proof.amo.is_some());
        verify_unified_trace(&trace, &proof, 64).unwrap();
    }

    #[test]
    fn unified_lr_sc_bundle_round_trips() {
        use magnetar_executor::execute;
        use magnetar_spec::{Instruction, MachineConfig, Op, ProgramImage};

        let program = ProgramImage::new(
            0x1000,
            vec![
                Instruction {
                    op: Op::Lui,
                    rd: 4,
                    rs1: 0,
                    rs2: 0,
                    imm: 0x1000_0000,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Addi,
                    rd: 1,
                    rs1: 0,
                    rs2: 0,
                    imm: 7,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Sd,
                    rd: 0,
                    rs1: 4,
                    rs2: 1,
                    imm: 0,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::LrD,
                    rd: 2,
                    rs1: 4,
                    rs2: 0,
                    imm: 0,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Addi,
                    rd: 3,
                    rs1: 0,
                    rs2: 0,
                    imm: 9,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::ScD,
                    rd: 5,
                    rs1: 4,
                    rs2: 3,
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
                ram_size: 0x100,
                stack_top: 0x1000_0080,
                max_cycles: 100,
            },
        )
        .unwrap();
        let proof = prove_unified_trace(&trace, 64).unwrap();
        let amo = proof.amo.as_ref().expect("LR/SC bundle");
        assert!(amo.lr.is_some());
        assert!(amo.sc.is_some());
        verify_unified_trace(&trace, &proof, 64).unwrap();
    }

    #[test]
    fn unified_amo_lr_sc_bundle_round_trips() {
        use magnetar_executor::execute;
        use magnetar_spec::{Instruction, MachineConfig, Op, ProgramImage};

        let program = ProgramImage::new(
            0x1000,
            vec![
                Instruction {
                    op: Op::Lui,
                    rd: 4,
                    rs1: 0,
                    rs2: 0,
                    imm: 0x1000_0000,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Addi,
                    rd: 1,
                    rs1: 0,
                    rs2: 0,
                    imm: 10,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Sd,
                    rd: 0,
                    rs1: 4,
                    rs2: 1,
                    imm: 0,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Addi,
                    rd: 2,
                    rs1: 0,
                    rs2: 0,
                    imm: 5,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::AmoaddD,
                    rd: 3,
                    rs1: 4,
                    rs2: 2,
                    imm: 0,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::LrD,
                    rd: 6,
                    rs1: 4,
                    rs2: 0,
                    imm: 0,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Addi,
                    rd: 7,
                    rs1: 0,
                    rs2: 0,
                    imm: 9,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::ScD,
                    rd: 8,
                    rs1: 4,
                    rs2: 7,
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
                ram_size: 0x100,
                stack_top: 0x1000_0080,
                max_cycles: 100,
            },
        )
        .unwrap();
        let proof = prove_unified_trace(&trace, 64).unwrap();
        let amo = proof.amo.as_ref().expect("AMO bundle");
        assert!(amo.add.is_some());
        assert!(amo.lr.is_some());
        assert!(amo.sc.is_some());
        verify_unified_trace(&trace, &proof, 64).unwrap();
        let bundle = crate::protocol::ProofBundle::from_unified(&proof);
        let restored = bundle.into_unified().unwrap();
        verify_unified_trace(&trace, &restored, 64).unwrap();
    }

    #[test]
    fn unified_branch_round_trips() {
        use magnetar_executor::execute;
        use magnetar_spec::{Instruction, MachineConfig, Op, ProgramImage};

        let program = ProgramImage::new(
            0x1000,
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
                    op: Op::Beq,
                    rd: 0,
                    rs1: 0,
                    rs2: 0,
                    imm: 4,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Addi,
                    rd: 2,
                    rs1: 0,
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
        let proof = prove_unified_trace(&trace, 64).unwrap();
        verify_unified_trace(&trace, &proof, 64).unwrap();
    }

    #[test]
    fn unified_mul_div_round_trips() {
        use magnetar_executor::execute;
        use magnetar_spec::{Instruction, MachineConfig, Op, ProgramImage};

        let mul_program = ProgramImage::new(
            0x1000,
            vec![
                Instruction {
                    op: Op::Addi,
                    rd: 1,
                    rs1: 0,
                    rs2: 0,
                    imm: 6,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Mul,
                    rd: 2,
                    rs1: 1,
                    rs2: 1,
                    imm: 0,
                    shamt: 0,
                }
                .encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        );
        let div_program = ProgramImage::new(
            0x1000,
            vec![
                Instruction {
                    op: Op::Addi,
                    rd: 1,
                    rs1: 0,
                    rs2: 0,
                    imm: 17,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Addi,
                    rd: 2,
                    rs1: 0,
                    rs2: 0,
                    imm: 5,
                    shamt: 0,
                }
                .encode(),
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
        for program in [mul_program, div_program] {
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
            let proof = prove_unified_trace(&trace, 64).unwrap();
            verify_unified_trace(&trace, &proof, 64).unwrap();
        }
    }

    #[test]
    fn unified_jal_round_trips() {
        use magnetar_executor::execute;
        use magnetar_spec::{Instruction, MachineConfig, Op, ProgramImage};

        let program = ProgramImage::new(
            0x1000,
            vec![
                Instruction {
                    op: Op::Jal,
                    rd: 1,
                    rs1: 0,
                    rs2: 0,
                    imm: 4,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Addi,
                    rd: 2,
                    rs1: 0,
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
        let proof = prove_unified_trace(&trace, 64).unwrap();
        verify_unified_trace(&trace, &proof, 64).unwrap();
    }

    #[test]
    fn unified_auipc_round_trips() {
        use magnetar_executor::execute;
        use magnetar_spec::{Instruction, MachineConfig, Op, ProgramImage};

        let program = ProgramImage::new(
            0x1000,
            vec![
                Instruction {
                    op: Op::Auipc,
                    rd: 1,
                    rs1: 0,
                    rs2: 0,
                    imm: 0x1000,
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
        let proof = prove_unified_trace(&trace, 64).unwrap();
        verify_unified_trace(&trace, &proof, 64).unwrap();
    }

    #[test]
    fn unified_jalr_round_trips() {
        use magnetar_executor::execute;
        use magnetar_spec::{Instruction, MachineConfig, Op, ProgramImage};

        let program = ProgramImage::new(
            0x1000,
            vec![
                Instruction {
                    op: Op::Lui,
                    rd: 1,
                    rs1: 0,
                    rs2: 0,
                    imm: 0x1000,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Jalr,
                    rd: 2,
                    rs1: 1,
                    rs2: 0,
                    imm: 8,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Addi,
                    rd: 3,
                    rs1: 0,
                    rs2: 0,
                    imm: 1,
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
        let proof = prove_unified_trace(&trace, 64).unwrap();
        verify_unified_trace(&trace, &proof, 64).unwrap();
    }

    #[test]
    fn revealed_unified_proof_round_trips() {
        use magnetar_spec::{Instruction, Op};

        let program = ProgramImage::new(
            0x1000,
            vec![
                Instruction {
                    op: Op::Add,
                    rd: 1,
                    rs1: 0,
                    rs2: 0,
                    imm: 0,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Xor,
                    rd: 2,
                    rs1: 1,
                    rs2: 0,
                    imm: 0,
                    shamt: 0,
                }
                .encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        );
        let trace = execute(&program, config()).unwrap();
        let proof = prove_unified_revealed(&trace, 64).unwrap();
        assert!(proof.opening.is_none());
        verify_unified_trace(&trace, &proof, 64).unwrap();
        let mut tampered = proof;
        tampered.commitment.tables[0].num_columns += 1;
        assert!(verify_unified_trace(&trace, &tampered, 64).is_err());
    }

    #[test]
    fn unified_trace_proof_merges_row_constraints() {
        use magnetar_spec::{Instruction, Op};

        let instruction = |op: Op, rd: u8, rs1: u8, rs2: u8, imm: i64| Instruction {
            op,
            rd,
            rs1,
            rs2,
            imm,
            shamt: 0,
        };
        let program = ProgramImage::new(
            0x1000,
            vec![
                instruction(Op::Addi, 1, 0, 0, 5).encode(),
                instruction(Op::Addi, 2, 0, 0, 7).encode(),
                instruction(Op::Add, 3, 1, 2, 0).encode(),
                instruction(Op::Mul, 4, 1, 2, 0).encode(),
                Instruction::new(Op::Fence).encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        );
        let trace = execute(&program, config()).unwrap();
        assert_eq!(trace.final_state.reg(3), 12);
        assert_eq!(trace.final_state.reg(4), 35);

        let proof = prove_unified_trace(&trace, 64).unwrap();
        assert!(proof.amo.is_none());
        assert!(proof.access.ram.opening.is_none());
        assert!(
            proof.commitment.tables.len()
                >= 6 + usize::from(proof.gated.is_some())
                    + usize::from(proof.shout.is_some())
                    + usize::from(proof.shift_router.is_some())
                    + usize::from(proof.store_router.is_some())
        );
        verify_unified_trace(&trace, &proof, 64).unwrap();

        let statement = Statement {
            program_hash: program_hash(&program),
            rom: trace.rom.clone(),
            trace_commitment: trace_digest(&trace),
            trace_claim_root: crate::claim_table::statement_claim_root(&trace),
            access_statement_digest: statement_access_digest(&trace),
            config: config(),
            initial_state: trace.initial_state.clone(),
            initial_ram: trace.initial_ram.clone(),
            final_state: trace.final_state.clone(),
            trace_len: trace.rows.len() as u64,
            output: trace.io_output.clone(),
            input: trace.io_input.clone(),
            halted: trace.halted,
            exit_code: trace.exit_code,
        };
        verify_unified_trace_statement(&statement, &trace, &proof, 64).unwrap();
        verify_unified_trace_statement(&statement, &trace, &proof, 64).unwrap();

        let bytes = encode_unified_proof(&proof).unwrap();
        assert!(!bytes.is_empty());
        let decoded = decode_unified_proof(&bytes).unwrap();
        verify_unified_trace_statement(&statement, &trace, &decoded, 64).unwrap();
        assert!(decode_unified_proof(&bytes[..bytes.len() / 2]).is_err());

        let mut wrong_length = statement.clone();
        wrong_length.trace_len += 1;
        assert!(verify_unified_trace_statement(&wrong_length, &trace, &proof, 64).is_err());
        let mut wrong_commitment = statement.clone();
        wrong_commitment.trace_commitment[0] ^= 1;
        assert!(verify_unified_trace_statement(&wrong_commitment, &trace, &proof, 64).is_err());
        let mut wrong_program = statement.clone();
        wrong_program.program_hash[0] ^= 1;
        assert!(verify_unified_trace_statement(&wrong_program, &trace, &proof, 64).is_err());
        assert!(verify_unified_trace_statement(&wrong_program, &trace, &proof, 64).is_err());
        let mut wrong_ram = statement.clone();
        wrong_ram.initial_ram[0] ^= 1;
        assert!(verify_unified_trace_statement(&wrong_ram, &trace, &proof, 64).is_err());
        assert!(verify_unified_trace_statement(&wrong_ram, &trace, &proof, 64).is_err());
        let mut wrong_state = statement;
        wrong_state.final_state.pc += 4;
        assert!(verify_unified_trace_statement(&wrong_state, &trace, &proof, 64).is_err());

        let mut tampered = proof.clone();
        if let Some(cpu) = tampered.cpu.as_mut() {
            cpu.segments[0].value = cpu.segments[0].value + F2_128::from(1u64);
            assert!(verify_unified_trace(&trace, &tampered, 64).is_err());
        } else {
            assert!(tampered.gated.is_some());
        }

        let mut tampered = proof.clone();
        tampered.access.ram.read.initial.rounds[0][0] =
            tampered.access.ram.read.initial.rounds[0][0] + F2_128::from(1u64);
        assert!(verify_unified_trace(&trace, &tampered, 64).is_err());

        let mut broken = trace.clone();
        broken.rows[2].rd_val = 99;
        assert!(verify_unified_trace(&broken, &proof, 64).is_err());

        let mut broken_rom = trace;
        broken_rom.rom[0] ^= 1;
        assert!(verify_unified_trace(&broken_rom, &proof, 64).is_err());
    }

    #[test]
    fn trace_proof_covers_low_multiplication() {
        use magnetar_spec::{Instruction, Op};

        let instruction = |op: Op, rd: u8, rs1: u8, rs2: u8, imm: i64| Instruction {
            op,
            rd,
            rs1,
            rs2,
            imm,
            shamt: 0,
        };
        let program = ProgramImage::new(
            0x1000,
            vec![
                instruction(Op::Addi, 1, 0, 0, 13).encode(),
                instruction(Op::Addi, 2, 0, 0, 11).encode(),
                instruction(Op::Mul, 3, 1, 2, 0).encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        );
        let trace = execute(&program, config()).unwrap();
        assert_eq!(trace.final_state.reg(3), 143);

        let proof = prove_trace_proof(&trace, 64).unwrap();
        assert!(matches!(proof.rows[2], RowCpuProof::Mul(_)));
        verify_trace_proof(&trace, &proof, 64).unwrap();

        let mut tampered = proof;
        if let RowCpuProof::Mul(spartan) = &mut tampered.rows[2] {
            spartan.vw = spartan.vw + F2_128::from(1u64);
        }
        assert!(verify_trace_proof(&trace, &tampered, 64).is_err());
    }

    #[test]
    fn trace_proof_covers_high_multiplication() {
        use magnetar_spec::{Instruction, Op};

        let instruction = |op: Op, rd: u8, rs1: u8, rs2: u8, imm: i64| Instruction {
            op,
            rd,
            rs1,
            rs2,
            imm,
            shamt: 0,
        };
        let program = ProgramImage::new(
            0x1000,
            vec![
                instruction(Op::Addi, 1, 0, 0, -7).encode(),
                instruction(Op::Addi, 2, 0, 0, 2).encode(),
                instruction(Op::Mulh, 3, 1, 2, 0).encode(),
                instruction(Op::Mulhsu, 4, 1, 2, 0).encode(),
                instruction(Op::Mulhu, 5, 1, 2, 0).encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        );
        let trace = execute(&program, config()).unwrap();
        assert_eq!(trace.final_state.reg(3), u64::MAX);
        assert_eq!(trace.final_state.reg(4), u64::MAX);
        assert_eq!(trace.final_state.reg(5), 1);

        let proof = prove_trace_proof(&trace, 64).unwrap();
        assert!(matches!(proof.rows[2], RowCpuProof::Mulh(_)));
        assert!(matches!(proof.rows[3], RowCpuProof::Mulhsu(_)));
        assert!(matches!(proof.rows[4], RowCpuProof::Mulhu(_)));
        verify_trace_proof(&trace, &proof, 64).unwrap();

        let bytes = encode_trace_proof(&proof).unwrap();
        let decoded = decode_trace_proof(&bytes).unwrap();
        verify_trace_proof(&trace, &decoded, 64).unwrap();
        assert!(decode_trace_proof(&bytes[..bytes.len() / 2]).is_err());

        let mut wrong_rom = trace.clone();
        wrong_rom.rom[0] ^= 1;
        assert!(verify_trace_proof(&wrong_rom, &proof, 64).is_err());

        let mut tampered = proof;
        if let RowCpuProof::Mulh(spartan) = &mut tampered.rows[2] {
            spartan.vw = spartan.vw + F2_128::from(1u64);
        }
        assert!(verify_trace_proof(&trace, &tampered, 64).is_err());
    }

    #[test]
    fn trace_proof_covers_atomic_read_modify_write() {
        use magnetar_spec::{Instruction, Op};

        let instruction = |op: Op, rd: u8, rs1: u8, rs2: u8, imm: i64, shamt: u8| Instruction {
            op,
            rd,
            rs1,
            rs2,
            imm,
            shamt,
        };
        let program = ProgramImage::new(
            0x1000,
            vec![
                instruction(Op::Lui, 4, 0, 0, 0x1000_0000, 0).encode(),
                instruction(Op::Lui, 1, 0, 0, 0x8000_0000, 0).encode(),
                instruction(Op::Sd, 0, 4, 1, 0, 0).encode(),
                instruction(Op::Addi, 2, 0, 0, 7, 0).encode(),
                instruction(Op::AmoswapW, 3, 4, 2, 0, 0).encode(),
                instruction(Op::Addi, 1, 0, 0, 10, 0).encode(),
                instruction(Op::Sd, 0, 4, 1, 0, 0).encode(),
                instruction(Op::Addi, 2, 0, 0, 5, 0).encode(),
                instruction(Op::AmoaddD, 5, 4, 2, 0, 0).encode(),
                instruction(Op::AmoxorD, 6, 4, 2, 0, 0).encode(),
                instruction(Op::AmoandD, 7, 4, 2, 0, 0).encode(),
                instruction(Op::AmoorD, 8, 4, 2, 0, 0).encode(),
                instruction(Op::Addi, 2, 0, 0, -1, 0).encode(),
                instruction(Op::AmomaxD, 9, 4, 2, 0, 0).encode(),
                instruction(Op::AmominD, 10, 4, 2, 0, 0).encode(),
                instruction(Op::Addi, 2, 0, 0, 5, 0).encode(),
                instruction(Op::AmomaxuD, 11, 4, 2, 0, 0).encode(),
                instruction(Op::AmominuD, 12, 4, 2, 0, 0).encode(),
                instruction(Op::Ld, 13, 4, 0, 0, 0).encode(),
                instruction(Op::Ecall, 0, 0, 0, 0, 0).encode(),
            ],
        );
        let trace = execute(&program, config()).unwrap();
        assert_eq!(trace.final_state.reg(3), 0xffff_ffff_8000_0000);
        assert_eq!(trace.final_state.reg(5), 10);
        assert_eq!(trace.final_state.reg(6), 15);
        assert_eq!(trace.final_state.reg(7), 10);
        assert_eq!(trace.final_state.reg(8), 0);
        assert_eq!(trace.final_state.reg(9), 5);
        assert_eq!(trace.final_state.reg(10), 5);
        assert_eq!(trace.final_state.reg(11), u64::MAX);
        assert_eq!(trace.final_state.reg(12), u64::MAX);
        assert_eq!(trace.final_state.reg(13), 5);

        for (index, row) in trace.rows.iter().enumerate() {
            if let Some((system, witness)) = row_cpu_relation(row, 8).unwrap() {
                system.check(&witness).unwrap_or_else(|error| {
                    panic!("row {index} {}: {error}", row.instruction.op.name())
                });
            }
        }

        let unified = prove_unified_trace(&trace, 64).unwrap();
        verify_unified_trace(&trace, &unified, 64).unwrap();
        let mut tampered = unified;
        if let Some(gated) = tampered.gated.as_mut() {
            gated.proof.segments[0].value = gated.proof.segments[0].value + F2_128::from(1u64);
        } else {
            tampered.cpu.as_mut().unwrap().segments[0].value =
                tampered.cpu.as_mut().unwrap().segments[0].value + F2_128::from(1u64);
        }
        assert!(verify_unified_trace(&trace, &tampered, 64).is_err());
    }

    #[test]
    fn trace_proof_covers_lr_sign_extension() {
        use magnetar_spec::{Instruction, Op};

        let instruction = |op: Op, rd: u8, rs1: u8, rs2: u8, imm: i64| Instruction {
            op,
            rd,
            rs1,
            rs2,
            imm,
            shamt: 0,
        };
        let program = ProgramImage::new(
            0x1000,
            vec![
                instruction(Op::Lui, 4, 0, 0, 0x1000_0000).encode(),
                instruction(Op::Addi, 1, 0, 0, -1).encode(),
                instruction(Op::Sd, 0, 4, 1, 0).encode(),
                instruction(Op::LrW, 2, 4, 0, 0).encode(),
                instruction(Op::Ecall, 0, 0, 0, 0).encode(),
            ],
        );
        let trace = execute(&program, config()).unwrap();
        assert_eq!(trace.final_state.reg(2), u64::MAX);

        let proof = prove_trace_proof(&trace, 64).unwrap();
        assert!(matches!(proof.rows[3], RowCpuProof::Load(_)));
        verify_trace_proof(&trace, &proof, 64).unwrap();
    }

    #[test]
    fn per_row_trace_proof_covers_atomic_operation() {
        use magnetar_spec::{Instruction, Op};

        let instruction = |op: Op, rd: u8, rs1: u8, rs2: u8, imm: i64| Instruction {
            op,
            rd,
            rs1,
            rs2,
            imm,
            shamt: 0,
        };
        let program = ProgramImage::new(
            0x1000,
            vec![
                instruction(Op::Lui, 4, 0, 0, 0x1000_0000).encode(),
                instruction(Op::Addi, 1, 0, 0, 10).encode(),
                instruction(Op::Sd, 0, 4, 1, 0).encode(),
                instruction(Op::Addi, 2, 0, 0, 5).encode(),
                instruction(Op::AmoaddD, 3, 4, 2, 0).encode(),
                instruction(Op::Ecall, 0, 0, 0, 0).encode(),
            ],
        );
        let trace = execute(&program, config()).unwrap();
        assert_eq!(trace.final_state.reg(3), 10);

        let proof = prove_trace_proof(&trace, 64).unwrap();
        assert!(matches!(proof.rows[4], RowCpuProof::Amo(_)));
        verify_trace_proof(&trace, &proof, 64).unwrap();

        let mut tampered = proof;
        if let RowCpuProof::Amo(spartan) = &mut tampered.rows[4] {
            spartan.vw = spartan.vw + F2_128::from(1u64);
        }
        assert!(verify_trace_proof(&trace, &tampered, 64).is_err());
    }

    #[test]
    fn trace_proof_covers_lr_sc_reservations() {
        use magnetar_spec::{Instruction, Op};

        let instruction = |op: Op, rd: u8, rs1: u8, rs2: u8, imm: i64| Instruction {
            op,
            rd,
            rs1,
            rs2,
            imm,
            shamt: 0,
        };
        let program = ProgramImage::new(
            0x1000,
            vec![
                instruction(Op::Lui, 4, 0, 0, 0x1000_0000).encode(),
                instruction(Op::Addi, 1, 0, 0, 10).encode(),
                instruction(Op::Sd, 0, 4, 1, 0).encode(),
                instruction(Op::LrD, 3, 4, 0, 0).encode(),
                instruction(Op::Addi, 2, 0, 0, 20).encode(),
                instruction(Op::ScD, 5, 4, 2, 0).encode(),
                instruction(Op::Ecall, 0, 0, 0, 0).encode(),
            ],
        );
        let trace = execute(&program, config()).unwrap();
        assert_eq!(trace.final_state.reg(3), 10);
        assert_eq!(trace.final_state.reg(5), 0);
        assert_eq!(trace.rows[3].reservation_after, Some(0x1000_0000));
        assert_eq!(trace.rows[5].reservation_before, Some(0x1000_0000));
        assert_eq!(trace.rows[5].reservation_after, None);

        let proof = prove_trace_proof(&trace, 64).unwrap();
        assert!(matches!(proof.rows[3], RowCpuProof::Load(_)));
        assert!(matches!(proof.rows[5], RowCpuProof::Store(_)));
        verify_trace_proof(&trace, &proof, 64).unwrap();

        let mut broken_reservation = trace.clone();
        broken_reservation.rows[3].reservation_after = None;
        assert!(verify_trace_proof(&broken_reservation, &proof, 64).is_err());

        let failed_program = ProgramImage::new(
            0x1000,
            vec![
                instruction(Op::Lui, 4, 0, 0, 0x1000_0000).encode(),
                instruction(Op::Addi, 1, 0, 0, 10).encode(),
                instruction(Op::Sd, 0, 4, 1, 0).encode(),
                instruction(Op::LrD, 3, 4, 0, 0).encode(),
                instruction(Op::Addi, 2, 0, 0, 20).encode(),
                instruction(Op::Addi, 6, 4, 0, 8).encode(),
                instruction(Op::ScD, 5, 6, 2, 0).encode(),
                instruction(Op::Ecall, 0, 0, 0, 0).encode(),
            ],
        );
        let failed_trace = execute(&failed_program, config()).unwrap();
        assert_eq!(failed_trace.final_state.reg(5), 1);
        assert!(failed_trace.rows[6].mem.is_none());
        assert_eq!(failed_trace.rows[6].reservation_after, None);

        let failed_proof = prove_trace_proof(&failed_trace, 64).unwrap();
        assert!(matches!(failed_proof.rows[6], RowCpuProof::Skip));
        verify_trace_proof(&failed_trace, &failed_proof, 64).unwrap();
    }

    #[test]
    fn trace_proof_binds_immediate_shift_amounts() {
        use magnetar_spec::{Instruction, Op};

        let instruction = |op: Op, rd: u8, rs1: u8, rs2: u8, imm: i64, shamt: u8| Instruction {
            op,
            rd,
            rs1,
            rs2,
            imm,
            shamt,
        };
        let program = ProgramImage::new(
            0x1000,
            vec![
                instruction(Op::Addi, 1, 0, 0, 1, 0).encode(),
                instruction(Op::Slli, 2, 1, 0, 0, 7).encode(),
                instruction(Op::Srli, 3, 2, 0, 0, 3).encode(),
                instruction(Op::Addi, 4, 0, 0, -128, 0).encode(),
                instruction(Op::Srai, 5, 4, 0, 0, 1).encode(),
                instruction(Op::Ecall, 0, 0, 0, 0, 0).encode(),
            ],
        );
        let trace = execute(&program, config()).unwrap();
        assert_eq!(trace.final_state.reg(2), 128);
        assert_eq!(trace.final_state.reg(3), 16);
        assert_eq!(trace.final_state.reg(5), (-64i64) as u64);

        let proof = prove_trace_proof(&trace, 64).unwrap();
        verify_trace_proof(&trace, &proof, 64).unwrap();
    }

    #[test]
    fn row_relations_support_full_width_m_operations() {
        use magnetar_spec::{Instruction, Op};

        let instruction = |op: Op, rd: u8, rs1: u8, rs2: u8, imm: i64| Instruction {
            op,
            rd,
            rs1,
            rs2,
            imm,
            shamt: 0,
        };
        let program = ProgramImage::new(
            0x1000,
            vec![
                instruction(Op::Addi, 1, 0, 0, -7).encode(),
                instruction(Op::Addi, 2, 0, 0, 2).encode(),
                instruction(Op::Mul, 3, 1, 2, 0).encode(),
                instruction(Op::Mulh, 4, 1, 2, 0).encode(),
                instruction(Op::Mulhsu, 5, 1, 2, 0).encode(),
                instruction(Op::Mulhu, 6, 1, 2, 0).encode(),
                instruction(Op::Div, 7, 1, 2, 0).encode(),
                instruction(Op::Rem, 8, 1, 2, 0).encode(),
                instruction(Op::Divu, 9, 1, 2, 0).encode(),
                instruction(Op::Remu, 10, 1, 2, 0).encode(),
                instruction(Op::Ecall, 0, 0, 0, 0).encode(),
            ],
        );
        let trace = execute(&program, config()).unwrap();

        for (index, row) in trace.rows.iter().enumerate() {
            if let Some((system, witness)) = row_cpu_relation(row, 64).unwrap() {
                system.check(&witness).unwrap_or_else(|error| {
                    panic!("row {index} {}: {error}", row.instruction.op.name())
                });
            }
        }
    }

    #[test]
    fn trace_proof_covers_compressed_instructions() {
        // c.li x1, 5; c.addi x1, x1, 3; c.ebreak
        let program = ProgramImage::new(0x1000, vec![0x008d_4095, 0x0000_9002]);
        let outcome = ReferencePipeline::run(&program, config(), 2).unwrap();
        assert_eq!(outcome.trace.len(), 3);
        assert_eq!(outcome.trace.final_state.reg(1), 8);
        assert_eq!(outcome.trace.rows[0].instruction_len, 2);
        assert_eq!(outcome.trace.rows[1].pc, 0x1002);
        assert_eq!(outcome.trace.rows[2].pc, 0x1004);
        assert!(outcome.trace.halted);

        let proof = prove_unified_trace(&outcome.trace, 64).unwrap();
        verify_unified_trace(&outcome.trace, &proof, 64).unwrap();
        verify_unified_trace_statement(&outcome.statement, &outcome.trace, &proof, 64).unwrap();
    }

    #[test]
    fn trace_proof_covers_compressed_branches() {
        // c.li x8, 0; c.beqz x8, +4; c.ebreak (at both fallthrough and target)
        let program = ProgramImage::new(0x1000, vec![0xc011_4481, 0x9002_9002]);
        let outcome = ReferencePipeline::run(&program, config(), 2).unwrap();
        assert_eq!(outcome.trace.len(), 3);
        assert_eq!(outcome.trace.rows[1].next_pc, 0x1006);
        assert_eq!(outcome.trace.final_state.pc, 0x1006);
        assert!(outcome.trace.halted);

        let proof = prove_unified_trace(&outcome.trace, 64).unwrap();
        verify_unified_trace(&outcome.trace, &proof, 64).unwrap();
    }

    #[test]
    fn trace_proof_covers_compressed_jalr_link() {
        let lui = Instruction {
            op: Op::Lui,
            rd: 5,
            rs1: 0,
            rs2: 0,
            imm: 0x1000,
            shamt: 0,
        }
        .encode();
        let addi = Instruction {
            op: Op::Addi,
            rd: 5,
            rs1: 5,
            rs2: 0,
            imm: 10,
            shamt: 0,
        }
        .encode();
        // lui x5; addi x5,x5,10; c.jalr x5; c.ebreak (target)
        let program = ProgramImage::new(0x1000, vec![lui, addi, 0x9002_9282]);
        let outcome = ReferencePipeline::run(&program, config(), 2).unwrap();
        assert_eq!(outcome.trace.len(), 4);
        assert_eq!(outcome.trace.final_state.reg(1), 0x100a);
        assert_eq!(outcome.trace.final_state.pc, 0x100a);

        for (index, row) in outcome.trace.rows.iter().enumerate() {
            if let Some((system, witness)) = row_cpu_relation(row, 64).unwrap() {
                system.check(&witness).unwrap_or_else(|error| {
                    panic!("row {index} {}: {error}", row.instruction.op.name())
                });
            }
        }

        let proof = prove_unified_trace(&outcome.trace, 64).unwrap();
        verify_unified_trace(&outcome.trace, &proof, 64).unwrap();
    }

    #[test]
    fn trace_proof_covers_compressed_memory_operations() {
        let lui = Instruction {
            op: Op::Lui,
            rd: 9,
            rs1: 0,
            rs2: 0,
            imm: 0x1000_0000,
            shamt: 0,
        }
        .encode();
        // lui x9; c.li x8,10; c.sw x8,0(x9); c.lw x10,0(x9); c.ebreak
        let program = ProgramImage::new(0x1000, vec![lui, 0xc080_4429, 0x9002_4088]);
        let outcome = ReferencePipeline::run(&program, config(), 2).unwrap();
        assert_eq!(outcome.trace.len(), 5);
        assert_eq!(outcome.trace.final_state.reg(10), 10);
        assert_eq!(outcome.trace.memory_writes().count(), 1);
        assert_eq!(outcome.trace.memory_reads().count(), 1);

        let proof = prove_unified_trace(&outcome.trace, 64).unwrap();
        verify_unified_trace(&outcome.trace, &proof, 64).unwrap();
    }

    #[test]
    fn trace_proof_covers_word_operations() {
        use magnetar_spec::{Instruction, Op};

        let instruction = |op: Op, rd: u8, rs1: u8, rs2: u8, imm: i64, shamt: u8| Instruction {
            op,
            rd,
            rs1,
            rs2,
            imm,
            shamt,
        };
        let program = ProgramImage::new(
            0x1000,
            vec![
                instruction(Op::Addi, 1, 0, 0, -1, 0).encode(),
                instruction(Op::Addi, 2, 0, 0, 1, 0).encode(),
                instruction(Op::Addw, 3, 1, 2, 0, 0).encode(),
                instruction(Op::Subw, 4, 2, 1, 0, 0).encode(),
                instruction(Op::Sllw, 5, 1, 2, 0, 0).encode(),
                instruction(Op::Srlw, 6, 1, 2, 0, 0).encode(),
                instruction(Op::Sraw, 7, 1, 2, 0, 0).encode(),
                instruction(Op::Addiw, 8, 1, 0, 2, 0).encode(),
                instruction(Op::Slliw, 9, 1, 0, 0, 1).encode(),
                instruction(Op::Srliw, 10, 1, 0, 0, 1).encode(),
                instruction(Op::Sraiw, 11, 1, 0, 0, 1).encode(),
                instruction(Op::Ecall, 0, 0, 0, 0, 0).encode(),
            ],
        );
        let trace = execute(&program, config()).unwrap();
        assert_eq!(trace.final_state.reg(3), 0);
        assert_eq!(trace.final_state.reg(4), 2);
        assert_eq!(trace.final_state.reg(5), (-2i64) as u64);
        assert_eq!(trace.final_state.reg(6), 0x7fff_ffff);
        assert_eq!(trace.final_state.reg(7), u64::MAX);
        assert_eq!(trace.final_state.reg(8), 1);
        assert_eq!(trace.final_state.reg(9), (-2i64) as u64);
        assert_eq!(trace.final_state.reg(10), 0x7fff_ffff);
        assert_eq!(trace.final_state.reg(11), u64::MAX);

        let proof = prove_trace_proof(&trace, 64).unwrap();
        for index in 2..=10 {
            assert!(matches!(proof.rows[index], RowCpuProof::W(_)));
        }
        verify_trace_proof(&trace, &proof, 64).unwrap();
    }

    #[test]
    fn trace_proof_covers_unsigned_division() {
        use magnetar_spec::{Instruction, Op};

        let instruction = |op: Op, rd: u8, rs1: u8, rs2: u8, imm: i64| Instruction {
            op,
            rd,
            rs1,
            rs2,
            imm,
            shamt: 0,
        };
        let program = ProgramImage::new(
            0x1000,
            vec![
                instruction(Op::Addi, 1, 0, 0, 100).encode(),
                instruction(Op::Addi, 2, 0, 0, 7).encode(),
                instruction(Op::Divu, 3, 1, 2, 0).encode(),
                instruction(Op::Remu, 4, 1, 2, 0).encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        );
        let trace = execute(&program, config()).unwrap();
        assert_eq!(trace.final_state.reg(3), 14);
        assert_eq!(trace.final_state.reg(4), 2);

        let proof = prove_trace_proof(&trace, 64).unwrap();
        assert!(matches!(proof.rows[2], RowCpuProof::Divu(_)));
        assert!(matches!(proof.rows[3], RowCpuProof::Remu(_)));
        verify_trace_proof(&trace, &proof, 64).unwrap();

        let mut tampered = proof;
        if let RowCpuProof::Divu(spartan) = &mut tampered.rows[2] {
            spartan.vw = spartan.vw + F2_128::from(1u64);
        }
        assert!(verify_trace_proof(&trace, &tampered, 64).is_err());
    }

    #[test]
    fn chunked_trace_proof_carries_aux_claims() {
        use magnetar_spec::{Instruction, Op};

        let instruction = |op: Op, rd: u8, rs1: u8, rs2: u8, imm: i64| Instruction {
            op,
            rd,
            rs1,
            rs2,
            imm,
            shamt: 0,
        };
        let program = ProgramImage::new(
            0x1000,
            vec![
                instruction(Op::Addi, 1, 0, 0, 0x123).encode(),
                instruction(Op::Slli, 2, 1, 0, 8).encode(),
                instruction(Op::Lui, 3, 0, 0, 0x1000_0000).encode(),
                instruction(Op::Sd, 0, 3, 2, 0).encode(),
                instruction(Op::Sh, 0, 3, 1, 4).encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        );
        let trace = execute(&program, config()).unwrap();
        let proof = prove_chunked_trace(&trace, 64, 2).unwrap();
        let sizes = chunked_proof_sizes(&proof).unwrap();
        assert!(sizes.total() > 0 && sizes.access > 0 && sizes.cpu > 0);
        let aux = proof.aux.as_ref().expect("aux claims");
        assert!(aux.shout.is_some() && aux.shift_router.is_some() && aux.store_router.is_some());
        verify_chunked_trace(&trace, &proof, 64).unwrap();

        let mut tampered = proof;
        tampered
            .aux
            .as_mut()
            .unwrap()
            .store_router
            .as_mut()
            .unwrap()
            .rounds[0][0] = tampered
            .aux
            .as_ref()
            .unwrap()
            .store_router
            .as_ref()
            .unwrap()
            .rounds[0][0]
            + F2_128::from(1u64);
        assert!(verify_chunked_trace(&trace, &tampered, 64).is_err());
    }

    #[test]
    fn chunked_trace_proof_covers_reserved_updates() {
        use magnetar_spec::{Instruction, Op};

        let instruction = |op: Op, rd: u8, rs1: u8, rs2: u8, imm: i64| Instruction {
            op,
            rd,
            rs1,
            rs2,
            imm,
            shamt: 0,
        };
        let program = ProgramImage::new(
            0x1000,
            vec![
                instruction(Op::Lui, 4, 0, 0, 0x1000_0000).encode(),
                instruction(Op::Addi, 1, 0, 0, 10).encode(),
                instruction(Op::Sd, 0, 4, 1, 0).encode(),
                instruction(Op::LrD, 3, 4, 0, 0).encode(),
                instruction(Op::Addi, 2, 0, 0, 20).encode(),
                instruction(Op::ScD, 5, 4, 2, 0).encode(),
                instruction(Op::Ecall, 0, 0, 0, 0).encode(),
            ],
        );
        let trace = execute(&program, config()).unwrap();
        let proof = prove_chunked_trace(&trace, 64, 2).unwrap();
        assert_eq!(proof.chunks.len(), 4);
        verify_chunked_trace(&trace, &proof, 64).unwrap();
    }

    #[test]
    fn preprocess_expanded_falls_back_without_shifts() {
        let program = ProgramImage::new(
            0x1000,
            vec![
                Instruction {
                    op: Op::Addi,
                    rd: 1,
                    rs1: 0,
                    rs2: 0,
                    imm: 5,
                    shamt: 0,
                }
                .encode(),
                Instruction::new(Op::Ebreak).encode(),
            ],
        );
        let preprocessed = preprocess_expanded(&program, config()).unwrap();
        assert_eq!(preprocessed.config.entry, 0x1000);
        let trace = execute(&program, preprocessed.config.clone()).unwrap();
        assert_eq!(trace.final_state.reg(1), 5);
    }

    #[test]
    fn preprocess_expanded_uses_the_expanded_rom() {
        let program = ProgramImage::new(
            0x1000,
            vec![
                Instruction {
                    op: Op::Addi,
                    rd: 1,
                    rs1: 0,
                    rs2: 0,
                    imm: 0x234,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Addi,
                    rd: 2,
                    rs1: 0,
                    rs2: 0,
                    imm: 9,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Sll,
                    rd: 3,
                    rs1: 1,
                    rs2: 2,
                    imm: 0,
                    shamt: 0,
                }
                .encode(),
                Instruction::new(Op::Ebreak).encode(),
            ],
        );
        let outcome = ReferencePipeline::run_expanded(&program, config(), 2).unwrap();
        assert!(outcome.trace.rows.len() > 40);
        assert_eq!(outcome.statement.rom.len(), outcome.trace.rom.len());
        assert!(outcome.statement.rom.len() > program.rom.len());
        let preprocessed = preprocess_expanded(&program, config()).unwrap();
        assert_eq!(preprocessed.config.entry, 0x1000);
    }

    #[test]
    fn run_expanded_falls_back_without_shifts() {
        let program = ProgramImage::new(
            0x1000,
            vec![
                Instruction {
                    op: Op::Addi,
                    rd: 1,
                    rs1: 0,
                    rs2: 0,
                    imm: 5,
                    shamt: 0,
                }
                .encode(),
                Instruction::new(Op::Ebreak).encode(),
            ],
        );
        let outcome = ReferencePipeline::run_expanded(&program, config(), 2).unwrap();
        assert_eq!(outcome.trace.final_state.reg(1), 5);
        assert_eq!(outcome.statement.trace_len, 2);
    }

    #[test]
    fn cpu_backend_pcs_scale_with_system_size() {
        for (vars, rate, pow, fold) in [
            (8usize, 3usize, 18usize, 1usize),
            (512, 3, 21, 2),
            (1024, 3, 22, 2),
            (2048, 3, 22, 2),
            (4096, 4, 20, 3),
        ] {
            let system = magnetar_constraint::ConstraintSystem::new(vars);
            let pcs = ConstraintProofBackend::pcs_for(&system);
            assert_eq!(
                (pcs.log_inv_rate, pcs.pow_bits, pcs.log_folding_factor),
                (rate, pow, fold)
            );
        }
    }

    #[test]
    fn chunked_combined_opening_rejects_aux_tampering() {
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
                Instruction {
                    op: Op::Slli,
                    rd: 2,
                    rs1: 1,
                    rs2: 0,
                    imm: 0,
                    shamt: 3,
                }
                .encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        );
        let trace = execute(&program, config()).unwrap();
        let proof = prove_chunked_trace(&trace, 64, 2).unwrap();
        let mut tampered = proof;
        let aux = tampered.aux.as_mut().expect("aux claims");
        let shout = aux.shout.as_mut().expect("shout");
        let value = shout.rounds[0][0];
        shout.rounds[0][0] = value + F2_128::from(1u64);
        assert!(verify_chunked_trace(&trace, &tampered, 64).is_err());
    }

    #[test]
    fn chunked_shared_access_rejects_tampering() {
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
                Instruction {
                    op: Op::Slli,
                    rd: 2,
                    rs1: 1,
                    rs2: 0,
                    imm: 0,
                    shamt: 3,
                }
                .encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        );
        let trace = execute(&program, config()).unwrap();
        let proof = prove_chunked_trace(&trace, 64, 2).unwrap();
        assert!(proof.aux.is_some() || proof.shared_access.is_some());
        assert!(proof.access.ram.opening.is_none());
        assert!(proof.access.registers.opening.is_none());
        let mut tampered = proof;
        tampered.access.ram.read.initial.rounds[0][0] =
            tampered.access.ram.read.initial.rounds[0][0] + F2_128::from(1u64);
        assert!(verify_chunked_trace(&trace, &tampered, 64).is_err());
    }

    #[test]
    fn chunk_state_digests_match_prefix_recomputation() {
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
                Instruction {
                    op: Op::Addi,
                    rd: 2,
                    rs1: 1,
                    rs2: 0,
                    imm: 1,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Xor,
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
        let trace = execute(&program, config()).unwrap();
        let boundaries = [0usize, 1, 3, trace.rows.len()];
        let digests = chunk_state_digests(&trace, &boundaries);
        for end in boundaries {
            let mut regs = trace.initial_state.regs;
            let mut pc = trace.initial_state.pc;
            let mut reservation = None;
            for row in &trace.rows[..end] {
                if let Some(rd) = row.rd {
                    if rd != 0 {
                        regs[rd] = row.rd_val;
                    }
                }
                pc = row.next_pc;
                reservation = row.reservation_after;
            }
            let mut bytes = Vec::new();
            bytes.extend_from_slice(&pc.to_le_bytes());
            for value in regs {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            match reservation {
                Some(addr) => {
                    bytes.push(1);
                    bytes.extend_from_slice(&addr.to_le_bytes());
                }
                None => bytes.push(0),
            }
            assert_eq!(digests[&end], magnetar_transcript::sha256(&bytes));
        }
    }

    #[test]
    fn parallel_compact_chunked_matches_sequential() {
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
                Instruction {
                    op: Op::Addi,
                    rd: 2,
                    rs1: 1,
                    rs2: 0,
                    imm: 1,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Xor,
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
        let trace = execute(&program, config()).unwrap();
        let sequential = prove_chunked_trace_compact_sequential(&trace, 64, 2).unwrap();
        let parallel = prove_chunked_trace(&trace, 64, 2).unwrap();
        verify_chunked_trace(&trace, &sequential, 64).unwrap();
        verify_chunked_trace(&trace, &parallel, 64).unwrap();
        assert_eq!(
            bincode::serialize(&sequential).unwrap(),
            bincode::serialize(&parallel).unwrap()
        );
    }

    #[test]
    fn parallel_chunked_streaming_matches_sequential() {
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
                Instruction {
                    op: Op::Addi,
                    rd: 2,
                    rs1: 1,
                    rs2: 0,
                    imm: 1,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Xor,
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
        let trace = execute(&program, config()).unwrap();
        let sequential = prove_chunked_trace_streaming_sequential(&trace, 64, 2).unwrap();
        let parallel = prove_chunked_trace_streaming(&trace, 64, 2).unwrap();
        verify_chunked_trace(&trace, &sequential, 64).unwrap();
        verify_chunked_trace(&trace, &parallel, 64).unwrap();
        assert_eq!(
            bincode::serialize(&sequential).unwrap(),
            bincode::serialize(&parallel).unwrap()
        );
    }

    #[test]
    fn chunked_trace_proof_chains_row_ranges() {
        use magnetar_spec::{Instruction, Op};

        let instruction = |op: Op, rd: u8, rs1: u8, rs2: u8, imm: i64| Instruction {
            op,
            rd,
            rs1,
            rs2,
            imm,
            shamt: 0,
        };
        let program = ProgramImage::new(
            0x1000,
            vec![
                instruction(Op::Addi, 1, 0, 0, 5).encode(),
                instruction(Op::Addi, 2, 0, 0, 7).encode(),
                instruction(Op::Add, 3, 1, 2, 0).encode(),
                instruction(Op::Andi, 4, 1, 0, 3).encode(),
                instruction(Op::Xori, 5, 1, 0, 6).encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        );
        let trace = execute(&program, config()).unwrap();
        let proof = prove_chunked_trace_streaming(&trace, 64, 2).unwrap();
        assert_eq!(proof.chunks.len(), 3);
        assert_eq!(proof.chunks[0].end, 2);
        assert_eq!(proof.chunks[2].end, trace.rows.len());

        let _statement = Statement {
            program_hash: program_hash(&program),
            rom: trace.rom.clone(),
            trace_commitment: trace_digest(&trace),
            trace_claim_root: crate::claim_table::statement_claim_root(&trace),
            access_statement_digest: statement_access_digest(&trace),
            config: config(),
            initial_state: trace.initial_state.clone(),
            initial_ram: trace.initial_ram.clone(),
            final_state: trace.final_state.clone(),
            trace_len: trace.rows.len() as u64,
            output: trace.io_output.clone(),
            input: trace.io_input.clone(),
            halted: trace.halted,
            exit_code: trace.exit_code,
        };
        verify_chunked_trace(&trace, &proof, 64).unwrap();

        let bytes = encode_chunked_proof(&proof).unwrap();
        assert!(!bytes.is_empty());
        let decoded = decode_chunked_proof(&bytes).unwrap();
        verify_chunked_trace(&trace, &decoded, 64).unwrap();
        assert!(decode_chunked_proof(&bytes[..bytes.len() / 2]).is_err());

        let mut tampered = proof.clone();
        let cpu = tampered.chunks[1].cpu.as_mut().unwrap();
        cpu.vw = cpu.vw + F2_128::from(1u64);
        assert!(verify_chunked_trace(&trace, &tampered, 64).is_err());

        let mut tampered = proof;
        tampered.chain.chunks[1].state_after[0] ^= 1;
        assert!(verify_chunked_trace(&trace, &tampered, 64).is_err());
    }

    #[test]
    fn trace_proof_covers_signed_division() {
        use magnetar_spec::{Instruction, Op};

        let instruction = |op: Op, rd: u8, rs1: u8, rs2: u8, imm: i64| Instruction {
            op,
            rd,
            rs1,
            rs2,
            imm,
            shamt: 0,
        };
        let program = ProgramImage::new(
            0x1000,
            vec![
                instruction(Op::Addi, 1, 0, 0, -100).encode(),
                instruction(Op::Addi, 2, 0, 0, 7).encode(),
                instruction(Op::Div, 3, 1, 2, 0).encode(),
                instruction(Op::Rem, 4, 1, 2, 0).encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        );
        let trace = execute(&program, config()).unwrap();
        assert_eq!(trace.final_state.reg(3), (-14i64) as u64);
        assert_eq!(trace.final_state.reg(4), (-2i64) as u64);

        let proof = prove_trace_proof(&trace, 64).unwrap();
        assert!(matches!(proof.rows[2], RowCpuProof::Div(_)));
        assert!(matches!(proof.rows[3], RowCpuProof::Rem(_)));
        verify_trace_proof(&trace, &proof, 64).unwrap();

        let mut tampered = proof;
        if let RowCpuProof::Div(spartan) = &mut tampered.rows[2] {
            spartan.vw = spartan.vw + F2_128::from(1u64);
        }
        assert!(verify_trace_proof(&trace, &tampered, 64).is_err());
    }

    #[test]
    fn reference_pipeline_binds_write_output() {
        use magnetar_spec::{Instruction, Op};

        let instruction = |op: Op, rd: u8, rs1: u8, rs2: u8, imm: i64| Instruction {
            op,
            rd,
            rs1,
            rs2,
            imm,
            shamt: 0,
        };
        let program = ProgramImage::new(
            0x1000,
            vec![
                instruction(Op::Addi, 11, 0, 0, 0x80).encode(),
                instruction(Op::Addi, 12, 0, 0, 5).encode(),
                instruction(Op::Addi, 10, 0, 0, 1).encode(),
                instruction(Op::Addi, 17, 0, 0, 64).encode(),
                Instruction::new(Op::Ecall).encode(),
                instruction(Op::Addi, 10, 0, 0, 3).encode(),
                instruction(Op::Addi, 17, 0, 0, 93).encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        )
        .with_data(b"hello".to_vec());
        let config = MachineConfig {
            entry: 0x1000,
            rom_base: 0x1000,
            ram_base: 0x80,
            ram_size: 0x100,
            stack_top: 0x180,
            max_cycles: 100,
        };
        let mut io = ExecutionIo::default();
        let outcome = ReferencePipeline::run_with_io(&program, config, 2, &mut io).unwrap();
        assert_eq!(outcome.trace.io_output, b"hello");
        assert_eq!(outcome.statement.output, b"hello");
        assert_eq!(outcome.trace.exit_code, Some(3));

        let proof = prove_unified_trace(&outcome.trace, 64).unwrap();
        verify_unified_trace_statement(&outcome.statement, &outcome.trace, &proof, 64).unwrap();

        let mut tampered = outcome.statement.clone();
        tampered.output.push(b'!');
        assert!(verify_unified_trace_statement(&tampered, &outcome.trace, &proof, 64).is_err());

        let mut bad_output = outcome.trace.clone();
        bad_output.io_output[0] ^= 1;
        assert!(check_io_writes(&bad_output).is_err());

        let mut bad_ram = outcome.trace.clone();
        bad_ram.initial_ram[0] ^= 1;
        assert!(check_io_writes(&bad_ram).is_err());
    }

    #[test]
    fn trace_proof_covers_read_syscalls() {
        use magnetar_spec::{Instruction, Op};

        let instruction = |op: Op, rd: u8, rs1: u8, rs2: u8, imm: i64| Instruction {
            op,
            rd,
            rs1,
            rs2,
            imm,
            shamt: 0,
        };
        let program = ProgramImage::new(
            0x1000,
            vec![
                instruction(Op::Lui, 11, 0, 0, 0x1000_0000).encode(),
                instruction(Op::Addi, 12, 0, 0, 16).encode(),
                instruction(Op::Addi, 10, 0, 0, 0).encode(),
                instruction(Op::Addi, 17, 0, 0, 63).encode(),
                instruction(Op::Ecall, 0, 0, 0, 0).encode(),
                instruction(Op::Ld, 13, 11, 0, 0).encode(),
                instruction(Op::Ld, 14, 11, 0, 8).encode(),
                instruction(Op::Ebreak, 0, 0, 0, 0).encode(),
            ],
        );
        let mut io = ExecutionIo::with_input(b"ABCDEFGHIJKLMNOP".to_vec());
        let outcome = ReferencePipeline::run_with_io(&program, config(), 2, &mut io).unwrap();
        assert_eq!(outcome.statement.input, b"ABCDEFGHIJKLMNOP");
        assert_eq!(outcome.trace.io_input, b"ABCDEFGHIJKLMNOP");
        assert_eq!(
            outcome.trace.final_state.reg(13),
            u64::from_le_bytes(*b"ABCDEFGH")
        );
        assert_eq!(
            outcome.trace.final_state.reg(14),
            u64::from_le_bytes(*b"IJKLMNOP")
        );
        assert_eq!(outcome.trace.rows[4].extra_mem.len(), 2);

        for (index, row) in outcome.trace.rows.iter().enumerate() {
            if let Some((system, witness)) = row_cpu_relation(row, 64).unwrap() {
                system.check(&witness).unwrap_or_else(|error| {
                    panic!("row {index} {}: {error}", row.instruction.op.name())
                });
            }
        }

        let proof = prove_unified_trace(&outcome.trace, 64).unwrap();
        verify_unified_trace_statement(&outcome.statement, &outcome.trace, &proof, 64).unwrap();

        let mut tampered = outcome.statement.clone();
        tampered.input[0] ^= 1;
        assert!(verify_unified_trace_statement(&tampered, &outcome.trace, &proof, 64).is_err());

        let mut bad_trace = outcome.trace.clone();
        bad_trace.rows[4].extra_mem[0].value ^= 1;
        assert!(check_io_reads(&bad_trace).is_err());

        let mut bad_args = outcome.trace.clone();
        bad_args.rows[4].syscall.as_mut().unwrap().args[2] = 0;
        assert!(check_io_reads(&bad_args).is_err());
    }

    #[test]
    fn trace_proof_covers_unaligned_reads() {
        use magnetar_spec::{Instruction, Op};

        let instruction = |op: Op, rd: u8, rs1: u8, rs2: u8, imm: i64| Instruction {
            op,
            rd,
            rs1,
            rs2,
            imm,
            shamt: 0,
        };
        let program = ProgramImage::new(
            0x1000,
            vec![
                instruction(Op::Lui, 11, 0, 0, 0x1000_0000).encode(),
                instruction(Op::Addi, 11, 11, 0, 3).encode(),
                instruction(Op::Addi, 12, 0, 0, 13).encode(),
                instruction(Op::Addi, 10, 0, 0, 0).encode(),
                instruction(Op::Addi, 17, 0, 0, 63).encode(),
                instruction(Op::Ecall, 0, 0, 0, 0).encode(),
                instruction(Op::Lui, 15, 0, 0, 0x1000_0000).encode(),
                instruction(Op::Ld, 13, 15, 0, 0).encode(),
                instruction(Op::Ld, 14, 15, 0, 8).encode(),
                instruction(Op::Ebreak, 0, 0, 0, 0).encode(),
            ],
        );
        let mut io = ExecutionIo::with_input(b"ABCDEFGHIJKLM".to_vec());
        let outcome = ReferencePipeline::run_with_io(&program, config(), 2, &mut io).unwrap();
        assert_eq!(outcome.statement.input, b"ABCDEFGHIJKLM");
        assert_eq!(
            outcome.trace.final_state.reg(13),
            u64::from_le_bytes([0, 0, 0, b'A', b'B', b'C', b'D', b'E'])
        );
        assert_eq!(
            outcome.trace.final_state.reg(14),
            u64::from_le_bytes(*b"FGHIJKLM")
        );
        let read_row = &outcome.trace.rows[5];
        assert_eq!(read_row.extra_mem.len(), 2);
        assert_eq!(read_row.extra_mem[0].addr, 0x1000_0000);
        assert_eq!(read_row.extra_mem[1].addr, 0x1000_0008);

        let proof = prove_unified_trace(&outcome.trace, 64).unwrap();
        verify_unified_trace_statement(&outcome.statement, &outcome.trace, &proof, 64).unwrap();
    }

    #[test]
    fn trace_proof_covers_short_reads() {
        use magnetar_spec::{Instruction, Op};

        let instruction = |op: Op, rd: u8, rs1: u8, rs2: u8, imm: i64| Instruction {
            op,
            rd,
            rs1,
            rs2,
            imm,
            shamt: 0,
        };
        let program = ProgramImage::new(
            0x1000,
            vec![
                instruction(Op::Lui, 11, 0, 0, 0x1000_0000).encode(),
                instruction(Op::Addi, 12, 0, 0, 8).encode(),
                instruction(Op::Addi, 10, 0, 0, 0).encode(),
                instruction(Op::Addi, 17, 0, 0, 63).encode(),
                instruction(Op::Ecall, 0, 0, 0, 0).encode(),
                instruction(Op::Ld, 13, 11, 0, 0).encode(),
                instruction(Op::Ebreak, 0, 0, 0, 0).encode(),
            ],
        );
        let mut io = ExecutionIo::with_input(b"ABCDE".to_vec());
        let outcome = ReferencePipeline::run_with_io(&program, config(), 2, &mut io).unwrap();
        assert_eq!(outcome.trace.final_state.reg(10), 5);
        assert_eq!(outcome.statement.input, b"ABCDE");
        assert_eq!(
            outcome.trace.final_state.reg(13),
            u64::from_le_bytes([b'A', b'B', b'C', b'D', b'E', 0, 0, 0])
        );
        assert_eq!(outcome.trace.rows[4].extra_mem.len(), 1);

        let proof = prove_unified_trace(&outcome.trace, 64).unwrap();
        verify_unified_trace_statement(&outcome.statement, &outcome.trace, &proof, 64).unwrap();
    }

    #[test]
    fn trace_proof_handles_eof_reads() {
        use magnetar_spec::{Instruction, Op};

        let instruction = |op: Op, rd: u8, rs1: u8, rs2: u8, imm: i64| Instruction {
            op,
            rd,
            rs1,
            rs2,
            imm,
            shamt: 0,
        };
        let program = ProgramImage::new(
            0x1000,
            vec![
                instruction(Op::Lui, 11, 0, 0, 0x1000_0000).encode(),
                instruction(Op::Addi, 12, 0, 0, 8).encode(),
                instruction(Op::Addi, 10, 0, 0, 0).encode(),
                instruction(Op::Addi, 17, 0, 0, 63).encode(),
                instruction(Op::Ecall, 0, 0, 0, 0).encode(),
                instruction(Op::Ebreak, 0, 0, 0, 0).encode(),
            ],
        );
        let outcome = ReferencePipeline::run(&program, config(), 2).unwrap();
        assert_eq!(outcome.statement.input, Vec::<u8>::new());
        assert_eq!(outcome.trace.final_state.reg(10), 0);
        assert!(outcome.trace.rows[4].extra_mem.is_empty());

        let proof = prove_unified_trace(&outcome.trace, 64).unwrap();
        verify_unified_trace_statement(&outcome.statement, &outcome.trace, &proof, 64).unwrap();
    }

    #[test]
    fn trace_proof_covers_continuing_ecall_syscalls() {
        use magnetar_spec::{Instruction, Op};

        let instruction = |op: Op, rd: u8, rs1: u8, rs2: u8, imm: i64| Instruction {
            op,
            rd,
            rs1,
            rs2,
            imm,
            shamt: 0,
        };
        let program = ProgramImage::new(
            0x1000,
            vec![
                instruction(Op::Addi, 17, 0, 0, 1000).encode(),
                Instruction::new(Op::Ecall).encode(),
                instruction(Op::Addi, 1, 0, 0, 5).encode(),
                instruction(Op::Addi, 17, 0, 0, 0).encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        );
        let trace = execute(&program, config()).unwrap();
        assert_eq!(trace.rows[1].next_pc, 0x1008);
        assert_eq!(trace.rows[1].rd, Some(10));
        assert_eq!(trace.final_state.reg(1), 5);

        let proof = prove_trace_proof(&trace, 64).unwrap();
        assert!(matches!(proof.rows[1], RowCpuProof::Skip));
        assert!(matches!(proof.rows[4], RowCpuProof::Skip));
        verify_trace_proof(&trace, &proof, 64).unwrap();
    }

    #[test]
    fn trace_access_rejects_crossing_word_access() {
        use magnetar_spec::{Instruction, Op};

        let instruction = |op: Op, rd: u8, rs1: u8, rs2: u8, imm: i64| Instruction {
            op,
            rd,
            rs1,
            rs2,
            imm,
            shamt: 0,
        };
        let program = ProgramImage::new(
            0x1000,
            vec![
                instruction(Op::Lui, 4, 0, 0, 0x2000).encode(),
                instruction(Op::Lw, 2, 4, 0, 0).encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        );
        let config = MachineConfig {
            entry: 0x1000,
            rom_base: 0x1000,
            ram_base: 0x2000,
            ram_size: 0x1000,
            stack_top: 0x3000,
            max_cycles: 100,
        };
        let mut trace = execute(&program, config).unwrap();
        let row = trace
            .rows
            .iter_mut()
            .find(|row| row.mem.is_some())
            .expect("load row");
        row.mem.as_mut().expect("load access").addr = 0x2006;
        assert!(matches!(
            prove_trace_access(&trace),
            Err(RuntimeError::Proof(_))
        ));
    }

    #[test]
    fn trace_proof_covers_subword_memory_operations() {
        use magnetar_spec::{Instruction, Op};

        fn subword_config() -> MachineConfig {
            MachineConfig {
                entry: 0x1000,
                rom_base: 0x1000,
                ram_base: 0x2000,
                ram_size: 0x1000,
                stack_top: 0x3000,
                max_cycles: 100,
            }
        }

        let instruction = |op: Op, rd: u8, rs1: u8, rs2: u8, imm: i64| Instruction {
            op,
            rd,
            rs1,
            rs2,
            imm,
            shamt: 0,
        };
        let program = ProgramImage::new(
            0x1000,
            vec![
                instruction(Op::Addi, 1, 0, 0, 0x1ff).encode(),
                instruction(Op::Lui, 4, 0, 0, 0x2000).encode(),
                instruction(Op::Sb, 0, 4, 1, 3).encode(),
                instruction(Op::Lb, 2, 4, 0, 3).encode(),
                instruction(Op::Lbu, 3, 4, 0, 3).encode(),
                instruction(Op::Sh, 0, 4, 1, 4).encode(),
                instruction(Op::Lh, 5, 4, 0, 4).encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        );
        let trace = execute(&program, subword_config()).unwrap();
        assert_eq!(trace.final_state.reg(2), u64::MAX);
        assert_eq!(trace.final_state.reg(3), 0xff);
        assert_eq!(trace.final_state.reg(5), 0x1ff);

        let proof = prove_trace_proof(&trace, 16).unwrap();
        verify_trace_proof(&trace, &proof, 16).unwrap();

        let mut tampered = proof.clone();
        if let RowCpuProof::Store(spartan) = &mut tampered.rows[2] {
            spartan.vw = spartan.vw + F2_128::from(1u64);
        }
        assert!(verify_trace_proof(&trace, &tampered, 16).is_err());
    }

    #[test]
    fn trace_access_proof_interleaves_registers_and_memory() {
        use magnetar_spec::{Instruction, Op};

        let program = ProgramImage::new(
            0x1000,
            vec![
                Instruction {
                    op: Op::Addi,
                    rd: 1,
                    rs1: 0,
                    rs2: 0,
                    imm: 5,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Lui,
                    rd: 4,
                    rs1: 0,
                    rs2: 0,
                    imm: 0x1000_0000,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Sd,
                    rd: 0,
                    rs1: 4,
                    rs2: 1,
                    imm: 0,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Ld,
                    rd: 2,
                    rs1: 4,
                    rs2: 0,
                    imm: 0,
                    shamt: 0,
                }
                .encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        );
        let trace = execute(&program, config()).unwrap();
        let proof = prove_trace_access(&trace).unwrap();
        verify_trace_access(&trace, &proof).unwrap();

        let mut tampered = proof.clone();
        tampered.ram.read.initial.rounds[0][0] =
            tampered.ram.read.initial.rounds[0][0] + F2_128::from(1u64);
        assert!(verify_trace_access(&trace, &tampered).is_err());

        let mut tampered = proof.clone();
        tampered.registers.read.initial.rounds[0][0] =
            tampered.registers.read.initial.rounds[0][0] + F2_128::from(1u64);
        assert!(verify_trace_access(&trace, &tampered).is_err());

        assert!(verify_trace_access(&trace, &tampered).is_err());
    }

    #[test]
    fn trace_register_chain_matches_execution() {
        use magnetar_spec::{Instruction, Op};

        let program = ProgramImage::new(
            0x1000,
            vec![
                Instruction {
                    op: Op::Addi,
                    rd: 1,
                    rs1: 0,
                    rs2: 0,
                    imm: 5,
                    shamt: 0,
                }
                .encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        );
        let trace = execute(&program, config()).unwrap();
        let proof = prove_trace_registers(&trace).unwrap();
        verify_trace_registers(&trace, &proof).unwrap();

        let mut tampered = proof.clone();
        tampered.final_values[1] = tampered.final_values[1] + F2_128::from(1u64);
        assert!(verify_trace_registers(&trace, &tampered).is_err());
    }

    #[test]
    fn register_chain_tracks_reads_and_writes() {
        let registers =
            CommittedMemory::new(5, vec![magnetar_constraint::F2_128::from(0u64); 32]).unwrap();
        let operations = [
            RegisterOp::Write {
                index: 1,
                value: magnetar_constraint::F2_128::from(5u64),
            },
            RegisterOp::Read {
                index: 1,
                expected: magnetar_constraint::F2_128::from(5u64),
            },
            RegisterOp::Write {
                index: 2,
                value: magnetar_constraint::F2_128::from(7u64),
            },
        ];
        let proof = prove_register_chain(&registers, &operations).unwrap();
        verify_register_chain(&proof).unwrap();

        let mut tampered = proof.clone();
        if let RegisterStepProof::Read { expected, .. } = &mut tampered.steps[1] {
            *expected = magnetar_constraint::F2_128::from(6u64);
        }
        assert!(verify_register_chain(&tampered).is_err());
    }

    #[test]
    fn memory_chain_tracks_loads_and_stores() {
        let values = (0..16u64)
            .map(|index| magnetar_constraint::F2_128::from(index * 10))
            .collect();
        let memory = CommittedMemory::new(4, values).unwrap();
        let accesses = [
            MemoryAccess::Load { rs1: 2, imm: 3 },
            MemoryAccess::Store {
                rs1: 2,
                imm: 3,
                value: magnetar_constraint::F2_128::from(999u64),
            },
            MemoryAccess::Load { rs1: 2, imm: 3 },
        ];
        let proof = prove_memory_chain(&memory, &accesses).unwrap();
        verify_memory_chain(&proof).unwrap();

        let mut tampered = proof.clone();
        if let MemoryStepProof::Store(store) = &mut tampered.steps[1] {
            store.new_value = magnetar_constraint::F2_128::from(998u64);
        }
        assert!(verify_memory_chain(&tampered).is_err());
    }

    #[test]
    fn runtime_rejects_tampered_chains_and_invalid_tables() {
        let values = (0..16u64)
            .map(|index| F2_128::from(index * 10))
            .collect::<Vec<_>>();
        let memory = CommittedMemory::new(4, values).unwrap();

        let chain = prove_memory_chain(&memory, &[MemoryAccess::Load { rs1: 2, imm: 3 }]).unwrap();
        let mut tampered = chain.clone();
        tampered.final_commitment.root[0] ^= 1;
        assert!(verify_memory_chain(&tampered).is_err());
        assert!(matches!(
            prove_memory_chain(&memory, &[MemoryAccess::Load { rs1: 100, imm: 0 }]),
            Err(RuntimeError::AddressOutOfTable(_))
        ));

        let new_value = F2_128::from(999u64);
        let mut store = prove_store(&memory, 2, 3, new_value).unwrap();
        store.old_value = store.old_value + F2_128::from(1u64);
        assert!(verify_store(&memory, &store).is_err());

        let mut other_values = memory.values.clone();
        other_values[0] = other_values[0] + F2_128::from(1u64);
        other_values[5] = new_value;
        let other = CommittedMemory::new(4, other_values).unwrap();
        let mut store = prove_store(&memory, 2, 3, new_value).unwrap();
        store.new_path = other.tree.as_ref().unwrap().proof(5).unwrap();
        store.new_commitment = other.commitment.clone();
        assert!(verify_store(&memory, &store).is_err());

        let mut store = prove_store(&memory, 2, 3, new_value).unwrap();
        store.new_path.siblings[0][0] ^= 1;
        assert!(verify_store(&memory, &store).is_err());

        let initial_registers =
            CommittedMemory::new(5, (0..32u64).map(F2_128::from).collect::<Vec<_>>()).unwrap();
        let register_proof = prove_register_chain(
            &initial_registers,
            &[RegisterOp::Write {
                index: 5,
                value: F2_128::from(42u64),
            }],
        )
        .unwrap();
        let mut tampered = register_proof.clone();
        tampered.final_values[5] = F2_128::from(43u64);
        assert!(verify_register_chain(&tampered).is_err());
        let mut tampered = register_proof;
        tampered.final_commitment.root[0] ^= 1;
        assert!(verify_register_chain(&tampered).is_err());
    }

    #[test]
    fn trace_access_rejects_invalid_ram_and_access_widths() {
        use magnetar_spec::{Instruction, Op};

        let program = ProgramImage::new(0x1000, vec![Instruction::new(Op::Ecall).encode()]);
        let bad_ram = MachineConfig {
            entry: 0x1000,
            rom_base: 0x1000,
            ram_base: 0x1000_0000,
            ram_size: 0x1ff,
            stack_top: 0x1000_1000,
            max_cycles: 10,
        };
        let trace = execute(&program, bad_ram).unwrap();
        assert!(matches!(
            prove_trace_access(&trace),
            Err(RuntimeError::Proof(_))
        ));

        let program = ProgramImage::new(
            0x1000,
            vec![
                Instruction {
                    op: Op::Lui,
                    rd: 1,
                    rs1: 0,
                    rs2: 0,
                    imm: 0x1000_0000,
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
        );
        let mut trace = execute(&program, config()).unwrap();
        let row = trace.rows.iter_mut().find(|row| row.mem.is_some()).unwrap();
        row.mem.as_mut().unwrap().width = 3;
        assert!(matches!(
            prove_trace_access(&trace),
            Err(RuntimeError::Proof(_))
        ));

        let mut trace = execute(&program, config()).unwrap();
        let row = trace.rows.iter_mut().find(|row| row.mem.is_some()).unwrap();
        row.mem.as_mut().unwrap().addr = 0x2000_0000;
        assert!(matches!(
            prove_trace_access(&trace),
            Err(RuntimeError::AddressOutOfTable(_))
        ));
    }

    #[test]
    fn register_ops_include_rs2_reads() {
        use magnetar_spec::{Instruction, Op};

        let program = ProgramImage::new(
            0x1000,
            vec![
                Instruction {
                    op: Op::Addi,
                    rd: 1,
                    rs1: 0,
                    rs2: 0,
                    imm: 5,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Add,
                    rd: 2,
                    rs1: 1,
                    rs2: 3,
                    imm: 0,
                    shamt: 0,
                }
                .encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        );
        let trace = execute(&program, config()).unwrap();
        let operations = register_ops_from_trace(&trace);
        assert!(operations.iter().any(|operation| matches!(
            operation,
            RegisterOp::Read {
                index: 3,
                expected
            } if *expected == F2_128::from(0u64)
        )));
    }

    #[test]
    fn store_proof_updates_exactly_one_cell() {
        let values = (0..16u64)
            .map(|index| magnetar_constraint::F2_128::from(index * 10))
            .collect();
        let memory = CommittedMemory::new(4, values).unwrap();
        let new_value = magnetar_constraint::F2_128::from(999u64);
        let proof = prove_store(&memory, 2, 3, new_value).unwrap();
        assert_eq!(proof.addr, 5);
        assert_eq!(proof.old_value, magnetar_constraint::F2_128::from(50u64));
        verify_store(&memory, &proof).unwrap();

        let mut tampered = proof.clone();
        tampered.new_value = magnetar_constraint::F2_128::from(998u64);
        assert!(verify_store(&memory, &tampered).is_err());

        let mut tampered_path = proof.clone();
        tampered_path.new_path.siblings[0][0] ^= 1;
        assert!(verify_store(&memory, &tampered_path).is_err());
    }

    #[test]
    fn spartan_backend_proves_and_verifies_a_bit_adder() {
        let (system, layout) = magnetar_cpu::bit_addition_constraints(4);
        let witness = layout.witness(3, 5);
        let backend = ConstraintProofBackend;
        let proof = backend.prove(&system, &witness).unwrap();
        assert!(backend.verify(&system, &proof).unwrap());
    }

    #[test]
    fn spartan_backend_proves_and_verifies_a_constraint_system() {
        use magnetar_constraint::{Expr, F2_128};

        let a = F2_128::from(6u64);
        let b = F2_128::from(7u64);
        let product = a * b;
        let mut system = ConstraintSystem::new(3);
        system.add_constraint(Expr::var(0), Expr::var(1), Expr::var(2));
        let witness = Witness::new(vec![a, b, product]);

        let backend = ConstraintProofBackend;
        let proof = backend.prove(&system, &witness).unwrap();
        assert!(backend.verify(&system, &proof).unwrap());

        let mut tampered = proof.clone();
        tampered.vw = tampered.vw + F2_128::from(1u64);
        assert!(backend.verify(&system, &tampered).is_err());
    }
    #[test]
    fn cpu_lockstep_round_trips() {
        use magnetar_spec::{Instruction, Op};

        let instruction = |op: Op, rd: u8, rs1: u8, rs2: u8, imm: i64| Instruction {
            op,
            rd,
            rs1,
            rs2,
            imm,
            shamt: 0,
        };
        let program = ProgramImage::new(
            0x1000,
            vec![
                instruction(Op::Addi, 1, 0, 0, 5).encode(),
                instruction(Op::Addi, 2, 0, 0, 7).encode(),
                instruction(Op::Add, 3, 1, 2, 0).encode(),
                Instruction::new(Op::Ecall).encode(),
            ],
        );
        let trace = execute(&program, config()).unwrap();
        let proof = prove_cpu_lockstep(&trace, 16).unwrap();
        verify_cpu_lockstep(&trace, &proof, 16).unwrap();

        let mut tampered = proof;
        tampered.segments[0].value = tampered.segments[0].value + F2_128::from(1u64);
        assert!(verify_cpu_lockstep(&trace, &tampered, 16).is_err());
    }
    #[test]
    fn uniform_cpu_batch_proves_with_shared_matrices() {
        use magnetar_cpu::simd::{uniform_cpu_row_layout, UniformCpuRowWitness};
        use magnetar_proof::{prove_shared_simd_spartan, verify_shared_simd_spartan};

        let (_system, layout) = uniform_cpu_row_layout(16);
        let rows: Vec<UniformCpuRowWitness> = vec![
            layout.witness(magnetar_cpu::StepOp::Add, 0x1000, 3, 4, 0),
            layout.witness(magnetar_cpu::StepOp::Xor, 0x1004, 5, 6, 0),
        ];
        let witnesses = rows
            .iter()
            .map(|row| row.witness.clone())
            .collect::<Vec<_>>();
        let pcs = P3BinaryPcs::new(100);
        let proof = prove_shared_simd_spartan(&layout.system, &witnesses, &pcs).unwrap();
        verify_shared_simd_spartan(&layout.system, witnesses.len(), &proof, &pcs).unwrap();
    }
    #[test]
    fn uniform_cpu_batch_enforces_pc_chain_with_shared_matrices() {
        use magnetar_cpu::simd::uniform_cpu_row_layout;
        use magnetar_proof::spartan::MatrixPart;
        use magnetar_proof::{
            prove_spartan_with_matrices, verify_spartan_with_matrices, witness_vector,
            SharedBlockMatrix,
        };

        let (_system, layout) = uniform_cpu_row_layout(16);
        let rows = [
            layout.witness(magnetar_cpu::StepOp::Add, 0x1000, 3, 4, 0),
            layout.witness(magnetar_cpu::StepOp::Xor, 0x1004, 5, 6, 0),
        ];
        let base_cols = witness_vector(&layout.system, &rows[0].witness)
            .unwrap()
            .len();
        let groups = layout.var_groups();
        let pc = groups
            .iter()
            .find(|group| group.kind == magnetar_cpu::CpuVarKind::Pc)
            .unwrap();
        let next_pc = groups
            .iter()
            .find(|group| group.kind == magnetar_cpu::CpuVarKind::NextPc)
            .unwrap();

        let mut extra_a = Vec::new();
        let mut extra_b = Vec::new();
        let mut extra_c = Vec::new();
        for instance in 0..rows.len() - 1 {
            for bit in 0..pc.vars.len() {
                extra_a.push(vec![(
                    instance * base_cols + next_pc.vars[bit],
                    F2_128::from(1u64),
                )]);
                // The constant column of the same instance is 1 in z.
                extra_b.push(vec![(
                    instance * base_cols + layout.num_vars,
                    F2_128::from(1u64),
                )]);
                extra_c.push(vec![(
                    (instance + 1) * base_cols + pc.vars[bit],
                    F2_128::from(1u64),
                )]);
            }
        }
        let a = SharedBlockMatrix::from_system(&layout.system, MatrixPart::A, rows.len())
            .unwrap()
            .with_extra_rows(extra_a);
        let b = SharedBlockMatrix::from_system(&layout.system, MatrixPart::B, rows.len())
            .unwrap()
            .with_extra_rows(extra_b);
        let c = SharedBlockMatrix::from_system(&layout.system, MatrixPart::C, rows.len())
            .unwrap()
            .with_extra_rows(extra_c);
        let mut z = Vec::new();
        for row in &rows {
            z.extend(witness_vector(&layout.system, &row.witness).unwrap());
        }
        assert_eq!(z.len(), a.cols());
        let pcs = P3BinaryPcs::new(100);
        let proof = prove_spartan_with_matrices(&z, &a, &b, &c, &pcs).unwrap();
        verify_spartan_with_matrices(&a, &b, &c, &proof, &pcs).unwrap();
    }
}

#[cfg(test)]
mod cpu_statement_tests {
    use super::*;

    #[test]
    fn core_statement_verifies_without_trace() {
        use magnetar_executor::execute;
        use magnetar_spec::{Instruction, MachineConfig, Op, ProgramImage};

        let program = ProgramImage::new(
            0x1000,
            vec![
                Instruction {
                    op: Op::Lui,
                    rd: 4,
                    rs1: 0,
                    rs2: 0,
                    imm: 0x1000_0000,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Addi,
                    rd: 1,
                    rs1: 0,
                    rs2: 0,
                    imm: 7,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Sd,
                    rd: 0,
                    rs1: 4,
                    rs2: 1,
                    imm: 0,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Ld,
                    rd: 2,
                    rs1: 4,
                    rs2: 0,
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
        let proof = prove_unified_trace(&trace, 64).unwrap();
        let statement = CoreStatement {
            width: 64,
            shape: proof.shape.clone(),
        };
        let encoded = bincode::serialize(&statement).unwrap();
        let decoded: CoreStatement = bincode::deserialize(&encoded).unwrap();
        verify_core_statement(&proof, &decoded).unwrap();
        let mut bad = statement.clone();
        bad.shape.rows[0].pc = bad.shape.rows[0].pc.wrapping_add(4);
        assert!(verify_core_statement(&proof, &bad).is_err());
        let mut bad = statement.clone();
        bad.shape.rows[0].pc = bad.shape.rows[0].pc.wrapping_add(4);
        assert!(verify_core_statement(&proof, &bad).is_err());
        let mut bad_proof = proof.clone();
        if let Some(packed) = &mut bad_proof.packed_shout {
            packed.claims.link_evals[0] = packed.claims.link_evals[0] + F2_128::from(1u64);
        }
        assert!(verify_core_proof(&bad_proof).is_err());
        let mut bad_proof = proof.clone();
        if let Some(packed) = &mut bad_proof.packed_shout {
            packed.claims.column_evals[0] = packed.claims.column_evals[0] + F2_128::from(1u64);
        }
        assert!(verify_core_proof(&bad_proof).is_err());
    }

    #[test]
    fn lr_sc_cpu_statement_verifies_without_trace() {
        use magnetar_executor::execute;
        use magnetar_spec::{Instruction, MachineConfig, Op, ProgramImage};

        let program = ProgramImage::new(
            0x1000,
            vec![
                Instruction {
                    op: Op::Lui,
                    rd: 4,
                    rs1: 0,
                    rs2: 0,
                    imm: 0x1000_0000,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::LrD,
                    rd: 2,
                    rs1: 4,
                    rs2: 0,
                    imm: 0,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::ScD,
                    rd: 5,
                    rs1: 4,
                    rs2: 2,
                    imm: 0,
                    shamt: 0,
                }
                .encode(),
                Instruction {
                    op: Op::Add,
                    rd: 7,
                    rs1: 0,
                    rs2: 0,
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
        let proof = prove_unified_trace(&trace, 64).unwrap();
        assert!(proof.gated.is_some());
        let statement = CpuStatement {
            width: 64,
            shape: proof.shape.clone(),
        };
        verify_cpu_statement(&proof, &statement).unwrap();
    }

    #[test]
    fn cpu_statement_verifies_without_trace() {
        use magnetar_executor::execute;
        use magnetar_spec::{Instruction, MachineConfig, Op, ProgramImage};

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
                Instruction {
                    op: Op::Xor,
                    rd: 2,
                    rs1: 1,
                    rs2: 0,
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
        let proof = prove_unified_trace(&trace, 64).unwrap();
        assert!(proof.gated.is_some());
        let statement = CpuStatement {
            width: 64,
            shape: proof.shape.clone(),
        };
        verify_cpu_statement(&proof, &statement).unwrap();
    }
}

#[cfg(test)]
mod m4b_paper_tests {
    use super::*;
    use magnetar_spec::{Instruction, MachineConfig, Op, ProgramImage};
    use p3_binary_field::TowerLevel;

    fn config() -> MachineConfig {
        MachineConfig {
            entry: 0x1000,
            rom_base: 0x1000,
            ram_base: 0x1000_0000,
            ram_size: 0x40,
            stack_top: 0x1000_0040,
            max_cycles: 10_000,
        }
    }

    fn program() -> ProgramImage {
        // A 2-row trace is below the paper path's stage minimums (its mosaic
        // tables and Shout stages need a few dozen cycles), so use a real-size
        // trace like the testkit paper-mode test does.
        let mut rom = (0..200)
            .map(|index| {
                Instruction {
                    op: Op::Addi,
                    rd: 1,
                    rs1: 1,
                    rs2: 0,
                    imm: index + 1,
                    shamt: 0,
                }
                .encode()
            })
            .collect::<Vec<_>>();
        rom.push(Instruction::new(Op::Ecall).encode());
        ProgramImage::new(0x1000, rom)
    }

    fn committed_proof(trace: &Trace) -> crate::logup_shout::CommittedLogupShoutProof {
        let witness = crate::binary_shout::BinaryShoutWitness::from_trace(trace).unwrap();
        let rom_binding = crate::rom_hash(&trace.rom);
        crate::logup_shout::prove_committed_logup_shout(
            &witness,
            &rom_binding,
            trace.rows.len() as u64,
        )
        .unwrap()
        .0
    }

    fn classic_logup_proof(trace: &Trace) -> crate::logup_shout::LogupShoutProof {
        let witness = crate::binary_shout::BinaryShoutWitness::from_trace(trace).unwrap();
        crate::logup_shout::prove_logup_shout(&witness).unwrap()
    }

    /// Statement for a paper-path proof under the current switches.
    fn paper_statement(outcome: &ReferenceOutcome) -> Statement {
        let mut statement = outcome.statement.clone();
        statement.trace_claim_root = paper_statement_claim_root(&outcome.trace, 64);
        statement
    }

    /// The wire the paper prover emits under the current switches. The test
    /// suite is run once with the default env (M4b) and once with
    /// `MAGNETAR_CLASSIC_LOGUP=1`, so both legs pin their own encoding.
    ///
    /// Note: the unified dynamic/paper prover has no classic `shout` mosaic
    /// table (`protocol.rs` hard-codes `shout_table = None`), so the classic
    /// paper wire is the `logup_shout` proof alone; M4b replaces that proof and
    /// its 25-column opening with the committed linear Shout.
    fn assert_paper_wire(proof: &UnifiedTraceProof) {
        assert!(
            proof.shout.is_none(),
            "paper proof carries the vestigial classic binary Shout proof"
        );
        assert!(
            proof.packed_shout.is_none(),
            "paper proof carries the vestigial classic packed Shout proof"
        );
        if paper_committed_logup_enabled() {
            assert!(
                proof.committed_logup_shout.is_some(),
                "paper default dropped the committed linear Shout"
            );
            assert!(
                proof.logup_shout.is_none(),
                "paper default still carries the classic logup_shout"
            );
        } else {
            assert!(
                proof.committed_logup_shout.is_none(),
                "classic paper wire carries the committed linear Shout"
            );
            assert!(
                proof.logup_shout.is_some(),
                "classic paper wire lost its logup_shout"
            );
        }
    }

    #[test]
    fn paper_default_wire_matches_the_switch() {
        let outcome = ReferencePipeline::run(&program(), config(), 1).unwrap();
        let proof = prove_unified_trace_paper(&outcome.trace, 64).unwrap();
        assert_paper_wire(&proof);
        // The prover commits exactly the host-derived paper statement root: this
        // is the prover/statement-builder agreement a future change must keep.
        assert_eq!(
            proof.trace_claim_root,
            paper_statement_claim_root(&outcome.trace, 64),
            "paper prover root differs from the host paper statement root"
        );
        let statement = paper_statement(&outcome);
        verify_native_unified(&statement, &proof, 64).expect("paper round-trip");
        // Paper proofs carry the register-derived claim blob, which only the
        // statement verifier can check against the initial state; the
        // trace-carrying verifier is exercised by the ignored tamper matrix.
        assert!(
            proof
                .claim_proof
                .as_ref()
                .and_then(|claims| claims.reg_blob.as_ref())
                .is_some(),
            "paper proof lost its register-derived claim blob"
        );
    }

    #[test]
    fn committed_and_classic_fields_coexist_rejected() {
        let outcome = ReferencePipeline::run(&program(), config(), 1).unwrap();
        let mut proof = prove_unified_trace_paper(&outcome.trace, 64).unwrap();
        let statement = paper_statement(&outcome);
        if paper_committed_logup_enabled() {
            // Default wire: a committed paper proof plus a classic field.
            assert!(proof.committed_logup_shout.is_some());
            proof.logup_shout = Some(classic_logup_proof(&outcome.trace));
        } else {
            // Classic wire: a classic paper proof plus the committed proof.
            assert!(proof.logup_shout.is_some());
            proof.committed_logup_shout = Some(committed_proof(&outcome.trace));
        }
        // Accepting both would double-count or skip one Shout check.
        let error = verify_native_unified(&statement, &proof, 64).unwrap_err();
        assert!(
            format!("{error:?}").contains("coexist"),
            "unexpected mixing error: {error:?}"
        );
    }

    #[test]
    fn core_verifier_rejects_committed_shout_without_statement() {
        let outcome = ReferencePipeline::run(&program(), config(), 1).unwrap();
        let mut proof = prove_unified_trace_paper(&outcome.trace, 64).unwrap();
        if proof.committed_logup_shout.is_none() {
            proof.committed_logup_shout = Some(committed_proof(&outcome.trace));
        }
        assert!(verify_core_proof(&proof).is_err());
    }

    /// M4b paper A/B: the default committed wire, the pre-flip
    /// `MAGNETAR_LINEAR_SHOUT=1` opt-in, and `MAGNETAR_CLASSIC_LOGUP=1` all
    /// round-trip, in one process. Ignored because the switches are
    /// process-wide: run it with `--ignored --test-threads=1`.
    #[test]
    #[ignore = "sets MAGNETAR_CLASSIC_LOGUP/MAGNETAR_LINEAR_SHOUT process-wide"]
    fn paper_committed_shout_round_trips() {
        std::env::remove_var("MAGNETAR_CLASSIC_LOGUP");
        std::env::remove_var("MAGNETAR_LINEAR_SHOUT");

        // --- leg 1: the new paper default (no env at all) ---
        let outcome = ReferencePipeline::run(&program(), config(), 1).unwrap();
        let proof = prove_unified_trace_paper(&outcome.trace, 64).unwrap();
        assert_paper_wire(&proof);
        let statement = paper_statement(&outcome);
        assert_eq!(proof.trace_claim_root, statement.trace_claim_root);
        verify_native_unified(&statement, &proof, 64).unwrap();
        // Paper proofs carry the register-derived claim blob (only the statement
        // verifier can expand it against the initial state), so the trace-carrying
        // verifier is exercised with the synthetic committed proof below.
        assert!(
            proof
                .claim_proof
                .as_ref()
                .and_then(|claims| claims.reg_blob.as_ref())
                .is_some(),
            "paper proof lost its register-derived claim blob"
        );

        // The flip makes MAGNETAR_LINEAR_SHOUT=1 redundant on the paper path:
        // the explicit pre-flip opt-in must produce byte-identical proofs.
        std::env::set_var("MAGNETAR_LINEAR_SHOUT", "1");
        let optin_outcome = ReferencePipeline::run(&program(), config(), 1).unwrap();
        let optin = prove_unified_trace_paper(&optin_outcome.trace, 64).unwrap();
        assert_eq!(
            bincode::serialize(&proof).unwrap(),
            bincode::serialize(&optin).unwrap(),
            "default and MAGNETAR_LINEAR_SHOUT=1 paper proofs differ"
        );
        std::env::remove_var("MAGNETAR_LINEAR_SHOUT");

        // --- leg 2: MAGNETAR_CLASSIC_LOGUP=1 restores the pre-flip wire ---
        std::env::set_var("MAGNETAR_CLASSIC_LOGUP", "1");
        let classic_outcome = ReferencePipeline::run(&program(), config(), 1).unwrap();
        let classic = prove_unified_trace_paper(&classic_outcome.trace, 64).unwrap();
        assert_paper_wire(&classic);
        // The pre-flip paper wire: the classic 25-column `logup_shout` mosaic
        // opening is present (the classic binary/packed Shout fields are
        // vestigial on this dynamic prover, see `assert_paper_wire`).
        assert!(classic.logup_shout.is_some(), "classic paper wire lost its logup_shout");
        assert!(classic.opening.is_some());
        let classic_statement = paper_statement(&classic_outcome);
        assert_eq!(
            classic_statement.trace_claim_root,
            crate::claim_table::statement_claim_root(&classic_outcome.trace),
            "classic paper statement must stay on the v1 root"
        );
        verify_native_unified(&classic_statement, &classic, 64).unwrap();
        // Same-binary determinism: a re-prove under the same switch is identical.
        let classic_again = prove_unified_trace_paper(&classic_outcome.trace, 64).unwrap();
        assert_eq!(
            bincode::serialize(&classic).unwrap(),
            bincode::serialize(&classic_again).unwrap(),
            "classic paper wire is not deterministic"
        );
        std::env::remove_var("MAGNETAR_CLASSIC_LOGUP");

        // --- A/B shape: the committed proof replaces the classic opening ---
        let committed_bytes =
            bincode::serialize(&proof.committed_logup_shout).unwrap().len();
        let classic_logup_bytes = bincode::serialize(&classic.logup_shout).unwrap().len();
        eprintln!(
            "paper wire: committed_logup_shout={committed_bytes}B \
             classic logup_shout={classic_logup_bytes}B"
        );
        let default_total = bincode::serialize(&proof).unwrap().len();
        let classic_total = bincode::serialize(&classic).unwrap().len();
        eprintln!("paper proof: default={default_total}B classic={classic_total}B");
        assert!(
            default_total <= classic_total,
            "committed paper proof grew: {default_total} > {classic_total}"
        );
        // Aux-claim symmetry: skipping the classic Shout stage must not leave
        // orphan table batches and must not grow the mosaic opening.
        assert!(
            proof.table_batches.len() <= classic.table_batches.len(),
            "default paper proof carries more table batches than classic"
        );
        assert!(
            bincode::serialize(&proof.opening).unwrap().len()
                <= bincode::serialize(&classic.opening).unwrap().len(),
            "default paper opening grew versus classic"
        );

        // ROM binding chain: the committed path drops the ROM claim folded into
        // the mosaic opening and binds the ROM through `T_word`, the O(rom) check
        // and the v3 statement root instead, so a tampered statement ROM and a
        // stripped committed proof must both be rejected.
        let mut bad_rom = statement.clone();
        bad_rom.rom[0] ^= 1;
        assert!(
            verify_native_unified(&bad_rom, &proof, 64).is_err(),
            "tampered statement ROM accepted on the committed path"
        );
        let mut stripped = proof.clone();
        stripped.committed_logup_shout = None;
        assert!(
            verify_native_unified(&statement, &stripped, 64).is_err(),
            "paper proof stripped of its committed Shout accepted against the v3 statement"
        );
    }

    /// File-level tamper matrix for the M4b committed linear Shout, through the
    /// top-level verifiers. Ignored because it complements the ignored A/B test
    /// and both are cheaper to run with `--ignored --test-threads=1`.
    #[test]
    #[ignore = "full tamper matrix: run with --ignored --test-threads=1"]
    fn paper_committed_shout_tamper_matrix() {
        std::env::remove_var("MAGNETAR_CLASSIC_LOGUP");
        std::env::remove_var("MAGNETAR_LINEAR_SHOUT");
        assert!(
            paper_committed_logup_enabled(),
            "tamper matrix expects the M4b paper default"
        );
        let outcome = ReferencePipeline::run(&program(), config(), 1).unwrap();
        let proof = prove_unified_trace_paper(&outcome.trace, 64).unwrap();
        let statement = paper_statement(&outcome);
        verify_native_unified(&statement, &proof, 64).expect("tamper baseline (statement path)");

        // A second, self-consistent committed proof built for a different ROM.
        // Its tables are internally valid, so only the host binding can reject
        // it: this is the "swap the word/pos/pushforward table commitment" case.
        let mut other_trace = outcome.trace.clone();
        other_trace.rom[0] ^= 1;
        let other = committed_proof(&other_trace);
        let mut bad = proof.clone();
        bad.committed_logup_shout = Some(other.clone());
        assert!(
            verify_native_unified(&statement, &bad, 64).is_err(),
            "swapped committed tables accepted by the statement verifier"
        );

        // Table commitment only (the opening still names the original one).
        let mut bad = proof.clone();
        bad.committed_logup_shout.as_mut().unwrap().table_commitment =
            other.table_commitment.clone();
        assert!(verify_native_unified(&statement, &bad, 64).is_err());

        // Opening commitment swap.
        let mut bad = proof.clone();
        bad.committed_logup_shout.as_mut().unwrap().opening.commitment =
            other.opening.commitment.clone();
        assert!(verify_native_unified(&statement, &bad, 64).is_err());

        // Reader claim.
        let mut bad = proof.clone();
        {
            let committed = bad.committed_logup_shout.as_mut().unwrap();
            committed.reader_claim = committed.reader_claim + F2_128::from(1u64);
        }
        assert!(verify_native_unified(&statement, &bad, 64).is_err());

        // Reader point (public FS point).
        let mut bad = proof.clone();
        {
            let committed = bad.committed_logup_shout.as_mut().unwrap();
            committed.reader_point[0] = committed.reader_point[0] + F2_128::from(1u64);
        }
        assert!(verify_native_unified(&statement, &bad, 64).is_err());

        // Pushforward values at the fraction-reduction table-block points.
        let mut bad = proof.clone();
        {
            let committed = bad.committed_logup_shout.as_mut().unwrap();
            committed.reduction_evals[0] = committed.reduction_evals[0] + F2_128::from(1u64);
        }
        assert!(verify_native_unified(&statement, &bad, 64).is_err());

        // Pushforward values at the product sumcheck points.
        let mut bad = proof.clone();
        {
            let committed = bad.committed_logup_shout.as_mut().unwrap();
            committed.product_evals[0] = committed.product_evals[0] + F2_128::from(1u64);
        }
        assert!(verify_native_unified(&statement, &bad, 64).is_err());

        // Logup* product sumcheck claimed sum.
        let mut bad = proof.clone();
        {
            let committed = bad.committed_logup_shout.as_mut().unwrap();
            committed.logup.product.claimed_sum = committed.logup.product.claimed_sum
                + p3_binary_field::BinaryField128::from_repr(1u128);
        }
        assert!(verify_native_unified(&statement, &bad, 64).is_err());

        // Claim table commitment (the v1 component of the composed root).
        let mut bad = proof.clone();
        {
            let table = bad.claim_proof.as_mut().unwrap().table.as_mut().unwrap();
            table.root[0] ^= 1;
        }
        assert!(verify_native_unified(&statement, &bad, 64).is_err());

        // Statement root and statement ROM.
        let mut bad_statement = statement.clone();
        bad_statement.trace_claim_root[0] ^= 1;
        assert!(verify_native_unified(&bad_statement, &proof, 64).is_err());
        let mut bad_statement = statement.clone();
        bad_statement.rom[0] ^= 1;
        assert!(verify_native_unified(&bad_statement, &proof, 64).is_err());

        // Missing committed node once the paper wire expects it.
        let mut bad = proof.clone();
        bad.committed_logup_shout = None;
        assert!(verify_native_unified(&statement, &bad, 64).is_err());

        // Classic/committed coexistence is rejected (both directions are also
        // covered by the non-ignored test; here it guards the default wire).
        let mut bad = proof.clone();
        bad.logup_shout = Some(classic_logup_proof(&outcome.trace));
        assert!(verify_native_unified(&statement, &bad, 64).is_err());

        // Trace-carrying verifier binding (Q2 fix). No current prover emits a
        // committed proof that this verifier can parse: paper proofs carry the
        // register-derived claim blob (no `claims.verify()` form) and the native
        // dynamic path drops the classic Shout fields, which trips
        // `UnifiedVerifyContext`'s Shout-presence check. Exercise the branch
        // directly: attach a committed proof to the eager unified proof (its
        // classic Shout fields satisfy the presence check) and swap its tables.
        let rows_root = crate::claim_table::claim_rows_root(&outcome.trace);
        // The trace verifier checks `trace_claim_root` before the committed
        // binding, so each tampered proof must first be re-rooted to its own
        // table commitment or it would be rejected by the root check instead of
        // the host binding under test.
        let root_with = |committed: &crate::logup_shout::CommittedLogupShoutProof| {
            crate::claim_table::claim_shout_v3_root(
                &rows_root,
                &crate::logup_shout::committed_tables_root(&committed.table_commitment),
            )
        };
        let mut eager = prove_unified_trace(&outcome.trace, 64).unwrap();
        let eager_committed = committed_proof(&outcome.trace);
        eager.committed_logup_shout = Some(eager_committed);
        eager.trace_claim_root = root_with(eager.committed_logup_shout.as_ref().unwrap());
        verify_unified_trace(&outcome.trace, &eager, 64).expect("trace-path committed baseline");
        let error = {
            let mut bad = eager.clone();
            bad.committed_logup_shout.as_mut().unwrap().table_commitment =
                other.table_commitment.clone();
            bad.trace_claim_root = root_with(bad.committed_logup_shout.as_ref().unwrap());
            verify_unified_trace(&outcome.trace, &bad, 64).unwrap_err()
        };
        assert!(
            format!("{error:?}").contains("do not match the trace"),
            "unexpected trace-path error: {error:?}"
        );
        let error = {
            let mut bad = eager.clone();
            bad.committed_logup_shout = Some(other.clone());
            bad.trace_claim_root = root_with(bad.committed_logup_shout.as_ref().unwrap());
            verify_unified_trace(&outcome.trace, &bad, 64).unwrap_err()
        };
        assert!(
            format!("{error:?}").contains("do not match the trace"),
            "unexpected trace-path error: {error:?}"
        );

        // Baseline still verifies after all the clones.
        verify_native_unified(&statement, &proof, 64).expect("baseline proof must still verify");
    }
}

#[cfg(test)]
/// M5 v4 tests. They flip process-wide env switches, so run them with
/// `--ignored --test-threads=1`: two of them racing on `MAGNETAR_CLAIM_V4` can
/// make each other fail even though both pass in isolation.
mod m5_v4_tests {
    use super::*;
    use magnetar_spec::{Instruction, MachineConfig, Op, ProgramImage};

    fn config() -> MachineConfig {
        MachineConfig {
            entry: 0x1000,
            rom_base: 0x1000,
            ram_base: 0x1000_0000,
            ram_size: 0x40,
            stack_top: 0x1000_0040,
            max_cycles: 10_000,
        }
    }

    fn program() -> ProgramImage {
        // A 2-row trace is below the native prover's stage minimums (the core
        // opening then disagrees), so the end-to-end round trips use a
        // real-size trace.
        let mut rom = (0..200)
            .map(|index| {
                Instruction {
                    op: Op::Addi,
                    rd: 1,
                    rs1: 1,
                    rs2: 0,
                    imm: index + 1,
                    shamt: 0,
                }
                .encode()
            })
            .collect::<Vec<_>>();
        rom.push(Instruction::new(Op::Ecall).encode());
        ProgramImage::new(0x1000, rom)
    }

    /// `MAGNETAR_SERIALIZE_ACCESS=1` only moves the selected-commit gate to the
    /// end of the Access stage (a memory switch), so the unified proof must be
    /// byte-identical to the default schedule.
    #[test]
    #[ignore = "sets MAGNETAR_SERIALIZE_ACCESS process-wide"]
    fn serialize_access_proof_bytes_match() {
        let trace = magnetar_executor::execute(&program(), config()).unwrap();
        std::env::remove_var("MAGNETAR_SERIALIZE_ACCESS");
        let baseline = prove_unified_trace_dynamic_native(&trace, 64).unwrap();
        std::env::set_var("MAGNETAR_SERIALIZE_ACCESS", "1");
        let serialized = prove_unified_trace_dynamic_native(&trace, 64).unwrap();
        std::env::remove_var("MAGNETAR_SERIALIZE_ACCESS");
        assert_eq!(
            serialize_unified_proof(&baseline).unwrap(),
            serialize_unified_proof(&serialized).unwrap(),
            "serialize-access proof differs from the default schedule"
        );
    }

    /// `MAGNETAR_SERIALIZE_PRODUCTS=1` only moves the selected-commit gate from
    /// the Access stage to the end of the mosaic Opening (a memory switch), so
    /// the unified proof must be byte-identical to the Access-gated schedule.
    #[test]
    #[ignore = "sets MAGNETAR_SERIALIZE_PRODUCTS process-wide"]
    fn serialize_products_proof_bytes_match() {
        let trace = magnetar_executor::execute(&program(), config()).unwrap();
        std::env::set_var("MAGNETAR_SERIALIZE_ACCESS", "1");
        let access_gated = prove_unified_trace_dynamic_native(&trace, 64).unwrap();
        std::env::set_var("MAGNETAR_SERIALIZE_PRODUCTS", "1");
        let products_gated = prove_unified_trace_dynamic_native(&trace, 64).unwrap();
        std::env::remove_var("MAGNETAR_SERIALIZE_PRODUCTS");
        std::env::remove_var("MAGNETAR_SERIALIZE_ACCESS");
        assert_eq!(
            serialize_unified_proof(&access_gated).unwrap(),
            serialize_unified_proof(&products_gated).unwrap(),
            "products-gated proof differs from the access-gated schedule"
        );
    }

    /// The Access prover's default path commits, drops the prepared batch and
    /// re-encodes at the opening (memory route, same commitment); the retained
    /// batch is only the `MAGNETAR_KEEP_LOCAL_PREPARED=1` A/B mode. Both must
    /// produce byte-identical unified proofs.
    #[test]
    #[ignore = "sets prover env switches process-wide"]
    fn local_recommit_is_byte_identical_to_retained_batch() {
        // Above the linear-twist minimum (8192 cycles) so the Access stage
        // actually runs `prove_local_shared`.
        let mut rom = (0..8200)
            .map(|index| {
                Instruction {
                    op: Op::Addi,
                    rd: 1,
                    rs1: 1,
                    rs2: 0,
                    imm: index + 1,
                    shamt: 0,
                }
                .encode()
            })
            .collect::<Vec<_>>();
        rom.push(Instruction::new(Op::Ecall).encode());
        let trace = magnetar_executor::execute(
            &ProgramImage::new(0x1000, rom),
            MachineConfig {
                entry: 0x1000,
                rom_base: 0x1000,
                ram_base: 0x1000_0000,
                ram_size: 0x40,
                stack_top: 0x1000_0040,
                max_cycles: 100_000,
            },
        )
        .unwrap();
        std::env::remove_var("MAGNETAR_KEEP_LOCAL_PREPARED");
        let baseline = prove_unified_trace_dynamic_native(&trace, 64).unwrap();
        std::env::set_var("MAGNETAR_KEEP_LOCAL_PREPARED", "1");
        let retained = prove_unified_trace_dynamic_native(&trace, 64).unwrap();
        std::env::remove_var("MAGNETAR_KEEP_LOCAL_PREPARED");
        assert_eq!(
            serialize_unified_proof(&baseline).unwrap(),
            serialize_unified_proof(&retained).unwrap(),
            "recommit proof differs from the retained-prepared-batch proof"
        );
    }

    #[test]
    fn v4_root_binds_table_and_shout_components() {
        let root = crate::claim_table::claim_shout_v4_root(&[1u8; 32], &[2u8; 32], &[0u8; 32]);
        assert_ne!(root, [0u8; 32]);
        assert_ne!(root, crate::claim_table::claim_shout_v4_root(&[1u8; 32], &[3u8; 32], &[0u8; 32]));
        assert_ne!(root, crate::claim_table::claim_shout_v4_root(&[2u8; 32], &[2u8; 32], &[0u8; 32]));
        // v3 and v4 domains are separated.
        let v3 = crate::claim_table::claim_shout_v3_root(&[1u8; 32], &[2u8; 32]);
        assert_ne!(root, v3);
    }

    #[test]
    fn v4_claims_switches_default_off() {
        assert!(!crate::claim_table::claims_v4_enabled());
        assert!(!crate::claim_table::classic_claims_enabled());
    }

    #[test]
    #[ignore = "sets MAGNETAR_CLAIM_V4/MAGNETAR_ACCESS_COLUMNS process-wide"]
    fn v4_table_only_statement_only_round_trip() {
        std::env::set_var("MAGNETAR_CLAIM_V4", "1");
        std::env::set_var("MAGNETAR_ACCESS_COLUMNS", "1");
        std::env::set_var("MAGNETAR_LINEAR_SHOUT", "1");
        let outcome = ReferencePipeline::run(&program(), config(), 1).unwrap();
        let proof = prove_unified_trace_dynamic_native(&outcome.trace, 64).unwrap();
        let claims = proof.claim_proof.as_ref().unwrap();
        assert!(claims.is_v4_table_only(), "v4 proof still carries row claims");
        assert!(claims.table.is_some());
        assert!(claims.openings.is_empty());
        assert!(claims.reg_blob.is_none());
        // Wire: no row payload survives the round-trip.
        let bytes = serialize_unified_proof(&proof).unwrap();
        let decoded = deserialize_unified_proof(&bytes).unwrap();
        assert!(decoded.claim_proof.as_ref().unwrap().is_v4_table_only());
        // M5c: the statement-only verifier accepts the proof with no row data.
        verify_native_unified(&outcome.statement, &proof, 64)
            .expect("M5c v4 statement-only round-trip");
        std::env::remove_var("MAGNETAR_LINEAR_SHOUT");
        std::env::remove_var("MAGNETAR_CLAIM_V4");
        std::env::remove_var("MAGNETAR_ACCESS_COLUMNS");
    }

    /// Split statement-only v4: the claimed segments + claim data replace the
    /// union claim layer, including the split-aware v4 root and the final-RAM
    /// table. Ignored: sets process-wide env switches.
    #[test]
    #[ignore = "sets MAGNETAR_TRACE_FREE/LINEAR_SHOUT/BASE_COLS_SPLIT process-wide"]
    fn split_v4_statement_only_round_trip() {
        std::env::set_var("MAGNETAR_TRACE_FREE", "1");
        std::env::set_var("MAGNETAR_LINEAR_SHOUT", "1");
        std::env::set_var("MAGNETAR_BASE_COLS_SPLIT", "1");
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
        let program = ProgramImage::new(0x10, rom);
        let config = MachineConfig {
            entry: 0x10,
            rom_base: 0x10,
            ram_base: 0x1000_0000,
            ram_size: 0x100,
            stack_top: 0x1000_0100,
            max_cycles: 2048,
        };
        let outcome = ReferencePipeline::run(&program, config, 1).unwrap();
        let mut proof =
            prove_unified_trace_dynamic_native_with_split(&outcome.trace, 64, true, true).unwrap();
        proof.claim_proof = None;
        assert!(
            proof
                .selected_cpu
                .as_ref()
                .and_then(|selected| selected.split.as_ref())
                .and_then(|split| split.claim.as_ref())
                .is_some(),
            "claimed split prover did not attach the claim data"
        );
        assert!(proof.access_final.is_some(), "split v4 final table missing");
        verify_native_unified(&outcome.statement, &proof, 64)
            .expect("split statement-only v4 round-trip");
        let mut tampered = proof.clone();
        if let Some(split) = tampered
            .selected_cpu
            .as_mut()
            .and_then(|selected| selected.split.as_mut())
        {
            if let Some(data) = split.claim.as_mut() {
                data.blocks[0].target = data.blocks[0].target + F2_128::from(1u64);
            }
        }
        assert!(verify_native_unified(&outcome.statement, &tampered, 64).is_err());
        std::env::remove_var("MAGNETAR_BASE_COLS_SPLIT");
        std::env::remove_var("MAGNETAR_LINEAR_SHOUT");
        std::env::remove_var("MAGNETAR_TRACE_FREE");
    }

    /// M5b-2b: the committed final-RAM cell table binds the witness-free access
    /// layer without the row payload. Ignored: process-wide env switches.
    #[test]
    #[ignore = "sets MAGNETAR_CLAIM_V4/MAGNETAR_ACCESS_COLUMNS process-wide"]
    fn v4_access_final_binds_without_witness() {
        std::env::set_var("MAGNETAR_CLAIM_V4", "1");
        std::env::set_var("MAGNETAR_ACCESS_COLUMNS", "1");
        std::env::set_var("MAGNETAR_LINEAR_SHOUT", "1");
        let outcome = ReferencePipeline::run(&program(), config(), 1).unwrap();
        let statement = outcome.statement.clone();
        let proof = prove_unified_trace_paper(&outcome.trace, 64).unwrap();
        assert!(
            proof.access_final.is_some(),
            "v4 prover did not commit the final-RAM table"
        );
        assert!(proof.claim_proof.as_ref().unwrap().is_v4_table_only());

        // 1. Witness-free access verification, including the final binding.
        crate::access_verify::verify_access_committed(&statement, &proof, &proof.commitment)
            .expect("witness-free access verification");
        // 2. M5c: the full statement-only v4 verification accepts the proof.
        verify_native_unified(&statement, &proof, 64)
            .expect("M5c v4 statement-only verification");

        // 3. Wire: the committed final table survives the round trip.
        let bytes = serialize_unified_proof(&proof).unwrap();
        let decoded = deserialize_unified_proof(&bytes).unwrap();
        assert!(decoded.access_final.is_some());
        crate::access_verify::verify_access_committed(&statement, &decoded, &decoded.commitment)
            .expect("decoded proof access verification");

        // 4. Missing final table is rejected.
        let mut bad = proof.clone();
        bad.access_final = None;
        assert!(crate::access_verify::verify_access_committed(&statement, &bad, &bad.commitment).is_err());

        // 5. Tampered final commitment is rejected (root binding).
        let cells = (statement.config.ram_size / 8).max(1);
        let mut other_bits = crate::access_verify::final_value_bits(&vec![
            F2_128::from(0u64);
            cells
        ]);
        // The all-zero final table is what this tiny program legitimately
        // produces, so flip one committed bit to make the commitment differ.
        other_bits.set(0, true);
        let other_commitment =
            magnetar_proof::BitPcs::commit(&crate::claim_shout::shout_backend(), &other_bits).unwrap();
        let mut bad = proof.clone();
        bad.access_final.as_mut().unwrap().commitment = other_commitment;
        assert!(crate::access_verify::verify_access_committed(&statement, &bad, &bad.commitment).is_err());

        // 6. Tampered relation value is rejected.
        let mut bad = proof.clone();
        let relation = &mut bad.access_final.as_mut().unwrap().relation;
        relation.sumcheck.claimed_sum = relation.sumcheck.claimed_sum + F2_128::from(1u64);
        assert!(crate::access_verify::verify_access_committed(&statement, &bad, &bad.commitment).is_err());

        // 7. Tampered statement root and initial RAM are rejected.
        let mut bad_statement = statement.clone();
        bad_statement.trace_claim_root[0] ^= 1;
        assert!(
            crate::access_verify::verify_access_committed(&bad_statement, &proof, &proof.commitment)
                .is_err()
        );
        let mut bad_statement = statement.clone();
        bad_statement.initial_ram[0] ^= 1;
        assert!(
            crate::access_verify::verify_access_committed(&bad_statement, &proof, &proof.commitment)
                .is_err()
        );

        std::env::remove_var("MAGNETAR_LINEAR_SHOUT");
        std::env::remove_var("MAGNETAR_ACCESS_COLUMNS");
        std::env::remove_var("MAGNETAR_CLAIM_V4");
    }

    #[test]
    #[ignore = "sets MAGNETAR_CLAIM_V4 process-wide"]
    fn v4_rejects_row_payload_proof() {
        std::env::remove_var("MAGNETAR_CLAIM_V4");
        let outcome = ReferencePipeline::run(&program(), config(), 1).unwrap();
        let proof = prove_unified_trace_paper(&outcome.trace, 64).unwrap();
        std::env::set_var("MAGNETAR_CLAIM_V4", "1");
        let error = verify_native_unified(&outcome.statement, &proof, 64).unwrap_err();
        assert!(
            format!("{error:?}").contains("proof carries row claims"),
            "unexpected mixing error: {error:?}"
        );
        std::env::remove_var("MAGNETAR_CLAIM_V4");
    }
}

#[cfg(test)]
mod m4a_probe;

pub(crate) mod m4a_tables;

pub mod m4a_binding;
mod m4b_trace_bits;
mod position_binding;

pub mod trace_free;
