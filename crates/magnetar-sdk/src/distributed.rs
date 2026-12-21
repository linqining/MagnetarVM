//! Distributed multi-worker proving, job serialization, and crash-safe checkpointing
//! for MagnetarVM continuations and recursive proof trees.
//!
//! # Protocol Flow Across Independent Workers
//! 1. **Plan (Coordinator)**: [`DistributedCoordinator::new`] executes the guest once at native
//!    RV64I speed and partitions it into `S` self-contained, serializable [`DistributedSegmentJob`]s
//!    plus one [`DistributedMemScrubJob`].
//! 2. **Pass 1 — Distributed Commit**: Workers pull pending segment jobs, run
//!    [`worker_commit_segment`] / [`worker_commit_mem_scrub`] independently (zero shared RAM),
//!    and return 32-byte commitment roots. Once all `S + 1` roots arrive, the coordinator derives
//!    exact global [`MemContChallenges`].
//! 3. **Pass 2 — Distributed Prove**: Workers pull `(DistributedSegmentJob, MemContChallenges)`,
//!    run [`worker_prove_segment`] / [`worker_prove_mem_scrub`], and submit [`SegmentProofArtifact`]s.
//! 4. **Crash-Safe Checkpointing**: Call [`DistributedCoordinator::save_checkpoint`] at any point
//!    (e.g. after every completed worker artifact) and resume after restart with
//!    [`DistributedCoordinator::load_checkpoint`] — zero completed work is ever re-run.
//! 5. **Recursive Reduction Jobs**: Serializable [`LiftJob`], [`MergeJob`], and [`FinalizeJob`]
//!    work units dispatch constant-size tree compression across recursion workers.

use crate::{
    CommittedRom, ContinuationStatement, ProofBundle, ProofKind, ProvingKey, PublicOutputs,
    SdkError, StdinBuilder,
};
pub use magnetar_fast::continuation::{
    assemble_distributed_nonzk, assemble_distributed_zk, derive_distributed_challenges,
    plan_distributed_continuation, worker_commit_mem_scrub, worker_commit_segment,
    worker_prove_mem_scrub, worker_prove_segment, DistributedMemScrubJob, DistributedPlan,
    DistributedSegmentJob, MemScrubArtifact, SegmentCommitArtifact, SegmentProofArtifact,
};
pub use magnetar_fast::mem_cont::{MemContChallenges, MemScrubProof, MemScrubZkProof};
use magnetar_fast::rng::ZkRng;
use magnetar_fast::tree_recursion::{CommittedProof, CommittedZkProof};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

/// Serializable crash-recovery state persisted by [`DistributedCoordinator`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CoordinatorCheckpoint {
    pub plan: DistributedPlan,
    pub segment_commit_roots: Vec<Option<[u8; 32]>>,
    pub scrub_commit_root: Option<[u8; 32]>,
    pub global_challenges: Option<MemContChallenges>,
    pub segment_proofs: Vec<Option<SegmentProofArtifact>>,
    pub scrub_proof: Option<MemScrubArtifact>,
}

/// Serializable recursive lift job (wraps one continuation segment proof into a leaf
/// [`ContinuationStatement`]).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LiftJob {
    pub seg_idx: usize,
    pub total_segments: usize,
    pub window_log_cycles: usize,
    pub global_challenges: MemContChallenges,
    pub segment_proof: SegmentProofArtifact,
    pub zk: bool,
    pub seed: Option<[u8; 32]>,
}

/// Serializable recursive merge job (joins two adjacent [`ContinuationStatement`] subtrees).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MergeJob {
    pub level: usize,
    pub node_idx: usize,
    pub left_stmt: ContinuationStatement,
    pub right_stmt: ContinuationStatement,
    pub left_proof: RecursiveNodeProof,
    pub right_proof: RecursiveNodeProof,
    pub zk: bool,
    pub seed: Option<[u8; 32]>,
}

/// Serializable recursive finalize job (folds global `MemScrub` into the root continuation proof).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FinalizeJob {
    pub root_stmt: ContinuationStatement,
    pub root_proof: RecursiveNodeProof,
    pub mem_scrub: MemScrubArtifact,
    pub zk: bool,
    pub seed: Option<[u8; 32]>,
}

/// Recursive intermediate node proof (Non-ZK or 120-bit ZK).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum RecursiveNodeProof {
    NonZk(Box<CommittedProof>),
    Zk(Box<CommittedZkProof>),
}

/// Stateful, checkpoint-resumable coordinator driving distributed multi-worker continuation proving.
#[derive(Clone, Debug)]
pub struct DistributedCoordinator {
    state: CoordinatorCheckpoint,
}

impl DistributedCoordinator {
    /// Plan a new distributed continuation proving run from `(pk, stdin)`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        pk: &ProvingKey,
        committed_rom: Option<&CommittedRom>,
        stdin: &StdinBuilder,
        window_log_cycles: usize,
        max_segments: usize,
        zk: bool,
        tree_challenges: bool,
        seed: Option<[u8; 32]>,
    ) -> Result<Self, SdkError> {
        let mut hints = stdin.to_hint_tape();
        let mut rng_opt = if zk {
            Some(match seed {
                Some(s) => ZkRng::from_seed(s),
                None => ZkRng::from_os(),
            })
        } else {
            None
        };
        let plan = plan_distributed_continuation(
            pk.rom(),
            committed_rom,
            pk.initial_ram(),
            &mut hints,
            window_log_cycles,
            max_segments,
            zk,
            tree_challenges,
            rng_opt.as_mut(),
        )?;
        let n = plan.segment_jobs.len();
        Ok(Self {
            state: CoordinatorCheckpoint {
                plan,
                segment_commit_roots: vec![None; n],
                scrub_commit_root: None,
                global_challenges: None,
                segment_proofs: vec![None; n],
                scrub_proof: None,
            },
        })
    }

    /// Number of continuation segments in this job.
    pub fn num_segments(&self) -> usize {
        self.state.plan.segment_jobs.len()
    }

    /// Access the underlying immutable [`DistributedPlan`].
    pub fn plan(&self) -> &DistributedPlan {
        &self.state.plan
    }

    /// Access the derived global [`MemContChallenges`] once Pass-1 commits finish.
    pub fn global_challenges(&self) -> Option<&MemContChallenges> {
        self.state.global_challenges.as_ref()
    }

    /// Return all Pass-1 segment commit jobs not yet completed.
    pub fn pending_commit_jobs(&self) -> Vec<DistributedSegmentJob> {
        self.state
            .plan
            .segment_jobs
            .iter()
            .enumerate()
            .filter(|(i, _)| self.state.segment_commit_roots[*i].is_none())
            .map(|(_, j)| j.clone())
            .collect()
    }

    /// Return the Pass-1 `MemScrub` commit job if not yet completed.
    pub fn pending_scrub_commit_job(&self) -> Option<DistributedMemScrubJob> {
        if self.state.scrub_commit_root.is_none() {
            Some(self.state.plan.scrub_job.clone())
        } else {
            None
        }
    }

    /// Record a completed Pass-1 segment commit root; automatically derives global challenges
    /// once all `S` segment roots and the scrub root are present.
    pub fn submit_commit_artifact(
        &mut self,
        pk: &ProvingKey,
        artifact: SegmentCommitArtifact,
    ) -> Result<(), SdkError> {
        if artifact.seg_idx >= self.state.segment_commit_roots.len() {
            return Err(SdkError::Verify("segment commit index out of range"));
        }
        self.state.segment_commit_roots[artifact.seg_idx] = Some(artifact.commitment_root);
        self.maybe_derive_challenges(pk);
        Ok(())
    }

    /// Record the completed Pass-1 `MemScrub` commitment root; automatically derives global
    /// challenges once all `S` segment roots are also present.
    pub fn submit_scrub_commit_root(&mut self, pk: &ProvingKey, root: [u8; 32]) {
        self.state.scrub_commit_root = Some(root);
        self.maybe_derive_challenges(pk);
    }

    fn maybe_derive_challenges(&mut self, pk: &ProvingKey) {
        if self.state.global_challenges.is_some() {
            return;
        }
        let Some(scrub_root) = self.state.scrub_commit_root else {
            return;
        };
        if self.state.segment_commit_roots.iter().any(|r| r.is_none()) {
            return;
        }
        let roots: Vec<[u8; 32]> = self
            .state
            .segment_commit_roots
            .iter()
            .map(|r| r.unwrap())
            .collect();
        self.state.global_challenges = Some(derive_distributed_challenges(
            pk.rom(),
            &self.state.plan,
            &roots,
            &scrub_root,
        ));
    }

    /// Return all Pass-2 segment prove jobs not yet completed (empty until Pass 1 completes).
    pub fn pending_prove_jobs(&self) -> Vec<(DistributedSegmentJob, MemContChallenges)> {
        let Some(ch) = self.state.global_challenges else {
            return Vec::new();
        };
        self.state
            .plan
            .segment_jobs
            .iter()
            .enumerate()
            .filter(|(i, _)| self.state.segment_proofs[*i].is_none())
            .map(|(_, j)| (j.clone(), ch))
            .collect()
    }

    /// Return the Pass-2 `MemScrub` prove job once Pass 1 completes and scrub is unproved.
    pub fn pending_scrub_prove_job(&self) -> Option<(DistributedMemScrubJob, MemContChallenges)> {
        let ch = self.state.global_challenges?;
        if self.state.scrub_proof.is_none() {
            Some((self.state.plan.scrub_job.clone(), ch))
        } else {
            None
        }
    }

    /// Record a completed Pass-2 segment proof artifact.
    pub fn submit_proof_artifact(
        &mut self,
        seg_idx: usize,
        artifact: SegmentProofArtifact,
    ) -> Result<(), SdkError> {
        if seg_idx >= self.state.segment_proofs.len() {
            return Err(SdkError::Verify("segment proof index out of range"));
        }
        let expected_root = self
            .state
            .segment_commit_roots
            .get(seg_idx)
            .and_then(|r| *r)
            .ok_or(SdkError::Verify(
                "Pass-1 segment commitment root missing before Pass-2 proof submission",
            ))?;
        let expected_boundary = &self.state.plan.segment_jobs[seg_idx].boundary;
        match (&artifact, self.state.plan.zk) {
            (SegmentProofArtifact::Zk(sp), true) => {
                if sp.proof.commitment.root != expected_root || &sp.boundary != expected_boundary {
                    return Err(SdkError::Verify(
                        "worker Pass-2 ZK proof commitment root or boundary mismatch with Pass-1",
                    ));
                }
            }
            (SegmentProofArtifact::NonZk(sp), false) => {
                if sp.proof.commitment.root != expected_root || &sp.boundary != expected_boundary {
                    return Err(SdkError::Verify(
                        "worker Pass-2 proof commitment root or boundary mismatch with Pass-1",
                    ));
                }
            }
            _ => {
                return Err(SdkError::Verify(
                    "segment proof artifact ZK mode mismatch with plan",
                ))
            }
        }
        self.state.segment_proofs[seg_idx] = Some(artifact);
        Ok(())
    }

    /// Record the completed Pass-2 `MemScrub` proof artifact.
    pub fn submit_scrub_proof(&mut self, artifact: MemScrubArtifact) -> Result<(), SdkError> {
        let expected_scrub_root = self.state.scrub_commit_root.ok_or(SdkError::Verify(
            "Pass-1 scrub commitment root missing before Pass-2 scrub submission",
        ))?;
        match (&artifact, self.state.plan.zk) {
            (MemScrubArtifact::Zk(sp), true) => {
                if sp.commitment.root != expected_scrub_root {
                    return Err(SdkError::Verify(
                        "worker Pass-2 ZK scrub commitment root mismatch with Pass-1",
                    ));
                }
            }
            (MemScrubArtifact::NonZk(sp), false) => {
                if sp.commitment.root != expected_scrub_root {
                    return Err(SdkError::Verify(
                        "worker Pass-2 scrub commitment root mismatch with Pass-1",
                    ));
                }
            }
            _ => {
                return Err(SdkError::Verify(
                    "scrub proof artifact ZK mode mismatch with plan",
                ))
            }
        }
        self.state.scrub_proof = Some(artifact);
        Ok(())
    }

    /// Return `true` when every segment proof and the global `MemScrub` proof have been submitted.
    pub fn is_complete(&self) -> bool {
        self.state.scrub_proof.is_some()
            && self.state.segment_proofs.iter().all(|p| p.is_some())
    }

    /// Atomically persist the current checkpoint to `path` (temp file + rename).
    pub fn save_checkpoint(&self, path: &Path) -> Result<(), SdkError> {
        let bytes = bincode::serialize(&self.state)?;
        let tmp = path.with_extension("ckpt.tmp");
        fs::write(&tmp, &bytes).map_err(|_| SdkError::Verify("failed to write checkpoint file"))?;
        fs::rename(&tmp, path).map_err(|_| SdkError::Verify("failed to commit checkpoint file"))?;
        Ok(())
    }

    /// Restore a coordinator cleanly from a previously persisted checkpoint file.
    pub fn load_checkpoint(path: &Path) -> Result<Self, SdkError> {
        let bytes =
            fs::read(path).map_err(|_| SdkError::Verify("failed to read checkpoint file"))?;
        let state: CoordinatorCheckpoint = crate::bincode_deserialize_limited(&bytes)?;
        Ok(Self { state })
    }

    /// Assemble all completed worker artifacts into a final verifiable [`ProofBundle`].
    pub fn assemble_bundle(&self) -> Result<ProofBundle, SdkError> {
        if !self.is_complete() {
            return Err(SdkError::Verify(
                "cannot assemble ProofBundle before all segment and scrub proofs complete",
            ));
        }
        let executed_cycles: usize = self
            .state
            .plan
            .segment_jobs
            .iter()
            .map(|j| j.boundary.active_cycles)
            .sum();
        let public_outputs = PublicOutputs::from_digest(self.state.plan.public_io_digest);

        if self.state.plan.zk {
            let mut segs = Vec::with_capacity(self.state.segment_proofs.len());
            for opt in &self.state.segment_proofs {
                match opt.as_ref().unwrap() {
                    SegmentProofArtifact::Zk(p) => segs.push((**p).clone()),
                    _ => return Err(SdkError::Verify("expected ZK segment proof")),
                }
            }
            let scrub = match self.state.scrub_proof.as_ref().unwrap() {
                MemScrubArtifact::Zk(s) => (**s).clone(),
                _ => return Err(SdkError::Verify("expected ZK scrub proof")),
            };
            let proof = assemble_distributed_zk(&self.state.plan, segs, scrub)?;
            let kind = if self.state.plan.use_tree_challenges {
                ProofKind::SegmentedZkTree(proof)
            } else {
                ProofKind::SegmentedZk(proof)
            };
            Ok(ProofBundle {
                public_outputs,
                kind,
                executed_cycles,
            })
        } else {
            let mut segs = Vec::with_capacity(self.state.segment_proofs.len());
            for opt in &self.state.segment_proofs {
                match opt.as_ref().unwrap() {
                    SegmentProofArtifact::NonZk(p) => segs.push((**p).clone()),
                    _ => return Err(SdkError::Verify("expected Non-ZK segment proof")),
                }
            }
            let scrub = match self.state.scrub_proof.as_ref().unwrap() {
                MemScrubArtifact::NonZk(s) => (**s).clone(),
                _ => return Err(SdkError::Verify("expected Non-ZK scrub proof")),
            };
            let proof = assemble_distributed_nonzk(&self.state.plan, segs, scrub)?;
            let kind = if self.state.plan.use_tree_challenges {
                ProofKind::SegmentedTree(proof)
            } else {
                ProofKind::Segmented(proof)
            };
            Ok(ProofBundle {
                public_outputs,
                kind,
                executed_cycles,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ProverClient;
    use magnetar_fast::sparse_ram::SparseInitialRam;
    use magnetar_spec::syscall::{SYS_COMMIT, SYS_EXIT, SYS_HINT};
    use magnetar_spec::{Instruction, MachineConfig, Op, ProgramImage};

    #[test]
    fn distributed_coordinator_multi_worker_crash_recovery_and_verify() {
        let enc = |op: Op, rd: u8, rs1: u8, rs2: u8, imm: i64| -> u32 {
            Instruction { op, rd, rs1, rs2, imm, shamt: 0 }.encode()
        };
        let rom_base = 0x1000u64;
        let ram_base = 0x1000_0000u64;
        // Loop 40 times accumulating RAM[0] += x, then commit result via SYS_COMMIT
        let prog = vec![
            enc(Op::Lui, 5, 0, 0, ram_base as i64),
            enc(Op::Addi, 17, 0, 0, SYS_HINT as i64),
            enc(Op::Ecall, 0, 0, 0, 0),
            enc(Op::Addi, 1, 10, 0, 0),  // x1 = seed
            enc(Op::Addi, 2, 0, 0, 40),  // x2 = loop counter
            // loop (pc = rom_base + 20):
            enc(Op::Ld, 3, 5, 0, 0),
            enc(Op::Add, 3, 3, 1, 0),
            enc(Op::Sd, 0, 5, 3, 0),
            enc(Op::Addi, 2, 2, 0, -1),
            enc(Op::Bne, 0, 2, 0, -16),
            // commit & exit:
            enc(Op::Add, 10, 5, 0, 0),
            enc(Op::Addi, 17, 0, 0, SYS_COMMIT as i64),
            enc(Op::Ecall, 0, 0, 0, 0),
            enc(Op::Addi, 17, 0, 0, SYS_EXIT as i64),
            enc(Op::Ecall, 0, 0, 0, 0),
        ];
        let cfg = MachineConfig {
            entry: rom_base,
            rom_base,
            ram_base,
            ram_size: 1 << 11,
            stack_top: ram_base + (1 << 11),
            max_cycles: 4096,
        };
        let client = ProverClient::new();
        let (pk, vk) = client
            .setup_program(&ProgramImage::new(rom_base, prog), &cfg, 8, SparseInitialRam::new())
            .unwrap();
        let mut stdin = StdinBuilder::new();
        stdin.write_u64(7);

        let ckpt_path = std::env::temp_dir().join(format!(
            "magnetar-dist-ckpt-{}.bin",
            std::process::id()
        ));

        // 1. Plan 120-bit ZK tree-challenge distributed continuation (`>= 3` segments at 2^6=64 cyc)
        let mut coord = DistributedCoordinator::new(
            &pk,
            None,
            &stdin,
            6,
            32,
            true,
            true,
            Some([0x5Au8; 32]),
        )
        .expect("plan distributed");
        assert!(coord.num_segments() >= 3);

        // Worker pool 1 commits first 2 segments (round-tripping jobs through bincode!)
        let commit_jobs = coord.pending_commit_jobs();
        for raw_job in &commit_jobs[..2] {
            let wire_job = bincode::serialize(raw_job).unwrap();
            let job: DistributedSegmentJob = bincode::deserialize(&wire_job).unwrap();
            let art = worker_commit_segment(pk.rom(), &job).unwrap();
            let wire_art = bincode::serialize(&art).unwrap();
            coord
                .submit_commit_artifact(&pk, bincode::deserialize(&wire_art).unwrap())
                .unwrap();
        }
        // Simulated crash #1 mid-Pass-1! Save checkpoint & drop coordinator.
        coord.save_checkpoint(&ckpt_path).unwrap();
        drop(coord);

        // Reload coordinator after crash #1: only remaining commits should be pending!
        let mut coord = DistributedCoordinator::load_checkpoint(&ckpt_path).unwrap();
        assert_eq!(coord.pending_commit_jobs().len(), coord.num_segments() - 2);
        assert!(coord.global_challenges().is_none());

        // Worker pool 2 completes remaining Pass-1 commits + MemScrub commit
        for job in coord.pending_commit_jobs() {
            let art = worker_commit_segment(pk.rom(), &job).unwrap();
            coord.submit_commit_artifact(&pk, art).unwrap();
        }
        let scrub_job = coord.pending_scrub_commit_job().unwrap();
        let scrub_root = worker_commit_mem_scrub(&scrub_job).unwrap();
        coord.submit_scrub_commit_root(&pk, scrub_root);
        assert!(coord.global_challenges().is_some());

        // Worker pool 1 proves ONLY segment 0, then simulated crash #2!
        let prove_jobs = coord.pending_prove_jobs();
        let (job0, ch0) = &prove_jobs[0];
        let art0 = worker_prove_segment(pk.rom(), None, job0, ch0).unwrap();
        let wire_art0 = bincode::serialize(&art0).unwrap();
        coord
            .submit_proof_artifact(job0.seg_idx, bincode::deserialize(&wire_art0).unwrap())
            .unwrap();
        coord.save_checkpoint(&ckpt_path).unwrap();
        drop(coord);

        // Reload after crash #2: segment 0 is already done! Worker pool 2 proves remaining + scrub.
        let mut coord = DistributedCoordinator::load_checkpoint(&ckpt_path).unwrap();
        assert_eq!(coord.pending_prove_jobs().len(), coord.num_segments() - 1);
        for (job, ch) in coord.pending_prove_jobs() {
            let art = worker_prove_segment(pk.rom(), None, &job, &ch).unwrap();
            coord.submit_proof_artifact(job.seg_idx, art).unwrap();
        }
        let (s_job, s_ch) = coord.pending_scrub_prove_job().unwrap();
        let s_art = worker_prove_mem_scrub(
            &coord.plan().rom_digest,
            &coord.plan().public_ram_digest,
            &s_job,
            &s_ch,
        )
        .unwrap();
        coord.submit_scrub_proof(s_art).unwrap();
        assert!(coord.is_complete());

        // Assemble final ZK-segment ProofBundle and verify with ProverClient::verify!
        let bundle = coord.assemble_bundle().unwrap();
        assert!(!bundle.is_zk());
        assert!(bundle.has_zk_segments());
        assert!(bundle.is_segmented());
        assert_eq!(bundle.public_outputs.as_u64s()[0], 40 * 7);
        client
            .verify(&vk, &bundle)
            .expect("distributed crash-recovered 120-bit ZK continuation proof MUST verify!");

        let _ = fs::remove_file(&ckpt_path);
    }
}
