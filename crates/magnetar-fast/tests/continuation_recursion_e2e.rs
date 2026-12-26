use std::path::PathBuf;
use std::time::Instant;

use magnetar_fast::continuation::{
    derive_mem_cont_challenges_tree, fold_continuation_cm_tree, leaf_continuation_cm,
    prove_segmented_with_hints_tree, prove_segmented_with_hints_zk_tree, verify_segmented_tree,
    verify_segmented_zk_tree,
};
use magnetar_fast::field::Gf128;
use magnetar_fast::magnetar::rom_digest;
use magnetar_fast::rng::ZkRng;
use magnetar_fast::rv64i::{preprocess_rv64i, HintTape, PreprocessedRom};
use magnetar_fast::sparse_ram::SparseInitialRam;
use magnetar_fast::tree_recursion::{
    verify_committed_magnetar_with_rom_header, verify_committed_magnetar_zk_with_rom_header,
    ContinuationRecursiveProver,
};
use magnetar_spec::syscall::{SYS_COMMIT, SYS_EXIT, SYS_HINT};
use magnetar_spec::{Instruction, MachineConfig, Op, ProgramImage};

fn enc(op: Op, rd: u8, rs1: u8, rs2: u8, imm: i64, shamt: u8) -> u32 {
    Instruction {
        op,
        rd,
        rs1,
        rs2,
        imm,
        shamt,
    }
    .encode()
}

fn cont_elf_bytes(name: &str) -> Vec<u8> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let elf_path = manifest_dir
        .join("../magnetar-recursion-guest/target/riscv64i-unknown-none-elf/release")
        .join(name);
    std::fs::read(&elf_path).unwrap_or_else(|e| {
        panic!(
            "Failed to read continuation recursion ELF at {}: {e}\nRun `bash crates/magnetar-recursion-guest/build-elf.sh` first.",
            elf_path.display()
        )
    })
}

/// Build an RV64I app with cross-segment RAM reads/writes, `SYS_HINT`, and `SYS_COMMIT`.
/// With `iters = 3` and `window_log_cycles = 5` (32 cycles/segment), it spans 2 segments.
/// With `iters = 1` and `window_log_cycles = 6` (64 cycles/segment), it fits in 1 segment.
fn build_cont_app(iters: i64) -> (PreprocessedRom, SparseInitialRam, Vec<u64>) {
    let rom_base = 0x1000u64;
    let ram_base = 0x1000_0000u64;
    let ram_addr_bits = 12;
    let prog = vec![
        enc(Op::Lui, 10, 0, 0, ram_base as i64, 0),
        enc(Op::Addi, 17, 0, 0, SYS_HINT as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
        enc(Op::Addi, 5, 10, 0, 0, 0),
        enc(Op::Lui, 10, 0, 0, ram_base as i64, 0),
        enc(Op::Sd, 0, 10, 5, 64, 0),
        enc(Op::Addi, 8, 0, 0, iters, 0),
        // loop (idx 7):
        enc(Op::Ld, 7, 10, 0, 64, 0),
        enc(Op::Addi, 7, 7, 0, 1, 0),
        enc(Op::Sd, 0, 10, 7, 64, 0),
        enc(Op::Addi, 8, 8, 0, -1, 0),
        enc(Op::Bne, 0, 8, 0, -16, 0),
        enc(Op::Ld, 7, 10, 0, 64, 0),
        enc(Op::Ld, 9, 10, 0, 128, 0), // init_ram word 16
        enc(Op::Add, 7, 7, 9, 0, 0),
        enc(Op::Sd, 0, 10, 7, 0, 0),
        enc(Op::Addi, 17, 0, 0, SYS_COMMIT as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
        enc(Op::Addi, 17, 0, 0, SYS_EXIT as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
    ];
    let cfg = MachineConfig {
        entry: rom_base,
        rom_base,
        ram_base,
        ram_size: 1 << (ram_addr_bits + 3),
        stack_top: ram_base + (1 << (ram_addr_bits + 3)),
        max_cycles: 512,
    };
    let rom = preprocess_rv64i(&ProgramImage::new(rom_base, prog), &cfg, ram_addr_bits).unwrap();
    let init_ram = SparseInitialRam::from_pairs(vec![(16, 0x1000)]);
    (rom, init_ram, vec![42])
}

#[test]
#[cfg(not(debug_assertions))]
fn real_riscv_elf_cont_lift_prove_and_join_exec_nonzk() {
    let lift_elf = cont_elf_bytes("magnetar-recursion-cont-lift-guest");
    let join_elf = cont_elf_bytes("magnetar-recursion-cont-join-guest");
    let prover = ContinuationRecursiveProver::from_elf_bytes(&lift_elf, &join_elf, 1 << 26).unwrap();

    // 1. 2-segment continuation: REAL bare-metal lift prove × 2 + bare-metal MergeCont exec + tamper
    let (rom, init_ram, hints) = build_cont_app(3);
    let mut ht = HintTape::new(hints);
    let (seg_proof, _) = prove_segmented_with_hints_tree(&rom, &init_ram, &mut ht, 5, 8).unwrap();
    assert_eq!(seg_proof.segments.len(), 2);
    verify_segmented_tree(&rom, &init_ram, &seg_proof).unwrap();

    let app_rom_d = rom_digest(&rom);
    let app_ram_d = init_ram.digest(rom.ram_addr_bits);
    let leaf_cms: Vec<[u8; 32]> = seg_proof
        .segments
        .iter()
        .enumerate()
        .map(|(s, seg)| {
            leaf_continuation_cm(s as u64, &seg.boundary.digest(), &seg.proof.commitment.root)
        })
        .collect();
    let cm_root = fold_continuation_cm_tree(&leaf_cms);
    let global_ch = derive_mem_cont_challenges_tree(
        &app_rom_d,
        &app_ram_d,
        2,
        &cm_root,
        &seg_proof.mem_scrub.commitment.root,
    );

    let t0 = Instant::now();
    let (s0, p0, c0) = prover
        .wrap_cont_seg(&rom, app_ram_d, 5, 2, &global_ch, &seg_proof.segments[0])
        .expect("bare-metal wrap_cont_seg(0)");
    let (s1, p1, c1) = prover
        .wrap_cont_seg(&rom, app_ram_d, 5, 2, &global_ch, &seg_proof.segments[1])
        .expect("bare-metal wrap_cont_seg(1)");
    eprintln!(
        "[cont-nonzk] lift(0)={c0} cyc, lift(1)={c1} cyc, total lift prove={:.2?}",
        t0.elapsed()
    );
    verify_committed_magnetar_with_rom_header(
        &prover.lift.verifier_committed_rom.header,
        &prover.lift.verifier_init_ram,
        &p0,
        Some(&prover.lift.verifier_r1cs),
    )
    .expect("host verify lift(0)");
    verify_committed_magnetar_with_rom_header(
        &prover.lift.verifier_committed_rom.header,
        &prover.lift.verifier_init_ram,
        &p1,
        Some(&prover.lift.verifier_r1cs),
    )
    .expect("host verify lift(1)");

    let (merged_stmt, merge_exec) = prover
        .execute_merge_cont(&s0, &p0, &s1, &p1)
        .expect("bare-metal execute_merge_cont");
    assert_eq!(merged_stmt.start_seg_idx, 0);
    assert_eq!(merged_stmt.end_seg_idx, 2);
    assert_eq!(merged_stmt.cm_root, cm_root);
    assert_eq!(merged_stmt.pub_io_digest, seg_proof.public_io_digest);
    eprintln!(
        "[cont-nonzk] bare-metal MergeCont executed {} cycles (pad 2^{})",
        merge_exec.trace.executed_cycles, merge_exec.trace.log_cycles
    );

    // Tamper check on MergeCont: swapped child order must trap!
    assert!(prover.execute_merge_cont(&s1, &p1, &s0, &p0).is_err());

    // 2. Single-segment continuation (S=1): REAL bare-metal lift prove -> bare-metal FinalizeCont exec + tamper
    let (rom1, init_ram1, hints1) = build_cont_app(1);
    let mut ht1 = HintTape::new(hints1);
    let (seg1, _) = prove_segmented_with_hints_tree(&rom1, &init_ram1, &mut ht1, 6, 8).unwrap();
    assert_eq!(seg1.segments.len(), 1);
    let app_rom_d1 = rom_digest(&rom1);
    let app_ram_d1 = init_ram1.digest(rom1.ram_addr_bits);
    let cm1 = leaf_continuation_cm(0, &seg1.segments[0].boundary.digest(), &seg1.segments[0].proof.commitment.root);
    let ch1 = derive_mem_cont_challenges_tree(
        &app_rom_d1,
        &app_ram_d1,
        1,
        &cm1,
        &seg1.mem_scrub.commitment.root,
    );
    let (acc1, acc1_proof, _) = prover
        .wrap_cont_seg(&rom1, app_ram_d1, 6, 1, &ch1, &seg1.segments[0])
        .expect("bare-metal wrap_cont_seg(S=1)");
    let (fin1_stmt, fin1_exec) = prover
        .execute_finalize_cont(&acc1, &acc1_proof, &init_ram1, rom1.ram_addr_bits, &seg1.mem_scrub)
        .expect("bare-metal execute_finalize_cont(S=1)");
    assert_eq!(fin1_stmt.is_finalized, 1);
    assert_eq!(fin1_stmt.pub_io_digest, seg1.public_io_digest);
    eprintln!(
        "[cont-nonzk] bare-metal FinalizeCont(S=1) executed {} cycles (pad 2^{})",
        fin1_exec.trace.executed_cycles, fin1_exec.trace.log_cycles
    );

    // Tamper MemScrub -> bare-metal FinalizeCont MUST trap!
    let mut bad_scrub = seg1.mem_scrub.clone();
    bad_scrub.init_ram_eval += Gf128::ONE;
    assert!(prover
        .execute_finalize_cont(&acc1, &acc1_proof, &init_ram1, rom1.ram_addr_bits, &bad_scrub)
        .is_err());
}

#[test]
#[cfg(not(debug_assertions))]
fn real_riscv_elf_cont_lift_prove_and_join_exec_zk() {
    let lift_elf = cont_elf_bytes("magnetar-recursion-cont-lift-zk-guest");
    let join_elf = cont_elf_bytes("magnetar-recursion-cont-join-zk-guest");
    let prover = ContinuationRecursiveProver::from_elf_bytes(&lift_elf, &join_elf, 1 << 27).unwrap();

    // 1. 2-segment 120-bit ZK continuation: REAL bare-metal lift_zk prove × 2 + bare-metal MergeContZk exec + tamper
    let (rom, init_ram, hints) = build_cont_app(3);
    let mut ht = HintTape::new(hints);
    let mut rng = ZkRng::from_seed([0x71u8; 32]);
    let (seg_proof, _) =
        prove_segmented_with_hints_zk_tree(&rom, &init_ram, &mut ht, 5, 8, &mut rng).unwrap();
    assert_eq!(seg_proof.segments.len(), 2);
    verify_segmented_zk_tree(&rom, &init_ram, &seg_proof).unwrap();

    let app_rom_d = rom_digest(&rom);
    let app_ram_d = init_ram.digest(rom.ram_addr_bits);
    let leaf_cms: Vec<[u8; 32]> = seg_proof
        .segments
        .iter()
        .enumerate()
        .map(|(s, seg)| {
            leaf_continuation_cm(
                s as u64,
                &seg.boundary_commitment.digest,
                &seg.proof.commitment.root,
            )
        })
        .collect();
    let cm_root = fold_continuation_cm_tree(&leaf_cms);
    let global_ch = derive_mem_cont_challenges_tree(
        &app_rom_d,
        &app_ram_d,
        2,
        &cm_root,
        &seg_proof.mem_scrub.commitment.root,
    );

    let t0 = Instant::now();
    let (s0, p0, c0) = prover
        .wrap_cont_seg_zk(
            &rom,
            app_ram_d,
            5,
            2,
            &global_ch,
            &seg_proof.segments[0],
            &mut rng,
        )
        .expect("bare-metal wrap_cont_seg_zk(0)");
    let (s1, p1, c1) = prover
        .wrap_cont_seg_zk(
            &rom,
            app_ram_d,
            5,
            2,
            &global_ch,
            &seg_proof.segments[1],
            &mut rng,
        )
        .expect("bare-metal wrap_cont_seg_zk(1)");
    eprintln!(
        "[cont-zk] lift_zk(0)={c0} cyc, lift_zk(1)={c1} cyc, total lift_zk prove={:.2?}",
        t0.elapsed()
    );
    verify_committed_magnetar_zk_with_rom_header(
        &prover.lift.verifier_committed_rom.header,
        &prover.lift.verifier_init_ram,
        &p0,
        Some(&prover.lift.verifier_r1cs),
    )
    .expect("host verify lift_zk(0)");
    verify_committed_magnetar_zk_with_rom_header(
        &prover.lift.verifier_committed_rom.header,
        &prover.lift.verifier_init_ram,
        &p1,
        Some(&prover.lift.verifier_r1cs),
    )
    .expect("host verify lift_zk(1)");

    let (merged_stmt, merge_exec) = prover
        .execute_merge_cont_zk(&s0, &p0, &s1, &p1)
        .expect("bare-metal execute_merge_cont_zk");
    // [HIGH-1] / [HIGH-2]: ZK ContinuationStatement hides intermediate MPCs and closes the telescoping salt ring!
    assert_eq!((s0.start_mpc, s0.final_mpc, s0.next_mpc), (0, 0, 0));
    assert_eq!((s1.start_mpc, s1.final_mpc, s1.next_mpc), (0, 0, 0));
    assert_eq!(s0.end_regs_digest, s1.start_regs_digest);
    assert_eq!(merged_stmt.start_regs_digest, merged_stmt.end_regs_digest);
    assert_eq!(merged_stmt.start_seg_idx, 0);
    assert_eq!(merged_stmt.end_seg_idx, 2);
    assert_eq!(merged_stmt.cm_root, cm_root);
    assert_eq!(merged_stmt.pub_io_digest, seg_proof.public_io_digest);
    eprintln!(
        "[cont-zk] bare-metal MergeContZk executed {} cycles (pad 2^{})",
        merge_exec.trace.executed_cycles, merge_exec.trace.log_cycles
    );

    // Tamper check on MergeContZk
    assert!(prover.execute_merge_cont_zk(&s1, &p1, &s0, &p0).is_err());

    // 2. Single-segment ZK continuation (S=1): REAL bare-metal lift_zk prove -> bare-metal FinalizeContZk exec + tamper
    let (rom1, init_ram1, hints1) = build_cont_app(1);
    let mut ht1 = HintTape::new(hints1);
    let (seg1, _) =
        prove_segmented_with_hints_zk_tree(&rom1, &init_ram1, &mut ht1, 6, 8, &mut rng).unwrap();
    assert_eq!(seg1.segments.len(), 1);
    let app_rom_d1 = rom_digest(&rom1);
    let app_ram_d1 = init_ram1.digest(rom1.ram_addr_bits);
    let cm1 = leaf_continuation_cm(
        0,
        &seg1.segments[0].boundary_commitment.digest,
        &seg1.segments[0].proof.commitment.root,
    );
    let ch1 = derive_mem_cont_challenges_tree(
        &app_rom_d1,
        &app_ram_d1,
        1,
        &cm1,
        &seg1.mem_scrub.commitment.root,
    );
    let (acc1, acc1_proof, _) = prover
        .wrap_cont_seg_zk(
            &rom1,
            app_ram_d1,
            6,
            1,
            &ch1,
            &seg1.segments[0],
            &mut rng,
        )
        .expect("bare-metal wrap_cont_seg_zk(S=1)");
    let (fin1_stmt, fin1_exec) = prover
        .execute_finalize_cont_zk(
            &acc1,
            &acc1_proof,
            &init_ram1,
            rom1.ram_addr_bits,
            &seg1.mem_scrub,
        )
        .expect("bare-metal execute_finalize_cont_zk(S=1)");
    assert_eq!(fin1_stmt.is_finalized, 1);
    assert_eq!(fin1_stmt.pub_io_digest, seg1.public_io_digest);
    eprintln!(
        "[cont-zk] bare-metal FinalizeContZk(S=1) executed {} cycles (pad 2^{})",
        fin1_exec.trace.executed_cycles, fin1_exec.trace.log_cycles
    );

    // Tamper MemScrubZk -> bare-metal FinalizeContZk MUST trap!
    let mut bad_scrub = seg1.mem_scrub.clone();
    bad_scrub.init_ram_eval += Gf128::ONE;
    assert!(prover
        .execute_finalize_cont_zk(&acc1, &acc1_proof, &init_ram1, rom1.ram_addr_bits, &bad_scrub)
        .is_err());
}

#[test]
#[ignore]
#[cfg(not(debug_assertions))]
fn real_riscv_elf_cont_full_compress_nonzk_and_zk() {
    // Full E2E tree compression + succinct O(1) root verification (Non-ZK + 120-bit ZK).
    let lift_elf = cont_elf_bytes("magnetar-recursion-cont-lift-guest");
    let join_elf = cont_elf_bytes("magnetar-recursion-cont-join-guest");
    let prover = ContinuationRecursiveProver::from_elf_bytes(&lift_elf, &join_elf, 1 << 26).unwrap();

    let (rom, init_ram, hints) = build_cont_app(3);
    let mut ht = HintTape::new(hints);
    let (seg_proof, _) = prove_segmented_with_hints_tree(&rom, &init_ram, &mut ht, 5, 8).unwrap();
    let (stmt, root_proof) = prover
        .compress_continuation_with_concurrency(&rom, &init_ram, &seg_proof, 1, 1)
        .expect("full compress_continuation");
    prover
        .verify_continuation_root(&stmt, &root_proof)
        .expect("O(1) verify_continuation_root");

    let mut bad_stmt = stmt;
    bad_stmt.pub_io_digest[0] ^= 1;
    assert!(prover.verify_continuation_root(&bad_stmt, &root_proof).is_err());

    let lift_zk = cont_elf_bytes("magnetar-recursion-cont-lift-zk-guest");
    let join_zk = cont_elf_bytes("magnetar-recursion-cont-join-zk-guest");
    let zk_prover =
        ContinuationRecursiveProver::from_elf_bytes(&lift_zk, &join_zk, 1 << 27).unwrap();
    let mut ht2 = HintTape::new(vec![42]);
    let mut rng = ZkRng::from_seed([0x72u8; 32]);
    let (seg_zk, _) =
        prove_segmented_with_hints_zk_tree(&rom, &init_ram, &mut ht2, 5, 8, &mut rng).unwrap();
    let (zk_stmt, zk_root) = zk_prover
        .compress_continuation_zk_with_concurrency(&rom, &init_ram, &seg_zk, &mut rng, 1, 1)
        .expect("full compress_continuation_zk");
    zk_prover
        .verify_continuation_root_zk(&zk_stmt, &zk_root)
        .expect("O(1) verify_continuation_root_zk");
}
