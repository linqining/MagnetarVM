use std::path::PathBuf;
use std::time::Instant;

use magnetar_fast::elf::load_elf64_riscv;
use magnetar_fast::guest_wire::encode_wrap_leaf_hint;
use magnetar_fast::precompile::PrecompileConfig;
use magnetar_fast::rv64i::{
    build_dual_cpu_r1cs, execute_to_halt_auto_pad, preprocess_rv64i_with_precompiles, HintTape,
    PreprocessedRom, REG_PUB_IO_0,
};
use magnetar_fast::sparse_ram::SparseInitialRam;
use magnetar_fast::tree_recursion::{
    prove_committed_magnetar, verify_committed_magnetar, CommittedProof, RecursionStatement,
    RecursiveProver,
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

fn recursion_elf_bytes() -> Vec<u8> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let elf_path = manifest_dir.join(
        "../magnetar-recursion-guest/target/riscv64i-unknown-none-elf/release/magnetar-recursion-guest",
    );
    std::fs::read(&elf_path).unwrap_or_else(|e| {
        panic!(
            "Failed to read recursive verifier ELF at {}: {e}\nRun `bash crates/magnetar-recursion-guest/build-elf.sh` first.",
            elf_path.display()
        )
    })
}

/// Build a minimal RV64I app program that reads 1 u64 hint via `SYS_HINT`, writes a
/// 32-byte digest at `ram_base`, commits it via `SYS_COMMIT`, and halts via `SYS_EXIT`.
fn build_hint_commit_app() -> (PreprocessedRom, SparseInitialRam, magnetar_fast::rv64i::DualCpuR1cs)
{
    let rom_base = 0x1000u64;
    let ram_base = 0x1000_0000u64;
    let prog = vec![
        enc(Op::Lui, 10, 0, 0, ram_base as i64, 0), // a0 = ram_base
        enc(Op::Addi, 17, 0, 0, SYS_HINT as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),              // a0 = hint_word (clobbers a0)
        enc(Op::Lui, 11, 0, 0, ram_base as i64, 0), // a1 = ram_base
        enc(Op::Sd, 0, 11, 10, 0, 0),               // RAM[0] = hint_word
        enc(Op::Addi, 12, 10, 0, 1, 0),
        enc(Op::Sd, 0, 11, 12, 8, 0),               // RAM[1] = hint_word + 1
        enc(Op::Addi, 10, 11, 0, 0, 0),             // a0 = ram_base (digest ptr)
        enc(Op::Addi, 17, 0, 0, SYS_COMMIT as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
        enc(Op::Addi, 17, 0, 0, SYS_EXIT as i64, 0),
        enc(Op::Addi, 10, 0, 0, 0, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
    ];
    let cfg = MachineConfig {
        entry: rom_base,
        rom_base,
        ram_base,
        ram_size: 1 << 19,
        stack_top: ram_base + (1 << 19),
        max_cycles: 256,
    };
    let p_cfg = PrecompileConfig {
        hint: true,
        ..PrecompileConfig::default()
    };
    let rom = preprocess_rv64i_with_precompiles(&ProgramImage::new(rom_base, prog), &cfg, 16, p_cfg)
        .unwrap();
    let init_ram = SparseInitialRam::new();
    let r1cs = build_dual_cpu_r1cs(rom_base, ram_base);
    (rom, init_ram, r1cs)
}

fn prove_base_leaf(
    rom: &PreprocessedRom,
    init_ram: &SparseInitialRam,
    r1cs: &magnetar_fast::rv64i::DualCpuR1cs,
    hint_word: u64,
) -> CommittedProof {
    let mut hint = HintTape::new(vec![hint_word]);
    let seg_exec = execute_to_halt_auto_pad(rom, init_ram, &mut hint, 256).unwrap();
    assert_eq!(seg_exec.end_regs[REG_PUB_IO_0 as usize], hint_word);
    assert_eq!(
        seg_exec.end_regs[REG_PUB_IO_0 as usize + 1],
        hint_word.wrapping_add(1)
    );
    let (committed, _) = prove_committed_magnetar(rom, seg_exec, Some(r1cs)).unwrap();
    verify_committed_magnetar(rom, init_ram, &committed, Some(r1cs)).unwrap();
    committed
}

#[test]
fn committed_proof_roundtrip_and_tamper() {
    let (rom, init_ram, r1cs) = build_hint_commit_app();
    let committed = prove_base_leaf(&rom, &init_ram, &r1cs, 0x1122_3344_5566_7788);

    // Spoofing x36 (first word of SYS_COMMIT public_io_digest) MUST be rejected by RegEndLink.
    let mut tampered = committed.clone();
    tampered.end_regs[REG_PUB_IO_0 as usize] ^= 1;
    assert!(
        verify_committed_magnetar(&rom, &init_ram, &tampered, Some(&r1cs)).is_err(),
        "spoofed end_regs[36] must be rejected"
    );

    // Spoofing x0 != 0 MUST also be rejected.
    let mut bad_x0 = committed.clone();
    bad_x0.end_regs[0] = 1;
    assert!(verify_committed_magnetar(&rom, &init_ram, &bad_x0, Some(&r1cs)).is_err());

    // ELF preprocessing sanity check (all instructions decode cleanly and fit <= 2^16 uops).
    let elf_bytes = recursion_elf_bytes();
    let loaded = load_elf64_riscv(
        &elf_bytes,
        magnetar_fast::tree_recursion::RECURSION_ELF_RAM_ADDR_BITS,
    )
    .expect("ELF must load cleanly as RV64IM");
    let v_rom = loaded.preprocess().expect("ELF ROM must preprocess cleanly");
    let v_ram = loaded.to_sparse_initial_ram().unwrap();
    assert!(
        v_rom.rom_addr_bits <= 24,
        "verifier rom_addr_bits={} exceeds 24",
        v_rom.rom_addr_bits
    );
    eprintln!(
        "[ELF] size={} B, rom_entries={}, rom_addr_bits={}, init_ram_words={}",
        elf_bytes.len(),
        v_rom.entries.len(),
        v_rom.rom_addr_bits,
        v_ram.entries.len(),
    );
}

#[test]
fn real_riscv_elf_wrap_leaf_prove_and_tamper() {
    let elf_bytes = recursion_elf_bytes();
    let prover = RecursiveProver::from_elf_bytes(&elf_bytes, 1 << 23).unwrap();
    let (app_rom, app_init_ram, app_r1cs) = build_hint_commit_app();
    let leaf = prove_base_leaf(&app_rom, &app_init_ram, &app_r1cs, 0xdead_beef_cafe_0001);

    // Execute real ELF verifier directly and check committed SYS_COMMIT digest + tamper trap in all profiles.
    let t_exec = Instant::now();
    let mut hint = encode_wrap_leaf_hint(
        &prover.verifier_rom_digest,
        &prover.verifier_init_ram_digest,
        &app_rom,
        &app_init_ram,
        &leaf,
    );
    let exec_ok = execute_to_halt_auto_pad(
        &prover.verifier_rom,
        &prover.verifier_init_ram,
        &mut hint,
        prover.max_cycles,
    )
    .unwrap_or_else(|e| panic!("wrap_leaf failed: {e:?}"));
    let expected_stmt = RecursionStatement {
        verifier_rom_digest: prover.verifier_rom_digest,
        verifier_init_ram_digest: prover.verifier_init_ram_digest,
        app_rom_digest: magnetar_fast::magnetar::rom_digest(&app_rom),
        app_init_ram_digest: app_init_ram.digest(app_rom.ram_addr_bits),
        folded_io_digest: leaf.public_io_digest(),
        num_verified_proofs: 1,
        recursion_depth: 1,
    };
    assert_eq!(exec_ok.public_io_digest, expected_stmt.digest());
    eprintln!(
        "[wrap_leaf exec] executed_cycles={}, log_cycles={}, elapsed={:.2?}",
        exec_ok.trace.executed_cycles,
        exec_ok.trace.log_cycles,
        t_exec.elapsed()
    );

    // Tamper 1: corrupt a field in leaf_proof -> guest verifier ELF must trap / fail.
    let mut bad_leaf = leaf.clone();
    bad_leaf.end_regs[REG_PUB_IO_0 as usize] ^= 1;
    let mut bad_hint = encode_wrap_leaf_hint(
        &prover.verifier_rom_digest,
        &prover.verifier_init_ram_digest,
        &app_rom,
        &app_init_ram,
        &bad_leaf,
    );
    assert!(
        execute_to_halt_auto_pad(
            &prover.verifier_rom,
            &prover.verifier_init_ram,
            &mut bad_hint,
            prover.max_cycles,
        )
        .is_err(),
        "tampered leaf proof MUST cause guest verifier ELF to trap"
    );

    // Full recursive proving of the verifier trace runs in release builds.
    #[cfg(not(debug_assertions))]
    {
        let t_prove = Instant::now();
        let (stmt, rec_proof, cycles) = prover
            .wrap_leaf(&app_rom, &app_init_ram, &leaf)
            .expect("wrap_leaf recursive prove must succeed");
        let prove_dt = t_prove.elapsed();
        let t_ver = Instant::now();
        prover
            .verify_recursive_root(&stmt, &rec_proof)
            .expect("verify_recursive_root must accept valid wrap_leaf proof");
        let ver_dt = t_ver.elapsed();
        eprintln!(
            "[wrap_leaf prove+verify] cycles={}, log_cycles={}, prove={:.2?}, verify={:.2?}, peak_rss={:.2} GiB",
            cycles,
            rec_proof.proof.log_cycles,
            prove_dt,
            ver_dt,
            magnetar_fast::peak_rss_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
        );
        assert_eq!(stmt, expected_stmt);

        // Tamper 2: mutate statement folded_io_digest -> verify_recursive_root must reject.
        let mut forged_stmt = stmt;
        forged_stmt.folded_io_digest[0] ^= 0xff;
        assert!(prover.verify_recursive_root(&forged_stmt, &rec_proof).is_err());

        // Tamper 3: wrap_leaf API on bad leaf rejects.
        assert!(prover.wrap_leaf(&app_rom, &app_init_ram, &bad_leaf).is_err());
    }
}

#[test]
#[cfg(not(debug_assertions))]
fn real_riscv_elf_self_referential_merge_two_and_ivc() {
    use magnetar_fast::guest_wire::{encode_merge_two_hint, encode_step_ivc_hint};

    let elf_bytes = recursion_elf_bytes();
    let prover = RecursiveProver::from_elf_bytes(&elf_bytes, 1 << 25).unwrap();
    let (app_rom, app_init_ram, app_r1cs) = build_hint_commit_app();

    let leaf_a = prove_base_leaf(&app_rom, &app_init_ram, &app_r1cs, 0xaaaa_bbbb_cccc_0001);
    let leaf_b = prove_base_leaf(&app_rom, &app_init_ram, &app_r1cs, 0xaaaa_bbbb_cccc_0002);
    assert_ne!(leaf_a.public_io_digest(), leaf_b.public_io_digest());

    let (stmt_a, proof_a, _) = prover.wrap_leaf(&app_rom, &app_init_ram, &leaf_a).unwrap();
    let (stmt_b, proof_b, _) = prover.wrap_leaf(&app_rom, &app_init_ram, &leaf_b).unwrap();

    // 1. Pre-check StepIvc guest execution fits within log_cycles <= 25 (<= 28 GiB host RSS).
    let mut ivc_hint = encode_step_ivc_hint(
        &prover.verifier_committed_rom.header,
        &prover.verifier_init_ram,
        &stmt_a,
        &proof_a,
        &app_rom,
        &app_init_ram,
        &leaf_b,
    );
    let ivc_exec = execute_to_halt_auto_pad(
        &prover.verifier_rom,
        &prover.verifier_init_ram,
        &mut ivc_hint,
        1 << 25,
    )
    .expect("step_ivc guest exec must halt cleanly");
    eprintln!(
        "[step_ivc precheck] executed_cycles={}, log_cycles={}",
        ivc_exec.trace.executed_cycles, ivc_exec.trace.log_cycles
    );
    assert!(
        ivc_exec.trace.log_cycles <= 25,
        "step_ivc log_cycles exceeded 25 (ivc={})",
        ivc_exec.trace.log_cycles
    );

    // 2. Full self-referential StepIvc proving & verification (prev wrapped proof + base leaf_b).
    let t_ivc = Instant::now();
    let (ivc_stmt, ivc_proof, ivc_cycles) = prover
        .step_ivc(&stmt_a, &proof_a, &app_rom, &app_init_ram, &leaf_b)
        .expect("step_ivc recursive prove must succeed");
    let ivc_dt = t_ivc.elapsed();
    let t_iv = Instant::now();
    prover
        .verify_recursive_root(&ivc_stmt, &ivc_proof)
        .expect("verify_recursive_root must accept step_ivc depth-2 proof");
    let iv_dt = t_iv.elapsed();
    assert!(ivc_proof.proof.log_cycles <= 25);
    assert_eq!(ivc_stmt.num_verified_proofs, 2);
    assert_eq!(ivc_stmt.recursion_depth, 2);
    let expected_folded =
        RecursionStatement::fold_io_digests(&stmt_a.folded_io_digest, &leaf_b.public_io_digest());
    assert_eq!(ivc_stmt.folded_io_digest, expected_folded);
    eprintln!(
        "[step_ivc prove+verify] cycles={}, log_cycles={}, prove={:.2?}, verify={:.2?}, peak_rss={:.2} GiB",
        ivc_cycles,
        ivc_proof.proof.log_cycles,
        ivc_dt,
        iv_dt,
        magnetar_fast::peak_rss_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
    );

    // 3. Full self-referential MergeTwo guest ELF verification + digest check + forged-child trap.
    let mut m_hint = encode_merge_two_hint(
        &prover.verifier_committed_rom.header,
        &prover.verifier_init_ram,
        &stmt_a,
        &proof_a,
        &stmt_b,
        &proof_b,
    );
    let m_exec = execute_to_halt_auto_pad(
        &prover.verifier_rom,
        &prover.verifier_init_ram,
        &mut m_hint,
        1 << 26,
    )
    .expect("merge_two guest exec must halt cleanly");
    let expected_merged_stmt = RecursionStatement {
        verifier_rom_digest: prover.verifier_rom_digest,
        verifier_init_ram_digest: prover.verifier_init_ram_digest,
        app_rom_digest: stmt_a.app_rom_digest,
        app_init_ram_digest: stmt_a.app_init_ram_digest,
        folded_io_digest: RecursionStatement::fold_io_digests(
            &stmt_a.folded_io_digest,
            &stmt_b.folded_io_digest,
        ),
        num_verified_proofs: 2,
        recursion_depth: 2,
    };
    assert_eq!(m_exec.public_io_digest, expected_merged_stmt.digest());
    eprintln!(
        "[merge_two guest exec] executed_cycles={}, log_cycles={}",
        m_exec.trace.executed_cycles, m_exec.trace.log_cycles
    );

    let mut forged_child = stmt_a;
    forged_child.verifier_rom_digest[0] ^= 1;
    let mut bad_m_hint = encode_merge_two_hint(
        &prover.verifier_committed_rom.header,
        &prover.verifier_init_ram,
        &forged_child,
        &proof_a,
        &stmt_b,
        &proof_b,
    );
    assert!(
        execute_to_halt_auto_pad(
            &prover.verifier_rom,
            &prover.verifier_init_ram,
            &mut bad_m_hint,
            1 << 26,
        )
        .is_err(),
        "forged verifier_rom_digest in child must trap"
    );

    let mut forged_root = ivc_stmt;
    forged_root.folded_io_digest[0] ^= 1;
    assert!(
        prover.verify_recursive_root(&forged_root, &ivc_proof).is_err(),
        "forged root folded_io_digest must fail verification"
    );
}

#[test]
#[ignore]
#[cfg(not(debug_assertions))]
fn real_riscv_elf_merge_two_full_prove_64gb() {
    let elf_bytes = recursion_elf_bytes();
    let prover = RecursiveProver::from_elf_bytes(&elf_bytes, 1 << 26).unwrap();
    let (app_rom, app_init_ram, app_r1cs) = build_hint_commit_app();

    let leaf_a = prove_base_leaf(&app_rom, &app_init_ram, &app_r1cs, 0xaaaa_bbbb_cccc_0001);
    let leaf_b = prove_base_leaf(&app_rom, &app_init_ram, &app_r1cs, 0xaaaa_bbbb_cccc_0002);
    let (stmt_a, proof_a, _) = prover.wrap_leaf(&app_rom, &app_init_ram, &leaf_a).unwrap();
    let (stmt_b, proof_b, _) = prover.wrap_leaf(&app_rom, &app_init_ram, &leaf_b).unwrap();

    let t_merge = Instant::now();
    let (merged_stmt, merged_proof, merge_cycles) = prover
        .merge_two(&stmt_a, &proof_a, &stmt_b, &proof_b)
        .expect("merge_two recursive prove must succeed");
    let merge_dt = t_merge.elapsed();
    let t_mv = Instant::now();
    prover
        .verify_recursive_root(&merged_stmt, &merged_proof)
        .expect("verify_recursive_root must accept merged depth-2 proof");
    let mv_dt = t_mv.elapsed();
    assert_eq!(merged_stmt.num_verified_proofs, 2);
    assert_eq!(merged_stmt.recursion_depth, 2);
    assert_eq!(
        merged_stmt.folded_io_digest,
        RecursionStatement::fold_io_digests(&stmt_a.folded_io_digest, &stmt_b.folded_io_digest)
    );
    eprintln!(
        "[merge_two prove+verify] cycles={}, log_cycles={}, prove={:.2?}, verify={:.2?}, peak_rss={:.2} GiB",
        merge_cycles,
        merged_proof.proof.log_cycles,
        merge_dt,
        mv_dt,
        magnetar_fast::peak_rss_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
    );
}

fn recursion_zk_elf_bytes() -> Vec<u8> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let elf_path = manifest_dir.join(
        "../magnetar-recursion-guest/target/riscv64i-unknown-none-elf/release/magnetar-recursion-zk-guest",
    );
    std::fs::read(&elf_path).unwrap_or_else(|e| {
        panic!(
            "Failed to read ZK recursive verifier ELF at {}: {e}\nRun `bash crates/magnetar-recursion-guest/build-elf.sh` first.",
            elf_path.display()
        )
    })
}

fn prove_base_zk_leaf(
    rom: &PreprocessedRom,
    init_ram: &SparseInitialRam,
    r1cs: &magnetar_fast::rv64i::DualCpuR1cs,
    hint_word: u64,
    rng: &mut magnetar_fast::rng::ZkRng,
) -> magnetar_fast::tree_recursion::CommittedZkProof {
    let mut hint = HintTape::new(vec![hint_word]);
    let seg_exec = execute_to_halt_auto_pad(rom, init_ram, &mut hint, 256).unwrap();
    let (committed, _) =
        magnetar_fast::tree_recursion::prove_committed_magnetar_zk(rom, seg_exec, Some(r1cs), rng)
            .unwrap();
    committed
}

#[test]
fn real_riscv_zk_elf_wrap_leaf_exec_and_tamper() {
    use magnetar_fast::guest_wire::encode_wrap_leaf_zk_hint;
    use magnetar_fast::rng::ZkRng;

    let zk_elf = recursion_zk_elf_bytes();
    let loaded = load_elf64_riscv(
        &zk_elf,
        magnetar_fast::tree_recursion::RECURSION_ELF_RAM_ADDR_BITS,
    )
    .expect("ZK ELF must load cleanly as RV64IM");
    let v_rom = loaded.preprocess().expect("ZK ELF ROM must preprocess cleanly");
    assert!(
        v_rom.rom_addr_bits <= 24,
        "ZK verifier rom_addr_bits={} exceeds 24",
        v_rom.rom_addr_bits
    );

    let prover = RecursiveProver::from_elf_bytes(&zk_elf, 1 << 26).unwrap();
    let (app_rom, app_init_ram, app_r1cs) = build_hint_commit_app();
    let mut rng = ZkRng::from_seed([0xA5u8; 32]);
    let leaf = prove_base_zk_leaf(&app_rom, &app_init_ram, &app_r1cs, 0xfeed_face_cafe_0001, &mut rng);

    let t_exec = Instant::now();
    let mut hint = encode_wrap_leaf_zk_hint(
        &prover.verifier_rom_digest,
        &prover.verifier_init_ram_digest,
        &app_rom,
        &app_init_ram,
        &leaf,
    );
    let exec_ok = execute_to_halt_auto_pad(
        &prover.verifier_rom,
        &prover.verifier_init_ram,
        &mut hint,
        prover.max_cycles,
    )
    .unwrap_or_else(|e| panic!("WrapLeafZk bare-metal exec failed: {e:?}"));
    let expected_stmt = RecursionStatement {
        verifier_rom_digest: prover.verifier_rom_digest,
        verifier_init_ram_digest: prover.verifier_init_ram_digest,
        app_rom_digest: magnetar_fast::magnetar::rom_digest(&app_rom),
        app_init_ram_digest: app_init_ram.digest(app_rom.ram_addr_bits),
        folded_io_digest: leaf.public_io_digest(),
        num_verified_proofs: 1,
        recursion_depth: 1,
    };
    assert_eq!(exec_ok.public_io_digest, expected_stmt.digest());
    eprintln!(
        "[WrapLeafZk exec] rom_entries={}, executed_cycles={}, log_cycles={}, elapsed={:.2?}",
        v_rom.entries.len(),
        exec_ok.trace.executed_cycles,
        exec_ok.trace.log_cycles,
        t_exec.elapsed()
    );

    // Tamper 1: spoofed pub_out_words must cause ZK guest ELF to trap.
    let mut bad_leaf = leaf.clone();
    bad_leaf.pub_out_words[0] ^= 1;
    let mut bad_hint = encode_wrap_leaf_zk_hint(
        &prover.verifier_rom_digest,
        &prover.verifier_init_ram_digest,
        &app_rom,
        &app_init_ram,
        &bad_leaf,
    );
    assert!(
        execute_to_halt_auto_pad(
            &prover.verifier_rom,
            &prover.verifier_init_ram,
            &mut bad_hint,
            prover.max_cycles,
        )
        .is_err(),
        "tampered CommittedZkProof MUST cause ZK guest verifier ELF to trap"
    );

    #[cfg(not(debug_assertions))]
    {
        let (stmt, rec_zk_proof, cycles) = prover
            .wrap_leaf_zk_committed(&app_rom, &app_init_ram, &leaf, &mut rng)
            .expect("wrap_leaf_zk_committed must succeed");
        prover
            .verify_recursive_root_zk(&stmt, &rec_zk_proof)
            .expect("verify_recursive_root_zk must accept wrap_leaf_zk_committed root");
        assert_eq!(stmt, expected_stmt);
        eprintln!("[WrapLeafZk prove+verify] cycles={cycles}");

        let mut forged = stmt;
        forged.folded_io_digest[0] ^= 1;
        assert!(prover.verify_recursive_root_zk(&forged, &rec_zk_proof).is_err());
    }
}

#[test]
#[cfg(not(debug_assertions))]
fn real_riscv_zk_elf_self_referential_tree_and_ivc() {
    use magnetar_fast::guest_wire::{encode_merge_two_zk_hint, encode_step_ivc_zk_hint};
    use magnetar_fast::rng::ZkRng;

    let zk_elf = recursion_zk_elf_bytes();
    let prover = RecursiveProver::from_elf_bytes(&zk_elf, 1 << 26).unwrap();
    let (app_rom, app_init_ram, app_r1cs) = build_hint_commit_app();
    let mut rng = ZkRng::from_seed([0xB7u8; 32]);

    let leaf_a = prove_base_zk_leaf(&app_rom, &app_init_ram, &app_r1cs, 0x1111_0001, &mut rng);
    let leaf_b = prove_base_zk_leaf(&app_rom, &app_init_ram, &app_r1cs, 0x2222_0002, &mut rng);

    // 1. Full 120-bit ZK prove + verify of two base leaves (fits in 2^23 cycles / ~16s each).
    let (wrap_a_stmt, wrap_a_proof, wrap_a_cyc) = prover
        .wrap_leaf_zk_committed(&app_rom, &app_init_ram, &leaf_a, &mut rng)
        .expect("wrap_leaf_zk_committed A must succeed");
    let (wrap_b_stmt, wrap_b_proof, wrap_b_cyc) = prover
        .wrap_leaf_zk_committed(&app_rom, &app_init_ram, &leaf_b, &mut rng)
        .expect("wrap_leaf_zk_committed B must succeed");
    prover
        .verify_recursive_root_zk(&wrap_a_stmt, &wrap_a_proof)
        .expect("verify_recursive_root_zk must accept wrap_a");
    prover
        .verify_recursive_root_zk(&wrap_b_stmt, &wrap_b_proof)
        .expect("verify_recursive_root_zk must accept wrap_b");
    assert!(wrap_a_proof.proof.log_cycles <= 23);
    assert!(wrap_b_proof.proof.log_cycles <= 23);
    eprintln!(
        "[WrapLeafZk A/B] cycles={wrap_a_cyc}/{wrap_b_cyc}, log_cycles={}/{}",
        wrap_a_proof.proof.log_cycles, wrap_b_proof.proof.log_cycles
    );

    let expected_depth2_stmt = RecursionStatement {
        verifier_rom_digest: prover.verifier_rom_digest,
        verifier_init_ram_digest: prover.verifier_init_ram_digest,
        app_rom_digest: wrap_a_stmt.app_rom_digest,
        app_init_ram_digest: wrap_a_stmt.app_init_ram_digest,
        folded_io_digest: RecursionStatement::fold_io_digests(
            &wrap_a_stmt.folded_io_digest,
            &wrap_b_stmt.folded_io_digest,
        ),
        num_verified_proofs: 2,
        recursion_depth: 2,
    };

    // 2. Full self-referential StepIvcZk guest ELF verification (<= 2^26) + digest check + tamper trap.
    let mut ivc_hint = encode_step_ivc_zk_hint(
        &prover.verifier_committed_rom.header,
        &prover.verifier_init_ram,
        &wrap_a_stmt,
        &wrap_a_proof,
        &app_rom,
        &app_init_ram,
        &leaf_b,
    );
    let ivc_exec = execute_to_halt_auto_pad(
        &prover.verifier_rom,
        &prover.verifier_init_ram,
        &mut ivc_hint,
        1 << 26,
    )
    .expect("step_ivc_zk guest exec must halt cleanly within 2^26 cycles");
    assert!(ivc_exec.trace.log_cycles <= 26);
    assert_eq!(ivc_exec.public_io_digest, expected_depth2_stmt.digest());
    eprintln!(
        "[StepIvcZk guest exec] executed_cycles={}, log_cycles={}",
        ivc_exec.trace.executed_cycles, ivc_exec.trace.log_cycles
    );

    let mut bad_leaf_b = leaf_b.clone();
    bad_leaf_b.pub_out_words[0] ^= 1;
    let mut bad_ivc_hint = encode_step_ivc_zk_hint(
        &prover.verifier_committed_rom.header,
        &prover.verifier_init_ram,
        &wrap_a_stmt,
        &wrap_a_proof,
        &app_rom,
        &app_init_ram,
        &bad_leaf_b,
    );
    assert!(
        execute_to_halt_auto_pad(
            &prover.verifier_rom,
            &prover.verifier_init_ram,
            &mut bad_ivc_hint,
            1 << 26,
        )
        .is_err(),
        "tampered base leaf in step_ivc_zk MUST trap"
    );

    // 3. Full self-referential MergeTwoZk guest ELF verification (<= 2^27) + digest parity + forged-child trap.
    let mut m_hint = encode_merge_two_zk_hint(
        &prover.verifier_committed_rom.header,
        &prover.verifier_init_ram,
        &wrap_a_stmt,
        &wrap_a_proof,
        &wrap_b_stmt,
        &wrap_b_proof,
    );
    let m_exec = execute_to_halt_auto_pad(
        &prover.verifier_rom,
        &prover.verifier_init_ram,
        &mut m_hint,
        1 << 27,
    )
    .expect("merge_two_zk guest exec must halt cleanly within 2^27 cycles");
    assert!(m_exec.trace.log_cycles <= 27);
    assert_eq!(m_exec.public_io_digest, expected_depth2_stmt.digest());
    assert_eq!(m_exec.public_io_digest, ivc_exec.public_io_digest);
    eprintln!(
        "[MergeTwoZk guest exec] executed_cycles={}, log_cycles={}",
        m_exec.trace.executed_cycles, m_exec.trace.log_cycles
    );

    let mut forged_child = wrap_a_stmt;
    forged_child.verifier_rom_digest[0] ^= 1;
    let mut bad_m_hint = encode_merge_two_zk_hint(
        &prover.verifier_committed_rom.header,
        &prover.verifier_init_ram,
        &forged_child,
        &wrap_a_proof,
        &wrap_b_stmt,
        &wrap_b_proof,
    );
    assert!(
        execute_to_halt_auto_pad(
            &prover.verifier_rom,
            &prover.verifier_init_ram,
            &mut bad_m_hint,
            1 << 27,
        )
        .is_err(),
        "forged verifier_rom_digest in merge_two_zk child MUST trap"
    );
}

#[test]
#[ignore]
#[cfg(not(debug_assertions))]
fn real_riscv_zk_elf_tree_and_ivc_full_prove_128gb() {
    use magnetar_fast::rng::ZkRng;

    let zk_elf = recursion_zk_elf_bytes();
    let prover = RecursiveProver::from_elf_bytes(&zk_elf, 1 << 27).unwrap();
    let (app_rom, app_init_ram, app_r1cs) = build_hint_commit_app();
    let mut rng = ZkRng::from_seed([0xB7u8; 32]);

    let leaf_a = prove_base_zk_leaf(&app_rom, &app_init_ram, &app_r1cs, 0x1111_0001, &mut rng);
    let leaf_b = prove_base_zk_leaf(&app_rom, &app_init_ram, &app_r1cs, 0x2222_0002, &mut rng);

    let (tree_stmt, tree_proof) = prover
        .prove_tree_zk(&app_rom, &app_init_ram, &[leaf_a.clone(), leaf_b.clone()], &mut rng)
        .expect("prove_tree_zk must succeed");
    prover
        .verify_recursive_root_zk(&tree_stmt, &tree_proof)
        .expect("verify_recursive_root_zk must accept prove_tree_zk root");
    assert_eq!(tree_stmt.num_verified_proofs, 2);
    assert_eq!(tree_stmt.recursion_depth, 2);

    let (wrap_a_stmt, wrap_a_proof, _) = prover
        .wrap_leaf_zk_committed(&app_rom, &app_init_ram, &leaf_a, &mut rng)
        .unwrap();
    let (ivc_stmt, ivc_proof, _) = prover
        .step_ivc_zk(&wrap_a_stmt, &wrap_a_proof, &app_rom, &app_init_ram, &leaf_b, &mut rng)
        .expect("step_ivc_zk must succeed");
    prover
        .verify_recursive_root_zk(&ivc_stmt, &ivc_proof)
        .expect("verify_recursive_root_zk must accept step_ivc_zk root");
    assert_eq!(ivc_stmt.digest(), tree_stmt.digest());
}
