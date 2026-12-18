use magnetar_fast::continuation::{
    commit_salted_boundary, verify_salted_boundary, SegmentBoundary,
};
use magnetar_fast::field::Gf128;
use magnetar_fast::magnetar::{
    prove_magnetar_zk, prove_magnetar_zk_with_rom, verify_magnetar_zk,
    verify_magnetar_zk_committed_rom, CommittedRom, MagnetarZkProof,
};
use magnetar_fast::rng::ZkRng;
use magnetar_fast::rv64i::{
    build_dual_cpu_r1cs, execute_compact_sparse, execute_to_halt_auto_pad, preprocess_rv64i,
    HintTape, PreprocessedRom, NUM_VIRTUAL_REGS, REG_PUB_IO_0,
};
use magnetar_fast::sparse_ram::SparseInitialRam;
use magnetar_fast::tree_recursion::{
    prove_committed_magnetar_zk_with_rom_commitment, verify_committed_magnetar_zk_with_rom_header,
};
use magnetar_spec::syscall::{
    SYS_COMMIT, SYS_EXIT, SYS_GF128_DOT16, SYS_GF128_MUL, SYS_HINT, SYS_HINT_LEN,
    SYS_SHA256_COMPRESS,
};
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

fn build_rv64im_precompile_program() -> (PreprocessedRom, SparseInitialRam) {
    let rom_base = 0x1000u64;
    let ram_base = 0x8000_0000u64;
    let mut pairs = Vec::new();
    for i in 0..36u32 {
        pairs.push((i, 0x1111_2222_0000_0001u64 + i as u64));
    }
    let init = SparseInitialRam::from_pairs(pairs);
    let prog = vec![
        enc(Op::Lui, 5, 0, 0, -0x8000_0000i64, 0),
        enc(Op::Slli, 5, 5, 0, 0, 32),
        enc(Op::Srli, 5, 5, 0, 0, 32),
        enc(Op::Addi, 6, 0, 0, 7, 0),
        enc(Op::Mul, 7, 6, 6, 0, 0),
        enc(Op::Div, 8, 7, 6, 0, 0),
        enc(Op::Slli, 9, 8, 0, 0, 4),
        enc(Op::Sd, 0, 5, 9, 64, 0),
        enc(Op::Sb, 0, 5, 6, 75, 0),
        // GF128_MUL
        enc(Op::Add, 10, 5, 0, 0, 0),
        enc(Op::Addi, 11, 5, 0, 16, 0),
        enc(Op::Addi, 17, 0, 0, SYS_GF128_MUL as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
        // GF128_DOT16
        enc(Op::Add, 10, 5, 0, 0, 0),
        enc(Op::Addi, 11, 5, 0, 16, 0),
        enc(Op::Addi, 12, 5, 0, 144, 0),
        enc(Op::Addi, 17, 0, 0, SYS_GF128_DOT16 as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
        // SHA256_COMPRESS
        enc(Op::Add, 10, 5, 0, 0, 0),
        enc(Op::Addi, 11, 5, 0, 32, 0),
        enc(Op::Addi, 17, 0, 0, SYS_SHA256_COMPRESS as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
        enc(Op::Addi, 17, 0, 0, SYS_EXIT as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
    ];
    let cfg = MachineConfig {
        entry: rom_base,
        rom_base,
        ram_base,
        ram_size: 1 << 19,
        stack_top: ram_base + (1 << 19),
        max_cycles: 512,
    };
    let rom = preprocess_rv64i(&ProgramImage::new(rom_base, prog), &cfg, 16).unwrap();
    (rom, init)
}

#[test]
fn zk_e2e_rv64i_rv64im_and_precompiles() {
    let (rom, init) = build_rv64im_precompile_program();
    let crom = CommittedRom::from_rom(&rom).unwrap();
    let r1cs = build_dual_cpu_r1cs(rom.rom_base, rom.ram_base);

    // 1. Inline ROM ZK
    let trace1 = execute_compact_sparse(&rom, &init, 256).unwrap();
    let mut rng1 = ZkRng::from_seed([0xA1u8; 32]);
    let (proof_inline, _timings) = prove_magnetar_zk(&rom, trace1, Some(&r1cs), &mut rng1).unwrap();
    verify_magnetar_zk(&rom, &init, &proof_inline, Some(&r1cs))
        .expect("ZK inline ROM RV64IM + precompiles proof MUST verify");

    // 2. CommittedRom ZK
    let trace2 = execute_compact_sparse(&rom, &init, 256).unwrap();
    let mut rng2 = ZkRng::from_seed([0xB2u8; 32]);
    let (proof_crom, _timings) =
        prove_magnetar_zk_with_rom(&rom, &crom, trace2, Some(&r1cs), &mut rng2).unwrap();
    assert!(proof_crom.rom_opening.is_some());
    verify_magnetar_zk_committed_rom(&crom.header, &init, &proof_crom, Some(&r1cs))
        .expect("ZK committed ROM RV64IM + precompiles proof MUST verify");
}

#[test]
fn zk_e2e_sys_hint_privacy_and_hvzk_indistinguishability() {
    let rom_base = 0x1000u64;
    let ram_base = 0x8000_0000u64;
    let prog = vec![
        // x5 = ram_base
        enc(Op::Lui, 5, 0, 0, -0x8000_0000i64, 0),
        enc(Op::Slli, 5, 5, 0, 0, 32),
        enc(Op::Srli, 5, 5, 0, 0, 32),
        // Read SYS_HINT_LEN -> x19
        enc(Op::Addi, 17, 0, 0, SYS_HINT_LEN as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
        enc(Op::Add, 19, 10, 0, 0, 0),
        // Read two private hint words -> x20, x21
        enc(Op::Addi, 17, 0, 0, SYS_HINT as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
        enc(Op::Add, 20, 10, 0, 0, 0),
        enc(Op::Addi, 17, 0, 0, SYS_HINT as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
        enc(Op::Add, 21, 10, 0, 0, 0),
        // Secret computation in registers + private RAM:
        // x22 = (x20 + x21) ^ 0 (committed output depends only on sum)
        enc(Op::Add, 22, 20, 21, 0, 0),
        enc(Op::Sd, 0, 5, 20, 64, 0),
        enc(Op::Sd, 0, 5, 21, 72, 0),
        enc(Op::Sd, 0, 5, 22, 0, 0),
        enc(Op::Sd, 0, 5, 19, 8, 0),
        enc(Op::Sd, 0, 5, 0, 16, 0),
        enc(Op::Sd, 0, 5, 0, 24, 0),
        // SYS_COMMIT(ram_base) -> sets x36..x39
        enc(Op::Add, 10, 5, 0, 0, 0),
        enc(Op::Addi, 17, 0, 0, SYS_COMMIT as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
        enc(Op::Addi, 17, 0, 0, SYS_EXIT as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
    ];
    let cfg = MachineConfig {
        entry: rom_base,
        rom_base,
        ram_base,
        ram_size: 1 << 19,
        stack_top: ram_base + (1 << 19),
        max_cycles: 512,
    };
    let rom = preprocess_rv64i(&ProgramImage::new(rom_base, prog), &cfg, 16).unwrap();
    let crom = CommittedRom::from_rom(&rom).unwrap();
    let init = SparseInitialRam::new();
    let r1cs = build_dual_cpu_r1cs(rom_base, ram_base);

    // Witness A: (3, 19) -> sum = 22
    let mut hint_a1 = HintTape::new(vec![3, 19]);
    let seg_a1 = execute_to_halt_auto_pad(&rom, &init, &mut hint_a1, 256).unwrap();
    assert_eq!(seg_a1.end_regs[20], 3);
    assert_eq!(seg_a1.end_regs[21], 19);
    assert_eq!(seg_a1.end_regs[REG_PUB_IO_0 as usize], 22);

    // Witness A re-executed for fresh-randomization check
    let mut hint_a2 = HintTape::new(vec![3, 19]);
    let seg_a2 = execute_to_halt_auto_pad(&rom, &init, &mut hint_a2, 256).unwrap();

    // Witness B: (11, 11) -> same public sum = 22
    let mut hint_b = HintTape::new(vec![11, 11]);
    let seg_b = execute_to_halt_auto_pad(&rom, &init, &mut hint_b, 256).unwrap();
    assert_eq!(seg_b.end_regs[20], 11);
    assert_eq!(seg_b.end_regs[21], 11);
    assert_eq!(seg_b.end_regs[REG_PUB_IO_0 as usize], 22);

    let mut rng_a1 = ZkRng::from_seed([0x11u8; 32]);
    let mut rng_a2 = ZkRng::from_seed([0x22u8; 32]);
    let mut rng_b = ZkRng::from_seed([0x33u8; 32]);

    let (czk_a1, _) = prove_committed_magnetar_zk_with_rom_commitment(
        &rom,
        Some(&crom),
        seg_a1,
        Some(&r1cs),
        &mut rng_a1,
    )
    .unwrap();
    let (czk_a2, _) = prove_committed_magnetar_zk_with_rom_commitment(
        &rom,
        Some(&crom),
        seg_a2,
        Some(&r1cs),
        &mut rng_a2,
    )
    .unwrap();
    let (czk_b, _) = prove_committed_magnetar_zk_with_rom_commitment(
        &rom,
        Some(&crom),
        seg_b,
        Some(&r1cs),
        &mut rng_b,
    )
    .unwrap();

    // Both distinct private witnesses produce identical public outputs and verify cleanly
    assert_eq!(czk_a1.pub_out_words, [22, 2, 0, 0]);
    assert_eq!(czk_a1.public_io_digest(), czk_b.public_io_digest());
    verify_committed_magnetar_zk_with_rom_header(&crom.header, &init, &czk_a1, Some(&r1cs))
        .expect("Witness A proof 1 MUST verify");
    verify_committed_magnetar_zk_with_rom_header(&crom.header, &init, &czk_a2, Some(&r1cs))
        .expect("Witness A proof 2 MUST verify");
    verify_committed_magnetar_zk_with_rom_header(&crom.header, &init, &czk_b, Some(&r1cs))
        .expect("Witness B proof MUST verify");

    // Fresh randomization check on identical execution witness: all randomized artifacts differ
    assert_ne!(czk_a1.proof.commitment.root, czk_a2.proof.commitment.root);
    assert_ne!(czk_a1.proof.cm_zk_aux, czk_a2.proof.cm_zk_aux);
    assert_ne!(czk_a1.proof.sc_masked_inits, czk_a2.proof.sc_masked_inits);
    assert_ne!(czk_a1.proof.zk_products, czk_a2.proof.zk_products);
    assert_ne!(
        czk_a1.proof.mosaic_zk_proof.v_g,
        czk_a2.proof.mosaic_zk_proof.v_g
    );
    assert_ne!(
        czk_a1.proof.zk_aux_proof.m_masked,
        czk_a2.proof.zk_aux_proof.m_masked
    );

    // SaltedBoundaryCommitment hiding & binding
    let bnd = SegmentBoundary {
        seg_idx: 0,
        log_cycles: 5,
        active_cycles: 32,
        start_mpc: rom.entry_mpc,
        final_mpc: rom.halt_mpc,
        next_mpc: rom.halt_mpc,
        next_arch_first_u32: 0,
        start_regs: [0u64; NUM_VIRTUAL_REGS],
        end_regs: [77u64; NUM_VIRTUAL_REGS],
    };
    let (cm1, salt1) = commit_salted_boundary(&bnd, &mut rng_a1);
    let (cm2, salt2) = commit_salted_boundary(&bnd, &mut rng_a2);
    assert_ne!(cm1, cm2);
    assert!(verify_salted_boundary(&bnd, &salt1, &cm1));
    assert!(verify_salted_boundary(&bnd, &salt2, &cm2));
    assert!(!verify_salted_boundary(&bnd, &salt2, &cm1));
}

#[test]
fn zk_e2e_exhaustive_tamper_rejection() {
    let (rom, init) = build_rv64im_precompile_program();
    let r1cs = build_dual_cpu_r1cs(rom.rom_base, rom.ram_base);
    let trace = execute_compact_sparse(&rom, &init, 256).unwrap();
    let mut rng = ZkRng::from_seed([0x7Fu8; 32]);
    let (valid, _) = prove_magnetar_zk(&rom, trace, Some(&r1cs), &mut rng).unwrap();
    verify_magnetar_zk(&rom, &init, &valid, Some(&r1cs)).unwrap();

    let mutations: Vec<(&str, fn(&mut MagnetarZkProof))> = vec![
        ("commitment.root", |p| p.commitment.root[0] ^= 1),
        ("cm_zk_aux", |p| p.cm_zk_aux[0] ^= 1),
        ("sc_masked_inits[0]", |p| p.sc_masked_inits[0] += Gf128::ONE),
        ("zk_products[0].a_blind", |p| p.zk_products[0].a_blind += Gf128::ONE),
        ("zk_products[0].c_blind", |p| p.zk_products[0].c_blind += Gf128::ONE),
        ("zk_products[0].z", |p| p.zk_products[0].z += Gf128::ONE),
        ("virtual_spartan.s1_row_proof", |p| {
            p.virtual_spartan.s1_row_proof.rounds[0].coeffs[0] += Gf128::ONE
        }),
        ("virtual_spartan.cyc_evals[0]", |p| {
            p.virtual_spartan.cyc_evals[0] += Gf128::ONE
        }),
        ("virtual_spartan.pc_cont_evals[0]", |p| {
            p.virtual_spartan.pc_cont_evals[0] += Gf128::ONE
        }),
        ("reg_twist.rw_cyc_proof", |p| {
            p.reg_twist.rw_cyc_proof.rounds[0].coeffs[0] += Gf128::ONE
        }),
        ("reg_twist.rw_val_eval", |p| p.reg_twist.rw_val_eval += Gf128::ONE),
        ("reg_idx_evals[0]", |p| p.reg_idx_evals[0] += Gf128::ONE),
        ("reg_idx_bits_proof.comp_evals[0]", |p| {
            p.reg_idx_bits_proof.comp_evals[0] += Gf128::ONE
        }),
        ("ram_twist.val_eval_proof", |p| {
            p.ram_twist.val_eval_proof.rounds[0].coeffs[0] += Gf128::ONE
        }),
        ("ram_addr_bits_proof.sumcheck", |p| {
            p.ram_addr_bits_proof.sumcheck.rounds[0].coeffs[0] += Gf128::ONE
        }),
        ("shift_router.stage1_a_eval", |p| {
            p.shift_router.stage1_a_eval += Gf128::ONE
        }),
        ("store_router.inc_ram_eval", |p| {
            p.store_router.inc_ram_eval += Gf128::ONE
        }),
        ("muldiv.cpu_op_eval", |p| {
            p.muldiv.as_mut().unwrap().cpu_op_eval += Gf128::ONE
        }),
        ("muldiv.row_w_eval", |p| {
            p.muldiv.as_mut().unwrap().muldiv_proof.row_w_eval += Gf128::ONE
        }),
        ("precompiles.cpu_in_tag_eval", |p| {
            p.precompiles.as_mut().unwrap().cpu_in_tag_eval += Gf128::ONE
        }),
        ("precompiles.sha256_proof", |p| {
            p.precompiles
                .as_mut()
                .unwrap()
                .sha256_proof
                .as_mut()
                .unwrap()
                .row_w_eval += Gf128::ONE
        }),
        ("precompiles.gf128_proof", |p| {
            p.precompiles
                .as_mut()
                .unwrap()
                .gf128_proof
                .as_mut()
                .unwrap()
                .row_w_eval += Gf128::ONE
        }),
        ("precompiles.gf128_dot_proof", |p| {
            p.precompiles
                .as_mut()
                .unwrap()
                .gf128_dot_proof
                .as_mut()
                .unwrap()
                .row_w_eval += Gf128::ONE
        }),
        ("bytecode_shout.group_fetch_evals[0]", |p| {
            p.bytecode_shout.group_fetch_evals[0] += Gf128::ONE
        }),
        ("bytecode_shout.read_proof", |p| {
            p.bytecode_shout.read_proof.rounds[0].coeffs[0] += Gf128::ONE
        }),
        ("mosaic_zk_proof.v_g", |p| p.mosaic_zk_proof.v_g += Gf128::ONE),
        ("mosaic_zk_proof.v_star", |p| p.mosaic_zk_proof.v_star += Gf128::ONE),
        ("mosaic_zk_proof.batch_sumcheck", |p| {
            p.mosaic_zk_proof.batch_sumcheck.rounds[0].coeffs[0] += Gf128::ONE
        }),
        ("mosaic_zk_proof.ligerito_proof.initial_s", |p| {
            p.mosaic_zk_proof.ligerito_proof.initial_s += Gf128::ONE
        }),
        ("zk_aux_proof.s_u", |p| p.zk_aux_proof.s_u += Gf128::ONE),
        ("zk_aux_proof.m_masked[0]", |p| {
            p.zk_aux_proof.m_masked[0] += Gf128::ONE
        }),
    ];

    for (name, mutate) in mutations {
        let mut tampered = valid.clone();
        mutate(&mut tampered);
        assert!(
            verify_magnetar_zk(&rom, &init, &tampered, Some(&r1cs)).is_err(),
            "tampered proof field `{name}` MUST be rejected"
        );
    }
}
