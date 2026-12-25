use magnetar_fast::field::Gf128;
use magnetar_fast::guest_wire::{
    encode_committed_rom_header, encode_magnetar_proof, encode_preprocessed_rom,
    encode_sparse_initial_ram,
};
use magnetar_fast::ligerito::{LevelProof, LigeritoConfig, LigeritoProof, LigeritoZkProof};
use magnetar_fast::magnetar::{
    prove_magnetar, prove_magnetar_with_rom, prove_magnetar_zk, prove_magnetar_zk_with_rom,
    verify_magnetar, verify_magnetar_committed_rom, verify_magnetar_zk,
    verify_magnetar_zk_committed_rom, CommittedRom, MagnetarProof, MagnetarZkProof,
};
use magnetar_fast::merkle::PrunedMerkleProof;
use magnetar_fast::mosaic::{MosaicProof, MosaicZkSharedProof};
use magnetar_fast::rng::ZkRng as HostZkRng;
use magnetar_fast::rv64i::{
    build_dual_cpu_r1cs, execute_compact_sparse, execute_compact_sparse_with_hints,
    preprocess_rv64i, HintTape, S1_LOG_ROWS, S2_LOG_ROWS,
};
use magnetar_fast::sparse_ram::SparseInitialRam;
use magnetar_fast::sumcheck::SumcheckProof;
use magnetar_fast::virtual_spartan::eval_combined_base_matrices;
use magnetar_fast::zk_sumcheck::{ZkSmallVectorProof, ZkSumcheckProof};
use magnetar_spec::syscall::{
    SYS_BLAKE3_COMPRESS, SYS_COMMIT, SYS_EXIT, SYS_GF128_DOT16, SYS_GF128_MUL, SYS_GF128_MUL16,
    SYS_HINT, SYS_HINT_LEN, SYS_KECCAK_PERMUTE, SYS_MUL32_8, SYS_NTT_BFLY8, SYS_SHA256_COMPRESS,
    SYS_UINT256_MODMUL,
};
use magnetar_spec::{Instruction, MachineConfig, Op, ProgramImage};
use magnetar_verifier_guest::ligerito::{GuestLigeritoConfig, GuestLevelProof};
use magnetar_verifier_guest::merkle::GuestPrunedMerkleProof;
use magnetar_verifier_guest::mosaic::{inv_moore_matrix, TRACE_DUAL_BASIS};
use magnetar_verifier_guest::proof_types::{
    decode_committed_rom_header, decode_magnetar_proof, decode_preprocessed_rom,
    decode_sparse_initial_ram,
};
use magnetar_verifier_guest::r1cs::eval_dual_cpu_matrices;
use magnetar_verifier_guest::transcript::{GuestSumcheckProof, GuestSumcheckRound};
use magnetar_verifier_guest::vm_verify::{verify_magnetar_guest, verify_magnetar_guest_committed_rom};
use magnetar_verifier_guest::zk::{
    verify_magnetar_zk_guest, verify_magnetar_zk_guest_committed_rom, GuestBlindedProductProof,
    GuestLigeritoZkProof, GuestMagnetarZkProof, GuestMosaicZkSharedProof, GuestZkSmallVectorProof,
    GuestZkSumcheckProof,
};
use magnetar_verifier_guest::GuestGf128;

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

fn to_guest_vec(v: &[Gf128]) -> Vec<GuestGf128> {
    v.iter().map(|x| GuestGf128::from_u128(x.0)).collect()
}

#[test]
fn trace_dual_basis_matches_inv_moore_matrix() {
    let inv_m = inv_moore_matrix();
    let mut cur: [GuestGf128; 128] = core::array::from_fn(|j| GuestGf128(TRACE_DUAL_BASIS[j]));
    for k in 0..128 {
        for j in 0..128 {
            assert_eq!(cur[j], inv_m[k][j], "mismatch at k={k}, j={j}");
            if k + 1 < 128 {
                cur[j] = cur[j].square();
            }
        }
    }
}

#[test]
fn dual_cpu_r1cs_matrix_parity() {
    let rom_base = 0x1000u64;
    let ram_base = 0x1000_0000u64;
    let r1cs = build_dual_cpu_r1cs(rom_base, ram_base);

    let r1: Vec<Gf128> = (0..S1_LOG_ROWS)
        .map(|i| Gf128(0x1111_0001u128 + (i as u128) * 0x0101_0003))
        .collect();
    let r2: Vec<Gf128> = (0..S2_LOG_ROWS)
        .map(|i| Gf128(0x2222_0007u128 + (i as u128) * 0x0203_0005))
        .collect();
    let alpha = [
        Gf128(0xdead_beef),
        Gf128(0xcafe_babe),
        Gf128(0x1234_5678),
        Gf128(0x9abc_def0),
        Gf128(0x5555_aaaa),
    ];
    let gamma = Gf128(0x7777_3333_1111);

    let g_r1 = to_guest_vec(&r1);
    let g_r2 = to_guest_vec(&r2);
    let g_alpha: [GuestGf128; 5] = to_guest_vec(&alpha).try_into().unwrap();
    let g_gamma = GuestGf128::from_u128(gamma.0);

    for with_bus_aux in [false, true] {
        let (host_m, host_c) =
            eval_combined_base_matrices(&r1cs, &r1, &r2, &alpha, gamma, with_bus_aux);
        let (guest_m, guest_c) = eval_dual_cpu_matrices(
            rom_base,
            ram_base,
            &g_r1,
            &g_r2,
            &g_alpha,
            g_gamma,
            with_bus_aux,
        );
        assert_eq!(guest_c.to_u128(), host_c.0);
        assert_eq!(guest_m.len(), host_m.len());
        for (idx, (&hm, &gm)) in host_m.iter().zip(&guest_m).enumerate() {
            assert_eq!(
                gm.to_u128(),
                hm.0,
                "mismatch at col {idx} (with_bus_aux={with_bus_aux})"
            );
        }
    }
}

#[test]
fn pure_rv64i_parity_and_tamper() {
    let rom_base = 0x1000u64;
    let ram_base = 0x1000_0000u64;
    let prog = vec![
        enc(Op::Lui, 10, 0, 0, 0x1000_0000, 0),
        enc(Op::Addi, 1, 0, 0, -5, 0),
        enc(Op::Addi, 2, 0, 0, 17, 0),
        enc(Op::Add, 3, 1, 2, 0, 0),
        enc(Op::Sll, 4, 2, 3, 0, 0),
        enc(Op::Sb, 0, 10, 2, 3, 0),
        enc(Op::Lb, 5, 10, 0, 3, 0),
        enc(Op::Sd, 0, 10, 4, 8, 0),
        enc(Op::Ld, 6, 10, 0, 8, 0),
        enc(Op::Jal, 20, 0, 0, 8, 0),
        enc(Op::Addi, 30, 0, 0, 999, 0),
        enc(Op::Auipc, 31, 0, 0, 0, 0),
        enc(Op::Jalr, 31, 31, 0, 12, 0),
        enc(Op::Addi, 17, 0, 0, SYS_EXIT as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
        enc(Op::Addi, 30, 0, 0, 42, 0),
        enc(Op::Jalr, 0, 31, 0, -8, 0),
    ];
    let cfg = MachineConfig {
        entry: rom_base,
        rom_base,
        ram_base,
        ram_size: 1 << 19,
        stack_top: ram_base + (1 << 19),
        max_cycles: 256,
    };
    let rom = preprocess_rv64i(&ProgramImage::new(rom_base, prog), &cfg, 16).unwrap();
    let init = SparseInitialRam::from_pairs([(10, 0xdead_beef_cafe_babe)]);
    let trace = execute_compact_sparse(&rom, &init, 64).unwrap();
    let r1cs = build_dual_cpu_r1cs(rom_base, ram_base);
    let (proof, _) = prove_magnetar(&rom, trace, Some(&r1cs)).unwrap();
    verify_magnetar(&rom, &init, &proof, Some(&r1cs)).unwrap();

    let rom_bytes = encode_preprocessed_rom(&rom);
    let ram_bytes = encode_sparse_initial_ram(&init);
    let proof_bytes = encode_magnetar_proof(&proof);

    let g_rom = decode_preprocessed_rom(&rom_bytes).unwrap();
    let g_ram = decode_sparse_initial_ram(&ram_bytes).unwrap();
    let g_proof = decode_magnetar_proof(&proof_bytes).unwrap();

    verify_magnetar_guest(&g_rom, &g_ram, &g_proof).expect("guest verifier must accept valid RV64I proof");

    // Truncated wire stream rejected at decode
    assert!(decode_magnetar_proof(&proof_bytes[..proof_bytes.len() - 1]).is_err());

    // Tamper 1: Virtual Spartan seg_eval
    let mut p = proof.clone();
    p.virtual_spartan.seg_evals[0] += Gf128::ONE;
    assert!(verify_magnetar_guest(&g_rom, &g_ram, &decode_magnetar_proof(&encode_magnetar_proof(&p)).unwrap()).is_err());

    // Tamper 2: Reg Twist rw_val_eval
    let mut p = proof.clone();
    p.reg_twist.rw_val_eval += Gf128::ONE;
    assert!(verify_magnetar_guest(&g_rom, &g_ram, &decode_magnetar_proof(&encode_magnetar_proof(&p)).unwrap()).is_err());

    // Tamper 3: RAM Twist val_inc_eval
    let mut p = proof.clone();
    p.ram_twist.val_inc_eval += Gf128::ONE;
    assert!(verify_magnetar_guest(&g_rom, &g_ram, &decode_magnetar_proof(&encode_magnetar_proof(&p)).unwrap()).is_err());

    // Tamper 4: Shift Router stage1_a_eval
    let mut p = proof.clone();
    p.shift_router.stage1_a_eval += Gf128::ONE;
    assert!(verify_magnetar_guest(&g_rom, &g_ram, &decode_magnetar_proof(&encode_magnetar_proof(&p)).unwrap()).is_err());

    // Tamper 5: Store Router inc_ram_eval
    let mut p = proof.clone();
    p.store_router.inc_ram_eval += Gf128::ONE;
    assert!(verify_magnetar_guest(&g_rom, &g_ram, &decode_magnetar_proof(&encode_magnetar_proof(&p)).unwrap()).is_err());

    // Tamper 6: Bytecode Shout group_fetch_eval
    let mut p = proof.clone();
    p.bytecode_shout.group_fetch_evals[0] += Gf128::ONE;
    assert!(verify_magnetar_guest(&g_rom, &g_ram, &decode_magnetar_proof(&encode_magnetar_proof(&p)).unwrap()).is_err());

    // Tamper 7: Mosaic batch sumcheck
    let mut p = proof.clone();
    p.mosaic_proof.batch_sumcheck.rounds[0].coeffs[0] += Gf128::ONE;
    assert!(verify_magnetar_guest(&g_rom, &g_ram, &decode_magnetar_proof(&encode_magnetar_proof(&p)).unwrap()).is_err());

    // Tamper 8: Mosaic rs_partials
    let mut p = proof.clone();
    p.mosaic_proof.rs_partials[0] += Gf128::ONE;
    assert!(verify_magnetar_guest(&g_rom, &g_ram, &decode_magnetar_proof(&encode_magnetar_proof(&p)).unwrap()).is_err());

    // Tamper 9: Ligerito opened row
    let mut p = proof.clone();
    p.mosaic_proof.ligerito_proof.initial_proof.opened_rows[0][0] += Gf128::ONE;
    assert!(verify_magnetar_guest(&g_rom, &g_ram, &decode_magnetar_proof(&encode_magnetar_proof(&p)).unwrap()).is_err());

    // Tamper 10: Ligerito Merkle sibling
    let mut p = proof.clone();
    if let Some(s) = p
        .mosaic_proof
        .ligerito_proof
        .initial_proof
        .merkle_proof
        .siblings
        .first_mut()
    {
        s[0] ^= 0xff;
    } else {
        p.commitment.root[0] ^= 0xff;
    }
    assert!(verify_magnetar_guest(&g_rom, &g_ram, &decode_magnetar_proof(&encode_magnetar_proof(&p)).unwrap()).is_err());

    // Tamper 11: Public Initial RAM
    let mut bad_ram = g_ram.clone();
    bad_ram.entries[0].1 ^= 1;
    assert!(verify_magnetar_guest(&g_rom, &bad_ram, &g_proof).is_err());

    // Tamper 12: Public ROM imm
    let mut bad_rom = g_rom.clone();
    bad_rom.entries[0].imm ^= 1;
    assert!(verify_magnetar_guest(&bad_rom, &g_ram, &g_proof).is_err());
}

#[test]
fn full_rv64im_and_all_precompiles_parity_and_tamper() {
    let rom_base = 0x1000u64;
    let ram_base = 0x1000_0000u64;

    const IV: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut msg = [0u8; 64];
    msg[0..3].copy_from_slice(b"abc");
    msg[3] = 0x80;
    msg[62..64].copy_from_slice(&24u16.to_be_bytes());

    let mut init_pairs: Vec<(u32, u64)> = Vec::new();
    for i in 0..4u32 {
        init_pairs.push((
            i,
            (IV[2 * i as usize] as u64) | ((IV[2 * i as usize + 1] as u64) << 32),
        ));
    }
    for i in 0..8u32 {
        init_pairs.push((
            4 + i,
            u64::from_le_bytes(msg[(i as usize) * 8..(i as usize + 1) * 8].try_into().unwrap()),
        ));
    }
    // GF128 operands at word 38..42 (byte +304, +320)
    let gf_a = Gf128(0x0123_4567_89ab_cdef_fedc_ba98_7654_3210u128);
    let gf_b = Gf128(0xa1b2_c3d4_e5f6_0718_192a_3b4c_5d6e_7f80u128);
    init_pairs.push((38, gf_a.0 as u64));
    init_pairs.push((39, (gf_a.0 >> 64) as u64));
    init_pairs.push((40, gf_b.0 as u64));
    init_pairs.push((41, (gf_b.0 >> 64) as u64));

    // DOT16 operands: acc at word 42..44 (+336), a[16] at 44..76 (+352), b[16] at 76..108 (+608)
    for k in 0..16u32 {
        let av = 0x100 + k as u64;
        let bv = 0x200 + k as u64;
        init_pairs.push((44 + 2 * k, av));
        init_pairs.push((76 + 2 * k, bv));
    }
    // Public IO commit digest at word 110..114 (+880)
    for i in 0..4u32 {
        init_pairs.push((110 + i, 0xaa00 + i as u64));
    }
    // MUL32_8 operands: a at word 158..162 (+1264), b at word 162..166 (+1296), dst at word 150..158 (+1200)
    for k in 0..4u32 {
        init_pairs.push((158 + k, (0x1234_0001u64 + k as u64) | ((0x5678_0002u64 + k as u64) << 32)));
        init_pairs.push((162 + k, (0x9abc_0003u64 + k as u64) | ((0x0def_0004u64 + k as u64) << 32)));
    }
    // NTT_BFLY8 operands: u at word 174..178 (+1392), b at word 178..182 (+1424), zeta+limb at word 182..187 (+1456), dst at word 166..174 (+1328)
    for k in 0..4u32 {
        init_pairs.push((174 + k, (1000u64 + k as u64) | ((2000u64 + k as u64) << 32)));
        init_pairs.push((178 + k, (3000u64 + k as u64) | ((4000u64 + k as u64) << 32)));
        init_pairs.push((182 + k, (5000u64 + k as u64) | ((6000u64 + k as u64) << 32)));
    }
    init_pairs.push((186, 1)); // limb = 1 (Q1)

    let init = SparseInitialRam::from_pairs(init_pairs);
    let mut hint_tape = HintTape::new(vec![0x1122_3344_5566_7788]);

    let prog = vec![
        // RV64M Mul & Div
        enc(Op::Addi, 1, 0, 0, 7, 0),
        enc(Op::Addi, 2, 0, 0, 13, 0),
        enc(Op::Mul, 3, 1, 2, 0, 0),
        enc(Op::Divu, 4, 2, 1, 0, 0),
        // SYS_HINT_LEN + SYS_HINT + SYS_COMMIT
        enc(Op::Addi, 17, 0, 0, SYS_HINT_LEN as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
        enc(Op::Add, 18, 10, 0, 0, 0),
        enc(Op::Addi, 17, 0, 0, SYS_HINT as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
        enc(Op::Add, 19, 10, 0, 0, 0),
        enc(Op::Lui, 5, 0, 0, 0x1000_0000, 0),
        enc(Op::Addi, 10, 5, 0, 880, 0),
        enc(Op::Addi, 17, 0, 0, SYS_COMMIT as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
        // SHA256
        enc(Op::Add, 10, 5, 0, 0, 0),
        enc(Op::Addi, 11, 5, 0, 32, 0),
        enc(Op::Addi, 17, 0, 0, SYS_SHA256_COMPRESS as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
        // Keccak
        enc(Op::Addi, 10, 5, 0, 96, 0),
        enc(Op::Addi, 17, 0, 0, SYS_KECCAK_PERMUTE as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
        // GF128
        enc(Op::Addi, 10, 5, 0, 304, 0),
        enc(Op::Addi, 11, 5, 0, 320, 0),
        enc(Op::Addi, 17, 0, 0, SYS_GF128_MUL as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
        // GF128_DOT16
        enc(Op::Addi, 10, 5, 0, 336, 0),
        enc(Op::Addi, 11, 5, 0, 352, 0),
        enc(Op::Addi, 12, 5, 0, 608, 0),
        enc(Op::Addi, 17, 0, 0, SYS_GF128_DOT16 as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
        // GF128_MUL16 (dst=864, a=352, b=608)
        enc(Op::Addi, 10, 5, 0, 864, 0),
        enc(Op::Addi, 11, 5, 0, 352, 0),
        enc(Op::Addi, 12, 5, 0, 608, 0),
        enc(Op::Addi, 17, 0, 0, SYS_GF128_MUL16 as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
        // MUL32_8 (dst=1200, a=1264, b=1296)
        enc(Op::Addi, 10, 5, 0, 1200, 0),
        enc(Op::Addi, 11, 5, 0, 1264, 0),
        enc(Op::Addi, 12, 5, 0, 1296, 0),
        enc(Op::Addi, 17, 0, 0, SYS_MUL32_8 as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
        // NTT_BFLY8 (dst=1328, u=1392, b=1424, zeta+limb=1456)
        enc(Op::Addi, 10, 5, 0, 1328, 0),
        enc(Op::Addi, 11, 5, 0, 1392, 0),
        enc(Op::Addi, 12, 5, 0, 1424, 0),
        enc(Op::Addi, 13, 5, 0, 1456, 0),
        enc(Op::Addi, 17, 0, 0, SYS_NTT_BFLY8 as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
        // Exit
        enc(Op::Addi, 17, 0, 0, SYS_EXIT as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
    ];
    let cfg = MachineConfig {
        entry: rom_base,
        rom_base,
        ram_base,
        ram_size: 1 << 19,
        stack_top: ram_base + (1 << 19),
        max_cycles: 2048,
    };
    let rom = preprocess_rv64i(&ProgramImage::new(rom_base, prog), &cfg, 16).unwrap();
    assert!(rom.uses_muldiv());
    assert!(rom.precompile_cfg.sha256);
    assert!(rom.precompile_cfg.keccak);
    assert!(rom.precompile_cfg.gf128);
    assert!(rom.precompile_cfg.gf128_dot);
    assert!(rom.precompile_cfg.gf128_mul16);
    assert!(rom.precompile_cfg.mul32_8);
    assert!(rom.precompile_cfg.ntt_bfly8);
    assert!(rom.precompile_cfg.hint);

    let trace = execute_compact_sparse_with_hints(&rom, &init, &mut hint_tape, 2048).unwrap();
    let r1cs = build_dual_cpu_r1cs(rom_base, ram_base);
    let (proof, _) = prove_magnetar(&rom, trace, Some(&r1cs)).unwrap();
    verify_magnetar(&rom, &init, &proof, Some(&r1cs)).unwrap();

    let g_rom = decode_preprocessed_rom(&encode_preprocessed_rom(&rom)).unwrap();
    let g_ram = decode_sparse_initial_ram(&encode_sparse_initial_ram(&init)).unwrap();
    let g_proof = decode_magnetar_proof(&encode_magnetar_proof(&proof)).unwrap();

    verify_magnetar_guest(&g_rom, &g_ram, &g_proof)
        .expect("guest verifier must accept RV64IM + all 4 crypto precompiles + hint/commit");

    // Adversarial tamper on each coprocessor sub-proof
    let mut p = proof.clone();
    p.muldiv.as_mut().unwrap().muldiv_proof.row_w_eval += Gf128::ONE;
    assert!(verify_magnetar_guest(&g_rom, &g_ram, &decode_magnetar_proof(&encode_magnetar_proof(&p)).unwrap()).is_err());

    let mut p = proof.clone();
    p.precompiles
        .as_mut()
        .unwrap()
        .sha256_proof
        .as_mut()
        .unwrap()
        .row_w_eval += Gf128::ONE;
    assert!(verify_magnetar_guest(&g_rom, &g_ram, &decode_magnetar_proof(&encode_magnetar_proof(&p)).unwrap()).is_err());

    let mut p = proof.clone();
    p.precompiles
        .as_mut()
        .unwrap()
        .keccak_proof
        .as_mut()
        .unwrap()
        .row_w_eval += Gf128::ONE;
    assert!(verify_magnetar_guest(&g_rom, &g_ram, &decode_magnetar_proof(&encode_magnetar_proof(&p)).unwrap()).is_err());

    let mut p = proof.clone();
    p.precompiles
        .as_mut()
        .unwrap()
        .gf128_proof
        .as_mut()
        .unwrap()
        .row_w_eval += Gf128::ONE;
    assert!(verify_magnetar_guest(&g_rom, &g_ram, &decode_magnetar_proof(&encode_magnetar_proof(&p)).unwrap()).is_err());

    let mut p = proof.clone();
    p.precompiles
        .as_mut()
        .unwrap()
        .gf128_dot_proof
        .as_mut()
        .unwrap()
        .row_w_eval += Gf128::ONE;
    assert!(verify_magnetar_guest(&g_rom, &g_ram, &decode_magnetar_proof(&encode_magnetar_proof(&p)).unwrap()).is_err());

    let mut p = proof.clone();
    p.precompiles
        .as_mut()
        .unwrap()
        .gf128_mul16_proof
        .as_mut()
        .unwrap()
        .row_w_eval += Gf128::ONE;
    assert!(verify_magnetar_guest(&g_rom, &g_ram, &decode_magnetar_proof(&encode_magnetar_proof(&p)).unwrap()).is_err());

    let mut p = proof.clone();
    p.precompiles
        .as_mut()
        .unwrap()
        .mul32_8_proof
        .as_mut()
        .unwrap()
        .row_w_eval += Gf128::ONE;
    assert!(verify_magnetar_guest(&g_rom, &g_ram, &decode_magnetar_proof(&encode_magnetar_proof(&p)).unwrap()).is_err());

    let mut p = proof.clone();
    p.precompiles
        .as_mut()
        .unwrap()
        .ntt_bfly8_proof
        .as_mut()
        .unwrap()
        .row_w_eval += Gf128::ONE;
    assert!(verify_magnetar_guest(&g_rom, &g_ram, &decode_magnetar_proof(&encode_magnetar_proof(&p)).unwrap()).is_err());
}

#[test]
fn sparse_28bit_ram_parity_and_tamper() {
    let rom_base = 0x1000u64;
    let ram_base = 0x1_0000_0000u64; // aligned to 2^(28+3) = 2 GiB!
    let high_off = 0x3fff_0000i64; // word index ~ 0x07ff_e000 > 2^26
    let prog = vec![
        enc(Op::Lui, 10, 0, 0, high_off, 0),
        enc(Op::Addi, 11, 0, 0, 1, 0),
        enc(Op::Slli, 11, 11, 0, 0, 32), // x11 = 0x1_0000_0000
        enc(Op::Add, 10, 10, 11, 0, 0),
        enc(Op::Ld, 12, 10, 0, 0, 0),
        enc(Op::Addi, 12, 12, 0, 77, 0),
        enc(Op::Sd, 0, 10, 12, 0, 0),
        enc(Op::Addi, 17, 0, 0, SYS_EXIT as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
    ];
    let cfg = MachineConfig {
        entry: rom_base,
        rom_base,
        ram_base,
        ram_size: 1 << 31, // 28-bit word addresses = 2 GiB
        stack_top: ram_base + (1 << 31),
        max_cycles: 128,
    };
    let rom = preprocess_rv64i(&ProgramImage::new(rom_base, prog), &cfg, 28).unwrap();
    let high_word = (high_off as u64 >> 3) as u32;
    let init = SparseInitialRam::from_pairs([(high_word, 1000)]);
    let trace = execute_compact_sparse(&rom, &init, 32).unwrap();
    let r1cs = build_dual_cpu_r1cs(rom_base, ram_base);
    let (proof, _) = prove_magnetar(&rom, trace, Some(&r1cs)).unwrap();
    verify_magnetar(&rom, &init, &proof, Some(&r1cs)).unwrap();

    let g_rom = decode_preprocessed_rom(&encode_preprocessed_rom(&rom)).unwrap();
    let g_ram = decode_sparse_initial_ram(&encode_sparse_initial_ram(&init)).unwrap();
    let g_proof = decode_magnetar_proof(&encode_magnetar_proof(&proof)).unwrap();

    verify_magnetar_guest(&g_rom, &g_ram, &g_proof)
        .expect("guest verifier must accept 28-bit sparse RAM proof");

    let mut bad_ram = g_ram.clone();
    bad_ram.entries[0].1 += 1;
    assert!(verify_magnetar_guest(&g_rom, &bad_ram, &g_proof).is_err());
}

#[test]
fn committed_rom_parity_and_tamper() {
    let rom_base = 0x1000u64;
    let ram_base = 0x1000_0000u64;

    const IV: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut msg = [0u8; 64];
    msg[0..3].copy_from_slice(b"abc");
    msg[3] = 0x80;
    msg[62..64].copy_from_slice(&24u16.to_be_bytes());

    let mut init_pairs: Vec<(u32, u64)> = Vec::new();
    for i in 0..4u32 {
        init_pairs.push((
            i,
            (IV[2 * i as usize] as u64) | ((IV[2 * i as usize + 1] as u64) << 32),
        ));
    }
    for i in 0..8u32 {
        init_pairs.push((
            4 + i,
            u64::from_le_bytes(msg[(i as usize) * 8..(i as usize + 1) * 8].try_into().unwrap()),
        ));
    }
    let gf_a = Gf128(0x0123_4567_89ab_cdef_fedc_ba98_7654_3210u128);
    let gf_b = Gf128(0xa1b2_c3d4_e5f6_0718_192a_3b4c_5d6e_7f80u128);
    init_pairs.push((38, gf_a.0 as u64));
    init_pairs.push((39, (gf_a.0 >> 64) as u64));
    init_pairs.push((40, gf_b.0 as u64));
    init_pairs.push((41, (gf_b.0 >> 64) as u64));
    for k in 0..16u32 {
        init_pairs.push((44 + 2 * k, 0x100 + k as u64));
        init_pairs.push((76 + 2 * k, 0x200 + k as u64));
    }
    for i in 0..4u32 {
        init_pairs.push((110 + i, 0xaa00 + i as u64));
    }

    let init = SparseInitialRam::from_pairs(init_pairs);
    let mut hint_tape = HintTape::new(vec![0x1122_3344_5566_7788]);
    let prog = vec![
        enc(Op::Addi, 1, 0, 0, 7, 0),
        enc(Op::Addi, 2, 0, 0, 13, 0),
        enc(Op::Mul, 3, 1, 2, 0, 0),
        enc(Op::Divu, 4, 2, 1, 0, 0),
        enc(Op::Addi, 17, 0, 0, SYS_HINT_LEN as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
        enc(Op::Addi, 17, 0, 0, SYS_HINT as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
        enc(Op::Lui, 5, 0, 0, 0x1000_0000, 0),
        enc(Op::Addi, 10, 5, 0, 880, 0),
        enc(Op::Addi, 17, 0, 0, SYS_COMMIT as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
        enc(Op::Add, 10, 5, 0, 0, 0),
        enc(Op::Addi, 11, 5, 0, 32, 0),
        enc(Op::Addi, 17, 0, 0, SYS_SHA256_COMPRESS as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
        enc(Op::Addi, 10, 5, 0, 96, 0),
        enc(Op::Addi, 17, 0, 0, SYS_KECCAK_PERMUTE as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
        enc(Op::Addi, 10, 5, 0, 304, 0),
        enc(Op::Addi, 11, 5, 0, 320, 0),
        enc(Op::Addi, 17, 0, 0, SYS_GF128_MUL as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
        enc(Op::Addi, 10, 5, 0, 336, 0),
        enc(Op::Addi, 11, 5, 0, 352, 0),
        enc(Op::Addi, 12, 5, 0, 608, 0),
        enc(Op::Addi, 17, 0, 0, SYS_GF128_DOT16 as i64, 0),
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
        max_cycles: 1024,
    };
    let rom = preprocess_rv64i(&ProgramImage::new(rom_base, prog), &cfg, 16).unwrap();
    let crom = CommittedRom::from_rom(&rom).unwrap();
    let trace = execute_compact_sparse_with_hints(&rom, &init, &mut hint_tape, 512).unwrap();
    let r1cs = build_dual_cpu_r1cs(rom_base, ram_base);
    let (proof, _) = prove_magnetar_with_rom(&rom, &crom, trace, Some(&r1cs)).unwrap();
    verify_magnetar_committed_rom(&crom.header, &init, &proof, Some(&r1cs)).unwrap();

    let g_hdr = decode_committed_rom_header(&encode_committed_rom_header(&crom.header)).unwrap();
    let g_ram = decode_sparse_initial_ram(&encode_sparse_initial_ram(&init)).unwrap();
    let g_proof = decode_magnetar_proof(&encode_magnetar_proof(&proof)).unwrap();

    verify_magnetar_guest_committed_rom(&g_hdr, &g_ram, &g_proof)
        .expect("guest verifier must accept CommittedRom RV64IM + all precompiles proof");

    let mut p = proof.clone();
    p.rom_opening.as_mut().unwrap().rom_point_eval += Gf128::ONE;
    assert!(verify_magnetar_guest_committed_rom(&g_hdr, &g_ram, &decode_magnetar_proof(&encode_magnetar_proof(&p)).unwrap()).is_err());

    let mut p = proof.clone();
    p.rom_opening.as_mut().unwrap().col_sumcheck.rounds[0].coeffs[0] += Gf128::ONE;
    assert!(verify_magnetar_guest_committed_rom(&g_hdr, &g_ram, &decode_magnetar_proof(&encode_magnetar_proof(&p)).unwrap()).is_err());

    let mut p = proof.clone();
    p.rom_opening.as_mut().unwrap().mosaic_proof.v_star += Gf128::ONE;
    assert!(verify_magnetar_guest_committed_rom(&g_hdr, &g_ram, &decode_magnetar_proof(&encode_magnetar_proof(&p)).unwrap()).is_err());

    let mut bad_hdr = g_hdr.clone();
    bad_hdr.rom_commitment.root[0] ^= 1;
    assert!(verify_magnetar_guest_committed_rom(&bad_hdr, &g_ram, &g_proof).is_err());

    let mut bad_hdr2 = g_hdr.clone();
    bad_hdr2.uses_muldiv = false;
    assert!(verify_magnetar_guest_committed_rom(&bad_hdr2, &g_ram, &g_proof).is_err());
}

fn to_guest_sc(s: &SumcheckProof) -> GuestSumcheckProof {
    GuestSumcheckProof {
        rounds: s
            .rounds
            .iter()
            .map(|r| GuestSumcheckRound {
                coeffs: to_guest_vec(&r.coeffs),
            })
            .collect(),
    }
}

fn to_guest_zk_sc(s: &ZkSumcheckProof) -> GuestZkSumcheckProof {
    GuestZkSumcheckProof {
        mask_sum: GuestGf128::from_u128(s.mask_sum.0),
        masked_rounds: to_guest_sc(&s.masked_rounds),
        mask_eval: GuestGf128::from_u128(s.mask_eval.0),
    }
}

fn to_guest_merkle(m: &PrunedMerkleProof) -> GuestPrunedMerkleProof {
    GuestPrunedMerkleProof {
        siblings: m.siblings.clone(),
    }
}

fn to_guest_level(l: &LevelProof) -> GuestLevelProof {
    GuestLevelProof {
        opened_rows: l.opened_rows.iter().map(|r| to_guest_vec(r)).collect(),
        merkle_proof: to_guest_merkle(&l.merkle_proof),
        pow_nonce: l.pow_nonce,
    }
}

fn to_guest_small_vec(p: &ZkSmallVectorProof) -> GuestZkSmallVectorProof {
    GuestZkSmallVectorProof {
        cm_u: p.cm_u,
        col_sc: p.col_sc.as_ref().map(|sc| {
            magnetar_verifier_guest::zk::GuestZkSmallColSumcheck {
                g_sum: GuestGf128::from_u128(sc.g_sum.0),
                masked_rounds: to_guest_sc(&sc.masked_rounds),
                z_g: to_guest_vec(&sc.z_g),
            }
        }),
        s_u: GuestGf128::from_u128(p.s_u.0),
        m_masked: to_guest_vec(&p.m_masked),
        m_openings: to_guest_vec(&p.m_openings),
        m_merkle: to_guest_merkle(&p.m_merkle),
        u_openings: to_guest_vec(&p.u_openings),
        u_merkle: to_guest_merkle(&p.u_merkle),
        pow_nonce: p.pow_nonce,
    }
}

fn to_guest_ligerito_zk(p: &LigeritoZkProof) -> GuestLigeritoZkProof {
    GuestLigeritoZkProof {
        config: GuestLigeritoConfig {
            log_size: p.config.log_size,
            initial_log_m: p.config.initial_log_m,
            initial_k: p.config.initial_k,
            log_dims: p.config.log_dims.clone(),
            ks: p.config.ks.clone(),
            num_queries: p.config.num_queries,
        },
        cm_sc_mask: p.cm_sc_mask,
        sc_mask_log_m: p.sc_mask_log_m,
        col_eval_sc: to_guest_zk_sc(&p.col_eval_sc),
        step_sumchecks: p.step_sumchecks.iter().map(to_guest_zk_sc).collect(),
        sc_mask_proof: p.sc_mask_proof.as_ref().map(to_guest_small_vec),
        initial_proof: to_guest_level(&p.initial_proof),
        initial_s: GuestGf128::from_u128(p.initial_s.0),
        recursive_commitments: p.recursive_commitments.clone(),
        recursive_proofs: p.recursive_proofs.iter().map(to_guest_level).collect(),
        recursive_s: to_guest_vec(&p.recursive_s),
        cm_yr_u: p.cm_yr_u,
        yr_s_u: GuestGf128::from_u128(p.yr_s_u.0),
        yr_masked: to_guest_vec(&p.yr_masked),
        final_proof: to_guest_level(&p.final_proof),
        yr_u_openings: to_guest_vec(&p.yr_u_openings),
        yr_u_merkle: to_guest_merkle(&p.yr_u_merkle),
    }
}

fn to_guest_mosaic_zk(p: &MosaicZkSharedProof) -> GuestMosaicZkSharedProof {
    GuestMosaicZkSharedProof {
        batch_sumcheck: to_guest_sc(&p.batch_sumcheck),
        v_g: GuestGf128::from_u128(p.v_g.0),
        rs_partials: to_guest_vec(&p.rs_partials),
        rs_sumcheck: to_guest_sc(&p.rs_sumcheck),
        v_star: GuestGf128::from_u128(p.v_star.0),
        ligerito_proof: to_guest_ligerito_zk(&p.ligerito_proof),
    }
}

fn to_guest_magnetar_zk(p: &MagnetarZkProof) -> GuestMagnetarZkProof {
    let dummy_lvl = LevelProof {
        opened_rows: Vec::new(),
        merkle_proof: PrunedMerkleProof {
            siblings: Vec::new(),
        },
        pow_nonce: 0,
    };
    let dummy_mosaic = MosaicProof {
        batch_sumcheck: SumcheckProof { rounds: Vec::new() },
        v_g: Gf128::ZERO,
        rs_partials: Vec::new(),
        rs_sumcheck: SumcheckProof { rounds: Vec::new() },
        v_star: Gf128::ZERO,
        ligerito_proof: LigeritoProof {
            config: LigeritoConfig::for_log_size(10),
            col_eval_rounds: Vec::new(),
            initial_proof: dummy_lvl.clone(),
            initial_s: Gf128::ZERO,
            recursive_commitments: Vec::new(),
            sumcheck_rounds: Vec::new(),
            recursive_proofs: Vec::new(),
            recursive_s: Vec::new(),
            yr: Vec::new(),
            final_proof: dummy_lvl,
        },
    };
    let shim = MagnetarProof {
        log_cycles: p.log_cycles,
        commitment: p.commitment,
        virtual_spartan: p.virtual_spartan.clone(),
        reg_twist: p.reg_twist.clone(),
        reg_idx_evals: p.reg_idx_evals,
        reg_idx_bits_proof: p.reg_idx_bits_proof.clone(),
        ram_twist: p.ram_twist.clone(),
        ram_addr_bits_proof: p.ram_addr_bits_proof.clone(),
        shift_router: p.shift_router.clone(),
        store_router: p.store_router.clone(),
        muldiv: p.muldiv.clone(),
        precompiles: p.precompiles.clone(),
        bytecode_shout: p.bytecode_shout.clone(),
        rom_opening: p.rom_opening.clone(),
        mosaic_proof: dummy_mosaic,
    };
    let g_base = decode_magnetar_proof(&encode_magnetar_proof(&shim)).unwrap();
    GuestMagnetarZkProof {
        log_cycles: g_base.log_cycles,
        commitment: g_base.commitment,
        cm_zk_aux: p.cm_zk_aux,
        zk_aux_log_m: p.zk_aux_log_m,
        zk_num_rand_slots: p.zk_num_rand_slots,
        zk_num_prods: p.zk_num_prods,
        sc_masked_inits: to_guest_vec(&p.sc_masked_inits),
        zk_products: p
            .zk_products
            .iter()
            .map(|bp| GuestBlindedProductProof {
                a_blind: GuestGf128::from_u128(bp.a_blind.0),
                b_blind: GuestGf128::from_u128(bp.b_blind.0),
                c_blind: GuestGf128::from_u128(bp.c_blind.0),
                z: GuestGf128::from_u128(bp.z.0),
            })
            .collect(),
        virtual_spartan: g_base.virtual_spartan,
        reg_twist: g_base.reg_twist,
        reg_idx_evals: g_base.reg_idx_evals,
        reg_idx_bits_proof: g_base.reg_idx_bits_proof,
        ram_twist: g_base.ram_twist,
        ram_addr_bits_proof: g_base.ram_addr_bits_proof,
        shift_router: g_base.shift_router,
        store_router: g_base.store_router,
        muldiv: g_base.muldiv,
        precompiles: g_base.precompiles,
        bytecode_shout: g_base.bytecode_shout,
        rom_opening: g_base.rom_opening,
        mosaic_zk_proof: to_guest_mosaic_zk(&p.mosaic_zk_proof),
        zk_aux_proof: to_guest_small_vec(&p.zk_aux_proof),
    }
}

#[test]
fn magnetar_zk_guest_parity_inline_and_committed_rom() {
    let rom_base = 0x1000u64;
    let ram_base = 0x1000_0000u64;
    let mut init_pairs = Vec::new();
    const IV: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let msg = [0x42u8; 64];
    for i in 0..4u32 {
        init_pairs.push((
            i,
            (IV[2 * i as usize] as u64) | ((IV[2 * i as usize + 1] as u64) << 32),
        ));
    }
    for i in 0..8u32 {
        init_pairs.push((
            4 + i,
            u64::from_le_bytes(msg[(i as usize) * 8..(i as usize + 1) * 8].try_into().unwrap()),
        ));
    }
    let gf_a = Gf128(0x0123_4567_89ab_cdef_fedc_ba98_7654_3210u128);
    let gf_b = Gf128(0xa1b2_c3d4_e5f6_0718_192a_3b4c_5d6e_7f80u128);
    init_pairs.push((38, gf_a.0 as u64));
    init_pairs.push((39, (gf_a.0 >> 64) as u64));
    init_pairs.push((40, gf_b.0 as u64));
    init_pairs.push((41, (gf_b.0 >> 64) as u64));
    for k in 0..16u32 {
        init_pairs.push((44 + 2 * k, 0x100 + k as u64));
        init_pairs.push((76 + 2 * k, 0x200 + k as u64));
    }
    for i in 0..4u32 {
        init_pairs.push((110 + i, 0xaa00 + i as u64));
    }
    for k in 0..4u32 {
        init_pairs.push((158 + k, (0x1234_0001u64 + k as u64) | ((0x5678_0002u64 + k as u64) << 32)));
        init_pairs.push((162 + k, (0x9abc_0003u64 + k as u64) | ((0x0def_0004u64 + k as u64) << 32)));
    }
    for k in 0..4u32 {
        init_pairs.push((174 + k, (1000u64 + k as u64) | ((2000u64 + k as u64) << 32)));
        init_pairs.push((178 + k, (3000u64 + k as u64) | ((4000u64 + k as u64) << 32)));
        init_pairs.push((182 + k, (5000u64 + k as u64) | ((6000u64 + k as u64) << 32)));
    }
    init_pairs.push((186, 0)); // limb = 0 (Q0)

    let init = SparseInitialRam::from_pairs(init_pairs);
    let mut hint_tape1 = HintTape::new(vec![0x1122_3344_5566_7788]);
    let mut hint_tape2 = HintTape::new(vec![0x1122_3344_5566_7788]);
    let prog = vec![
        enc(Op::Addi, 1, 0, 0, 7, 0),
        enc(Op::Addi, 2, 0, 0, 13, 0),
        enc(Op::Mul, 3, 1, 2, 0, 0),
        enc(Op::Divu, 4, 2, 1, 0, 0),
        enc(Op::Addi, 17, 0, 0, SYS_HINT_LEN as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
        enc(Op::Addi, 17, 0, 0, SYS_HINT as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
        enc(Op::Lui, 5, 0, 0, 0x1000_0000, 0),
        enc(Op::Addi, 10, 5, 0, 880, 0),
        enc(Op::Addi, 17, 0, 0, SYS_COMMIT as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
        enc(Op::Add, 10, 5, 0, 0, 0),
        enc(Op::Addi, 11, 5, 0, 32, 0),
        enc(Op::Addi, 17, 0, 0, SYS_SHA256_COMPRESS as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
        enc(Op::Addi, 10, 5, 0, 96, 0),
        enc(Op::Addi, 17, 0, 0, SYS_KECCAK_PERMUTE as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
        enc(Op::Addi, 10, 5, 0, 304, 0),
        enc(Op::Addi, 11, 5, 0, 320, 0),
        enc(Op::Addi, 17, 0, 0, SYS_GF128_MUL as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
        enc(Op::Addi, 10, 5, 0, 336, 0),
        enc(Op::Addi, 11, 5, 0, 352, 0),
        enc(Op::Addi, 12, 5, 0, 608, 0),
        enc(Op::Addi, 17, 0, 0, SYS_GF128_DOT16 as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
        enc(Op::Addi, 10, 5, 0, 864, 0),
        enc(Op::Addi, 11, 5, 0, 352, 0),
        enc(Op::Addi, 12, 5, 0, 608, 0),
        enc(Op::Addi, 17, 0, 0, SYS_GF128_MUL16 as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
        enc(Op::Addi, 10, 5, 0, 1200, 0),
        enc(Op::Addi, 11, 5, 0, 1264, 0),
        enc(Op::Addi, 12, 5, 0, 1296, 0),
        enc(Op::Addi, 17, 0, 0, SYS_MUL32_8 as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
        enc(Op::Addi, 10, 5, 0, 1328, 0),
        enc(Op::Addi, 11, 5, 0, 1392, 0),
        enc(Op::Addi, 12, 5, 0, 1424, 0),
        enc(Op::Addi, 13, 5, 0, 1456, 0),
        enc(Op::Addi, 17, 0, 0, SYS_NTT_BFLY8 as i64, 0),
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
        max_cycles: 2048,
    };
    let rom = preprocess_rv64i(&ProgramImage::new(rom_base, prog), &cfg, 16).unwrap();
    let crom = CommittedRom::from_rom(&rom).unwrap();
    let r1cs = build_dual_cpu_r1cs(rom_base, ram_base);

    let g_rom = decode_preprocessed_rom(&encode_preprocessed_rom(&rom)).unwrap();
    let g_hdr = decode_committed_rom_header(&encode_committed_rom_header(&crom.header)).unwrap();
    let g_ram = decode_sparse_initial_ram(&encode_sparse_initial_ram(&init)).unwrap();

    // 1. Inline ROM ZK host <-> guest parity
    let trace1 = execute_compact_sparse_with_hints(&rom, &init, &mut hint_tape1, 2048).unwrap();
    let mut rng1 = HostZkRng::from_seed([0x51u8; 32]);
    let (proof1, _) = prove_magnetar_zk(&rom, trace1, Some(&r1cs), &mut rng1).unwrap();
    verify_magnetar_zk(&rom, &init, &proof1, Some(&r1cs)).unwrap();
    let g_zk1 = to_guest_magnetar_zk(&proof1);
    verify_magnetar_zk_guest(&g_rom, &g_ram, &g_zk1)
        .expect("guest ZK verifier MUST accept inline RV64IM + all precompiles proof");

    // Tamper checks (inline)
    let mut bad_cm = g_zk1.clone();
    bad_cm.cm_zk_aux[0] ^= 1;
    assert!(verify_magnetar_zk_guest(&g_rom, &g_ram, &bad_cm).is_err());

    let mut bad_sc = g_zk1.clone();
    bad_sc.sc_masked_inits[0] = bad_sc.sc_masked_inits[0] + GuestGf128::ONE;
    assert!(verify_magnetar_zk_guest(&g_rom, &g_ram, &bad_sc).is_err());

    let mut bad_bp = g_zk1.clone();
    bad_bp.zk_products[0].c_blind = bad_bp.zk_products[0].c_blind + GuestGf128::ONE;
    assert!(verify_magnetar_zk_guest(&g_rom, &g_ram, &bad_bp).is_err());

    // 2. CommittedRom ZK host <-> guest parity
    let trace2 = execute_compact_sparse_with_hints(&rom, &init, &mut hint_tape2, 2048).unwrap();
    let mut rng2 = HostZkRng::from_seed([0x62u8; 32]);
    let (proof2, _) = prove_magnetar_zk_with_rom(&rom, &crom, trace2, Some(&r1cs), &mut rng2).unwrap();
    verify_magnetar_zk_committed_rom(&crom.header, &init, &proof2, Some(&r1cs)).unwrap();
    let g_zk2 = to_guest_magnetar_zk(&proof2);
    verify_magnetar_zk_guest_committed_rom(&g_hdr, &g_ram, &g_zk2)
        .expect("guest ZK verifier MUST accept CommittedRom RV64IM + all precompiles proof");

    let mut bad_rom_open = g_zk2.clone();
    bad_rom_open.rom_opening.as_mut().unwrap().rom_point_eval =
        bad_rom_open.rom_opening.as_ref().unwrap().rom_point_eval + GuestGf128::ONE;
    assert!(verify_magnetar_zk_guest_committed_rom(&g_hdr, &g_ram, &bad_rom_open).is_err());
}

/// Build a tiny RV64I program that reads 4 u64 words from `SYS_HINT`, commits them
/// via `SYS_COMMIT`, and exits. `extra_nops` lets lift vs join mock VKs have distinct ROM digests.
fn build_mock_verifier_rom(extra_nops: usize) -> (magnetar_fast::rv64i::PreprocessedRom, CommittedRom, SparseInitialRam) {
    let rom_base = 0x1000u64;
    let ram_base = 0x1000_0000u64;
    let mut prog = vec![
        enc(Op::Lui, 5, 0, 0, ram_base as i64, 0),
        enc(Op::Addi, 17, 0, 0, SYS_HINT as i64, 0),
    ];
    for i in 0..4i64 {
        prog.push(enc(Op::Ecall, 0, 0, 0, 0, 0));
        prog.push(enc(Op::Sd, 0, 5, 10, i * 8, 0));
    }
    for _ in 0..extra_nops {
        prog.push(enc(Op::Addi, 0, 0, 0, 0, 0));
    }
    prog.push(enc(Op::Addi, 10, 5, 0, 0, 0));
    prog.push(enc(Op::Addi, 17, 0, 0, SYS_COMMIT as i64, 0));
    prog.push(enc(Op::Ecall, 0, 0, 0, 0, 0));
    prog.push(enc(Op::Addi, 17, 0, 0, SYS_EXIT as i64, 0));
    prog.push(enc(Op::Ecall, 0, 0, 0, 0, 0));

    let cfg = MachineConfig {
        entry: rom_base,
        rom_base,
        ram_base,
        ram_size: 1 << 11,
        stack_top: ram_base + (1 << 11),
        max_cycles: 256,
    };
    let rom = preprocess_rv64i(&ProgramImage::new(rom_base, prog), &cfg, 8).unwrap();
    let crom = CommittedRom::from_rom(&rom).unwrap();
    (rom, crom, SparseInitialRam::new())
}

fn digest_to_words(d: &[u8; 32]) -> Vec<u64> {
    (0..4)
        .map(|i| u64::from_le_bytes(d[i * 8..(i + 1) * 8].try_into().unwrap()))
        .collect()
}

fn build_multi_segment_cont_app() -> (
    magnetar_fast::rv64i::PreprocessedRom,
    SparseInitialRam,
    Vec<u64>,
) {
    let rom_base = 0x1000u64;
    let ram_base = 0x1000_0000u64;
    let ram_addr_bits = 12;
    // Reads 2 secret hints, loops 10 times incrementing RAM[base+64] across >= 3 segments
    // (window_log_cycles = 5 => 32 cycles/segment), commits digest at ram_base, exits.
    let prog = vec![
        enc(Op::Lui, 10, 0, 0, ram_base as i64, 0),
        enc(Op::Addi, 17, 0, 0, SYS_HINT as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
        enc(Op::Addi, 5, 10, 0, 0, 0),
        enc(Op::Addi, 17, 0, 0, SYS_HINT as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
        enc(Op::Add, 6, 5, 10, 0, 0),
        enc(Op::Lui, 10, 0, 0, ram_base as i64, 0),
        enc(Op::Sd, 0, 10, 6, 64, 0),
        enc(Op::Addi, 8, 0, 0, 11, 0),
        // loop_head (idx 10):
        enc(Op::Ld, 7, 10, 0, 64, 0),
        enc(Op::Addi, 7, 7, 0, 1, 0),
        enc(Op::Sd, 0, 10, 7, 64, 0),
        enc(Op::Addi, 8, 8, 0, -1, 0),
        enc(Op::Bne, 0, 8, 0, -16, 0),
        enc(Op::Ld, 7, 10, 0, 64, 0),
        enc(Op::Ld, 9, 10, 0, 128, 0), // untouched init_ram word (idx 16)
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
    let init_ram = SparseInitialRam::from_pairs(vec![(16, 0x1000), (99, 0xfeed_face)]);
    (rom, init_ram, vec![17, 25])
}

fn guest_to_host_cont_stmt(
    s: &magnetar_verifier_guest::mem_cont::ContinuationStatement,
) -> magnetar_fast::tree_recursion::ContinuationStatement {
    magnetar_fast::tree_recursion::ContinuationStatement {
        leaf_verifier_rom_digest: s.leaf_verifier_rom_digest,
        leaf_verifier_init_ram_digest: s.leaf_verifier_init_ram_digest,
        verifier_rom_digest: s.verifier_rom_digest,
        verifier_init_ram_digest: s.verifier_init_ram_digest,
        app_rom_digest: s.app_rom_digest,
        app_init_ram_digest: s.app_init_ram_digest,
        window_log_cycles: s.window_log_cycles,
        total_segments: s.total_segments,
        start_seg_idx: s.start_seg_idx,
        end_seg_idx: s.end_seg_idx,
        start_mpc: s.start_mpc,
        final_mpc: s.final_mpc,
        next_mpc: s.next_mpc,
        is_finalized: s.is_finalized,
        start_regs_digest: s.start_regs_digest,
        end_regs_digest: s.end_regs_digest,
        cm_root: s.cm_root,
        global_ch_digest: s.global_ch_digest,
        read_prod: s.read_prod,
        write_prod: s.write_prod,
        pub_io_digest: s.pub_io_digest,
    }
}

#[test]
fn p1_continuation_guest_parity_and_tamper_nonzk() {
    use magnetar_fast::continuation::{
        derive_mem_cont_challenges_tree, fold_continuation_cm_tree, leaf_continuation_cm,
        prove_segmented_with_hints_tree, verify_segmented_tree,
    };
    use magnetar_fast::guest_wire::{
        encode_continuation_statement, encode_finalize_cont_bytes, encode_merge_cont_bytes,
        encode_wrap_cont_seg_bytes,
    };
    use magnetar_fast::magnetar::{committed_rom_digest, rom_digest};
    use magnetar_fast::rv64i::execute_to_halt_auto_pad;
    use magnetar_fast::tree_recursion::prove_committed_magnetar_with_rom_commitment;
    use magnetar_verifier_guest::mem_cont::{
        decode_continuation_statement, execute_cont_recursion_nonzk_from_reader,
    };
    use magnetar_verifier_guest::proof_types::WireReader;

    let (app_rom, app_init_ram, hint_words) = build_multi_segment_cont_app();
    let mut hints = HintTape::new(hint_words);
    let (seg_proof, _) =
        prove_segmented_with_hints_tree(&app_rom, &app_init_ram, &mut hints, 5, 16)
            .expect("prove_segmented_with_hints_tree");
    assert!(
        seg_proof.segments.len() >= 3,
        "expected >= 3 segments to exercise odd-tail tree merge, got {}",
        seg_proof.segments.len()
    );
    verify_segmented_tree(&app_rom, &app_init_ram, &seg_proof).expect("host verify_segmented_tree");

    let (lift_rom, lift_crom, lift_ram) = build_mock_verifier_rom(0);
    let (join_rom, join_crom, join_ram) = build_mock_verifier_rom(2);
    let lift_rom_d = committed_rom_digest(&lift_crom.header);
    let lift_ram_d = lift_ram.digest(lift_rom.ram_addr_bits);
    let join_rom_d = committed_rom_digest(&join_crom.header);
    let join_ram_d = join_ram.digest(join_rom.ram_addr_bits);
    let app_rom_d = rom_digest(&app_rom);
    let app_ram_d = app_init_ram.digest(app_rom.ram_addr_bits);
    let s_count = seg_proof.segments.len() as u64;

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
        s_count,
        &cm_root,
        &seg_proof.mem_scrub.commitment.root,
    );

    let prove_mock = |is_leaf: bool, digest: &[u8; 32]| {
        let (r, cr, ir) = if is_leaf {
            (&lift_rom, &lift_crom, &lift_ram)
        } else {
            (&join_rom, &join_crom, &join_ram)
        };
        let mut h = HintTape::new(digest_to_words(digest));
        let exec = execute_to_halt_auto_pad(r, ir, &mut h, 256).unwrap();
        prove_committed_magnetar_with_rom_commitment(r, Some(cr), exec, None)
            .unwrap()
            .0
    };

    // 1. Tag 0: WrapContSeg on every segment
    let mut layer = Vec::new();
    for seg in &seg_proof.segments {
        let bytes = encode_wrap_cont_seg_bytes(
            &lift_rom_d,
            &lift_ram_d,
            &join_rom_d,
            &join_ram_d,
            &app_rom,
            &app_ram_d,
            seg_proof.window_log_cycles as u64,
            s_count,
            &global_ch,
            seg,
        );
        let mut r = WireReader::new(&bytes);
        let g_stmt = execute_cont_recursion_nonzk_from_reader(&mut r)
            .expect("guest tag 0 WrapContSeg failed");
        let h_stmt = guest_to_host_cont_stmt(&g_stmt);
        assert_eq!(g_stmt.digest(), h_stmt.digest());
        assert_eq!(
            decode_continuation_statement(&encode_continuation_statement(&h_stmt)).unwrap(),
            g_stmt
        );
        let mock_proof = prove_mock(true, &h_stmt.digest());
        layer.push((h_stmt, mock_proof));
    }

    // Tamper tag 0: m_init_eval and global_ch
    {
        let mut bad_seg = seg_proof.segments[0].clone();
        bad_seg.mem_cont.m_init_eval += Gf128::ONE;
        let bytes = encode_wrap_cont_seg_bytes(
            &lift_rom_d,
            &lift_ram_d,
            &join_rom_d,
            &join_ram_d,
            &app_rom,
            &app_ram_d,
            seg_proof.window_log_cycles as u64,
            s_count,
            &global_ch,
            &bad_seg,
        );
        assert!(execute_cont_recursion_nonzk_from_reader(&mut WireReader::new(&bytes)).is_err());

        let mut bad_ch = global_ch;
        bad_ch.gamma += Gf128::ONE;
        let bytes2 = encode_wrap_cont_seg_bytes(
            &lift_rom_d,
            &lift_ram_d,
            &join_rom_d,
            &join_ram_d,
            &app_rom,
            &app_ram_d,
            seg_proof.window_log_cycles as u64,
            s_count,
            &bad_ch,
            &seg_proof.segments[0],
        );
        assert!(execute_cont_recursion_nonzk_from_reader(&mut WireReader::new(&bytes2)).is_err());
    }

    // Tamper tag 1: mismatched boundary `next_mpc` between adjacent segments
    {
        let mut bad_left = layer[0].0;
        bad_left.next_mpc ^= 1;
        let bad_left_proof = prove_mock(true, &bad_left.digest());
        let bytes = encode_merge_cont_bytes(
            &join_crom.header,
            &join_ram,
            Some((&lift_crom.header, &lift_ram)),
            &bad_left,
            &bad_left_proof,
            &layer[1].0,
            &layer[1].1,
        );
        assert!(execute_cont_recursion_nonzk_from_reader(&mut WireReader::new(&bytes)).is_err());
    }

    // 2. Tag 1: Balanced binary-tree MergeCont folding (exercises both leaf+leaf and join+leaf!)
    while layer.len() > 1 {
        let mut next = Vec::new();
        let mut it = layer.into_iter();
        while let Some(left) = it.next() {
            if let Some(right) = it.next() {
                let needs_leaf = (left.0.end_seg_idx - left.0.start_seg_idx == 1)
                    || (right.0.end_seg_idx - right.0.start_seg_idx == 1);
                let opt_leaf = if needs_leaf {
                    Some((&lift_crom.header, &lift_ram))
                } else {
                    None
                };
                let bytes = encode_merge_cont_bytes(
                    &join_crom.header,
                    &join_ram,
                    opt_leaf,
                    &left.0,
                    &left.1,
                    &right.0,
                    &right.1,
                );
                let g_stmt = execute_cont_recursion_nonzk_from_reader(&mut WireReader::new(&bytes))
                    .expect("guest tag 1 MergeCont failed");
                let h_stmt = guest_to_host_cont_stmt(&g_stmt);
                assert_eq!(g_stmt.digest(), h_stmt.digest());
                let mock_proof = prove_mock(false, &h_stmt.digest());
                next.push((h_stmt, mock_proof));
            } else {
                next.push(left);
            }
        }
        layer = next;
    }

    let (acc_stmt, acc_proof) = layer.into_iter().next().unwrap();
    assert_eq!(acc_stmt.cm_root, cm_root);
    assert_eq!(acc_stmt.pub_io_digest, seg_proof.public_io_digest);

    // 3. Tag 2: FinalizeCont with real MemScrubProof
    let fin_bytes = encode_finalize_cont_bytes(
        &join_crom.header,
        &join_ram,
        None,
        &acc_stmt,
        &acc_proof,
        &app_init_ram,
        app_rom.ram_addr_bits,
        &seg_proof.mem_scrub,
    );
    let final_g_stmt = execute_cont_recursion_nonzk_from_reader(&mut WireReader::new(&fin_bytes))
        .expect("guest tag 2 FinalizeCont failed");
    assert_eq!(final_g_stmt.is_finalized, 1);
    assert_eq!(final_g_stmt.start_seg_idx, 0);
    assert_eq!(final_g_stmt.end_seg_idx, s_count);
    assert_eq!(final_g_stmt.pub_io_digest, seg_proof.public_io_digest);

    // Tamper tag 2: corrupted MemScrub & corrupted read_prod
    let mut bad_scrub = seg_proof.mem_scrub.clone();
    bad_scrub.init_ram_eval += Gf128::ONE;
    let bad_fin1 = encode_finalize_cont_bytes(
        &join_crom.header,
        &join_ram,
        None,
        &acc_stmt,
        &acc_proof,
        &app_init_ram,
        app_rom.ram_addr_bits,
        &bad_scrub,
    );
    assert!(execute_cont_recursion_nonzk_from_reader(&mut WireReader::new(&bad_fin1)).is_err());

    let mut bad_acc = acc_stmt;
    bad_acc.read_prod[0] ^= 1;
    let bad_acc_proof = prove_mock(false, &bad_acc.digest());
    let bad_fin2 = encode_finalize_cont_bytes(
        &join_crom.header,
        &join_ram,
        None,
        &bad_acc,
        &bad_acc_proof,
        &app_init_ram,
        app_rom.ram_addr_bits,
        &seg_proof.mem_scrub,
    );
    assert!(execute_cont_recursion_nonzk_from_reader(&mut WireReader::new(&bad_fin2)).is_err());
}

#[test]
fn p1_continuation_guest_parity_and_tamper_zk() {
    use magnetar_fast::continuation::{
        derive_mem_cont_challenges_tree, fold_continuation_cm_tree, leaf_continuation_cm,
        prove_segmented_with_hints_zk_tree, verify_segmented_zk_tree,
    };
    use magnetar_fast::guest_wire::{
        encode_finalize_cont_zk_bytes, encode_merge_cont_zk_bytes, encode_wrap_cont_seg_zk_bytes,
    };
    use magnetar_fast::magnetar::{committed_rom_digest, rom_digest};
    use magnetar_fast::rv64i::execute_to_halt_auto_pad;
    use magnetar_fast::tree_recursion::prove_committed_magnetar_zk_with_rom_commitment;
    use magnetar_verifier_guest::mem_cont::execute_cont_recursion_zk_from_reader;
    use magnetar_verifier_guest::proof_types::WireReader;

    let (app_rom, app_init_ram, hint_words) = build_multi_segment_cont_app();
    let mut hints = HintTape::new(hint_words);
    let mut rng = HostZkRng::from_seed([0x99u8; 32]);
    let (seg_proof, _) =
        prove_segmented_with_hints_zk_tree(&app_rom, &app_init_ram, &mut hints, 5, 16, &mut rng)
            .expect("prove_segmented_with_hints_zk_tree");
    assert!(seg_proof.segments.len() >= 3);
    verify_segmented_zk_tree(&app_rom, &app_init_ram, &seg_proof)
        .expect("host verify_segmented_zk_tree");

    let (lift_rom, lift_crom, lift_ram) = build_mock_verifier_rom(1);
    let (join_rom, join_crom, join_ram) = build_mock_verifier_rom(3);
    let lift_rom_d = committed_rom_digest(&lift_crom.header);
    let lift_ram_d = lift_ram.digest(lift_rom.ram_addr_bits);
    let join_rom_d = committed_rom_digest(&join_crom.header);
    let join_ram_d = join_ram.digest(join_rom.ram_addr_bits);
    let app_rom_d = rom_digest(&app_rom);
    let app_ram_d = app_init_ram.digest(app_rom.ram_addr_bits);
    let s_count = seg_proof.segments.len() as u64;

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
        s_count,
        &cm_root,
        &seg_proof.mem_scrub.commitment.root,
    );

    let mut prove_mock_zk = |is_leaf: bool, digest: &[u8; 32]| {
        let (r, cr, ir) = if is_leaf {
            (&lift_rom, &lift_crom, &lift_ram)
        } else {
            (&join_rom, &join_crom, &join_ram)
        };
        let mut h = HintTape::new(digest_to_words(digest));
        let exec = execute_to_halt_auto_pad(r, ir, &mut h, 256).unwrap();
        prove_committed_magnetar_zk_with_rom_commitment(r, Some(cr), exec, None, &mut rng)
            .unwrap()
            .0
    };

    // 1. Tag 3: WrapContSegZk on every segment
    let mut layer = Vec::new();
    for seg in &seg_proof.segments {
        let bytes = encode_wrap_cont_seg_zk_bytes(
            &lift_rom_d,
            &lift_ram_d,
            &join_rom_d,
            &join_ram_d,
            &app_rom,
            &app_ram_d,
            seg_proof.window_log_cycles as u64,
            s_count,
            &global_ch,
            seg,
        );
        let g_stmt = execute_cont_recursion_zk_from_reader(&mut WireReader::new(&bytes))
            .expect("guest tag 3 WrapContSegZk failed");
        let h_stmt = guest_to_host_cont_stmt(&g_stmt);
        assert_eq!(g_stmt.digest(), h_stmt.digest());
        let mock_proof = prove_mock_zk(true, &h_stmt.digest());
        layer.push((h_stmt, mock_proof));
    }

    // Tamper tag 3: salted boundary commitment and m_init_eval
    {
        let mut bad_seg = seg_proof.segments[0].clone();
        bad_seg.boundary_commitment.digest[0] ^= 1;
        let bytes = encode_wrap_cont_seg_zk_bytes(
            &lift_rom_d,
            &lift_ram_d,
            &join_rom_d,
            &join_ram_d,
            &app_rom,
            &app_ram_d,
            seg_proof.window_log_cycles as u64,
            s_count,
            &global_ch,
            &bad_seg,
        );
        assert!(execute_cont_recursion_zk_from_reader(&mut WireReader::new(&bytes)).is_err());

        let mut bad_m0 = seg_proof.segments[0].clone();
        bad_m0.mem_cont.m_init_eval += Gf128::ONE;
        let bytes2 = encode_wrap_cont_seg_zk_bytes(
            &lift_rom_d,
            &lift_ram_d,
            &join_rom_d,
            &join_ram_d,
            &app_rom,
            &app_ram_d,
            seg_proof.window_log_cycles as u64,
            s_count,
            &global_ch,
            &bad_m0,
        );
        assert!(execute_cont_recursion_zk_from_reader(&mut WireReader::new(&bytes2)).is_err());
    }

    // 2. Tag 4: MergeContZk tree folding
    while layer.len() > 1 {
        let mut next = Vec::new();
        let mut it = layer.into_iter();
        while let Some(left) = it.next() {
            if let Some(right) = it.next() {
                let needs_leaf = (left.0.end_seg_idx - left.0.start_seg_idx == 1)
                    || (right.0.end_seg_idx - right.0.start_seg_idx == 1);
                let opt_leaf = if needs_leaf {
                    Some((&lift_crom.header, &lift_ram))
                } else {
                    None
                };
                let bytes = encode_merge_cont_zk_bytes(
                    &join_crom.header,
                    &join_ram,
                    opt_leaf,
                    &left.0,
                    &left.1,
                    &right.0,
                    &right.1,
                );
                let g_stmt = execute_cont_recursion_zk_from_reader(&mut WireReader::new(&bytes))
                    .expect("guest tag 4 MergeContZk failed");
                let h_stmt = guest_to_host_cont_stmt(&g_stmt);
                assert_eq!(g_stmt.digest(), h_stmt.digest());
                let mock_proof = prove_mock_zk(false, &h_stmt.digest());
                next.push((h_stmt, mock_proof));
            } else {
                next.push(left);
            }
        }
        layer = next;
    }

    let (acc_stmt, acc_proof) = layer.into_iter().next().unwrap();
    assert_eq!(acc_stmt.cm_root, cm_root);
    assert_eq!(acc_stmt.pub_io_digest, seg_proof.public_io_digest);

    // 3. Tag 5: FinalizeContZk with real MemScrubZkProof
    let fin_bytes = encode_finalize_cont_zk_bytes(
        &join_crom.header,
        &join_ram,
        None,
        &acc_stmt,
        &acc_proof,
        &app_init_ram,
        app_rom.ram_addr_bits,
        &seg_proof.mem_scrub,
    );
    let final_g_stmt = execute_cont_recursion_zk_from_reader(&mut WireReader::new(&fin_bytes))
        .expect("guest tag 5 FinalizeContZk failed");
    assert_eq!(final_g_stmt.is_finalized, 1);
    assert_eq!(final_g_stmt.start_seg_idx, 0);
    assert_eq!(final_g_stmt.end_seg_idx, s_count);
    assert_eq!(final_g_stmt.pub_io_digest, seg_proof.public_io_digest);

    // Tamper tag 5: corrupted MemScrubZkProof
    let mut bad_scrub = seg_proof.mem_scrub.clone();
    bad_scrub.init_ram_eval += Gf128::ONE;
    let bad_fin = encode_finalize_cont_zk_bytes(
        &join_crom.header,
        &join_ram,
        None,
        &acc_stmt,
        &acc_proof,
        &app_init_ram,
        app_rom.ram_addr_bits,
        &bad_scrub,
    );
    assert!(execute_cont_recursion_zk_from_reader(&mut WireReader::new(&bad_fin)).is_err());
}

#[test]
fn large_rom_over_128kib_jalr_committed_rom_and_guest_parity() {
    let rom_base = 0x1000u64;
    let ram_base = 0x1000_0000u64;
    // 70,000 RV64I instructions = 280 KiB (> 128 KiB old limit, rom_addr_bits = 17 > 16 old limit)
    let target_idx: usize = 69_632; // byte offset 0x44000 = 278,528 > 128 KiB
    let mut prog = vec![enc(Op::Addi, 0, 0, 0, 0, 0); target_idx + 4];
    // 0: auipc x5, 0             (x5 = rom_base)
    // 1: lui   x6, 0x44000       (x6 = 278,528)
    // 2: add   x5, x5, x6        (x5 = rom_base + 0x44000)
    // 3: jalr  x1, x5, 0         (jump > 278 KiB; x1 = rom_base + 16)
    // 4: addi  x17, x0, SYS_EXIT
    // 5: ecall
    prog[0] = enc(Op::Auipc, 5, 0, 0, 0, 0);
    prog[1] = enc(Op::Lui, 6, 0, 0, 0x44000, 0);
    prog[2] = enc(Op::Add, 5, 5, 6, 0, 0);
    prog[3] = enc(Op::Jalr, 1, 5, 0, 0, 0);
    prog[4] = enc(Op::Addi, 17, 0, 0, SYS_EXIT as i64, 0);
    prog[5] = enc(Op::Ecall, 0, 0, 0, 0, 0);
    // target_idx:
    // +0: addi x10, x0, 42
    // +1: jalr x0, x1, 0         (return to rom_base + 16)
    prog[target_idx] = enc(Op::Addi, 10, 0, 0, 42, 0);
    prog[target_idx + 1] = enc(Op::Jalr, 0, 1, 0, 0, 0);

    let cfg = MachineConfig {
        entry: rom_base,
        rom_base,
        ram_base,
        ram_size: 1 << 19,
        stack_top: ram_base + (1 << 19),
        max_cycles: 64,
    };
    let rom = preprocess_rv64i(&ProgramImage::new(rom_base, prog), &cfg, 16).unwrap();
    assert!(
        rom.rom_addr_bits >= 17 && rom.entries.len() > 65_536,
        "expected ROM > 2^16 uops (> 128 KiB), got rom_addr_bits={} entries={}",
        rom.rom_addr_bits,
        rom.entries.len()
    );
    let init = SparseInitialRam::new();
    let crom = CommittedRom::from_rom(&rom).unwrap();

    // 1. Non-ZK CommittedRom host + guest verifier parity
    let trace = execute_compact_sparse(&rom, &init, 32).unwrap();
    assert_eq!(trace.final_regs[10], 42);
    let (proof, _) = prove_magnetar_with_rom(&rom, &crom, trace, None).unwrap();
    verify_magnetar_committed_rom(&crom.header, &init, &proof, None)
        .expect("host CommittedRom verify on >128KiB ROM must pass");

    let g_hdr = decode_committed_rom_header(&encode_committed_rom_header(&crom.header)).unwrap();
    let g_ram = decode_sparse_initial_ram(&encode_sparse_initial_ram(&init)).unwrap();
    let g_proof = decode_magnetar_proof(&encode_magnetar_proof(&proof)).unwrap();
    verify_magnetar_guest_committed_rom(&g_hdr, &g_ram, &g_proof)
        .expect("guest CommittedRom verify on >128KiB ROM must pass");

    // Tamper bc_meta_hi_eval
    let mut bad = proof.clone();
    bad.virtual_spartan.bc_meta_hi_eval += Gf128::ONE;
    assert!(verify_magnetar_committed_rom(&crom.header, &init, &bad, None).is_err());
    let g_bad = decode_magnetar_proof(&encode_magnetar_proof(&bad)).unwrap();
    assert!(verify_magnetar_guest_committed_rom(&g_hdr, &g_ram, &g_bad).is_err());

    // 2. 120-bit ZK CommittedRom host + guest verifier parity
    let trace_zk = execute_compact_sparse(&rom, &init, 32).unwrap();
    let mut rng = HostZkRng::from_seed([0x99u8; 32]);
    let (zk_proof, _) = prove_magnetar_zk_with_rom(&rom, &crom, trace_zk, None, &mut rng).unwrap();
    verify_magnetar_zk_committed_rom(&crom.header, &init, &zk_proof, None)
        .expect("host ZK CommittedRom verify on >128KiB ROM must pass");

    let g_zk_proof = to_guest_magnetar_zk(&zk_proof);
    verify_magnetar_zk_guest_committed_rom(&g_hdr, &g_ram, &g_zk_proof)
        .expect("guest ZK CommittedRom verify on >128KiB ROM must pass");

    let mut bad_zk = zk_proof.clone();
    bad_zk.virtual_spartan.bc_meta_hi_eval += Gf128::ONE;
    assert!(verify_magnetar_zk_committed_rom(&crom.header, &init, &bad_zk, None).is_err());
    assert!(verify_magnetar_zk_guest_committed_rom(&g_hdr, &g_ram, &to_guest_magnetar_zk(&bad_zk)).is_err());
}

#[test]
fn keccak_loop_auto_align_continuation_nonzk_zk_and_guest_parity() {
    use magnetar_fast::continuation::{
        derive_mem_cont_challenges_tree, fold_continuation_cm_tree, leaf_continuation_cm,
        prove_segmented_with_hints_tree, prove_segmented_with_hints_zk_tree, verify_segmented_tree,
        verify_segmented_zk_tree,
    };
    use magnetar_fast::guest_wire::{encode_wrap_cont_seg_bytes, encode_wrap_cont_seg_zk_bytes};
    use magnetar_fast::magnetar::rom_digest;
    use magnetar_verifier_guest::mem_cont::{
        execute_cont_recursion_nonzk_from_reader, execute_cont_recursion_zk_from_reader,
    };
    use magnetar_verifier_guest::proof_types::WireReader;

    let rom_base = 0x1000u64;
    let ram_base = 0x1000_0000u64;
    let ram_addr_bits = 12;
    // Back-to-back loop of 4 SYS_KECCAK_PERMUTE calls (~50 uops each) in a 128-cycle window (log=7).
    // Without Milestone 1 auto-alignment, stub #3 crosses cycle 128 and would fail.
    let prog = vec![
        enc(Op::Lui, 10, 0, 0, ram_base as i64, 0),
        enc(Op::Addi, 8, 0, 0, 4, 0),
        // loop (pc +8):
        enc(Op::Addi, 17, 0, 0, SYS_KECCAK_PERMUTE as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
        enc(Op::Addi, 8, 8, 0, -1, 0),
        enc(Op::Bne, 0, 8, 0, -12, 0),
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
        max_cycles: 2048,
    };
    let rom = preprocess_rv64i(&ProgramImage::new(rom_base, prog), &cfg, ram_addr_bits).unwrap();
    let init_ram = SparseInitialRam::from_pairs([(0, 0x0123_4567_89ab_cdef), (1, 0xfedc_ba98_7654_3210)]);
    let app_rom_d = rom_digest(&rom);
    let app_ram_d = init_ram.digest(ram_addr_bits);

    // 1. Non-ZK auto-aligned Keccak continuation + guest WrapContSeg parity + tamper
    let mut ht = HintTape::new(vec![]);
    let (seg_proof, _) = prove_segmented_with_hints_tree(&rom, &init_ram, &mut ht, 7, 16).unwrap();
    assert!(seg_proof.segments.len() >= 2);
    assert!(
        seg_proof.segments.iter().any(|s| s.boundary.active_cycles < 128),
        "expected auto-aligned active_cycles < 128 on Keccak loop segments"
    );
    verify_segmented_tree(&rom, &init_ram, &seg_proof).expect("host Keccak auto-align verify");

    let leaf_cms: Vec<[u8; 32]> = seg_proof
        .segments
        .iter()
        .enumerate()
        .map(|(s, seg)| leaf_continuation_cm(s as u64, &seg.boundary.digest(), &seg.proof.commitment.root))
        .collect();
    let cm_root = fold_continuation_cm_tree(&leaf_cms);
    let global_ch = derive_mem_cont_challenges_tree(
        &app_rom_d,
        &app_ram_d,
        seg_proof.segments.len() as u64,
        &cm_root,
        &seg_proof.mem_scrub.commitment.root,
    );
    let dummy = [0x11u8; 32];
    for seg in &seg_proof.segments {
        let bytes = encode_wrap_cont_seg_bytes(
            &dummy,
            &dummy,
            &dummy,
            &dummy,
            &rom,
            &app_ram_d,
            7,
            seg_proof.segments.len() as u64,
            &global_ch,
            seg,
        );
        execute_cont_recursion_nonzk_from_reader(&mut WireReader::new(&bytes))
            .expect("guest WrapContSeg on auto-aligned Keccak segment must pass");
    }
    // Tamper active_cycles on segment 0 -> both host and guest MUST reject
    let mut bad_seg = seg_proof.segments[0].clone();
    bad_seg.boundary.active_cycles = 128;
    let bad_bytes = encode_wrap_cont_seg_bytes(
        &dummy,
        &dummy,
        &dummy,
        &dummy,
        &rom,
        &app_ram_d,
        7,
        seg_proof.segments.len() as u64,
        &global_ch,
        &bad_seg,
    );
    assert!(execute_cont_recursion_nonzk_from_reader(&mut WireReader::new(&bad_bytes)).is_err());

    // 2. 120-bit ZK auto-aligned Keccak continuation + guest WrapContSegZk parity
    let mut ht_zk = HintTape::new(vec![]);
    let mut rng = HostZkRng::from_seed([0x77u8; 32]);
    let (seg_zk, _) =
        prove_segmented_with_hints_zk_tree(&rom, &init_ram, &mut ht_zk, 7, 16, &mut rng).unwrap();
    assert!(seg_zk.segments.len() >= 2);
    assert!(seg_zk.segments.iter().any(|s| s.boundary.active_cycles < 128));
    verify_segmented_zk_tree(&rom, &init_ram, &seg_zk).expect("host ZK Keccak auto-align verify");

    let zk_cms: Vec<[u8; 32]> = seg_zk
        .segments
        .iter()
        .enumerate()
        .map(|(s, seg)| {
            leaf_continuation_cm(s as u64, &seg.boundary_commitment.digest, &seg.proof.commitment.root)
        })
        .collect();
    let zk_cm_root = fold_continuation_cm_tree(&zk_cms);
    let zk_ch = derive_mem_cont_challenges_tree(
        &app_rom_d,
        &app_ram_d,
        seg_zk.segments.len() as u64,
        &zk_cm_root,
        &seg_zk.mem_scrub.commitment.root,
    );
    for seg in &seg_zk.segments {
        let bytes = encode_wrap_cont_seg_zk_bytes(
            &dummy,
            &dummy,
            &dummy,
            &dummy,
            &rom,
            &app_ram_d,
            7,
            seg_zk.segments.len() as u64,
            &zk_ch,
            seg,
        );
        execute_cont_recursion_zk_from_reader(&mut WireReader::new(&bytes))
            .expect("guest WrapContSegZk on auto-aligned Keccak segment must pass");
    }
}

#[test]
fn milestone2_rv64imac_and_cont_lift_committed_rom_tags_6_7_parity_and_tamper() {
    use magnetar_fast::continuation::{
        derive_mem_cont_challenges_tree, fold_continuation_cm_tree, leaf_continuation_cm,
        prove_segmented_with_hints_tree_committed_rom,
        prove_segmented_with_hints_zk_tree_committed_rom, verify_segmented_tree_committed_rom,
        verify_segmented_zk_tree_committed_rom,
    };
    use magnetar_fast::guest_wire::{
        encode_wrap_cont_seg_committed_rom_bytes, encode_wrap_cont_seg_zk_committed_rom_bytes,
    };
    use magnetar_fast::magnetar::committed_rom_digest;
    use magnetar_verifier_guest::mem_cont::{
        execute_cont_recursion_nonzk_from_reader, execute_cont_recursion_zk_from_reader,
    };
    use magnetar_verifier_guest::proof_types::WireReader;

    let rom_base = 0x1000u64;
    let ram_base = 0x1000_0000u64;
    let ram_addr_bits = 12;
    let push32 = |h: &mut Vec<u16>, w: u32| {
        h.push(w as u16);
        h.push((w >> 16) as u16);
    };

    // Mixed RV64IMAC program: RVC compressed ops + LR.D/SC.D + AMOADD.D + loop across >= 2 segments + SYS_COMMIT + SYS_EXIT
    let mut halfs: Vec<u16> = Vec::new();
    push32(&mut halfs, enc(Op::Lui, 10, 0, 0, ram_base as i64, 0));
    halfs.push(0x4411); // c.li x8, 4 (loop counter)
    halfs.push(0x4495); // c.li x9, 5 (increment)
    // loop at byte +8 (half_idx = 4):
    push32(&mut halfs, enc(Op::AmoaddD, 11, 10, 9, 0, 0));
    halfs.push(0x147d); // c.addi x8, -1
    halfs.push(0xfc6d); // c.bnez x8, -6 -> back to +8 (half_idx 4 -> 4*2=8; current pc=+14 -> 14-6=8!)
    // LR.D + SC.D + SYS_COMMIT + SYS_EXIT
    push32(&mut halfs, enc(Op::LrD, 12, 10, 0, 0, 0));
    halfs.push(0x0629); // c.addi x12, 10
    push32(&mut halfs, enc(Op::ScD, 13, 10, 12, 0, 0));
    push32(&mut halfs, enc(Op::Addi, 17, 0, 0, SYS_COMMIT as i64, 0));
    push32(&mut halfs, enc(Op::Ecall, 0, 0, 0, 0, 0));
    push32(&mut halfs, enc(Op::Addi, 17, 0, 0, SYS_EXIT as i64, 0));
    push32(&mut halfs, enc(Op::Ecall, 0, 0, 0, 0, 0));

    let cfg = MachineConfig {
        entry: rom_base,
        rom_base,
        ram_base,
        ram_size: 1 << (ram_addr_bits + 3),
        stack_top: ram_base + (1 << (ram_addr_bits + 3)),
        max_cycles: 512,
    };
    let rom = preprocess_rv64i(&ProgramImage::from_halfwords(rom_base, halfs), &cfg, ram_addr_bits)
        .expect("RV64IMAC preprocess must succeed");
    let crom = CommittedRom::from_rom(&rom).unwrap();
    let init_ram = SparseInitialRam::from_pairs([(0, 100)]);
    let app_rom_d = committed_rom_digest(&crom.header);
    let app_ram_d = init_ram.digest(ram_addr_bits);
    let dummy = [0x22u8; 32];

    // 1. Non-ZK CommittedRom continuation + Guest Tag 6 WrapContSegCommittedRom parity + tamper
    let mut ht = HintTape::new(vec![]);
    let (seg_proof, _) = prove_segmented_with_hints_tree_committed_rom(
        &rom,
        &crom,
        &init_ram,
        &mut ht,
        5, // 32 cycles/segment -> spans multiple segments!
        16,
    )
    .unwrap();
    assert!(seg_proof.segments.len() >= 2);
    assert_eq!(seg_proof.final_regs[12], 130); // 100 + 4*5 + 10
    assert_eq!(seg_proof.final_regs[13], 0); // SC.D succeeded!
    verify_segmented_tree_committed_rom(&crom.header, &init_ram, &seg_proof)
        .expect("host CommittedRom continuation verify must pass");

    // Tamper next_arch_first_u32 on segment 0 -> host MUST reject!
    let mut bad_host = seg_proof.clone();
    bad_host.segments[0].boundary.next_arch_first_u32 ^= 1;
    assert!(verify_segmented_tree_committed_rom(&crom.header, &init_ram, &bad_host).is_err());

    let leaf_cms: Vec<[u8; 32]> = seg_proof
        .segments
        .iter()
        .enumerate()
        .map(|(s, seg)| leaf_continuation_cm(s as u64, &seg.boundary.digest(), &seg.proof.commitment.root))
        .collect();
    let cm_root = fold_continuation_cm_tree(&leaf_cms);
    let global_ch = derive_mem_cont_challenges_tree(
        &app_rom_d,
        &app_ram_d,
        seg_proof.segments.len() as u64,
        &cm_root,
        &seg_proof.mem_scrub.commitment.root,
    );
    for seg in &seg_proof.segments {
        let bytes = encode_wrap_cont_seg_committed_rom_bytes(
            &dummy,
            &dummy,
            &dummy,
            &dummy,
            &crom.header,
            &app_ram_d,
            5,
            seg_proof.segments.len() as u64,
            &global_ch,
            seg,
        );
        let stmt = execute_cont_recursion_nonzk_from_reader(&mut WireReader::new(&bytes))
            .expect("guest Tag 6 WrapContSegCommittedRom must pass");
        assert_eq!(stmt.app_rom_digest, app_rom_d);
    }
    // Tamper next_arch_first_u32 on guest Tag 6 -> MUST reject!
    let bad_bytes = encode_wrap_cont_seg_committed_rom_bytes(
        &dummy,
        &dummy,
        &dummy,
        &dummy,
        &crom.header,
        &app_ram_d,
        5,
        seg_proof.segments.len() as u64,
        &global_ch,
        &bad_host.segments[0],
    );
    assert!(execute_cont_recursion_nonzk_from_reader(&mut WireReader::new(&bad_bytes)).is_err());

    // 2. 120-bit ZK CommittedRom continuation + Guest Tag 7 WrapContSegZkCommittedRom parity + tamper
    let mut ht_zk = HintTape::new(vec![]);
    let mut rng = HostZkRng::from_seed([0x88u8; 32]);
    let (seg_zk, _) = prove_segmented_with_hints_zk_tree_committed_rom(
        &rom,
        &crom,
        &init_ram,
        &mut ht_zk,
        5,
        16,
        &mut rng,
    )
    .unwrap();
    assert!(seg_zk.segments.len() >= 2);
    assert_eq!(seg_zk.final_regs[12], 130);
    assert_eq!(seg_zk.final_regs[13], 0);
    verify_segmented_zk_tree_committed_rom(&crom.header, &init_ram, &seg_zk)
        .expect("host ZK CommittedRom continuation verify must pass");

    let zk_cms: Vec<[u8; 32]> = seg_zk
        .segments
        .iter()
        .enumerate()
        .map(|(s, seg)| {
            leaf_continuation_cm(s as u64, &seg.boundary_commitment.digest, &seg.proof.commitment.root)
        })
        .collect();
    let zk_cm_root = fold_continuation_cm_tree(&zk_cms);
    let zk_ch = derive_mem_cont_challenges_tree(
        &app_rom_d,
        &app_ram_d,
        seg_zk.segments.len() as u64,
        &zk_cm_root,
        &seg_zk.mem_scrub.commitment.root,
    );
    for seg in &seg_zk.segments {
        let bytes = encode_wrap_cont_seg_zk_committed_rom_bytes(
            &dummy,
            &dummy,
            &dummy,
            &dummy,
            &crom.header,
            &app_ram_d,
            5,
            seg_zk.segments.len() as u64,
            &zk_ch,
            seg,
        );
        let stmt = execute_cont_recursion_zk_from_reader(&mut WireReader::new(&bytes))
            .expect("guest Tag 7 WrapContSegZkCommittedRom must pass");
        assert_eq!(stmt.app_rom_digest, app_rom_d);
    }
    let mut bad_zk_seg = seg_zk.segments[0].clone();
    bad_zk_seg.boundary.next_arch_first_u32 ^= 1;
    let bad_zk_bytes = encode_wrap_cont_seg_zk_committed_rom_bytes(
        &dummy,
        &dummy,
        &dummy,
        &dummy,
        &crom.header,
        &app_ram_d,
        5,
        seg_zk.segments.len() as u64,
        &zk_ch,
        &bad_zk_seg,
    );
    assert!(execute_cont_recursion_zk_from_reader(&mut WireReader::new(&bad_zk_bytes)).is_err());
}

#[test]
fn blake3_and_uint256_nonzk_and_zk_parity_and_tamper() {
    use magnetar_fast::precompile::blake3::{Blake3Event, BLAKE3_IV};

    let rom_base = 0x1000u64;
    let ram_base = 0x1000_0000u64;

    // 1. Official BLAKE3("abc") input state + message block at RAM offsets 0 and 64
    let mut b3_state = [0u32; 16];
    b3_state[0..8].copy_from_slice(&BLAKE3_IV);
    b3_state[8..12].copy_from_slice(&BLAKE3_IV[0..4]);
    b3_state[12] = 0; // counter_lo
    b3_state[13] = 0; // counter_hi
    b3_state[14] = 3; // block_len = 3 ("abc")
    b3_state[15] = 1 | 2 | 8; // CHUNK_START | CHUNK_END | ROOT
    let mut b3_block = [0u32; 16];
    b3_block[0] = u32::from_le_bytes([b'a', b'b', b'c', 0]);
    let expected_b3 = Blake3Event::compress_words(&b3_state, &b3_block);
    let mut expected_b3_bytes = [0u8; 32];
    for i in 0..8 {
        expected_b3_bytes[i * 4..(i + 1) * 4].copy_from_slice(&expected_b3[i].to_le_bytes());
    }
    assert_eq!(
        expected_b3_bytes,
        [
            0x64, 0x37, 0xb3, 0xac, 0x38, 0x46, 0x51, 0x33, 0xff, 0xb6, 0x3b, 0x75, 0x27, 0x3a,
            0x8d, 0xb5, 0x48, 0xc5, 0x58, 0x46, 0x5d, 0x79, 0xdb, 0x03, 0xfd, 0x35, 0x9c, 0x6c,
            0xd5, 0xbd, 0x9d, 0x85,
        ]
    );

    // 2. secp256k1 prime p = 2^256 - 2^32 - 977: (p - 2) * (p - 3) mod p == 6
    let secp_p: [u64; 4] = [
        0xFFFF_FFFE_FFFF_FC2F,
        0xFFFF_FFFF_FFFF_FFFF,
        0xFFFF_FFFF_FFFF_FFFF,
        0xFFFF_FFFF_FFFF_FFFF,
    ];
    let u256_a = [secp_p[0] - 2, secp_p[1], secp_p[2], secp_p[3]];
    let u256_b = [secp_p[0] - 3, secp_p[1], secp_p[2], secp_p[3]];

    let mut init_pairs: Vec<(u32, u64)> = Vec::new();
    for i in 0..8u32 {
        let w = (b3_state[2 * i as usize] as u64) | ((b3_state[2 * i as usize + 1] as u64) << 32);
        init_pairs.push((i, w)); // byte offset 0..64
        let bw = (b3_block[2 * i as usize] as u64) | ((b3_block[2 * i as usize + 1] as u64) << 32);
        init_pairs.push((8 + i, bw)); // byte offset 64..128
    }
    for i in 0..4u32 {
        init_pairs.push((16 + i, u256_a[i as usize])); // byte offset 128..160
        init_pairs.push((20 + i, u256_b[i as usize])); // byte offset 160..192
        init_pairs.push((24 + i, secp_p[i as usize])); // byte offset 192..224
    }
    let init = SparseInitialRam::from_pairs(init_pairs);

    // Program calls SYS_BLAKE3_COMPRESS(ram+0, ram+64), SYS_UINT256_MODMUL(ram+128, ram+160, ram+192),
    // loads results into x6/x7/x8, and exits.
    let prog = vec![
        enc(Op::Lui, 5, 0, 0, 0x1000_0000, 0),
        // SYS_BLAKE3_COMPRESS(a0=ram+0, a1=ram+64)
        enc(Op::Add, 10, 5, 0, 0, 0),
        enc(Op::Addi, 11, 5, 0, 64, 0),
        enc(Op::Addi, 17, 0, 0, SYS_BLAKE3_COMPRESS as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
        // SYS_UINT256_MODMUL(a0=ram+128, a1=ram+160, a2=ram+192)
        enc(Op::Addi, 10, 5, 0, 128, 0),
        enc(Op::Addi, 11, 5, 0, 160, 0),
        enc(Op::Addi, 12, 5, 0, 192, 0),
        enc(Op::Addi, 17, 0, 0, SYS_UINT256_MODMUL as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
        // Check outputs in registers
        enc(Op::Ld, 6, 5, 0, 0, 0),   // BLAKE3 out word 0..1
        enc(Op::Ld, 7, 5, 0, 128, 0), // UINT256 out limb 0 (== 6)
        enc(Op::Ld, 8, 5, 0, 136, 0), // UINT256 out limb 1 (== 0)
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
    assert!(rom.precompile_cfg.blake3);
    assert!(rom.precompile_cfg.uint256);

    let trace = execute_compact_sparse(&rom, &init, 512).unwrap();
    assert_eq!(trace.blake3_events.len(), 1);
    assert_eq!(trace.uint256_events.len(), 1);
    assert_eq!(
        trace.final_regs[6],
        (expected_b3[0] as u64) | ((expected_b3[1] as u64) << 32)
    );
    assert_eq!(trace.final_regs[7], 6);
    assert_eq!(trace.final_regs[8], 0);

    let r1cs = build_dual_cpu_r1cs(rom_base, ram_base);

    // Non-ZK host + guest parity + tamper
    let (proof, _) = prove_magnetar(&rom, trace.clone(), Some(&r1cs)).unwrap();
    verify_magnetar(&rom, &init, &proof, Some(&r1cs)).unwrap();

    let g_rom = decode_preprocessed_rom(&encode_preprocessed_rom(&rom)).unwrap();
    let g_ram = decode_sparse_initial_ram(&encode_sparse_initial_ram(&init)).unwrap();
    let g_proof = decode_magnetar_proof(&encode_magnetar_proof(&proof)).unwrap();
    verify_magnetar_guest(&g_rom, &g_ram, &g_proof)
        .expect("guest Non-ZK verifier must accept BLAKE3 + UINT256 proof");

    let mut bad = proof.clone();
    bad.precompiles.as_mut().unwrap().blake3_proof.as_mut().unwrap().row_w_eval += Gf128::ONE;
    assert!(verify_magnetar_guest(&g_rom, &g_ram, &decode_magnetar_proof(&encode_magnetar_proof(&bad)).unwrap()).is_err());

    let mut bad = proof.clone();
    bad.precompiles.as_mut().unwrap().uint256_proof.as_mut().unwrap().row_w_eval += Gf128::ONE;
    assert!(verify_magnetar_guest(&g_rom, &g_ram, &decode_magnetar_proof(&encode_magnetar_proof(&bad)).unwrap()).is_err());

    // 120-bit ZK host + guest parity + tamper
    let mut rng = HostZkRng::from_seed([0x37u8; 32]);
    let (zk_proof, _) = prove_magnetar_zk(&rom, trace, Some(&r1cs), &mut rng).unwrap();
    verify_magnetar_zk(&rom, &init, &zk_proof, Some(&r1cs)).unwrap();

    let g_zk_proof = to_guest_magnetar_zk(&zk_proof);
    verify_magnetar_zk_guest(&g_rom, &g_ram, &g_zk_proof)
        .expect("guest ZK verifier must accept BLAKE3 + UINT256 proof");

    let mut bad_zk = zk_proof.clone();
    bad_zk.precompiles.as_mut().unwrap().blake3_proof.as_mut().unwrap().row_w_eval += Gf128::ONE;
    assert!(verify_magnetar_zk_guest(&g_rom, &g_ram, &to_guest_magnetar_zk(&bad_zk)).is_err());

    let mut bad_zk = zk_proof.clone();
    bad_zk.precompiles.as_mut().unwrap().uint256_proof.as_mut().unwrap().row_w_eval += Gf128::ONE;
    assert!(verify_magnetar_zk_guest(&g_rom, &g_ram, &to_guest_magnetar_zk(&bad_zk)).is_err());
}

#[test]
fn m31_mul8_nonzk_and_zk_guest_parity() {
    use magnetar_spec::syscall::SYS_M31_MUL8;
    const P: u64 = 0x7FFF_FFFF;

    let rom_base = 0x1000u64;
    let ram_base = 0x1000_0000u64;

    let mut init_pairs = Vec::new();
    // a[0..8] at ram_base + 0..32, b[0..8] at ram_base + 32..64, out[0..8] at ram_base + 64..96
    let a: [u32; 8] = [0, 1, 0x7FFF_FFFE, 0x7FFF_FFFF, 0x7FFF_FFFF, 123_456_789, 0x4000_0000, 42];
    let b: [u32; 8] = [0x7FFF_FFFE, 0x7FFF_FFFF, 0x7FFF_FFFE, 0x7FFF_FFFF, 1, 987_654_321, 0x4000_0000, 999];
    for k in 0..4usize {
        init_pairs.push((k as u32, (a[2 * k] as u64) | ((a[2 * k + 1] as u64) << 32)));
        init_pairs.push(((4 + k) as u32, (b[2 * k] as u64) | ((b[2 * k + 1] as u64) << 32)));
    }
    let init = SparseInitialRam::from_pairs(init_pairs);

    let prog = vec![
        enc(Op::Lui, 5, 0, 0, ram_base as i64, 0),
        // SYS_M31_MUL8(a0=out=ram+64, a1=a=ram+0, a2=b=ram+32)
        enc(Op::Addi, 10, 5, 0, 64, 0),
        enc(Op::Addi, 11, 5, 0, 0, 0),
        enc(Op::Addi, 12, 5, 0, 32, 0),
        enc(Op::Addi, 17, 0, 0, SYS_M31_MUL8 as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
        // Load out[0..4] words into x6..x9 to verify exact M31 values
        enc(Op::Ld, 6, 5, 0, 64, 0),
        enc(Op::Ld, 7, 5, 0, 72, 0),
        enc(Op::Ld, 8, 5, 0, 80, 0),
        enc(Op::Ld, 9, 5, 0, 88, 0),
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
    assert!(!rom.uses_muldiv(), "pure RV64I M31 guest must NOT activate muldiv");
    assert!(rom.precompile_cfg.m31_mul8);

    let trace = execute_compact_sparse(&rom, &init, 512).unwrap();
    assert_eq!(trace.m31_mul8_events.len(), 1);
    for k in 0..4usize {
        let e0 = ((a[2 * k] as u64) * (b[2 * k] as u64)) % P;
        let e1 = ((a[2 * k + 1] as u64) * (b[2 * k + 1] as u64)) % P;
        assert_eq!(trace.final_regs[6 + k], e0 | (e1 << 32));
    }

    let r1cs = build_dual_cpu_r1cs(rom_base, ram_base);

    // Non-ZK host + guest parity + tamper
    let (proof, _) = prove_magnetar(&rom, trace.clone(), Some(&r1cs)).unwrap();
    verify_magnetar(&rom, &init, &proof, Some(&r1cs)).unwrap();

    let g_rom = decode_preprocessed_rom(&encode_preprocessed_rom(&rom)).unwrap();
    let g_ram = decode_sparse_initial_ram(&encode_sparse_initial_ram(&init)).unwrap();
    let g_proof = decode_magnetar_proof(&encode_magnetar_proof(&proof)).unwrap();
    verify_magnetar_guest(&g_rom, &g_ram, &g_proof)
        .expect("guest Non-ZK verifier must accept SYS_M31_MUL8 proof");

    let mut bad = proof.clone();
    bad.precompiles.as_mut().unwrap().m31_mul8_proof.as_mut().unwrap().row_w_eval += Gf128::ONE;
    assert!(verify_magnetar_guest(&g_rom, &g_ram, &decode_magnetar_proof(&encode_magnetar_proof(&bad)).unwrap()).is_err());

    // 120-bit ZK host + guest parity + tamper
    let mut rng = HostZkRng::from_seed([0x31u8; 32]);
    let (zk_proof, _) = prove_magnetar_zk(&rom, trace, Some(&r1cs), &mut rng).unwrap();
    verify_magnetar_zk(&rom, &init, &zk_proof, Some(&r1cs)).unwrap();

    let g_zk_proof = to_guest_magnetar_zk(&zk_proof);
    verify_magnetar_zk_guest(&g_rom, &g_ram, &g_zk_proof)
        .expect("guest ZK verifier must accept SYS_M31_MUL8 proof");

    let mut bad_zk = zk_proof.clone();
    bad_zk.precompiles.as_mut().unwrap().m31_mul8_proof.as_mut().unwrap().row_w_eval += Gf128::ONE;
    assert!(verify_magnetar_zk_guest(&g_rom, &g_ram, &to_guest_magnetar_zk(&bad_zk)).is_err());
}

#[test]
fn gfb254_mul_nonzk_and_zk_guest_parity() {
    use magnetar_fast::precompile::gfb254::Gfb254MulEvent;
    use magnetar_spec::syscall::SYS_GFB254_MUL;

    let rom_base = 0x1000u64;
    let ram_base = 0x1000_0000u64;

    let a: [u64; 4] = [
        0xB641_2F20_326B_8675,
        0x657C_B9F7_9AE2_9894,
        0x3932_450F_F66D_D010,
        0x14C6_F62C_B2E3_915E,
    ];
    let b: [u64; 4] = [
        0x5FAD_CA04_023D_C896,
        0x7635_22AD_A043_00F1,
        0x206E_4C1E_9E07_345A,
        0x4F69_A66A_2381_CA6D,
    ];
    let expected = Gfb254MulEvent::eval(1, a, b).c;

    let mut init_pairs = Vec::new();
    for k in 0..4usize {
        init_pairs.push((k as u32, a[k]));
        init_pairs.push(((4 + k) as u32, b[k]));
    }
    let init = SparseInitialRam::from_pairs(init_pairs);

    let prog = vec![
        enc(Op::Lui, 5, 0, 0, ram_base as i64, 0),
        // SYS_GFB254_MUL(a0=a_in_out=ram+0, a1=b=ram+32)
        enc(Op::Addi, 10, 5, 0, 0, 0),
        enc(Op::Addi, 11, 5, 0, 32, 0),
        enc(Op::Addi, 17, 0, 0, SYS_GFB254_MUL as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
        // Load out[0..4] words into x6..x9
        enc(Op::Ld, 6, 5, 0, 0, 0),
        enc(Op::Ld, 7, 5, 0, 8, 0),
        enc(Op::Ld, 8, 5, 0, 16, 0),
        enc(Op::Ld, 9, 5, 0, 24, 0),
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
    assert!(!rom.uses_muldiv(), "pure RV64I GFB254 guest must NOT activate muldiv");
    assert!(rom.precompile_cfg.gfb254_mul);

    let trace = execute_compact_sparse(&rom, &init, 512).unwrap();
    assert_eq!(trace.gfb254_mul_events.len(), 1);
    for k in 0..4usize {
        assert_eq!(trace.final_regs[6 + k], expected[k]);
    }

    let r1cs = build_dual_cpu_r1cs(rom_base, ram_base);

    // Non-ZK host + guest parity + tamper
    let (proof, _) = prove_magnetar(&rom, trace.clone(), Some(&r1cs)).unwrap();
    verify_magnetar(&rom, &init, &proof, Some(&r1cs)).unwrap();

    let g_rom = decode_preprocessed_rom(&encode_preprocessed_rom(&rom)).unwrap();
    let g_ram = decode_sparse_initial_ram(&encode_sparse_initial_ram(&init)).unwrap();
    let g_proof = decode_magnetar_proof(&encode_magnetar_proof(&proof)).unwrap();
    verify_magnetar_guest(&g_rom, &g_ram, &g_proof)
        .expect("guest Non-ZK verifier must accept SYS_GFB254_MUL proof");

    let mut bad = proof.clone();
    bad.precompiles
        .as_mut()
        .unwrap()
        .gfb254_mul_proof
        .as_mut()
        .unwrap()
        .row_w_eval += Gf128::ONE;
    assert!(verify_magnetar_guest(
        &g_rom,
        &g_ram,
        &decode_magnetar_proof(&encode_magnetar_proof(&bad)).unwrap()
    )
    .is_err());

    // 120-bit ZK host + guest parity + tamper
    let mut rng = HostZkRng::from_seed([0x54u8; 32]);
    let (zk_proof, _) = prove_magnetar_zk(&rom, trace, Some(&r1cs), &mut rng).unwrap();
    verify_magnetar_zk(&rom, &init, &zk_proof, Some(&r1cs)).unwrap();

    let g_zk_proof = to_guest_magnetar_zk(&zk_proof);
    verify_magnetar_zk_guest(&g_rom, &g_ram, &g_zk_proof)
        .expect("guest ZK verifier must accept SYS_GFB254_MUL proof");

    let mut bad_zk = zk_proof.clone();
    bad_zk
        .precompiles
        .as_mut()
        .unwrap()
        .gfb254_mul_proof
        .as_mut()
        .unwrap()
        .row_w_eval += Gf128::ONE;
    assert!(verify_magnetar_zk_guest(&g_rom, &g_ram, &to_guest_magnetar_zk(&bad_zk)).is_err());
}

#[test]
fn phase_a_security_audit_regressions() {
    use magnetar_fast::continuation::{prove_segmented_with_hints, verify_segmented};
    use magnetar_fast::magnetar::CommittedRom;
    use magnetar_fast::rv64i::{execute_to_halt_auto_pad, HintTape};
    use magnetar_verifier_guest::mosaic::GuestMosaicLayout;

    // 1. RV64C 2-byte aligned `rom_base = 0x1002` + exact power-of-two pre-halt cycles (15, 16, 17, 32)
    //    + continuation window boundary halting at exact cycle `2^4 - 1 = 15`!
    for nop_count in [13usize, 14, 15, 16, 30, 31] {
        let rom_base = 0x1002u64;
        let ram_base = 0x1000_0000u64;
        let mut words = Vec::with_capacity(nop_count + 2);
        for _ in 0..nop_count {
            words.push(enc(Op::Addi, 0, 0, 0, 0, 0));
        }
        words.push(enc(Op::Addi, 17, 0, 0, SYS_EXIT as i64, 0));
        words.push(enc(Op::Ecall, 0, 0, 0, 0, 0));
        let cfg = MachineConfig {
            entry: rom_base,
            rom_base,
            ram_base,
            ram_size: 1 << 11,
            stack_top: ram_base + (1 << 11),
            max_cycles: 512,
        };
        let rom = preprocess_rv64i(&ProgramImage::new(rom_base, words), &cfg, 8).unwrap();
        let init = SparseInitialRam::new();
        let r1cs = build_dual_cpu_r1cs(rom_base, ram_base);

        // Single-shot auto-pad prove & host + guest verify
        let mut hints = HintTape::default();
        let seg = execute_to_halt_auto_pad(&rom, &init, &mut hints, 512).unwrap();
        assert!(seg.trace.num_cycles.is_power_of_two());
        let (proof, _) = prove_magnetar(&rom, seg.trace, Some(&r1cs)).unwrap();
        verify_magnetar(&rom, &init, &proof, Some(&r1cs)).unwrap();
        let g_rom = decode_preprocessed_rom(&encode_preprocessed_rom(&rom)).unwrap();
        let g_ram = decode_sparse_initial_ram(&encode_sparse_initial_ram(&init)).unwrap();
        let g_proof = decode_magnetar_proof(&encode_magnetar_proof(&proof)).unwrap();
        verify_magnetar_guest(&g_rom, &g_ram, &g_proof).unwrap();

        // Continuation window `2^4 = 16` cycles (hits `SYS_EXIT` landing on last cycle 15!)
        let mut hints_seg = HintTape::default();
        let (seg_proof, _) = prove_segmented_with_hints(&rom, &init, &mut hints_seg, 4, 16).unwrap();
        verify_segmented(&rom, &init, &seg_proof).unwrap();

        // 2. Host & guest `CommittedRomHeader::validate` parity on forged headers
        if nop_count == 15 {
            let crom = CommittedRom::from_rom(&rom).unwrap();
            let mut bad_halt = crom.header.clone();
            bad_halt.halt_mpc = bad_halt.trap_mpc;
            assert!(bad_halt.validate().is_err(), "host must reject halt_mpc == trap_mpc");

            let mut bad_ram_base = crom.header.clone();
            bad_ram_base.ram_base |= 8;
            assert!(bad_ram_base.validate().is_err(), "host must reject unaligned ram_base");

            let mut bad_rom_base = crom.header.clone();
            bad_rom_base.rom_base |= 1;
            assert!(bad_rom_base.validate().is_err(), "host must reject odd rom_base");

            let mut bad_rom_bits = crom.header;
            bad_rom_bits.rom_addr_bits = 3;
            assert!(bad_rom_bits.validate().is_err(), "host must reject rom_addr_bits < 4");
        }
    }

    // 3. Truncated wire buffer declaring `n_entries = 1 << 24` must return graceful Err (no OOM)
    let mut trunc_rom = vec![0u8; 48];
    // Write `n_entries = 1 << 24` at offset 36 (`rom_base(8) + ram_base(8) + ram_bits(4) + 3*mpc(12) + rom_bits(4)`)
    trunc_rom[36..40].copy_from_slice(&(1u32 << 24).to_le_bytes());
    assert!(decode_preprocessed_rom(&trunc_rom).is_err());

    // 4. `GuestMosaicLayout::from_log_bits` rejects oversized log_bits without panic/shift-wrap
    for bad_lb in [6usize, 46, 70] {
        assert!(GuestMosaicLayout::from_log_bits(&[bad_lb]).is_err());
    }
}

#[test]
fn zk_multilevel_ligerito_and_large_zk_aux_guest_parity() {
    use magnetar_fast::guest_wire::encode_merge_cont_zk_bytes;
    use magnetar_fast::magnetar::{committed_rom_digest, CommittedRom};
    use magnetar_fast::rng::ZkRng;
    use magnetar_fast::rv64i::{build_dual_cpu_r1cs, execute_to_halt_auto_pad, HintTape};
    use magnetar_fast::tree_recursion::{
        prove_committed_magnetar_zk_with_rom_commitment, verify_committed_magnetar_zk_with_rom_header,
        ContinuationStatement,
    };
    use magnetar_spec::syscall::{
        SYS_COMMIT, SYS_EXIT, SYS_GF128_DOT16, SYS_GF128_MUL, SYS_GF128_MUL16, SYS_HINT,
        SYS_SHA256_COMPRESS,
    };
    use magnetar_verifier_guest::mem_cont::execute_cont_recursion_zk_from_reader;
    use magnetar_verifier_guest::proof_types::WireReader;

    // Build a 2^16-cycle ROM exercising Sha256 + Gf128 + Gf128Dot + Gf128Mul16 so that:
    // - `commitment.log_size >= 18` -> `steps >= 2` (multi-level ZK Ligerito recursion!)
    // - `zk_aux_log_m >= 13` -> `zk_small_dims` `(10, 9, log_m - 9)` branch!
    let rom_base = 0x20000u64;
    let ram_base = 0x1000_0000u64;
    let ram_addr_bits = 20;
    let mut prog = vec![
        enc(Op::Lui, 6, 0, 0, ram_base as i64, 0),
        enc(Op::Addi, 8, 0, 0, 380, 0),
    ];
    let loop_idx = prog.len();
    for sys in [
        SYS_SHA256_COMPRESS,
        SYS_GF128_MUL,
        SYS_GF128_DOT16,
        SYS_GF128_MUL16,
    ] {
        prog.push(enc(Op::Addi, 10, 6, 0, 256, 0));
        prog.push(enc(Op::Addi, 11, 6, 0, 512, 0));
        prog.push(enc(Op::Addi, 12, 6, 0, 1024, 0));
        prog.push(enc(Op::Addi, 17, 0, 0, sys as i64, 0));
        prog.push(enc(Op::Ecall, 0, 0, 0, 0, 0));
    }
    prog.push(enc(Op::Addi, 8, 8, 0, -1, 0));
    let br_off = ((loop_idx as i64) - (prog.len() as i64)) * 4;
    prog.push(enc(Op::Bne, 0, 8, 0, br_off, 0));
    for i in 0..4 {
        prog.push(enc(Op::Addi, 10, 0, 0, 0, 0));
        prog.push(enc(Op::Addi, 17, 0, 0, SYS_HINT as i64, 0));
        prog.push(enc(Op::Ecall, 0, 0, 0, 0, 0));
        prog.push(enc(Op::Sd, 0, 6, 10, i * 8, 0));
    }
    prog.push(enc(Op::Addi, 10, 6, 0, 0, 0));
    prog.push(enc(Op::Addi, 17, 0, 0, SYS_COMMIT as i64, 0));
    prog.push(enc(Op::Ecall, 0, 0, 0, 0, 0));
    prog.push(enc(Op::Addi, 10, 0, 0, 0, 0));
    prog.push(enc(Op::Addi, 17, 0, 0, SYS_EXIT as i64, 0));
    prog.push(enc(Op::Ecall, 0, 0, 0, 0, 0));

    let cfg = MachineConfig {
        entry: rom_base,
        rom_base,
        ram_base,
        ram_size: 1 << (ram_addr_bits + 3),
        stack_top: ram_base + (1 << (ram_addr_bits + 3)),
        max_cycles: 1 << 18,
    };
    let rom = preprocess_rv64i(&ProgramImage::new(rom_base, prog), &cfg, ram_addr_bits).unwrap();
    let crom = CommittedRom::from_rom(&rom).unwrap();
    let init_ram = SparseInitialRam::new();
    let r1cs = build_dual_cpu_r1cs(rom_base, ram_base);
    let rom_d = committed_rom_digest(&crom.header);
    let ram_d = init_ram.digest(ram_addr_bits);

    let mk_stmt = |idx: u64, start_d: [u8; 32], end_d: [u8; 32], start_mpc: u32, next_mpc: u32| {
        ContinuationStatement {
            leaf_verifier_rom_digest: rom_d,
            leaf_verifier_init_ram_digest: ram_d,
            verifier_rom_digest: rom_d,
            verifier_init_ram_digest: ram_d,
            app_rom_digest: [0x11; 32],
            app_init_ram_digest: [0x22; 32],
            window_log_cycles: 5,
            total_segments: 2,
            start_seg_idx: idx,
            end_seg_idx: idx + 1,
            start_mpc,
            final_mpc: next_mpc,
            next_mpc,
            is_finalized: 0,
            start_regs_digest: start_d,
            end_regs_digest: end_d,
            cm_root: [idx as u8 + 1; 32],
            global_ch_digest: [0x33; 32],
            read_prod: [1, 0],
            write_prod: [1, 0],
            pub_io_digest: if idx == 1 { [0x44; 32] } else { [0; 32] },
        }
    };
    let s0 = mk_stmt(0, [0xaa; 32], [0xbb; 32], 0, 5);
    let s1 = mk_stmt(1, [0xbb; 32], [0xcc; 32], 5, 9);
    let mut rng = ZkRng::from_seed([0xA8; 32]);
    let prove_one = |st: &ContinuationStatement, rng: &mut ZkRng| {
        let d = st.digest();
        let words: Vec<u64> = (0..4)
            .map(|i| u64::from_le_bytes(d[i * 8..(i + 1) * 8].try_into().unwrap()))
            .collect();
        let mut ht = HintTape::new(words);
        let ex = execute_to_halt_auto_pad(&rom, &init_ram, &mut ht, 1 << 18).unwrap();
        let (p, _) = prove_committed_magnetar_zk_with_rom_commitment(
            &rom,
            Some(&crom),
            ex,
            Some(&r1cs),
            rng,
        )
        .unwrap();
        verify_committed_magnetar_zk_with_rom_header(&crom.header, &init_ram, &p, Some(&r1cs))
            .unwrap();
        p
    };
    let p0 = prove_one(&s0, &mut rng);
    let p1 = prove_one(&s1, &mut rng);
    eprintln!(
        "[multilevel-zk] log_cycles={}, commitment.log_size={}, zk_aux_log_m={}, steps={}",
        p0.proof.log_cycles,
        p0.proof.commitment.log_size,
        p0.proof.zk_aux_log_m,
        p0.proof.mosaic_zk_proof.ligerito_proof.config.log_dims.len(),
    );
    assert!(p0.proof.mosaic_zk_proof.ligerito_proof.config.log_dims.len() >= 2);
    assert!(p0.proof.zk_aux_log_m >= 13);

    let bytes = encode_merge_cont_zk_bytes(
        &crom.header,
        &init_ram,
        Some((&crom.header, &init_ram)),
        &s0,
        &p0,
        &s1,
        &p1,
    );
    let g_stmt = execute_cont_recursion_zk_from_reader(&mut WireReader::new(&bytes))
        .expect("guest MergeContZk failed on multilevel Ligerito / large zk_aux");
    assert_eq!(g_stmt.start_seg_idx, 0);
    assert_eq!(g_stmt.end_seg_idx, 2);

    // Also run the REAL bare-metal `magnetar-recursion-cont-join-zk-guest` RV64I ELF on `(p0, p1)`!
    let join_elf_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../magnetar-recursion-guest/target/riscv64i-unknown-none-elf/release/magnetar-recursion-cont-join-zk-guest");
    if join_elf_path.exists() {
        let join_elf = std::fs::read(&join_elf_path).unwrap();
        let join_rec =
            magnetar_fast::tree_recursion::RecursiveProver::from_elf_bytes(&join_elf, 1 << 27)
                .unwrap();
        // Rebuild statements bound to `join_rec`'s verifier digests!
        let mk_bm_stmt = |idx: u64, start_d: [u8; 32], end_d: [u8; 32], start_mpc: u32, next_mpc: u32| {
            ContinuationStatement {
                leaf_verifier_rom_digest: rom_d,
                leaf_verifier_init_ram_digest: ram_d,
                verifier_rom_digest: join_rec.verifier_rom_digest,
                verifier_init_ram_digest: join_rec.verifier_init_ram_digest,
                app_rom_digest: [0x11; 32],
                app_init_ram_digest: [0x22; 32],
                window_log_cycles: 5,
                total_segments: 2,
                start_seg_idx: idx,
                end_seg_idx: idx + 1,
                start_mpc,
                final_mpc: next_mpc,
                next_mpc,
                is_finalized: 0,
                start_regs_digest: start_d,
                end_regs_digest: end_d,
                cm_root: [idx as u8 + 1; 32],
                global_ch_digest: [0x33; 32],
                read_prod: [1, 0],
                write_prod: [1, 0],
                pub_io_digest: if idx == 1 { [0x44; 32] } else { [0; 32] },
            }
        };
        let bs0 = mk_bm_stmt(0, [0xaa; 32], [0xbb; 32], 0, 5);
        let bs1 = mk_bm_stmt(1, [0xbb; 32], [0xcc; 32], 5, 9);
        let bp0 = prove_one(&bs0, &mut rng);
        let bp1 = prove_one(&bs1, &mut rng);
        let bm_prover = magnetar_fast::tree_recursion::ContinuationRecursiveProver {
            lift: magnetar_fast::tree_recursion::RecursiveProver {
                verifier_rom: rom,
                verifier_committed_rom: crom,
                verifier_init_ram: init_ram,
                verifier_r1cs: r1cs,
                verifier_rom_digest: rom_d,
                verifier_init_ram_digest: ram_d,
                max_cycles: 1 << 18,
            },
            join: join_rec,
        };
        let (bm_merged, bm_exec) = bm_prover
            .execute_merge_cont_zk(&bs0, &bp0, &bs1, &bp1)
            .expect("bare-metal MergeContZk failed on multilevel Ligerito / large zk_aux");
        assert_eq!(bm_merged.start_seg_idx, 0);
        assert_eq!(bm_merged.end_seg_idx, 2);
        eprintln!(
            "[multilevel-zk] bare-metal MergeContZk PASSED in {} cycles!",
            bm_exec.trace.executed_cycles
        );
    }
}
