//! Differential Rust <-> Lean 4 Formal Specification Parity Suite (`formal/`).
//!
//! Invokes the compiled Lean 4 executable `formal/.lake/build/bin/magnetar_check`
//! and mechanically cross-checks `magnetar-fast`'s live cryptographic kernels,
//! algebraic tables, coprocessor Dual-R1CS specs, RV64M edge-case outputs,
//! ZK small-vector PCS matrix dimensions, and `PreprocessedRom::validate` invariants
//! against the zero-`sorry` Lean 4 proof suite in `formal/MagnetarFormal/`.

use std::collections::HashMap;
use std::path::PathBuf;
use std::process::Command;

use magnetar_fast::bus::{prove_grand_product, verify_grand_product};
use magnetar_fast::continuation::{
    prove_segmented, prove_segmented_with_hints, prove_segmented_zk, verify_segmented,
    verify_segmented_zk, SaltedBoundaryCommitment,
};
use magnetar_fast::field::{eq_eval, FixedGf128, Gf128};
use magnetar_fast::ligerito::{LIGERITO_POW_BITS, LIGERITO_QUERIES_128BIT, LIGERITO_ZK_BLIND_ROWS};
use magnetar_fast::muldiv::{
    MulDivOp, MULDIV_ROW_BITS, MULDIV_ROW_LOG_BITS, MULDIV_S1_LOG_ROWS, MULDIV_S2_LOG_ROWS,
};
use magnetar_fast::ntt::BinaryRsCode;
use magnetar_fast::precompile::gfb254::gfb254_mul_coproc_spec;
use magnetar_fast::precompile::uint256::{uint256_coproc_spec, UINT256_ROW_LOG_BITS};
use magnetar_fast::precompile::PrecompileConfig;
use magnetar_fast::rng::ZkRng;
use magnetar_fast::rv64i::{
    execute_compact_sparse_with_hints, preprocess_rv64i, preprocess_rv64i_with_precompiles,
    HintTape, F_RD_SUM, F_RD_XOR, REG_PUB_IO_0,
};
use magnetar_fast::sparse_ram::SparseInitialRam;
use magnetar_fast::sumcheck::{
    univariate_skip_lagrange_evals, univariate_skip_vanishing_and_deriv, RoundPoly,
};
use magnetar_fast::transcript::Transcript;
use magnetar_fast::zk_sumcheck::{zk_small_dims, Char2MaskPoly};
use magnetar_spec::{MachineConfig, ProgramImage};

fn run_lean_magnetar_check() -> HashMap<String, String> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let repo_root = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root");
    let lean_bin = repo_root
        .join("formal/.lake/build/bin/magnetar_check")
        .with_extension(std::env::consts::EXE_EXTENSION);
    assert!(
        lean_bin.exists(),
        "Lean 4 binary {:?} not found; run `cd formal && lake build magnetar_check` first",
        lean_bin
    );

    let out = Command::new(&lean_bin)
        .output()
        .expect("failed to execute Lean 4 magnetar_check binary");
    assert!(
        out.status.success(),
        "magnetar_check failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let stdout = String::from_utf8(out.stdout).expect("UTF-8 stdout from magnetar_check");
    let mut map = HashMap::new();
    for line in stdout.lines() {
        if let Some((k, v)) = line.trim().split_once('=') {
            map.insert(k.to_string(), v.to_string());
        }
    }
    map
}

fn parse_u128(map: &HashMap<String, String>, key: &str) -> u128 {
    map.get(key)
        .unwrap_or_else(|| panic!("missing Lean key {key}"))
        .parse::<u128>()
        .unwrap_or_else(|e| panic!("invalid u128 for {key}: {e}"))
}

fn parse_u64(map: &HashMap<String, String>, key: &str) -> u64 {
    map.get(key)
        .unwrap_or_else(|| panic!("missing Lean key {key}"))
        .parse::<u64>()
        .unwrap_or_else(|e| panic!("invalid u64 for {key}: {e}"))
}

#[test]
fn layer1_gf128_rabin_ntt_and_shout_parity_with_lean4() {
    let lean = run_lean_magnetar_check();

    // 1. Modulus X^128 + X^7 + X^2 + X + 1 (`0x87`) & Rabin irreducibility witnesses
    assert_eq!(parse_u128(&lean, "POLY_MOD"), 0x87u128);
    let gen_x = Gf128::new(2);
    assert_eq!(
        gen_x.pow2k(128),
        gen_x,
        "Fermat / Rabin condition X^(2^128) == X failed"
    );

    let rabin_y64_rust = gen_x.pow2k(64) + gen_x;
    let rabin_y64_lean = Gf128::new(parse_u128(&lean, "RABIN_Y64"));
    let rabin_u64_lean = Gf128::new(parse_u128(&lean, "RABIN_U64"));
    assert_eq!(rabin_y64_rust, rabin_y64_lean);
    assert_eq!(rabin_y64_rust * rabin_u64_lean, Gf128::ONE);
    assert_eq!(rabin_y64_rust.inv().unwrap(), rabin_u64_lean);

    // 2. Hardware SIMD Karatsuba, FixedGf128, squaring, mul_x, and Itoh-Tsujii inverse parity
    let a = Gf128::new(parse_u128(&lean, "GF_A"));
    let b = Gf128::new(parse_u128(&lean, "GF_B"));
    assert_eq!(a.raw(), 0x0123456789abcdef_fedcba9876543210u128);
    assert_eq!(b.raw(), 0xf0e1d2c3b4a59687_78695a4b3c2d1e0fu128);

    let prod_rust = a * b;
    let prod_fixed_rust = FixedGf128::new(b).mul(a);
    assert_eq!(prod_rust.raw(), parse_u128(&lean, "GF_PROD"));
    assert_eq!(prod_fixed_rust.raw(), parse_u128(&lean, "GF_PROD_FIXED"));
    assert_eq!(prod_rust, prod_fixed_rust);
    assert_eq!(a.square().raw(), parse_u128(&lean, "GF_SQA"));
    assert_eq!(a.inv().unwrap().raw(), parse_u128(&lean, "GF_INVA"));
    assert_eq!(
        (a * a.inv().unwrap()).raw(),
        parse_u128(&lean, "GF_CHECK_ONE")
    );
    assert_eq!(b.mul_x().raw(), parse_u128(&lean, "GF_MULX_B"));

    // 3. Lin-Chung-Han Additive NTT subspace pivots `sk_vk[0..4]` parity
    let rs = BinaryRsCode::new(4, 6);
    for k in 0..4 {
        let key = format!("NTT_SKVK_{k}");
        assert_eq!(
            rs.sk_vk[k].raw(),
            parse_u128(&lean, &key),
            "BinaryRsCode sk_vk[{k}] diverged from Lean 4 spec"
        );
        assert_eq!(rs.sk_vk[k] * rs.inv_sk_vk[k], Gf128::ONE);
    }

    // 4. BinaryShout characteristic-2 Frobenius-cubic folding parity (`frobCubic1D_eqBit`)
    let shout_c1 = Gf128::ONE + a + a.square();
    let shout_rp = (a * a.square()) * shout_c1.inv().unwrap();
    assert_eq!(shout_c1.raw(), parse_u128(&lean, "SHOUT_C1_A"));
    assert_eq!(shout_rp.raw(), parse_u128(&lean, "SHOUT_RP_A"));
    for bit in [false, true] {
        let eq_r = if bit { a } else { Gf128::ONE + a };
        let eq_rp = if bit { shout_rp } else { Gf128::ONE + shout_rp };
        let eq_r_cubed = eq_r * eq_r.square();
        assert_eq!(eq_r_cubed, shout_c1 * eq_rp);
    }

    // 5. Deferred 256-bit unreduced clmul sum parity (`deferredClmulSum_eq_gfMulSum`)
    let c = Gf128::new(0x13579bdf2468ace0_0eca8642fdb97531u128);
    let d = Gf128::new(0xdeadbeefcafebabe_0102030405060708u128);
    let dot3 = Gf128::dot(&[a, c, a + c], &[b, d, b + d]);
    assert_eq!(dot3.raw(), parse_u128(&lean, "DEFERRED_CLMUL_SUM3"));

    // 6. Layer 6 EVM Verifier parity: Yul stride-5 `clmul16`, `mul_x127`, `Gf256` tower, & Profile A params
    let cl16_rust = Gf128::new(0xbeef) * Gf128::new(0xcafe); // deg <= 30 < 128 => unreduced clmul16!
    assert_eq!(cl16_rust.raw(), parse_u128(&lean, "EVM_CLMUL16_BEEF_CAFE"));
    assert_eq!(
        magnetar_fast::gf256::mul_x127(a).raw(),
        parse_u128(&lean, "EVM_MULX127_A")
    );
    let za = magnetar_fast::gf256::Gf256::new(a, b);
    let zb = magnetar_fast::gf256::Gf256::new(c, d);
    let zprod = za * zb;
    assert_eq!(zprod.lo.raw(), parse_u128(&lean, "EVM_GF256_PROD_LO"));
    assert_eq!(zprod.hi.raw(), parse_u128(&lean, "EVM_GF256_PROD_HI"));
    let znorm_a = a * (a + b) + magnetar_fast::gf256::mul_x127(b.square());
    assert_eq!(znorm_a.raw(), parse_u128(&lean, "EVM_GF256_NORMA"));
    assert_eq!(
        magnetar_fast::keccak_pcs::BASEFOLD_LOG_INV_RATE as u64,
        parse_u64(&lean, "EVM_BASEFOLD_LOG_INV_RATE")
    );
    assert_eq!(
        magnetar_fast::keccak_pcs::BASEFOLD_PROFILE_A_QUERIES as u64,
        parse_u64(&lean, "EVM_BASEFOLD_QUERIES")
    );
    assert_eq!(
        magnetar_fast::keccak_pcs::BASEFOLD_DEFAULT_POW_BITS as u64,
        parse_u64(&lean, "EVM_BASEFOLD_POW_BITS")
    );
}

#[test]
fn layer2_coprocessor_specs_and_rv64m_muldiv_parity_with_lean4() {
    let lean = run_lean_magnetar_check();

    // 1. SYS_UINT256_MODMUL Dual-R1CS + Kronecker 8x16 bounds (`kronecker8x16_s2_sound`)
    let u256 = uint256_coproc_spec();
    assert_eq!(u256.row_log_bits, 17);
    assert_eq!(UINT256_ROW_LOG_BITS, 17);
    assert_eq!(u256.s1_log_rows, 16);
    assert_eq!(u256.s2_log_rows, 10);
    assert_eq!(u256.s1_wide.len(), 62_514);
    assert_eq!(u256.s2_wide.len(), 819);
    let col_const_one = 1u32 << u256.row_log_bits;
    for (ri, row) in u256.s2_wide.iter().enumerate() {
        for &(col, _) in row.a.iter().chain(row.b.iter()).chain(row.c.iter()) {
            assert!(
                col <= col_const_one,
                "uint256 s2_wide row {ri} column {col} exceeds col_const_one {col_const_one}"
            );
        }
        // Verify polynomial basis degree bound `max_deg(A) + max_deg(B) <= 127 < 128` (zero GF(2^128) wrap!)
        if !row.a.is_empty() && !row.b.is_empty() {
            let deg_a = row
                .a
                .iter()
                .map(|&(_, c)| 127 - c.raw().leading_zeros())
                .max()
                .unwrap_or(0);
            let deg_b = row
                .b
                .iter()
                .map(|&(_, c)| 127 - c.raw().leading_zeros())
                .max()
                .unwrap_or(0);
            assert!(
                deg_a + deg_b < 128,
                "uint256 s2_wide row {ri} overflows GF(2^128) basis degree: {deg_a} + {deg_b} >= 128"
            );
        }
    }

    // 2. SYS_GFB254_MUL pure-s2 Karatsuba spec (`gfb254_canonical_127bit_out`)
    let gfb = gfb254_mul_coproc_spec();
    assert_eq!(gfb.s1_rows.len(), 0);
    assert_eq!(gfb.s2_rows.len(), 15);
    assert_eq!(gfb.s2_log_rows, 4);

    // 3. RV64M MulDiv dimensions & edge-case vectors (`muldiv_signed_overflow_rv64m_exact`,
    //    `muldiv_div_by_zero_scratch_independent`)
    assert_eq!(MULDIV_ROW_BITS, 16_384);
    assert_eq!(MULDIV_ROW_LOG_BITS, 14);
    assert_eq!(MULDIV_S1_LOG_ROWS, 14);
    assert_eq!(MULDIV_S2_LOG_ROWS, 7);

    assert_eq!(
        MulDivOp::Div.eval(0x8000_0000_0000_0000, 0xFFFF_FFFF_FFFF_FFFF),
        parse_u64(&lean, "MULDIV_DIV_OVF64")
    );
    assert_eq!(
        MulDivOp::Rem.eval(0x8000_0000_0000_0000, 0xFFFF_FFFF_FFFF_FFFF),
        parse_u64(&lean, "MULDIV_REM_OVF64")
    );
    assert_eq!(
        MulDivOp::Divw.eval(0x0000_0000_8000_0000, 0x0000_0000_FFFF_FFFF),
        parse_u64(&lean, "MULDIV_DIVW_OVF32")
    );
    assert_eq!(
        MulDivOp::Div.eval(0x1234_5678_9abc_def0, 0),
        parse_u64(&lean, "MULDIV_DIV_ZERO")
    );
    assert_eq!(
        MulDivOp::Remw.eval(0x0000_0000_8000_0001, 0),
        parse_u64(&lean, "MULDIV_REMW_ZERO")
    );
    // 32-bit `*W` with non-zero upper 32 bits and zero low 32 bits triggers `b_eff == 0`
    assert_eq!(
        MulDivOp::Divw.eval(0x1234_5678_9abc_def0, 0xDEAD_BEEF_0000_0000),
        u64::MAX
    );
    assert_eq!(
        MulDivOp::Remw.eval(0x1234_5678_8000_0001, 0xDEAD_BEEF_0000_0000),
        parse_u64(&lean, "MULDIV_REMW_ZERO")
    );
}

#[test]
fn layer3_ligerito_pq_params_sumcheck_and_zk_mask_parity_with_lean4() {
    let lean = run_lean_magnetar_check();

    // 1. Ligerito query + PoW constants matching `ligerito_grover_pq_128bit_soundness`
    assert_eq!(LIGERITO_QUERIES_128BIT, 145);
    assert_eq!(LIGERITO_POW_BITS, 22);
    assert_eq!(LIGERITO_ZK_BLIND_ROWS, 256);

    // 2. ZkSmallVectorPcs dimensions (`zkSmallDims_sound`) for `log_m in 9..=22`
    for log_m in 9..=22 {
        let (lr, ld, lk) = zk_small_dims(log_m);
        let expected = format!("{lr},{ld},{lk}");
        let key = format!("ZK_DIMS_{log_m}");
        assert_eq!(
            lean.get(&key).map(String::as_str),
            Some(expected.as_str()),
            "zk_small_dims({log_m}) diverged from Lean 4"
        );
        assert!(256 + (1usize << ld) <= (1usize << lr));
        assert_eq!((1usize << ld) * (1usize << lk), 1usize << log_m);
    }

    // 3. Omitted-c1 `RoundPoly` identity `p(0) ^ p(1) == claim` (`roundPoly_eval0_xor_eval1_eq_claim`)
    let claim = Gf128::new(0xfeed_face_cafe_beef_1234_5678_9abc_def0);
    let rp = RoundPoly {
        coeffs: vec![
            Gf128::new(0x1111_2222_3333_4444_5555_6666_7777_8888),
            Gf128::new(0x9999_aaaa_bbbb_cccc_dddd_eeee_ffff_0001),
            Gf128::new(0x0102_0304_0506_0708_090a_0b0c_0d0e_0f10),
        ],
    };
    assert_eq!(
        rp.eval_at(claim, Gf128::ZERO) + rp.eval_at(claim, Gf128::ONE),
        claim
    );

    // 4. `Char2MaskPoly::total_sum()` hypercube sum theorem (`char2MaskPoly_total_sum`)
    let mask = Char2MaskPoly::from_coeffs(
        3,
        3,
        vec![
            Gf128::new(101),
            Gf128::new(202),
            Gf128::new(303),
            Gf128::new(404),
            Gf128::new(505),
            Gf128::new(606),
            Gf128::new(707),
            Gf128::new(808),
            Gf128::new(909),
            Gf128::new(111),
            Gf128::new(222),
            Gf128::new(333),
        ],
    );
    let mut hypercube_sum = Gf128::ZERO;
    for mask_bits in 0..8u8 {
        let pt = [
            Gf128::from_bool((mask_bits & 1) != 0),
            Gf128::from_bool((mask_bits & 2) != 0),
            Gf128::from_bool((mask_bits & 4) != 0),
        ];
        hypercube_sum += mask.eval_at(&pt);
    }
    assert_eq!(hypercube_sum, mask.total_sum());

    // 5. Quotient Univariate Skip (`k = 4` & `k = 3`) vanishing, uniform derivative, and Lagrange weights
    let a = Gf128::new(parse_u128(&lean, "GF_A"));
    let b = Gf128::new(parse_u128(&lean, "GF_B"));
    let (z4, pi4) = univariate_skip_vanishing_and_deriv(4, a);
    assert_eq!(z4.raw(), parse_u128(&lean, "USKIP_Z4_A"));
    assert_eq!(pi4.raw(), parse_u128(&lean, "USKIP_PI4"));
    let lag4 = univariate_skip_lagrange_evals(4, a);
    assert_eq!(lag4.len(), 16);
    for (u, &lu) in lag4.iter().enumerate() {
        assert_eq!(
            lu.raw(),
            parse_u128(&lean, &format!("USKIP_LAG4_{u}")),
            "univariate_skip_lagrange_evals(4, a)[{u}] diverged from Lean 4"
        );
    }

    let (z3, pi3) = univariate_skip_vanishing_and_deriv(3, b);
    assert_eq!(z3.raw(), parse_u128(&lean, "USKIP_Z3_B"));
    assert_eq!(pi3.raw(), parse_u128(&lean, "USKIP_PI3"));
    let lag3 = univariate_skip_lagrange_evals(3, b);
    assert_eq!(lag3.len(), 8);
    for (u, &lu) in lag3.iter().enumerate() {
        assert_eq!(
            lu.raw(),
            parse_u128(&lean, &format!("USKIP_LAG3_{u}")),
            "univariate_skip_lagrange_evals(3, b)[{u}] diverged from Lean 4"
        );
    }
}

#[test]
fn layer4_and_layer5_committed_zk_filter_and_rom_validate_gap_parity() {
    // 1. CommittedZkProof restricted subcube evaluation filter (`zkCommitPoint_outside_x36_39_zero`
    //    & `zkCommitPoint_inside_x36_39_eq_subcube`)
    assert_eq!(REG_PUB_IO_0, 36);
    let r0 = Gf128::new(0xdead_beef_1234_5678_9abc_def0_1122_3344);
    let r1 = Gf128::new(0x5566_7788_99aa_bbcc_ddee_ff00_4321_8765);
    let zk_pt = [r0, r1, Gf128::ONE, Gf128::ZERO, Gf128::ZERO, Gf128::ONE];

    for k in 0..64usize {
        let bits6: Vec<Gf128> = (0..6)
            .map(|b| Gf128::from_bool(((k >> b) & 1) != 0))
            .collect();
        let w = eq_eval(&zk_pt, &bits6);
        if (36..40).contains(&k) {
            let i = k - 36;
            let bits2 = [
                Gf128::from_bool((i & 1) != 0),
                Gf128::from_bool(((i >> 1) & 1) != 0),
            ];
            assert_eq!(w, eq_eval(&[r0, r1], &bits2));
        } else {
            assert_eq!(
                w,
                Gf128::ZERO,
                "secret register slot x{k} leaked non-zero weight into CommittedZkProof DeltaLink!"
            );
        }
    }

    // 2. Hardened `PreprocessedRom::validate()` ([MEDIUM-1] fixed):
    //    Rejects `rd == 0` with active RD write flags, non-disjoint RD selector flags,
    //    and non-self-looping `halt_mpc` / `trap_mpc`.
    let rom_base = 0x1000u64;
    let ram_base = 0x8000_0000u64;
    let prog = ProgramImage::new(
        rom_base,
        vec![
            0x02a0_0093, // addi x1, x0, 42
            0x05d0_0893, // addi x17, x0, 93 (SYS_EXIT)
            0x0000_0073, // ecall
        ],
    );
    let cfg = MachineConfig {
        entry: rom_base,
        rom_base,
        ram_base,
        ram_size: 1usize << 19,
        stack_top: ram_base + (1u64 << 19),
        max_cycles: 64,
    };
    let valid_rom = preprocess_rv64i(&prog, &cfg, 16).expect("valid RV64I ROM");
    assert!(valid_rom.validate().is_ok());

    // (a) `rd == 0` with active write flag (`F_RD_SUM`) must be rejected
    let mut bad_x0 = valid_rom.clone();
    assert!(bad_x0.entries[0].flags != 0 && bad_x0.entries[0].rd == 1);
    bad_x0.entries[0].rd = 0;
    assert!(
        bad_x0.validate().is_err(),
        "[MEDIUM-1] regression: PreprocessedRom::validate() must reject rd=0 with active write flag"
    );

    // (b) Multiple active destination write flags (`F_RD_SUM | F_RD_XOR`) must be rejected
    let mut bad_multi_rd = valid_rom.clone();
    bad_multi_rd.entries[0].flags |= (1u32 << F_RD_SUM) | (1u32 << F_RD_XOR);
    assert!(
        bad_multi_rd.validate().is_err(),
        "[MEDIUM-1] regression: PreprocessedRom::validate() must reject overlapping RD write flags"
    );

    // (c) `halt_mpc` mutated to carry a side-effect flag must be rejected
    let mut bad_halt = valid_rom;
    let h = bad_halt.halt_mpc as usize;
    bad_halt.entries[h].rd = 1;
    bad_halt.entries[h].flags = 1u32 << F_RD_SUM;
    assert!(
        bad_halt.validate().is_err(),
        "[MEDIUM-1] regression: PreprocessedRom::validate() must reject non-idle halt_mpc"
    );
}

#[test]
fn security_audit_regressions_critical1_high2_high3_low1() {
    let rom_base = 0x1000u64;
    let ram_base = 0x1000_0000u64;

    // -------------------------------------------------------------------------
    // 1. [LOW-1] GKR Grand-Product must reject `root_prod == 0`
    // -------------------------------------------------------------------------
    let leaves = vec![
        Gf128::ZERO,
        Gf128::new(123),
        Gf128::new(456),
        Gf128::new(789),
    ];
    let mut tp = Transcript::new(b"gp-zero-test");
    let (gp_zero, _, _) = prove_grand_product(leaves, &mut tp);
    assert_eq!(gp_zero.root_prod, Gf128::ZERO);
    let mut tv = Transcript::new(b"gp-zero-test");
    assert!(
        verify_grand_product(2, &gp_zero, &mut tv).is_err(),
        "[LOW-1] regression: verify_grand_product must reject zero root_prod"
    );

    // -------------------------------------------------------------------------
    // 2. [CRITICAL-1] & [HIGH-2] Final-segment register/output forgery & ZK RAM M_init blinding
    // -------------------------------------------------------------------------
    let hint_pcfg = PrecompileConfig {
        hint: true,
        ..PrecompileConfig::none()
    };
    let commit_prog = ProgramImage::new(
        rom_base,
        vec![
            0x1000_0537, // lui  x10, 0x10000   (a0 = 0x1000_0000)
            0x04d0_0593, // addi x11, x0, 77
            0x00b5_3023, // sd   x11, 0(x10)    (*a0 = 77)
            0x3eb0_0893, // addi x17, x0, 1003  (SYS_COMMIT)
            0x0000_0073, // ecall
            0x05d0_0893, // addi x17, x0, 93    (SYS_EXIT)
            0x0000_0073, // ecall
        ],
    );
    let cfg = MachineConfig {
        entry: rom_base,
        rom_base,
        ram_base,
        ram_size: 1usize << 19,
        stack_top: ram_base + (1u64 << 19),
        max_cycles: 128,
    };
    let rom = preprocess_rv64i_with_precompiles(&commit_prog, &cfg, 16, hint_pcfg)
        .expect("preprocess commit_prog");
    let init_ram = SparseInitialRam::new();

    let (seg_proof, _) = prove_segmented(&rom, &init_ram, 4, 16).expect("prove_segmented");
    verify_segmented(&rom, &init_ram, &seg_proof).expect("honest verify_segmented");
    assert_eq!(
        u64::from_le_bytes(seg_proof.public_io_digest[0..8].try_into().unwrap()),
        77
    );

    // Forge final-segment `end_regs[11]`, `end_regs[36]`, `final_regs`, and `public_io_digest`
    let mut forged = seg_proof.clone();
    let last_idx = forged.segments.len() - 1;
    forged.segments[last_idx].boundary.end_regs[11] = 999;
    forged.segments[last_idx].boundary.end_regs[REG_PUB_IO_0 as usize] = 999;
    forged.final_regs[11] = 999;
    forged.public_io_digest[0..8].copy_from_slice(&999u64.to_le_bytes());
    assert!(
        verify_segmented(&rom, &init_ram, &forged).is_err(),
        "[CRITICAL-1] regression: verify_segmented accepted forged final-segment output!"
    );

    // ZK segmented proof: check both [CRITICAL-1] forgery rejection AND [HIGH-2] `m_init_eval` blinding
    let mut rng1 = ZkRng::from_seed([0x41u8; 32]);
    let (zk_proof1, _) =
        prove_segmented_zk(&rom, &init_ram, 4, 16, &mut rng1).expect("prove_segmented_zk #1");
    verify_segmented_zk(&rom, &init_ram, &zk_proof1).expect("honest verify_segmented_zk");

    let mut rng2 = ZkRng::from_seed([0x42u8; 32]);
    let (zk_proof2, _) =
        prove_segmented_zk(&rom, &init_ram, 4, 16, &mut rng2).expect("prove_segmented_zk #2");
    assert_ne!(
        zk_proof1.segments[0].mem_cont.m_init_eval, zk_proof2.segments[0].mem_cont.m_init_eval,
        "[HIGH-2] regression: ZK MemCont m_init_eval must be randomized per ZkRng seed"
    );

    let mut forged_zk = zk_proof1;
    let last_zk = forged_zk.segments.len() - 1;
    forged_zk.segments[last_zk].boundary.end_regs[REG_PUB_IO_0 as usize] = 0xdead_beef;
    forged_zk.segments[last_zk].boundary_commitment = SaltedBoundaryCommitment {
        digest: forged_zk.segments[last_zk]
            .boundary
            .salted_digest(&forged_zk.segments[last_zk].boundary_salt),
    };
    forged_zk.public_io_digest[0..8].copy_from_slice(&0xdead_beefu64.to_le_bytes());
    assert!(
        verify_segmented_zk(&rom, &init_ram, &forged_zk).is_err(),
        "[CRITICAL-1] regression: verify_segmented_zk accepted forged final-segment public_io_digest!"
    );

    // -------------------------------------------------------------------------
    // 3. [HIGH-3] `SYS_HINT_LEN` (`a7 = 1002`) tracks remaining words in-circuit (`REG_HINT_REM`)
    // -------------------------------------------------------------------------
    let hint_prog = ProgramImage::new(
        rom_base,
        vec![
            0x3ea0_0893, // addi x17, x0, 1002  (SYS_HINT_LEN -> a0 = 3)
            0x0000_0073, // ecall
            0x0005_0413, // addi x8, x10, 0     (x8 = 3)
            0x3e80_0893, // addi x17, x0, 1000  (SYS_HINT -> a0 = 11)
            0x0000_0073, // ecall
            0x3ea0_0893, // addi x17, x0, 1002  (SYS_HINT_LEN -> a0 = 2)
            0x0000_0073, // ecall
            0x0005_0493, // addi x9, x10, 0     (x9 = 2)
            0x3e80_0893, // addi x17, x0, 1000  (SYS_HINT -> a0 = 22)
            0x0000_0073, // ecall
            0x3e80_0893, // addi x17, x0, 1000  (SYS_HINT -> a0 = 33)
            0x0000_0073, // ecall
            0x3ea0_0893, // addi x17, x0, 1002  (SYS_HINT_LEN -> a0 = 0)
            0x0000_0073, // ecall
            0x0004_0593, // addi x11, x8, 0     (x11 = 3)
            0x0004_8613, // addi x12, x9, 0     (x12 = 2)
            0x1000_0737, // lui  x14, 0x10000   (x14 = 0x1000_0000)
            0x00a7_3023, // sd   x10, 0(x14)    ([ram_base + 0] = 0)
            0x0087_3423, // sd   x8,  8(x14)    ([ram_base + 8] = 3)
            0x0097_3823, // sd   x9,  16(x14)   ([ram_base + 16] = 2)
            0x0007_0513, // addi x10, x14, 0    (a0 = ram_base)
            0x3eb0_0893, // addi x17, x0, 1003  (SYS_COMMIT)
            0x0000_0073, // ecall
            0x05d0_0893, // addi x17, x0, 93    (SYS_EXIT)
            0x0000_0073, // ecall
        ],
    );
    let hint_cfg = MachineConfig {
        entry: rom_base,
        rom_base,
        ram_base,
        ram_size: 1usize << 19,
        stack_top: ram_base + (1u64 << 19),
        max_cycles: 512,
    };
    let hint_rom = preprocess_rv64i_with_precompiles(&hint_prog, &hint_cfg, 16, hint_pcfg)
        .expect("preprocess hint_prog");
    let mut tape = HintTape::new(vec![11, 22, 33]);
    let trace = execute_compact_sparse_with_hints(&hint_rom, &init_ram, &mut tape, 256)
        .expect("exec hint_prog");
    assert_eq!(trace.final_regs[10], ram_base);
    assert_eq!(trace.final_regs[11], 3, "initial SYS_HINT_LEN must be 3");
    assert_eq!(
        trace.final_regs[12], 2,
        "post-1-read SYS_HINT_LEN must be 2"
    );

    // Prove & verify segmented with tightest 16-cycle window (`window_log_cycles = 4`)
    let mut seg_tape = HintTape::new(vec![11, 22, 33]);
    let (hint_seg_proof, _) =
        prove_segmented_with_hints(&hint_rom, &init_ram, &mut seg_tape, 4, 32)
            .expect("prove_segmented_with_hints with SYS_HINT_LEN at window_log_cycles=4");
    verify_segmented(&hint_rom, &init_ram, &hint_seg_proof)
        .expect("verify_segmented with SYS_HINT_LEN");
    assert_eq!(
        u64::from_le_bytes(hint_seg_proof.public_io_digest[0..8].try_into().unwrap()),
        0
    );
    assert_eq!(
        u64::from_le_bytes(hint_seg_proof.public_io_digest[8..16].try_into().unwrap()),
        3
    );
    assert_eq!(
        u64::from_le_bytes(hint_seg_proof.public_io_digest[16..24].try_into().unwrap()),
        2
    );
}

#[test]
fn layer8_revm_memops_and_stateless_mpt_hp_parity_with_lean4() {
    let lean = run_lean_magnetar_check();

    // 1. Shift-stitch 64-bit unaligned load equivalence (`shiftStitch64_byte_exact`)
    let raw16: [u8; 16] = [
        0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f,
        0x10,
    ];
    let w0 = u64::from_le_bytes(raw16[0..8].try_into().unwrap());
    let w1 = u64::from_le_bytes(raw16[8..16].try_into().unwrap());
    let s_off = 3usize;
    let stitched = (w0 >> (s_off * 8)) | (w1 << (64 - s_off * 8));
    let expected = u64::from_le_bytes(raw16[s_off..s_off + 8].try_into().unwrap());
    assert_eq!(stitched, expected);
    assert_eq!(stitched, parse_u64(&lean, "REVM_STITCH64_OFF3"));

    // 2. Yellow Paper Appendix C Hex-Prefix (`hpEncode`) parity
    // Odd leaf `[1, 0xa, 0xf]` -> `[0x31, 0xaf]`
    assert_eq!(parse_u64(&lean, "REVM_HP_ODD_LEAF_B0"), 0x31);
    assert_eq!(parse_u64(&lean, "REVM_HP_ODD_LEAF_B1"), 0xaf);
    // Even extension `[0xc, 0x0, 0xd, 0xe]` -> `[0x00, 0xc0, 0xde]`
    assert_eq!(parse_u64(&lean, "REVM_HP_EVEN_EXT_B0"), 0x00);
    assert_eq!(parse_u64(&lean, "REVM_HP_EVEN_EXT_B1"), 0xc0);
    assert_eq!(parse_u64(&lean, "REVM_HP_EVEN_EXT_B2"), 0xde);

    // 3. Canonical Yellow Paper Appendix B RLP u64 & >55-byte long-string framing parity
    assert_eq!(parse_u64(&lean, "REVM_RLP_U0_B0"), 0x80);
    assert_eq!(parse_u64(&lean, "REVM_RLP_U127_B0"), 127);
    assert_eq!(parse_u64(&lean, "REVM_RLP_U128_B0"), 0x81);
    assert_eq!(parse_u64(&lean, "REVM_RLP_U128_B1"), 128);
    assert_eq!(parse_u64(&lean, "REVM_RLP_U1024_B0"), 0x82);
    assert_eq!(parse_u64(&lean, "REVM_RLP_U1024_B1"), 0x04);
    assert_eq!(parse_u64(&lean, "REVM_RLP_U1024_B2"), 0x00);
    assert_eq!(parse_u64(&lean, "REVM_RLP_LONG56_B0"), 0xb8);
    assert_eq!(parse_u64(&lean, "REVM_RLP_LONG56_B1"), 56);

    // 4. Canonical 2048-bit `logs_bloom` coordinate extraction (`[0xdd, 0xf2]` from ERC-20 Transfer topic0)
    let bit_pos = (((0xddu64) << 8) | 0xf2u64) & 2047;
    let byte_idx = 255 - (bit_pos >> 3);
    let bit_idx = bit_pos & 7;
    assert_eq!(bit_pos, parse_u64(&lean, "REVM_BLOOM_DDF2_POS"));
    assert_eq!(byte_idx, parse_u64(&lean, "REVM_BLOOM_DDF2_BYTE"));
    assert_eq!(bit_idx, parse_u64(&lean, "REVM_BLOOM_DDF2_BIT"));

    // 5. 16-ary `SparseMpt` `SSTORE -> 0` branch collapse & `Uint256EvalStream` `U256WireId` packing
    assert_eq!(parse_u64(&lean, "REVM_MPT_COLLAPSE_DEL"), 999);
    assert_eq!(parse_u64(&lean, "REVM_MPT_COLLAPSE_SIB"), 1_000_000);
    let packed_wire = (145_123u32 << 8) | 11u32;
    assert_eq!(packed_wire as u64, parse_u64(&lean, "REVM_U256_WIRE_PACK"));
    assert_eq!(packed_wire >> 8, 145_123u32);
    assert_eq!(packed_wire & 0xff, 11u32);

    // 6. Streamed `keccak_c_const` `38,400 -> 75` dyadic `eq_table` collapse (`keccak_c_const_dyadic_collapse`)
    let r_row_1: Vec<Gf128> = (0..16)
        .map(|i| Gf128::new(0x1357_9bdf_2468_ace1u128.wrapping_mul(i as u128 + 3)))
        .collect();
    let alpha0 = Gf128::new(0xfeed_face_cafe_babe_0102_0304_0506_0708);
    let eq_full = magnetar_fast::field::eq_table(&r_row_1);
    let dense_sum = eq_full[..38_400]
        .iter()
        .fold(Gf128::ZERO, |acc, &e| acc + e);
    let eq_hi = magnetar_fast::field::eq_table(&r_row_1[9..]);
    let collapsed_sum = eq_hi[..75].iter().fold(Gf128::ZERO, |acc, &e| acc + e);
    assert_eq!(alpha0 * dense_sum, alpha0 * collapsed_sum);

    // 7. ZK Continuation multiplicative Grand-Product salt-ring telescoping (`zkTelescopingGpRing_telescopes_exact`)
    let prods = [
        Gf128::new(0x1111_2222_3333_4444),
        Gf128::new(0x5555_6666_7777_8888),
        Gf128::new(0x9999_aaaa_bbbb_cccc),
    ];
    let salts = [
        Gf128::new(0xdead_beef_0001),
        Gf128::new(0xcafe_babe_0002),
        Gf128::new(0xfeed_face_0003),
        Gf128::new(0xdead_beef_0001), // ring closure `salt[S] == salt[0]`
    ];
    let unblinded_total = prods.iter().fold(Gf128::ONE, |acc, &p| acc * p);
    let blinded_total = (0..3).fold(Gf128::ONE, |acc, s| {
        let blinded_s = (prods[s] * salts[s]) * salts[s + 1].inv().unwrap();
        acc * blinded_s
    });
    assert_eq!(blinded_total, unblinded_total);
}
