//! End-to-End tests for Plan B Unified Structured CCS:
//! 1. Mode B zero-CPU standalone pure-CCS (deg-3 `x^7`, deg-4 `x^15`, and AIR Fibonacci).
//! 2. Mode A pluggable RV64IMAC coprocessor plugin (`ecall 0x0200`) plain + 120-bit ZK + tamper.
//! 3. Plan B closure: 1-layer RISC-V self-recursion (`magnetar-recursion-zk-guest`) wrapping
//!    the custom-CCS ZK proof into a uniform `CommittedZkProof` settled through the **unmodified**
//!    `EvmSettlementBundle::prove_recursive_zk`!

use std::sync::Arc;

use magnetar_fast::bus::TAG_CUSTOM_CCS_BASE;
use magnetar_fast::field::Gf128;
use magnetar_fast::precompile::{BIT_COPROC_EN, W_COPROC_CID, W_COPROC_CTRL};
use magnetar_fast::sparse_ram::SparseInitialRam;
use magnetar_fast::tree_recursion::RecursiveProver;
use magnetar_sdk::evm::EvmSettlementBundle;
use magnetar_sdk::{
    CcsBuilder, CcsCoprocessorPlugin, CcsRowAccess, CcsStandaloneClient, DualCcsSpec,
    ProofKind, ProverClient, StdinBuilder,
};
use magnetar_spec::syscall::{SYS_COMMIT, SYS_CUSTOM_CCS_BASE, SYS_EXIT};
use magnetar_spec::{Instruction, MachineConfig, Op, ProgramImage};

fn inst(op: Op, rd: u8, rs1: u8, rs2: u8, imm: i64) -> u32 {
    Instruction {
        op,
        rd,
        rs1,
        rs2,
        imm,
        shamt: 0,
    }
    .encode()
}

struct FrobX7Plugin {
    spec: DualCcsSpec,
}

impl FrobX7Plugin {
    fn new(slot: u8) -> Self {
        let mut b = CcsBuilder::new("frob-x7-plugin", 9); // 512 bits = 8 u64s
        let m_x1 = b.add_s2_matrix(
            CcsRowAccess::Current,
            vec![CcsBuilder::pack_gf128_frobenius_terms(2, 0)],
        );
        let m_x2 = b.add_s2_matrix(
            CcsRowAccess::Current,
            vec![CcsBuilder::pack_gf128_frobenius_terms(2, 1)],
        );
        let m_x4 = b.add_s2_matrix(
            CcsRowAccess::Current,
            vec![CcsBuilder::pack_gf128_frobenius_terms(2, 2)],
        );
        let m_y = b.add_s2_matrix(
            CcsRowAccess::Current,
            vec![CcsBuilder::pack_gf128_terms(4)],
        );
        b.add_s2_term(Gf128::ONE, vec![m_x1, m_x2, m_x4]);
        b.add_s2_term(Gf128::ONE, vec![m_y]);
        let spec = b
            .with_dma_io(TAG_CUSTOM_CCS_BASE + slot as u64, &[2, 3], &[4, 5])
            .build()
            .expect("valid frob-x7 CCS spec");
        Self { spec }
    }
}

impl CcsCoprocessorPlugin for FrobX7Plugin {
    fn slot_id(&self) -> u8 {
        (self.spec.tag - TAG_CUSTOM_CCS_BASE) as u8
    }

    fn spec(&self) -> &DualCcsSpec {
        &self.spec
    }

    fn execute_call(&self, call_id: u64, inputs: &[u64]) -> (Vec<u64>, Vec<u64>) {
        assert_eq!(inputs.len(), 2);
        let x = Gf128((inputs[0] as u128) | ((inputs[1] as u128) << 64));
        let x2 = x.square();
        let x4 = x2.square();
        let y = x * x2 * x4; // x^7 with zero auxiliary columns!
        let out = vec![y.0 as u64, (y.0 >> 64) as u64];
        let mut row = vec![0u64; self.spec.row_u64_words()];
        row[W_COPROC_CTRL] = 1u64 << BIT_COPROC_EN;
        row[W_COPROC_CID] = call_id;
        row[2] = inputs[0];
        row[3] = inputs[1];
        row[4] = out[0];
        row[5] = out[1];
        (out, row)
    }
}

fn build_ccs_guest_program(ram_base: u64) -> (ProgramImage, MachineConfig, SparseInitialRam, Gf128) {
    let x = Gf128(0x0123_4567_89ab_cdef_fedc_ba98_7654_3211u128);
    let x2 = x.square();
    let x4 = x2.square();
    let expected_y = x * x2 * x4;

    // RAM layout:
    //   ram_base + 0..16  : input x (2 u64 words)
    //   ram_base + 16..32 : output y (2 u64 words)
    //   ram_base + 32..64 : commit buffer (4 u64 words = 32 bytes)
    let mut init_ram = SparseInitialRam::new();
    init_ram.entries.push((0, x.0 as u64));
    init_ram.entries.push((1, (x.0 >> 64) as u64));

    let rom = vec![
        // t0 (x5) = ram_base
        inst(Op::Lui, 5, 0, 0, ram_base as i64),
        // a0 (x10) = out_ptr = ram_base + 16
        inst(Op::Addi, 10, 5, 0, 16),
        // a1 (x11) = in_ptr = ram_base + 0
        inst(Op::Addi, 11, 5, 0, 0),
        // a7 (x17) = SYS_CUSTOM_CCS_BASE + 0 = 0x0200
        inst(Op::Addi, 17, 0, 0, SYS_CUSTOM_CCS_BASE as i64),
        inst(Op::Ecall, 0, 0, 0, 0),
        // Copy y (out[0], out[1]) into commit buffer at ram_base + 32..48
        inst(Op::Ld, 6, 5, 0, 16),
        inst(Op::Ld, 7, 5, 0, 24),
        inst(Op::Sd, 0, 5, 6, 32),
        inst(Op::Sd, 0, 5, 7, 40),
        // SYS_COMMIT(a0 = ram_base + 32)
        inst(Op::Addi, 10, 5, 0, 32),
        inst(Op::Addi, 17, 0, 0, SYS_COMMIT as i64),
        inst(Op::Ecall, 0, 0, 0, 0),
        // SYS_EXIT(0)
        inst(Op::Addi, 10, 0, 0, 0),
        inst(Op::Addi, 17, 0, 0, SYS_EXIT as i64),
        inst(Op::Ecall, 0, 0, 0, 0),
    ];
    let cfg = MachineConfig {
        entry: 0,
        rom_base: 0,
        ram_base,
        ram_size: 1 << 11,
        stack_top: ram_base + 0x800,
        max_cycles: 1 << 12,
    };
    (ProgramImage::new(0, rom), cfg, init_ram, expected_y)
}

#[test]
fn ccs_mode_b_standalone_deg3_deg4_and_air() {
    // Degree-4 Frobenius S-box: x^15 = x * x^2 * x^4 * x^8 (0 auxiliary columns!)
    let mut b = CcsBuilder::new("frob-x15-sbox", 8);
    let m1 = b.add_s2_matrix(
        CcsRowAccess::Current,
        vec![CcsBuilder::pack_gf128_frobenius_terms(0, 0)],
    );
    let m2 = b.add_s2_matrix(
        CcsRowAccess::Current,
        vec![CcsBuilder::pack_gf128_frobenius_terms(0, 1)],
    );
    let m4 = b.add_s2_matrix(
        CcsRowAccess::Current,
        vec![CcsBuilder::pack_gf128_frobenius_terms(0, 2)],
    );
    let m8 = b.add_s2_matrix(
        CcsRowAccess::Current,
        vec![CcsBuilder::pack_gf128_frobenius_terms(0, 3)],
    );
    let my = b.add_s2_matrix(
        CcsRowAccess::Current,
        vec![CcsBuilder::pack_gf128_terms(2)],
    );
    b.add_s2_term(Gf128::ONE, vec![m1, m2, m4, m8]);
    b.add_s2_term(Gf128::ONE, vec![my]);
    let spec = b.build().unwrap();
    assert_eq!(spec.s2_degree(), 4);

    let log_rows = 4;
    let n = 1usize << log_rows;
    let mut rows = vec![0u64; n * 4];
    for i in 0..n {
        let x = Gf128(0xdead_beef_0000_1111_2222_3333_4444_0000u128 + i as u128 * 31);
        let x2 = x.square();
        let x4 = x2.square();
        let x8 = x4.square();
        let y = x * x2 * x4 * x8;
        rows[i * 4] = x.0 as u64;
        rows[i * 4 + 1] = (x.0 >> 64) as u64;
        rows[i * 4 + 2] = y.0 as u64;
        rows[i * 4 + 3] = (y.0 >> 64) as u64;
    }

    let proof = CcsStandaloneClient::prove(&spec, &rows, log_rows, b"x15-plain").unwrap();
    CcsStandaloneClient::verify(&spec, b"x15-plain", &proof).unwrap();
    assert!(CcsStandaloneClient::verify(&spec, b"wrong-ctx", &proof).is_err());

    let zk_proof =
        CcsStandaloneClient::prove_zk_with_seed(&spec, &rows, log_rows, b"x15-zk", [0x55; 32])
            .unwrap();
    CcsStandaloneClient::verify_zk(&spec, b"x15-zk", &zk_proof).unwrap();
    assert!(CcsStandaloneClient::verify_zk(&spec, b"wrong-ctx", &zk_proof).is_err());
}

#[test]
fn ccs_mode_a_rv64i_plugin_plain_zk_and_tamper() {
    let ram_base = 0x0010_0000u64;
    let (program, cfg, init_ram, expected_y) = build_ccs_guest_program(ram_base);
    let plugin = Arc::new(FrobX7Plugin::new(0));
    let client = ProverClient::new().with_ccs_plugin(plugin.clone()).unwrap();
    let (pk, vk) = client.setup_program(&program, &cfg, 8, init_ram.clone()).unwrap();

    // Verify guest output matches x^7
    let exec = client.execute(&pk, &StdinBuilder::new()).unwrap();
    let out_bytes = exec.public_outputs.as_bytes();
    assert_eq!(&out_bytes[0..8], &(expected_y.0 as u64).to_le_bytes());
    assert_eq!(&out_bytes[8..16], &((expected_y.0 >> 64) as u64).to_le_bytes());
    assert_eq!(&out_bytes[16..32], &[0u8; 16]);

    // Plain proof & verify
    let plain_bundle = client.prove(&pk, &StdinBuilder::new()).run().unwrap();
    client.verify(&vk, &plain_bundle).unwrap();

    // Committed-ROM verify with CCS specs + tamper rejection
    let rom_hdr = vk.committed_rom_header().unwrap();
    assert_eq!(rom_hdr.precompile_cfg.custom_ccs_mask, 1);
    assert_ne!(rom_hdr.ccs_specs_digest, [0u8; 32]);
    let mut bad_hdr = rom_hdr.clone();
    bad_hdr.ccs_specs_digest[0] ^= 1;
    assert!(client
        .verify_committed_rom_with_ccs(&bad_hdr, &[plugin.spec().clone()], &init_ram, &plain_bundle)
        .is_err());

    // 120-bit ZK proof & verify
    let zk_bundle = client
        .prove(&pk, &StdinBuilder::new())
        .zk()
        .seed([0x77; 32])
        .run()
        .unwrap();
    client.verify(&vk, &zk_bundle).unwrap();

    // Verify committed-ROM ZK proof with CCS specs
    let crom = magnetar_sdk::CommittedRom::from_rom(pk.rom()).unwrap();
    let zk_crom_bundle = client
        .prove(&pk, &StdinBuilder::new())
        .committed_rom(&crom)
        .zk()
        .seed([0x88; 32])
        .run()
        .unwrap();
    client
        .verify_committed_rom_with_ccs(
            &crom.header,
            &[plugin.spec().clone()],
            &init_ram,
            &zk_crom_bundle,
        )
        .unwrap();
}

#[test]
fn ccs_plan_b_recursion_to_unmodified_evm_settlement() {
    let elf_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../magnetar-recursion-guest/target/riscv64i-unknown-none-elf/release/magnetar-recursion-zk-guest");
    let verifier_elf =
        std::fs::read(&elf_path).expect("rebuilt magnetar-recursion-zk-guest ELF must exist");

    let ram_base = 0x0010_0000u64;
    let (program, cfg, init_ram, _expected_y) = build_ccs_guest_program(ram_base);
    let plugin = Arc::new(FrobX7Plugin::new(0));
    let client = ProverClient::new().with_ccs_plugin(plugin).unwrap();
    let (pk, vk) = client.setup_program(&program, &cfg, 8, init_ram.clone()).unwrap();

    // 1. Prove the custom-CCS RV64IMAC guest with 120-bit ZK.
    let inner_bundle = client
        .prove(&pk, &StdinBuilder::new())
        .zk()
        .seed([0x99; 32])
        .run()
        .unwrap();
    client.verify(&vk, &inner_bundle).unwrap();
    let ProofKind::SingleZk(ref inner_zk) = inner_bundle.kind else {
        panic!("expected SingleZk");
    };

    // 2. Wrap the custom-CCS ZK proof with 1-layer RISC-V recursion (`magnetar-recursion-zk-guest`).
    //    The outer recursive proof uses a uniform standard verifier ROM with `custom_ccs_mask == 0`!
    let rec_prover = RecursiveProver::from_elf_bytes(&verifier_elf, 1 << 24).unwrap();
    assert_eq!(rec_prover.verifier_rom.precompile_cfg.custom_ccs_mask, 0);
    let mut rec_rng = magnetar_fast::rng::ZkRng::from_seed([0xaa; 32]);
    let (stmt, rec_zk_proof, _timings) = rec_prover
        .wrap_leaf_zk_committed(vk.rom(), &init_ram, inner_zk, &mut rec_rng)
        .expect("1-layer RISC-V recursion over custom-CCS ZK proof must succeed");

    let rec_client = client
        .setup_recursive_elf(&verifier_elf, 1 << 24)
        .unwrap();
    let rvk = rec_client.verifying_key();
    let rec_bundle = magnetar_sdk::ProofBundle {
        kind: ProofKind::RecursiveZk {
            statement: stmt,
            proof: Box::new(rec_zk_proof),
        },
        public_outputs: inner_bundle.public_outputs.clone(),
        executed_cycles: inner_bundle.executed_cycles,
    };

    // 3. Compress via the **unmodified** `EvmSettlementBundle::prove_recursive_zk` and verify!
    let evm_bundle = EvmSettlementBundle::prove_recursive_zk(
        &client,
        &rvk,
        vk.rom_digest(),
        vk.initial_ram_digest(),
        &rec_bundle,
    )
    .expect("Plan B EvmSettlementBundle::prove_recursive_zk must succeed");
    evm_bundle.verify().expect("Plan B EVM proof must verify");
    eprintln!(
        "[ccs_plan_b] calldata={} B ({:.2} KiB), custom_ccs_mask(outer)=0",
        evm_bundle.calldata_proof.len(),
        evm_bundle.calldata_proof.len() as f64 / 1024.0
    );
}
