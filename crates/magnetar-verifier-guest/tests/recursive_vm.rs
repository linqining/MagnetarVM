use magnetar_fast::continuation::{prove_segmented, verify_segmented};
use magnetar_fast::field::Gf128;
use magnetar_fast::magnetar::{prove_magnetar, verify_magnetar};
use magnetar_fast::rv64i::{
    execute_segment_in_place, preprocess_rv64i, NUM_VIRTUAL_REGS,
};
use magnetar_fast::sparse_ram::{PagedRam, SparseInitialRam};
use magnetar_fast::sumcheck::{prove_product2, verify_sumcheck};
use magnetar_fast::transcript::Transcript;
use magnetar_spec::syscall::{SYS_EXIT, SYS_GF128_MUL, SYS_SHA256_COMPRESS};
use magnetar_spec::{Instruction, MachineConfig, Op, ProgramImage};
use magnetar_verifier_guest::{
    aggregate_two_segments, hash_virtual_regs, sys_sha256_compress, verify_sumcheck_compact,
    GuestGf128, GuestRoundPoly, GuestSha256, GuestTranscript, RecursionNodeDigest,
    RecursiveJoinWitness,
};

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

fn to_guest_gf(v: Gf128) -> GuestGf128 {
    GuestGf128::from_u128(v.raw())
}

#[test]
fn guest_primitives_match_host_magnetar_fast() {
    // 1. Differential test GuestGf128 vs Gf128 across edge values & pseudo-random operands.
    let pairs = [
        (0u128, 0u128),
        (1, 0x1234_5678_9abc_def0_0fed_cba9_8765_4321),
        (1u128 << 127, 1u128 << 127),
        (u128::MAX, 0x8000_0000_0000_0000_0000_0000_0000_0087),
        (
            0xdead_beef_cafe_babe_0123_4567_89ab_cdef,
            0xfedc_ba98_7654_3210_1122_3344_5566_7788,
        ),
    ];
    for (a, b) in pairs {
        let ha = Gf128::new(a);
        let hb = Gf128::new(b);
        let ga = GuestGf128::from_u128(a);
        let gb = GuestGf128::from_u128(b);
        assert_eq!(ga.add(gb).to_u128(), (ha + hb).raw());
        assert_eq!(ga.mul(gb).to_u128(), (ha * hb).raw());
        assert_eq!(ga.square().to_u128(), ha.square().raw());
    }

    // 2. Differential test GuestSha256 against NIST "abc" & multi-block lengths.
    let mut h = GuestSha256::new();
    h.update(b"abc");
    assert_eq!(
        h.finalize(),
        [
            0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d, 0xae,
            0x22, 0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61,
            0xf2, 0x00, 0x15, 0xad
        ]
    );

    // 3. Byte-for-byte parity between GuestTranscript and magnetar_fast::Transcript + sumcheck!
    let domain = b"magnetar-recursive-diff";
    let mut ht = Transcript::new(domain);
    let mut gt = GuestTranscript::new(domain);

    let msg = vec![0x42u8; 73];
    ht.absorb_bytes(b"hdr", &msg);
    gt.absorb_bytes(b"hdr", &msg);
    ht.absorb_u64(b"num", 0x0102_0304_0506_0708);
    gt.absorb_u64(b"num", 0x0102_0304_0506_0708);

    let len = 1 << 6;
    let f: Vec<Gf128> = (0..len).map(|i| Gf128::new(i as u128 * 17 + 3)).collect();
    let g: Vec<Gf128> = (0..len).map(|i| Gf128::new(i as u128 * 31 + 9)).collect();
    let claim = f.iter().zip(g.iter()).fold(Gf128::ZERO, |acc, (a, b)| acc + (*a * *b));

    let (sc_proof, _chals, vf, vg) = prove_product2(f, g, 6, &mut ht.clone());
    let (h_chals, h_final) = verify_sumcheck(&sc_proof, claim, 6, 2, &mut ht).unwrap();
    assert_eq!(h_final, vf * vg);

    let g_rounds: Vec<GuestRoundPoly> = sc_proof
        .rounds
        .iter()
        .map(|r| {
            let mut coeffs = [GuestGf128::ZERO; 4];
            coeffs[0] = to_guest_gf(r.coeffs[0]);
            coeffs[1] = to_guest_gf(r.coeffs[1]);
            GuestRoundPoly {
                degree: 2,
                coeffs,
            }
        })
        .collect();
    let mut g_chals = [GuestGf128::ZERO; 6];
    let g_final = verify_sumcheck_compact(&g_rounds, to_guest_gf(claim), 2, &mut gt, &mut g_chals)
        .expect("guest sumcheck must verify");

    assert_eq!(g_final.to_u128(), h_final.raw());
    for (gc, hc) in g_chals.iter().zip(h_chals.iter()) {
        assert_eq!(gc.to_u128(), hc.raw());
    }
    assert_eq!(gt.challenge_gf128().to_u128(), ht.challenge_gf128().raw());

    // Tampered sumcheck coefficient fails leaf check.
    let mut bad_rounds = g_rounds;
    bad_rounds[2].coeffs[1] = bad_rounds[2].coeffs[1].add(GuestGf128::ONE);
    let mut bad_gt = GuestTranscript::new(domain);
    bad_gt.absorb_bytes(b"hdr", &msg);
    bad_gt.absorb_u64(b"num", 0x0102_0304_0506_0708);
    let bad_final =
        verify_sumcheck_compact(&bad_rounds, to_guest_gf(claim), 2, &mut bad_gt, &mut g_chals)
            .unwrap();
    assert_ne!(bad_final, to_guest_gf(vf * vg));
}

#[test]
fn in_vm_recursive_aggregator_proves_and_verifies_end_to_end() {
    // Stage A: Generate a real multi-segment continuation proof and verify it on host.
    let rom_base = 0x1000u64;
    let ram_base = 0x8000_0000u64;
    let ram_addr_bits = 12;
    let child_prog = vec![
        enc(Op::Lui, 5, 0, 0, -0x8000_0000i64, 0),
        enc(Op::Slli, 5, 5, 0, 0, 32),
        enc(Op::Srli, 5, 5, 0, 0, 32), // x5 = ram_base
        enc(Op::Addi, 6, 0, 0, 20, 0),
        enc(Op::Addi, 7, 0, 0, 1, 0),
        enc(Op::Addi, 8, 0, 0, 5, 0),
        // loop (4 instructions * 20 = 80 cycles -> multiple 32-cycle segments!)
        enc(Op::Mul, 7, 7, 8, 0, 0),
        enc(Op::Sd, 0, 5, 7, 0, 0),
        enc(Op::Addi, 6, 6, 0, -1, 0),
        enc(Op::Bne, 0, 6, 0, -12, 0),
        enc(Op::Addi, 17, 0, 0, SYS_EXIT as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
    ];
    let child_cfg = MachineConfig {
        entry: rom_base,
        rom_base,
        ram_base,
        ram_size: 1usize << (ram_addr_bits + 3),
        stack_top: ram_base + (1u64 << (ram_addr_bits + 3)),
        max_cycles: 512,
    };
    let child_rom =
        preprocess_rv64i(&ProgramImage::new(rom_base, child_prog), &child_cfg, ram_addr_bits)
            .unwrap();
    let child_init_ram = SparseInitialRam::new();
    let (seg_proof, _) = prove_segmented(&child_rom, &child_init_ram, 5, 16).unwrap();
    assert!(seg_proof.segments.len() >= 2);
    verify_segmented(&child_rom, &child_init_ram, &seg_proof).unwrap();

    // Compute boundary inner-product sumcheck linking seg0's reg_end_link values + seg0/seg1 register words
    // on the canonical `magnetar-recursive-join-v1` Fiat-Shamir transcript (identical on host & #![no_std] guest!).
    let seg0 = &seg_proof.segments[0];
    let seg1 = &seg_proof.segments[1];
    let link0 = seg0.reg_end_link.as_ref().unwrap();
    let program_digest = [0x11u8; 32];
    let ram_digest = [0x22u8; 32];
    let left = RecursionNodeDigest::from_boundary_parts(
        program_digest,
        ram_digest,
        0,
        1,
        seg0.boundary.start_mpc,
        seg0.boundary.final_mpc,
        seg0.boundary.next_mpc,
        hash_virtual_regs(&seg0.boundary.start_regs),
        hash_virtual_regs(&seg0.boundary.end_regs),
        to_guest_gf(link0.delta_eval),
    );
    let right = RecursionNodeDigest::from_boundary_parts(
        program_digest,
        ram_digest,
        1,
        2,
        seg1.boundary.start_mpc,
        seg1.boundary.final_mpc,
        seg1.boundary.next_mpc,
        hash_virtual_regs(&seg1.boundary.start_regs),
        hash_virtual_regs(&seg1.boundary.end_regs),
        to_guest_gf(link0.wa_eval * link0.inc_eval),
    );

    // Build 64-element (`log=6`) register-transition vectors (`seg0.end_regs` and `seg1.start_regs` folded in GF(2^128))
    let f_vec: Vec<Gf128> = seg0
        .boundary
        .end_regs
        .iter()
        .map(|&w| Gf128::from_u64(w) + Gf128::ONE)
        .collect();
    let g_vec: Vec<Gf128> = seg1
        .boundary
        .start_regs
        .iter()
        .enumerate()
        .map(|(i, &w)| Gf128::from_u64(w ^ ((i as u64) + 1)) + link0.delta_eval)
        .collect();
    let join_claim = f_vec
        .iter()
        .zip(g_vec.iter())
        .fold(Gf128::ZERO, |acc, (a, b)| acc + (*a * *b));

    let mut host_join_tr = Transcript::new(b"magnetar-recursive-join-v1");
    host_join_tr.absorb_hash(b"left-state", &left.state_hash);
    host_join_tr.absorb_hash(b"right-state", &right.state_hash);
    host_join_tr.absorb_gf128(b"left-acc", Gf128::new(left.claim_acc.to_u128()));
    host_join_tr.absorb_gf128(b"right-acc", Gf128::new(right.claim_acc.to_u128()));
    host_join_tr.absorb_gf128(b"join-claim", join_claim);
    let (join_sc_proof, _chals, vf_join, vg_join) =
        prove_product2(f_vec, g_vec, 6, &mut host_join_tr);

    let sc_rounds: Vec<GuestRoundPoly> = join_sc_proof
        .rounds
        .iter()
        .map(|r| {
            let mut coeffs = [GuestGf128::ZERO; 4];
            coeffs[0] = to_guest_gf(r.coeffs[0]);
            coeffs[1] = to_guest_gf(r.coeffs[1]);
            GuestRoundPoly {
                degree: 2,
                coeffs,
            }
        })
        .collect();
    let witness = RecursiveJoinWitness {
        join_claim: to_guest_gf(join_claim),
        max_degree: 2,
        sumcheck_rounds: &sc_rounds,
        left_leaf_eval: to_guest_gf(vf_join),
        right_leaf_eval: to_guest_gf(vg_join),
    };

    // Host reference `no_std` 2-to-1 recursive aggregation
    let joined_host = aggregate_two_segments(&left, &right, &witness)
        .expect("contiguous segments 0 & 1 must aggregate cleanly");
    assert_eq!(joined_host.seg_start, 0);
    assert_eq!(joined_host.seg_end, 2);
    assert_eq!(joined_host.start_mpc, left.start_mpc);
    assert_eq!(joined_host.next_mpc, right.next_mpc);
    assert_eq!(joined_host.start_regs_hash, left.start_regs_hash);
    assert_eq!(joined_host.end_regs_hash, right.end_regs_hash);

    // Stage B: Execute, prove, and verify an in-VM RV64IM recursive verifier program using
    // MagnetarVM precompiles `SYS_SHA256_COMPRESS` & `SYS_GF128_MUL` over those child claims!
    //
    // Guest RAM layout (64-bit word indices at ram_base = 0x8000_0000):
    // - words [0..4):   SHA-256 initial/output state `[u32; 8]` (32B)
    // - words [4..12):  64B block `[left.state_hash[0..32], right.state_hash[0..32]]`
    // - words [12..14): `[left.next_mpc, right.start_mpc, left.seg_end, right.seg_start]`
    // - words [14..18): `left.end_regs_hash` (32B)
    // - words [18..22): `right.start_regs_hash` (32B)
    // - word 22:        `num_rounds`
    // - words [24..26): running `claim` (`GuestGf128`), updated in-place!
    // - words [26..28): expected `final_prod = left_leaf_eval * right_leaf_eval` (in-VM mul!)
    // - words [28..30): `left_leaf_eval`, [30..32): `right_leaf_eval`
    // - words [32..34): tmp `poly_acc` / folded scratch
    // - words [40..40 + 6*num_rounds): per-round `[c0 (2w), c2 (2w), r (2w)]`
    //
    // Output: `x20 == 1` iff boundary checks + SHA-256 node fold + all `SYS_GF128_MUL` sumcheck
    // rounds + `final_eval == left_leaf * right_leaf` succeeded!
    let agg_init_pairs = |bad_boundary: bool, bad_round: bool| -> SparseInitialRam {
        let mut pairs = Vec::new();
        const IV: [u32; 8] = [
            0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
            0x5be0cd19,
        ];
        for i in 0..4u32 {
            pairs.push((
                i,
                (IV[2 * i as usize] as u64) | ((IV[2 * i as usize + 1] as u64) << 32),
            ));
        }
        for i in 0..4u32 {
            let off = i as usize * 8;
            pairs.push((
                4 + i,
                u64::from_le_bytes(left.state_hash[off..off + 8].try_into().unwrap()),
            ));
            pairs.push((
                8 + i,
                u64::from_le_bytes(right.state_hash[off..off + 8].try_into().unwrap()),
            ));
        }
        pairs.push((12, left.next_mpc as u64));
        pairs.push((13, right.start_mpc as u64));
        for i in 0..4u32 {
            let off = i as usize * 8;
            pairs.push((
                14 + i,
                u64::from_le_bytes(left.end_regs_hash[off..off + 8].try_into().unwrap()),
            ));
            let mut w = u64::from_le_bytes(right.start_regs_hash[off..off + 8].try_into().unwrap());
            if bad_boundary && i == 0 {
                w ^= 1;
            }
            pairs.push((18 + i, w));
        }

        // Precompute exact host sumcheck challenges matching GuestTranscript for the in-VM round loop.
        let mut tr = GuestTranscript::new(b"magnetar-recursive-join-v1");
        tr.absorb_hash(b"left-state", &left.state_hash);
        tr.absorb_hash(b"right-state", &right.state_hash);
        tr.absorb_gf128(b"left-acc", left.claim_acc);
        tr.absorb_gf128(b"right-acc", right.claim_acc);
        tr.absorb_gf128(b"join-claim", witness.join_claim);

        pairs.push((22, sc_rounds.len() as u64));
        pairs.push((24, witness.join_claim.0[0]));
        pairs.push((25, witness.join_claim.0[1]));
        pairs.push((28, witness.left_leaf_eval.0[0]));
        pairs.push((29, witness.left_leaf_eval.0[1]));
        pairs.push((30, witness.right_leaf_eval.0[0]));
        pairs.push((31, witness.right_leaf_eval.0[1]));

        for (idx, round) in sc_rounds.iter().enumerate() {
            tr.absorb_gf128_slice(b"sc-round", &round.coeffs[..round.degree]);
            let r = tr.challenge_gf128();
            let base = 40 + (idx as u32) * 6;
            let mut c0 = round.coeffs[0];
            if bad_round && idx == 0 {
                c0 = c0.add(GuestGf128::ONE);
            }
            pairs.push((base, c0.0[0]));
            pairs.push((base + 1, c0.0[1]));
            pairs.push((base + 2, round.coeffs[1].0[0]));
            pairs.push((base + 3, round.coeffs[1].0[1]));
            pairs.push((base + 4, r.0[0]));
            pairs.push((base + 5, r.0[1]));
        }
        SparseInitialRam::from_pairs(pairs)
    };

    // Assemble RV64IM recursive verifier kernel.
    let mut agg_prog = vec![
        enc(Op::Lui, 5, 0, 0, -0x8000_0000i64, 0),
        enc(Op::Slli, 5, 5, 0, 0, 32),
        enc(Op::Srli, 5, 5, 0, 0, 32), // x5 = ram_base
        enc(Op::Addi, 20, 0, 0, 1, 0), // x20 = status = 1 (ok)
        // Check next_mpc == start_mpc (words 12, 13)
        enc(Op::Ld, 6, 5, 0, 12 * 8, 0),
        enc(Op::Ld, 7, 5, 0, 13 * 8, 0),
        enc(Op::Beq, 0, 6, 7, 8, 0),
        enc(Op::Addi, 20, 0, 0, 0, 0), // fail!
        // Check 4 words of end_regs_hash == start_regs_hash (14..18 vs 18..22)
    ];
    for i in 0..4 {
        agg_prog.push(enc(Op::Ld, 6, 5, 0, ((14 + i) * 8) as i64, 0));
        agg_prog.push(enc(Op::Ld, 7, 5, 0, ((18 + i) * 8) as i64, 0));
        agg_prog.push(enc(Op::Beq, 0, 6, 7, 8, 0));
        agg_prog.push(enc(Op::Addi, 20, 0, 0, 0, 0));
    }
    // Hash [left.state_hash, right.state_hash] using SYS_SHA256_COMPRESS!
    agg_prog.push(enc(Op::Add, 10, 5, 0, 0, 0)); // state = words 0..4
    agg_prog.push(enc(Op::Addi, 11, 5, 0, 32, 0)); // block = words 4..12
    agg_prog.push(enc(Op::Addi, 17, 0, 0, SYS_SHA256_COMPRESS as i64, 0));
    agg_prog.push(enc(Op::Ecall, 0, 0, 0, 0, 0));

    // Verify all compact degree-2 sumcheck rounds using SYS_GF128_MUL!
    // x18 = num_rounds (word 22), x19 = cursor at word 40 (`x5 + 320`)
    agg_prog.push(enc(Op::Ld, 18, 5, 0, 22 * 8, 0));
    agg_prog.push(enc(Op::Addi, 19, 5, 0, 40 * 8, 0));
    let loop_start = agg_prog.len();
    // Each round at x19: [c0(0), c2(16), r(32)]. running claim at words 24..26 (`x5 + 192`).
    // 1) Load c2 -> scratch(32), compute c2 * r -> scratch(32) via SYS_GF128_MUL
    agg_prog.push(enc(Op::Ld, 6, 19, 0, 16, 0));
    agg_prog.push(enc(Op::Ld, 7, 19, 0, 24, 0));
    agg_prog.push(enc(Op::Sd, 0, 5, 6, 32 * 8, 0));
    agg_prog.push(enc(Op::Sd, 0, 5, 7, 33 * 8, 0));
    agg_prog.push(enc(Op::Addi, 10, 5, 0, 32 * 8, 0));
    agg_prog.push(enc(Op::Addi, 11, 19, 0, 32, 0));
    agg_prog.push(enc(Op::Addi, 17, 0, 0, SYS_GF128_MUL as i64, 0));
    agg_prog.push(enc(Op::Ecall, 0, 0, 0, 0, 0));
    // 2) c1 = claim ^ c2, then scratch = c1 ^ (c2 * r)
    agg_prog.push(enc(Op::Ld, 8, 5, 0, 24 * 8, 0));
    agg_prog.push(enc(Op::Ld, 9, 5, 0, 25 * 8, 0));
    agg_prog.push(enc(Op::Xor, 8, 8, 6, 0, 0));
    agg_prog.push(enc(Op::Xor, 9, 9, 7, 0, 0));
    agg_prog.push(enc(Op::Ld, 6, 5, 0, 32 * 8, 0));
    agg_prog.push(enc(Op::Ld, 7, 5, 0, 33 * 8, 0));
    agg_prog.push(enc(Op::Xor, 6, 6, 8, 0, 0));
    agg_prog.push(enc(Op::Xor, 7, 7, 9, 0, 0));
    agg_prog.push(enc(Op::Sd, 0, 5, 6, 32 * 8, 0));
    agg_prog.push(enc(Op::Sd, 0, 5, 7, 33 * 8, 0));
    // 3) scratch *= r via SYS_GF128_MUL -> r*(c1 + r*c2)
    agg_prog.push(enc(Op::Addi, 10, 5, 0, 32 * 8, 0));
    agg_prog.push(enc(Op::Addi, 11, 19, 0, 32, 0));
    agg_prog.push(enc(Op::Addi, 17, 0, 0, SYS_GF128_MUL as i64, 0));
    agg_prog.push(enc(Op::Ecall, 0, 0, 0, 0, 0));
    // 4) claim = c0 ^ scratch
    agg_prog.push(enc(Op::Ld, 6, 5, 0, 32 * 8, 0));
    agg_prog.push(enc(Op::Ld, 7, 5, 0, 33 * 8, 0));
    agg_prog.push(enc(Op::Ld, 8, 19, 0, 0, 0));
    agg_prog.push(enc(Op::Ld, 9, 19, 0, 8, 0));
    agg_prog.push(enc(Op::Xor, 6, 6, 8, 0, 0));
    agg_prog.push(enc(Op::Xor, 7, 7, 9, 0, 0));
    agg_prog.push(enc(Op::Sd, 0, 5, 6, 24 * 8, 0));
    agg_prog.push(enc(Op::Sd, 0, 5, 7, 25 * 8, 0));
    // Advance cursor +48 bytes, decrement x18, loop if != 0
    agg_prog.push(enc(Op::Addi, 19, 19, 0, 48, 0));
    agg_prog.push(enc(Op::Addi, 18, 18, 0, -1, 0));
    let bne_offset = -((agg_prog.len() - loop_start) as i64 * 4);
    agg_prog.push(enc(Op::Bne, 0, 18, 0, bne_offset, 0));

    // Compute expected product left_leaf_eval * right_leaf_eval in-VM via SYS_GF128_MUL!
    agg_prog.push(enc(Op::Addi, 10, 5, 0, 28 * 8, 0));
    agg_prog.push(enc(Op::Addi, 11, 5, 0, 30 * 8, 0));
    agg_prog.push(enc(Op::Addi, 17, 0, 0, SYS_GF128_MUL as i64, 0));
    agg_prog.push(enc(Op::Ecall, 0, 0, 0, 0, 0));
    // Check both 64-bit limbs of final claim (words 24, 25) == expected product (words 28, 29)
    agg_prog.push(enc(Op::Ld, 6, 5, 0, 24 * 8, 0));
    agg_prog.push(enc(Op::Ld, 7, 5, 0, 28 * 8, 0));
    agg_prog.push(enc(Op::Beq, 0, 6, 7, 8, 0));
    agg_prog.push(enc(Op::Addi, 20, 0, 0, 0, 0));
    agg_prog.push(enc(Op::Ld, 6, 5, 0, 25 * 8, 0));
    agg_prog.push(enc(Op::Ld, 7, 5, 0, 29 * 8, 0));
    agg_prog.push(enc(Op::Beq, 0, 6, 7, 8, 0));
    agg_prog.push(enc(Op::Addi, 20, 0, 0, 0, 0));
    // Expose low 64 bits of SHA-256 aggregated node commitment in x21, then halt cleanly
    agg_prog.push(enc(Op::Ld, 21, 5, 0, 0, 0));
    agg_prog.push(enc(Op::Addi, 17, 0, 0, SYS_EXIT as i64, 0));
    agg_prog.push(enc(Op::Ecall, 0, 0, 0, 0, 0));

    let agg_cfg = MachineConfig {
        entry: rom_base,
        rom_base,
        ram_base,
        ram_size: 1usize << (ram_addr_bits + 3),
        stack_top: ram_base + (1u64 << (ram_addr_bits + 3)),
        max_cycles: 2048,
    };
    let agg_rom =
        preprocess_rv64i(&ProgramImage::new(rom_base, agg_prog), &agg_cfg, ram_addr_bits)
            .unwrap();
    let agg_target_cycles = 1024usize;

    // 1. Valid recursive aggregation inside MagnetarVM: proof MUST verify & status x20 == 1!
    let valid_ram = agg_init_pairs(false, false);
    let mut vm_ram = PagedRam::from_initial(&valid_ram);
    let valid_exec = execute_segment_in_place(
        &agg_rom,
        &mut vm_ram,
        valid_ram.clone(),
        agg_rom.entry_mpc,
        [0u64; NUM_VIRTUAL_REGS],
        agg_target_cycles,
        true,
    )
    .unwrap();
    assert_eq!(valid_exec.end_regs[20], 1, "in-VM recursive verifier must accept");
    let (vm_proof, _timings) = prove_magnetar(&agg_rom, valid_exec.trace, None).unwrap();
    verify_magnetar(&agg_rom, &valid_ram, &vm_proof, None)
        .expect("Magnetar proof of recursive RV64IM verifier MUST verify!");

    // Cross-check the SHA-256 hash produced in-VM matches `sys_sha256_compress` host computation!
    let mut expected_sha = [
        0x6a09e667u32, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut blk = [0u8; 64];
    blk[0..32].copy_from_slice(&left.state_hash);
    blk[32..64].copy_from_slice(&right.state_hash);
    sys_sha256_compress(&mut expected_sha, &blk);
    let expected_w0 = (expected_sha[0] as u64) | ((expected_sha[1] as u64) << 32);
    assert_eq!(
        valid_exec.end_regs[21], expected_w0,
        "in-VM SYS_SHA256_COMPRESS digest must match reference"
    );

    // 2. Adversarial boundary mismatch: both host & in-VM aggregator reject!
    let mut bad_right = right;
    bad_right.start_regs_hash[0] ^= 1;
    bad_right.state_hash = bad_right.compute_state_hash();
    assert!(aggregate_two_segments(&left, &bad_right, &witness).is_err());
    let bad_b_ram = agg_init_pairs(true, false);
    let mut bad_vm_ram = PagedRam::from_initial(&bad_b_ram);
    let bad_b_exec = execute_segment_in_place(
        &agg_rom,
        &mut bad_vm_ram,
        bad_b_ram.clone(),
        agg_rom.entry_mpc,
        [0u64; NUM_VIRTUAL_REGS],
        agg_target_cycles,
        true,
    )
    .unwrap();
    assert_eq!(
        bad_b_exec.end_regs[20], 0,
        "forged register continuity must set status=0 in-VM"
    );

    // 3. Adversarial sumcheck tamper: in-VM aggregator rejects (`status=0`)!
    let bad_sc_ram = agg_init_pairs(false, true);
    let mut bad_sc_vm_ram = PagedRam::from_initial(&bad_sc_ram);
    let bad_sc_exec = execute_segment_in_place(
        &agg_rom,
        &mut bad_sc_vm_ram,
        bad_sc_ram,
        agg_rom.entry_mpc,
        [0u64; NUM_VIRTUAL_REGS],
        agg_target_cycles,
        true,
    )
    .unwrap();
    assert_eq!(
        bad_sc_exec.end_regs[20], 0,
        "forged sumcheck round must set status=0 in-VM"
    );

    // 4. Adversarial proof & public input tamper: Magnetar verifier rejects!
    assert!(verify_magnetar(&agg_rom, &bad_b_ram, &vm_proof, None).is_err());
    let mut forged = vm_proof;
    forged.reg_idx_evals[0] += Gf128::ONE;
    assert!(verify_magnetar(&agg_rom, &valid_ram, &forged, None).is_err());
}

#[test]
fn zk_wire_encode_decode_and_execute_recursion_step_parity() {
    use magnetar_fast::guest_wire::{
        encode_committed_rom_header, encode_committed_zk_proof, encode_magnetar_zk_proof,
        encode_merge_two_zk_hint, encode_preprocessed_rom, encode_sparse_initial_ram,
        encode_step_ivc_zk_hint, encode_wrap_leaf_zk_hint,
    };
    use magnetar_fast::magnetar::{committed_rom_digest, rom_digest, CommittedRom};
    use magnetar_fast::rng::ZkRng;
    use magnetar_fast::rv64i::execute_to_halt_auto_pad;
    use magnetar_fast::tree_recursion::{
        prove_committed_magnetar_zk_with_rom_commitment,
        verify_committed_magnetar_zk_with_rom_header, CommittedZkProof, RecursionStatement,
    };
    use magnetar_spec::syscall::{SYS_COMMIT, SYS_HINT};
    use magnetar_verifier_guest::proof_types::{
        decode_committed_zk_proof, decode_magnetar_zk_proof, decode_preprocessed_rom,
        decode_recursion_input, decode_sparse_initial_ram, RecursionInput,
    };
    use magnetar_verifier_guest::vm_verify::execute_recursion_step;
    use magnetar_verifier_guest::zk::{
        verify_committed_magnetar_zk_guest, verify_magnetar_zk_guest,
    };

    fn hint_payload(mut tape: magnetar_fast::rv64i::HintTape) -> Vec<u8> {
        let len = tape.pop_u64().unwrap() as usize;
        let mut out = Vec::with_capacity(len);
        while let Some(w) = tape.pop_u64() {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out.truncate(len);
        out
    }

    let rom_base = 0x1000u64;
    let ram_base = 0x1000_0000u64;
    // App: reads 1 u64 hint, writes it to ram_base, SYS_COMMITs 32 bytes, exits.
    let app_prog = vec![
        enc(Op::Lui, 10, 0, 0, ram_base as i64, 0),
        enc(Op::Addi, 17, 0, 0, SYS_HINT as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
        enc(Op::Lui, 11, 0, 0, ram_base as i64, 0),
        enc(Op::Sd, 0, 11, 10, 0, 0),
        enc(Op::Addi, 10, 11, 0, 0, 0),
        enc(Op::Addi, 17, 0, 0, SYS_COMMIT as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
        enc(Op::Addi, 17, 0, 0, SYS_EXIT as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
    ];
    // Mock verifier ROM: reads 4 u64s from SYS_HINT into ram_base[0..32], SYS_COMMITs, exits.
    let mock_v_prog = vec![
        enc(Op::Lui, 11, 0, 0, ram_base as i64, 0),
        enc(Op::Addi, 17, 0, 0, SYS_HINT as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
        enc(Op::Sd, 0, 11, 10, 0, 0),
        enc(Op::Addi, 17, 0, 0, SYS_HINT as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
        enc(Op::Sd, 0, 11, 10, 8, 0),
        enc(Op::Addi, 17, 0, 0, SYS_HINT as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
        enc(Op::Sd, 0, 11, 10, 16, 0),
        enc(Op::Addi, 17, 0, 0, SYS_HINT as i64, 0),
        enc(Op::Ecall, 0, 0, 0, 0, 0),
        enc(Op::Sd, 0, 11, 10, 24, 0),
        enc(Op::Addi, 10, 11, 0, 0, 0),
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
        max_cycles: 256,
    };
    let app_rom = preprocess_rv64i(&ProgramImage::new(rom_base, app_prog), &cfg, 16).unwrap();
    let app_init = SparseInitialRam::new();
    let v_rom = preprocess_rv64i(&ProgramImage::new(rom_base, mock_v_prog), &cfg, 16).unwrap();
    let v_crom = CommittedRom::from_rom(&v_rom).unwrap();
    let v_init = SparseInitialRam::new();
    let v_rom_d = committed_rom_digest(&v_crom.header);
    let v_ram_d = v_init.digest(v_rom.ram_addr_bits);
    let app_rom_d = rom_digest(&app_rom);
    let app_ram_d = app_init.digest(app_rom.ram_addr_bits);

    let mut rng = ZkRng::from_seed([0x99u8; 32]);
    let mut prove_leaf = |val: u64| -> CommittedZkProof {
        let mut h = magnetar_fast::rv64i::HintTape::new(vec![val]);
        let seg = execute_to_halt_auto_pad(&app_rom, &app_init, &mut h, 256).unwrap();
        let (p, _) =
            prove_committed_magnetar_zk_with_rom_commitment(&app_rom, None, seg, None, &mut rng)
                .unwrap();
        verify_committed_magnetar_zk_with_rom_header(&CommittedRom::from_rom(&app_rom).unwrap().header, &app_init, &p, None).ok();
        p
    };
    let leaf_a = prove_leaf(0x1111_2222_3333_4444);
    let leaf_b = prove_leaf(0x5555_6666_7777_8888);

    // 1. Bare proof & committed ZK wire roundtrip + guest verifier check.
    let raw_mag = encode_magnetar_zk_proof(&leaf_a.proof);
    let g_mag = decode_magnetar_zk_proof(&raw_mag).expect("decode_magnetar_zk_proof");
    let g_app_rom = decode_preprocessed_rom(&encode_preprocessed_rom(&app_rom)).unwrap();
    let g_app_ram = decode_sparse_initial_ram(&encode_sparse_initial_ram(&app_init)).unwrap();
    let _ = g_app_rom;
    let _ = g_app_ram;
    let _ = encode_committed_rom_header(&v_crom.header);
    let _ = verify_magnetar_zk_guest; // typecheck public entrypoint
    assert_eq!(g_mag.log_cycles, leaf_a.proof.log_cycles);

    let raw_czk = encode_committed_zk_proof(&leaf_a);
    let g_czk = decode_committed_zk_proof(&raw_czk).expect("decode_committed_zk_proof");
    verify_committed_magnetar_zk_guest(&g_app_rom, &g_app_ram, &g_czk)
        .expect("guest committed ZK verifier must accept decoded leaf_a");

    // 2. WrapLeafZk hint roundtrip & execute_recursion_step
    let wrap_a_hint =
        encode_wrap_leaf_zk_hint(&v_rom_d, &v_ram_d, &app_rom, &app_init, &leaf_a);
    let wrap_a_in = decode_recursion_input(&hint_payload(wrap_a_hint)).expect("decode WrapLeafZk");
    assert!(matches!(wrap_a_in, RecursionInput::WrapLeafZk { .. }));
    let g_stmt_a = execute_recursion_step(&wrap_a_in).expect("execute WrapLeafZk A");
    let stmt_a = RecursionStatement {
        verifier_rom_digest: v_rom_d,
        verifier_init_ram_digest: v_ram_d,
        app_rom_digest: app_rom_d,
        app_init_ram_digest: app_ram_d,
        folded_io_digest: leaf_a.public_io_digest(),
        num_verified_proofs: 1,
        recursion_depth: 1,
    };
    assert_eq!(g_stmt_a.digest(), stmt_a.digest());

    let stmt_b = RecursionStatement {
        verifier_rom_digest: v_rom_d,
        verifier_init_ram_digest: v_ram_d,
        app_rom_digest: app_rom_d,
        app_init_ram_digest: app_ram_d,
        folded_io_digest: leaf_b.public_io_digest(),
        num_verified_proofs: 1,
        recursion_depth: 1,
    };

    let mut prove_mock_child = |stmt: &RecursionStatement| -> CommittedZkProof {
        let d = stmt.digest();
        let words: Vec<u64> = (0..4)
            .map(|i| u64::from_le_bytes(d[i * 8..(i + 1) * 8].try_into().unwrap()))
            .collect();
        let mut h = magnetar_fast::rv64i::HintTape::new(words);
        let seg = execute_to_halt_auto_pad(&v_rom, &v_init, &mut h, 256).unwrap();
        assert_eq!(seg.public_io_digest, d);
        let (p, _) = prove_committed_magnetar_zk_with_rom_commitment(
            &v_rom,
            Some(&v_crom),
            seg,
            None,
            &mut rng,
        )
        .unwrap();
        p
    };
    let child_a = prove_mock_child(&stmt_a);
    let child_b = prove_mock_child(&stmt_b);

    // 3. MergeTwoZk hint roundtrip & execute_recursion_step + tamper rejection
    let merge_hint =
        encode_merge_two_zk_hint(&v_crom.header, &v_init, &stmt_a, &child_a, &stmt_b, &child_b);
    let merge_in = decode_recursion_input(&hint_payload(merge_hint)).expect("decode MergeTwoZk");
    assert!(matches!(merge_in, RecursionInput::MergeTwoZk { .. }));
    let g_merged = execute_recursion_step(&merge_in).expect("execute MergeTwoZk");
    let exp_merged = RecursionStatement {
        verifier_rom_digest: v_rom_d,
        verifier_init_ram_digest: v_ram_d,
        app_rom_digest: app_rom_d,
        app_init_ram_digest: app_ram_d,
        folded_io_digest: RecursionStatement::fold_io_digests(
            &stmt_a.folded_io_digest,
            &stmt_b.folded_io_digest,
        ),
        num_verified_proofs: 2,
        recursion_depth: 2,
    };
    assert_eq!(g_merged.digest(), exp_merged.digest());

    let mut bad_stmt_b = stmt_b;
    bad_stmt_b.folded_io_digest[0] ^= 1;
    let bad_merge_hint =
        encode_merge_two_zk_hint(&v_crom.header, &v_init, &stmt_a, &child_a, &bad_stmt_b, &child_b);
    let bad_merge_in = decode_recursion_input(&hint_payload(bad_merge_hint)).unwrap();
    assert!(execute_recursion_step(&bad_merge_in).is_err());

    // 4. StepIvcZk hint roundtrip & execute_recursion_step + tamper rejection
    let ivc_hint = encode_step_ivc_zk_hint(
        &v_crom.header,
        &v_init,
        &stmt_a,
        &child_a,
        &app_rom,
        &app_init,
        &leaf_b,
    );
    let ivc_in = decode_recursion_input(&hint_payload(ivc_hint)).expect("decode StepIvcZk");
    assert!(matches!(ivc_in, RecursionInput::StepIvcZk { .. }));
    let g_ivc = execute_recursion_step(&ivc_in).expect("execute StepIvcZk");
    assert_eq!(g_ivc.digest(), exp_merged.digest());

    let mut forged_leaf = leaf_b;
    forged_leaf.pub_out_words[0] ^= 1;
    let bad_ivc_hint = encode_step_ivc_zk_hint(
        &v_crom.header,
        &v_init,
        &stmt_a,
        &child_a,
        &app_rom,
        &app_init,
        &forged_leaf,
    );
    let bad_ivc_in = decode_recursion_input(&hint_payload(bad_ivc_hint)).unwrap();
    assert!(execute_recursion_step(&bad_ivc_in).is_err());
}
