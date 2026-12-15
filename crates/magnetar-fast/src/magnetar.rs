//! End-to-End Magnetar RV64I zkVM Prover & Statement-Only Verifier (Construction 3, Paper §5.5).
//!
//! Wires all 7 steps of Magnetar with ONE single `MosaicPCS` commitment (`cm_G`),
//! Diamond–Posen Ring Switching, and ONE single Multilinear `Ligerito` opening at
//! 120-bit provable security using ONLY SHA-256 and proven unique-decoding-radius
//! Reed–Solomon proximity gaps:
//!
//! 1. Pack all committed bit polynomials (`<= 816 bits/cycle <= 1024 bits/cycle`)
//!    zero-copy into `P_G` and commit once (`commit_mosaic`).
//! 2. Virtual Spartan (`s1` 128 F_2 rows + `s2` 64 GF(2^128) rows) + Cross-Step PC Continuity.
//! 3. Register BinaryTwist (`K=64, p=2+1, d=2`) + Register Index-Bit Consistency.
//! 4. RAM BinaryTwist (`K=2^a_ram, p=1, ra=wa, d=a_ram/4`) + RAM Address-Bit Consistency.
//! 5. Shift BinaryRouter (Eq. 5) + Sub-Word Store BinaryRouter (Eq. 6).
//! 6. Batched Bytecode BinaryShout (8 groups, 14 ROM views -> 1 read sumcheck + 1 addr virt).
//! 7. Single `MosaicPCS` opening (`open_mosaic`) proving ALL ~80 accumulated bit claims!

use crate::field::{eq_table, mle_u16_bits, pack16_point_and_scale, ByteBitLut, Gf128};
use crate::ligerito::LigeritoCommitment;
use crate::mosaic::{
    commit_mosaic, open_mosaic, verify_mosaic, warm_up_ring_switch, BitClaim, MosaicError,
    MosaicLayout, MosaicProof,
};
use crate::router::{
    prove_shift_router, prove_store_router, rom_q_hi_val, rom_q_lo_val, rom_q_st_val,
    verify_shift_router, verify_store_router, RouterError, ShiftRouterClaims, ShiftRouterProof,
    StoreRouterClaims, StoreRouterProof,
};
use crate::rv64i::{
    build_dual_cpu_r1cs, cycle_witness_words, BytecodeEntry, CompactTrace, DualCpuR1cs,
    PreprocessedRom, ShiftOp, StoreKind, F_IS_HALT, F_IS_JALR, REG_ADDR_BITS,
};
use crate::transcript::Transcript;
use crate::twist_shout::{
    pack_onehot_into_bytes, prove_addr_bits_consistency, prove_binary_shout, prove_binary_twist,
    split_addr_digits, verify_addr_bits_consistency, verify_binary_shout, verify_binary_twist,
    AddrBitsProof, BinaryShoutProof, BinaryTwistProof, OneHotClaim, ShoutGroup, TwistConfig,
    TwistShoutError,
};
use crate::virtual_spartan::{
    prove_virtual_spartan, verify_virtual_spartan, VirtualSpartanClaims, VirtualSpartanError,
    VirtualSpartanProof,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::time::Instant;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum MagnetarError {
    #[error("invalid trace parameters: {0}")]
    InvalidParams(&'static str),
    #[error(transparent)]
    VirtualSpartan(#[from] VirtualSpartanError),
    #[error(transparent)]
    TwistShout(#[from] TwistShoutError),
    #[error(transparent)]
    Router(#[from] RouterError),
    #[error(transparent)]
    Mosaic(#[from] MosaicError),
}

/// Complete Magnetar RV64I zkVM proof (transparent, post-quantum, standard SHA-256 only).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MagnetarProof {
    pub log_cycles: usize,
    pub commitment: LigeritoCommitment,
    pub virtual_spartan: VirtualSpartanProof,
    pub reg_twist: BinaryTwistProof,
    /// `[rs1_idx, rs2_idx, rd_idx]` bit-MLE evaluations at `(r_reg_idx_bit, r_reg_idx_cyc)`.
    pub reg_idx_evals: [Gf128; 3],
    pub reg_idx_bits_proof: AddrBitsProof,
    pub ram_twist: BinaryTwistProof,
    pub ram_addr_bits_proof: AddrBitsProof,
    pub shift_router: ShiftRouterProof,
    pub store_router: StoreRouterProof,
    pub bytecode_shout: BinaryShoutProof,
    pub mosaic_proof: MosaicProof,
}

impl MagnetarProof {
    /// Serialized proof size in bytes (`bincode`).
    pub fn serialized_size(&self) -> usize {
        bincode::serialized_size(self).unwrap_or(0) as usize
    }
}

/// Detailed per-stage prover timings in milliseconds.
#[derive(Clone, Debug, Default)]
pub struct MagnetarTimings {
    pub pack_ms: f64,
    pub commit_ms: f64,
    pub virtual_spartan_ms: f64,
    pub reg_twist_ms: f64,
    pub ram_twist_ms: f64,
    pub routers_ms: f64,
    pub bytecode_shout_ms: f64,
    pub mosaic_open_ms: f64,
    pub total_ms: f64,
}

/// Round `rom_addr_bits` up to a multiple of 4 (`4, 8, 12, 16`) for 16-way (`c=4`) Shout decomposition.
#[inline]
pub fn padded_bc_addr_bits(rom_addr_bits: usize) -> usize {
    ((rom_addr_bits.max(4) + 3) / 4) * 4
}

/// Canonical MosaicPCS component layout for Magnetar:
/// - `0..8`: 8 Direct CPU segments (`64 * T` bits each)
/// - `8`: `reg_inc` (`64 * T` bits)
/// - `9`: `ram_inc` (`64 * T` bits)
/// - `10..16`: 6 Register Twist one-hot components (`8 * T` bits each)
/// - `16 .. 16 + ram_d`: RAM Twist one-hot components (`16 * T` bits each)
/// - `16 + ram_d .. 16 + ram_d + bc_d`: Bytecode Shout one-hot components (`16 * T` bits each)
/// Maximum supported `log_cycles` (prevents shift overflows and guarantees `Ligerito` stays within `2^30` rows).
pub const MAX_LOG_CYCLES: usize = 28;

pub fn magnetar_mosaic_layout(
    log_cycles: usize,
    ram_addr_bits: usize,
    bc_addr_bits: usize,
) -> Result<MosaicLayout, MagnetarError> {
    if log_cycles < 4 || log_cycles > MAX_LOG_CYCLES {
        return Err(MagnetarError::InvalidParams(
            "log_cycles must be in 4..=28",
        ));
    }
    if ram_addr_bits == 0 || ram_addr_bits > 16 || ram_addr_bits % 4 != 0 {
        return Err(MagnetarError::InvalidParams(
            "ram_addr_bits must be a multiple of 4 in 4..=16",
        ));
    }
    if bc_addr_bits == 0 || bc_addr_bits > 16 || bc_addr_bits % 4 != 0 {
        return Err(MagnetarError::InvalidParams(
            "bc_addr_bits must be a multiple of 4 in 4..=16",
        ));
    }
    let ram_d = ram_addr_bits / 4;
    let bc_d = bc_addr_bits / 4;

    let mut log_bits = Vec::with_capacity(16 + ram_d + bc_d);
    for _ in 0..10 {
        log_bits.push(log_cycles + 6); // 8 direct segs + reg_inc + ram_inc
    }
    for _ in 0..6 {
        log_bits.push(log_cycles + 3); // 6 reg one-hot components (W = 8)
    }
    for _ in 0..ram_d {
        log_bits.push(log_cycles + 4); // RAM one-hot components (W = 16)
    }
    for _ in 0..bc_d {
        log_bits.push(log_cycles + 4); // Bytecode one-hot components (W = 16)
    }
    Ok(MosaicLayout::from_log_bits(&log_bits)?)
}

/// Deterministic SHA-256 digest of the public `PreprocessedRom`.
fn rom_digest(rom: &PreprocessedRom) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"magnetar-rom-v1");
    h.update(rom.rom_base.to_le_bytes());
    h.update(rom.ram_base.to_le_bytes());
    h.update((rom.ram_addr_bits as u64).to_le_bytes());
    h.update(rom.entry_mpc.to_le_bytes());
    h.update(rom.halt_mpc.to_le_bytes());
    h.update(rom.trap_mpc.to_le_bytes());
    h.update((rom.entries.len() as u64).to_le_bytes());
    for e in &rom.entries {
        h.update(e.meta_word().to_le_bytes());
        h.update(e.imm.to_le_bytes());
        h.update(e.flags.to_le_bytes());
        h.update([e.rs1, e.rs2, e.rd, e.shift_op as u8, e.shift_amt, e.store_kind as u8]);
    }
    h.finalize().into()
}

/// Deterministic SHA-256 digest of the public initial RAM (sparse non-zero encoding).
fn initial_ram_digest(initial_ram: &[u64]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"magnetar-init-ram-v1");
    h.update((initial_ram.len() as u64).to_le_bytes());
    for (idx, &w) in initial_ram.iter().enumerate() {
        if w != 0 {
            h.update((idx as u64).to_le_bytes());
            h.update(w.to_le_bytes());
        }
    }
    h.finalize().into()
}

/// Initialize the Fiat–Shamir transcript with the public statement.
fn init_magnetar_transcript(
    rom: &PreprocessedRom,
    initial_ram: &[u64],
    log_cycles: usize,
    bc_addr_bits: usize,
) -> Transcript {
    let mut t = Transcript::new(b"magnetar-rv64i-v1");
    t.absorb_bytes(b"rom-digest", &rom_digest(rom));
    t.absorb_bytes(b"init-ram-digest", &initial_ram_digest(initial_ram));
    t.absorb_u64(b"log-cycles", log_cycles as u64);
    t.absorb_u64(b"bc-addr-bits", bc_addr_bits as u64);
    t
}

/// Helper: push a 64-bit word claim `(r_bit[0..6], r_j)` into `mosaic_claims`.
fn push_word_claim(claims: &mut Vec<BitClaim>, comp_id: usize, r_bit: &[Gf128], r_j: &[Gf128], value: Gf128) {
    let mut pt = Vec::with_capacity(r_bit.len() + r_j.len());
    pt.extend_from_slice(r_bit);
    pt.extend_from_slice(r_j);
    claims.push(BitClaim {
        comp_id,
        point: pt,
        value,
    });
}

/// Helper: push one-hot claims mapped to `base_comp_id + cl.comp_idx`.
fn push_onehot_claims(claims: &mut Vec<BitClaim>, base_comp_id: usize, oh: &[OneHotClaim]) {
    for cl in oh {
        let mut pt = Vec::with_capacity(cl.r_u.len() + cl.r_j.len());
        pt.extend_from_slice(&cl.r_u);
        pt.extend_from_slice(&cl.r_j);
        claims.push(BitClaim {
            comp_id: base_comp_id + cl.comp_idx,
            point: pt,
            value: cl.value,
        });
    }
}

/// Canonical ROM entry for index `k in 0..(1 << bc_addr_bits)`.
#[inline]
fn rom_entry_padded(rom: &PreprocessedRom, k: usize) -> BytecodeEntry {
    if k < rom.entries.len() {
        rom.entries[k]
    } else {
        BytecodeEntry {
            micro_pc: k as u16,
            fallthrough_mpc: rom.halt_mpc,
            branch_mpc: 0,
            arch_pc_word: 0,
            is_first_uop: false,
            rs1: 0,
            rs2: 0,
            rd: 0,
            imm: 0,
            flags: 1u32 << F_IS_HALT,
            shift_op: ShiftOp::None,
            shift_amt: 0,
            store_kind: StoreKind::None,
        }
    }
}

/// Build the 8 batched `ShoutGroup`s deterministically from the public `rom` and
/// claims produced by Steps 2, 3, and 5 (identical on Prover and Verifier!).
fn build_shout_groups(
    rom: &PreprocessedRom,
    bc_addr_bits: usize,
    log_cycles: usize,
    vs: &VirtualSpartanClaims,
    r_reg_idx_bit: &[Gf128],
    r_reg_idx_cyc: &[Gf128],
    reg_idx_evals: &[Gf128; 3],
    sh: &ShiftRouterClaims,
    st: &StoreRouterClaims,
    transcript: &mut Transcript,
) -> Vec<ShoutGroup> {
    let k_rom = 1usize << bc_addr_bits;
    let g0 = transcript.challenge_gf128();
    let g2 = transcript.challenge_gf128();
    let g5 = transcript.challenge_gf128();
    let g6 = transcript.challenge_gf128();

    let eq6 = eq_table(&vs.r_bit);
    let lut6 = ByteBitLut::from_weights(&eq6);
    let eq5 = eq_table(&vs.r_bit[0..5]);
    let eq3 = eq_table(r_reg_idx_bit);
    let (r_p16, _) = pack16_point_and_scale();
    let eq_hlo = eq_table(&sh.r_hlo);
    let eq_hhi = eq_table(&sh.r_hhi);
    let eq_hst = eq_table(&st.r_h);

    let eval_u32_eq5 = |v: u32| -> Gf128 {
        let mut acc = Gf128::ZERO;
        let mut m = v;
        while m != 0 {
            let b = m.trailing_zeros() as usize;
            m &= m - 1;
            acc += eq5[b];
        }
        acc
    };
    let eval_u8_eq3 = |v: u8| -> Gf128 {
        let mut acc = Gf128::ZERO;
        for b in 0..REG_ADDR_BITS {
            if ((v >> b) & 1) != 0 {
                acc += eq3[b];
            }
        }
        acc
    };

    let mut t0 = Vec::with_capacity(k_rom);
    let mut t1 = Vec::with_capacity(k_rom);
    let mut t2 = Vec::with_capacity(k_rom);
    let mut t34 = Vec::with_capacity(k_rom);
    let mut t5 = Vec::with_capacity(k_rom);
    let mut t6 = Vec::with_capacity(k_rom);
    let mut t7 = Vec::with_capacity(k_rom);

    let g0_2 = g0.square();
    let g5_2 = g5.square();

    for k in 0..k_rom {
        let e = rom_entry_padded(rom, k);
        let meta = e.meta_word();
        t0.push(lut6.eval_u64(e.imm) + g0 * lut6.eval_u64(meta) + g0_2 * eval_u32_eq5(e.flags));
        t1.push(Gf128::from_bool(((e.flags >> F_IS_JALR) & 1) != 0));
        t2.push(
            mle_u16_bits(e.micro_pc, &r_p16)
                + g2 * mle_u16_bits((meta >> 48) as u16, &r_p16),
        );
        t34.push(mle_u16_bits(e.micro_pc, &vs.r_boundary_bit));
        t5.push(eval_u8_eq3(e.rs1) + g5 * eval_u8_eq3(e.rs2) + g5_2 * eval_u8_eq3(e.rd));
        t6.push(
            rom_q_lo_val(e.shift_op, e.shift_amt, &eq_hlo)
                + g6 * rom_q_hi_val(e.shift_op, e.shift_amt, &eq_hhi),
        );
        t7.push(rom_q_st_val(e.store_kind, &eq_hst));
    }

    vec![
        ShoutGroup {
            r_j: vs.r_cyc.clone(),
            val_table: t0,
            claim: vs.bc_imm + g0 * vs.bc_meta + g0_2 * vs.bc_flags,
        },
        ShoutGroup {
            r_j: vs.r_pc.clone(),
            val_table: t1,
            claim: vs.pc_is_jalr_claim,
        },
        ShoutGroup {
            r_j: vs.r_sh.clone(),
            val_table: t2,
            claim: vs.sh_micro_pc_claim + g2 * vs.sh_arch_first_claim,
        },
        ShoutGroup {
            r_j: vec![Gf128::ZERO; log_cycles],
            val_table: t34.clone(),
            claim: vs.init_mpc_claim,
        },
        ShoutGroup {
            r_j: vec![Gf128::ONE; log_cycles],
            val_table: t34,
            claim: vs.final_mpc_claim,
        },
        ShoutGroup {
            r_j: r_reg_idx_cyc.to_vec(),
            val_table: t5,
            claim: reg_idx_evals[0] + g5 * reg_idx_evals[1] + g5_2 * reg_idx_evals[2],
        },
        ShoutGroup {
            r_j: sh.r_shift_cyc.clone(),
            val_table: t6,
            claim: sh.q_lo_claim + g6 * sh.q_hi_claim,
        },
        ShoutGroup {
            r_j: st.r_st_cyc_out.clone(),
            val_table: t7,
            claim: st.q_st_claim,
        },
    ]
}

/// End-to-end Magnetar RV64I Prover (Construction 3, Paper §5.5)!
///
/// Consumes `trace` so its memory (~56 B/cycle) is freed BEFORE `open_mosaic`,
/// minimizing peak RSS at large trace lengths (`2^20`–`2^22`)!
pub fn prove_magnetar(
    rom: &PreprocessedRom,
    trace: CompactTrace,
    r1cs: Option<&DualCpuR1cs>,
) -> Result<(MagnetarProof, MagnetarTimings), MagnetarError> {
    warm_up_ring_switch();
    let t_total = Instant::now();
    let mut timings = MagnetarTimings::default();

    let n = trace.log_cycles;
    let t = trace.num_cycles;
    let ram_addr_bits = rom.ram_addr_bits;
    let bc_addr_bits = padded_bc_addr_bits(rom.rom_addr_bits);
    let ram_d = ram_addr_bits / 4;
    let bc_d = bc_addr_bits / 4;

    let layout = magnetar_mosaic_layout(n, ram_addr_bits, bc_addr_bits)?;
    let owned_r1cs;
    let r1cs = match r1cs {
        Some(r) => r,
        None => {
            owned_r1cs = build_dual_cpu_r1cs(rom.rom_base, rom.ram_base);
            &owned_r1cs
        }
    };

    let mut transcript = init_magnetar_transcript(rom, &trace.initial_ram, n, bc_addr_bits);

    // =========================================================================
    // Step 1: Pack ALL committed bit polynomials directly into ONE `P_G` & Commit!
    // =========================================================================
    let t_pack = Instant::now();
    let mut packed_g = vec![Gf128::ZERO; layout.packed_len()];

    // Pack the 8 Direct CPU segments (`0..8`) + `reg_inc` (`8`) + `ram_inc` (`9`) in parallel!
    // Split `packed_g` into disjoint component slices via unsafe pointer wrapper (each component
    // occupies a strictly disjoint `[word_offset .. word_offset + word_len]` interval!).
    #[derive(Clone, Copy)]
    struct MutPtr(*mut Gf128);
    unsafe impl Send for MutPtr {}
    unsafe impl Sync for MutPtr {}

    let base_ptr = MutPtr(packed_g.as_mut_ptr());
    let seg_offsets: [usize; 8] = core::array::from_fn(|s| layout.components[s].word_offset);

    // Compute & write all 8 direct segments directly into `packed_g` in parallel chunks!
    let chunk_sz = 1024usize.min(t);
    let num_chunks = t / chunk_sz;
    (0..num_chunks).into_par_iter().for_each(|cid| {
        let start = cid * chunk_sz;
        let ptr = &base_ptr;
        unsafe {
            let mut seg_ptrs = [core::ptr::null_mut::<u64>(); 8];
            for s in 0..8 {
                seg_ptrs[s] = (ptr.0.add(seg_offsets[s]) as *mut u64).add(start);
            }
            for k in 0..chunk_sz {
                let w = cycle_witness_words(rom, &trace, start + k);
                for s in 0..8 {
                    *seg_ptrs[s].add(k) = w[s];
                }
            }
        }
    });

    // Copy `reg_inc` (comp 8) and `ram_inc` (comp 9) directly into `packed_g`
    {
        let s8 = &layout.components[8];
        let dst8: &mut [u64] =
            bytemuck::cast_slice_mut(&mut packed_g[s8.word_offset..s8.word_offset + s8.word_len()]);
        dst8.copy_from_slice(&trace.reg_inc);
        let s9 = &layout.components[9];
        let dst9: &mut [u64] =
            bytemuck::cast_slice_mut(&mut packed_g[s9.word_offset..s9.word_offset + s9.word_len()]);
        dst9.copy_from_slice(&trace.ram_inc);
    }

    // Pack Register one-hot components (`10..16`, `c = 3`, `W = 8` -> 1 byte/cycle each)
    let mut ra1_u16 = vec![0u16; t];
    let mut ra2_u16 = vec![0u16; t];
    let mut wa_reg_u16 = vec![0u16; t];
    (
        ra1_u16.par_chunks_mut(1024),
        ra2_u16.par_chunks_mut(1024),
        wa_reg_u16.par_chunks_mut(1024),
        trace.mpc.par_chunks(1024),
    )
        .into_par_iter()
        .for_each(|(c1, c2, cw, cmpc)| {
            for k in 0..cmpc.len() {
                let e = &rom.entries[cmpc[k] as usize];
                c1[k] = e.rs1 as u16;
                c2[k] = e.rs2 as u16;
                cw[k] = e.rd as u16;
            }
        });
    let mut reg_digits = split_addr_digits(&ra1_u16, 2, 3);
    reg_digits.extend(split_addr_digits(&ra2_u16, 2, 3));
    reg_digits.extend(split_addr_digits(&wa_reg_u16, 2, 3));
    for (i, dig) in reg_digits.iter().enumerate() {
        let spec = &layout.components[10 + i];
        let dst: &mut [u8] = bytemuck::cast_slice_mut(
            &mut packed_g[spec.word_offset..spec.word_offset + spec.word_len()],
        );
        pack_onehot_into_bytes(dig, 3, dst);
    }

    // Pack RAM one-hot components (`16..16+ram_d`, `c = 4`, `W = 16` -> 2 bytes/cycle each)
    let ram_digits = split_addr_digits(&trace.ram_addr, ram_d, 4);
    for (i, dig) in ram_digits.iter().enumerate() {
        let spec = &layout.components[16 + i];
        let dst: &mut [u8] = bytemuck::cast_slice_mut(
            &mut packed_g[spec.word_offset..spec.word_offset + spec.word_len()],
        );
        pack_onehot_into_bytes(dig, 4, dst);
    }

    // Pack Bytecode one-hot components (`16+ram_d..16+ram_d+bc_d`, `c = 4`, `W = 16`)
    let bc_digits = split_addr_digits(&trace.mpc, bc_d, 4);
    for (i, dig) in bc_digits.iter().enumerate() {
        let spec = &layout.components[16 + ram_d + i];
        let dst: &mut [u8] = bytemuck::cast_slice_mut(
            &mut packed_g[spec.word_offset..spec.word_offset + spec.word_len()],
        );
        pack_onehot_into_bytes(dig, 4, dst);
    }
    timings.pack_ms = t_pack.elapsed().as_secs_f64() * 1e3;

    // Single Ligerito commitment over `P_G`!
    let t_commit = Instant::now();
    let committed = commit_mosaic(layout.clone(), packed_g)?;
    let commitment = committed.commitment().clone();
    transcript.absorb_bytes(b"mosaic-root", &commitment.root);
    timings.commit_ms = t_commit.elapsed().as_secs_f64() * 1e3;

    // Zero-copy borrow of the 8 Direct CPU segments directly out of `committed.packed`!
    let direct_segs: [&[u64]; 8] = core::array::from_fn(|s| {
        let spec = &layout.components[s];
        bytemuck::cast_slice(&committed.packed[spec.word_offset..spec.word_offset + spec.word_len()])
    });

    let mut mosaic_claims: Vec<BitClaim> = Vec::with_capacity(96);

    // =========================================================================
    // Step 2: Virtual Spartan (Dual SIMD R1CS) + Cross-Step PC Continuity
    // =========================================================================
    let t_vs = Instant::now();
    let (vs_proof, vs_claims) =
        prove_virtual_spartan(rom, &trace, &direct_segs, r1cs, &mut transcript);
    for s in 0..8 {
        push_word_claim(
            &mut mosaic_claims,
            s,
            &vs_claims.r_bit,
            &vs_claims.r_cyc,
            vs_claims.direct_seg_evals[s],
        );
    }
    let (r_p16, _) = pack16_point_and_scale();
    let mut pt_next_mpc = r_p16.to_vec();
    pt_next_mpc.push(Gf128::ZERO);
    pt_next_mpc.push(Gf128::ZERO);
    push_word_claim(
        &mut mosaic_claims,
        7,
        &pt_next_mpc,
        &vs_claims.r_pc,
        vs_claims.ctrl_next_mpc_claim,
    );
    let mut pt_jalr_tgt = r_p16.to_vec();
    pt_jalr_tgt.push(Gf128::ONE);
    pt_jalr_tgt.push(Gf128::ZERO);
    push_word_claim(
        &mut mosaic_claims,
        7,
        &pt_jalr_tgt,
        &vs_claims.r_pc,
        vs_claims.ctrl_jalr_tgt_claim,
    );
    timings.virtual_spartan_ms = t_vs.elapsed().as_secs_f64() * 1e3;

    // =========================================================================
    // Step 3: Register BinaryTwist + Register Index-Bit Consistency
    // =========================================================================
    let t_reg = Instant::now();
    let reg_cfg = TwistConfig {
        addr_bits: REG_ADDR_BITS,
        d: 2,
        c_bits: 3,
        num_addr_ports: 3,
        has_write_val_claim: true,
    };
    let reg_wa_old: Vec<u64> = trace
        .rd_val
        .par_iter()
        .zip(trace.reg_inc.par_iter())
        .map(|(&rd, &inc)| rd ^ inc)
        .collect();
    let reg_drefs: Vec<&[u8]> = reg_digits.iter().map(|v| v.as_slice()).collect();
    let (reg_twist_proof, reg_twist_claims) = prove_binary_twist(
        reg_cfg,
        &[&ra1_u16, &ra2_u16, &wa_reg_u16],
        &reg_drefs,
        &[&trace.rs1_val, &trace.rs2_val],
        &reg_wa_old,
        &trace.reg_inc,
        &[],
        &vs_claims.r_bit,
        &vs_claims.r_cyc,
        &[vs_claims.reg_rs1, vs_claims.reg_rs2, vs_claims.reg_rd],
        &mut transcript,
    );
    drop(reg_wa_old);
    push_onehot_claims(&mut mosaic_claims, 10, &reg_twist_claims.onehot_claims);
    for cl in &reg_twist_claims.inc_claims {
        push_word_claim(&mut mosaic_claims, 8, &cl.r_bit, &cl.r_j, cl.value);
    }

    // Bind Reg Twist's `(ra1, ra2, wa)` to Bytecode Shout's `(rs1, rs2, rd)`!
    let r_reg_idx_bit = transcript.challenge_vec(3);
    let r_reg_idx_cyc = transcript.challenge_vec(n);
    let eq_idx_b = eq_table(&r_reg_idx_bit);
    let eq_idx_c = eq_table(&r_reg_idx_cyc);
    let eval_reg_idx = |addrs: &[u16]| -> Gf128 {
        let mut bit_sums = [Gf128::ZERO; 6];
        let sums = (0..t)
            .into_par_iter()
            .fold(
                || [Gf128::ZERO; 6],
                |mut acc, j| {
                    let a = addrs[j];
                    let w = eq_idx_c[j];
                    for b in 0..6 {
                        if ((a >> b) & 1) != 0 {
                            acc[b] += w;
                        }
                    }
                    acc
                },
            )
            .reduce(
                || [Gf128::ZERO; 6],
                |mut a, b| {
                    for i in 0..6 {
                        a[i] += b[i];
                    }
                    a
                },
            );
        bit_sums.copy_from_slice(&sums);
        let mut out = Gf128::ZERO;
        for b in 0..6 {
            out += eq_idx_b[b] * bit_sums[b];
        }
        out
    };
    let reg_idx_evals = [
        eval_reg_idx(&ra1_u16),
        eval_reg_idx(&ra2_u16),
        eval_reg_idx(&wa_reg_u16),
    ];
    drop(eq_idx_c);
    transcript.absorb_gf128_slice(b"reg-idx-evals", &reg_idx_evals);
    let reg_idx_eta = transcript.challenge_gf128();

    let (reg_idx_bits_proof, reg_idx_oh_claims) = prove_addr_bits_consistency(
        &reg_drefs,
        3,
        2,
        3,
        REG_ADDR_BITS,
        &r_reg_idx_bit,
        &r_reg_idx_cyc,
        &[Gf128::ONE, reg_idx_eta, reg_idx_eta.square()],
        &mut transcript,
    );
    push_onehot_claims(&mut mosaic_claims, 10, &reg_idx_oh_claims);
    drop(ra1_u16);
    drop(ra2_u16);
    drop(wa_reg_u16);
    drop(reg_digits);
    timings.reg_twist_ms = t_reg.elapsed().as_secs_f64() * 1e3;

    // =========================================================================
    // Step 4: RAM BinaryTwist + RAM Address-Bit Consistency
    // =========================================================================
    let t_ram = Instant::now();
    let ram_cfg = TwistConfig {
        addr_bits: ram_addr_bits,
        d: ram_d,
        c_bits: 4,
        num_addr_ports: 1,
        has_write_val_claim: false,
    };
    let ram_drefs: Vec<&[u8]> = ram_digits.iter().map(|v| v.as_slice()).collect();
    let (ram_twist_proof, ram_twist_claims) = prove_binary_twist(
        ram_cfg,
        &[&trace.ram_addr],
        &ram_drefs,
        &[],
        &trace.ram_old,
        &trace.ram_inc,
        &trace.initial_ram,
        &vs_claims.r_bit,
        &vs_claims.r_cyc,
        &[vs_claims.ram_old],
        &mut transcript,
    );
    push_onehot_claims(&mut mosaic_claims, 16, &ram_twist_claims.onehot_claims);
    for cl in &ram_twist_claims.inc_claims {
        push_word_claim(&mut mosaic_claims, 9, &cl.r_bit, &cl.r_j, cl.value);
    }

    let (ram_addr_bits_proof, ram_ab_claims) = prove_addr_bits_consistency(
        &ram_drefs,
        1,
        ram_d,
        4,
        ram_addr_bits,
        &vs_claims.r_bit[0..4],
        &vs_claims.r_cyc,
        &[Gf128::ONE],
        &mut transcript,
    );
    push_onehot_claims(&mut mosaic_claims, 16, &ram_ab_claims);
    drop(ram_digits);
    timings.ram_twist_ms = t_ram.elapsed().as_secs_f64() * 1e3;

    // =========================================================================
    // Step 5: Shift BinaryRouter + Sub-Word Store BinaryRouter
    // =========================================================================
    let t_rt = Instant::now();
    let (shift_router_proof, shift_claims) = prove_shift_router(
        rom,
        &trace.mpc,
        direct_segs[0],
        &vs_claims.r_bit,
        &vs_claims.r_cyc,
        &mut transcript,
    );
    push_word_claim(
        &mut mosaic_claims,
        0,
        &shift_claims.r_u,
        &shift_claims.r_shift_cyc,
        shift_claims.alu_a_claim,
    );

    let (store_router_proof, store_claims) = prove_store_router(
        rom,
        &trace.mpc,
        &trace.ram_inc,
        direct_segs[4],
        direct_segs[5],
        direct_segs[6],
        &mut transcript,
    );
    push_word_claim(
        &mut mosaic_claims,
        9,
        &store_claims.r_st_bit,
        &store_claims.r_st_cyc,
        store_claims.inc_ram_claim,
    );
    push_word_claim(
        &mut mosaic_claims,
        4,
        &store_claims.r_u,
        &store_claims.r_st_cyc_out,
        store_claims.mem_old_claim,
    );
    push_word_claim(
        &mut mosaic_claims,
        5,
        &store_claims.r_u,
        &store_claims.r_st_cyc_out,
        store_claims.rs2_claim,
    );
    for k in 0..3 {
        let bits6: Vec<Gf128> = (0..6)
            .map(|b| Gf128::from_bool((((56 + k) >> b) & 1) != 0))
            .collect();
        push_word_claim(
            &mut mosaic_claims,
            6,
            &bits6,
            &store_claims.r_st_cyc_out,
            store_claims.low_addr_bit_claims[k],
        );
    }
    timings.routers_ms = t_rt.elapsed().as_secs_f64() * 1e3;

    // =========================================================================
    // Step 6: Batched Bytecode BinaryShout (8 groups, 14 ROM views!)
    // =========================================================================
    let t_sh = Instant::now();
    let shout_groups = build_shout_groups(
        rom,
        bc_addr_bits,
        n,
        &vs_claims,
        &r_reg_idx_bit,
        &r_reg_idx_cyc,
        &reg_idx_evals,
        &shift_claims,
        &store_claims,
        &mut transcript,
    );
    let bc_drefs: Vec<&[u8]> = bc_digits.iter().map(|v| v.as_slice()).collect();
    let (bytecode_shout_proof, bc_claims) = prove_binary_shout(
        &trace.mpc,
        &bc_drefs,
        bc_addr_bits,
        4,
        &shout_groups,
        &mut transcript,
    );
    push_onehot_claims(&mut mosaic_claims, 16 + ram_d, &bc_claims);
    drop(bc_digits);
    // Drop `trace` (~234 MiB at 2^22!) BEFORE `open_mosaic` to keep peak RSS minimal!
    drop(trace);
    timings.bytecode_shout_ms = t_sh.elapsed().as_secs_f64() * 1e3;

    // =========================================================================
    // Step 7: Single MosaicPCS Opening (Lift + Batch + Ring Switch + ONE Ligerito Open!)
    // =========================================================================
    let t_open = Instant::now();
    let mosaic_proof = open_mosaic(committed, &mosaic_claims, &mut transcript)?;
    timings.mosaic_open_ms = t_open.elapsed().as_secs_f64() * 1e3;
    timings.total_ms = t_total.elapsed().as_secs_f64() * 1e3;

    let proof = MagnetarProof {
        log_cycles: n,
        commitment,
        virtual_spartan: vs_proof,
        reg_twist: reg_twist_proof,
        reg_idx_evals,
        reg_idx_bits_proof,
        ram_twist: ram_twist_proof,
        ram_addr_bits_proof,
        shift_router: shift_router_proof,
        store_router: store_router_proof,
        bytecode_shout: bytecode_shout_proof,
        mosaic_proof,
    };
    Ok((proof, timings))
}

/// Statement-Only Magnetar RV64I Verifier (Paper §5.5)!
///
/// Takes ONLY the public preprocessed ROM, public initial RAM, and `MagnetarProof`.
/// Touches ZERO witness or execution trace!
pub fn verify_magnetar(
    rom: &PreprocessedRom,
    initial_ram: &[u64],
    proof: &MagnetarProof,
    r1cs: Option<&DualCpuR1cs>,
) -> Result<(), MagnetarError> {
    warm_up_ring_switch();
    rom.validate().map_err(MagnetarError::InvalidParams)?;
    let n = proof.log_cycles;
    let ram_addr_bits = rom.ram_addr_bits;
    if initial_ram.len() > (1usize << ram_addr_bits) {
        return Err(MagnetarError::InvalidParams(
            "initial_ram length exceeds 2^ram_addr_bits",
        ));
    }
    let bc_addr_bits = padded_bc_addr_bits(rom.rom_addr_bits);
    let ram_d = ram_addr_bits / 4;
    let bc_d = bc_addr_bits / 4;

    let layout = magnetar_mosaic_layout(n, ram_addr_bits, bc_addr_bits)?;
    if proof.commitment.log_size != layout.packed_log_len {
        return Err(MagnetarError::InvalidParams(
            "commitment log_size does not match layout",
        ));
    }
    let mut transcript = init_magnetar_transcript(rom, initial_ram, n, bc_addr_bits);
    transcript.absorb_bytes(b"mosaic-root", &proof.commitment.root);

    let mut mosaic_claims: Vec<BitClaim> = Vec::with_capacity(96);

    // Step 2: Virtual Spartan + Cross-Step PC Continuity
    let vs_claims = verify_virtual_spartan(
        rom.rom_base,
        rom.ram_base,
        rom.entry_mpc,
        rom.halt_mpc,
        n,
        r1cs,
        &proof.virtual_spartan,
        &mut transcript,
    )?;
    for s in 0..8 {
        push_word_claim(
            &mut mosaic_claims,
            s,
            &vs_claims.r_bit,
            &vs_claims.r_cyc,
            vs_claims.direct_seg_evals[s],
        );
    }
    let (r_p16, _) = pack16_point_and_scale();
    let mut pt_next_mpc = r_p16.to_vec();
    pt_next_mpc.push(Gf128::ZERO);
    pt_next_mpc.push(Gf128::ZERO);
    push_word_claim(
        &mut mosaic_claims,
        7,
        &pt_next_mpc,
        &vs_claims.r_pc,
        vs_claims.ctrl_next_mpc_claim,
    );
    let mut pt_jalr_tgt = r_p16.to_vec();
    pt_jalr_tgt.push(Gf128::ONE);
    pt_jalr_tgt.push(Gf128::ZERO);
    push_word_claim(
        &mut mosaic_claims,
        7,
        &pt_jalr_tgt,
        &vs_claims.r_pc,
        vs_claims.ctrl_jalr_tgt_claim,
    );

    // Step 3: Register BinaryTwist + Register Index-Bit Consistency
    let reg_cfg = TwistConfig {
        addr_bits: REG_ADDR_BITS,
        d: 2,
        c_bits: 3,
        num_addr_ports: 3,
        has_write_val_claim: true,
    };
    let reg_twist_claims = verify_binary_twist(
        reg_cfg,
        &[],
        &vs_claims.r_bit,
        &vs_claims.r_cyc,
        &[vs_claims.reg_rs1, vs_claims.reg_rs2, vs_claims.reg_rd],
        &proof.reg_twist,
        &mut transcript,
    )?;
    push_onehot_claims(&mut mosaic_claims, 10, &reg_twist_claims.onehot_claims);
    for cl in &reg_twist_claims.inc_claims {
        push_word_claim(&mut mosaic_claims, 8, &cl.r_bit, &cl.r_j, cl.value);
    }

    let r_reg_idx_bit = transcript.challenge_vec(3);
    let r_reg_idx_cyc = transcript.challenge_vec(n);
    transcript.absorb_gf128_slice(b"reg-idx-evals", &proof.reg_idx_evals);
    let reg_idx_eta = transcript.challenge_gf128();
    let reg_idx_comb = proof.reg_idx_evals[0]
        + reg_idx_eta * proof.reg_idx_evals[1]
        + reg_idx_eta.square() * proof.reg_idx_evals[2];
    let reg_idx_oh_claims = verify_addr_bits_consistency(
        3,
        2,
        3,
        REG_ADDR_BITS,
        &r_reg_idx_bit,
        &r_reg_idx_cyc,
        &[Gf128::ONE, reg_idx_eta, reg_idx_eta.square()],
        reg_idx_comb,
        &proof.reg_idx_bits_proof,
        &mut transcript,
    )?;
    push_onehot_claims(&mut mosaic_claims, 10, &reg_idx_oh_claims);

    // Step 4: RAM BinaryTwist + RAM Address-Bit Consistency
    let ram_cfg = TwistConfig {
        addr_bits: ram_addr_bits,
        d: ram_d,
        c_bits: 4,
        num_addr_ports: 1,
        has_write_val_claim: false,
    };
    let ram_twist_claims = verify_binary_twist(
        ram_cfg,
        initial_ram,
        &vs_claims.r_bit,
        &vs_claims.r_cyc,
        &[vs_claims.ram_old],
        &proof.ram_twist,
        &mut transcript,
    )?;
    push_onehot_claims(&mut mosaic_claims, 16, &ram_twist_claims.onehot_claims);
    for cl in &ram_twist_claims.inc_claims {
        push_word_claim(&mut mosaic_claims, 9, &cl.r_bit, &cl.r_j, cl.value);
    }

    let ram_ab_claims = verify_addr_bits_consistency(
        1,
        ram_d,
        4,
        ram_addr_bits,
        &vs_claims.r_bit[0..4],
        &vs_claims.r_cyc,
        &[Gf128::ONE],
        vs_claims.ram_addr,
        &proof.ram_addr_bits_proof,
        &mut transcript,
    )?;
    push_onehot_claims(&mut mosaic_claims, 16, &ram_ab_claims);

    // Step 5: Shift & Store BinaryRouters
    let shift_claims = verify_shift_router(
        &vs_claims.r_bit,
        &vs_claims.r_cyc,
        vs_claims.shift_out,
        &proof.shift_router,
        &mut transcript,
    )?;
    push_word_claim(
        &mut mosaic_claims,
        0,
        &shift_claims.r_u,
        &shift_claims.r_shift_cyc,
        shift_claims.alu_a_claim,
    );

    let store_claims = verify_store_router(n, &proof.store_router, &mut transcript)?;
    push_word_claim(
        &mut mosaic_claims,
        9,
        &store_claims.r_st_bit,
        &store_claims.r_st_cyc,
        store_claims.inc_ram_claim,
    );
    push_word_claim(
        &mut mosaic_claims,
        4,
        &store_claims.r_u,
        &store_claims.r_st_cyc_out,
        store_claims.mem_old_claim,
    );
    push_word_claim(
        &mut mosaic_claims,
        5,
        &store_claims.r_u,
        &store_claims.r_st_cyc_out,
        store_claims.rs2_claim,
    );
    for k in 0..3 {
        let bits6: Vec<Gf128> = (0..6)
            .map(|b| Gf128::from_bool((((56 + k) >> b) & 1) != 0))
            .collect();
        push_word_claim(
            &mut mosaic_claims,
            6,
            &bits6,
            &store_claims.r_st_cyc_out,
            store_claims.low_addr_bit_claims[k],
        );
    }

    // Step 6: Batched Bytecode BinaryShout
    let shout_groups = build_shout_groups(
        rom,
        bc_addr_bits,
        n,
        &vs_claims,
        &r_reg_idx_bit,
        &r_reg_idx_cyc,
        &proof.reg_idx_evals,
        &shift_claims,
        &store_claims,
        &mut transcript,
    );
    let bc_claims = verify_binary_shout(
        bc_addr_bits,
        bc_d,
        4,
        n,
        &shout_groups,
        &proof.bytecode_shout,
        &mut transcript,
    )?;
    push_onehot_claims(&mut mosaic_claims, 16 + ram_d, &bc_claims);

    // Step 7: Single MosaicPCS Opening Verification
    verify_mosaic(
        &layout,
        &proof.commitment,
        &mosaic_claims,
        &proof.mosaic_proof,
        &mut transcript,
    )?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rv64i::{execute_compact, preprocess_rv64i};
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

    #[test]
    fn magnetar_end_to_end_full_rv64i_prove_verify_and_tamper() {
        let ram_base = 0x1000_0000u64;
        let rom_base = 0x1000u64;
        let prog = vec![
            // Setup base address x10 = 0x1000_0000, read initial RAM word 0!
            enc(Op::Lui, 10, 0, 0, 0x1000_0000, 0),
            enc(Op::Ld, 1, 10, 0, 0, 0),       // x1 = init_ram[0] = 0x12345678
            enc(Op::Addi, 2, 0, 0, 17, 0),
            enc(Op::Add, 3, 1, 2, 0, 0),
            enc(Op::Sub, 4, 3, 1, 0, 0),       // 17
            enc(Op::Addiw, 5, 4, 0, -50, 0),   // -33
            enc(Op::And, 6, 1, 5, 0, 0),
            enc(Op::Or, 7, 1, 5, 0, 0),
            enc(Op::Xor, 8, 6, 7, 0, 0),
            enc(Op::Slli, 9, 2, 0, 0, 5),
            enc(Op::Sll, 11, 2, 4, 0, 0),      // 6-uop register shift!
            enc(Op::Sraw, 12, 5, 2, 0, 0),     // 8-uop 32-bit arith shift!
            // Sub-word stores + loads
            enc(Op::Sd, 0, 10, 3, 8, 0),
            enc(Op::Sb, 0, 10, 2, 11, 0),
            enc(Op::Sh, 0, 10, 4, 12, 0),
            enc(Op::Sw, 0, 10, 8, 16, 0),
            enc(Op::Lb, 13, 10, 0, 11, 0),
            enc(Op::Lhu, 14, 10, 0, 12, 0),
            enc(Op::Lw, 15, 10, 0, 16, 0),
            // Loop + JAL + 2-uop JALR + 1-uop JALR
            enc(Op::Addi, 16, 0, 0, 4, 0),
            enc(Op::Addi, 16, 16, 0, -1, 0),
            enc(Op::Bne, 0, 16, 0, -4, 0),
            enc(Op::Jal, 20, 0, 0, 8, 0),
            enc(Op::Addi, 30, 0, 0, 999, 0),
            enc(Op::Auipc, 31, 0, 0, 0, 0),
            enc(Op::Jalr, 31, 31, 0, 12, 0),
            enc(Op::Ecall, 0, 0, 0, 0, 0),
            enc(Op::Addi, 30, 0, 0, 42, 0),
            enc(Op::Jalr, 0, 31, 0, 0, 0),
        ];

        let image = ProgramImage::new(rom_base, prog);
        let config = MachineConfig {
            entry: rom_base,
            rom_base,
            ram_base,
            ram_size: 1 << 19,
            stack_top: ram_base + (1 << 19),
            max_cycles: 512,
        };
        let rom = preprocess_rv64i(&image, &config, 16).unwrap();
        let init_bytes = 0x1234_5678u64.to_le_bytes();
        let trace = execute_compact(&rom, &init_bytes, 128).unwrap();
        assert_eq!(trace.final_regs[1], 0x1234_5678);
        assert_eq!(trace.final_regs[13], 17);
        assert_eq!(trace.final_regs[14], 17);
        assert_eq!(trace.final_regs[30], 42);
        let initial_ram = trace.initial_ram.clone();
        let r1cs = build_dual_cpu_r1cs(rom.rom_base, rom.ram_base);

        let (proof, _timings) = prove_magnetar(&rom, trace, Some(&r1cs)).expect("proving failed");
        verify_magnetar(&rom, &initial_ram, &proof, Some(&r1cs))
            .expect("honest Magnetar proof MUST verify!");

        // Tamper 1: wrong initial RAM must fail verification!
        let mut bad_init = initial_ram.clone();
        bad_init[0] ^= 1;
        assert!(verify_magnetar(&rom, &bad_init, &proof, Some(&r1cs)).is_err());

        // Tamper 2: corrupted MosaicPCS commitment root must fail!
        let mut bad_proof = proof.clone();
        bad_proof.commitment.root[0] ^= 1;
        assert!(verify_magnetar(&rom, &initial_ram, &bad_proof, Some(&r1cs)).is_err());

        // Tamper 3: corrupted Virtual Spartan evaluation must fail!
        let mut bad_proof2 = proof.clone();
        bad_proof2.virtual_spartan.seg_evals[0] += Gf128::ONE;
        assert!(verify_magnetar(&rom, &initial_ram, &bad_proof2, Some(&r1cs)).is_err());

        // Tamper 4: corrupted Register Twist evaluation must fail!
        let mut bad_proof3 = proof.clone();
        bad_proof3.reg_twist.rw_val_eval += Gf128::ONE;
        assert!(verify_magnetar(&rom, &initial_ram, &bad_proof3, Some(&r1cs)).is_err());

        // Tamper 5: corrupted Store Router evaluation must fail!
        let mut bad_proof4 = proof.clone();
        bad_proof4.store_router.inc_ram_eval += Gf128::ONE;
        assert!(verify_magnetar(&rom, &initial_ram, &bad_proof4, Some(&r1cs)).is_err());

        // Tamper 6: corrupted Bytecode Shout evaluation must fail!
        let mut bad_proof5 = proof.clone();
        bad_proof5.bytecode_shout.group_fetch_evals[0] += Gf128::ONE;
        assert!(verify_magnetar(&rom, &initial_ram, &bad_proof5, Some(&r1cs)).is_err());

        // Adversarial F-1: forged LigeritoConfig (`num_queries = 1`) must fail!
        let mut bad_proof6 = proof.clone();
        bad_proof6.mosaic_proof.ligerito_proof.config.num_queries = 1;
        assert!(verify_magnetar(&rom, &initial_ram, &bad_proof6, Some(&r1cs)).is_err());

        // Adversarial F-4: out-of-range `proof.log_cycles`, oversized `initial_ram`,
        // and mismatched cached `DualCpuR1cs` must return Err cleanly (ZERO panics)!
        for bad_log in [0usize, 3, 29, 64, 100] {
            let mut bad_lc = proof.clone();
            bad_lc.log_cycles = bad_log;
            assert!(verify_magnetar(&rom, &initial_ram, &bad_lc, Some(&r1cs)).is_err());
        }
        let oversized_ram = vec![1u64; (1usize << rom.ram_addr_bits) + 1];
        assert!(verify_magnetar(&rom, &oversized_ram, &proof, Some(&r1cs)).is_err());
        let wrong_r1cs = build_dual_cpu_r1cs(rom.rom_base + 4, rom.ram_base);
        assert!(verify_magnetar(&rom, &initial_ram, &proof, Some(&wrong_r1cs)).is_err());
    }

    #[test]
    fn adversarial_misaligned_memory_traps_and_illegal_shift_rejected() {
        use crate::rv64i::{eval_s2_cycle_fast, eval_sparse_row, Rv64Error, S2_NUM_ROWS};

        let ram_base = 0x1000_0000u64;
        let rom_base = 0x1000u64;
        let make_cfg = || MachineConfig {
            entry: rom_base,
            rom_base,
            ram_base,
            ram_size: 1 << 19,
            stack_top: ram_base + (1 << 19),
            max_cycles: 64,
        };

        // 1. F-2: Misaligned loads & stores (`LH/SH` off 1, `LW/SW` off 2, `LD/SD` off 4)
        // MUST fail both execution AND s2 R1CS alignment rows!
        let bad_mem_ops = [
            (Op::Lh, 1i64, 2u64),
            (Op::Lhu, 3, 2),
            (Op::Sh, 1, 2),
            (Op::Lw, 2, 4),
            (Op::Lwu, 1, 4),
            (Op::Sw, 3, 4),
            (Op::Ld, 4, 8),
            (Op::Sd, 2, 8),
        ];
        for (op, off, expected_align) in bad_mem_ops {
            let prog = vec![
                enc(Op::Lui, 10, 0, 0, 0x1000_0000, 0),
                enc(op, 1, 10, 2, off, 0),
                enc(Op::Ecall, 0, 0, 0, 0, 0),
            ];
            let rom = preprocess_rv64i(&ProgramImage::new(rom_base, prog), &make_cfg(), 16).unwrap();
            let err = execute_compact(&rom, &[], 16).unwrap_err();
            match err {
                Rv64Error::MisalignedMemoryAccess { align, .. } => assert_eq!(align, expected_align),
                other => panic!("expected MisalignedMemoryAccess for {op:?} off={off}, got {other:?}"),
            }

            // Also verify directly that a malicious prover crafting a misaligned witness violates s2 R1CS!
            let e = rom.entries[1];
            let r1cs = build_dual_cpu_r1cs(rom_base, ram_base);
            let mut w = [0u64; 16];
            w[0] = ram_base; // alu_a
            w[1] = off as u64; // alu_b
            let (_sum, carries) = crate::rv64i::compute_adder(w[0], w[1], false);
            w[2] = carries;
            w[6] = ((off as u64) & 7) << 56; // low_addr = off & 7
            let align_mask = (e.branch_mpc & 7) as u64;
            w[7] = (e.fallthrough_mpc as u64) | (align_mask << 38);
            w[14] = e.meta_word();
            w[15] = e.flags as u64;
            let mut s2a = [Gf128::ZERO; S2_NUM_ROWS];
            let mut s2b = [Gf128::ZERO; S2_NUM_ROWS];
            let mut s2c = [Gf128::ZERO; S2_NUM_ROWS];
            eval_s2_cycle_fast(&w, rom_base, ram_base, &mut s2a, &mut s2b, &mut s2c);
            let align_violated = (54..57).any(|r| {
                let (sa, sb, sc) = eval_sparse_row(&r1cs.s2_rows[r], &w);
                assert_eq!((sa, sb, sc), (s2a[r], s2b[r], s2c[r]));
                sa * sb != sc
            });
            assert!(
                align_violated,
                "s2 alignment rows MUST reject misaligned {op:?} at off={off}"
            );
        }

        // 2. F-4: EBREAK and ROM fall-through MUST trap (never halt cleanly at `halt_mpc`)!
        let ebreak_prog = vec![enc(Op::Ebreak, 0, 0, 0, 0, 0)];
        let rom_eb = preprocess_rv64i(&ProgramImage::new(rom_base, ebreak_prog), &make_cfg(), 16).unwrap();
        assert!(matches!(execute_compact(&rom_eb, &[], 16), Err(Rv64Error::Trap(_))));
        assert_eq!(rom_eb.entries[0].fallthrough_mpc, rom_eb.trap_mpc);
        assert_ne!(rom_eb.trap_mpc, rom_eb.halt_mpc);

        let fallthrough_prog = vec![enc(Op::Addi, 1, 0, 0, 5, 0)];
        let rom_ft =
            preprocess_rv64i(&ProgramImage::new(rom_base, fallthrough_prog), &make_cfg(), 16).unwrap();
        assert!(matches!(execute_compact(&rom_ft, &[], 16), Err(Rv64Error::Trap(_))));

        // 3. F-5: Illegal 32-bit shift-imm encoding with bit 25 set MUST fail decode!
        let legal_slliw = enc(Op::Slliw, 1, 2, 0, 0, 5);
        assert!(magnetar_spec::decode(legal_slliw).is_ok());
        assert!(magnetar_spec::decode(legal_slliw | (1u32 << 25)).is_err());
    }
}
