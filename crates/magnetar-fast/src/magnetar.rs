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

use crate::bus::{
    prove_bus_leaf, prove_grand_product, verify_bus_leaf, verify_grand_product, BusError,
    BusLeafProof, GrandProductProof, TAG_MULDIV,
};
use crate::field::{eq_table, mle_u16_bits, pack16_point_and_scale, ByteBitLut, Gf128};
use crate::ligerito::LigeritoCommitment;
use crate::mosaic::{
    commit_mosaic, open_mosaic, verify_mosaic, warm_up_ring_switch, BitClaim, MosaicCommitted,
    MosaicError, MosaicLayout, MosaicProof,
};
use crate::muldiv::{
    build_muldiv_r1cs, pack_muldiv_component, prove_muldiv, verify_muldiv, MulDivError,
    MulDivProof, MULDIV_ROW_LOG_BITS,
};
use crate::precompile::gf128::{gf128_coproc_spec, pack_gf128_rows, GF128_ROW_LOG_BITS};
use crate::precompile::keccak::{keccak_coproc_spec, pack_keccak_rows, KECCAK_ROW_LOG_BITS};
use crate::precompile::sha256::{pack_sha256_rows, sha256_coproc_spec, SHA256_ROW_LOG_BITS};
use crate::precompile::{
    pack_coproc_component, prove_coproc_bus, verify_coproc_bus, CoprocProof, PrecompileError,
};
use crate::router::{
    prove_shift_router, prove_store_router, rom_q_hi_val, rom_q_lo_val, rom_q_st_val,
    verify_shift_router, verify_store_router, RouterError, ShiftRouterClaims, ShiftRouterProof,
    StoreRouterClaims, StoreRouterProof,
};
use crate::rv64i::{
    build_dual_cpu_r1cs, cycle_witness_words, decode_dma_op, BytecodeEntry, CompactTrace,
    DualCpuR1cs, PreprocessedRom, ShiftOp, StoreKind, F_IS_JALR, F_RD_MULDIV, REG_ADDR_BITS,
};
use crate::sparse_ram::SparseInitialRam;
use crate::transcript::Transcript;
use crate::twist_shout::{
    pack_onehot_into_bytes, prove_addr_bits_consistency, prove_binary_shout, prove_binary_twist,
    split_addr_digits, split_addr_digits_u32, verify_addr_bits_consistency, verify_binary_shout,
    verify_binary_twist_with_m0_eval, AddrBitsProof, BinaryShoutProof, BinaryTwistProof,
    OneHotClaim, PortAddrs, ShoutGroup, TwistConfig, TwistShoutError,
};
use crate::virtual_spartan::{
    prove_virtual_spartan_with_boundaries, verify_virtual_spartan_with_boundaries,
    VirtualSpartanBoundaries, VirtualSpartanClaims, VirtualSpartanError, VirtualSpartanProof,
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
    #[error(transparent)]
    Bus(#[from] BusError),
    #[error(transparent)]
    MulDiv(#[from] MulDivError),
    #[error(transparent)]
    Precompile(#[from] PrecompileError),
}

/// Optional GKR Grand-Product Bus + RV64M `MulDiv` coprocessor proof bundle.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MagnetarMulDivProof {
    pub cpu_gp_proof: GrandProductProof,
    pub cpu_leaf_proof: BusLeafProof,
    /// `[alu_a (rs1), alu_b (rs2), bus_aux (rd)]` evaluated at `(r_bus_bit, r_cpu_leaf_prime)`.
    pub cpu_words: [Gf128; 3],
    /// Numeric `op_u8(r_cpu_leaf_prime)` over `GF(2^128)`.
    pub cpu_op_eval: Gf128,
    pub muldiv_proof: MulDivProof,
}

/// Optional split (IN/OUT) GKR Grand-Product Bus + Crypto Precompiles proof bundle.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MagnetarPrecompilesProof {
    pub cpu_in_gp: GrandProductProof,
    pub cpu_in_leaf: BusLeafProof,
    /// `[cid (rs2_copy), word_in (mem_old_copy)]` at `(r_in_bit, r_in_leaf)`.
    pub cpu_in_words: [Gf128; 2],
    pub cpu_in_tag_eval: Gf128,
    pub cpu_in_beat_eval: Gf128,

    pub cpu_out_gp: GrandProductProof,
    pub cpu_out_leaf: BusLeafProof,
    /// `[cid (rs2_copy), word_out (bus_aux)]` at `(r_out_bit, r_out_leaf)`.
    pub cpu_out_words: [Gf128; 2],
    pub cpu_out_tag_eval: Gf128,
    pub cpu_out_beat_eval: Gf128,

    pub sha256_proof: Option<CoprocProof>,
    pub keccak_proof: Option<CoprocProof>,
    pub gf128_proof: Option<CoprocProof>,
}

/// Optional coprocessor log-row counts for [`magnetar_mosaic_layout`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MagnetarCoprocLayout {
    pub muldiv_log_rows: Option<usize>,
    pub sha256_log_rows: Option<usize>,
    pub keccak_log_rows: Option<usize>,
    pub gf128_log_rows: Option<usize>,
}

impl MagnetarCoprocLayout {
    #[inline]
    pub const fn any(self) -> bool {
        self.muldiv_log_rows.is_some()
            || self.sha256_log_rows.is_some()
            || self.keccak_log_rows.is_some()
            || self.gf128_log_rows.is_some()
    }
}

/// Complete Magnetar RV64IM zkVM proof (transparent, post-quantum, standard SHA-256 only).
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
    pub muldiv: Option<MagnetarMulDivProof>,
    pub precompiles: Option<MagnetarPrecompilesProof>,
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
    coproc: MagnetarCoprocLayout,
) -> Result<MosaicLayout, MagnetarError> {
    if log_cycles < 4 || log_cycles > MAX_LOG_CYCLES {
        return Err(MagnetarError::InvalidParams(
            "log_cycles must be in 4..=28",
        ));
    }
    if ram_addr_bits == 0 || ram_addr_bits > 28 || ram_addr_bits % 4 != 0 {
        return Err(MagnetarError::InvalidParams(
            "ram_addr_bits must be a multiple of 4 in 4..=28",
        ));
    }
    if bc_addr_bits == 0 || bc_addr_bits > 16 || bc_addr_bits % 4 != 0 {
        return Err(MagnetarError::InvalidParams(
            "bc_addr_bits must be a multiple of 4 in 4..=16",
        ));
    }
    for opt in [
        coproc.muldiv_log_rows,
        coproc.sha256_log_rows,
        coproc.keccak_log_rows,
        coproc.gf128_log_rows,
    ] {
        if let Some(l) = opt {
            if l < 4 || l > MAX_LOG_CYCLES {
                return Err(MagnetarError::InvalidParams(
                    "coprocessor log_rows must be in 4..=28",
                ));
            }
        }
    }
    let ram_d = ram_addr_bits / 4;
    let bc_d = bc_addr_bits / 4;

    let mut log_bits = Vec::with_capacity(22 + ram_d + bc_d);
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
    if coproc.any() {
        log_bits.push(log_cycles + 6); // shared bus_aux (`seg 16`)
        if let Some(l) = coproc.muldiv_log_rows {
            log_bits.push(l + MULDIV_ROW_LOG_BITS);
        }
        if let Some(l) = coproc.sha256_log_rows {
            log_bits.push(l + SHA256_ROW_LOG_BITS);
        }
        if let Some(l) = coproc.keccak_log_rows {
            log_bits.push(l + KECCAK_ROW_LOG_BITS);
        }
        if let Some(l) = coproc.gf128_log_rows {
            log_bits.push(l + GF128_ROW_LOG_BITS);
        }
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
    for &v in &rom.dma_ops {
        h.update(v.to_le_bytes());
    }
    h.update([
        rom.precompile_cfg.sha256 as u8,
        rom.precompile_cfg.keccak as u8,
        rom.precompile_cfg.gf128 as u8,
    ]);
    h.finalize().into()
}

/// Initialize the Fiat–Shamir transcript with the public statement.
fn init_magnetar_transcript(
    rom: &PreprocessedRom,
    initial_ram_digest: &[u8; 32],
    log_cycles: usize,
    bc_addr_bits: usize,
    coproc: MagnetarCoprocLayout,
    segment_ctx_digest: Option<&[u8; 32]>,
) -> Transcript {
    let mut t = Transcript::new(b"magnetar-rv64i-v1");
    t.absorb_bytes(b"rom-digest", &rom_digest(rom));
    t.absorb_bytes(b"init-ram-digest", initial_ram_digest);
    t.absorb_u64(b"log-cycles", log_cycles as u64);
    t.absorb_u64(b"bc-addr-bits", bc_addr_bits as u64);
    t.absorb_u64(
        b"muldiv-log-rows",
        coproc.muldiv_log_rows.map_or(u64::MAX, |v| v as u64),
    );
    t.absorb_u64(
        b"sha256-log-rows",
        coproc.sha256_log_rows.map_or(u64::MAX, |v| v as u64),
    );
    t.absorb_u64(
        b"keccak-log-rows",
        coproc.keccak_log_rows.map_or(u64::MAX, |v| v as u64),
    );
    t.absorb_u64(
        b"gf128-log-rows",
        coproc.gf128_log_rows.map_or(u64::MAX, |v| v as u64),
    );
    if let Some(ctx) = segment_ctx_digest {
        t.absorb_bytes(b"seg-ctx", ctx);
    }
    t
}

#[inline]
fn eval_word_slice_at(words: &[u64], bus_lut: &ByteBitLut, eq_cyc: &[Gf128]) -> Gf128 {
    words
        .par_iter()
        .zip(eq_cyc.par_iter())
        .map(|(&w, &ew)| {
            if w == 0 {
                Gf128::ZERO
            } else {
                ew * bus_lut.eval_u64(w)
            }
        })
        .reduce(|| Gf128::ZERO, |a, b| a + b)
}

/// Helper: push a 64-bit word claim `(r_bit[0..6], r_j)` into `mosaic_claims`.
pub(crate) fn push_word_claim(claims: &mut Vec<BitClaim>, comp_id: usize, r_bit: &[Gf128], r_j: &[Gf128], value: Gf128) {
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
pub(crate) fn push_onehot_claims(claims: &mut Vec<BitClaim>, base_comp_id: usize, oh: &[OneHotClaim]) {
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
            fallthrough_mpc: rom.trap_mpc,
            branch_mpc: 0,
            arch_pc_word: 0,
            is_first_uop: false,
            rs1: 0,
            rs2: 0,
            rd: 0,
            imm: 0,
            flags: 0,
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
    muldiv_shout: Option<(&[Gf128], Gf128, Gf128)>,
    precompile_shout: Option<(&[Gf128], Gf128, Gf128, Gf128, &[Gf128], Gf128, Gf128, Gf128)>,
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

    let mut groups = vec![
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
    ];
    if let Some((r_leaf_p, en_eval, op_eval)) = muldiv_shout {
        let g8 = transcript.challenge_gf128();
        let mut t8 = Vec::with_capacity(k_rom);
        for k in 0..k_rom {
            let e = rom_entry_padded(rom, k);
            let en_k = ((e.flags >> F_RD_MULDIV) & 1) != 0 && rom.dma_op(k as u16) == 0;
            let op_k = (e.branch_mpc & 0xf) as u64;
            t8.push(Gf128::from_bool(en_k) + g8.mul_u64(op_k));
        }
        groups.push(ShoutGroup {
            r_j: r_leaf_p.to_vec(),
            val_table: t8,
            claim: en_eval + g8 * op_eval,
        });
    }
    if let Some((r_in_p, en_in, tag_in, beat_in, r_out_p, en_out, tag_out, beat_out)) =
        precompile_shout
    {
        let g_in = transcript.challenge_gf128();
        let g_in_2 = g_in.square();
        let g_out = transcript.challenge_gf128();
        let g_out_2 = g_out.square();
        let mut t_in = Vec::with_capacity(k_rom);
        let mut t_out = Vec::with_capacity(k_rom);
        for k in 0..k_rom {
            if let Some((tag, is_out, beat)) = decode_dma_op(rom.dma_op(k as u16)) {
                if !is_out {
                    t_in.push(Gf128::ONE + g_in.mul_u64(tag) + g_in_2.mul_u64(beat as u64));
                    t_out.push(Gf128::ZERO);
                } else {
                    t_in.push(Gf128::ZERO);
                    t_out.push(Gf128::ONE + g_out.mul_u64(tag) + g_out_2.mul_u64(beat as u64));
                }
            } else {
                t_in.push(Gf128::ZERO);
                t_out.push(Gf128::ZERO);
            }
        }
        groups.push(ShoutGroup {
            r_j: r_in_p.to_vec(),
            val_table: t_in,
            claim: en_in + g_in * tag_in + g_in_2 * beat_in,
        });
        groups.push(ShoutGroup {
            r_j: r_out_p.to_vec(),
            val_table: t_out,
            claim: en_out + g_out * tag_out + g_out_2 * beat_out,
        });
    }
    groups
}

pub(crate) struct MagnetarSegmentPrepared {
    pub log_cycles: usize,
    pub t_start: Instant,
    pub timings: MagnetarTimings,
    pub committed: MosaicCommitted,
    pub commitment: LigeritoCommitment,
    pub mosaic_claims: Vec<BitClaim>,
    pub transcript: Transcript,
    pub ram_r_bit: Vec<Gf128>,
    pub ram_r_k: Vec<Gf128>,
    pub reg_wa_digits: Vec<Vec<u8>>,
    pub ram_digits: Vec<Vec<u8>>,
    pub reg_inc: Vec<u64>,
    pub ram_inc: Vec<u64>,
    pub vs_proof: VirtualSpartanProof,
    pub reg_twist: BinaryTwistProof,
    pub reg_idx_evals: [Gf128; 3],
    pub reg_idx_bits_proof: AddrBitsProof,
    pub ram_twist: BinaryTwistProof,
    pub ram_addr_bits_proof: AddrBitsProof,
    pub shift_router: ShiftRouterProof,
    pub store_router: StoreRouterProof,
    pub muldiv: Option<MagnetarMulDivProof>,
    pub precompiles: Option<MagnetarPrecompilesProof>,
    pub bytecode_shout: BinaryShoutProof,
}

pub(crate) fn finish_magnetar_open(
    mut prep: MagnetarSegmentPrepared,
) -> Result<(MagnetarProof, MagnetarTimings), MagnetarError> {
    let t_open = Instant::now();
    let mosaic_proof = open_mosaic(prep.committed, &prep.mosaic_claims, &mut prep.transcript)?;
    prep.timings.mosaic_open_ms = t_open.elapsed().as_secs_f64() * 1e3;
    prep.timings.total_ms = prep.t_start.elapsed().as_secs_f64() * 1e3;

    let proof = MagnetarProof {
        log_cycles: prep.log_cycles,
        commitment: prep.commitment,
        virtual_spartan: prep.vs_proof,
        reg_twist: prep.reg_twist,
        reg_idx_evals: prep.reg_idx_evals,
        reg_idx_bits_proof: prep.reg_idx_bits_proof,
        ram_twist: prep.ram_twist,
        ram_addr_bits_proof: prep.ram_addr_bits_proof,
        shift_router: prep.shift_router,
        store_router: prep.store_router,
        muldiv: prep.muldiv,
        precompiles: prep.precompiles,
        bytecode_shout: prep.bytecode_shout,
        mosaic_proof,
    };
    Ok((proof, prep.timings))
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
    let bounds = VirtualSpartanBoundaries {
        init_mpc: rom.entry_mpc,
        final_mpc: rom.halt_mpc,
        next_after_end: None,
    };
    let empty_regs = SparseInitialRam::new();
    let ram_digest = trace.initial_ram.digest(rom.ram_addr_bits);
    let prep = prove_magnetar_before_open(
        rom,
        trace,
        bounds,
        &empty_regs,
        &ram_digest,
        None,
        false,
        r1cs,
    )?;
    finish_magnetar_open(prep)
}

pub(crate) fn prove_magnetar_before_open(
    rom: &PreprocessedRom,
    mut trace: CompactTrace,
    vs_boundaries: VirtualSpartanBoundaries,
    initial_regs_sparse: &SparseInitialRam,
    public_init_ram_digest: &[u8; 32],
    segment_ctx_digest: Option<&[u8; 32]>,
    keep_continuation_data: bool,
    r1cs: Option<&DualCpuR1cs>,
) -> Result<MagnetarSegmentPrepared, MagnetarError> {
    warm_up_ring_switch();
    let t_total = Instant::now();
    let mut timings = MagnetarTimings::default();

    let n = trace.log_cycles;
    let t = trace.num_cycles;
    let ram_addr_bits = rom.ram_addr_bits;
    let bc_addr_bits = padded_bc_addr_bits(rom.rom_addr_bits);
    let ram_d = ram_addr_bits / 4;
    let bc_d = bc_addr_bits / 4;
    let has_muldiv = rom.uses_muldiv();
    let has_precompiles = rom.uses_precompiles();
    let p_cfg = rom.precompile_cfg;
    let coproc_layout = MagnetarCoprocLayout {
        muldiv_log_rows: if has_muldiv {
            Some(
                trace
                    .muldiv_events
                    .len()
                    .next_power_of_two()
                    .max(16)
                    .trailing_zeros() as usize,
            )
        } else {
            None
        },
        sha256_log_rows: if p_cfg.sha256 {
            Some(
                trace
                    .sha256_events
                    .len()
                    .next_power_of_two()
                    .max(16)
                    .trailing_zeros() as usize,
            )
        } else {
            None
        },
        keccak_log_rows: if p_cfg.keccak {
            Some(
                trace
                    .keccak_events
                    .len()
                    .next_power_of_two()
                    .max(16)
                    .trailing_zeros() as usize,
            )
        } else {
            None
        },
        gf128_log_rows: if p_cfg.gf128 {
            Some(
                trace
                    .gf128_events
                    .len()
                    .next_power_of_two()
                    .max(16)
                    .trailing_zeros() as usize,
            )
        } else {
            None
        },
    };
    let comp_bus_aux = 16 + ram_d + bc_d;
    let mut next_comp = comp_bus_aux + 1;
    let comp_muldiv = coproc_layout.muldiv_log_rows.map(|_| {
        let id = next_comp;
        next_comp += 1;
        id
    });
    let comp_sha256 = coproc_layout.sha256_log_rows.map(|_| {
        let id = next_comp;
        next_comp += 1;
        id
    });
    let comp_keccak = coproc_layout.keccak_log_rows.map(|_| {
        let id = next_comp;
        next_comp += 1;
        id
    });
    let comp_gf128 = coproc_layout.gf128_log_rows.map(|_| {
        let id = next_comp;
        next_comp += 1;
        id
    });

    let layout = magnetar_mosaic_layout(n, ram_addr_bits, bc_addr_bits, coproc_layout)?;
    let owned_r1cs;
    let r1cs = match r1cs {
        Some(r) => r,
        None => {
            owned_r1cs = build_dual_cpu_r1cs(rom.rom_base, rom.ram_base);
            &owned_r1cs
        }
    };

    let mut transcript = init_magnetar_transcript(
        rom,
        public_init_ram_digest,
        n,
        bc_addr_bits,
        coproc_layout,
        segment_ctx_digest,
    );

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
    let ram_digits = split_addr_digits_u32(&trace.ram_addr, ram_d, 4);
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

    // Optional RV64M + Precompiles shared `bus_aux` (`comp_bus_aux`) & coprocessor components
    let bus_aux_vec: Option<Vec<u64>> = if coproc_layout.any() {
        let ba: Vec<u64> = (0..t)
            .into_par_iter()
            .map(|cyc| {
                if (rom.entries[trace.mpc[cyc] as usize].flags & (1 << F_RD_MULDIV)) != 0 {
                    trace.rd_val[cyc]
                } else {
                    0
                }
            })
            .collect();
        let spec = &layout.components[comp_bus_aux];
        let dst: &mut [u64] = bytemuck::cast_slice_mut(
            &mut packed_g[spec.word_offset..spec.word_offset + spec.word_len()],
        );
        dst.copy_from_slice(&ba);
        Some(ba)
    } else {
        None
    };
    let md_rows: Option<Vec<[u64; 256]>> = if let (Some(md_log), Some(cid)) =
        (coproc_layout.muldiv_log_rows, comp_muldiv)
    {
        let spec = &layout.components[cid];
        Some(pack_muldiv_component(
            &trace.muldiv_events,
            md_log,
            &mut packed_g[spec.word_offset..spec.word_offset + spec.word_len()],
        ))
    } else {
        None
    };
    let sha_spec = if p_cfg.sha256 {
        Some(sha256_coproc_spec())
    } else {
        None
    };
    let sha_flat: Option<Vec<u64>> = if let (Some(sl), Some(cid), Some(ref sp)) = (
        coproc_layout.sha256_log_rows,
        comp_sha256,
        sha_spec.as_ref(),
    ) {
        let flat = pack_sha256_rows(&trace.sha256_events, sl);
        let lspec = &layout.components[cid];
        pack_coproc_component(
            sp,
            &flat,
            sl,
            &mut packed_g[lspec.word_offset..lspec.word_offset + lspec.word_len()],
        );
        Some(flat)
    } else {
        None
    };
    let kec_spec = if p_cfg.keccak {
        Some(keccak_coproc_spec())
    } else {
        None
    };
    let kec_flat: Option<Vec<u64>> = if let (Some(kl), Some(cid), Some(ref sp)) = (
        coproc_layout.keccak_log_rows,
        comp_keccak,
        kec_spec.as_ref(),
    ) {
        let flat = pack_keccak_rows(&trace.keccak_events, kl);
        let lspec = &layout.components[cid];
        pack_coproc_component(
            sp,
            &flat,
            kl,
            &mut packed_g[lspec.word_offset..lspec.word_offset + lspec.word_len()],
        );
        Some(flat)
    } else {
        None
    };
    let gf_spec = if p_cfg.gf128 {
        Some(gf128_coproc_spec())
    } else {
        None
    };
    let gf_flat: Option<Vec<u64>> = if let (Some(gl), Some(cid), Some(ref sp)) =
        (coproc_layout.gf128_log_rows, comp_gf128, gf_spec.as_ref())
    {
        let flat = pack_gf128_rows(&trace.gf128_events, gl);
        let lspec = &layout.components[cid];
        pack_coproc_component(
            sp,
            &flat,
            gl,
            &mut packed_g[lspec.word_offset..lspec.word_offset + lspec.word_len()],
        );
        Some(flat)
    } else {
        None
    };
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
    let (vs_proof, vs_claims) = prove_virtual_spartan_with_boundaries(
        rom,
        &trace,
        &direct_segs,
        bus_aux_vec.as_deref(),
        vs_boundaries,
        r1cs,
        &mut transcript,
    );
    if let Some(ba_eval) = vs_claims.bus_aux {
        push_word_claim(
            &mut mosaic_claims,
            comp_bus_aux,
            &vs_claims.r_bit,
            &vs_claims.r_cyc,
            ba_eval,
        );
    }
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
        &[
            PortAddrs::U16(&ra1_u16),
            PortAddrs::U16(&ra2_u16),
            PortAddrs::U16(&wa_reg_u16),
        ],
        &reg_drefs,
        &[&trace.rs1_val, &trace.rs2_val],
        &reg_wa_old,
        &trace.reg_inc,
        initial_regs_sparse,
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
    let reg_wa_digits = if keep_continuation_data {
        reg_digits.split_off(4)
    } else {
        Vec::new()
    };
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
        &[PortAddrs::U32(&trace.ram_addr)],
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
        &vs_claims.r_bit[0..5],
        &vs_claims.r_cyc,
        &[Gf128::ONE],
        &mut transcript,
    );
    push_onehot_claims(&mut mosaic_claims, 16, &ram_ab_claims);
    let ram_digits_kept = if keep_continuation_data {
        ram_digits
    } else {
        drop(ram_digits);
        Vec::new()
    };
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
    // Step 5b: Optional GKR Grand-Product Bus + RV64M MulDiv Coprocessor
    // =========================================================================
    let mut md_shout: Option<(Vec<Gf128>, Gf128, Gf128)> = None;
    let muldiv_proof_bundle = if has_muldiv {
        let ba = bus_aux_vec.as_deref().unwrap();
        let md_r = md_rows.as_ref().unwrap();
        let md_log = coproc_layout.muldiv_log_rows.unwrap();
        let md_cid = comp_muldiv.unwrap();
        let r_bus_bit = transcript.challenge_vec(6);
        let beta_v = transcript.challenge_vec(5);
        let beta_bus: [Gf128; 5] = beta_v.try_into().unwrap();
        let gamma_bus = transcript.challenge_gf128();
        let eq_bus6 = eq_table(&r_bus_bit);
        let bus_lut = ByteBitLut::from_weights(&eq_bus6);

        let rows_bus: Vec<(u8, u64, Gf128, Gf128)> = (0..t)
            .into_par_iter()
            .map(|cyc| {
                let mpc = trace.mpc[cyc];
                let e = &rom.entries[mpc as usize];
                let en = if ((e.flags >> F_RD_MULDIV) & 1) != 0 && rom.dma_op(mpc) == 0 {
                    1u8
                } else {
                    0u8
                };
                let op_u8 = (e.branch_mpc & 0xf) as u64;
                let h = gamma_bus
                    + beta_bus[0].mul_u64(TAG_MULDIV)
                    + beta_bus[1].mul_u64(op_u8)
                    + beta_bus[2] * bus_lut.eval_u64(direct_segs[0][cyc])
                    + beta_bus[3] * bus_lut.eval_u64(direct_segs[1][cyc])
                    + beta_bus[4] * bus_lut.eval_u64(ba[cyc]);
                let leaf = if en != 0 { h } else { Gf128::ONE };
                (en, op_u8, h, leaf)
            })
            .collect();
        let mut en_bits = Vec::with_capacity(t);
        let mut op_vals = Vec::with_capacity(t);
        let mut h_vals = Vec::with_capacity(t);
        let mut leaves = Vec::with_capacity(t);
        for (en, op_u8, h, leaf) in rows_bus {
            en_bits.push(en);
            op_vals.push(op_u8);
            h_vals.push(h);
            leaves.push(leaf);
        }

        let (cpu_gp_proof, r_gp_leaf, v_gp_leaf) = prove_grand_product(leaves, &mut transcript);
        let (cpu_leaf_proof, r_cpu_leaf_prime) =
            prove_bus_leaf(&en_bits, &h_vals, &r_gp_leaf, v_gp_leaf, &mut transcript);
        let eq_leaf_cyc = eq_table(&r_cpu_leaf_prime);
        let cpu_words = [
            eval_word_slice_at(direct_segs[0], &bus_lut, &eq_leaf_cyc),
            eval_word_slice_at(direct_segs[1], &bus_lut, &eq_leaf_cyc),
            eval_word_slice_at(ba, &bus_lut, &eq_leaf_cyc),
        ];
        let cpu_op_eval: Gf128 = op_vals
            .par_iter()
            .zip(eq_leaf_cyc.par_iter())
            .map(|(&op, &ew)| {
                if op != 0 {
                    ew.mul_u64(op)
                } else {
                    Gf128::ZERO
                }
            })
            .reduce(|| Gf128::ZERO, |a, b| a + b);

        transcript.absorb_gf128_slice(b"cpu-bus-words", &cpu_words);
        transcript.absorb_gf128(b"cpu-bus-op", cpu_op_eval);
        push_word_claim(
            &mut mosaic_claims,
            0,
            &r_bus_bit,
            &r_cpu_leaf_prime,
            cpu_words[0],
        );
        push_word_claim(
            &mut mosaic_claims,
            1,
            &r_bus_bit,
            &r_cpu_leaf_prime,
            cpu_words[1],
        );
        push_word_claim(
            &mut mosaic_claims,
            comp_bus_aux,
            &r_bus_bit,
            &r_cpu_leaf_prime,
            cpu_words[2],
        );

        let md_r1cs = build_muldiv_r1cs();
        let (muldiv_proof, md_claims) = prove_muldiv(
            md_cid,
            md_r,
            md_log,
            &r_bus_bit,
            &beta_bus,
            gamma_bus,
            &md_r1cs,
            &mut transcript,
        );
        assert_eq!(cpu_gp_proof.root_prod, muldiv_proof.gp_proof.root_prod);
        mosaic_claims.extend(md_claims);
        md_shout = Some((r_cpu_leaf_prime, cpu_leaf_proof.en_eval, cpu_op_eval));
        Some(MagnetarMulDivProof {
            cpu_gp_proof,
            cpu_leaf_proof,
            cpu_words,
            cpu_op_eval,
            muldiv_proof,
        })
    } else {
        None
    };

    // =========================================================================
    // Step 5c: Optional Split (IN/OUT) GKR Grand-Product Bus + Precompiles
    // =========================================================================
    let mut precompile_shout_owned: Option<(
        Vec<Gf128>,
        Gf128,
        Gf128,
        Gf128,
        Vec<Gf128>,
        Gf128,
        Gf128,
        Gf128,
    )> = None;
    let precompiles_bundle = if has_precompiles {
        let ba = bus_aux_vec.as_deref().unwrap();
        let r_in_bit = transcript.challenge_vec(6);
        let beta_in: [Gf128; 4] = transcript.challenge_vec(4).try_into().unwrap();
        let gamma_in = transcript.challenge_gf128();
        let r_out_bit = transcript.challenge_vec(6);
        let beta_out: [Gf128; 4] = transcript.challenge_vec(4).try_into().unwrap();
        let gamma_out = transcript.challenge_gf128();

        let eq_in6 = eq_table(&r_in_bit);
        let in_lut = ByteBitLut::from_weights(&eq_in6);
        let eq_out6 = eq_table(&r_out_bit);
        let out_lut = ByteBitLut::from_weights(&eq_out6);

        let bus_rows: Vec<(u8, u64, u64, Gf128, Gf128, u8, u64, u64, Gf128, Gf128)> = (0..t)
            .into_par_iter()
            .map(|cyc| {
                let (en_in, tag_in, beat_in, en_out, tag_out, beat_out) =
                    if let Some((tag, is_out, beat)) = decode_dma_op(rom.dma_op(trace.mpc[cyc])) {
                        if !is_out {
                            (1u8, tag, beat as u64, 0u8, 0u64, 0u64)
                        } else {
                            (0u8, 0u64, 0u64, 1u8, tag, beat as u64)
                        }
                    } else {
                        (0u8, 0u64, 0u64, 0u8, 0u64, 0u64)
                    };
                let cid_in = in_lut.eval_u64(direct_segs[5][cyc]);
                let val_in = in_lut.eval_u64(direct_segs[4][cyc]);
                let h_in = gamma_in
                    + beta_in[0].mul_u64(tag_in)
                    + beta_in[1].mul_u64(beat_in)
                    + beta_in[2] * cid_in
                    + beta_in[3] * val_in;
                let leaf_in = if en_in != 0 { h_in } else { Gf128::ONE };

                let cid_out = out_lut.eval_u64(direct_segs[5][cyc]);
                let val_out = out_lut.eval_u64(ba[cyc]);
                let h_out = gamma_out
                    + beta_out[0].mul_u64(tag_out)
                    + beta_out[1].mul_u64(beat_out)
                    + beta_out[2] * cid_out
                    + beta_out[3] * val_out;
                let leaf_out = if en_out != 0 { h_out } else { Gf128::ONE };
                (
                    en_in, tag_in, beat_in, h_in, leaf_in, en_out, tag_out, beat_out, h_out,
                    leaf_out,
                )
            })
            .collect();

        let mut en_in_b = Vec::with_capacity(t);
        let mut tag_in_v = Vec::with_capacity(t);
        let mut beat_in_v = Vec::with_capacity(t);
        let mut h_in_v = Vec::with_capacity(t);
        let mut leaves_in = Vec::with_capacity(t);
        let mut en_out_b = Vec::with_capacity(t);
        let mut tag_out_v = Vec::with_capacity(t);
        let mut beat_out_v = Vec::with_capacity(t);
        let mut h_out_v = Vec::with_capacity(t);
        let mut leaves_out = Vec::with_capacity(t);
        for (ei, ti, bi, hi, li, eo, to, bo, ho, lo) in bus_rows {
            en_in_b.push(ei);
            tag_in_v.push(ti);
            beat_in_v.push(bi);
            h_in_v.push(hi);
            leaves_in.push(li);
            en_out_b.push(eo);
            tag_out_v.push(to);
            beat_out_v.push(bo);
            h_out_v.push(ho);
            leaves_out.push(lo);
        }

        let (cpu_in_gp, r_in_gp, v_in_gp) = prove_grand_product(leaves_in, &mut transcript);
        let (cpu_in_leaf, r_in_leaf) =
            prove_bus_leaf(&en_in_b, &h_in_v, &r_in_gp, v_in_gp, &mut transcript);
        let eq_in_cyc = eq_table(&r_in_leaf);
        let cpu_in_words = [
            eval_word_slice_at(direct_segs[5], &in_lut, &eq_in_cyc),
            eval_word_slice_at(direct_segs[4], &in_lut, &eq_in_cyc),
        ];
        let eval_u64_at = |vals: &[u64], eq_c: &[Gf128]| -> Gf128 {
            vals.par_iter()
                .zip(eq_c.par_iter())
                .map(|(&v, &ew)| if v != 0 { ew.mul_u64(v) } else { Gf128::ZERO })
                .reduce(|| Gf128::ZERO, |a, b| a + b)
        };
        let cpu_in_tag_eval = eval_u64_at(&tag_in_v, &eq_in_cyc);
        let cpu_in_beat_eval = eval_u64_at(&beat_in_v, &eq_in_cyc);
        transcript.absorb_gf128_slice(b"pc-in-words", &cpu_in_words);
        transcript.absorb_gf128(b"pc-in-tag", cpu_in_tag_eval);
        transcript.absorb_gf128(b"pc-in-beat", cpu_in_beat_eval);
        push_word_claim(&mut mosaic_claims, 5, &r_in_bit, &r_in_leaf, cpu_in_words[0]);
        push_word_claim(&mut mosaic_claims, 4, &r_in_bit, &r_in_leaf, cpu_in_words[1]);

        let (cpu_out_gp, r_out_gp, v_out_gp) = prove_grand_product(leaves_out, &mut transcript);
        let (cpu_out_leaf, r_out_leaf) =
            prove_bus_leaf(&en_out_b, &h_out_v, &r_out_gp, v_out_gp, &mut transcript);
        let eq_out_cyc = eq_table(&r_out_leaf);
        let cpu_out_words = [
            eval_word_slice_at(direct_segs[5], &out_lut, &eq_out_cyc),
            eval_word_slice_at(ba, &out_lut, &eq_out_cyc),
        ];
        let cpu_out_tag_eval = eval_u64_at(&tag_out_v, &eq_out_cyc);
        let cpu_out_beat_eval = eval_u64_at(&beat_out_v, &eq_out_cyc);
        transcript.absorb_gf128_slice(b"pc-out-words", &cpu_out_words);
        transcript.absorb_gf128(b"pc-out-tag", cpu_out_tag_eval);
        transcript.absorb_gf128(b"pc-out-beat", cpu_out_beat_eval);
        push_word_claim(
            &mut mosaic_claims,
            5,
            &r_out_bit,
            &r_out_leaf,
            cpu_out_words[0],
        );
        push_word_claim(
            &mut mosaic_claims,
            comp_bus_aux,
            &r_out_bit,
            &r_out_leaf,
            cpu_out_words[1],
        );

        let mut expected_in_root = Gf128::ONE;
        let mut expected_out_root = Gf128::ONE;

        let sha256_proof = if let (Some(ref sp), Some(ref flat), Some(sl), Some(cid)) = (
            sha_spec.as_ref(),
            sha_flat.as_ref(),
            coproc_layout.sha256_log_rows,
            comp_sha256,
        ) {
            let (cp, cls) = prove_coproc_bus(
                sp,
                cid,
                flat,
                sl,
                &r_in_bit,
                &beta_in,
                gamma_in,
                &r_out_bit,
                &beta_out,
                gamma_out,
                &mut transcript,
            );
            expected_in_root *= cp.in_bus.gp_proof.root_prod;
            expected_out_root *= cp.out_bus.gp_proof.root_prod;
            mosaic_claims.extend(cls);
            Some(cp)
        } else {
            None
        };
        let keccak_proof = if let (Some(ref sp), Some(ref flat), Some(kl), Some(cid)) = (
            kec_spec.as_ref(),
            kec_flat.as_ref(),
            coproc_layout.keccak_log_rows,
            comp_keccak,
        ) {
            let (cp, cls) = prove_coproc_bus(
                sp,
                cid,
                flat,
                kl,
                &r_in_bit,
                &beta_in,
                gamma_in,
                &r_out_bit,
                &beta_out,
                gamma_out,
                &mut transcript,
            );
            expected_in_root *= cp.in_bus.gp_proof.root_prod;
            expected_out_root *= cp.out_bus.gp_proof.root_prod;
            mosaic_claims.extend(cls);
            Some(cp)
        } else {
            None
        };
        let gf128_proof = if let (Some(ref sp), Some(ref flat), Some(gl), Some(cid)) = (
            gf_spec.as_ref(),
            gf_flat.as_ref(),
            coproc_layout.gf128_log_rows,
            comp_gf128,
        ) {
            let (cp, cls) = prove_coproc_bus(
                sp,
                cid,
                flat,
                gl,
                &r_in_bit,
                &beta_in,
                gamma_in,
                &r_out_bit,
                &beta_out,
                gamma_out,
                &mut transcript,
            );
            expected_in_root *= cp.in_bus.gp_proof.root_prod;
            expected_out_root *= cp.out_bus.gp_proof.root_prod;
            mosaic_claims.extend(cls);
            Some(cp)
        } else {
            None
        };

        assert_eq!(cpu_in_gp.root_prod, expected_in_root);
        assert_eq!(cpu_out_gp.root_prod, expected_out_root);

        precompile_shout_owned = Some((
            r_in_leaf,
            cpu_in_leaf.en_eval,
            cpu_in_tag_eval,
            cpu_in_beat_eval,
            r_out_leaf,
            cpu_out_leaf.en_eval,
            cpu_out_tag_eval,
            cpu_out_beat_eval,
        ));
        Some(MagnetarPrecompilesProof {
            cpu_in_gp,
            cpu_in_leaf,
            cpu_in_words,
            cpu_in_tag_eval,
            cpu_in_beat_eval,
            cpu_out_gp,
            cpu_out_leaf,
            cpu_out_words,
            cpu_out_tag_eval,
            cpu_out_beat_eval,
            sha256_proof,
            keccak_proof,
            gf128_proof,
        })
    } else {
        None
    };
    drop(bus_aux_vec);
    drop(md_rows);
    drop(sha_flat);
    drop(kec_flat);
    drop(gf_flat);

    // =========================================================================
    // Step 6: Batched Bytecode BinaryShout (8 groups + optional bus views!)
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
        md_shout
            .as_ref()
            .map(|(r, en, op)| (r.as_slice(), *en, *op)),
        precompile_shout_owned.as_ref().map(|t| {
            (
                t.0.as_slice(),
                t.1,
                t.2,
                t.3,
                t.4.as_slice(),
                t.5,
                t.6,
                t.7,
            )
        }),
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
    let kept_reg_inc = if keep_continuation_data {
        std::mem::take(&mut trace.reg_inc)
    } else {
        Vec::new()
    };
    let kept_ram_inc = if keep_continuation_data {
        std::mem::take(&mut trace.ram_inc)
    } else {
        Vec::new()
    };
    // Drop `trace` (~234 MiB at 2^22!) BEFORE `open_mosaic` to keep peak RSS minimal!
    drop(trace);
    timings.bytecode_shout_ms = t_sh.elapsed().as_secs_f64() * 1e3;

    Ok(MagnetarSegmentPrepared {
        log_cycles: n,
        t_start: t_total,
        timings,
        committed,
        commitment,
        mosaic_claims,
        transcript,
        ram_r_bit: vs_claims.r_bit,
        ram_r_k: ram_twist_claims.r_k,
        reg_wa_digits,
        ram_digits: ram_digits_kept,
        reg_inc: kept_reg_inc,
        ram_inc: kept_ram_inc,
        vs_proof,
        reg_twist: reg_twist_proof,
        reg_idx_evals,
        reg_idx_bits_proof,
        ram_twist: ram_twist_proof,
        ram_addr_bits_proof,
        shift_router: shift_router_proof,
        store_router: store_router_proof,
        muldiv: muldiv_proof_bundle,
        precompiles: precompiles_bundle,
        bytecode_shout: bytecode_shout_proof,
    })
}

pub(crate) struct MagnetarVerifyPrepared {
    pub layout: MosaicLayout,
    pub mosaic_claims: Vec<BitClaim>,
    pub transcript: Transcript,
    pub ram_r_bit: Vec<Gf128>,
    pub ram_r_k: Vec<Gf128>,
}

/// Statement-Only Magnetar RV64I Verifier (Paper §5.5)!
///
/// Takes ONLY the public preprocessed ROM, public initial RAM, and `MagnetarProof`.
/// Touches ZERO witness or execution trace!
pub fn verify_magnetar(
    rom: &PreprocessedRom,
    initial_ram: &SparseInitialRam,
    proof: &MagnetarProof,
    r1cs: Option<&DualCpuR1cs>,
) -> Result<(), MagnetarError> {
    initial_ram
        .validate(rom.ram_addr_bits)
        .map_err(MagnetarError::InvalidParams)?;
    let init_ram_digest = initial_ram.digest(rom.ram_addr_bits);
    let empty_regs = SparseInitialRam::new();
    let bounds = VirtualSpartanBoundaries {
        init_mpc: rom.entry_mpc,
        final_mpc: rom.halt_mpc,
        next_after_end: None,
    };
    let mut prep = verify_magnetar_before_open(
        rom,
        &init_ram_digest,
        Some(initial_ram),
        None,
        &empty_regs,
        bounds,
        None,
        proof,
        r1cs,
    )?;
    verify_mosaic(
        &prep.layout,
        &proof.commitment,
        &prep.mosaic_claims,
        &proof.mosaic_proof,
        &mut prep.transcript,
    )?;
    Ok(())
}

pub(crate) fn verify_magnetar_before_open(
    rom: &PreprocessedRom,
    initial_ram_digest: &[u8; 32],
    initial_ram: Option<&SparseInitialRam>,
    m0_resolver: Option<&mut dyn FnMut(&[Gf128], &[Gf128]) -> Result<Gf128, TwistShoutError>>,
    initial_regs_sparse: &SparseInitialRam,
    vs_boundaries: VirtualSpartanBoundaries,
    segment_ctx_digest: Option<&[u8; 32]>,
    proof: &MagnetarProof,
    r1cs: Option<&DualCpuR1cs>,
) -> Result<MagnetarVerifyPrepared, MagnetarError> {
    warm_up_ring_switch();
    rom.validate().map_err(MagnetarError::InvalidParams)?;
    if let Some(mem) = initial_ram {
        mem.validate(rom.ram_addr_bits)
            .map_err(MagnetarError::InvalidParams)?;
    }
    initial_regs_sparse
        .validate(REG_ADDR_BITS)
        .map_err(MagnetarError::InvalidParams)?;
    let n = proof.log_cycles;
    let ram_addr_bits = rom.ram_addr_bits;
    let bc_addr_bits = padded_bc_addr_bits(rom.rom_addr_bits);
    let ram_d = ram_addr_bits / 4;
    let bc_d = bc_addr_bits / 4;
    let has_muldiv = rom.uses_muldiv();
    let has_precompiles = rom.uses_precompiles();
    let p_cfg = rom.precompile_cfg;
    if proof.muldiv.is_some() != has_muldiv {
        return Err(MagnetarError::InvalidParams(
            "muldiv proof presence mismatch with public ROM",
        ));
    }
    if proof.precompiles.is_some() != has_precompiles {
        return Err(MagnetarError::InvalidParams(
            "precompiles proof presence mismatch with public ROM",
        ));
    }
    if let Some(ref pre) = proof.precompiles {
        if pre.sha256_proof.is_some() != p_cfg.sha256
            || pre.keccak_proof.is_some() != p_cfg.keccak
            || pre.gf128_proof.is_some() != p_cfg.gf128
        {
            return Err(MagnetarError::InvalidParams(
                "precompile subproof presence mismatch with public ROM",
            ));
        }
    }
    let coproc_layout = MagnetarCoprocLayout {
        muldiv_log_rows: proof.muldiv.as_ref().map(|m| m.muldiv_proof.log_rows),
        sha256_log_rows: proof
            .precompiles
            .as_ref()
            .and_then(|p| p.sha256_proof.as_ref().map(|c| c.log_rows)),
        keccak_log_rows: proof
            .precompiles
            .as_ref()
            .and_then(|p| p.keccak_proof.as_ref().map(|c| c.log_rows)),
        gf128_log_rows: proof
            .precompiles
            .as_ref()
            .and_then(|p| p.gf128_proof.as_ref().map(|c| c.log_rows)),
    };
    let comp_bus_aux = 16 + ram_d + bc_d;
    let mut next_comp = comp_bus_aux + 1;
    let comp_muldiv = coproc_layout.muldiv_log_rows.map(|_| {
        let id = next_comp;
        next_comp += 1;
        id
    });
    let comp_sha256 = coproc_layout.sha256_log_rows.map(|_| {
        let id = next_comp;
        next_comp += 1;
        id
    });
    let comp_keccak = coproc_layout.keccak_log_rows.map(|_| {
        let id = next_comp;
        next_comp += 1;
        id
    });
    let comp_gf128 = coproc_layout.gf128_log_rows.map(|_| {
        let id = next_comp;
        next_comp += 1;
        id
    });

    let layout = magnetar_mosaic_layout(n, ram_addr_bits, bc_addr_bits, coproc_layout)?;
    if proof.commitment.log_size != layout.packed_log_len {
        return Err(MagnetarError::InvalidParams(
            "commitment log_size does not match layout",
        ));
    }
    let mut transcript = init_magnetar_transcript(
        rom,
        initial_ram_digest,
        n,
        bc_addr_bits,
        coproc_layout,
        segment_ctx_digest,
    );
    transcript.absorb_bytes(b"mosaic-root", &proof.commitment.root);

    let mut mosaic_claims: Vec<BitClaim> = Vec::with_capacity(96);

    // Step 2: Virtual Spartan + Cross-Step PC Continuity
    let vs_claims = verify_virtual_spartan_with_boundaries(
        rom.rom_base,
        rom.ram_base,
        vs_boundaries,
        n,
        rom.uses_bus_aux(),
        r1cs,
        &proof.virtual_spartan,
        &mut transcript,
    )?;
    if let Some(ba_eval) = vs_claims.bus_aux {
        push_word_claim(
            &mut mosaic_claims,
            comp_bus_aux,
            &vs_claims.r_bit,
            &vs_claims.r_cyc,
            ba_eval,
        );
    }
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
    let reg_twist_claims = verify_binary_twist_with_m0_eval(
        reg_cfg,
        Some(initial_regs_sparse),
        None,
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
    let ram_twist_claims = verify_binary_twist_with_m0_eval(
        ram_cfg,
        initial_ram,
        m0_resolver,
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
        &vs_claims.r_bit[0..5],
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

    // Step 5b: Optional GKR Grand-Product Bus + RV64M MulDiv Coprocessor
    let mut md_shout: Option<(Vec<Gf128>, Gf128, Gf128)> = None;
    if let Some(ref md) = proof.muldiv {
        let r_bus_bit = transcript.challenge_vec(6);
        let beta_v = transcript.challenge_vec(5);
        let beta_bus: [Gf128; 5] = beta_v.try_into().unwrap();
        let gamma_bus = transcript.challenge_gf128();

        let (r_gp_leaf, v_gp_leaf) = verify_grand_product(n, &md.cpu_gp_proof, &mut transcript)?;
        let r_cpu_leaf_prime =
            verify_bus_leaf(&r_gp_leaf, v_gp_leaf, &md.cpu_leaf_proof, &mut transcript)?;

        let expected_h = gamma_bus
            + beta_bus[0].mul_u64(TAG_MULDIV)
            + beta_bus[1] * md.cpu_op_eval
            + beta_bus[2] * md.cpu_words[0]
            + beta_bus[3] * md.cpu_words[1]
            + beta_bus[4] * md.cpu_words[2];
        if md.cpu_leaf_proof.h_eval != expected_h {
            return Err(MagnetarError::InvalidParams(
                "CPU bus leaf hash evaluation mismatch",
            ));
        }

        transcript.absorb_gf128_slice(b"cpu-bus-words", &md.cpu_words);
        transcript.absorb_gf128(b"cpu-bus-op", md.cpu_op_eval);
        push_word_claim(
            &mut mosaic_claims,
            0,
            &r_bus_bit,
            &r_cpu_leaf_prime,
            md.cpu_words[0],
        );
        push_word_claim(
            &mut mosaic_claims,
            1,
            &r_bus_bit,
            &r_cpu_leaf_prime,
            md.cpu_words[1],
        );
        push_word_claim(
            &mut mosaic_claims,
            comp_bus_aux,
            &r_bus_bit,
            &r_cpu_leaf_prime,
            md.cpu_words[2],
        );

        let md_r1cs = build_muldiv_r1cs();
        let (md_root_prod, md_claims) = verify_muldiv(
            comp_muldiv.unwrap(),
            &r_bus_bit,
            &beta_bus,
            gamma_bus,
            &md_r1cs,
            &md.muldiv_proof,
            &mut transcript,
        )?;
        if md.cpu_gp_proof.root_prod != md_root_prod {
            return Err(MagnetarError::InvalidParams(
                "CPU/MulDiv GKR Grand-Product root mismatch",
            ));
        }
        mosaic_claims.extend(md_claims);
        md_shout = Some((r_cpu_leaf_prime, md.cpu_leaf_proof.en_eval, md.cpu_op_eval));
    }

    // Step 5c: Optional Split (IN/OUT) GKR Grand-Product Bus + Precompiles
    let mut precompile_shout_owned: Option<(
        Vec<Gf128>,
        Gf128,
        Gf128,
        Gf128,
        Vec<Gf128>,
        Gf128,
        Gf128,
        Gf128,
    )> = None;
    if let Some(ref pre) = proof.precompiles {
        let r_in_bit = transcript.challenge_vec(6);
        let beta_in: [Gf128; 4] = transcript.challenge_vec(4).try_into().unwrap();
        let gamma_in = transcript.challenge_gf128();
        let r_out_bit = transcript.challenge_vec(6);
        let beta_out: [Gf128; 4] = transcript.challenge_vec(4).try_into().unwrap();
        let gamma_out = transcript.challenge_gf128();

        let (r_in_gp, v_in_gp) = verify_grand_product(n, &pre.cpu_in_gp, &mut transcript)?;
        let r_in_leaf =
            verify_bus_leaf(&r_in_gp, v_in_gp, &pre.cpu_in_leaf, &mut transcript)?;
        let expected_h_in = gamma_in
            + beta_in[0] * pre.cpu_in_tag_eval
            + beta_in[1] * pre.cpu_in_beat_eval
            + beta_in[2] * pre.cpu_in_words[0]
            + beta_in[3] * pre.cpu_in_words[1];
        if pre.cpu_in_leaf.h_eval != expected_h_in {
            return Err(MagnetarError::InvalidParams(
                "CPU precompile IN leaf hash mismatch",
            ));
        }
        transcript.absorb_gf128_slice(b"pc-in-words", &pre.cpu_in_words);
        transcript.absorb_gf128(b"pc-in-tag", pre.cpu_in_tag_eval);
        transcript.absorb_gf128(b"pc-in-beat", pre.cpu_in_beat_eval);
        push_word_claim(
            &mut mosaic_claims,
            5,
            &r_in_bit,
            &r_in_leaf,
            pre.cpu_in_words[0],
        );
        push_word_claim(
            &mut mosaic_claims,
            4,
            &r_in_bit,
            &r_in_leaf,
            pre.cpu_in_words[1],
        );

        let (r_out_gp, v_out_gp) = verify_grand_product(n, &pre.cpu_out_gp, &mut transcript)?;
        let r_out_leaf =
            verify_bus_leaf(&r_out_gp, v_out_gp, &pre.cpu_out_leaf, &mut transcript)?;
        let expected_h_out = gamma_out
            + beta_out[0] * pre.cpu_out_tag_eval
            + beta_out[1] * pre.cpu_out_beat_eval
            + beta_out[2] * pre.cpu_out_words[0]
            + beta_out[3] * pre.cpu_out_words[1];
        if pre.cpu_out_leaf.h_eval != expected_h_out {
            return Err(MagnetarError::InvalidParams(
                "CPU precompile OUT leaf hash mismatch",
            ));
        }
        transcript.absorb_gf128_slice(b"pc-out-words", &pre.cpu_out_words);
        transcript.absorb_gf128(b"pc-out-tag", pre.cpu_out_tag_eval);
        transcript.absorb_gf128(b"pc-out-beat", pre.cpu_out_beat_eval);
        push_word_claim(
            &mut mosaic_claims,
            5,
            &r_out_bit,
            &r_out_leaf,
            pre.cpu_out_words[0],
        );
        push_word_claim(
            &mut mosaic_claims,
            comp_bus_aux,
            &r_out_bit,
            &r_out_leaf,
            pre.cpu_out_words[1],
        );

        let mut expected_in_root = Gf128::ONE;
        let mut expected_out_root = Gf128::ONE;

        if let (Some(ref cp), Some(cid)) = (pre.sha256_proof.as_ref(), comp_sha256) {
            let sp = sha256_coproc_spec();
            let (in_r, out_r, cls) = verify_coproc_bus(
                &sp,
                cid,
                &r_in_bit,
                &beta_in,
                gamma_in,
                &r_out_bit,
                &beta_out,
                gamma_out,
                cp,
                &mut transcript,
            )?;
            expected_in_root *= in_r;
            expected_out_root *= out_r;
            mosaic_claims.extend(cls);
        }
        if let (Some(ref cp), Some(cid)) = (pre.keccak_proof.as_ref(), comp_keccak) {
            let sp = keccak_coproc_spec();
            let (in_r, out_r, cls) = verify_coproc_bus(
                &sp,
                cid,
                &r_in_bit,
                &beta_in,
                gamma_in,
                &r_out_bit,
                &beta_out,
                gamma_out,
                cp,
                &mut transcript,
            )?;
            expected_in_root *= in_r;
            expected_out_root *= out_r;
            mosaic_claims.extend(cls);
        }
        if let (Some(ref cp), Some(cid)) = (pre.gf128_proof.as_ref(), comp_gf128) {
            let sp = gf128_coproc_spec();
            let (in_r, out_r, cls) = verify_coproc_bus(
                &sp,
                cid,
                &r_in_bit,
                &beta_in,
                gamma_in,
                &r_out_bit,
                &beta_out,
                gamma_out,
                cp,
                &mut transcript,
            )?;
            expected_in_root *= in_r;
            expected_out_root *= out_r;
            mosaic_claims.extend(cls);
        }

        if pre.cpu_in_gp.root_prod != expected_in_root {
            return Err(MagnetarError::InvalidParams(
                "CPU/Precompile IN GKR Grand-Product root mismatch",
            ));
        }
        if pre.cpu_out_gp.root_prod != expected_out_root {
            return Err(MagnetarError::InvalidParams(
                "CPU/Precompile OUT GKR Grand-Product root mismatch",
            ));
        }
        precompile_shout_owned = Some((
            r_in_leaf,
            pre.cpu_in_leaf.en_eval,
            pre.cpu_in_tag_eval,
            pre.cpu_in_beat_eval,
            r_out_leaf,
            pre.cpu_out_leaf.en_eval,
            pre.cpu_out_tag_eval,
            pre.cpu_out_beat_eval,
        ));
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
        md_shout
            .as_ref()
            .map(|(r, en, op)| (r.as_slice(), *en, *op)),
        precompile_shout_owned.as_ref().map(|t| {
            (
                t.0.as_slice(),
                t.1,
                t.2,
                t.3,
                t.4.as_slice(),
                t.5,
                t.6,
                t.7,
            )
        }),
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

    Ok(MagnetarVerifyPrepared {
        layout,
        mosaic_claims,
        transcript,
        ram_r_bit: vs_claims.r_bit,
        ram_r_k: ram_twist_claims.r_k,
    })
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
        let bad_init = SparseInitialRam::from_pairs([(0u32, initial_ram.get(0) ^ 1)]);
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
        let oversized_ram =
            SparseInitialRam::from_pairs([((1u32 << rom.ram_addr_bits), 1u64)]);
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
            eval_s2_cycle_fast(&w, 0, rom_base, ram_base, &mut s2a, &mut s2b, &mut s2c);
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

    #[test]
    fn magnetar_28bit_2gib_sparse_ram_end_to_end_and_bounds() {
        use crate::rv64i::execute_compact_sparse;

        // 28-bit word RAM = 2 GiB starting at `0x8000_0000` (`[0x8000_0000 .. 0x1_0000_0000)`).
        // Program accesses word 0 (heap at 0x8000_0000) AND top-of-stack at 0xffff_fff8!
        let rom_base = 0x1000u64;
        let ram_base = 0x8000_0000u64;
        let top_word = (1u32 << 28) - 1;
        let prog = vec![
            // x10 = 0x8000_0000 (heap base) via lui 0x8000_0000
            enc(Op::Lui, 10, 0, 0, -0x8000_0000i64, 0),
            // Wait: 32-bit LUI sign-extends bit 31 to 64-bit; zero upper 32 bits with SLLI+SRLI:
            enc(Op::Slli, 10, 10, 0, 0, 32),
            enc(Op::Srli, 10, 10, 0, 0, 32),
            // x2 (sp) = 0x1_0000_0000 - 8 = 0x8000_0000 + 2GiB - 8: build (1 << 32) - 8
            enc(Op::Addi, 2, 0, 0, 1, 0),
            enc(Op::Slli, 2, 2, 0, 0, 32),
            enc(Op::Addi, 2, 2, 0, -8, 0),
            // Load initial word from heap[0], store modified to stack top (0xffff_fff8), load back!
            enc(Op::Ld, 11, 10, 0, 0, 0),
            enc(Op::Addi, 12, 11, 0, 100, 0),
            enc(Op::Sd, 0, 2, 12, 0, 0),
            enc(Op::Ld, 13, 2, 0, 0, 0),
            enc(Op::Ecall, 0, 0, 0, 0, 0),
        ];

        for ram_addr_bits in [24usize, 28usize] {
            let ram_bytes = 1u64 << (ram_addr_bits + 3);
            let stack_addr = ram_base + ram_bytes - 8;
            let cfg = MachineConfig {
                entry: rom_base,
                rom_base,
                ram_base,
                ram_size: usize::try_from(ram_bytes).unwrap(),
                stack_top: ram_base + ram_bytes,
                max_cycles: 64,
            };
            let prog_bits = if ram_addr_bits == 24 {
                // 24-bit = 128 MiB: stack_top = 0x8800_0000 - 8
                let mut p = prog.clone();
                // x2 = x10 + (1 << 27) - 8
                p[3] = enc(Op::Addi, 2, 0, 0, 1, 0);
                p[4] = enc(Op::Slli, 2, 2, 0, 0, 27);
                p[5] = enc(Op::Add, 2, 10, 2, 0, 0);
                p.insert(6, enc(Op::Addi, 2, 2, 0, -8, 0));
                p
            } else {
                prog.clone()
            };
            let _ = (top_word, stack_addr);
            let rom = preprocess_rv64i(&ProgramImage::new(rom_base, prog_bits), &cfg, ram_addr_bits).unwrap();
            let init = SparseInitialRam::from_pairs([(0u32, 777u64)]);
            let trace = execute_compact_sparse(&rom, &init, 32).unwrap();
            assert_eq!(trace.final_regs[11], 777);
            assert_eq!(trace.final_regs[13], 877);
            assert_eq!(
                *trace.ram_addr.iter().max().unwrap(),
                ((ram_bytes >> 3) - 1) as u32
            );

            let r1cs = build_dual_cpu_r1cs(rom_base, ram_base);
            let (proof, _) = prove_magnetar(&rom, trace, Some(&r1cs)).expect("24/28-bit prove failed");
            verify_magnetar(&rom, &init, &proof, Some(&r1cs))
                .expect("24/28-bit verify MUST pass!");
        }

        // Adversarial: accessing `ram_base + ram_bytes` (out of 24-bit 128 MiB bounds) MUST fail execution!
        let ram_bytes_24 = 1u64 << (24 + 3);
        let cfg24 = MachineConfig {
            entry: rom_base,
            rom_base,
            ram_base,
            ram_size: ram_bytes_24 as usize,
            stack_top: ram_base + ram_bytes_24,
            max_cycles: 32,
        };
        let oob_prog = vec![
            enc(Op::Lui, 10, 0, 0, -0x8000_0000i64, 0),
            enc(Op::Slli, 10, 10, 0, 0, 32),
            enc(Op::Srli, 10, 10, 0, 0, 32),
            enc(Op::Addi, 2, 0, 0, 1, 0),
            enc(Op::Slli, 2, 2, 0, 0, 27), // 128 MiB offset = first OOB byte!
            enc(Op::Add, 2, 10, 2, 0, 0),
            enc(Op::Ld, 1, 2, 0, 0, 0),
            enc(Op::Ecall, 0, 0, 0, 0, 0),
        ];
        let rom_oob = preprocess_rv64i(&ProgramImage::new(rom_base, oob_prog), &cfg24, 24).unwrap();
        assert!(execute_compact_sparse(&rom_oob, &SparseInitialRam::new(), 32).is_err());
    }

    #[test]
    fn magnetar_rv64im_end_to_end_prove_verify_and_tamper() {
        let rom_base = 0x1000u64;
        let ram_base = 0x1000_0000u64;
        let prog = vec![
            enc(Op::Addi, 1, 0, 0, -25, 0),
            enc(Op::Addi, 2, 0, 0, 7, 0),
            enc(Op::Mul, 3, 1, 2, 0, 0),    // -175
            enc(Op::Mulh, 4, 1, 2, 0, 0),   // -1
            enc(Op::Mulhsu, 5, 1, 2, 0, 0), // -1
            enc(Op::Mulhu, 6, 1, 2, 0, 0),  // 6
            enc(Op::Div, 7, 1, 2, 0, 0),    // -3
            enc(Op::Divu, 8, 1, 2, 0, 0),
            enc(Op::Rem, 9, 1, 2, 0, 0),    // -4
            enc(Op::Remu, 10, 1, 2, 0, 0),
            enc(Op::Mulw, 11, 1, 2, 0, 0),
            enc(Op::Divw, 12, 1, 2, 0, 0),
            enc(Op::Divuw, 13, 1, 2, 0, 0),
            enc(Op::Remw, 14, 1, 2, 0, 0),
            enc(Op::Remuw, 15, 1, 2, 0, 0),
            enc(Op::Div, 16, 1, 0, 0, 0), // div by zero -> -1
            enc(Op::Rem, 17, 1, 0, 0, 0), // rem by zero -> -25
            enc(Op::Ecall, 0, 0, 0, 0, 0),
        ];
        let image = ProgramImage::new(rom_base, prog);
        let cfg = MachineConfig {
            entry: rom_base,
            rom_base,
            ram_base,
            ram_size: 1 << 19,
            stack_top: ram_base + (1 << 19),
            max_cycles: 64,
        };
        let rom = preprocess_rv64i(&image, &cfg, 16).unwrap();
        assert!(rom.uses_muldiv());
        let init = SparseInitialRam::new();
        let trace = execute_compact(&rom, &[], 32).unwrap();
        assert_eq!(trace.muldiv_events.len(), 15);
        assert_eq!(trace.final_regs[3], (-175i64) as u64);

        let r1cs = build_dual_cpu_r1cs(rom_base, ram_base);
        let (proof, _) = prove_magnetar(&rom, trace, Some(&r1cs)).expect("rv64im prove failed");
        assert!(proof.muldiv.is_some());
        verify_magnetar(&rom, &init, &proof, Some(&r1cs)).expect("rv64im verify MUST pass");

        // Adversarial 1: omitting MulDiv bundle MUST be rejected!
        let mut p_none = proof.clone();
        p_none.muldiv = None;
        assert!(verify_magnetar(&rom, &init, &p_none, Some(&r1cs)).is_err());

        // Adversarial 2: corrupting CPU bus word / Grand-Product root / leaf en_eval MUST fail!
        let mut p_bad_word = proof.clone();
        p_bad_word.muldiv.as_mut().unwrap().cpu_words[2] += Gf128::ONE;
        assert!(verify_magnetar(&rom, &init, &p_bad_word, Some(&r1cs)).is_err());

        let mut p_bad_root = proof.clone();
        p_bad_root.muldiv.as_mut().unwrap().cpu_gp_proof.root_prod += Gf128::ONE;
        assert!(verify_magnetar(&rom, &init, &p_bad_root, Some(&r1cs)).is_err());

        let mut p_bad_vs = proof;
        *p_bad_vs.virtual_spartan.bus_aux_eval.as_mut().unwrap() += Gf128::ONE;
        assert!(verify_magnetar(&rom, &init, &p_bad_vs, Some(&r1cs)).is_err());
    }

    #[test]
    fn magnetar_precompiles_sha256_keccak_gf128_end_to_end_and_tamper() {
        use crate::rv64i::{check_dual_r1cs, execute_compact_sparse};
        use magnetar_spec::syscall::{SYS_GF128_MUL, SYS_KECCAK_PERMUTE, SYS_SHA256_COMPRESS};

        let rom_base = 0x1000u64;
        let ram_base = 0x1000_0000u64;

        // Initial RAM layout (word indices = byte offset / 8):
        // [0..4)  (bytes 0..32)    = SHA-256 initial IV (h0..h7)
        // [4..12) (bytes 32..96)   = SHA-256 "abc" block
        // [12..37)(bytes 96..296)  = Keccak-f[1600] all-zero state (25 u64s)
        // [38..40)(bytes 304..320) = GF(2^128) operand A
        // [40..42)(bytes 320..336) = GF(2^128) operand B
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
        let gf_expected = gf_a * gf_b;
        init_pairs.push((38, gf_a.0 as u64));
        init_pairs.push((39, (gf_a.0 >> 64) as u64));
        init_pairs.push((40, gf_b.0 as u64));
        init_pairs.push((41, (gf_b.0 >> 64) as u64));
        let init = SparseInitialRam::from_pairs(init_pairs);

        let prog = vec![
            // Mix in an RV64M Mul op too so MulDiv + all 3 precompiles co-exist in ONE trace!
            enc(Op::Addi, 1, 0, 0, 7, 0),
            enc(Op::Addi, 2, 0, 0, 13, 0),
            enc(Op::Mul, 3, 1, 2, 0, 0), // x3 = 91
            // x5 = ram_base
            enc(Op::Lui, 5, 0, 0, 0x1000_0000, 0),
            // 1) SHA-256 compress: a0 = x5 + 0, a1 = x5 + 32, a7 = SYS_SHA256_COMPRESS
            enc(Op::Add, 10, 5, 0, 0, 0),
            enc(Op::Addi, 11, 5, 0, 32, 0),
            enc(Op::Addi, 17, 0, 0, SYS_SHA256_COMPRESS as i64, 0),
            enc(Op::Ecall, 0, 0, 0, 0, 0),
            enc(Op::Lw, 20, 5, 0, 0, 0), // x20 = 0xba7816bf (zero/sign extended 32b)
            // 2) Keccak-f[1600]: a0 = x5 + 96, a7 = SYS_KECCAK_PERMUTE
            enc(Op::Addi, 10, 5, 0, 96, 0),
            enc(Op::Addi, 17, 0, 0, SYS_KECCAK_PERMUTE as i64, 0),
            enc(Op::Ecall, 0, 0, 0, 0, 0),
            enc(Op::Ld, 21, 5, 0, 96, 0), // x21 = lane[0] = 0xf1258f7940e1dde7
            // 3) GF(2^128) mul: a0 = x5 + 304, a1 = x5 + 320, a7 = SYS_GF128_MUL
            enc(Op::Addi, 10, 5, 0, 304, 0),
            enc(Op::Addi, 11, 5, 0, 320, 0),
            enc(Op::Addi, 17, 0, 0, SYS_GF128_MUL as i64, 0),
            enc(Op::Ecall, 0, 0, 0, 0, 0),
            enc(Op::Ld, 22, 5, 0, 304, 0), // c_lo
            enc(Op::Ld, 23, 5, 0, 312, 0), // c_hi
            // Clean exit (a7 = 93 = SYS_EXIT)
            enc(Op::Addi, 17, 0, 0, 93, 0),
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
        assert!(rom.uses_muldiv());
        assert!(rom.precompile_cfg.sha256);
        assert!(rom.precompile_cfg.keccak);
        assert!(rom.precompile_cfg.gf128);

        let trace = execute_compact_sparse(&rom, &init, 256).unwrap();
        check_dual_r1cs(&rom, &trace).unwrap();
        assert_eq!(trace.final_regs[3], 91);
        assert_eq!(trace.final_regs[20] as u32, 0xba7816bf);
        assert_eq!(trace.final_regs[21], 0xf125_8f79_40e1_dde7u64);
        assert_eq!(trace.final_regs[22], gf_expected.0 as u64);
        assert_eq!(trace.final_regs[23], (gf_expected.0 >> 64) as u64);
        assert_eq!(trace.muldiv_events.len(), 1);
        assert_eq!(trace.sha256_events.len(), 1);
        assert_eq!(trace.keccak_events.len(), 1);
        assert_eq!(trace.gf128_events.len(), 1);

        let r1cs = build_dual_cpu_r1cs(rom_base, ram_base);
        let (proof, _) =
            prove_magnetar(&rom, trace, Some(&r1cs)).expect("all-precompile prove failed");
        verify_magnetar(&rom, &init, &proof, Some(&r1cs)).expect("all-precompile verify MUST pass");

        // Adversarial 1: omitting precompiles bundle MUST be rejected!
        let mut p_no_pre = proof.clone();
        p_no_pre.precompiles = None;
        assert!(verify_magnetar(&rom, &init, &p_no_pre, Some(&r1cs)).is_err());

        // Adversarial 2: corrupting CPU IN word / OUT root MUST be rejected!
        let mut p_bad_in = proof.clone();
        p_bad_in.precompiles.as_mut().unwrap().cpu_in_words[1] += Gf128::ONE;
        assert!(verify_magnetar(&rom, &init, &p_bad_in, Some(&r1cs)).is_err());

        let mut p_bad_out_root = proof;
        p_bad_out_root.precompiles.as_mut().unwrap().cpu_out_gp.root_prod += Gf128::ONE;
        assert!(verify_magnetar(&rom, &init, &p_bad_out_root, Some(&r1cs)).is_err());
    }
}
