//! Canonical little-endian binary wire encoders for `magnetar-verifier-guest`.

use crate::bus::{BusLeafProof, GrandProductProof};
use crate::ccs::{CcsCoprocProof, DualCcsSpec};
use crate::continuation::{DeltaLinkProof, SegmentBoundary, SegmentProof, SegmentZkProof};
use crate::field::Gf128;
use crate::ligerito::{LevelProof, LigeritoConfig, LigeritoProof, LigeritoZkProof};
use crate::magnetar::{
    CommittedRomHeader, MagnetarMulDivProof, MagnetarPrecompilesProof, MagnetarProof,
    MagnetarZkProof, RomOpeningProof,
};
use crate::mem_cont::{
    MemContChallenges, MemContSegmentProof, MemGpHalfProof, MemScrubProof, MemScrubZkProof,
    MemTableProof, TableMProof,
};
use crate::merkle::PrunedMerkleProof;
use crate::mosaic::{MosaicProof, MosaicZkSharedProof};
use crate::precompile::{CoprocBusHalfProof, CoprocProof, CoprocR1csProof};
use crate::router::{ShiftRouterProof, StoreRouterProof};
use crate::rv64i::{HintTape, PreprocessedRom, ShiftOp, StoreKind, NUM_VIRTUAL_REGS};
use crate::sparse_ram::SparseInitialRam;
use crate::sumcheck::SumcheckProof;
use crate::tree_recursion::{
    CommittedProof, CommittedZkProof, ContinuationStatement, RecursionStatement,
};
use crate::twist_shout::{
    AddrBitsProof, AddrVirtProof, BinaryShoutProof, BinaryTwistProof, OneHotProof,
};
use crate::virtual_spartan::VirtualSpartanProof;
use crate::zk_sumcheck::{BlindedProductProof, ZkSmallVectorProof, ZkSumcheckProof};

struct WireWriter {
    buf: Vec<u8>,
}

impl WireWriter {
    fn new(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
        }
    }

    fn write_u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    fn write_bool(&mut self, v: bool) {
        self.write_u8(v as u8);
    }

    fn write_u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn write_u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn write_u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn write_usize(&mut self, v: usize) {
        self.write_u32(u32::try_from(v).expect("usize overflows u32 in wire format"));
    }

    fn write_hash(&mut self, h: &[u8; 32]) {
        self.buf.extend_from_slice(h);
    }

    fn write_gf128(&mut self, x: Gf128) {
        self.buf.extend_from_slice(&x.0.to_le_bytes());
    }

    fn align_to_8(&mut self) {
        while (self.buf.len() & 7) != 0 {
            self.buf.push(0);
        }
    }

    fn write_gf128_slice(&mut self, xs: &[Gf128]) {
        self.write_usize(xs.len());
        self.align_to_8();
        for &x in xs {
            self.write_gf128(x);
        }
    }

    fn write_gf128_raw<const N: usize>(&mut self, xs: &[Gf128; N]) {
        for &x in xs {
            self.write_gf128(x);
        }
    }

    fn write_option<T>(&mut self, opt: &Option<T>, f: impl FnOnce(&mut Self, &T)) {
        match opt {
            Some(v) => {
                self.write_bool(true);
                f(self, v);
            }
            None => self.write_bool(false),
        }
    }
}

fn write_sumcheck(w: &mut WireWriter, sc: &SumcheckProof) {
    w.write_usize(sc.rounds.len());
    for r in &sc.rounds {
        w.write_gf128_slice(&r.coeffs);
    }
}

fn write_merkle_proof(w: &mut WireWriter, mp: &PrunedMerkleProof) {
    w.write_usize(mp.siblings.len());
    w.align_to_8();
    for s in &mp.siblings {
        w.write_hash(s);
    }
}

fn write_level_proof(w: &mut WireWriter, lp: &LevelProof) {
    w.write_usize(lp.opened_rows.len());
    for row in &lp.opened_rows {
        w.write_gf128_slice(row);
    }
    write_merkle_proof(w, &lp.merkle_proof);
    w.write_u64(lp.pow_nonce);
}

fn write_ligerito_proof(w: &mut WireWriter, p: &LigeritoProof) {
    w.write_usize(p.col_eval_rounds.len());
    for r in &p.col_eval_rounds {
        w.write_gf128_slice(&r.coeffs);
    }
    write_level_proof(w, &p.initial_proof);
    w.write_gf128(p.initial_s);
    w.write_usize(p.recursive_commitments.len());
    for cm in &p.recursive_commitments {
        w.write_hash(cm);
    }
    w.write_usize(p.sumcheck_rounds.len());
    for r in &p.sumcheck_rounds {
        w.write_gf128_slice(&r.coeffs);
    }
    w.write_usize(p.recursive_proofs.len());
    for rp in &p.recursive_proofs {
        write_level_proof(w, rp);
    }
    w.write_gf128_slice(&p.recursive_s);
    w.write_gf128_slice(&p.yr);
    write_level_proof(w, &p.final_proof);
}

fn write_grand_product(w: &mut WireWriter, gp: &GrandProductProof) {
    w.write_usize(gp.log_len);
    w.write_gf128(gp.root_prod);
    w.write_gf128(gp.l1_0);
    w.write_gf128(gp.l1_1);
    w.write_usize(gp.layers.len());
    for l in &gp.layers {
        write_sumcheck(w, &l.sumcheck);
        w.write_gf128(l.u0);
        w.write_gf128(l.u1);
    }
}

fn write_bus_leaf(w: &mut WireWriter, lp: &BusLeafProof) {
    write_sumcheck(w, &lp.sumcheck);
    w.write_gf128(lp.en_eval);
    w.write_gf128(lp.h_eval);
}

fn write_onehot(w: &mut WireWriter, oh: &OneHotProof) {
    write_sumcheck(w, &oh.collision_proof);
    w.write_gf128_slice(&oh.evals_at_r);
    w.write_gf128_slice(&oh.evals_at_r_prime);
    write_sumcheck(w, &oh.row_sum_proof);
    w.write_gf128_slice(&oh.evals_at_rho);
}

fn write_addr_virt(w: &mut WireWriter, av: &AddrVirtProof) {
    write_sumcheck(w, &av.sumcheck);
    w.write_gf128_slice(&av.comp_evals);
}

fn write_binary_twist(w: &mut WireWriter, tw: &BinaryTwistProof) {
    w.write_option(&tw.inc_at_rcyc, |w, v| w.write_gf128(*v));
    write_sumcheck(w, &tw.rw_cyc_proof);
    write_sumcheck(w, &tw.rw_addr_proof);
    w.write_gf128_slice(&tw.rw_port_evals);
    w.write_gf128(tw.rw_val_eval);
    write_sumcheck(w, &tw.val_eval_proof);
    w.write_gf128(tw.val_wa_eval);
    w.write_gf128(tw.val_inc_eval);
    write_addr_virt(w, &tw.port_virt_proof);
    write_onehot(w, &tw.onehot_proof);
}

fn write_coproc_half(w: &mut WireWriter, half: &CoprocBusHalfProof) {
    write_grand_product(w, &half.gp_proof);
    write_bus_leaf(w, &half.leaf_proof);
    write_sumcheck(w, &half.bus_col_proof);
    w.write_gf128(half.bus_col_eval);
}

fn write_coproc(w: &mut WireWriter, cp: &CoprocProof) {
    w.write_usize(cp.log_rows);
    w.write_option(&cp.s1_row_proof, write_sumcheck);
    w.write_option(&cp.s2_row_proof, write_sumcheck);
    write_sumcheck(w, &cp.cyc_proof);
    w.write_gf128_raw(&cp.cyc_evals);
    write_sumcheck(w, &cp.inner_col_proof);
    w.write_gf128(cp.row_w_eval);
    write_coproc_half(w, &cp.in_bus);
    write_coproc_half(w, &cp.out_bus);
}

fn write_dual_ccs_spec(w: &mut WireWriter, sp: &DualCcsSpec) {
    let nb = sp.name.as_bytes();
    w.write_usize(nb.len());
    for &b in nb {
        w.write_u8(b);
    }
    w.write_u64(sp.tag);
    w.write_usize(sp.row_log_bits);
    w.write_usize(sp.bus_col_log_bits);
    w.write_usize(sp.log_rows_per_call);

    w.write_usize(sp.s1_log_rows);
    w.write_usize(sp.s1_matrices.len());
    for m in &sp.s1_matrices {
        w.write_u8(m.access as u8);
        w.write_usize(m.rows.len());
        for row in &m.rows {
            w.write_usize(row.len());
            for &c in row {
                w.write_u32(c);
            }
        }
    }
    w.write_usize(sp.s1_terms.len());
    for term in &sp.s1_terms {
        w.write_usize(term.len());
        for &mid in term {
            w.write_usize(mid);
        }
    }

    w.write_usize(sp.s2_log_rows);
    w.write_usize(sp.s2_matrices.len());
    for m in &sp.s2_matrices {
        w.write_u8(m.access as u8);
        w.write_usize(m.rows.len());
        for row in &m.rows {
            w.write_usize(row.len());
            for &(c, v) in row {
                w.write_u32(c);
                w.write_gf128(v);
            }
        }
    }
    w.write_usize(sp.s2_terms.len());
    for term in &sp.s2_terms {
        w.write_gf128(term.coeff);
        w.write_usize(term.matrices.len());
        for &mid in &term.matrices {
            w.write_usize(mid);
        }
    }

    w.write_usize(sp.in_log_beats);
    w.write_usize(sp.in_beat_valid.len());
    for &b in &sp.in_beat_valid {
        w.write_u8(b);
    }
    w.write_usize(sp.in_beat_word_cols.len());
    for wopt in &sp.in_beat_word_cols {
        w.write_option(wopt, |w, v| w.write_usize(*v));
    }

    w.write_usize(sp.out_log_beats);
    w.write_usize(sp.out_beat_valid.len());
    for &b in &sp.out_beat_valid {
        w.write_u8(b);
    }
    w.write_usize(sp.out_beat_word_cols.len());
    for wopt in &sp.out_beat_word_cols {
        w.write_option(wopt, |w, v| w.write_usize(*v));
    }
}

fn write_ccs_coproc_proof(w: &mut WireWriter, cp: &CcsCoprocProof) {
    let rel = &cp.ccs_proof;
    w.write_usize(rel.log_rows);
    w.write_option(&rel.s1_row_proof, write_sumcheck);
    w.write_option(&rel.s2_row_proof, write_sumcheck);
    write_sumcheck(w, &rel.inst_proof);
    w.write_gf128_slice(&rel.s1_matrix_evals);
    w.write_gf128_slice(&rel.s2_matrix_evals);
    write_sumcheck(w, &rel.cur_col_proof);
    w.write_gf128(rel.cur_w_eval);
    w.write_option(&rel.next_shift_proof, |w, nsp| {
        write_sumcheck(w, &nsp.inc_sc);
        w.write_gf128(nsp.next_comb_eval);
        write_sumcheck(w, &nsp.next_col_proof);
        w.write_gf128(nsp.next_w_eval);
    });
    write_coproc_half(w, &cp.in_bus);
    write_coproc_half(w, &cp.out_bus);
}

fn write_rom(w: &mut WireWriter, rom: &PreprocessedRom) {
    w.write_u64(rom.rom_base);
    w.write_u64(rom.ram_base);
    w.write_usize(rom.ram_addr_bits);
    w.write_u32(rom.entry_mpc);
    w.write_u32(rom.halt_mpc);
    w.write_u32(rom.trap_mpc);
    w.write_usize(rom.rom_addr_bits);
    let mut live_len = rom.entries.len();
    while live_len > 0 {
        let k = live_len - 1;
        let e = &rom.entries[k];
        if e.micro_pc == k as u32
            && e.fallthrough_mpc == rom.trap_mpc
            && e.branch_mpc == 0
            && e.arch_pc_half == 0
            && !e.is_first_uop
            && e.rs1 == 0
            && e.rs2 == 0
            && e.rd == 0
            && e.imm == 0
            && e.flags == 0
            && matches!(e.shift_op, ShiftOp::None)
            && e.shift_amt == 0
            && matches!(e.store_kind, StoreKind::None)
        {
            live_len -= 1;
        } else {
            break;
        }
    }
    w.write_usize(live_len);
    w.align_to_8();
    for e in &rom.entries[..live_len] {
        let s_op = match e.shift_op {
            ShiftOp::None => 0u64,
            ShiftOp::Sll64 => 1,
            ShiftOp::Srl64 => 2,
            ShiftOp::Sra64 => 3,
            ShiftOp::Sll32 => 4,
            ShiftOp::Srl32 => 5,
            ShiftOp::Sra32 => 6,
        };
        let s_kind = match e.store_kind {
            StoreKind::None => 0u64,
            StoreKind::Sb => 1,
            StoreKind::Sh => 2,
            StoreKind::Sw => 3,
            StoreKind::Sd => 4,
        };
        let w0 = e.meta_lo_word();
        let w1 = e.meta_hi_word();
        let w2 = e.imm;
        let w3 = (e.flags as u64)
            | (((e.rs1 & 0x3f) as u64) << 32)
            | (((e.rs2 & 0x3f) as u64) << 38)
            | (((e.rd & 0x3f) as u64) << 44)
            | (s_op << 50)
            | (((e.shift_amt & 0x3f) as u64) << 53)
            | (s_kind << 59);
        w.write_u64(w0);
        w.write_u64(w1);
        w.write_u64(w2);
        w.write_u64(w3);
    }
    w.write_bool(rom.precompile_cfg.sha256);
    w.write_bool(rom.precompile_cfg.keccak);
    w.write_bool(rom.precompile_cfg.gf128);
    w.write_bool(rom.precompile_cfg.gf128_dot);
    w.write_bool(rom.precompile_cfg.gf128_mul16);
    w.write_bool(rom.precompile_cfg.mul32_8);
    w.write_bool(rom.precompile_cfg.ntt_bfly8);
    w.write_bool(rom.precompile_cfg.blake3);
    w.write_bool(rom.precompile_cfg.uint256);
    w.write_bool(rom.precompile_cfg.m31_mul8);
    w.write_bool(rom.precompile_cfg.gfb254_mul);
    w.write_bool(rom.precompile_cfg.hint);
    w.write_u16(rom.precompile_cfg.custom_ccs_mask);
    if rom.precompile_cfg.custom_ccs_mask != 0 {
        w.write_hash(&rom.ccs_specs_digest);
        w.write_usize(rom.custom_ccs_specs.len());
        for sp in &rom.custom_ccs_specs {
            write_dual_ccs_spec(w, sp);
        }
    }
    let has_dma_ops = rom.dma_ops.iter().any(|&op| op != 0);
    w.write_bool(has_dma_ops);
    if has_dma_ops {
        let nnz = rom.dma_ops.iter().filter(|&&op| op != 0).count();
        w.write_usize(nnz);
        for (idx, &op) in rom.dma_ops.iter().enumerate() {
            if op != 0 {
                w.write_u32(idx as u32);
                w.write_u16(op);
            }
        }
    }
}

pub fn encode_preprocessed_rom(rom: &PreprocessedRom) -> Vec<u8> {
    let mut w = WireWriter::new(256 + rom.entries.len() * 34);
    write_rom(&mut w, rom);
    w.buf
}

fn write_sparse_ram(w: &mut WireWriter, ram: &SparseInitialRam) {
    w.write_usize(ram.entries.len());
    for &(idx, word) in &ram.entries {
        w.write_u32(idx);
        w.write_u64(word);
    }
}

pub fn encode_sparse_initial_ram(ram: &SparseInitialRam) -> Vec<u8> {
    let mut w = WireWriter::new(4 + ram.entries.len() * 12);
    write_sparse_ram(&mut w, ram);
    w.buf
}

#[allow(clippy::too_many_arguments)]
fn write_magnetar_core(
    w: &mut WireWriter,
    virtual_spartan: &VirtualSpartanProof,
    reg_twist: &BinaryTwistProof,
    reg_idx_evals: &[Gf128; 3],
    reg_idx_bits_proof: &AddrBitsProof,
    ram_twist: &BinaryTwistProof,
    ram_addr_bits_proof: &AddrBitsProof,
    shift_router: &ShiftRouterProof,
    store_router: &StoreRouterProof,
    muldiv: &Option<MagnetarMulDivProof>,
    precompiles: &Option<MagnetarPrecompilesProof>,
    bytecode_shout: &BinaryShoutProof,
    rom_opening: &Option<RomOpeningProof>,
) {
    let vs = virtual_spartan;
    write_sumcheck(w, &vs.s1_row_proof);
    write_sumcheck(w, &vs.s2_row_proof);
    write_sumcheck(w, &vs.cyc_proof);
    w.write_gf128_raw(&vs.cyc_evals);
    write_sumcheck(w, &vs.inner_bit_proof);
    w.write_gf128_raw(&vs.seg_evals);
    w.write_gf128(vs.bc_flags_eval);
    w.write_gf128(vs.ram_addr_eval);
    w.write_option(&vs.bus_aux_eval, |w, v| w.write_gf128(*v));
    w.write_gf128(vs.bc_meta_hi_eval);
    write_sumcheck(w, &vs.pc_cont_proof);
    w.write_gf128_raw(&vs.pc_cont_evals);
    write_sumcheck(w, &vs.pc_shift_proof);
    w.write_gf128_raw(&vs.pc_shift_evals);

    write_binary_twist(w, reg_twist);
    w.write_gf128_raw(reg_idx_evals);
    write_sumcheck(w, &reg_idx_bits_proof.sumcheck);
    w.write_gf128_slice(&reg_idx_bits_proof.comp_evals);

    write_binary_twist(w, ram_twist);
    write_sumcheck(w, &ram_addr_bits_proof.sumcheck);
    w.write_gf128_slice(&ram_addr_bits_proof.comp_evals);

    write_sumcheck(w, &shift_router.stage1_proof);
    w.write_gf128(shift_router.stage1_a_eval);
    write_sumcheck(w, &shift_router.stage2_proof);
    w.write_gf128_raw(&shift_router.stage2_evals);

    w.write_gf128(store_router.inc_ram_eval);
    write_sumcheck(w, &store_router.stage1_proof);
    w.write_gf128(store_router.stage1_a_eval);
    write_sumcheck(w, &store_router.stage2_proof);
    w.write_gf128_raw(&store_router.stage2_evals);

    w.write_option(muldiv, |w, md| {
        write_grand_product(w, &md.cpu_gp_proof);
        write_bus_leaf(w, &md.cpu_leaf_proof);
        w.write_gf128_raw(&md.cpu_words);
        w.write_gf128(md.cpu_op_eval);
        let mp = &md.muldiv_proof;
        w.write_usize(mp.log_rows);
        write_sumcheck(w, &mp.s1_row_proof);
        write_sumcheck(w, &mp.s2_row_proof);
        write_sumcheck(w, &mp.cyc_proof);
        w.write_gf128_raw(&mp.cyc_evals);
        write_sumcheck(w, &mp.inner_col_proof);
        w.write_gf128(mp.row_w_eval);
        write_grand_product(w, &mp.gp_proof);
        write_bus_leaf(w, &mp.leaf_proof);
        write_sumcheck(w, &mp.bus_col_proof);
        w.write_gf128(mp.bus_col_eval);
    });

    w.write_option(precompiles, |w, pre| {
        write_grand_product(w, &pre.cpu_in_gp);
        write_bus_leaf(w, &pre.cpu_in_leaf);
        w.write_gf128_raw(&pre.cpu_in_words);
        w.write_gf128(pre.cpu_in_tag_eval);
        w.write_gf128(pre.cpu_in_beat_eval);
        write_grand_product(w, &pre.cpu_out_gp);
        write_bus_leaf(w, &pre.cpu_out_leaf);
        w.write_gf128_raw(&pre.cpu_out_words);
        w.write_gf128(pre.cpu_out_tag_eval);
        w.write_gf128(pre.cpu_out_beat_eval);
        w.write_option(&pre.sha256_proof, write_coproc);
        w.write_option(&pre.keccak_proof, write_coproc);
        w.write_option(&pre.gf128_proof, write_coproc);
        w.write_option(&pre.gf128_dot_proof, write_coproc);
        w.write_option(&pre.gf128_mul16_proof, write_coproc);
        w.write_option(&pre.mul32_8_proof, write_coproc);
        w.write_option(&pre.ntt_bfly8_proof, write_coproc);
        w.write_option(&pre.blake3_proof, write_coproc);
        w.write_option(&pre.uint256_proof, write_coproc);
        w.write_option(&pre.m31_mul8_proof, write_coproc);
        w.write_option(&pre.gfb254_mul_proof, write_coproc);
        w.write_usize(pre.custom_ccs_proofs.len());
        for (slot, cp) in &pre.custom_ccs_proofs {
            w.write_u8(*slot);
            write_ccs_coproc_proof(w, cp);
        }
    });

    write_sumcheck(w, &bytecode_shout.read_proof);
    w.write_gf128_slice(&bytecode_shout.group_fetch_evals);
    write_addr_virt(w, &bytecode_shout.addr_virt_proof);
    write_onehot(w, &bytecode_shout.onehot_proof);
    w.write_option(rom_opening, write_rom_opening);
}

fn write_magnetar_proof(w: &mut WireWriter, proof: &MagnetarProof) {
    w.write_usize(proof.log_cycles);
    w.write_hash(&proof.commitment.root);
    w.write_usize(proof.commitment.log_size);
    write_magnetar_core(
        w,
        &proof.virtual_spartan,
        &proof.reg_twist,
        &proof.reg_idx_evals,
        &proof.reg_idx_bits_proof,
        &proof.ram_twist,
        &proof.ram_addr_bits_proof,
        &proof.shift_router,
        &proof.store_router,
        &proof.muldiv,
        &proof.precompiles,
        &proof.bytecode_shout,
        &proof.rom_opening,
    );
    write_mosaic_proof(w, &proof.mosaic_proof);
}

fn write_mosaic_proof(w: &mut WireWriter, mp: &MosaicProof) {
    write_sumcheck(w, &mp.batch_sumcheck);
    w.write_gf128(mp.v_g);
    w.write_gf128_slice(&mp.rs_partials);
    write_sumcheck(w, &mp.rs_sumcheck);
    w.write_gf128(mp.v_star);
    write_ligerito_proof(w, &mp.ligerito_proof);
}

fn write_rom_opening(w: &mut WireWriter, ro: &RomOpeningProof) {
    write_sumcheck(w, &ro.col_sumcheck);
    w.write_gf128(ro.rom_point_eval);
    write_mosaic_proof(w, &ro.mosaic_proof);
}

fn write_committed_rom_header(w: &mut WireWriter, hdr: &CommittedRomHeader) {
    write_committed_rom_header_with_ccs(w, hdr, &[]);
}

fn write_committed_rom_header_with_ccs(
    w: &mut WireWriter,
    hdr: &CommittedRomHeader,
    ccs_specs: &[DualCcsSpec],
) {
    w.write_u64(hdr.rom_base);
    w.write_u64(hdr.ram_base);
    w.write_usize(hdr.ram_addr_bits);
    w.write_u32(hdr.entry_mpc);
    w.write_u32(hdr.halt_mpc);
    w.write_u32(hdr.trap_mpc);
    w.write_usize(hdr.rom_addr_bits);
    w.write_bool(hdr.precompile_cfg.sha256);
    w.write_bool(hdr.precompile_cfg.keccak);
    w.write_bool(hdr.precompile_cfg.gf128);
    w.write_bool(hdr.precompile_cfg.gf128_dot);
    w.write_bool(hdr.precompile_cfg.gf128_mul16);
    w.write_bool(hdr.precompile_cfg.mul32_8);
    w.write_bool(hdr.precompile_cfg.ntt_bfly8);
    w.write_bool(hdr.precompile_cfg.blake3);
    w.write_bool(hdr.precompile_cfg.uint256);
    w.write_bool(hdr.precompile_cfg.m31_mul8);
    w.write_bool(hdr.precompile_cfg.gfb254_mul);
    w.write_bool(hdr.precompile_cfg.hint);
    w.write_u16(hdr.precompile_cfg.custom_ccs_mask);
    w.write_bool(hdr.uses_muldiv);
    w.write_hash(&hdr.rom_commitment.root);
    w.write_usize(hdr.rom_commitment.log_size);
    if hdr.precompile_cfg.custom_ccs_mask != 0 {
        w.write_hash(&hdr.ccs_specs_digest);
        w.write_usize(ccs_specs.len());
        for sp in ccs_specs {
            write_dual_ccs_spec(w, sp);
        }
    }
}

pub fn encode_committed_rom_header(hdr: &CommittedRomHeader) -> Vec<u8> {
    let mut w = WireWriter::new(128);
    write_committed_rom_header(&mut w, hdr);
    w.buf
}

pub fn encode_magnetar_proof(proof: &MagnetarProof) -> Vec<u8> {
    let mut w = WireWriter::new(64 * 1024);
    write_magnetar_proof(&mut w, proof);
    w.buf
}

fn write_delta_link(w: &mut WireWriter, d: &DeltaLinkProof) {
    w.write_gf128(d.delta_eval);
    write_sumcheck(w, &d.sumcheck);
    w.write_gf128(d.wa_eval);
    w.write_gf128(d.inc_eval);
    write_addr_virt(w, &d.addr_virt_proof);
}

fn write_committed_proof(w: &mut WireWriter, c: &CommittedProof) {
    write_magnetar_proof(w, &c.proof);
    for i in 0..NUM_VIRTUAL_REGS {
        w.write_u64(c.end_regs[i]);
    }
    write_delta_link(w, &c.reg_end_link);
}

pub fn encode_committed_proof(c: &CommittedProof) -> Vec<u8> {
    let mut w = WireWriter::new(64 * 1024);
    write_committed_proof(&mut w, c);
    w.buf
}

fn write_recursion_statement(w: &mut WireWriter, s: &RecursionStatement) {
    w.write_hash(&s.verifier_rom_digest);
    w.write_hash(&s.verifier_init_ram_digest);
    w.write_hash(&s.app_rom_digest);
    w.write_hash(&s.app_init_ram_digest);
    w.write_hash(&s.folded_io_digest);
    w.write_u64(s.num_verified_proofs);
    w.write_u64(s.recursion_depth);
}

pub fn encode_recursion_statement(s: &RecursionStatement) -> Vec<u8> {
    let mut w = WireWriter::new(176);
    write_recursion_statement(&mut w, s);
    w.buf
}

fn payload_to_hint_tape(payload: &[u8]) -> HintTape {
    let mut words = Vec::with_capacity(1 + (payload.len() + 7) / 8);
    words.push(payload.len() as u64);
    for chunk in payload.chunks(8) {
        let mut buf = [0u8; 8];
        buf[..chunk.len()].copy_from_slice(chunk);
        words.push(u64::from_le_bytes(buf));
    }
    HintTape::new(words)
}

pub fn encode_wrap_leaf_hint(
    verifier_rom_digest: &[u8; 32],
    verifier_init_ram_digest: &[u8; 32],
    app_rom: &PreprocessedRom,
    app_init_ram: &SparseInitialRam,
    leaf_proof: &CommittedProof,
) -> HintTape {
    let mut w = WireWriter::new(128 * 1024);
    w.write_u8(0);
    w.write_hash(verifier_rom_digest);
    w.write_hash(verifier_init_ram_digest);
    write_rom(&mut w, app_rom);
    write_sparse_ram(&mut w, app_init_ram);
    write_committed_proof(&mut w, leaf_proof);
    payload_to_hint_tape(&w.buf)
}

pub fn encode_merge_two_hint(
    verifier_rom_hdr: &CommittedRomHeader,
    verifier_init_ram: &SparseInitialRam,
    left_stmt: &RecursionStatement,
    left_proof: &CommittedProof,
    right_stmt: &RecursionStatement,
    right_proof: &CommittedProof,
) -> HintTape {
    let mut w = WireWriter::new(512 * 1024);
    w.write_u8(1);
    write_committed_rom_header(&mut w, verifier_rom_hdr);
    write_sparse_ram(&mut w, verifier_init_ram);
    write_recursion_statement(&mut w, left_stmt);
    write_committed_proof(&mut w, left_proof);
    write_recursion_statement(&mut w, right_stmt);
    write_committed_proof(&mut w, right_proof);
    payload_to_hint_tape(&w.buf)
}

pub fn encode_step_ivc_hint(
    verifier_rom_hdr: &CommittedRomHeader,
    verifier_init_ram: &SparseInitialRam,
    prev_stmt: &RecursionStatement,
    prev_proof: &CommittedProof,
    app_rom: &PreprocessedRom,
    app_init_ram: &SparseInitialRam,
    leaf_proof: &CommittedProof,
) -> HintTape {
    let mut w = WireWriter::new(512 * 1024);
    w.write_u8(2);
    write_committed_rom_header(&mut w, verifier_rom_hdr);
    write_sparse_ram(&mut w, verifier_init_ram);
    write_recursion_statement(&mut w, prev_stmt);
    write_committed_proof(&mut w, prev_proof);
    write_rom(&mut w, app_rom);
    write_sparse_ram(&mut w, app_init_ram);
    write_committed_proof(&mut w, leaf_proof);
    payload_to_hint_tape(&w.buf)
}

fn write_usize_slice(w: &mut WireWriter, xs: &[usize]) {
    w.write_usize(xs.len());
    for &x in xs {
        w.write_usize(x);
    }
}

fn write_zk_sumcheck(w: &mut WireWriter, sc: &ZkSumcheckProof) {
    w.write_gf128(sc.mask_sum);
    write_sumcheck(w, &sc.masked_rounds);
    w.write_gf128(sc.mask_eval);
}

fn write_zk_small_vector(w: &mut WireWriter, p: &ZkSmallVectorProof) {
    match &p.col_sc {
        None => w.write_bool(false),
        Some(sc) => {
            w.write_bool(true);
            w.write_gf128(sc.g_sum);
            write_sumcheck(w, &sc.masked_rounds);
            w.write_gf128_slice(&sc.z_g);
        }
    }
    w.write_gf128(p.s_u);
    w.write_gf128_slice(&p.m_masked);
    w.write_gf128_slice(&p.m_openings);
    write_merkle_proof(w, &p.m_merkle);
    w.write_gf128_slice(&p.u_openings);
    w.write_u64(p.pow_nonce);
}

fn write_blinded_product(w: &mut WireWriter, p: &BlindedProductProof) {
    w.write_gf128(p.a_blind);
    w.write_gf128(p.b_blind);
    w.write_gf128(p.c_blind);
    w.write_gf128(p.z);
}

fn write_ligerito_config(w: &mut WireWriter, cfg: &LigeritoConfig) {
    w.write_usize(cfg.log_size);
    w.write_usize(cfg.initial_log_m);
    w.write_usize(cfg.initial_k);
    write_usize_slice(w, &cfg.log_dims);
    write_usize_slice(w, &cfg.ks);
    w.write_usize(cfg.num_queries);
}

fn write_ligerito_zk_proof(w: &mut WireWriter, p: &LigeritoZkProof) {
    write_ligerito_config(w, &p.config);
    w.write_hash(&p.cm_sc_mask);
    w.write_usize(p.sc_mask_log_m);
    write_zk_sumcheck(w, &p.col_eval_sc);
    w.write_usize(p.recursive_commitments.len());
    w.align_to_8();
    for h in &p.recursive_commitments {
        w.write_hash(h);
    }
    write_level_proof(w, &p.initial_proof);
    w.write_gf128(p.initial_s);
    w.write_usize(p.recursive_proofs.len());
    for rp in &p.recursive_proofs {
        write_level_proof(w, rp);
    }
    w.write_gf128_slice(&p.recursive_s);
    w.write_usize(p.step_sumchecks.len());
    for sc in &p.step_sumchecks {
        write_zk_sumcheck(w, sc);
    }
    w.write_hash(&p.cm_yr_u);
    w.write_gf128(p.yr_s_u);
    w.write_gf128_slice(&p.yr_masked);
    w.write_gf128_slice(&p.yr_u_openings);
    write_merkle_proof(w, &p.yr_u_merkle);
    write_level_proof(w, &p.final_proof);
    w.write_option(&p.sc_mask_proof, write_zk_small_vector);
}

fn write_mosaic_zk_shared(w: &mut WireWriter, mp: &MosaicZkSharedProof) {
    write_sumcheck(w, &mp.batch_sumcheck);
    w.write_gf128(mp.v_g);
    w.write_gf128_slice(&mp.rs_partials);
    write_sumcheck(w, &mp.rs_sumcheck);
    w.write_gf128(mp.v_star);
    write_ligerito_zk_proof(w, &mp.ligerito_proof);
}

fn write_magnetar_zk_proof(w: &mut WireWriter, proof: &MagnetarZkProof) {
    w.write_usize(proof.log_cycles);
    w.write_hash(&proof.commitment.root);
    w.write_usize(proof.commitment.log_size);
    w.write_hash(&proof.cm_zk_aux);
    w.write_usize(proof.zk_aux_log_m);
    w.write_usize(proof.zk_num_rand_slots);
    w.write_usize(proof.zk_num_prods);
    w.write_gf128_slice(&proof.sc_masked_inits);
    w.write_usize(proof.zk_products.len());
    for bp in &proof.zk_products {
        write_blinded_product(w, bp);
    }
    write_magnetar_core(
        w,
        &proof.virtual_spartan,
        &proof.reg_twist,
        &proof.reg_idx_evals,
        &proof.reg_idx_bits_proof,
        &proof.ram_twist,
        &proof.ram_addr_bits_proof,
        &proof.shift_router,
        &proof.store_router,
        &proof.muldiv,
        &proof.precompiles,
        &proof.bytecode_shout,
        &proof.rom_opening,
    );
    write_mosaic_zk_shared(w, &proof.mosaic_zk_proof);
    write_zk_small_vector(w, &proof.zk_aux_proof);
}

/// Canonical wire encoder for a 120-bit ZK Magnetar proof.
pub fn encode_magnetar_zk_proof(proof: &MagnetarZkProof) -> Vec<u8> {
    let mut w = WireWriter::new(128 * 1024);
    write_magnetar_zk_proof(&mut w, proof);
    w.buf
}

fn write_committed_zk_proof(w: &mut WireWriter, c: &CommittedZkProof) {
    write_magnetar_zk_proof(w, &c.proof);
    for &word in &c.pub_out_words {
        w.write_u64(word);
    }
    write_delta_link(w, &c.reg_end_link);
}

/// Canonical wire encoder for a committed 120-bit ZK Magnetar proof.
pub fn encode_committed_zk_proof(c: &CommittedZkProof) -> Vec<u8> {
    let mut w = WireWriter::new(128 * 1024);
    write_committed_zk_proof(&mut w, c);
    w.buf
}

/// Hint encoder for bare-metal `WrapLeafZk` (`tag = 3`).
pub fn encode_wrap_leaf_zk_hint(
    verifier_rom_digest: &[u8; 32],
    verifier_init_ram_digest: &[u8; 32],
    app_rom: &PreprocessedRom,
    app_init_ram: &SparseInitialRam,
    leaf_proof: &CommittedZkProof,
) -> HintTape {
    let mut w = WireWriter::new(256 * 1024);
    w.write_u8(3);
    w.write_hash(verifier_rom_digest);
    w.write_hash(verifier_init_ram_digest);
    write_rom(&mut w, app_rom);
    write_sparse_ram(&mut w, app_init_ram);
    write_committed_zk_proof(&mut w, leaf_proof);
    payload_to_hint_tape(&w.buf)
}

/// Hint encoder for bare-metal `MergeTwoZk` (`tag = 4`).
pub fn encode_merge_two_zk_hint(
    verifier_rom_hdr: &CommittedRomHeader,
    verifier_init_ram: &SparseInitialRam,
    left_stmt: &RecursionStatement,
    left_proof: &CommittedZkProof,
    right_stmt: &RecursionStatement,
    right_proof: &CommittedZkProof,
) -> HintTape {
    let mut w = WireWriter::new(1024 * 1024);
    w.write_u8(4);
    write_committed_rom_header(&mut w, verifier_rom_hdr);
    write_sparse_ram(&mut w, verifier_init_ram);
    write_recursion_statement(&mut w, left_stmt);
    write_committed_zk_proof(&mut w, left_proof);
    write_recursion_statement(&mut w, right_stmt);
    write_committed_zk_proof(&mut w, right_proof);
    payload_to_hint_tape(&w.buf)
}

/// Hint encoder for bare-metal `StepIvcZk` (`tag = 5`).
pub fn encode_step_ivc_zk_hint(
    verifier_rom_hdr: &CommittedRomHeader,
    verifier_init_ram: &SparseInitialRam,
    prev_stmt: &RecursionStatement,
    prev_proof: &CommittedZkProof,
    app_rom: &PreprocessedRom,
    app_init_ram: &SparseInitialRam,
    leaf_proof: &CommittedZkProof,
) -> HintTape {
    let mut w = WireWriter::new(1024 * 1024);
    w.write_u8(5);
    write_committed_rom_header(&mut w, verifier_rom_hdr);
    write_sparse_ram(&mut w, verifier_init_ram);
    write_recursion_statement(&mut w, prev_stmt);
    write_committed_zk_proof(&mut w, prev_proof);
    write_rom(&mut w, app_rom);
    write_sparse_ram(&mut w, app_init_ram);
    write_committed_zk_proof(&mut w, leaf_proof);
    payload_to_hint_tape(&w.buf)
}

/// Hint encoder for bare-metal `WrapLeafCommittedRom` (`tag = 6`, succinct O(1) app ROM header).
pub fn encode_wrap_leaf_committed_rom_hint(
    verifier_rom_digest: &[u8; 32],
    verifier_init_ram_digest: &[u8; 32],
    app_rom_hdr: &CommittedRomHeader,
    app_init_ram: &SparseInitialRam,
    leaf_proof: &CommittedProof,
) -> HintTape {
    encode_wrap_leaf_committed_rom_with_ccs_hint(
        verifier_rom_digest,
        verifier_init_ram_digest,
        app_rom_hdr,
        &[],
        app_init_ram,
        leaf_proof,
    )
}

/// Hint encoder for bare-metal `WrapLeafCommittedRom` (`tag = 6`) with custom CCS specs.
pub fn encode_wrap_leaf_committed_rom_with_ccs_hint(
    verifier_rom_digest: &[u8; 32],
    verifier_init_ram_digest: &[u8; 32],
    app_rom_hdr: &CommittedRomHeader,
    app_ccs_specs: &[DualCcsSpec],
    app_init_ram: &SparseInitialRam,
    leaf_proof: &CommittedProof,
) -> HintTape {
    let mut w = WireWriter::new(128 * 1024);
    w.write_u8(6);
    w.write_hash(verifier_rom_digest);
    w.write_hash(verifier_init_ram_digest);
    write_committed_rom_header_with_ccs(&mut w, app_rom_hdr, app_ccs_specs);
    write_sparse_ram(&mut w, app_init_ram);
    write_committed_proof(&mut w, leaf_proof);
    payload_to_hint_tape(&w.buf)
}

/// Hint encoder for bare-metal `StepIvcCommittedRom` (`tag = 7`, succinct O(1) app ROM header).
pub fn encode_step_ivc_committed_rom_hint(
    verifier_rom_hdr: &CommittedRomHeader,
    verifier_init_ram: &SparseInitialRam,
    prev_stmt: &RecursionStatement,
    prev_proof: &CommittedProof,
    app_rom_hdr: &CommittedRomHeader,
    app_init_ram: &SparseInitialRam,
    leaf_proof: &CommittedProof,
) -> HintTape {
    let mut w = WireWriter::new(512 * 1024);
    w.write_u8(7);
    write_committed_rom_header(&mut w, verifier_rom_hdr);
    write_sparse_ram(&mut w, verifier_init_ram);
    write_recursion_statement(&mut w, prev_stmt);
    write_committed_proof(&mut w, prev_proof);
    write_committed_rom_header(&mut w, app_rom_hdr);
    write_sparse_ram(&mut w, app_init_ram);
    write_committed_proof(&mut w, leaf_proof);
    payload_to_hint_tape(&w.buf)
}

/// Hint encoder for bare-metal `WrapLeafZkCommittedRom` (`tag = 8`, succinct O(1) app ROM header).
pub fn encode_wrap_leaf_zk_committed_rom_hint(
    verifier_rom_digest: &[u8; 32],
    verifier_init_ram_digest: &[u8; 32],
    app_rom_hdr: &CommittedRomHeader,
    app_init_ram: &SparseInitialRam,
    leaf_proof: &CommittedZkProof,
) -> HintTape {
    encode_wrap_leaf_zk_committed_rom_with_ccs_hint(
        verifier_rom_digest,
        verifier_init_ram_digest,
        app_rom_hdr,
        &[],
        app_init_ram,
        leaf_proof,
    )
}

/// Hint encoder for bare-metal `WrapLeafZkCommittedRom` (`tag = 8`) with custom CCS specs.
pub fn encode_wrap_leaf_zk_committed_rom_with_ccs_hint(
    verifier_rom_digest: &[u8; 32],
    verifier_init_ram_digest: &[u8; 32],
    app_rom_hdr: &CommittedRomHeader,
    app_ccs_specs: &[DualCcsSpec],
    app_init_ram: &SparseInitialRam,
    leaf_proof: &CommittedZkProof,
) -> HintTape {
    let mut w = WireWriter::new(256 * 1024);
    w.write_u8(8);
    w.write_hash(verifier_rom_digest);
    w.write_hash(verifier_init_ram_digest);
    write_committed_rom_header_with_ccs(&mut w, app_rom_hdr, app_ccs_specs);
    write_sparse_ram(&mut w, app_init_ram);
    write_committed_zk_proof(&mut w, leaf_proof);
    payload_to_hint_tape(&w.buf)
}

/// Hint encoder for bare-metal `StepIvcZkCommittedRom` (`tag = 9`, succinct O(1) app ROM header).
pub fn encode_step_ivc_zk_committed_rom_hint(
    verifier_rom_hdr: &CommittedRomHeader,
    verifier_init_ram: &SparseInitialRam,
    prev_stmt: &RecursionStatement,
    prev_proof: &CommittedZkProof,
    app_rom_hdr: &CommittedRomHeader,
    app_init_ram: &SparseInitialRam,
    leaf_proof: &CommittedZkProof,
) -> HintTape {
    let mut w = WireWriter::new(1024 * 1024);
    w.write_u8(9);
    write_committed_rom_header(&mut w, verifier_rom_hdr);
    write_sparse_ram(&mut w, verifier_init_ram);
    write_recursion_statement(&mut w, prev_stmt);
    write_committed_zk_proof(&mut w, prev_proof);
    write_committed_rom_header(&mut w, app_rom_hdr);
    write_sparse_ram(&mut w, app_init_ram);
    write_committed_zk_proof(&mut w, leaf_proof);
    payload_to_hint_tape(&w.buf)
}

// ============================================================================
// P1: Continuation-to-Tree-Recursion Wire Encoders (Tags 0..5)
// ============================================================================

fn write_segment_boundary(w: &mut WireWriter, b: &SegmentBoundary) {
    w.write_u64(b.seg_idx as u64);
    w.write_usize(b.log_cycles);
    w.write_u64(b.active_cycles as u64);
    w.write_u32(b.start_mpc);
    w.write_u32(b.final_mpc);
    w.write_u32(b.next_mpc);
    w.write_u32(b.next_arch_first_u32);
    for &r in &b.start_regs {
        w.write_u64(r);
    }
    for &r in &b.end_regs {
        w.write_u64(r);
    }
}

fn write_mem_cont_challenges(w: &mut WireWriter, ch: &MemContChallenges) {
    w.write_gf128(ch.gamma);
    w.write_gf128_raw(&ch.beta);
    w.write_gf128_raw(&ch.r_bit6);
}

fn write_continuation_statement(w: &mut WireWriter, s: &ContinuationStatement) {
    w.write_hash(&s.leaf_verifier_rom_digest);
    w.write_hash(&s.leaf_verifier_init_ram_digest);
    w.write_hash(&s.verifier_rom_digest);
    w.write_hash(&s.verifier_init_ram_digest);
    w.write_hash(&s.app_rom_digest);
    w.write_hash(&s.app_init_ram_digest);
    w.write_u64(s.window_log_cycles);
    w.write_u64(s.total_segments);
    w.write_u64(s.start_seg_idx);
    w.write_u64(s.end_seg_idx);
    w.write_u32(s.start_mpc);
    w.write_u32(s.final_mpc);
    w.write_u32(s.next_mpc);
    w.write_u8(s.is_finalized);
    w.write_hash(&s.start_regs_digest);
    w.write_hash(&s.end_regs_digest);
    w.write_hash(&s.cm_root);
    w.write_hash(&s.global_ch_digest);
    w.write_u64(s.read_prod[0]);
    w.write_u64(s.read_prod[1]);
    w.write_u64(s.write_prod[0]);
    w.write_u64(s.write_prod[1]);
    w.write_hash(&s.pub_io_digest);
}

/// Canonical wire encoder for a [`ContinuationStatement`].
pub fn encode_continuation_statement(s: &ContinuationStatement) -> Vec<u8> {
    let mut w = WireWriter::new(400);
    write_continuation_statement(&mut w, s);
    w.buf
}

fn write_coproc_r1cs(w: &mut WireWriter, r: &CoprocR1csProof) {
    w.write_usize(r.log_rows);
    w.write_option(&r.s1_row_proof, write_sumcheck);
    w.write_option(&r.s2_row_proof, write_sumcheck);
    write_sumcheck(w, &r.cyc_proof);
    w.write_gf128_raw(&r.cyc_evals);
    write_sumcheck(w, &r.inner_col_proof);
    w.write_gf128(r.row_w_eval);
}

fn write_mem_table(w: &mut WireWriter, t: &MemTableProof) {
    w.write_usize(t.log_rows);
    write_coproc_r1cs(w, &t.r1cs);
    w.write_gf128(t.not_row0_eval);
    w.write_gf128(t.shift_v_f);
    write_sumcheck(w, &t.shift_sumcheck);
    w.write_gf128(t.shift_f_addr);
    w.write_gf128(t.shift_f_en);
    w.write_gf128(t.shift_g_addr);
    w.write_gf128(t.shift_g_en);
    write_sumcheck(w, &t.oh_sc);
    w.write_gf128_slice(&t.oh_evals);
    w.write_gf128_slice(&t.addr_bit_evals);
}

fn write_table_m(w: &mut WireWriter, m: &TableMProof) {
    write_sumcheck(w, &m.sc);
    w.write_gf128(m.en_eval);
    w.write_gf128_slice(&m.word_evals);
    w.write_gf128_slice(&m.oh_evals);
}

fn write_mem_gp_half(w: &mut WireWriter, g: &MemGpHalfProof) {
    w.write_gf128(g.root_prod);
    write_grand_product(w, &g.gp);
    write_bus_leaf(w, &g.leaf);
    w.write_gf128_slice(&g.words);
}

fn write_mem_cont_segment(w: &mut WireWriter, m: &MemContSegmentProof) {
    write_mem_table(w, &m.table);
    write_sumcheck(w, &m.comp_sumcheck);
    w.write_gf128(m.comp_v_ra);
    w.write_gf128(m.comp_v_valid);
    write_addr_virt(w, &m.comp_ra_virt);
    write_sumcheck(w, &m.comp_valid_sc);
    w.write_gf128(m.comp_valid_en);
    w.write_gf128_slice(&m.comp_valid_oh);
    w.write_gf128(m.m_init_eval);
    write_table_m(w, &m.m_init_proof);
    write_delta_link(w, &m.delta_link);
    write_table_m(w, &m.delta_table_proof);
    write_mem_gp_half(w, &m.read_bus);
    write_mem_gp_half(w, &m.write_bus);
}

fn write_segment_proof(w: &mut WireWriter, s: &SegmentProof) {
    write_segment_boundary(w, &s.boundary);
    write_magnetar_proof(w, &s.proof);
    write_delta_link(w, &s.reg_end_link);
    write_mem_cont_segment(w, &s.mem_cont);
}

fn write_segment_zk_proof(w: &mut WireWriter, s: &SegmentZkProof) {
    write_segment_boundary(w, &s.boundary);
    w.write_hash(&s.boundary_salt);
    w.write_hash(&s.boundary_commitment.digest);
    w.write_hash(&s.start_link_salt);
    w.write_hash(&s.end_link_salt);
    write_magnetar_zk_proof(w, &s.proof);
    write_delta_link(w, &s.reg_end_link);
    write_mem_cont_segment(w, &s.mem_cont);
}

fn write_mem_scrub_proof(w: &mut WireWriter, s: &MemScrubProof) {
    w.write_hash(&s.commitment.root);
    w.write_usize(s.commitment.log_size);
    write_mem_table(w, &s.table);
    w.write_gf128(s.init_ram_eval);
    write_table_m(w, &s.init_ram_proof);
    write_mem_gp_half(w, &s.init_write_bus);
    write_mem_gp_half(w, &s.final_read_bus);
    write_mosaic_proof(w, &s.mosaic_proof);
}

fn write_mem_scrub_zk_proof(w: &mut WireWriter, s: &MemScrubZkProof) {
    w.write_hash(&s.commitment.root);
    w.write_usize(s.commitment.log_size);
    w.write_hash(&s.cm_zk_aux);
    w.write_usize(s.zk_aux_log_m);
    w.write_usize(s.zk_num_rand_slots);
    w.write_usize(s.zk_num_prods);
    w.write_gf128_slice(&s.zk_sc_inits);
    w.write_usize(s.zk_products.len());
    for bp in &s.zk_products {
        write_blinded_product(w, bp);
    }
    write_mem_table(w, &s.table);
    w.write_gf128(s.init_ram_eval);
    write_table_m(w, &s.init_ram_proof);
    write_mem_gp_half(w, &s.init_write_bus);
    write_mem_gp_half(w, &s.final_read_bus);
    write_mosaic_zk_shared(w, &s.mosaic_zk_proof);
    write_zk_small_vector(w, &s.zk_aux_proof);
}

fn write_opt_leaf_verifier(
    w: &mut WireWriter,
    opt: Option<(&CommittedRomHeader, &SparseInitialRam)>,
) {
    match opt {
        None => w.write_bool(false),
        Some((hdr, ram)) => {
            w.write_bool(true);
            write_committed_rom_header(w, hdr);
            write_sparse_ram(w, ram);
        }
    }
}

/// Raw wire payload for `WrapContSeg` (`tag = 0`, Non-ZK lift).
#[allow(clippy::too_many_arguments)]
pub fn encode_wrap_cont_seg_bytes(
    leaf_verifier_rom_digest: &[u8; 32],
    leaf_verifier_init_ram_digest: &[u8; 32],
    join_verifier_rom_digest: &[u8; 32],
    join_verifier_init_ram_digest: &[u8; 32],
    app_rom: &PreprocessedRom,
    app_init_ram_digest: &[u8; 32],
    window_log_cycles: u64,
    total_segments: u64,
    global_ch: &MemContChallenges,
    seg: &SegmentProof,
) -> Vec<u8> {
    let mut w = WireWriter::new(256 * 1024);
    w.write_u8(0);
    w.write_hash(leaf_verifier_rom_digest);
    w.write_hash(leaf_verifier_init_ram_digest);
    w.write_hash(join_verifier_rom_digest);
    w.write_hash(join_verifier_init_ram_digest);
    write_rom(&mut w, app_rom);
    w.write_hash(app_init_ram_digest);
    w.write_u64(window_log_cycles);
    w.write_u64(total_segments);
    write_mem_cont_challenges(&mut w, global_ch);
    write_segment_proof(&mut w, seg);
    w.buf
}

/// Hint encoder for bare-metal `WrapContSeg` (`tag = 0`, Non-ZK lift).
#[allow(clippy::too_many_arguments)]
pub fn encode_wrap_cont_seg_hint(
    leaf_verifier_rom_digest: &[u8; 32],
    leaf_verifier_init_ram_digest: &[u8; 32],
    join_verifier_rom_digest: &[u8; 32],
    join_verifier_init_ram_digest: &[u8; 32],
    app_rom: &PreprocessedRom,
    app_init_ram_digest: &[u8; 32],
    window_log_cycles: u64,
    total_segments: u64,
    global_ch: &MemContChallenges,
    seg: &SegmentProof,
) -> HintTape {
    payload_to_hint_tape(&encode_wrap_cont_seg_bytes(
        leaf_verifier_rom_digest,
        leaf_verifier_init_ram_digest,
        join_verifier_rom_digest,
        join_verifier_init_ram_digest,
        app_rom,
        app_init_ram_digest,
        window_log_cycles,
        total_segments,
        global_ch,
        seg,
    ))
}

/// Raw wire payload for `WrapContSegCommittedRom` (`tag = 6`, Non-ZK lift with O(1) CommittedRomHeader).
#[allow(clippy::too_many_arguments)]
pub fn encode_wrap_cont_seg_committed_rom_bytes(
    leaf_verifier_rom_digest: &[u8; 32],
    leaf_verifier_init_ram_digest: &[u8; 32],
    join_verifier_rom_digest: &[u8; 32],
    join_verifier_init_ram_digest: &[u8; 32],
    app_rom_hdr: &CommittedRomHeader,
    app_init_ram_digest: &[u8; 32],
    window_log_cycles: u64,
    total_segments: u64,
    global_ch: &MemContChallenges,
    seg: &SegmentProof,
) -> Vec<u8> {
    let mut w = WireWriter::new(256 * 1024);
    w.write_u8(6);
    w.write_hash(leaf_verifier_rom_digest);
    w.write_hash(leaf_verifier_init_ram_digest);
    w.write_hash(join_verifier_rom_digest);
    w.write_hash(join_verifier_init_ram_digest);
    write_committed_rom_header(&mut w, app_rom_hdr);
    w.write_hash(app_init_ram_digest);
    w.write_u64(window_log_cycles);
    w.write_u64(total_segments);
    write_mem_cont_challenges(&mut w, global_ch);
    write_segment_proof(&mut w, seg);
    w.buf
}

/// Hint encoder for bare-metal `WrapContSegCommittedRom` (`tag = 6`, Non-ZK lift).
#[allow(clippy::too_many_arguments)]
pub fn encode_wrap_cont_seg_committed_rom_hint(
    leaf_verifier_rom_digest: &[u8; 32],
    leaf_verifier_init_ram_digest: &[u8; 32],
    join_verifier_rom_digest: &[u8; 32],
    join_verifier_init_ram_digest: &[u8; 32],
    app_rom_hdr: &CommittedRomHeader,
    app_init_ram_digest: &[u8; 32],
    window_log_cycles: u64,
    total_segments: u64,
    global_ch: &MemContChallenges,
    seg: &SegmentProof,
) -> HintTape {
    payload_to_hint_tape(&encode_wrap_cont_seg_committed_rom_bytes(
        leaf_verifier_rom_digest,
        leaf_verifier_init_ram_digest,
        join_verifier_rom_digest,
        join_verifier_init_ram_digest,
        app_rom_hdr,
        app_init_ram_digest,
        window_log_cycles,
        total_segments,
        global_ch,
        seg,
    ))
}

/// Raw wire payload for `MergeCont` (`tag = 1`, Non-ZK join).
#[allow(clippy::too_many_arguments)]
pub fn encode_merge_cont_bytes(
    join_verifier_rom_hdr: &CommittedRomHeader,
    join_verifier_init_ram: &SparseInitialRam,
    opt_leaf_verifier: Option<(&CommittedRomHeader, &SparseInitialRam)>,
    left_stmt: &ContinuationStatement,
    left_proof: &CommittedProof,
    right_stmt: &ContinuationStatement,
    right_proof: &CommittedProof,
) -> Vec<u8> {
    let mut w = WireWriter::new(512 * 1024);
    w.write_u8(1);
    write_committed_rom_header(&mut w, join_verifier_rom_hdr);
    write_sparse_ram(&mut w, join_verifier_init_ram);
    write_opt_leaf_verifier(&mut w, opt_leaf_verifier);
    write_continuation_statement(&mut w, left_stmt);
    write_committed_proof(&mut w, left_proof);
    write_continuation_statement(&mut w, right_stmt);
    write_committed_proof(&mut w, right_proof);
    w.buf
}

/// Hint encoder for bare-metal `MergeCont` (`tag = 1`, Non-ZK join).
#[allow(clippy::too_many_arguments)]
pub fn encode_merge_cont_hint(
    join_verifier_rom_hdr: &CommittedRomHeader,
    join_verifier_init_ram: &SparseInitialRam,
    opt_leaf_verifier: Option<(&CommittedRomHeader, &SparseInitialRam)>,
    left_stmt: &ContinuationStatement,
    left_proof: &CommittedProof,
    right_stmt: &ContinuationStatement,
    right_proof: &CommittedProof,
) -> HintTape {
    payload_to_hint_tape(&encode_merge_cont_bytes(
        join_verifier_rom_hdr,
        join_verifier_init_ram,
        opt_leaf_verifier,
        left_stmt,
        left_proof,
        right_stmt,
        right_proof,
    ))
}

/// Raw wire payload for `FinalizeCont` (`tag = 2`, Non-ZK join).
#[allow(clippy::too_many_arguments)]
pub fn encode_finalize_cont_bytes(
    join_verifier_rom_hdr: &CommittedRomHeader,
    join_verifier_init_ram: &SparseInitialRam,
    opt_leaf_verifier: Option<(&CommittedRomHeader, &SparseInitialRam)>,
    acc_stmt: &ContinuationStatement,
    acc_proof: &CommittedProof,
    app_init_ram: &SparseInitialRam,
    ram_addr_bits: usize,
    mem_scrub: &MemScrubProof,
) -> Vec<u8> {
    let mut w = WireWriter::new(512 * 1024);
    w.write_u8(2);
    write_committed_rom_header(&mut w, join_verifier_rom_hdr);
    write_sparse_ram(&mut w, join_verifier_init_ram);
    write_opt_leaf_verifier(&mut w, opt_leaf_verifier);
    write_continuation_statement(&mut w, acc_stmt);
    write_committed_proof(&mut w, acc_proof);
    write_sparse_ram(&mut w, app_init_ram);
    w.write_usize(ram_addr_bits);
    write_mem_scrub_proof(&mut w, mem_scrub);
    w.buf
}

/// Hint encoder for bare-metal `FinalizeCont` (`tag = 2`, Non-ZK join).
#[allow(clippy::too_many_arguments)]
pub fn encode_finalize_cont_hint(
    join_verifier_rom_hdr: &CommittedRomHeader,
    join_verifier_init_ram: &SparseInitialRam,
    opt_leaf_verifier: Option<(&CommittedRomHeader, &SparseInitialRam)>,
    acc_stmt: &ContinuationStatement,
    acc_proof: &CommittedProof,
    app_init_ram: &SparseInitialRam,
    ram_addr_bits: usize,
    mem_scrub: &MemScrubProof,
) -> HintTape {
    payload_to_hint_tape(&encode_finalize_cont_bytes(
        join_verifier_rom_hdr,
        join_verifier_init_ram,
        opt_leaf_verifier,
        acc_stmt,
        acc_proof,
        app_init_ram,
        ram_addr_bits,
        mem_scrub,
    ))
}

/// Raw wire payload for `WrapContSegZk` (`tag = 3`, 120-bit ZK lift).
#[allow(clippy::too_many_arguments)]
pub fn encode_wrap_cont_seg_zk_bytes(
    leaf_verifier_rom_digest: &[u8; 32],
    leaf_verifier_init_ram_digest: &[u8; 32],
    join_verifier_rom_digest: &[u8; 32],
    join_verifier_init_ram_digest: &[u8; 32],
    app_rom: &PreprocessedRom,
    app_init_ram_digest: &[u8; 32],
    window_log_cycles: u64,
    total_segments: u64,
    global_ch: &MemContChallenges,
    seg: &SegmentZkProof,
) -> Vec<u8> {
    let mut w = WireWriter::new(512 * 1024);
    w.write_u8(3);
    w.write_hash(leaf_verifier_rom_digest);
    w.write_hash(leaf_verifier_init_ram_digest);
    w.write_hash(join_verifier_rom_digest);
    w.write_hash(join_verifier_init_ram_digest);
    write_rom(&mut w, app_rom);
    w.write_hash(app_init_ram_digest);
    w.write_u64(window_log_cycles);
    w.write_u64(total_segments);
    write_mem_cont_challenges(&mut w, global_ch);
    write_segment_zk_proof(&mut w, seg);
    w.buf
}

/// Hint encoder for bare-metal `WrapContSegZk` (`tag = 3`, 120-bit ZK lift).
#[allow(clippy::too_many_arguments)]
pub fn encode_wrap_cont_seg_zk_hint(
    leaf_verifier_rom_digest: &[u8; 32],
    leaf_verifier_init_ram_digest: &[u8; 32],
    join_verifier_rom_digest: &[u8; 32],
    join_verifier_init_ram_digest: &[u8; 32],
    app_rom: &PreprocessedRom,
    app_init_ram_digest: &[u8; 32],
    window_log_cycles: u64,
    total_segments: u64,
    global_ch: &MemContChallenges,
    seg: &SegmentZkProof,
) -> HintTape {
    payload_to_hint_tape(&encode_wrap_cont_seg_zk_bytes(
        leaf_verifier_rom_digest,
        leaf_verifier_init_ram_digest,
        join_verifier_rom_digest,
        join_verifier_init_ram_digest,
        app_rom,
        app_init_ram_digest,
        window_log_cycles,
        total_segments,
        global_ch,
        seg,
    ))
}

/// Raw wire payload for `WrapContSegZkCommittedRom` (`tag = 7`, 120-bit ZK lift with O(1) CommittedRomHeader).
#[allow(clippy::too_many_arguments)]
pub fn encode_wrap_cont_seg_zk_committed_rom_bytes(
    leaf_verifier_rom_digest: &[u8; 32],
    leaf_verifier_init_ram_digest: &[u8; 32],
    join_verifier_rom_digest: &[u8; 32],
    join_verifier_init_ram_digest: &[u8; 32],
    app_rom_hdr: &CommittedRomHeader,
    app_init_ram_digest: &[u8; 32],
    window_log_cycles: u64,
    total_segments: u64,
    global_ch: &MemContChallenges,
    seg: &SegmentZkProof,
) -> Vec<u8> {
    let mut w = WireWriter::new(512 * 1024);
    w.write_u8(7);
    w.write_hash(leaf_verifier_rom_digest);
    w.write_hash(leaf_verifier_init_ram_digest);
    w.write_hash(join_verifier_rom_digest);
    w.write_hash(join_verifier_init_ram_digest);
    write_committed_rom_header(&mut w, app_rom_hdr);
    w.write_hash(app_init_ram_digest);
    w.write_u64(window_log_cycles);
    w.write_u64(total_segments);
    write_mem_cont_challenges(&mut w, global_ch);
    write_segment_zk_proof(&mut w, seg);
    w.buf
}

/// Hint encoder for bare-metal `WrapContSegZkCommittedRom` (`tag = 7`, 120-bit ZK lift).
#[allow(clippy::too_many_arguments)]
pub fn encode_wrap_cont_seg_zk_committed_rom_hint(
    leaf_verifier_rom_digest: &[u8; 32],
    leaf_verifier_init_ram_digest: &[u8; 32],
    join_verifier_rom_digest: &[u8; 32],
    join_verifier_init_ram_digest: &[u8; 32],
    app_rom_hdr: &CommittedRomHeader,
    app_init_ram_digest: &[u8; 32],
    window_log_cycles: u64,
    total_segments: u64,
    global_ch: &MemContChallenges,
    seg: &SegmentZkProof,
) -> HintTape {
    payload_to_hint_tape(&encode_wrap_cont_seg_zk_committed_rom_bytes(
        leaf_verifier_rom_digest,
        leaf_verifier_init_ram_digest,
        join_verifier_rom_digest,
        join_verifier_init_ram_digest,
        app_rom_hdr,
        app_init_ram_digest,
        window_log_cycles,
        total_segments,
        global_ch,
        seg,
    ))
}

/// Raw wire payload for `MergeContZk` (`tag = 4`, 120-bit ZK join).
#[allow(clippy::too_many_arguments)]
pub fn encode_merge_cont_zk_bytes(
    join_verifier_rom_hdr: &CommittedRomHeader,
    join_verifier_init_ram: &SparseInitialRam,
    opt_leaf_verifier: Option<(&CommittedRomHeader, &SparseInitialRam)>,
    left_stmt: &ContinuationStatement,
    left_proof: &CommittedZkProof,
    right_stmt: &ContinuationStatement,
    right_proof: &CommittedZkProof,
) -> Vec<u8> {
    let mut w = WireWriter::new(1024 * 1024);
    w.write_u8(4);
    write_committed_rom_header(&mut w, join_verifier_rom_hdr);
    write_sparse_ram(&mut w, join_verifier_init_ram);
    write_opt_leaf_verifier(&mut w, opt_leaf_verifier);
    write_continuation_statement(&mut w, left_stmt);
    write_committed_zk_proof(&mut w, left_proof);
    write_continuation_statement(&mut w, right_stmt);
    write_committed_zk_proof(&mut w, right_proof);
    w.buf
}

/// Hint encoder for bare-metal `MergeContZk` (`tag = 4`, 120-bit ZK join).
#[allow(clippy::too_many_arguments)]
pub fn encode_merge_cont_zk_hint(
    join_verifier_rom_hdr: &CommittedRomHeader,
    join_verifier_init_ram: &SparseInitialRam,
    opt_leaf_verifier: Option<(&CommittedRomHeader, &SparseInitialRam)>,
    left_stmt: &ContinuationStatement,
    left_proof: &CommittedZkProof,
    right_stmt: &ContinuationStatement,
    right_proof: &CommittedZkProof,
) -> HintTape {
    payload_to_hint_tape(&encode_merge_cont_zk_bytes(
        join_verifier_rom_hdr,
        join_verifier_init_ram,
        opt_leaf_verifier,
        left_stmt,
        left_proof,
        right_stmt,
        right_proof,
    ))
}

/// Raw wire payload for `FinalizeContZk` (`tag = 5`, 120-bit ZK join).
#[allow(clippy::too_many_arguments)]
pub fn encode_finalize_cont_zk_bytes(
    join_verifier_rom_hdr: &CommittedRomHeader,
    join_verifier_init_ram: &SparseInitialRam,
    opt_leaf_verifier: Option<(&CommittedRomHeader, &SparseInitialRam)>,
    acc_stmt: &ContinuationStatement,
    acc_proof: &CommittedZkProof,
    app_init_ram: &SparseInitialRam,
    ram_addr_bits: usize,
    mem_scrub: &MemScrubZkProof,
) -> Vec<u8> {
    let mut w = WireWriter::new(1024 * 1024);
    w.write_u8(5);
    write_committed_rom_header(&mut w, join_verifier_rom_hdr);
    write_sparse_ram(&mut w, join_verifier_init_ram);
    write_opt_leaf_verifier(&mut w, opt_leaf_verifier);
    write_continuation_statement(&mut w, acc_stmt);
    write_committed_zk_proof(&mut w, acc_proof);
    write_sparse_ram(&mut w, app_init_ram);
    w.write_usize(ram_addr_bits);
    write_mem_scrub_zk_proof(&mut w, mem_scrub);
    w.buf
}

/// Hint encoder for bare-metal `FinalizeContZk` (`tag = 5`, 120-bit ZK join).
#[allow(clippy::too_many_arguments)]
pub fn encode_finalize_cont_zk_hint(
    join_verifier_rom_hdr: &CommittedRomHeader,
    join_verifier_init_ram: &SparseInitialRam,
    opt_leaf_verifier: Option<(&CommittedRomHeader, &SparseInitialRam)>,
    acc_stmt: &ContinuationStatement,
    acc_proof: &CommittedZkProof,
    app_init_ram: &SparseInitialRam,
    ram_addr_bits: usize,
    mem_scrub: &MemScrubZkProof,
) -> HintTape {
    payload_to_hint_tape(&encode_finalize_cont_zk_bytes(
        join_verifier_rom_hdr,
        join_verifier_init_ram,
        opt_leaf_verifier,
        acc_stmt,
        acc_proof,
        app_init_ram,
        ram_addr_bits,
        mem_scrub,
    ))
}
