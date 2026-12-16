//! Canonical little-endian binary wire encoders for `magnetar-verifier-guest`.

use crate::bus::{BusLeafProof, GrandProductProof};
use crate::continuation::DeltaLinkProof;
use crate::field::Gf128;
use crate::ligerito::{LevelProof, LigeritoProof};
use crate::magnetar::{CommittedRomHeader, MagnetarProof, RomOpeningProof};
use crate::merkle::PrunedMerkleProof;
use crate::mosaic::MosaicProof;
use crate::precompile::{CoprocBusHalfProof, CoprocProof};
use crate::rv64i::{HintTape, PreprocessedRom, ShiftOp, StoreKind, NUM_VIRTUAL_REGS};
use crate::sparse_ram::SparseInitialRam;
use crate::sumcheck::SumcheckProof;
use crate::tree_recursion::{CommittedProof, RecursionStatement};
use crate::twist_shout::{AddrVirtProof, BinaryTwistProof, OneHotProof};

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

fn write_rom(w: &mut WireWriter, rom: &PreprocessedRom) {
    w.write_u64(rom.rom_base);
    w.write_u64(rom.ram_base);
    w.write_usize(rom.ram_addr_bits);
    w.write_u16(rom.entry_mpc);
    w.write_u16(rom.halt_mpc);
    w.write_u16(rom.trap_mpc);
    w.write_usize(rom.rom_addr_bits);
    let mut live_len = rom.entries.len();
    while live_len > 0 {
        let k = live_len - 1;
        let e = &rom.entries[k];
        if e.micro_pc == k as u16
            && e.fallthrough_mpc == rom.trap_mpc
            && e.branch_mpc == 0
            && e.arch_pc_word == 0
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
        let w0 = e.meta_word();
        let w1 = e.imm;
        let w2 = (e.flags as u64)
            | (((e.rs1 & 0x3f) as u64) << 32)
            | (((e.rs2 & 0x3f) as u64) << 38)
            | (((e.rd & 0x3f) as u64) << 44)
            | (s_op << 50)
            | (((e.shift_amt & 0x3f) as u64) << 53)
            | (s_kind << 59);
        w.write_u64(w0);
        w.write_u64(w1);
        w.write_u64(w2);
    }
    w.write_bool(rom.precompile_cfg.sha256);
    w.write_bool(rom.precompile_cfg.keccak);
    w.write_bool(rom.precompile_cfg.gf128);
    w.write_bool(rom.precompile_cfg.gf128_dot);
    w.write_bool(rom.precompile_cfg.hint);
    let has_dma_ops = !rom.dma_ops.is_empty();
    w.write_bool(has_dma_ops);
    if has_dma_ops {
        let nnz = rom.dma_ops.iter().filter(|&&op| op != 0).count();
        w.write_usize(nnz);
        for (idx, &op) in rom.dma_ops.iter().enumerate() {
            if op != 0 {
                w.write_u16(idx as u16);
                w.write_u16(op);
            }
        }
    }
}

pub fn encode_preprocessed_rom(rom: &PreprocessedRom) -> Vec<u8> {
    let mut w = WireWriter::new(256 + rom.entries.len() * 26);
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

fn write_magnetar_proof(w: &mut WireWriter, proof: &MagnetarProof) {
    w.write_usize(proof.log_cycles);
    w.write_hash(&proof.commitment.root);
    w.write_usize(proof.commitment.log_size);

    let vs = &proof.virtual_spartan;
    write_sumcheck(w, &vs.s1_row_proof);
    write_sumcheck(w, &vs.s2_row_proof);
    write_sumcheck(w, &vs.cyc_proof);
    w.write_gf128_raw(&vs.cyc_evals);
    write_sumcheck(w, &vs.inner_bit_proof);
    w.write_gf128_raw(&vs.seg_evals);
    w.write_gf128(vs.bc_flags_eval);
    w.write_gf128(vs.ram_addr_eval);
    w.write_option(&vs.bus_aux_eval, |w, v| w.write_gf128(*v));
    write_sumcheck(w, &vs.pc_cont_proof);
    w.write_gf128_raw(&vs.pc_cont_evals);
    write_sumcheck(w, &vs.pc_shift_proof);
    w.write_gf128_raw(&vs.pc_shift_evals);

    write_binary_twist(w, &proof.reg_twist);
    w.write_gf128_raw(&proof.reg_idx_evals);
    write_sumcheck(w, &proof.reg_idx_bits_proof.sumcheck);
    w.write_gf128_slice(&proof.reg_idx_bits_proof.comp_evals);

    write_binary_twist(w, &proof.ram_twist);
    write_sumcheck(w, &proof.ram_addr_bits_proof.sumcheck);
    w.write_gf128_slice(&proof.ram_addr_bits_proof.comp_evals);

    write_sumcheck(w, &proof.shift_router.stage1_proof);
    w.write_gf128(proof.shift_router.stage1_a_eval);
    write_sumcheck(w, &proof.shift_router.stage2_proof);
    w.write_gf128_raw(&proof.shift_router.stage2_evals);

    w.write_gf128(proof.store_router.inc_ram_eval);
    write_sumcheck(w, &proof.store_router.stage1_proof);
    w.write_gf128(proof.store_router.stage1_a_eval);
    write_sumcheck(w, &proof.store_router.stage2_proof);
    w.write_gf128_raw(&proof.store_router.stage2_evals);

    w.write_option(&proof.muldiv, |w, md| {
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

    w.write_option(&proof.precompiles, |w, pre| {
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
    });

    write_sumcheck(w, &proof.bytecode_shout.read_proof);
    w.write_gf128_slice(&proof.bytecode_shout.group_fetch_evals);
    write_addr_virt(w, &proof.bytecode_shout.addr_virt_proof);
    write_onehot(w, &proof.bytecode_shout.onehot_proof);
    w.write_option(&proof.rom_opening, write_rom_opening);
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
    w.write_u64(hdr.rom_base);
    w.write_u64(hdr.ram_base);
    w.write_usize(hdr.ram_addr_bits);
    w.write_u16(hdr.entry_mpc);
    w.write_u16(hdr.halt_mpc);
    w.write_u16(hdr.trap_mpc);
    w.write_usize(hdr.rom_addr_bits);
    w.write_bool(hdr.precompile_cfg.sha256);
    w.write_bool(hdr.precompile_cfg.keccak);
    w.write_bool(hdr.precompile_cfg.gf128);
    w.write_bool(hdr.precompile_cfg.gf128_dot);
    w.write_bool(hdr.precompile_cfg.hint);
    w.write_bool(hdr.uses_muldiv);
    w.write_hash(&hdr.rom_commitment.root);
    w.write_usize(hdr.rom_commitment.log_size);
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
