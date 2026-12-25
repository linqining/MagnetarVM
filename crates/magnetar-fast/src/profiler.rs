//! Cycle profiler and proving-cost estimator for MagnetarVM RV64 programs.
//!
//! Executes a `PreprocessedRom` with sparse paged RAM (supporting up to 28-bit
//! word addresses without multi-GiB upfront allocation), breaks down virtual cycles
//! by instruction category and ELF `.symtab` function symbol, and estimates
//! single-shot and segmented proving latency & peak memory.

use crate::bus::{
    TAG_GF128, TAG_GF128_DOT, TAG_GF128_MUL16, TAG_GFB254_MUL, TAG_KECCAK, TAG_SHA256,
};
use crate::elf::ElfSymbol;
use crate::muldiv::MulDivOp;
use crate::precompile::gf128::{Gf128DotEvent, Gf128Event, Gf128Mul16Event};
use crate::precompile::gfb254::Gfb254MulEvent;
use crate::precompile::keccak::KeccakEvent;
use crate::precompile::sha256::Sha256Event;
use crate::rv64i::{
    compute_adder, decode_dma_op, PreprocessedRom, Rv64Error, StoreKind, F_A_EQ, F_A_RS1,
    F_BR_CARRY, F_BR_GES, F_BR_LTS, F_BR_NOT_CARRY, F_B_IMM, F_B_NOT_IMM, F_B_NOT_RS2, F_B_RS2,
    F_CIN, F_IS_JAL, F_IS_JALR, F_IS_MEM, F_RD_AND, F_RD_COND_SHIFT, F_RD_IMM, F_RD_LB, F_RD_LD,
    F_RD_LH, F_RD_LTS, F_RD_LTU, F_RD_LW, F_RD_MULDIV, F_RD_OR, F_RD_SHIFT, F_RD_SUM, F_RD_SUMW,
    F_RD_XOR, F_SEXT_W16, F_SEXT_W32, F_SEXT_W8, NUM_VIRTUAL_REGS,
};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

/// Default throughput calibration on Apple M3 Pro (12-core, 150 GB/s): ~1.40 M virtual cycles/s.
pub const DEFAULT_THROUGHPUT_MCYC_PER_SEC: f64 = 1.40;

#[inline]
fn fbit(b: usize) -> u32 {
    1u32 << b
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CycleCategory {
    Alu,
    Load,
    Store,
    Branch,
    Jump,
    ImmShift,
    RegShift { is_expansion: bool },
    MulDiv,
    Precompile,
    System,
}

/// Virtual cycle counts partitioned by architectural operation category.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpcodeBreakdown {
    pub alu: usize,
    pub load: usize,
    pub store: usize,
    pub branch: usize,
    pub jump: usize,
    pub imm_shift: usize,
    pub reg_shift_uops: usize,
    pub mul_div: usize,
    pub precompile: usize,
    pub system: usize,
}

impl OpcodeBreakdown {
    pub fn sum(&self) -> usize {
        self.alu
            + self.load
            + self.store
            + self.branch
            + self.jump
            + self.imm_shift
            + self.reg_shift_uops
            + self.mul_div
            + self.precompile
            + self.system
    }
}

/// Per-function cycle attribution derived from `.symtab`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FunctionCycles {
    pub fn_name: String,
    pub start_pc: u64,
    pub arch_instrs: usize,
    pub virtual_cycles: usize,
    pub pct: f64,
    pub est_prove_ms: f64,
}

/// Call-site / function flame summary + execution metrics for a program run.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CycleProfile {
    pub total_cycles: usize,
    pub aligned_cycles: usize,
    pub padding_overhead_pct: f64,
    pub by_opcode_cat: OpcodeBreakdown,
    pub reg_shift_expansion_cycles: usize,
    pub unique_ram_words_touched: usize,
    pub ram_reads: usize,
    pub ram_writes: usize,
    pub throughput_mcyc_per_sec: f64,
    pub est_single_shot_prove_ms: f64,
    pub est_segmented_2p20_segments: usize,
    pub est_segmented_2p20_prove_ms: f64,
    pub hot_functions: Vec<FunctionCycles>,
}

impl CycleProfile {
    /// Render a human-readable tabular profile report.
    pub fn render_table(&self) -> String {
        let mut s = String::new();
        let active_cycles = self.total_cycles;
        let log2 = self.aligned_cycles.trailing_zeros();
        let _ = writeln!(
            s,
            "=== MagnetarVM Cycle Profile ({} active cyc -> 2^{} = {} aligned, padding waste {:.1}%) ===",
            active_cycles, log2, self.aligned_cycles, self.padding_overhead_pct
        );
        let _ = writeln!(
            s,
            "RAM footprint: {} unique words ({:.2} KiB), {} reads, {} writes",
            self.unique_ram_words_touched,
            (self.unique_ram_words_touched * 8) as f64 / 1024.0,
            self.ram_reads,
            self.ram_writes
        );
        let _ = writeln!(
            s,
            "Proving estimate @ {:.2} Mcyc/s: single-shot 2^{} = {:.1} ms | 2^20 segmented ({} segs) = {:.1} ms (<= 1.4 GiB/seg)",
            self.throughput_mcyc_per_sec,
            log2,
            self.est_single_shot_prove_ms,
            self.est_segmented_2p20_segments,
            self.est_segmented_2p20_prove_ms
        );
        let _ = writeln!(
            s,
            "Opcode breakdown: ALU={} Load={} Store={} Branch={} Jump={} ImmShift={} RegShiftUops={} (expansion={}) MulDiv={} Precompile={} System={}",
            self.by_opcode_cat.alu,
            self.by_opcode_cat.load,
            self.by_opcode_cat.store,
            self.by_opcode_cat.branch,
            self.by_opcode_cat.jump,
            self.by_opcode_cat.imm_shift,
            self.by_opcode_cat.reg_shift_uops,
            self.reg_shift_expansion_cycles,
            self.by_opcode_cat.mul_div,
            self.by_opcode_cat.precompile,
            self.by_opcode_cat.system
        );
        if !self.hot_functions.is_empty() {
            let _ = writeln!(
                s,
                "\n{:<36} | {:>10} | {:>10} | {:>7} | {:>11}",
                "Function", "ArchInstr", "VirtCyc", "Pct", "EstProve(ms)"
            );
            let _ = writeln!(s, "{:-<36}-+-{:-<10}-+-{:-<10}-+-{:-<7}-+-{:-<11}", "", "", "", "", "");
            for f in &self.hot_functions {
                let _ = writeln!(
                    s,
                    "{:<36} | {:>10} | {:>10} | {:>6.2}% | {:>11.2}",
                    truncate_name(&f.fn_name, 36),
                    f.arch_instrs,
                    f.virtual_cycles,
                    f.pct,
                    f.est_prove_ms
                );
            }
        }
        s
    }

    /// Emit FlameGraph-compatible folded stack lines (`fn_name;category cycles`).
    pub fn render_folded_stacks(&self) -> String {
        let mut s = String::new();
        for f in &self.hot_functions {
            let _ = writeln!(s, "{} {}", f.fn_name, f.virtual_cycles);
        }
        s
    }
}

fn truncate_name(name: &str, max: usize) -> String {
    if name.chars().count() <= max {
        name.to_string()
    } else {
        let mut out: String = name.chars().take(max.saturating_sub(3)).collect();
        out.push_str("...");
        out
    }
}

fn classify_rom(rom: &PreprocessedRom) -> Vec<CycleCategory> {
    // Compute exact micro-op span for each valid instruction from `arch_to_mpc` (skipping `u32::MAX` gaps).
    let valid_starts: Vec<u32> = rom
        .arch_to_mpc
        .iter()
        .copied()
        .filter(|&m| m != u32::MAX)
        .collect();
    let mut is_reg_shift_mpc = vec![false; rom.entries.len()];
    for (i, &start_mpc) in valid_starts.iter().enumerate() {
        let end_mpc = if i + 1 < valid_starts.len() {
            valid_starts[i + 1] as usize
        } else {
            rom.halt_mpc as usize
        };
        let len = end_mpc.saturating_sub(start_mpc as usize);
        if len >= 6 {
            for mpc in (start_mpc as usize)..end_mpc {
                is_reg_shift_mpc[mpc] = true;
            }
        }
    }

    rom.entries
        .iter()
        .enumerate()
        .map(|(mpc, e)| {
            let f = e.flags;
            if mpc == rom.halt_mpc as usize || mpc == rom.trap_mpc as usize {
                CycleCategory::System
            } else if rom.dma_op(mpc as u32) != 0 {
                CycleCategory::Precompile
            } else if is_reg_shift_mpc[mpc] {
                CycleCategory::RegShift {
                    is_expansion: !e.is_first_uop,
                }
            } else if (f & (fbit(F_RD_LD) | fbit(F_RD_LW) | fbit(F_RD_LH) | fbit(F_RD_LB))) != 0 {
                CycleCategory::Load
            } else if e.store_kind != StoreKind::None {
                CycleCategory::Store
            } else if (f & (fbit(F_BR_CARRY) | fbit(F_BR_NOT_CARRY) | fbit(F_BR_LTS) | fbit(F_BR_GES))) != 0 {
                CycleCategory::Branch
            } else if (f & (fbit(F_IS_JAL) | fbit(F_IS_JALR))) != 0 {
                CycleCategory::Jump
            } else if (f & fbit(F_RD_SHIFT)) != 0 {
                CycleCategory::ImmShift
            } else if (f & fbit(F_RD_MULDIV)) != 0 {
                CycleCategory::MulDiv
            } else if e.fallthrough_mpc == rom.halt_mpc || e.fallthrough_mpc == rom.trap_mpc || f == 0 {
                CycleCategory::System
            } else {
                CycleCategory::Alu
            }
        })
        .collect()
}

fn find_symbol<'a>(symbols: &'a [ElfSymbol], pc: u64) -> Option<(usize, &'a ElfSymbol)> {
    // Symbols are sorted by start_pc. Find the tightest enclosing symbol.
    let idx = symbols.partition_point(|s| s.start_pc <= pc);
    for cand in (0..idx).rev() {
        let s = &symbols[cand];
        if pc >= s.start_pc && pc < s.end_pc {
            return Some((cand, s));
        }
        if pc - s.start_pc > 0x10_0000 {
            break;
        }
    }
    None
}

/// Profile the execution of `rom` with initial sparse RAM segments and optional ELF symbols.
///
/// Each entry in `initial_ram_segments` is `(vaddr, bytes)`.
pub fn profile_execution_sparse(
    rom: &PreprocessedRom,
    initial_ram_segments: &[(u64, &[u8])],
    symbols: &[ElfSymbol],
    max_cycles: usize,
    throughput_mcyc_per_sec: f64,
) -> Result<CycleProfile, Rv64Error> {
    let ram_words = 1usize << rom.ram_addr_bits;
    let mut ram: HashMap<usize, u64> = HashMap::new();
    for &(vaddr, bytes) in initial_ram_segments {
        for (idx, &byte) in bytes.iter().enumerate() {
            if byte == 0 {
                continue;
            }
            let addr = vaddr.wrapping_add(idx as u64);
            let off = addr
                .checked_sub(rom.ram_base)
                .ok_or(Rv64Error::MemoryOutOfBounds(addr, rom.ram_base, ram_words))?;
            let word_idx = (off >> 3) as usize;
            if word_idx >= ram_words {
                return Err(Rv64Error::MemoryOutOfBounds(addr, rom.ram_base, ram_words));
            }
            let lane = (addr & 7) as usize;
            let entry = ram.entry(word_idx).or_insert(0);
            *entry |= (byte as u64) << (lane * 8);
        }
    }

    let cats = classify_rom(rom);
    let pc_hi = rom.rom_base & !0xff_ffffu64;

    let mut regs = [0u64; NUM_VIRTUAL_REGS];
    let mut cur_mpc = rom.entry_mpc;
    let mut total_cycles = 0usize;
    let mut by_cat = OpcodeBreakdown::default();
    let mut reg_shift_expansion_cycles = 0usize;
    let mut touched_words: HashSet<usize> = HashSet::new();
    let mut ram_reads = 0usize;
    let mut ram_writes = 0usize;
    let mut dma_in_buf = [0u64; 66];
    let mut dma_out_buf = [0u64; 32];

    // Function accounting: key = symbol index or usize::MAX for `<unattributed>`
    let mut fn_counts: HashMap<usize, (usize, usize)> = HashMap::new(); // (arch_instrs, virtual_cycles)

    for _cyc in 0..max_cycles {
        if cur_mpc == rom.trap_mpc {
            return Err(Rv64Error::Trap(cur_mpc));
        }
        if cur_mpc == rom.halt_mpc {
            break;
        }
        let e = rom.entries[cur_mpc as usize];
        let f = e.flags;
        total_cycles += 1;

        match cats[cur_mpc as usize] {
            CycleCategory::Alu => by_cat.alu += 1,
            CycleCategory::Load => by_cat.load += 1,
            CycleCategory::Store => by_cat.store += 1,
            CycleCategory::Branch => by_cat.branch += 1,
            CycleCategory::Jump => by_cat.jump += 1,
            CycleCategory::ImmShift => by_cat.imm_shift += 1,
            CycleCategory::RegShift { is_expansion } => {
                by_cat.reg_shift_uops += 1;
                if is_expansion {
                    reg_shift_expansion_cycles += 1;
                }
            }
            CycleCategory::MulDiv => by_cat.mul_div += 1,
            CycleCategory::Precompile => by_cat.precompile += 1,
            CycleCategory::System => by_cat.system += 1,
        }

        if !symbols.is_empty() {
            let pc = pc_hi | ((e.arch_pc_half as u64) << 1);
            let sym_key = find_symbol(symbols, pc).map(|(i, _)| i).unwrap_or(usize::MAX);
            let entry = fn_counts.entry(sym_key).or_insert((0, 0));
            if e.is_first_uop {
                entry.0 += 1;
            }
            entry.1 += 1;
        }

        let r1 = regs[e.rs1 as usize];
        let r2 = regs[e.rs2 as usize];
        let alu_a = if (f & fbit(F_A_RS1)) != 0 {
            r1
        } else if (f & fbit(F_A_EQ)) != 0 {
            !(r1 ^ r2)
        } else {
            0
        };
        let alu_b = if (f & fbit(F_B_RS2)) != 0 {
            r2
        } else if (f & fbit(F_B_NOT_RS2)) != 0 {
            !r2
        } else if (f & fbit(F_B_IMM)) != 0 {
            e.imm
        } else if (f & fbit(F_B_NOT_IMM)) != 0 {
            !e.imm
        } else {
            0
        };
        let cin = (f & fbit(F_CIN)) != 0;
        let (adder_sum, carries) = compute_adder(alu_a, alu_b, cin);
        let cout = (carries >> 63) & 1;
        let a_sign = (alu_a >> 63) & 1;
        let b_sign = (alu_b >> 63) & 1;
        let lt_signed = a_sign ^ ((a_sign ^ b_sign) & (a_sign ^ 1 ^ cout));

        let r_old = if (f & fbit(F_IS_MEM)) != 0 {
            let align_mask = (e.branch_mpc & 7) as u64;
            if (adder_sum & align_mask) != 0 {
                return Err(Rv64Error::MisalignedMemoryAccess {
                    addr: adder_sum,
                    align: align_mask + 1,
                });
            }
            let off = adder_sum
                .checked_sub(rom.ram_base)
                .ok_or(Rv64Error::MemoryOutOfBounds(adder_sum, rom.ram_base, ram_words))?;
            let word_idx = (off >> 3) as usize;
            if word_idx >= ram_words {
                return Err(Rv64Error::MemoryOutOfBounds(adder_sum, rom.ram_base, ram_words));
            }
            touched_words.insert(word_idx);
            let old = *ram.get(&word_idx).unwrap_or(&0);
            let lane = (adder_sum & 7) as usize;
            let inc = match e.store_kind {
                StoreKind::None => {
                    ram_reads += 1;
                    0u64
                }
                StoreKind::Sb => {
                    ram_writes += 1;
                    let mask = 0xffu64 << (lane * 8);
                    (old ^ (r2 << (lane * 8))) & mask
                }
                StoreKind::Sh => {
                    ram_writes += 1;
                    let mask = 0xffffu64 << (lane * 8);
                    (old ^ (r2 << (lane * 8))) & mask
                }
                StoreKind::Sw => {
                    ram_writes += 1;
                    let mask = 0xffff_ffffu64 << (lane * 8);
                    (old ^ (r2 << (lane * 8))) & mask
                }
                StoreKind::Sd => {
                    ram_writes += 1;
                    old ^ r2
                }
            };
            if inc != 0 {
                ram.insert(word_idx, old ^ inc);
            }
            old
        } else {
            0u64
        };

        let low_addr = (adder_sum & 7) as usize;
        let w32 = if (low_addr & 4) != 0 {
            (r_old >> 32) as u32
        } else {
            r_old as u32
        };
        let w16 = if (low_addr & 2) != 0 {
            (w32 >> 16) as u16
        } else {
            w32 as u16
        };
        let w8 = if (low_addr & 1) != 0 {
            (w16 >> 8) as u8
        } else {
            w16 as u8
        };

        let shift_out = e.shift_op.apply(alu_a, e.shift_amt);

        let precompile_out_rd = if let Some((tag, is_out, beat)) = decode_dma_op(rom.dma_op(cur_mpc)) {
            if tag == crate::bus::TAG_HINT {
                Some(0)
            } else if !is_out {
                dma_in_buf[beat as usize] = r_old;
                match (tag, beat) {
                    (TAG_SHA256, 11) => {
                        let ev = Sha256Event::eval(
                            r2,
                            dma_in_buf[0..4].try_into().unwrap(),
                            dma_in_buf[4..12].try_into().unwrap(),
                        );
                        dma_out_buf[..4].copy_from_slice(&ev.state_out);
                    }
                    (TAG_KECCAK, 24) => {
                        let ev = KeccakEvent::eval(r2, dma_in_buf[..25].try_into().unwrap());
                        dma_out_buf[..25].copy_from_slice(&ev.state_out);
                    }
                    (TAG_GF128, 3) => {
                        let ev = Gf128Event::eval(
                            r2,
                            dma_in_buf[0],
                            dma_in_buf[1],
                            dma_in_buf[2],
                            dma_in_buf[3],
                        );
                        dma_out_buf[0] = ev.c_lo;
                        dma_out_buf[1] = ev.c_hi;
                    }
                    (TAG_GF128_DOT, 65) => {
                        let ev = Gf128DotEvent::from_dma_words(r2, &dma_in_buf);
                        dma_out_buf[0] = ev.acc_out[0];
                        dma_out_buf[1] = ev.acc_out[1];
                    }
                    (TAG_GF128_MUL16, 63) => {
                        let ev = Gf128Mul16Event::from_dma_words(r2, &dma_in_buf);
                        for k in 0..16 {
                            dma_out_buf[2 * k] = ev.c[k][0];
                            dma_out_buf[2 * k + 1] = ev.c[k][1];
                        }
                    }
                    (TAG_GFB254_MUL, 7) => {
                        let ev = Gfb254MulEvent::from_dma_words(r2, &dma_in_buf);
                        dma_out_buf[0..4].copy_from_slice(&ev.c);
                    }
                    _ => {}
                }
                None
            } else {
                Some(dma_out_buf[beat as usize])
            }
        } else {
            None
        };

        let rd_v = if let Some(out_v) = precompile_out_rd {
            out_v
        } else if (f & fbit(F_RD_SUM)) != 0 {
            adder_sum
        } else if (f & fbit(F_RD_SUMW)) != 0 {
            (adder_sum as i32 as i64) as u64
        } else if (f & fbit(F_RD_AND)) != 0 {
            alu_a & alu_b
        } else if (f & fbit(F_RD_XOR)) != 0 {
            alu_a ^ alu_b
        } else if (f & fbit(F_RD_OR)) != 0 {
            alu_a | alu_b
        } else if (f & fbit(F_RD_LTU)) != 0 {
            1 ^ cout
        } else if (f & fbit(F_RD_LTS)) != 0 {
            lt_signed
        } else if (f & fbit(F_RD_SHIFT)) != 0 {
            shift_out
        } else if (f & fbit(F_RD_COND_SHIFT)) != 0 {
            let bit_idx = e.branch_mpc.trailing_zeros() as usize;
            if ((r2 >> bit_idx) & 1) != 0 {
                shift_out
            } else {
                r1
            }
        } else if (f & fbit(F_RD_IMM)) != 0 {
            e.imm
        } else if (f & fbit(F_RD_LD)) != 0 {
            r_old
        } else if (f & fbit(F_RD_LW)) != 0 {
            if (f & fbit(F_SEXT_W32)) != 0 {
                (w32 as i32 as i64) as u64
            } else {
                w32 as u64
            }
        } else if (f & fbit(F_RD_LH)) != 0 {
            if (f & fbit(F_SEXT_W16)) != 0 {
                (w16 as i16 as i64) as u64
            } else {
                w16 as u64
            }
        } else if (f & fbit(F_RD_LB)) != 0 {
            if (f & fbit(F_SEXT_W8)) != 0 {
                (w8 as i8 as i64) as u64
            } else {
                w8 as u64
            }
        } else if (f & fbit(F_RD_MULDIV)) != 0 {
            MulDivOp::from_u8((e.branch_mpc & 0xf) as u8)
                .expect("invalid MulDivOp in preprocessed ROM")
                .eval(r1, r2)
        } else {
            0
        };

        if e.rd != 0 {
            regs[e.rd as usize] = rd_v;
        }

        let branch_taken = if (f & fbit(F_BR_CARRY)) != 0 {
            cout != 0
        } else if (f & fbit(F_BR_NOT_CARRY)) != 0 {
            cout == 0
        } else if (f & fbit(F_BR_LTS)) != 0 {
            lt_signed != 0
        } else if (f & fbit(F_BR_GES)) != 0 {
            lt_signed == 0
        } else {
            (f & fbit(F_IS_JAL)) != 0
        };
        cur_mpc = if (f & fbit(F_IS_JALR)) != 0 {
            let tgt = adder_sum & !1;
            let rel = tgt
                .checked_sub(rom.rom_base)
                .ok_or(Rv64Error::InvalidTarget(tgt))?;
            if rel % 2 != 0 {
                return Err(Rv64Error::InvalidTarget(tgt));
            }
            let m = *rom
                .arch_to_mpc
                .get((rel / 2) as usize)
                .ok_or(Rv64Error::InvalidTarget(tgt))?;
            if m == u32::MAX {
                return Err(Rv64Error::InvalidTarget(tgt));
            }
            m
        } else if branch_taken {
            e.branch_mpc
        } else {
            e.fallthrough_mpc
        };
    }

    if cur_mpc != rom.halt_mpc {
        return Err(Rv64Error::CycleLimit(max_cycles));
    }

    let aligned_cycles = total_cycles.max(2).next_power_of_two();
    let padding_overhead_pct = if aligned_cycles > 0 {
        (aligned_cycles - total_cycles) as f64 / aligned_cycles as f64 * 100.0
    } else {
        0.0
    };

    let tput = throughput_mcyc_per_sec.max(1e-6);
    let est_single_shot_prove_ms = (aligned_cycles as f64 / 1e3) / tput;
    let seg_size = 1usize << 20;
    let est_segmented_2p20_segments = total_cycles.max(1).div_ceil(seg_size);
    let est_segmented_2p20_prove_ms =
        ((est_segmented_2p20_segments * seg_size) as f64 / 1e3) / tput;

    let mut hot_functions: Vec<FunctionCycles> = fn_counts
        .into_iter()
        .map(|(idx, (arch_instrs, virtual_cycles))| {
            let (fn_name, start_pc) = if idx == usize::MAX {
                ("<unattributed>".to_string(), rom.rom_base)
            } else {
                (symbols[idx].name.clone(), symbols[idx].start_pc)
            };
            let pct = if total_cycles > 0 {
                (virtual_cycles as f64 / total_cycles as f64) * 100.0
            } else {
                0.0
            };
            let est_prove_ms = (virtual_cycles as f64 / 1e3) / tput;
            FunctionCycles {
                fn_name,
                start_pc,
                arch_instrs,
                virtual_cycles,
                pct,
                est_prove_ms,
            }
        })
        .collect();
    hot_functions.sort_by(|a, b| b.virtual_cycles.cmp(&a.virtual_cycles));

    debug_assert_eq!(by_cat.sum(), total_cycles);

    Ok(CycleProfile {
        total_cycles,
        aligned_cycles,
        padding_overhead_pct,
        by_opcode_cat: by_cat,
        reg_shift_expansion_cycles,
        unique_ram_words_touched: touched_words.len(),
        ram_reads,
        ram_writes,
        throughput_mcyc_per_sec: tput,
        est_single_shot_prove_ms,
        est_segmented_2p20_segments,
        est_segmented_2p20_prove_ms,
        hot_functions,
    })
}

/// Convenience wrapper for contiguous initial RAM byte slices starting at `rom.ram_base`.
pub fn profile_execution(
    rom: &PreprocessedRom,
    initial_ram_bytes: &[u8],
    symbols: &[ElfSymbol],
    max_cycles: usize,
) -> Result<CycleProfile, Rv64Error> {
    let segs = if initial_ram_bytes.is_empty() {
        vec![]
    } else {
        vec![(rom.ram_base, initial_ram_bytes)]
    };
    profile_execution_sparse(
        rom,
        &segs,
        symbols,
        max_cycles,
        DEFAULT_THROUGHPUT_MCYC_PER_SEC,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::elf::load_elf64_riscv;
    use crate::rv64i::execute_compact;
    use crate::workloads::workload_sha256_mix;
    use magnetar_spec::{Instruction, Op};

    fn enc(op: Op, rd: u8, rs1: u8, rs2: u8, imm: i64, shamt: u8) -> u32 {
        Instruction { op, rd, rs1, rs2, imm, shamt }.encode()
    }

    #[test]
    fn profiler_matches_execute_compact_exactly_on_sha256_mix() {
        let w = workload_sha256_mix(4096, 16);
        let trace = execute_compact(&w.rom, &w.initial_ram_bytes, 4096).unwrap();
        let prof = profile_execution(&w.rom, &w.initial_ram_bytes, &[], 4096).unwrap();
        assert_eq!(prof.total_cycles, trace.executed_cycles);
        assert_eq!(prof.by_opcode_cat.sum(), prof.total_cycles);
        assert!(prof.by_opcode_cat.imm_shift > 0);
        assert!(prof.by_opcode_cat.alu > 0);
    }

    #[test]
    fn profiler_attributes_cycles_to_elf_symbols() {
        let text_base = 0x1000u64;
        // _start calls helper(3 iters), each iter uses SLL (6 uops) + ADDI + BNE
        let text = vec![
            // _start (0x1000..0x1010):
            enc(Op::Addi, 1, 0, 0, 5, 0),
            enc(Op::Addi, 2, 0, 0, 3, 0),
            enc(Op::Jal, 5, 0, 0, 8, 0),
            enc(Op::Ecall, 0, 0, 0, 0, 0),
            // shift_loop (0x1010..0x1020):
            enc(Op::Sll, 1, 1, 2, 0, 0),
            enc(Op::Addi, 2, 2, 0, -1, 0),
            enc(Op::Bne, 0, 2, 0, -8, 0),
            enc(Op::Jalr, 0, 5, 0, 0, 0),
        ];
        let elf = crate::elf::tests::build_test_elf64(
            text_base,
            text_base,
            &text,
            None,
            &[
                ("_start", text_base, 16),
                ("shift_loop", text_base + 16, 16),
            ],
        );
        let loaded = load_elf64_riscv(&elf, 16).unwrap();
        let rom = loaded.preprocess().unwrap();
        let prof = profile_execution(&rom, &[], &loaded.symbols, 1024).unwrap();

        assert_eq!(prof.by_opcode_cat.sum(), prof.total_cycles);
        assert_eq!(prof.hot_functions[0].fn_name, "shift_loop");
        assert_eq!(prof.by_opcode_cat.reg_shift_uops, 18); // 3 * 6 uops
        assert_eq!(prof.reg_shift_expansion_cycles, 15); // 3 * 5 expansion uops
        let sum_fn_cycles: usize = prof.hot_functions.iter().map(|f| f.virtual_cycles).sum();
        assert_eq!(sum_fn_cycles, prof.total_cycles);
    }
}
