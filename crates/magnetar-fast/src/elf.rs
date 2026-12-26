//! Zero-dependency ELF64 RISC-V (`EM_RISCV`) loader for MagnetarVM.
//!
//! Parses statically linked 64-bit little-endian RISC-V ELF binaries into
//! `ProgramImage`, non-executable RAM segments, and optional `.symtab` function
//! symbols for cycle profiling.

use crate::rv64i::{preprocess_rv64i, PreprocessedRom, Rv64Error};
use crate::sparse_ram::SparseInitialRam;
use magnetar_spec::{MachineConfig, ProgramImage};
use serde::{Deserialize, Serialize};
use thiserror::Error;

const ELF_MAGIC: [u8; 4] = [0x7f, b'E', b'L', b'F'];
const EI_CLASS: usize = 4;
const EI_DATA: usize = 5;
const ELFCLASS64: u8 = 2;
const ELFDATA2LSB: u8 = 1;
const ET_EXEC: u16 = 2;
const ET_DYN: u16 = 3;
const EM_RISCV: u16 = 243;

const PT_LOAD: u32 = 1;
const PT_DYNAMIC: u32 = 2;
const PT_INTERP: u32 = 3;
const PT_TLS: u32 = 7;
const PF_X: u32 = 1;
const PF_W: u32 = 2;

const SHT_SYMTAB: u32 = 2;
const SHT_RELA: u32 = 4;
const SHT_DYNAMIC: u32 = 6;
const SHT_REL: u32 = 9;
const STT_FUNC: u8 = 2;

/// ELF64 parsing error.
#[derive(Debug, Error)]
pub enum ElfError {
    #[error("ELF buffer too small ({0} bytes)")]
    TooSmall(usize),
    #[error("invalid ELF magic")]
    InvalidMagic,
    #[error("unsupported ELF class {0} (expected ELFCLASS64 = 2)")]
    UnsupportedClass(u8),
    #[error("unsupported ELF endianness {0} (expected ELFDATA2LSB = 1)")]
    UnsupportedEndian(u8),
    #[error("unsupported ELF type {0} (expected ET_EXEC=2 or ET_DYN=3)")]
    UnsupportedType(u16),
    #[error("unsupported ELF machine {0} (expected EM_RISCV = 243)")]
    UnsupportedMachine(u16),
    #[error("invalid ELF program header table")]
    InvalidProgramHeaders,
    #[error("invalid ELF section header table")]
    InvalidSectionHeaders,
    #[error("no executable PT_LOAD segment found")]
    NoCodeSegment,
    #[error("multiple PT_TLS segments are unsupported")]
    TlsUnsupported,
    #[error("dynamic linking / unrelocated ET_DYN ELF binaries are unsupported (build a static RV64IM executable)")]
    DynamicRelocationsUnsupported,
    #[error("executable PT_LOAD segment at {vaddr:#x} has uninitialized tail (memsz={memsz} > filesz={filesz}); move .bss to a writable data segment")]
    ExecutableBssUnsupported { vaddr: u64, filesz: u64, memsz: u64 },
    #[error("executable segment at {vaddr:#x} (filesz={filesz}) is not 2-byte aligned")]
    UnalignedCodeSegment { vaddr: u64, filesz: u64 },
    #[error("segment overflow or invalid address range at {vaddr:#x} (memsz={memsz})")]
    SegmentOverflow { vaddr: u64, memsz: u64 },
    #[error("executable segment cannot be writable without Harvard separation")]
    WritableCodeSegment { vaddr: u64 },
    #[error("executable segments overlap: [{prev_vaddr:#x}, {prev_end:#x}) and {vaddr:#x}")]
    OverlappingCodeSegment {
        prev_vaddr: u64,
        prev_end: u64,
        vaddr: u64,
    },
    #[error("RAM data segments overlap: [{prev_vaddr:#x}, {prev_end:#x}) and {vaddr:#x}")]
    OverlappingDataSegment {
        prev_vaddr: u64,
        prev_end: u64,
        vaddr: u64,
    },
    #[error("entry point {entry:#x} is outside executable ROM [{rom_base:#x}, {rom_end:#x})")]
    EntryOutOfRom { entry: u64, rom_base: u64, rom_end: u64 },
    #[error("RAM segment [{vaddr:#x}, {end:#x}) does not fit in {ram_addr_bits}-bit word RAM starting at {ram_base:#x} ({ram_bytes} bytes)")]
    RamSegmentOutOfBounds {
        vaddr: u64,
        end: u64,
        ram_base: u64,
        ram_bytes: u64,
        ram_addr_bits: usize,
    },
    #[error("invalid ram_addr_bits {0} (expected multiple of 4 in 4..=28)")]
    InvalidRamAddrBits(usize),
    #[error("ROM preprocessing failed: {0}")]
    Preprocess(#[from] Rv64Error),
}

/// One non-executable loadable segment destined for initial guest RAM.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ElfDataSegment {
    pub vaddr: u64,
    pub memsz: u64,
    /// File-backed bytes (`data.len() <= memsz`); remaining bytes up to `memsz` are zeroed (.bss).
    pub data: Vec<u8>,
}

/// Function symbol extracted from `.symtab` / `.strtab` for cycle profiling.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ElfSymbol {
    pub name: String,
    pub start_pc: u64,
    pub end_pc: u64,
}

/// Single-thread ELF64 `PT_TLS` template metadata (RISC-V Local-Exec Variant I).
///
/// The guest `_start` routine loads `tp` (`x4`) with `__tls_base` (`vaddr`), and
/// `.tdata` (`filesz` bytes) + zeroed `.tbss` (`memsz - filesz` bytes) are mapped into
/// initial guest RAM.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ElfTlsSegment {
    pub vaddr: u64,
    pub filesz: u64,
    pub memsz: u64,
    pub align: u64,
}

/// Result of parsing an RV64 ELF64 binary.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LoadedElf {
    pub program: ProgramImage,
    pub data_segments: Vec<ElfDataSegment>,
    pub tls: Option<ElfTlsSegment>,
    pub symbols: Vec<ElfSymbol>,
    pub config: MachineConfig,
    pub ram_addr_bits: usize,
}

#[inline]
fn read_u16(bytes: &[u8], off: usize) -> Option<u16> {
    let slice = bytes.get(off..off.checked_add(2)?)?;
    Some(u16::from_le_bytes([slice[0], slice[1]]))
}

#[inline]
fn read_u32(bytes: &[u8], off: usize) -> Option<u32> {
    let slice = bytes.get(off..off.checked_add(4)?)?;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

#[inline]
fn read_u64(bytes: &[u8], off: usize) -> Option<u64> {
    let slice = bytes.get(off..off.checked_add(8)?)?;
    Some(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

fn read_cstr(strtab: &[u8], offset: usize) -> Option<String> {
    if offset >= strtab.len() {
        return None;
    }
    let tail = &strtab[offset..];
    let len = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
    Some(String::from_utf8_lossy(&tail[..len]).into_owned())
}

impl LoadedElf {
    /// Materialize all RAM `PT_LOAD` segments into a contiguous byte image starting at `config.ram_base`
    /// for `ram_addr_bits <= 20` (where a flat byte buffer is affordable).
    pub fn materialize_ram_bytes(&self) -> Result<Vec<u8>, ElfError> {
        let ram_bytes = 1u64 << (self.ram_addr_bits + 3);
        let max_flat = 1usize << 24; // guard against OOM on 24/28-bit sparse spaces
        let total = usize::try_from(ram_bytes)
            .ok()
            .filter(|&n| n <= max_flat)
            .ok_or(ElfError::InvalidRamAddrBits(self.ram_addr_bits))?;
        let mut out = vec![0u8; total];
        for seg in &self.data_segments {
            let off = seg
                .vaddr
                .checked_sub(self.config.ram_base)
                .ok_or(ElfError::RamSegmentOutOfBounds {
                    vaddr: seg.vaddr,
                    end: seg.vaddr.saturating_add(seg.memsz),
                    ram_base: self.config.ram_base,
                    ram_bytes,
                    ram_addr_bits: self.ram_addr_bits,
                })? as usize;
            let copy_len = seg.data.len();
            if off.checked_add(copy_len).is_none_or(|end| end > out.len()) {
                return Err(ElfError::RamSegmentOutOfBounds {
                    vaddr: seg.vaddr,
                    end: seg.vaddr.saturating_add(seg.memsz),
                    ram_base: self.config.ram_base,
                    ram_bytes,
                    ram_addr_bits: self.ram_addr_bits,
                });
            }
            out[off..off + copy_len].copy_from_slice(&seg.data);
        }
        Ok(out)
    }

    /// Build sparse initial RAM image (`SparseInitialRam`) directly from ELF data segments
    /// (supports 4..=28 bit address spaces = up to 2 GiB with O(|non-zero|) memory).
    pub fn to_sparse_initial_ram(&self) -> Result<SparseInitialRam, ElfError> {
        let segs: Vec<(u64, &[u8])> = self
            .data_segments
            .iter()
            .map(|s| (s.vaddr, s.data.as_slice()))
            .collect();
        let ram_bytes = 1u64 << (self.ram_addr_bits + 3);
        SparseInitialRam::from_segments(self.config.ram_base, self.ram_addr_bits, &segs).map_err(
            |_| ElfError::RamSegmentOutOfBounds {
                vaddr: self.config.ram_base,
                end: self.config.ram_base,
                ram_base: self.config.ram_base,
                ram_bytes,
                ram_addr_bits: self.ram_addr_bits,
            },
        )
    }

    /// Preprocess the executable ROM into Magnetar's virtual bytecode table.
    pub fn preprocess(&self) -> Result<PreprocessedRom, ElfError> {
        Ok(preprocess_rv64i(
            &self.program,
            &self.config,
            self.ram_addr_bits,
        )?)
    }
}

/// Parse an ELF64 RISC-V binary and configure a Magnetar Harvard machine.
///
/// - Executable (`PF_X`) `PT_LOAD` segments are assembled into `ProgramImage.rom`
///   (gaps between code segments, if any, are filled with `EBREAK` traps).
/// - Non-executable `PT_LOAD` segments (`.rodata`, `.data`, `.bss`) are collected
///   into `data_segments`, and `config.ram_base` is aligned to `2^(ram_addr_bits + 3)`.
/// - `.symtab` / `.strtab` function symbols (if present) are extracted for `profiler.rs`.
pub fn load_elf64_riscv(bytes: &[u8], ram_addr_bits: usize) -> Result<LoadedElf, ElfError> {
    if ram_addr_bits == 0 || ram_addr_bits > 28 || ram_addr_bits % 4 != 0 {
        return Err(ElfError::InvalidRamAddrBits(ram_addr_bits));
    }
    if bytes.len() < 64 {
        return Err(ElfError::TooSmall(bytes.len()));
    }
    if bytes[0..4] != ELF_MAGIC {
        return Err(ElfError::InvalidMagic);
    }
    if bytes[EI_CLASS] != ELFCLASS64 {
        return Err(ElfError::UnsupportedClass(bytes[EI_CLASS]));
    }
    if bytes[EI_DATA] != ELFDATA2LSB {
        return Err(ElfError::UnsupportedEndian(bytes[EI_DATA]));
    }

    let e_type = read_u16(bytes, 16).ok_or(ElfError::TooSmall(bytes.len()))?;
    if e_type != ET_EXEC && e_type != ET_DYN {
        return Err(ElfError::UnsupportedType(e_type));
    }
    let e_machine = read_u16(bytes, 18).ok_or(ElfError::TooSmall(bytes.len()))?;
    if e_machine != EM_RISCV {
        return Err(ElfError::UnsupportedMachine(e_machine));
    }

    let e_entry = read_u64(bytes, 24).ok_or(ElfError::TooSmall(bytes.len()))?;
    let e_phoff = read_u64(bytes, 32).ok_or(ElfError::TooSmall(bytes.len()))? as usize;
    let e_shoff = read_u64(bytes, 40).ok_or(ElfError::TooSmall(bytes.len()))? as usize;
    let e_phentsize = read_u16(bytes, 54).ok_or(ElfError::TooSmall(bytes.len()))? as usize;
    let e_phnum = read_u16(bytes, 56).ok_or(ElfError::TooSmall(bytes.len()))? as usize;
    let e_shentsize = read_u16(bytes, 58).ok_or(ElfError::TooSmall(bytes.len()))? as usize;
    let e_shnum = read_u16(bytes, 60).ok_or(ElfError::TooSmall(bytes.len()))? as usize;

    if e_phnum == 0 || e_phentsize < 56 {
        return Err(ElfError::InvalidProgramHeaders);
    }
    let ph_table_end = e_phnum
        .checked_mul(e_phentsize)
        .and_then(|sz| e_phoff.checked_add(sz))
        .ok_or(ElfError::InvalidProgramHeaders)?;
    if ph_table_end > bytes.len() {
        return Err(ElfError::InvalidProgramHeaders);
    }

    struct CodeSeg<'a> {
        vaddr: u64,
        data: &'a [u8],
    }
    let mut code_segs: Vec<CodeSeg<'_>> = Vec::new();
    let mut data_segments: Vec<ElfDataSegment> = Vec::new();
    let mut tls: Option<ElfTlsSegment> = None;
    let mut tls_data_pending: Option<ElfDataSegment> = None;

    for i in 0..e_phnum {
        let off = e_phoff + i * e_phentsize;
        let p_type = read_u32(bytes, off).ok_or(ElfError::InvalidProgramHeaders)?;
        match p_type {
            PT_TLS => {
                if tls.is_some() {
                    return Err(ElfError::TlsUnsupported);
                }
                let p_offset = read_u64(bytes, off + 8).ok_or(ElfError::InvalidProgramHeaders)?;
                let p_vaddr = read_u64(bytes, off + 16).ok_or(ElfError::InvalidProgramHeaders)?;
                let p_filesz = read_u64(bytes, off + 32).ok_or(ElfError::InvalidProgramHeaders)?;
                let p_memsz = read_u64(bytes, off + 40).ok_or(ElfError::InvalidProgramHeaders)?;
                let p_align = read_u64(bytes, off + 48).ok_or(ElfError::InvalidProgramHeaders)?;
                if p_filesz > p_memsz {
                    return Err(ElfError::SegmentOverflow {
                        vaddr: p_vaddr,
                        memsz: p_memsz,
                    });
                }
                p_vaddr
                    .checked_add(p_memsz)
                    .ok_or(ElfError::SegmentOverflow {
                        vaddr: p_vaddr,
                        memsz: p_memsz,
                    })?;
                let foff =
                    usize::try_from(p_offset).map_err(|_| ElfError::InvalidProgramHeaders)?;
                let fsz =
                    usize::try_from(p_filesz).map_err(|_| ElfError::InvalidProgramHeaders)?;
                let fend = foff
                    .checked_add(fsz)
                    .ok_or(ElfError::InvalidProgramHeaders)?;
                if fend > bytes.len() {
                    return Err(ElfError::InvalidProgramHeaders);
                }
                tls = Some(ElfTlsSegment {
                    vaddr: p_vaddr,
                    filesz: p_filesz,
                    memsz: p_memsz,
                    align: p_align.max(1),
                });
                if p_memsz > 0 {
                    tls_data_pending = Some(ElfDataSegment {
                        vaddr: p_vaddr,
                        memsz: p_memsz,
                        data: bytes[foff..fend].to_vec(),
                    });
                }
                continue;
            }
            PT_DYNAMIC | PT_INTERP => {
                return Err(ElfError::DynamicRelocationsUnsupported);
            }
            PT_LOAD => {}
            _ => continue,
        }
        let p_flags = read_u32(bytes, off + 4).ok_or(ElfError::InvalidProgramHeaders)?;
        let p_offset = read_u64(bytes, off + 8).ok_or(ElfError::InvalidProgramHeaders)?;
        let p_vaddr = read_u64(bytes, off + 16).ok_or(ElfError::InvalidProgramHeaders)?;
        let p_filesz = read_u64(bytes, off + 32).ok_or(ElfError::InvalidProgramHeaders)?;
        let p_memsz = read_u64(bytes, off + 40).ok_or(ElfError::InvalidProgramHeaders)?;

        if p_filesz > p_memsz {
            return Err(ElfError::SegmentOverflow {
                vaddr: p_vaddr,
                memsz: p_memsz,
            });
        }
        p_vaddr
            .checked_add(p_memsz)
            .ok_or(ElfError::SegmentOverflow {
                vaddr: p_vaddr,
                memsz: p_memsz,
            })?;

        let foff = usize::try_from(p_offset).map_err(|_| ElfError::InvalidProgramHeaders)?;
        let fsz = usize::try_from(p_filesz).map_err(|_| ElfError::InvalidProgramHeaders)?;
        let fend = foff
            .checked_add(fsz)
            .ok_or(ElfError::InvalidProgramHeaders)?;
        if fend > bytes.len() {
            return Err(ElfError::InvalidProgramHeaders);
        }
        let seg_bytes = &bytes[foff..fend];

        if (p_flags & PF_X) != 0 {
            if p_memsz > p_filesz {
                return Err(ElfError::ExecutableBssUnsupported {
                    vaddr: p_vaddr,
                    filesz: p_filesz,
                    memsz: p_memsz,
                });
            }
            if p_filesz == 0 {
                continue;
            }
            if (p_flags & PF_W) != 0 {
                return Err(ElfError::WritableCodeSegment { vaddr: p_vaddr });
            }
            if p_vaddr % 2 != 0 || p_filesz % 2 != 0 {
                return Err(ElfError::UnalignedCodeSegment {
                    vaddr: p_vaddr,
                    filesz: p_filesz,
                });
            }
            code_segs.push(CodeSeg {
                vaddr: p_vaddr,
                data: seg_bytes,
            });
        } else if p_memsz > 0 {
            data_segments.push(ElfDataSegment {
                vaddr: p_vaddr,
                memsz: p_memsz,
                data: seg_bytes.to_vec(),
            });
        }
    }

    if code_segs.is_empty() {
        return Err(ElfError::NoCodeSegment);
    }
    code_segs.sort_by_key(|s| s.vaddr);
    for pair in code_segs.windows(2) {
        let prev_end = pair[0].vaddr.saturating_add(pair[0].data.len() as u64);
        if prev_end > pair[1].vaddr {
            return Err(ElfError::OverlappingCodeSegment {
                prev_vaddr: pair[0].vaddr,
                prev_end,
                vaddr: pair[1].vaddr,
            });
        }
    }

    let rom_base = code_segs[0].vaddr;
    let rom_end = code_segs
        .iter()
        .map(|s| s.vaddr + s.data.len() as u64)
        .max()
        .unwrap();
    let rom_span = rom_end - rom_base;
    // Cap ROM span to a single 16 MiB page before allocating to prevent OOM DoS
    // from sparse far-apart PF_X segments.
    const MAX_ROM_SPAN_BYTES: u64 = 1u64 << crate::rv64i::ROM_PAGE_BITS;
    if rom_span > MAX_ROM_SPAN_BYTES
        || ((rom_end - 1) >> crate::rv64i::ROM_PAGE_BITS)
            != (rom_base >> crate::rv64i::ROM_PAGE_BITS)
    {
        return Err(ElfError::SegmentOverflow {
            vaddr: rom_base,
            memsz: rom_span,
        });
    }
    if e_entry < rom_base || e_entry >= rom_end || (e_entry - rom_base) % 2 != 0 {
        return Err(ElfError::EntryOutOfRom {
            entry: e_entry,
            rom_base,
            rom_end,
        });
    }

    let total_rom_halfwords = usize::try_from((rom_end - rom_base) / 2).map_err(|_| {
        ElfError::SegmentOverflow {
            vaddr: rom_base,
            memsz: rom_end - rom_base,
        }
    })?;
    // Fill any gaps between multiple PF_X segments with C.EBREAK (0x9002, traps unprovably).
    const C_EBREAK_HALF: u16 = 0x9002;
    let mut rom_halfs = vec![C_EBREAK_HALF; total_rom_halfwords];
    for seg in &code_segs {
        let base_half = ((seg.vaddr - rom_base) / 2) as usize;
        for (i, chunk) in seg.data.chunks_exact(2).enumerate() {
            rom_halfs[base_half + i] = u16::from_le_bytes([chunk[0], chunk[1]]);
        }
    }

    // If a standalone PT_TLS segment wasn't already covered by a PT_LOAD data segment,
    // map its initialized `.tdata` + zeroed `.tbss` into initial RAM as well.
    if let Some(tls_seg) = tls_data_pending {
        let tls_end = tls_seg.vaddr + tls_seg.memsz;
        let already_covered = data_segments
            .iter()
            .any(|s| s.vaddr <= tls_seg.vaddr && s.vaddr + s.memsz >= tls_end);
        if !already_covered {
            data_segments.push(tls_seg);
        }
    }

    // Determine aligned `ram_base` enclosing all non-executable data segments.
    let ram_bytes = 1u64 << (ram_addr_bits + 3);
    data_segments.sort_by_key(|s| s.vaddr);
    for pair in data_segments.windows(2) {
        let prev_end = pair[0].vaddr.saturating_add(pair[0].memsz);
        if prev_end > pair[1].vaddr {
            return Err(ElfError::OverlappingDataSegment {
                prev_vaddr: pair[0].vaddr,
                prev_end,
                vaddr: pair[1].vaddr,
            });
        }
    }
    if e_type == ET_DYN && (e_shoff == 0 || e_shnum == 0) {
        return Err(ElfError::DynamicRelocationsUnsupported);
    }
    let ram_base = if let Some(first_data) = data_segments.first() {
        let base = first_data.vaddr & !(ram_bytes - 1);
        for seg in &data_segments {
            let seg_end = seg.vaddr + seg.memsz;
            let ram_end = base.checked_add(ram_bytes).ok_or(ElfError::SegmentOverflow {
                vaddr: base,
                memsz: ram_bytes,
            })?;
            if seg.vaddr < base || seg_end > ram_end {
                return Err(ElfError::RamSegmentOutOfBounds {
                    vaddr: seg.vaddr,
                    end: seg_end,
                    ram_base: base,
                    ram_bytes,
                    ram_addr_bits,
                });
            }
        }
        base
    } else {
        // Default RAM region separated cleanly from low ROM addresses
        if rom_end <= 0x1000_0000 && ram_bytes <= 0x1000_0000 {
            0x1000_0000
        } else {
            ram_bytes
        }
    };

    // Optional .symtab / .strtab extraction for function-level cycle profiling.
    let mut symbols = Vec::new();
    if e_shoff != 0 && e_shnum > 0 {
        if e_shentsize < 64 {
            return Err(ElfError::InvalidSectionHeaders);
        }
        let sh_table_end = e_shnum
            .checked_mul(e_shentsize)
            .and_then(|sz| e_shoff.checked_add(sz))
            .ok_or(ElfError::InvalidSectionHeaders)?;
        if sh_table_end > bytes.len() {
            return Err(ElfError::InvalidSectionHeaders);
        }

        for i in 0..e_shnum {
            let sh_off = e_shoff + i * e_shentsize;
            let sh_type = read_u32(bytes, sh_off + 4).ok_or(ElfError::InvalidSectionHeaders)?;
            if e_type == ET_DYN && matches!(sh_type, SHT_RELA | SHT_REL | SHT_DYNAMIC) {
                let sh_size = read_u64(bytes, sh_off + 32).ok_or(ElfError::InvalidSectionHeaders)?;
                if sh_size > 0 {
                    return Err(ElfError::DynamicRelocationsUnsupported);
                }
            }
            if sh_type != SHT_SYMTAB {
                continue;
            }
            let sym_off = read_u64(bytes, sh_off + 24).ok_or(ElfError::InvalidSectionHeaders)? as usize;
            let sym_size = read_u64(bytes, sh_off + 32).ok_or(ElfError::InvalidSectionHeaders)? as usize;
            let str_idx = read_u32(bytes, sh_off + 40).ok_or(ElfError::InvalidSectionHeaders)? as usize;
            let ent_size = read_u64(bytes, sh_off + 56).ok_or(ElfError::InvalidSectionHeaders)? as usize;
            if ent_size < 24 || str_idx >= e_shnum {
                continue;
            }
            let sym_end = sym_off
                .checked_add(sym_size)
                .ok_or(ElfError::InvalidSectionHeaders)?;
            if sym_end > bytes.len() {
                return Err(ElfError::InvalidSectionHeaders);
            }

            let str_sh = e_shoff + str_idx * e_shentsize;
            let str_off = read_u64(bytes, str_sh + 24).ok_or(ElfError::InvalidSectionHeaders)? as usize;
            let str_size = read_u64(bytes, str_sh + 32).ok_or(ElfError::InvalidSectionHeaders)? as usize;
            let str_end = str_off
                .checked_add(str_size)
                .ok_or(ElfError::InvalidSectionHeaders)?;
            if str_end > bytes.len() {
                return Err(ElfError::InvalidSectionHeaders);
            }
            let strtab = &bytes[str_off..str_end];

            let num_syms = sym_size / ent_size;
            for s in 0..num_syms {
                let soff = sym_off + s * ent_size;
                let st_name = read_u32(bytes, soff).unwrap_or(0) as usize;
                let st_info = *bytes.get(soff + 4).unwrap_or(&0);
                let st_value = read_u64(bytes, soff + 8).unwrap_or(0);
                let st_size = read_u64(bytes, soff + 16).unwrap_or(0);

                let st_type = st_info & 0xf;
                // Keep STT_FUNC or zero-type labels falling cleanly within ROM
                if (st_type == STT_FUNC || (st_type == 0 && st_size >= 4))
                    && st_value >= rom_base
                    && st_value < rom_end
                {
                    if let Some(name) = read_cstr(strtab, st_name) {
                        if !name.is_empty() && !name.starts_with("$x") {
                            let end_pc = st_value
                                .saturating_add(st_size.max(4))
                                .min(rom_end);
                            symbols.push(ElfSymbol {
                                name,
                                start_pc: st_value,
                                end_pc,
                            });
                        }
                    }
                }
            }
        }
        symbols.sort_by_key(|s| (s.start_pc, s.end_pc));
        symbols.dedup_by(|a, b| a.start_pc == b.start_pc && a.name == b.name);
    }

    let config = MachineConfig {
        entry: e_entry,
        rom_base,
        ram_base,
        ram_size: usize::try_from(ram_bytes).unwrap_or(usize::MAX),
        stack_top: ram_base.saturating_add(ram_bytes),
        max_cycles: 1 << 22,
    };

    Ok(LoadedElf {
        program: ProgramImage::from_halfwords(e_entry, rom_halfs),
        data_segments,
        tls,
        symbols,
        config,
        ram_addr_bits,
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::rv64i::execute_compact;
    use magnetar_spec::{Instruction, Op};

    /// Build a minimal well-formed ELF64 RISC-V binary in memory for testing.
    pub(crate) fn build_test_elf64(
        entry: u64,
        text_vaddr: u64,
        text_words: &[u32],
        rodata_or_data: Option<(u64, &[u8], u64)>, // (vaddr, file_bytes, memsz)
        funcs: &[(&str, u64, u64)],
    ) -> Vec<u8> {
        let mut out = vec![0u8; 64]; // reserve ELF64 header

        // Program headers right after 64B header
        let has_data = rodata_or_data.is_some();
        let e_phoff = 64usize;
        let e_phnum = if has_data { 2u16 } else { 1u16 };
        let e_phentsize = 56u16;
        out.resize(e_phoff + (e_phnum as usize) * (e_phentsize as usize), 0);

        // .text bytes
        let text_off = out.len();
        for &w in text_words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        let text_filesz = (text_words.len() * 4) as u64;

        // write PT_LOAD #0 (.text: PF_R | PF_X = 5)
        write_phdr(&mut out[e_phoff..e_phoff + 56], 5, text_off as u64, text_vaddr, text_filesz, text_filesz);

        // .data/.rodata bytes
        if let Some((dvaddr, dbytes, dmemsz)) = rodata_or_data {
            let data_off = out.len();
            out.extend_from_slice(dbytes);
            write_phdr(
                &mut out[e_phoff + 56..e_phoff + 112],
                6, // PF_R | PF_W
                data_off as u64,
                dvaddr,
                dbytes.len() as u64,
                dmemsz,
            );
        }

        // .strtab
        let strtab_off = out.len();
        out.push(0); // null string at index 0
        let mut name_offs = Vec::with_capacity(funcs.len());
        for &(name, _, _) in funcs {
            name_offs.push(out.len() - strtab_off);
            out.extend_from_slice(name.as_bytes());
            out.push(0);
        }
        let strtab_size = out.len() - strtab_off;

        // .symtab (Elf64_Sym = 24 bytes each; index 0 is null symbol)
        while out.len() % 8 != 0 {
            out.push(0);
        }
        let symtab_off = out.len();
        out.extend_from_slice(&[0u8; 24]); // null symbol
        for (i, &(_, start, size)) in funcs.iter().enumerate() {
            let mut sym = [0u8; 24];
            sym[0..4].copy_from_slice(&(name_offs[i] as u32).to_le_bytes());
            sym[4] = STT_FUNC; // STT_FUNC
            sym[8..16].copy_from_slice(&start.to_le_bytes());
            sym[16..24].copy_from_slice(&size.to_le_bytes());
            out.extend_from_slice(&sym);
        }
        let symtab_size = out.len() - symtab_off;

        // Section headers: [0]=NULL, [1]=.strtab (SHT_STRTAB=3), [2]=.symtab (SHT_SYMTAB=2)
        while out.len() % 8 != 0 {
            out.push(0);
        }
        let shoff = out.len();
        out.extend_from_slice(&[0u8; 64]); // [0] NULL
        // [1] .strtab
        let mut sh1 = [0u8; 64];
        sh1[4..8].copy_from_slice(&3u32.to_le_bytes());
        sh1[24..32].copy_from_slice(&(strtab_off as u64).to_le_bytes());
        sh1[32..40].copy_from_slice(&(strtab_size as u64).to_le_bytes());
        out.extend_from_slice(&sh1);
        // [2] .symtab
        let mut sh2 = [0u8; 64];
        sh2[4..8].copy_from_slice(&SHT_SYMTAB.to_le_bytes());
        sh2[24..32].copy_from_slice(&(symtab_off as u64).to_le_bytes());
        sh2[32..40].copy_from_slice(&(symtab_size as u64).to_le_bytes());
        sh2[40..44].copy_from_slice(&1u32.to_le_bytes()); // sh_link = .strtab (1)
        sh2[56..64].copy_from_slice(&24u64.to_le_bytes()); // sh_entsize = 24
        out.extend_from_slice(&sh2);

        // Fill ELF64 Ehdr
        out[0..4].copy_from_slice(&ELF_MAGIC);
        out[4] = ELFCLASS64;
        out[5] = ELFDATA2LSB;
        out[6] = 1; // EV_CURRENT
        out[16..18].copy_from_slice(&ET_EXEC.to_le_bytes());
        out[18..20].copy_from_slice(&EM_RISCV.to_le_bytes());
        out[20..24].copy_from_slice(&1u32.to_le_bytes());
        out[24..32].copy_from_slice(&entry.to_le_bytes());
        out[32..40].copy_from_slice(&(e_phoff as u64).to_le_bytes());
        out[40..48].copy_from_slice(&(shoff as u64).to_le_bytes());
        out[52..54].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize
        out[54..56].copy_from_slice(&e_phentsize.to_le_bytes());
        out[56..58].copy_from_slice(&e_phnum.to_le_bytes());
        out[58..60].copy_from_slice(&64u16.to_le_bytes()); // e_shentsize
        out[60..62].copy_from_slice(&3u16.to_le_bytes()); // e_shnum
        out
    }

    fn write_phdr(dst: &mut [u8], flags: u32, off: u64, vaddr: u64, filesz: u64, memsz: u64) {
        dst[0..4].copy_from_slice(&PT_LOAD.to_le_bytes());
        dst[4..8].copy_from_slice(&flags.to_le_bytes());
        dst[8..16].copy_from_slice(&off.to_le_bytes());
        dst[16..24].copy_from_slice(&vaddr.to_le_bytes());
        dst[24..32].copy_from_slice(&vaddr.to_le_bytes());
        dst[32..40].copy_from_slice(&filesz.to_le_bytes());
        dst[40..48].copy_from_slice(&memsz.to_le_bytes());
        dst[48..56].copy_from_slice(&8u64.to_le_bytes());
    }

    fn enc(op: Op, rd: u8, rs1: u8, rs2: u8, imm: i64, shamt: u8) -> u32 {
        Instruction { op, rd, rs1, rs2, imm, shamt }.encode()
    }

    #[test]
    fn elf64_loads_executes_and_extracts_symbols() {
        let text_base = 0x1000u64;
        let data_base = 0x1000_0080u64;
        let text = vec![
            // _start:
            enc(Op::Lui, 10, 0, 0, 0x1000_0000, 0),
            enc(Op::Ld, 1, 10, 0, 0x80, 0),
            enc(Op::Jal, 1, 0, 0, 8, 0),      // call add_val (note: writes link to x1! wait use x5)
            enc(Op::Ecall, 0, 0, 0, 0, 0),
            // helper_fn: addi x2, x10, 5; jalr x0, x5, 0
            enc(Op::Addi, 2, 1, 0, 5, 0),
            enc(Op::Jalr, 0, 5, 0, 0, 0),
        ];
        // Fix jal to use rd = x5 so x1 stays intact:
        let mut text = text;
        text[2] = enc(Op::Jal, 5, 0, 0, 8, 0);

        let payload = 42u64.to_le_bytes();
        let elf = build_test_elf64(
            text_base,
            text_base,
            &text,
            Some((data_base, &payload, 64)), // 8 bytes data + 56 bytes .bss zeroed
            &[
                ("_start", text_base, 16),
                ("helper_fn", text_base + 16, 8),
            ],
        );

        let loaded = load_elf64_riscv(&elf, 16).expect("ELF load should succeed");
        assert_eq!(loaded.symbols.len(), 2);
        assert_eq!(loaded.symbols[0].name, "_start");
        assert_eq!(loaded.symbols[1].name, "helper_fn");
        assert_eq!(loaded.config.ram_base, 0x1000_0000);

        let rom = loaded.preprocess().expect("ROM preprocess should succeed");
        let ram_bytes = loaded.materialize_ram_bytes().unwrap();
        let trace = execute_compact(&rom, &ram_bytes, 32).unwrap();
        assert_eq!(trace.final_regs[1], 42);
        assert_eq!(trace.final_regs[2], 47);
    }

    #[test]
    fn elf64_rejects_bad_magic_and_non_riscv() {
        let mut bad = vec![0u8; 64];
        assert!(matches!(load_elf64_riscv(&bad, 16), Err(ElfError::InvalidMagic)));

        bad[0..4].copy_from_slice(&ELF_MAGIC);
        bad[4] = ELFCLASS64;
        bad[5] = ELFDATA2LSB;
        bad[16..18].copy_from_slice(&ET_EXEC.to_le_bytes());
        bad[18..20].copy_from_slice(&62u16.to_le_bytes()); // EM_X86_64
        assert!(matches!(
            load_elf64_riscv(&bad, 16),
            Err(ElfError::UnsupportedMachine(62))
        ));
    }

    #[test]
    fn elf64_rejects_dynamic_and_executable_bss() {
        let text_base = 0x1000u64;
        let text = vec![enc(Op::Ecall, 0, 0, 0, 0, 0)];
        let base_elf = build_test_elf64(text_base, text_base, &text, None, &[]);
        let e_phoff = read_u64(&base_elf, 32).unwrap() as usize;

        // 1. ET_DYN with PT_DYNAMIC rejected
        let mut dyn_elf = base_elf.clone();
        dyn_elf[16..18].copy_from_slice(&ET_DYN.to_le_bytes());
        dyn_elf[e_phoff..e_phoff + 4].copy_from_slice(&PT_DYNAMIC.to_le_bytes());
        assert!(matches!(
            load_elf64_riscv(&dyn_elf, 16),
            Err(ElfError::DynamicRelocationsUnsupported)
        ));

        // 2. PF_X segment with memsz > filesz rejected
        let mut xbss_elf = base_elf;
        let memsz = 16u64;
        xbss_elf[e_phoff + 40..e_phoff + 48].copy_from_slice(&memsz.to_le_bytes());
        assert!(matches!(
            load_elf64_riscv(&xbss_elf, 16),
            Err(ElfError::ExecutableBssUnsupported { .. })
        ));
    }

    #[test]
    fn elf64_loads_and_executes_single_thread_pt_tls() {
        let text_base = 0x1000u64;
        let tls_vaddr = 0x1000_0100u64;
        // _start initializes tp (x4) = tls_vaddr, reads .tdata u64 at 0(tp) into x1,
        // verifies .tbss u64 at 8(tp) is 0 (x2), stores x1 + 7 to 8(tp), reloads into x3, halts.
        let text = vec![
            enc(Op::Lui, 4, 0, 0, 0x1000_0000, 0),
            enc(Op::Addi, 4, 4, 0, 0x100, 0),
            enc(Op::Ld, 1, 4, 0, 0, 0),
            enc(Op::Ld, 2, 4, 0, 8, 0),
            enc(Op::Addi, 5, 1, 0, 7, 0),
            enc(Op::Sd, 0, 4, 5, 8, 0),
            enc(Op::Ld, 3, 4, 0, 8, 0),
            enc(Op::Ecall, 0, 0, 0, 0, 0),
        ];
        let tdata = 0x1122_3344_5566_7788u64.to_le_bytes();
        // Build ELF with PT_LOAD(.text) + PT_TLS(.tdata + .tbss)
        let mut elf = build_test_elf64(
            text_base,
            text_base,
            &text,
            Some((tls_vaddr, &tdata, 32)),
            &[("_start", text_base, 32)],
        );
        // Convert the 2nd phdr from PT_LOAD to PT_TLS to verify standalone PT_TLS loading!
        let e_phoff = read_u64(&elf, 32).unwrap() as usize;
        elf[e_phoff + 56..e_phoff + 60].copy_from_slice(&PT_TLS.to_le_bytes());

        let loaded = load_elf64_riscv(&elf, 16).expect("PT_TLS ELF must load cleanly");
        let tls = loaded.tls.expect("PT_TLS metadata must be present");
        assert_eq!(tls.vaddr, tls_vaddr);
        assert_eq!(tls.filesz, 8);
        assert_eq!(tls.memsz, 32);

        let rom = loaded.preprocess().unwrap();
        let init_ram = loaded.to_sparse_initial_ram().unwrap();
        let trace = crate::rv64i::execute_compact_sparse(&rom, &init_ram, 32).unwrap();
        assert_eq!(trace.final_regs[1], 0x1122_3344_5566_7788);
        assert_eq!(trace.final_regs[2], 0);
        assert_eq!(trace.final_regs[3], 0x1122_3344_5566_7788 + 7);
    }
}
