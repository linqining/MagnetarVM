use crate::{decode, decode_compressed, Addr, Instruction, Op, Word};

/// One decoded instruction from a mixed 16-bit (RVC) / 32-bit (RV64IMA) ROM stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodedInstruction {
    /// Halfword index (`(pc - rom_base) / 2`).
    pub half_idx: usize,
    /// Architectural instruction byte length (`2` for RVC, `4` for standard 32-bit).
    pub byte_len: u8,
    pub instr: Instruction,
}

/// A loaded program image.
///
/// `rom` holds legacy 32-bit instruction slots; when `rom_halfwords` is non-empty,
/// it holds a raw little-endian 16-bit halfword instruction stream supporting mixed
/// 16-bit RV64C compressed and 32-bit RV64IMA instructions. `data` is copied into
/// RAM at `config.ram_base` before execution.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct ProgramImage {
    pub entry: Word,
    pub rom: Vec<u32>,
    #[serde(default)]
    pub rom_halfwords: Vec<u16>,
    pub data: Vec<u8>,
}

impl ProgramImage {
    pub fn new(entry: Addr, rom: Vec<u32>) -> Self {
        Self {
            entry,
            rom,
            rom_halfwords: Vec::new(),
            data: Vec::new(),
        }
    }

    /// Construct a program image from a mixed 16-bit / 32-bit halfword stream.
    pub fn from_halfwords(entry: Addr, rom_halfwords: Vec<u16>) -> Self {
        Self {
            entry,
            rom: Vec::new(),
            rom_halfwords,
            data: Vec::new(),
        }
    }

    /// Construct a program image from raw little-endian instruction bytes (length must be even).
    pub fn from_bytes(entry: Addr, bytes: &[u8]) -> Result<Self, &'static str> {
        if bytes.len() % 2 != 0 {
            return Err("program code byte length must be 2-byte aligned");
        }
        let mut halfs = Vec::with_capacity(bytes.len() / 2);
        for chunk in bytes.chunks_exact(2) {
            halfs.push(u16::from_le_bytes([chunk[0], chunk[1]]));
        }
        Ok(Self::from_halfwords(entry, halfs))
    }

    pub fn with_data(mut self, data: Vec<u8>) -> Self {
        self.data = data;
        self
    }

    /// Return the underlying 16-bit halfword code stream (expanding `rom` if `rom_halfwords` is empty).
    pub fn code_halfwords(&self) -> Vec<u16> {
        if !self.rom_halfwords.is_empty() {
            return self.rom_halfwords.clone();
        }
        let mut out = Vec::with_capacity(self.rom.len() * 2);
        for &w in &self.rom {
            out.push(w as u16);
            out.push((w >> 16) as u16);
        }
        out
    }

    /// Total code byte length.
    pub fn code_byte_len(&self) -> usize {
        if !self.rom_halfwords.is_empty() {
            self.rom_halfwords.len() * 2
        } else {
            self.rom.len() * 4
        }
    }

    /// Decode the mixed 16-bit (RV64C) / 32-bit (RV64IMA) instruction stream sequentially.
    ///
    /// Returns `(half_idx, error_message)` on any invalid/truncated encoding.
    pub fn decode_stream(&self) -> Result<Vec<DecodedInstruction>, (usize, String)> {
        let halfs = self.code_halfwords();
        let mut out = Vec::with_capacity(halfs.len() / 2 + 1);
        let mut pos = 0usize;
        while pos < halfs.len() {
            let lo = halfs[pos];
            if (lo & 0x3) != 0x3 {
                let instr = if lo == 0x0000 {
                    // RISC-V compressed `c.unimp` (permanently reserved illegal trap),
                    // emitted by LLVM `llvm.trap()` on RV64C targets after `noreturn` calls.
                    // Maps to `Op::Ebreak` (unprovable self-looping trap), matching 32-bit `unimp` (0xc000_1073).
                    Instruction::new(Op::Ebreak)
                } else {
                    decode_compressed(lo).map_err(|e| (pos, e.to_string()))?
                };
                out.push(DecodedInstruction {
                    half_idx: pos,
                    byte_len: 2,
                    instr,
                });
                pos += 1;
            } else {
                if pos + 1 >= halfs.len() {
                    return Err((
                        pos,
                        format!("truncated 32-bit instruction at halfword {pos} (lo={lo:#06x})"),
                    ));
                }
                let hi = halfs[pos + 1];
                let word = (lo as u32) | ((hi as u32) << 16);
                let instr = decode(word).map_err(|e| (pos, e.to_string()))?;
                out.push(DecodedInstruction {
                    half_idx: pos,
                    byte_len: 4,
                    instr,
                });
                pos += 2;
            }
        }
        Ok(out)
    }

    pub fn len(&self) -> usize {
        if !self.rom_halfwords.is_empty() {
            self.rom_halfwords.len()
        } else {
            self.rom.len()
        }
    }

    pub fn is_empty(&self) -> bool {
        self.rom.is_empty() && self.rom_halfwords.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn program_image_tracks_length_and_data() {
        let image = ProgramImage::new(0x1000, vec![1, 2, 3]);
        assert_eq!(image.len(), 3);
        assert!(!image.is_empty());
        assert!(image.data.is_empty());

        let image = image.with_data(vec![7, 8]);
        assert_eq!(image.data, vec![7, 8]);
        assert!(ProgramImage::new(0x1000, Vec::new()).is_empty());
    }

    #[test]
    fn decode_stream_maps_c_unimp_to_ebreak() {
        let image = ProgramImage::from_halfwords(0x1000, vec![0x0001, 0x0000]);
        let decoded = image.decode_stream().expect("decode_stream should succeed");
        assert_eq!(decoded.len(), 2);
        assert_eq!(decoded[0].byte_len, 2);
        assert_eq!(decoded[0].instr.op, Op::Addi);
        assert_eq!(decoded[1].byte_len, 2);
        assert_eq!(decoded[1].instr.op, Op::Ebreak);
    }
}
