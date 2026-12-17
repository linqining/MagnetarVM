//! Zero-dependency WebAssembly (`wasm32-unknown-unknown`) 120-bit ZK verifier for MagnetarVM.
//!
//! Exports a minimal, bundler-free C-ABI over linear WASM memory so browsers and Node.js
//! can verify real MagnetarVM `CommittedZkProof` bundles in milliseconds via standard
//! `WebAssembly.instantiateStreaming` with zero npm build steps.

extern crate alloc;

use alloc::vec::Vec;
use core::slice;
use magnetar_verifier_guest::proof_types::{
    decode_committed_zk_proof, decode_preprocessed_rom, decode_sparse_initial_ram,
};
use magnetar_verifier_guest::zk::verify_committed_magnetar_zk_guest;

/// Verification status codes returned by [`wasm_verify_zk`].
pub const STATUS_OK: i32 = 0;
pub const STATUS_BAD_ROM: i32 = 1;
pub const STATUS_BAD_RAM: i32 = 2;
pub const STATUS_BAD_PROOF: i32 = 3;
pub const STATUS_VERIFY_FAILED: i32 = 4;

/// Verify a wire-encoded `(rom, initial_ram, committed_zk_proof)` triple and return
/// its cryptographically bound 32-byte `SYS_COMMIT` public output digest.
pub fn verify_zk_bundle_bytes(
    rom_bytes: &[u8],
    ram_bytes: &[u8],
    proof_bytes: &[u8],
) -> Result<[u8; 32], (i32, &'static str)> {
    let rom = decode_preprocessed_rom(rom_bytes).map_err(|e| (STATUS_BAD_ROM, e))?;
    let ram = decode_sparse_initial_ram(ram_bytes).map_err(|e| (STATUS_BAD_RAM, e))?;
    let proof = decode_committed_zk_proof(proof_bytes).map_err(|e| (STATUS_BAD_PROOF, e))?;

    verify_committed_magnetar_zk_guest(&rom, &ram, &proof)
        .map_err(|e| (STATUS_VERIFY_FAILED, e))?;

    let mut digest = [0u8; 32];
    for (i, &w) in proof.pub_out_words.iter().enumerate() {
        digest[i * 8..(i + 1) * 8].copy_from_slice(&w.to_le_bytes());
    }
    Ok(digest)
}

/// Allocate `len` bytes in WASM linear memory for host-to-WASM buffer copies.
#[no_mangle]
pub extern "C" fn wasm_alloc(len: usize) -> *mut u8 {
    let mut buf = Vec::<u8>::with_capacity(len);
    let ptr = buf.as_mut_ptr();
    core::mem::forget(buf);
    ptr
}

/// Free a buffer previously allocated by [`wasm_alloc`].
///
/// # Safety
/// `ptr` must have been returned by `wasm_alloc(len)` and not freed previously.
#[no_mangle]
pub unsafe extern "C" fn wasm_free(ptr: *mut u8, len: usize) {
    if !ptr.is_null() && len > 0 {
        drop(Vec::from_raw_parts(ptr, 0, len));
    }
}

/// Verify a 120-bit ZK proof in WASM linear memory.
///
/// On success (`STATUS_OK = 0`), writes the 32-byte committed public output digest
/// to `out_digest_ptr` (if non-null).
///
/// # Safety
/// All pointer/length pairs must point to valid readable ranges in linear memory,
/// and `out_digest_ptr` must be either null or writable for 32 bytes.
#[no_mangle]
pub unsafe extern "C" fn wasm_verify_zk(
    rom_ptr: *const u8,
    rom_len: usize,
    ram_ptr: *const u8,
    ram_len: usize,
    proof_ptr: *const u8,
    proof_len: usize,
    out_digest_ptr: *mut u8,
) -> i32 {
    let rom_bytes = slice::from_raw_parts(rom_ptr, rom_len);
    let ram_bytes = slice::from_raw_parts(ram_ptr, ram_len);
    let proof_bytes = slice::from_raw_parts(proof_ptr, proof_len);

    match verify_zk_bundle_bytes(rom_bytes, ram_bytes, proof_bytes) {
        Ok(digest) => {
            if !out_digest_ptr.is_null() {
                let out = slice::from_raw_parts_mut(out_digest_ptr, 32);
                out.copy_from_slice(&digest);
            }
            STATUS_OK
        }
        Err((code, _)) => code,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use magnetar_fast::guest_wire::{
        encode_committed_zk_proof, encode_preprocessed_rom, encode_sparse_initial_ram,
    };
    use magnetar_fast::rng::ZkRng;
    use magnetar_fast::rv64i::{
        build_dual_cpu_r1cs, execute_to_halt_auto_pad, preprocess_rv64i, HintTape,
    };
    use magnetar_fast::sparse_ram::SparseInitialRam;
    use magnetar_fast::tree_recursion::prove_committed_magnetar_zk;
    use magnetar_spec::syscall::{SYS_COMMIT, SYS_EXIT, SYS_HINT};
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

    #[test]
    fn wasm_verifier_accepts_valid_zk_proof_and_rejects_tamper() {
        let mut rom_words = Vec::new();
        // Read 1 word from SYS_HINT into x10, store at ram_base, commit, exit
        rom_words.push(inst(Op::Addi, 17, 0, 0, SYS_HINT as i64));
        rom_words.push(inst(Op::Ecall, 0, 0, 0, 0));
        rom_words.push(inst(Op::Lui, 5, 0, 0, 0x0010_0000));
        rom_words.push(inst(Op::Sd, 0, 5, 10, 0));
        rom_words.push(inst(Op::Addi, 10, 5, 0, 0));
        rom_words.push(inst(Op::Addi, 17, 0, 0, SYS_COMMIT as i64));
        rom_words.push(inst(Op::Ecall, 0, 0, 0, 0));
        rom_words.push(inst(Op::Addi, 10, 0, 0, 0));
        rom_words.push(inst(Op::Addi, 17, 0, 0, SYS_EXIT as i64));
        rom_words.push(inst(Op::Ecall, 0, 0, 0, 0));

        let cfg = MachineConfig {
            entry: 0,
            rom_base: 0,
            ram_base: 0x0010_0000,
            ram_size: 1 << 11,
            stack_top: 0x0010_0800,
            max_cycles: 1 << 10,
        };
        let rom = preprocess_rv64i(&ProgramImage::new(0, rom_words), &cfg, 8).unwrap();
        let init_ram = SparseInitialRam::new();
        let mut hints = HintTape::new(vec![0xdead_beef_cafe_babe]);
        let seg = execute_to_halt_auto_pad(&rom, &init_ram, &mut hints, 1 << 10).unwrap();
        let r1cs = build_dual_cpu_r1cs(rom.rom_base, rom.ram_base);
        let mut rng = ZkRng::from_seed([42u8; 32]);
        let (zk_proof, _) =
            prove_committed_magnetar_zk(&rom, seg, Some(&r1cs), &mut rng).unwrap();

        let rom_bytes = encode_preprocessed_rom(&rom);
        let ram_bytes = encode_sparse_initial_ram(&init_ram);
        let proof_bytes = encode_committed_zk_proof(&zk_proof);

        let digest = verify_zk_bundle_bytes(&rom_bytes, &ram_bytes, &proof_bytes).unwrap();
        assert_eq!(&digest[0..8], &0xdead_beef_cafe_babeu64.to_le_bytes());

        // Tamper a proof byte -> must reject
        let mut bad_proof = proof_bytes.clone();
        let mid = bad_proof.len() / 2;
        bad_proof[mid] ^= 0x01;
        assert!(verify_zk_bundle_bytes(&rom_bytes, &ram_bytes, &bad_proof).is_err());
    }
}
