//! Zero-dependency WebAssembly (`wasm32-unknown-unknown`) 120-bit ZK verifier for MagnetarVM.
//!
//! Exports a minimal, bundler-free C-ABI over linear WASM memory so browsers and Node.js
//! can verify real MagnetarVM `CommittedZkProof` bundles in milliseconds via standard
//! `WebAssembly.instantiateStreaming` with zero npm build steps.

extern crate alloc;

use alloc::vec::Vec;
use core::slice;
use magnetar_verifier_guest::mem_cont::decode_continuation_statement;
use magnetar_verifier_guest::proof_types::{
    decode_committed_rom_header, decode_committed_zk_proof, decode_preprocessed_rom,
    decode_recursion_statement, decode_sparse_initial_ram,
};
use magnetar_verifier_guest::vm_verify::{committed_rom_digest, sparse_initial_ram_digest};
use magnetar_verifier_guest::zk::{
    verify_committed_magnetar_zk_guest, verify_committed_magnetar_zk_guest_with_rom_header,
};

/// Verification status codes returned by [`wasm_verify_zk`], [`wasm_verify_zk_committed_rom`],
/// and [`wasm_verify_recursive_root_zk`].
pub const STATUS_OK: i32 = 0;
pub const STATUS_BAD_ROM: i32 = 1;
pub const STATUS_BAD_RAM: i32 = 2;
pub const STATUS_BAD_PROOF: i32 = 3;
pub const STATUS_VERIFY_FAILED: i32 = 4;
pub const STATUS_BAD_STATEMENT: i32 = 5;

#[inline]
fn pub_out_words_to_digest(words: &[u64; 4]) -> [u8; 32] {
    let mut digest = [0u8; 32];
    for (i, &w) in words.iter().enumerate() {
        digest[i * 8..(i + 1) * 8].copy_from_slice(&w.to_le_bytes());
    }
    digest
}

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

    Ok(pub_out_words_to_digest(&proof.pub_out_words))
}

/// Verify a wire-encoded `(committed_rom_header, initial_ram, committed_zk_proof)` triple
/// in `O(1)` ROM size (no full `PreprocessedRom` required) and return its bound 32-byte
/// `SYS_COMMIT` public output digest.
pub fn verify_zk_committed_rom_bundle_bytes(
    rom_hdr_bytes: &[u8],
    ram_bytes: &[u8],
    proof_bytes: &[u8],
) -> Result<[u8; 32], (i32, &'static str)> {
    let rom_hdr = decode_committed_rom_header(rom_hdr_bytes).map_err(|e| (STATUS_BAD_ROM, e))?;
    let ram = decode_sparse_initial_ram(ram_bytes).map_err(|e| (STATUS_BAD_RAM, e))?;
    let proof = decode_committed_zk_proof(proof_bytes).map_err(|e| (STATUS_BAD_PROOF, e))?;

    verify_committed_magnetar_zk_guest_with_rom_header(&rom_hdr, &ram, &proof)
        .map_err(|e| (STATUS_VERIFY_FAILED, e))?;

    Ok(pub_out_words_to_digest(&proof.pub_out_words))
}

/// Verify a 120-bit ZK recursive root proof against a succinct verifier `CommittedRomHeader`,
/// verifier `SparseInitialRam`, expected application `(app_rom_digest, app_init_ram_digest)`,
/// and `RecursionStatement`.
///
/// Checks that `stmt` binds both the exact verifier `(rom_hdr, initial_ram)` and the expected
/// application `(app_rom_digest, app_init_ram_digest)`, verifies the outer 120-bit ZK proof in
/// `O(1)` ROM cost, confirms `proof.pub_out_words == stmt.digest()`, and returns the authenticated
/// 32-byte `stmt.folded_io_digest`.
pub fn verify_recursive_root_zk_bytes(
    verifier_rom_hdr_bytes: &[u8],
    verifier_ram_bytes: &[u8],
    expected_app_rom_digest: &[u8; 32],
    expected_app_ram_digest: &[u8; 32],
    stmt_bytes: &[u8],
    proof_bytes: &[u8],
) -> Result<[u8; 32], (i32, &'static str)> {
    let rom_hdr =
        decode_committed_rom_header(verifier_rom_hdr_bytes).map_err(|e| (STATUS_BAD_ROM, e))?;
    let ram = decode_sparse_initial_ram(verifier_ram_bytes).map_err(|e| (STATUS_BAD_RAM, e))?;
    let stmt = decode_recursion_statement(stmt_bytes).map_err(|e| (STATUS_BAD_STATEMENT, e))?;
    let proof = decode_committed_zk_proof(proof_bytes).map_err(|e| (STATUS_BAD_PROOF, e))?;

    if stmt.num_verified_proofs == 0 {
        return Err((STATUS_VERIFY_FAILED, "statement has zero verified proofs"));
    }
    if stmt.verifier_rom_digest != committed_rom_digest(&rom_hdr) {
        return Err((STATUS_VERIFY_FAILED, "statement verifier_rom_digest mismatch"));
    }
    if stmt.verifier_init_ram_digest != sparse_initial_ram_digest(&ram, rom_hdr.ram_addr_bits) {
        return Err((
            STATUS_VERIFY_FAILED,
            "statement verifier_init_ram_digest mismatch",
        ));
    }
    if stmt.app_rom_digest != *expected_app_rom_digest {
        return Err((STATUS_VERIFY_FAILED, "statement app_rom_digest mismatch"));
    }
    if stmt.app_init_ram_digest != *expected_app_ram_digest {
        return Err((
            STATUS_VERIFY_FAILED,
            "statement app_init_ram_digest mismatch",
        ));
    }

    verify_committed_magnetar_zk_guest_with_rom_header(&rom_hdr, &ram, &proof)
        .map_err(|e| (STATUS_VERIFY_FAILED, e))?;

    if pub_out_words_to_digest(&proof.pub_out_words) != stmt.digest() {
        return Err((
            STATUS_VERIFY_FAILED,
            "root proof SYS_COMMIT digest != stmt.digest()",
        ));
    }

    Ok(stmt.folded_io_digest)
}

/// Verify a finalized 120-bit ZK continuation recursive root proof in `O(1)` time against
/// `(leaf_verifier_rom_digest, leaf_verifier_ram_digest, join_verifier_rom_hdr, join_verifier_ram, expected_app_rom_digest, expected_app_ram_digest, stmt, root_proof)`.
///
/// Returns the authenticated 32-byte `stmt.pub_io_digest` committed by the final halted segment.
#[allow(clippy::too_many_arguments)]
pub fn verify_continuation_root_zk_bytes(
    leaf_verifier_rom_digest: &[u8; 32],
    leaf_verifier_ram_digest: &[u8; 32],
    join_verifier_rom_hdr_bytes: &[u8],
    join_verifier_ram_bytes: &[u8],
    expected_app_rom_digest: &[u8; 32],
    expected_app_ram_digest: &[u8; 32],
    stmt_bytes: &[u8],
    proof_bytes: &[u8],
) -> Result<[u8; 32], (i32, &'static str)> {
    let rom_hdr =
        decode_committed_rom_header(join_verifier_rom_hdr_bytes).map_err(|e| (STATUS_BAD_ROM, e))?;
    let ram = decode_sparse_initial_ram(join_verifier_ram_bytes).map_err(|e| (STATUS_BAD_RAM, e))?;
    let stmt = decode_continuation_statement(stmt_bytes).map_err(|e| (STATUS_BAD_STATEMENT, e))?;
    let proof = decode_committed_zk_proof(proof_bytes).map_err(|e| (STATUS_BAD_PROOF, e))?;

    if stmt.is_finalized != 1
        || stmt.total_segments == 0
        || stmt.total_segments > u16::MAX as u64
        || stmt.start_seg_idx != 0
        || stmt.end_seg_idx != stmt.total_segments
        || stmt.start_mpc != 0
        || stmt.final_mpc != 0
        || stmt.next_mpc != 0
        || stmt.start_regs_digest != [0u8; 32]
        || stmt.end_regs_digest != [0u8; 32]
        || stmt.read_prod != [0, 0]
        || stmt.write_prod != [0, 0]
    {
        return Err((
            STATUS_VERIFY_FAILED,
            "continuation statement is not canonically finalized over 0..total_segments",
        ));
    }
    if stmt.leaf_verifier_rom_digest != *leaf_verifier_rom_digest
        || stmt.leaf_verifier_init_ram_digest != *leaf_verifier_ram_digest
    {
        return Err((
            STATUS_VERIFY_FAILED,
            "continuation leaf verifier identity mismatch",
        ));
    }
    if stmt.verifier_rom_digest != committed_rom_digest(&rom_hdr) {
        return Err((
            STATUS_VERIFY_FAILED,
            "continuation join verifier_rom_digest mismatch",
        ));
    }
    if stmt.verifier_init_ram_digest != sparse_initial_ram_digest(&ram, rom_hdr.ram_addr_bits) {
        return Err((
            STATUS_VERIFY_FAILED,
            "continuation join verifier_init_ram_digest mismatch",
        ));
    }
    if stmt.app_rom_digest != *expected_app_rom_digest {
        return Err((
            STATUS_VERIFY_FAILED,
            "continuation app_rom_digest mismatch",
        ));
    }
    if stmt.app_init_ram_digest != *expected_app_ram_digest {
        return Err((
            STATUS_VERIFY_FAILED,
            "continuation app_init_ram_digest mismatch",
        ));
    }

    verify_committed_magnetar_zk_guest_with_rom_header(&rom_hdr, &ram, &proof)
        .map_err(|e| (STATUS_VERIFY_FAILED, e))?;

    if pub_out_words_to_digest(&proof.pub_out_words) != stmt.digest() {
        return Err((
            STATUS_VERIFY_FAILED,
            "continuation root proof SYS_COMMIT digest != stmt.digest()",
        ));
    }

    Ok(stmt.pub_io_digest)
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
    if rom_ptr.is_null() || ram_ptr.is_null() || proof_ptr.is_null() {
        return STATUS_BAD_PROOF;
    }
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

/// Verify a 120-bit ZK proof using a succinct `CommittedRomHeader` (`O(1)` ROM size).
///
/// On success (`STATUS_OK = 0`), writes the 32-byte committed public output digest
/// to `out_digest_ptr` (if non-null).
///
/// # Safety
/// All pointer/length pairs must point to valid readable ranges in linear memory,
/// and `out_digest_ptr` must be either null or writable for 32 bytes.
#[no_mangle]
pub unsafe extern "C" fn wasm_verify_zk_committed_rom(
    rom_hdr_ptr: *const u8,
    rom_hdr_len: usize,
    ram_ptr: *const u8,
    ram_len: usize,
    proof_ptr: *const u8,
    proof_len: usize,
    out_digest_ptr: *mut u8,
) -> i32 {
    if rom_hdr_ptr.is_null() || ram_ptr.is_null() || proof_ptr.is_null() {
        return STATUS_BAD_PROOF;
    }
    let rom_hdr_bytes = slice::from_raw_parts(rom_hdr_ptr, rom_hdr_len);
    let ram_bytes = slice::from_raw_parts(ram_ptr, ram_len);
    let proof_bytes = slice::from_raw_parts(proof_ptr, proof_len);

    match verify_zk_committed_rom_bundle_bytes(rom_hdr_bytes, ram_bytes, proof_bytes) {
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

/// Verify a 120-bit ZK recursive root proof against `(verifier_rom_hdr, verifier_ram, stmt, root_proof)`.
///
/// On success (`STATUS_OK = 0`), writes the 32-byte authenticated `stmt.folded_io_digest`
/// to `out_folded_io_ptr` (if non-null).
///
/// # Safety
/// All pointer/length pairs must point to valid readable ranges in linear memory,
/// and `out_folded_io_ptr` must be either null or writable for 32 bytes.
#[no_mangle]
pub unsafe extern "C" fn wasm_verify_recursive_root_zk(
    verifier_rom_hdr_ptr: *const u8,
    verifier_rom_hdr_len: usize,
    verifier_ram_ptr: *const u8,
    verifier_ram_len: usize,
    expected_app_rom_digest_ptr: *const u8,
    expected_app_ram_digest_ptr: *const u8,
    stmt_ptr: *const u8,
    stmt_len: usize,
    proof_ptr: *const u8,
    proof_len: usize,
    out_folded_io_ptr: *mut u8,
) -> i32 {
    if expected_app_rom_digest_ptr.is_null() || expected_app_ram_digest_ptr.is_null() {
        return STATUS_BAD_ROM;
    }
    let mut app_rom_d = [0u8; 32];
    let mut app_ram_d = [0u8; 32];
    app_rom_d.copy_from_slice(slice::from_raw_parts(expected_app_rom_digest_ptr, 32));
    app_ram_d.copy_from_slice(slice::from_raw_parts(expected_app_ram_digest_ptr, 32));
    if verifier_rom_hdr_ptr.is_null()
        || verifier_ram_ptr.is_null()
        || stmt_ptr.is_null()
        || proof_ptr.is_null()
    {
        return STATUS_BAD_PROOF;
    }
    let rom_hdr_bytes = slice::from_raw_parts(verifier_rom_hdr_ptr, verifier_rom_hdr_len);
    let ram_bytes = slice::from_raw_parts(verifier_ram_ptr, verifier_ram_len);
    let stmt_bytes = slice::from_raw_parts(stmt_ptr, stmt_len);
    let proof_bytes = slice::from_raw_parts(proof_ptr, proof_len);

    match verify_recursive_root_zk_bytes(
        rom_hdr_bytes,
        ram_bytes,
        &app_rom_d,
        &app_ram_d,
        stmt_bytes,
        proof_bytes,
    ) {
        Ok(folded_io) => {
            if !out_folded_io_ptr.is_null() {
                let out = slice::from_raw_parts_mut(out_folded_io_ptr, 32);
                out.copy_from_slice(&folded_io);
            }
            STATUS_OK
        }
        Err((code, _)) => code,
    }
}

/// Verify a finalized 120-bit ZK continuation recursive root proof in `O(1)` time.
///
/// On success (`STATUS_OK = 0`), writes the 32-byte authenticated `stmt.pub_io_digest`
/// to `out_pub_io_ptr` (if non-null).
///
/// # Safety
/// `leaf_rom_digest_ptr`, `leaf_ram_digest_ptr`, `expected_app_rom_digest_ptr`, and
/// `expected_app_ram_digest_ptr` must each point to 32 readable bytes;
/// all pointer/length pairs must point to valid readable ranges in linear memory;
/// `out_pub_io_ptr` must be either null or writable for 32 bytes.
#[no_mangle]
pub unsafe extern "C" fn wasm_verify_continuation_root_zk(
    leaf_rom_digest_ptr: *const u8,
    leaf_ram_digest_ptr: *const u8,
    join_rom_hdr_ptr: *const u8,
    join_rom_hdr_len: usize,
    join_ram_ptr: *const u8,
    join_ram_len: usize,
    expected_app_rom_digest_ptr: *const u8,
    expected_app_ram_digest_ptr: *const u8,
    stmt_ptr: *const u8,
    stmt_len: usize,
    proof_ptr: *const u8,
    proof_len: usize,
    out_pub_io_ptr: *mut u8,
) -> i32 {
    if leaf_rom_digest_ptr.is_null()
        || leaf_ram_digest_ptr.is_null()
        || expected_app_rom_digest_ptr.is_null()
        || expected_app_ram_digest_ptr.is_null()
    {
        return STATUS_BAD_ROM;
    }
    let mut leaf_rom_d = [0u8; 32];
    let mut leaf_ram_d = [0u8; 32];
    let mut app_rom_d = [0u8; 32];
    let mut app_ram_d = [0u8; 32];
    leaf_rom_d.copy_from_slice(slice::from_raw_parts(leaf_rom_digest_ptr, 32));
    leaf_ram_d.copy_from_slice(slice::from_raw_parts(leaf_ram_digest_ptr, 32));
    app_rom_d.copy_from_slice(slice::from_raw_parts(expected_app_rom_digest_ptr, 32));
    app_ram_d.copy_from_slice(slice::from_raw_parts(expected_app_ram_digest_ptr, 32));
    if join_rom_hdr_ptr.is_null()
        || join_ram_ptr.is_null()
        || stmt_ptr.is_null()
        || proof_ptr.is_null()
    {
        return STATUS_BAD_PROOF;
    }
    let rom_hdr_bytes = slice::from_raw_parts(join_rom_hdr_ptr, join_rom_hdr_len);
    let ram_bytes = slice::from_raw_parts(join_ram_ptr, join_ram_len);
    let stmt_bytes = slice::from_raw_parts(stmt_ptr, stmt_len);
    let proof_bytes = slice::from_raw_parts(proof_ptr, proof_len);

    match verify_continuation_root_zk_bytes(
        &leaf_rom_d,
        &leaf_ram_d,
        rom_hdr_bytes,
        ram_bytes,
        &app_rom_d,
        &app_ram_d,
        stmt_bytes,
        proof_bytes,
    ) {
        Ok(pub_io) => {
            if !out_pub_io_ptr.is_null() {
                let out = slice::from_raw_parts_mut(out_pub_io_ptr, 32);
                out.copy_from_slice(&pub_io);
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
        encode_committed_rom_header, encode_committed_zk_proof, encode_preprocessed_rom,
        encode_recursion_statement, encode_sparse_initial_ram,
    };
    use magnetar_fast::magnetar::{committed_rom_digest, CommittedRom};
    use magnetar_fast::rng::ZkRng;
    use magnetar_fast::rv64i::{
        build_dual_cpu_r1cs, execute_to_halt_auto_pad, preprocess_rv64i, HintTape,
    };
    use magnetar_fast::sparse_ram::SparseInitialRam;
    use magnetar_fast::tree_recursion::{
        prove_committed_magnetar_zk, prove_committed_magnetar_zk_with_rom_commitment,
        RecursionStatement,
    };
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
        // Read 4 words from SYS_HINT into RAM at ram_base, commit, exit
        rom_words.push(inst(Op::Lui, 5, 0, 0, 0x0010_0000));
        rom_words.push(inst(Op::Addi, 17, 0, 0, SYS_HINT as i64));
        for i in 0..4i64 {
            rom_words.push(inst(Op::Ecall, 0, 0, 0, 0));
            rom_words.push(inst(Op::Sd, 0, 5, 10, i * 8));
        }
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
        let r1cs = build_dual_cpu_r1cs(rom.rom_base, rom.ram_base);

        // 1. Inline ROM ZK proof
        let mut hints = HintTape::new(vec![0xdead_beef_cafe_babe, 1, 2, 3]);
        let seg = execute_to_halt_auto_pad(&rom, &init_ram, &mut hints, 1 << 10).unwrap();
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

        // 2. Succinct CommittedRomHeader + RecursiveRootZk verification
        let crom = CommittedRom::from_rom(&rom).unwrap();
        let stmt = RecursionStatement {
            verifier_rom_digest: committed_rom_digest(&crom.header),
            verifier_init_ram_digest: init_ram.digest(rom.ram_addr_bits),
            app_rom_digest: [0x11u8; 32],
            app_init_ram_digest: [0x22u8; 32],
            folded_io_digest: [0x33u8; 32],
            num_verified_proofs: 4,
            recursion_depth: 2,
        };
        let stmt_digest = stmt.digest();
        let stmt_words: Vec<u64> = (0..4)
            .map(|i| u64::from_le_bytes(stmt_digest[i * 8..(i + 1) * 8].try_into().unwrap()))
            .collect();
        let mut hints_c = HintTape::new(stmt_words);
        let seg_c = execute_to_halt_auto_pad(&rom, &init_ram, &mut hints_c, 1 << 10).unwrap();
        let (zk_c_proof, _) = prove_committed_magnetar_zk_with_rom_commitment(
            &rom,
            Some(&crom),
            seg_c,
            Some(&r1cs),
            &mut rng,
        )
        .unwrap();

        let rom_hdr_bytes = encode_committed_rom_header(&crom.header);
        let c_proof_bytes = encode_committed_zk_proof(&zk_c_proof);
        let stmt_bytes = encode_recursion_statement(&stmt);

        assert_eq!(
            verify_zk_committed_rom_bundle_bytes(&rom_hdr_bytes, &ram_bytes, &c_proof_bytes)
                .unwrap(),
            stmt_digest
        );
        assert_eq!(
            verify_recursive_root_zk_bytes(
                &rom_hdr_bytes,
                &ram_bytes,
                &stmt.app_rom_digest,
                &stmt.app_init_ram_digest,
                &stmt_bytes,
                &c_proof_bytes
            )
            .unwrap(),
            stmt.folded_io_digest
        );

        // Reject wrong app_rom_digest -> must reject
        let mut wrong_app_rom = stmt.app_rom_digest;
        wrong_app_rom[0] ^= 1;
        assert!(verify_recursive_root_zk_bytes(
            &rom_hdr_bytes,
            &ram_bytes,
            &wrong_app_rom,
            &stmt.app_init_ram_digest,
            &stmt_bytes,
            &c_proof_bytes
        )
        .is_err());

        // Tamper statement folded_io_digest -> must reject
        let mut bad_stmt = stmt;
        bad_stmt.folded_io_digest[0] ^= 1;
        assert!(verify_recursive_root_zk_bytes(
            &rom_hdr_bytes,
            &ram_bytes,
            &stmt.app_rom_digest,
            &stmt.app_init_ram_digest,
            &encode_recursion_statement(&bad_stmt),
            &c_proof_bytes
        )
        .is_err());

        // Tamper zero num_verified_proofs -> must reject
        let mut zero_stmt = stmt;
        zero_stmt.num_verified_proofs = 0;
        assert!(verify_recursive_root_zk_bytes(
            &rom_hdr_bytes,
            &ram_bytes,
            &stmt.app_rom_digest,
            &stmt.app_init_ram_digest,
            &encode_recursion_statement(&zero_stmt),
            &c_proof_bytes
        )
        .is_err());

        // Tamper rom_hdr -> must reject
        let mut bad_hdr = rom_hdr_bytes.clone();
        let last = bad_hdr.len() - 1;
        bad_hdr[last] ^= 0x01;
        assert!(verify_zk_committed_rom_bundle_bytes(&bad_hdr, &ram_bytes, &c_proof_bytes).is_err());

        // 3. Succinct O(1) ContinuationRootZk verification + tamper checks
        let leaf_rom_d = [0xAAu8; 32];
        let leaf_ram_d = [0xBBu8; 32];
        let cstmt = magnetar_fast::tree_recursion::ContinuationStatement {
            leaf_verifier_rom_digest: leaf_rom_d,
            leaf_verifier_init_ram_digest: leaf_ram_d,
            verifier_rom_digest: committed_rom_digest(&crom.header),
            verifier_init_ram_digest: init_ram.digest(rom.ram_addr_bits),
            app_rom_digest: [0x11u8; 32],
            app_init_ram_digest: [0x22u8; 32],
            window_log_cycles: 8,
            total_segments: 8,
            start_seg_idx: 0,
            end_seg_idx: 8,
            start_mpc: 0,
            final_mpc: 0,
            next_mpc: 0,
            is_finalized: 1,
            start_regs_digest: [0u8; 32],
            end_regs_digest: [0u8; 32],
            cm_root: [0x44u8; 32],
            global_ch_digest: [0x55u8; 32],
            read_prod: [0, 0],
            write_prod: [0, 0],
            pub_io_digest: [0x77u8; 32],
        };
        let cstmt_digest = cstmt.digest();
        let cstmt_words: Vec<u64> = (0..4)
            .map(|i| u64::from_le_bytes(cstmt_digest[i * 8..(i + 1) * 8].try_into().unwrap()))
            .collect();
        let mut hints_cont = HintTape::new(cstmt_words);
        let seg_cont =
            execute_to_halt_auto_pad(&rom, &init_ram, &mut hints_cont, 1 << 10).unwrap();
        let (zk_cont_proof, _) = prove_committed_magnetar_zk_with_rom_commitment(
            &rom,
            Some(&crom),
            seg_cont,
            Some(&r1cs),
            &mut rng,
        )
        .unwrap();
        let cstmt_bytes = magnetar_fast::guest_wire::encode_continuation_statement(&cstmt);
        let cont_proof_bytes = encode_committed_zk_proof(&zk_cont_proof);

        assert_eq!(
            verify_continuation_root_zk_bytes(
                &leaf_rom_d,
                &leaf_ram_d,
                &rom_hdr_bytes,
                &ram_bytes,
                &cstmt.app_rom_digest,
                &cstmt.app_init_ram_digest,
                &cstmt_bytes,
                &cont_proof_bytes,
            )
            .unwrap(),
            cstmt.pub_io_digest
        );

        // Reject wrong app_rom_digest
        assert!(verify_continuation_root_zk_bytes(
            &leaf_rom_d,
            &leaf_ram_d,
            &rom_hdr_bytes,
            &ram_bytes,
            &wrong_app_rom,
            &cstmt.app_init_ram_digest,
            &cstmt_bytes,
            &cont_proof_bytes,
        )
        .is_err());

        // Reject unfinalized statement
        let mut unfin = cstmt;
        unfin.is_finalized = 0;
        assert!(verify_continuation_root_zk_bytes(
            &leaf_rom_d,
            &leaf_ram_d,
            &rom_hdr_bytes,
            &ram_bytes,
            &cstmt.app_rom_digest,
            &cstmt.app_init_ram_digest,
            &magnetar_fast::guest_wire::encode_continuation_statement(&unfin),
            &cont_proof_bytes,
        )
        .is_err());

        // [HIGH-1]: Reject non-canonical finalized statement with non-zero leaked MPCs
        let mut leaked_mpc = cstmt;
        leaked_mpc.final_mpc = 10;
        assert!(verify_continuation_root_zk_bytes(
            &leaf_rom_d,
            &leaf_ram_d,
            &rom_hdr_bytes,
            &ram_bytes,
            &cstmt.app_rom_digest,
            &cstmt.app_init_ram_digest,
            &magnetar_fast::guest_wire::encode_continuation_statement(&leaked_mpc),
            &cont_proof_bytes,
        )
        .is_err());

        // Reject wrong leaf_verifier_rom_digest
        let mut wrong_leaf = leaf_rom_d;
        wrong_leaf[0] ^= 1;
        assert!(verify_continuation_root_zk_bytes(
            &wrong_leaf,
            &leaf_ram_d,
            &rom_hdr_bytes,
            &ram_bytes,
            &cstmt.app_rom_digest,
            &cstmt.app_init_ram_digest,
            &cstmt_bytes,
            &cont_proof_bytes,
        )
        .is_err());

        // Optional fixture export for real Node.js WASM E2E verification (`js/test_node.mjs`)
        if let Ok(dir) = std::env::var("MAGNETAR_WASM_FIXTURE_DIR") {
            let p = std::path::Path::new(&dir);
            std::fs::create_dir_all(p).unwrap();
            std::fs::write(p.join("inline_expected_digest.bin"), digest).unwrap();
            std::fs::write(p.join("inline_rom.bin"), &rom_bytes).unwrap();
            std::fs::write(p.join("init_ram.bin"), &ram_bytes).unwrap();
            std::fs::write(p.join("inline_zk_proof.bin"), &proof_bytes).unwrap();
            std::fs::write(p.join("committed_rom_hdr.bin"), &rom_hdr_bytes).unwrap();
            std::fs::write(p.join("committed_rom_expected_digest.bin"), stmt_digest).unwrap();
            std::fs::write(p.join("committed_rom_zk_proof.bin"), &c_proof_bytes).unwrap();
            std::fs::write(p.join("app_rom_digest.bin"), stmt.app_rom_digest).unwrap();
            std::fs::write(p.join("app_init_ram_digest.bin"), stmt.app_init_ram_digest).unwrap();
            std::fs::write(p.join("rec_stmt.bin"), &stmt_bytes).unwrap();
            std::fs::write(p.join("rec_expected_folded.bin"), stmt.folded_io_digest).unwrap();
            std::fs::write(p.join("cont_leaf_rom_d.bin"), leaf_rom_d).unwrap();
            std::fs::write(p.join("cont_leaf_ram_d.bin"), leaf_ram_d).unwrap();
            std::fs::write(p.join("cont_stmt.bin"), &cstmt_bytes).unwrap();
            std::fs::write(p.join("cont_zk_proof.bin"), &cont_proof_bytes).unwrap();
            std::fs::write(p.join("cont_expected_io.bin"), cstmt.pub_io_digest).unwrap();
        }
    }
}
