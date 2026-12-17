# Changelog

All notable changes to MagnetarVM are documented in this file.

## [Unreleased]

### Added
- **Open-Source Governance & CI/CD**: Dual `LICENSE-MIT` / `LICENSE-APACHE`, `SECURITY.md`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `CHANGELOG.md`, and `.github/workflows/{ci,bench}.yml`.
- **Developer Experience (SDK / Runtime / CLI)**: `magnetar-guest` bare-metal `#![no_std]` runtime (`entrypoint!`, `io::read`, `io::commit`, bump/segregated allocator, precompile wrappers), `magnetar-sdk` host API (`ProverClient`, `StdinBuilder`, `PublicOutputs`), `cargo-magnetar` CLI, starter template, and structured `docs/` hub.
- **Full 120-bit ZK Recursion & IVC**: `magnetar-recursion-zk-guest` bare-metal ELF (`<= 128 KiB` `.text`), canonical ZK wire encoders (`encode_magnetar_zk_proof`, `encode_committed_zk_proof`, `encode_{wrap_leaf,merge_two,step_ivc}_zk_hint`), and `RecursiveProver::{wrap_leaf_zk_committed, merge_two_zk, step_ivc_zk, prove_tree_zk}`.
- **Full 120-bit ZK Multi-Segment Continuations**: `prove_segmented_zk` / `verify_segmented_zk` with salted boundary commitments and ZK cross-segment memory checking.
- **Cross-Platform Portability**: x86_64 `PCLMULQDQ` + `SHA-NI` SIMD acceleration with safe scalar fallback, cross-OS RSS tracking, and RISC-V `unimp` (`0xc000_1073`) trap decoding.

### Fixed
- Unified `GuestCommittedZkProof::public_io_digest()` with `CommittedZkProof::public_io_digest()` (`SYS_COMMIT` raw 32-byte digest).
- Hardened ELF64 loader validation, guest ABI `SYS_HINT`/`SYS_COMMIT` edge cases, and precompile detection.

## [0.1.0] - 2026-12-16

### Added
- **Core Magnetar Engine (Phases 0–9)**:
  - Binary-field `GF(2^128)` + SHA-256 MosaicPCS, Diamond–Posen Ring Switching, and Multilinear Ligerito PCS (`Q = 182`, 120-bit UDR security).
  - Full RV64IM zkVM (Virtual Spartan, Sparse-to-Dense `BinaryTwist`, batched `BinaryShout`, Shift/Store `BinaryRouter`, 28-bit paged sparse RAM up to 2 GiB).
  - Characteristic-2 GKR bus with native RV64M and bit-level R1CS precompiles (`SYS_SHA256_COMPRESS`, `SYS_KECCAK_PERMUTE`, `SYS_GF128_MUL`, `SYS_GF128_DOT16`).
  - $O(1)$-boundary continuations, `SYS_HINT`/`SYS_COMMIT`, `#![no_std]` guest verifier (`magnetar-verifier-guest`), and self-referential RV64I recursion (`magnetar-recursion-guest`).
  - Full 120-bit Zero-Knowledge layer (`ZkMode::Standard`, ZK-Ligerito, `ZkSmallVectorPcs`, Libra masked sum-checks, Beaver products).
  - Cross-system STARK & zkVM benchmark suite comparing MagnetarVM vs Stwo v2.3.0, SP1 v5.2.4, and RISC Zero v3.2.0 (`benchmarks/stark_comparison/REPORT.md`).
