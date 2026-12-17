# Cryptographic Specification, Threat Model & Audit Scope

This document defines MagnetarVM's security assumptions, adversarial hardening guarantees, and recommended scope for independent third-party cryptographic audits.

## 1. Security Parameters & Assumptions

- **Field**: Binary extension field `GF(2^128) = F_2[X] / (X^128 + X^7 + X^2 + X + 1)`.
- **Hash / Fiat-Shamir**: FIPS 180-4 `SHA-256` with domain-separated IVs (`SHA256_LEAF_IV`, `SHA256_NODE_IV`) and length-prefixed transcript absorption (`Transcript`).
- **Conjectured Security**: **120-bit** soundness under the Unique Decoding Radius (UDR) / Reed-Solomon proximity gap conjecture for Ligerito + MosaicPCS, with **120-bit statistical/computational Zero-Knowledge** in `ZkMode::Standard` (Libra linear-time masked sumchecks + salted/masked Ligerito RS rows + blinded `DeltaLink` / `MemCont`).
- **Post-Quantum Profile**: Native MagnetarVM proofs (`CommittedZkProof`, `SegmentedZkProof`, `StepIvcZk`) rely solely on `GF(2^128)` and `SHA-256` (zero elliptic curves, zero trusted setup).
- **Optional EVM Outer Wrapper**: When settling on Ethereum via [`contracts/src/MagnetarVerifier.sol`](../contracts/src/MagnetarVerifier.sol), the outer BN254 Groth16 wrapper introduces standard pairing-group assumptions for L1 gas compactness (~220k gas) while preserving the exact domain-separated statement hash `SHA-256("magnetar-evm-v1" || romDigest || initialRamDigest || publicOutputsDigest) & ((1 << 253) - 1)`.

## 2. Hardened Boundary & Soundness Defenses

| ID | Threat / Attack Surface | Defense Implemented |
| :--- | :--- | :--- |
| **F-1** | Unaligned / OOB RAM loads & stores or illegal shift amounts | Explicit misalignment traps (`MisalignedMemoryAccess`), bounds checks against `2^ram_addr_bits`, and strict shift-router soundness |
| **F-2** | ELF loader / Harvard violation (`PT_TLS`, `ET_DYN` relocations, writable `.text`, executable `.bss`, compressed RVC instructions) | Rejected statically at ELF load / ROM preprocess time (`ElfError`) |
| **F-3** | Witness leakage in single-shot or multi-segment ZK proofs | `CommittedZkProof` restricts `RegEndLink` to `x36..x39` (`SYS_COMMIT`) only; `SegmentedZkProof` replaces cleartext boundary registers with salted SHA-256 commitments (`commit_salted_boundary`) and blinds `MemCont` / `DeltaLink` openings |
| **F-4** | Cross-segment memory forging or omitted touched addresses | 2-pass `TAG_MEM_CONT` (`MemScrub` / `MemCont`) proves global read/write multiset equality across all segments in `O(1)` extra committed bits/cycle |
| **F-5** | Verifier / recursion guest divergence | Differential parity test suite (`tests/full_verify_parity.rs`, `tests/recursive_vm.rs`, `tests/recursion_e2e.rs`, `tests/zk_e2e.rs`) verifies bit-identical transcript & acceptance/rejection between host `magnetar-fast`, `magnetar-verifier-guest`, and `magnetar-verifier-wasm` |

## 3. Recommended Third-Party Audit Scope

1. **Polynomial Commitment & ZK Masking**: `crates/magnetar-fast/src/{ligerito.rs, mosaic.rs, zk_sumcheck.rs, rng.rs}`.
2. **Instruction, Memory & Precompile Constraints**: `crates/magnetar-fast/src/{rv64i.rs, virtual_spartan.rs, twist_shout.rs, bus.rs, muldiv.rs, router.rs, precompile/}`.
3. **Continuations & Self-Referential Recursion**: `crates/magnetar-fast/src/{continuation.rs, mem_cont.rs, tree_recursion.rs}` and `crates/magnetar-verifier-guest/src/{vm_verify.rs, zk.rs}`.
4. **On-Chain Settlement**: `contracts/src/MagnetarVerifier.sol` and `crates/magnetar-sdk/src/evm.rs`.

To report a security vulnerability, please follow [`SECURITY.md`](../SECURITY.md).
