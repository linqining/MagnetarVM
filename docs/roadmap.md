# Roadmap & Milestones

MagnetarVM follows a disciplined engineering roadmap moving from verified protocol foundations (`Phases 0–9`) and developer tooling (`v0.1`) to production-scale hardware acceleration and on-chain outer-SNARK proving.

---

## Shipped (`v0.1` · Mainline Complete)

### Core Protocol & Soundness (`Phases 0–9`)
- **Phases 0–2 (`Core`)**: MosaicPCS + Diamond–Posen Ring Switching + Multilinear Ligerito PCS (`inv_rate = 4`, `Q = 182`, 120-bit UDR), Harvard `RV64I` execution, `F-1..F-5` soundness hardening, ELF64 loader, cycle profiler, and 4 KiB paged sparse RAM up to **2 GiB** (`28` address bits).
- **Phases 3–4 (Bus & Precompiles)**: Characteristic-2 `GF(2^128)` GKR grand-product bus, native 13-op `RV64M` coprocessor, and bit-level R1CS coprocessors for `SYS_SHA256_COMPRESS`, `SYS_KECCAK_PERMUTE`, `SYS_GF128_MUL`, and batched `SYS_GF128_DOT16`.
- **Phases 5–7 (Continuations & Self-Referential Recursion)**: Fixed-window parallel continuations with $O(1)$-bit `TAG_MEM_CONT` RAM linkage, `SYS_HINT`/`SYS_COMMIT` private/public I/O, bare-metal pure-RV64I recursive verifier ELF (`.text = 130,640 B`), and full `WrapLeaf` / `MergeTwo` / `StepIvc`.
- **Phases 8–9 (120-bit Zero-Knowledge & Benchmarks)**: `ZkMode::Standard` across single-shot, segmented, and recursive proofs (`+5.8%–11.9%` overhead at $2^{16}$ cycles) plus reproducible Stage A (vs Stwo) and Stage B (vs SP1 v5 & RISC Zero v3) comparisons.

### Developer Ecosystem, WASM & EVM Bridge
- **`magnetar-guest` & `magnetar-sdk`**: Zero-dep `#![no_std]` guest SDK (`entrypoint!`, O(1) allocator, precompiles) and ergonomic host `ProverClient` / `ProveBuilder` / `StdinBuilder`.
- **`cargo-magnetar` CLI & `templates/starter/`**: `new`, `build`, `prove`, `verify`, `profile` workflows plus checked-in showcase apps (`examples/apps/zk-credential`, `examples/apps/rollup-batch`).
- **275 KiB Browser WASM Verifier (`magnetar-verifier-wasm`)**: Verified end-to-end in browsers and Node.js.
- **On-Chain EVM Settlement (`contracts/MagnetarVerifier.sol` & `magnetar_sdk::evm`)**: EIP-196/197 BN254 Groth16 contract and domain-separated `to_bn254_public_input()` bridge.
- **Open-Source Governance & CI/CD**: Dual MIT/Apache-2.0 licenses, `ci.yml`, `bench.yml`, `release.yml`, and reproducible `Dockerfile`.

---

## Near-Term Engineering Roadmap (`Q1–Q2`)

| Initiative | Description | Commercial / Developer Impact |
| :--- | :--- | :--- |
| **Outer Groth16 Wrapper Prover** | Rust outer circuit compressing `WrapLeafZk` / `StepIvcZk` into a 256-byte BN254 proof directly consumable by `MagnetarVerifier.sol` | End-to-end trustless Ethereum L1/L2 settlement (~220k gas) |
| **Patched Rust Crypto Crates** | Drop-in patched forks/shims for `sha2`, `tiny-keccak`, and `hmac` | Existing Rust libraries automatically accelerate via Magnetar precompiles with zero code rewrites |
| **Cloud Linux x86_64 AVX-512 / GFNI Benchmarks** | Native AVX-512VPCLMULQDQ + GFNI kernels + multi-core AWS/bare-metal Stage A/B datasets | Parity between datacenter x86_64 Linux provers and Apple Silicon |
| **Extended ISA (`RV64C` / `F` / `A`)** | Compressed `RVC` pre-decoder and optional floating-point / atomic extensions | Smaller guest `.text` footprints and broader third-party Rust crate compatibility |

---

## Long-Term Horizon (`Q3–Q4`)

| Initiative | Description | Target Outcome |
| :--- | :--- | :--- |
| **GPU Backend (Metal & CUDA)** | Offload additive NTT, Merkle tree hashing, and sum-check hot loops to Apple Metal & NVIDIA CUDA | High-throughput batch proving for $2^{24}$–$2^{28}$ cycle rollups |
| **Distributed Prover Coordinator** | Multi-node scheduling over parallel continuation windows + `MergeTwoZk` tree aggregation | Sub-second wall-clock latency for 100M+ cycle programs |
| **Independent Security Audit** | External cryptographic review covering `docs/security-and-audit.md` | Production assurance for institutional & mainnet deployments |
