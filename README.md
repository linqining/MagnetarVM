# MagnetarVM

High-speed, post-quantum RV64IM zkVM implementing **Magnetar** ([papers/magnetar-2026-2423.pdf](papers/magnetar-2026-2423.pdf)) over `GF(2^128)` and standard SHA-256, with cryptographic precompiles, $O(1)$-boundary continuations, self-referential tree recursion / IVC, and 120-bit zero-knowledge (`ZkMode::Standard`).

## Workspace Layout

- `crates/magnetar-fast`: Full Magnetar Construction 1–3 prover, statement-only verifier, continuations, recursion orchestrator, and 120-bit ZK layer:
  - **PCS & Primitives**: `field.rs` (NEON `vmull_p64` / x86_64 `PCLMULQDQ` `GF(2^128)` arithmetic, deferred-reduction `dot` & `product2_sum`, zero-allocation in-place `fold_lsb_in_place`), `merkle.rs` (hardware ARMv8 `vsha256*` Merkle tree ~8.5 GB/s + pruned paths), `ntt.rs` & `ligerito.rs` (cache-blocked additive NTT + Multilinear Ligerito PCS & ZK-Ligerito with `inv_rate = 4`, `Q = 182` queries, canonical config verification), `mosaic.rs` (MosaicPCS + Diamond–Posen Ring Switching, single `cm_G` commitment & opening).
  - **RV64IM CPU, Memory & Tooling**: `rv64i.rs` & `virtual_spartan.rs` (full 47-op RV64I + RV64M dispatch, 2-uop `JALR`, strict alignment & trap isolation, 56 B/cycle SoA executor, Dual SIMD R1CS, Construction 2 Virtual Spartan & PC continuity), `twist_shout.rs` & `router.rs` (linear-time Sparse-to-Dense `BinaryTwist`, batched `BinaryShout`, Frobenius One-Hot Collision Check, Shift/Store `BinaryRouter`s), `sparse_ram.rs` (4 KiB paged sparse RAM up to 28-bit / 2 GiB), `elf.rs` (zero-dependency RISC-V ELF64 loader), `profiler.rs` (cycle-accurate opcode/RAM/symbol profiler).
  - **GKR Bus & Coprocessors**: `bus.rs` (characteristic-2 `GF(2^128)` GKR grand-product accumulator bus), `muldiv.rs` (native 13-op RV64M coprocessor), `precompile/{mod,sha256,keccak,gf128}.rs` (bit-level R1CS coprocessors for `SYS_SHA256_COMPRESS`, `SYS_KECCAK_PERMUTE`, `SYS_GF128_MUL`, and batched `SYS_GF128_DOT16`).
  - **Continuations & Recursion**: `mem_cont.rs` ($O(1)$-boundary cross-segment offline memory checking via `TAG_MEM_CONT`), `continuation.rs` (parallel fixed-window `prove_segmented` / `verify_segmented` + `SaltedBoundaryCommitment`), `guest_wire.rs` (compact wire encoder for guest verifier hints), `tree_recursion.rs` (`CommittedProof`, `CommittedZkProof`, and self-referential `RecursiveProver::{wrap_leaf, wrap_leaf_zk, merge_two, step_ivc, prove_tree}`).
  - **120-bit Zero-Knowledge Layer**: `rng.rs` (`ZkMode`, SHA-256 CTR DRBG `ZkRng`), `zk_sumcheck.rs` (`ZkSmallVectorPcs`, Libra-style masked sumchecks, Beaver `BlindedProductProof`, shared `ZkProverCtx` / `ZkVerifierCtx`), end-to-end `prove_magnetar_zk*` / `verify_magnetar_zk*` in `magnetar.rs`, and `tests/zk_e2e.rs`.
  - **Benchmarks & Examples**: `workloads.rs`, `examples/bench_magnetar.rs`, `examples/bench_pcs.rs`, `examples/bench_recursion.rs`, `examples/profile_guest.rs`.
- `crates/magnetar-spec`: RV64I/M/A/C/F/D instruction codec, syscall ABI (`SYS_SHA256_COMPRESS`, `SYS_KECCAK_PERMUTE`, `SYS_GF128_MUL`, `SYS_GF128_DOT16`, `SYS_HINT`, `SYS_HINT_LEN`, `SYS_COMMIT`, `SYS_EXIT`), `ProgramImage`, and `MachineConfig`.
- `crates/magnetar-verifier-guest`: Zero-dependency `#![no_std]` recursive verifier crate (`verify_magnetar_guest`, `verify_magnetar_guest_committed_rom`, `execute_recursion_step`) plus feature-gated ZK verifier parity (`zk.rs`, enabled by default feature `zk`).
- `crates/magnetar-recursion-guest`: Bare-metal pure-RV64I (`riscv64i-unknown-none-elf`) self-referential recursive verifier binary (`build-elf.sh`, built with `default-features = false` to stay `<= 131,072` B `.text`).
- `papers/magnetar-2026-2423.pdf`: Reference Magnetar specification.

## Project Status & Progress

All core protocol, engineering, recursion, zero-knowledge, and benchmark phases (**Phases 0–9**) are implemented and verified across the workspace (debug + release tests passing with **0 failures, 0 compiler warnings**):

| Phase | Milestone | Status | Key Highlights |
|---|---|---:|---|
| **Core** | Magnetar Construction 1–3 + Soundness Audit | Done | Unified MosaicPCS + Ring Switching + Ligerito PCS (`Q = 182`, 120-bit UDR SHA-256); 4.41–4.47 GiB peak memory at $2^{22}$ cycles; canonical config, alignment & trap-isolation hardening (`F-1..F-5`). |
| **Phase 1** | ELF64 Loader & Cycle Profiler | Done | Zero-dependency RISC-V ELF64 loader (`elf.rs`) + cycle/opcode/RAM/symbol profiler (`profiler.rs`, `profile_guest`). |
| **Phase 2** | Large Sparse RAM (up to 2 GiB) | Done | 4 KiB paged `SparseInitialRam` / `PagedRam` + `SplitEqLookup` supporting `ram_addr_bits` in `4..=28`. |
| **Phase 3** | Char-2 GKR Bus & Native RV64M | Done | Log-depth `GF(2^128)` GKR grand-product bus (`bus.rs`) + 13-op RV64M coprocessor (`muldiv.rs`), zero overhead on pure RV64I traces. |
| **Phase 4** | Cryptographic Precompiles | Done | Bit-level R1CS coprocessors for `SYS_SHA256_COMPRESS`, `SYS_KECCAK_PERMUTE`, `SYS_GF128_MUL`, and batched `SYS_GF128_DOT16` via shared DMA stubs and split IN/OUT bus checks. |
| **Phase 5 & 6** | Continuations, $O(1)$ RAM Linkage & `SYS_HINT` | Done | Parallel fixed-window continuations (`continuation.rs`), $O(1)$-boundary cross-segment offline memory checking (`mem_cont.rs`), private witness stream (`SYS_HINT` / `SYS_HINT_LEN`), and 32-byte `SYS_COMMIT` public outputs. |
| **Phase 7** | Self-Referential Tree Recursion & IVC | Done | Full `#![no_std]` verifier (`magnetar-verifier-guest`), succinct `CommittedRom`, bare-metal pure-RV64I verifier ELF (`.text = 130,640 B <= 131,072 B`, `RVC=0 AMO=0 MULDIV=0 FP=0 MISC_MEM=0`), and end-to-end `wrap_leaf` / `merge_two` / `step_ivc` / `prove_tree`. |
| **Phase 8** | Full 120-bit Zero-Knowledge Layer (`ZkMode::Standard`) | Done | `ZkRng`, ZK-Ligerito (256-row blinding + masked folding), `ZkSmallVectorPcs`, Libra-style masked sumchecks & Beaver products (`zk_sumcheck.rs`), `MosaicZkSharedProof`, `MagnetarZkProof`, `SaltedBoundaryCommitment`, `CommittedZkProof` (binds only `x36..x39`), `wrap_leaf_zk`, feature-gated guest ZK parity (`zk.rs`), and E2E ZK/HVZK/tamper suite (`zk_e2e.rs`). |
| **Phase 9** | ZK Overhead & Recursion Benchmarks | Done | `bench_magnetar` (`none` / `zk` / `compare` modes) measuring `+5.8%–11.9%` ZK proving overhead at $2^{16}$ and `+18.8%` at $2^{20}$; `examples/bench_recursion.rs` measuring `7.63×` `SYS_GF128_DOT16` speedup, ELF hotspots, `wrap_leaf` vs `wrap_leaf_zk`, and self-referential `step_ivc`. |

## Roadmap

### Future Engineering Directions
- **Full Multi-Segment ZK Continuations**: End-to-end `prove_segmented_zk` / `verify_segmented_zk` combining `SaltedBoundaryCommitment`, ZK `mem_cont`, and `wrap_leaf_zk`.
- **Extended Guest ISA & SDK**: Guest crate templates, streamlined Rust `no_std`/`std` compilation workflows, and optional RV64C/A/F/D lowering or native constraints.
- **Hardware Prover Acceleration**: AVX-512 / GFNI x86_64 kernels and Metal / CUDA GPU acceleration for additive NTT, Merkle hashing, and sum-check hot loops.
- **Outer Settlement Wrapper**: Optional outer SNARK compression (e.g., BN254/Groth16) for compact on-chain EVM verification.

## Performance Comparison (End-to-End + Statement-Only Verification)

> **Hardware note:** Local benchmarks ran on **Apple M3 Pro** (6 P-cores @ 4.05 GHz + 6 E-cores, 150 GB/s DRAM); the Magnetar reference paper ([papers/magnetar-2026-2423.pdf](papers/magnetar-2026-2423.pdf)) reports results on **Apple M4 Max** (12 P-cores @ 4.5 GHz, 546 GB/s DRAM; ~2.2× compute, ~3.6× memory bandwidth). All proofs are verified end-to-end with the statement-only verifier (`Q = 182` queries, 120-bit UDR security, standard SHA-256).

### Cross-Scale Comparison (`erc20-mixed-block`)

| Scale | Implementation | Prove Time | Throughput (Mcyc/s) | Verify Time | Proof Size | Peak Memory (`ru_maxrss` / `phys_footprint`) |
|---|---|---:|---:|---:|---:|---:|
| $2^{16}$ | Legacy implementation | 30,000–440,000 ms | 0.0001–0.002 | — | 1,000–1,580 KiB | 1.22–2.08 GiB |
| $2^{16}$ | Paper (M4 Max 12P) | 35 ms *(~77 ms scaled to M3 Pro)* | 1.87 | 8.0 ms | 380 KiB | 0.20 GiB |
| $2^{16}$ | **`magnetar-fast` (M3 Pro 6T)** | **73.3 ms** *(other workloads 58.2–62.0 ms)* | **0.89** *(up to 1.13)* | **1.14 ms** | **274.6 KiB** | **0.09 GiB** |
| $2^{18}$ | Paper (M4 Max 12P) | 59 ms | 4.44 | 9.0 ms | 462 KiB | 0.40 GiB |
| $2^{18}$ | **`magnetar-fast` (M3 Pro 8T)** | **231.6 ms** | **1.13** | **1.32 ms** | **310.3 KiB** | **0.34 / 0.34 GiB** |
| $2^{20}$ | Legacy implementation | ~9,720,000 ms (2.7 h) | 0.0001 | — | — | 8.81 GiB |
| $2^{20}$ | Paper (M4 Max 12P) | 157 ms | 6.68 | 10.0 ms | 529 KiB | 1.60 GiB |
| $2^{20}$ | **`magnetar-fast` (M3 Pro 8T)** | **732.0 ms** *(13,280× faster)* | **1.43** | **1.49 ms** | **390.3 KiB** | **1.37 / 1.37 GiB** |
| $2^{22}$ | Paper (M4 Max 12P) | 547 ms | 7.2–8.7 | 11–13 ms | ~600 KiB | 6.0–6.8 GiB *(opt 4.0 GiB)* |
| $2^{22}$ | **`magnetar-fast` (M3 Pro 12T)** | **3,124.0 ms** | **1.34** | **1.71 ms** | **502.0 KiB** | **4.46 / 4.46 GiB** |

### $2^{22}$ Cycles (4,194,304 cycles) — All 5 Workloads (Apple M3 Pro)

| Workload ($2^{22}$ cycles) | Prove (M3 Pro) | Throughput | Verify (Statement-Only) | Proof Size | Peak RSS / `phys_footprint` | Stage Breakdown (ms) |
|---|---:|---:|---:|---:|---:|---|
| `sha256-mix` | **2,814.3 ms** | **1.49 Mcyc/s** | **1.62 ms** | **503.3 KiB** | **4.42 / 4.42 GiB** | `pack=54 commit=668 vs=914 reg=357 ram=175 routers=65 shout=135 open=446` |
| `stream-copy` | **3,067.3 ms** | **1.37 Mcyc/s** | **2.08 ms** | **501.3 KiB** | **4.47 / 4.47 GiB** | `pack=50 commit=644 vs=871 reg=380 ram=340 routers=82 shout=154 open=546` |
| `hot-cell-inc` | **3,100.3 ms** | **1.35 Mcyc/s** | **1.49 ms** | **501.9 KiB** | **4.41 / 4.41 GiB** | `pack=53 commit=762 vs=905 reg=368 ram=228 routers=92 shout=135 open=557` |
| `erc20-mixed-block` | **3,124.0 ms** | **1.34 Mcyc/s** | **1.71 ms** | **502.0 KiB** | **4.46 / 4.46 GiB** | `pack=50 commit=706 vs=834 reg=365 ram=215 routers=100 shout=149 open=705` |
| `fibonacci` | **3,137.3 ms** | **1.34 Mcyc/s** | **1.59 ms** | **502.5 KiB** | **4.41 / 4.41 GiB** | `pack=51 commit=644 vs=878 reg=358 ram=197 routers=65 shout=174 open=770` |

> *Note:* Subsequent canonical Ligerito configuration and verifier bounds hardening (`88c39c1`) adds ~5–10 KiB to proof size (`~279–512 KiB`) with negligible impact on runtime or memory.

### Zero-Knowledge Overhead (`ZkMode::None` vs `ZkMode::Standard`, Apple M3 Pro)

| Scale | Workload | None Prove | ZK Prove | Prove Overhead | None Verify | ZK Verify | None Size | ZK Size | Peak RSS (None / ZK) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| $2^{16}$ (6T) | `erc20-mixed-block` | 89.9 ms | **98.1 ms** | **+9.1%** | 1.15 ms | 3.32 ms | 283.0 KiB | 476.1 KiB | 97.8 / 104.2 MiB |
| $2^{16}$ (6T) | `fibonacci` | 73.2 ms | **77.4 ms** | **+5.8%** | 1.01 ms | 2.98 ms | 282.8 KiB | 477.5 KiB | 105.3 / 105.7 MiB |
| $2^{16}$ (6T) | `stream-copy` | 84.8 ms | **90.9 ms** | **+7.1%** | 1.87 ms | 3.98 ms | 283.0 KiB | 480.0 KiB | 109.1 / 109.6 MiB |
| $2^{16}$ (6T) | `sha256-mix` | 84.1 ms | **94.2 ms** | **+11.9%** | 1.15 ms | 3.16 ms | 282.9 KiB | 480.6 KiB | 111.3 / 111.4 MiB |
| $2^{20}$ (8T) | `erc20-mixed-block` | 955.4 ms | **1,135.2 ms** | **+18.8%** | 1.56 ms | 3.70 ms | 399.0 KiB | 603.7 KiB | 1.36 / 1.42 GiB |

### Precompile Acceleration & Self-Referential Recursion (`bench_recursion`, Apple M3 Pro)

- **`SYS_GF128_DOT16` vs Scalar `SYS_GF128_MUL`** (128 × 16-elem `GF(2^128)` dot products = 2,048 muls):
  - Scalar `SYS_GF128_MUL`: `68,228` cyc ($2^{17}$), `2,048` calls, prove `510.4 ms`, proof `335.1 KiB`
  - Batched `SYS_GF128_DOT16`: **`10,500` cyc** ($2^{14}$), `128` calls, prove **`66.9 ms`**, proof **`246.8 KiB`** (**`6.50×`** fewer cycles, **`7.63×`** faster proving)
- **Bare-Metal Pure-RV64I Verifier ELF (`magnetar-recursion-guest`, `.text = 130,640 B`)**:

| Operation | Guest Cycles (Padded) | Precompile Syscalls (`sha256` / `gf128` / `dot16`) | Prove | Verify | Proof Size | Peak RSS |
|---|---:|---|---:|---:|---:|---:|
| Base Leaf (`CommittedProof`) | $2^{8}$ | — | 4.7 ms | 0.70 ms | 34.9 KiB | — |
| `wrap_leaf` (depth 1, Non-ZK) | 4,347,344 ($2^{23}$, 51.8%) | `2,387` / `43,503` / `1,565` | 27.21 s | 25.48 ms | 847.7 KiB | 4.66 GiB |
| `wrap_leaf_zk` (depth 1, **120-bit ZK**) | 4,347,344 ($2^{23}$, 51.8%) | `2,387` / `43,503` / `1,565` | **20.63 s** | **30.70 ms** | **1,297.5 KiB** | 7.13 GiB |
| `step_ivc` (depth 2, self-referential) | 31,725,250 ($2^{25}$, 94.5%) | `30,056` / `268,121` / `13,737` | 153.76 s | 29.96 ms | 953.7 KiB | 7.13 GiB |
| `merge_two` (guest exec profile) | 54,191,553 ($2^{26}$, 80.8%) | `55,016` / `449,236` / `24,344` | — | — | — | — |

## Build, Test & Benchmark

```bash
# Build the bare-metal pure-RV64I recursive verifier ELF (required before recursion_e2e)
bash crates/magnetar-recursion-guest/build-elf.sh

# Run full workspace tests (unit + recursion_e2e + zk_e2e + guest parity + tamper tests)
RUSTFLAGS="-C target-cpu=native" cargo test --workspace --release --offline -- --test-threads=1

# Run only the Phase 8 ZK / HVZK / tamper integration test suite
RUSTFLAGS="-C target-cpu=native" cargo test -p magnetar-fast --test zk_e2e --release --offline

# Profile guest workloads and cycle/padding utilization
RUSTFLAGS="-C target-cpu=native" cargo run --release -p magnetar-fast --example profile_guest --offline -- --target 65536

# Benchmark all 5 workloads at 2^16 cycles (Non-ZK vs 120-bit ZK side-by-side)
RAYON_NUM_THREADS=6 RUSTFLAGS="-C target-cpu=native" cargo run --release -p magnetar-fast --example bench_magnetar --offline -- 16 all compare

# Benchmark SYS_GF128_DOT16 speedup, verifier ELF profile, wrap_leaf_zk, and self-referential IVC
RUSTFLAGS="-C target-cpu=native" cargo run --release -p magnetar-fast --example bench_recursion --offline -- --mode all --ivc-leaves 2

# Benchmark 2^22 cycles with memory footprint measurement
/usr/bin/time -l env RUSTFLAGS="-C target-cpu=native" cargo run --release -p magnetar-fast --example bench_magnetar --offline -- 22 erc20
```
