# MagnetarVM

High-speed, post-quantum **RV64IMAC** zkVM implementing **Magnetar** ([papers/magnetar-2026-2423.pdf](papers/magnetar-2026-2423.pdf)) over $\mathbb{F}_{2^{128}}$ and standard SHA-256, with 11 dedicated Dual-R1CS cryptographic/algebraic precompiles, $O(1)$-boundary continuations, self-referential tree recursion / IVC, optional CUDA GPU acceleration, **120-bit zero-knowledge** (`ZkMode::Standard`), and a **5-layer zero-`sorry` Lean 4 formal cryptographic proof suite** ([`formal/`](formal/)).

> 中文版请见 [README.zh-CN.md](README.zh-CN.md) · Security Policy: [SECURITY.md](SECURITY.md) · Documentation: [docs/README.md](docs/README.md)

## Workspace Layout

- `formal/`: **7,000+ line pure Lean 4 (`v4.32.0`) formal cryptographic verification suite** (`0` external dependencies, `0 sorry`, `0` custom axioms, `0 native_decide`), mechanically audited via `#print axioms` ([`AxiomCheck.lean`](formal/MagnetarFormal/AxiomCheck.lean)) and differentially cross-checked against live Rust kernels via [`lean_formal_parity.rs`](crates/magnetar-fast/tests/lean_formal_parity.rs).
- `crates/magnetar-fast`: Full Magnetar Construction 1–3 prover, statement-only verifier, continuations, tree-recursion orchestrator, optional CUDA GPU backend, and 120-bit ZK layer:
  - **PCS & Primitives**: `field.rs` (ARMv8 NEON `vmull_p64` / x86_64 `PCLMULQDQ` $\mathbb{F}_{2^{128}}$ arithmetic, deferred-reduction `dot` & `product2_sum`, in-place `fold_lsb_in_place`), `merkle.rs` (hardware ARMv8 `vsha256*` Merkle tree ~8.5 GB/s, 4-way hardware SHA-256 PoW grinding, pruned batched paths), `ntt.rs` & `ligerito.rs` (cache-blocked additive NTT + DP-optimal Multilinear Ligerito & ZK-Ligerito with rate `1/8`, `Q = 145` queries + `22-bit` Fiat–Shamir PoW grinding for `> 128-bit` Grover post-quantum query soundness and `≤ 300 KiB` M2 proofs, streaming codeword commitment above 512 MiB), `mosaic.rs` (MosaicPCS + Diamond–Posen Ring Switching, single `cm_G` commitment & opening).
  - **CUDA GPU Prover Backend (`--features cuda`)**: `gpu.rs` & `cuda/magnetar_kernels.cu` (zero-dependency dynamic `libcuda` / `nvcuda` driver loader, Four-Step `256×8` SoA-LUT shared-memory Additive NTT, fused register-resident Davies–Meyer SHA-256 leaf hashing, GPU 22-bit SHA-256 midstate PoW grinding, VRAM-resident `GpuCommit` recycling pool, and zero-spill 5-array Dual-R1CS & ZK-masked Gruen sumchecks).
  - **RV64IMAC CPU, Memory & Tooling**: `rv64i.rs` & `virtual_spartan.rs` (full RV64I + RV64M + 22-op RV64A atomics + RV64C compressed instruction lowering, strict alignment & `trap_mpc` isolation, circuit-constrained `REG_HINT_REM` hint-length tracking, hardened `PreprocessedRom::validate()`, Dual SIMD R1CS, Construction 2 Virtual Spartan & PC continuity), `twist_shout.rs` & `router.rs` (linear-time Sparse-to-Dense `BinaryTwist`, batched `BinaryShout`, characteristic-2 Frobenius cubic one-hot check, Shift/Store `BinaryRouter`s), `sparse_ram.rs` (4 KiB paged sparse RAM up to 28-bit / 2 GiB), `elf.rs` (hardened zero-dependency RISC-V ELF64 loader), `profiler.rs` (cycle-accurate opcode/RAM/symbol profiler).
  - **GKR Bus & 11 Coprocessors**: `bus.rs` (characteristic-2 $\mathbb{F}_{2^{128}}$ GKR grand-product accumulator bus with non-zero root enforcement), `muldiv.rs` (native 13-op RV64M coprocessor), and `precompile/` Dual-R1CS coprocessors for `SYS_SHA256_COMPRESS`, `SYS_KECCAK_PERMUTE`, `SYS_BLAKE3_COMPRESS`, `SYS_UINT256_MODMUL` (Carry-Save + $8\times 16$ Kronecker 256-bit modular multiplication), `SYS_GF128_MUL`, `SYS_GF128_DOT16`, `SYS_GF128_MUL16`, `SYS_MUL32_8`, `SYS_NTT_BFLY8`, `SYS_M31_MUL8`, and `SYS_GFB254_MUL` (zero-$s_1$ $\mathbb{F}_{2^{254}}$ binary tower multiply).
  - **Continuations & Tree Recursion**: `mem_cont.rs` ($O(1)$-boundary cross-segment offline memory checking via `TAG_MEM_CONT` with ZK `m_init_eval` blinding), `continuation.rs` (parallel fixed-window `prove_segmented` / `prove_segmented_zk` with mandatory all-segment `DeltaLinkProof` and telescoping ZK salt-ring boundary privacy), `guest_wire.rs`, and `tree_recursion.rs` (`CommittedProof`, `CommittedZkProof`, `RecursiveProver`, and `ContinuationRecursiveProver` with application VK binding).
  - **120-bit Zero-Knowledge Layer**: `rng.rs` (`ZkMode`, redacted SHA-256 CTR DRBG `ZkRng`), `zk_sumcheck.rs` (single-Merkle-tree `ZkSmallVectorPcs`, Libra-style `Char2MaskPoly` sumcheck masking, Beaver `BlindedProductProof` & zero-wire-overhead `prove_nonzero`, shared `ZkProverCtx` / `ZkVerifierCtx`), and `tests/zk_e2e.rs`.
- `crates/magnetar-guest`: `#![no_std]` guest runtime, syscall wrappers, `io::commit_digest` / `HintTape` readers, LLL-decomposed GLV `secp256k1` & `P-256` ECDSA with verified affine slope hints (`ec.rs`), and sparse/lazy-`Fr` `BN254` Poseidon & Poseidon2 (`poseidon.rs`).
- `crates/magnetar-verifier-guest` & `crates/magnetar-recursion-guest`: Zero-dependency `#![no_std]` verifier (`Non-ZK` + `120-bit ZK` + continuation lift/join) compiled into 6 bare-metal `riscv64i-unknown-none-elf` recursion guest ELFs (`build-elf.sh`).
- `crates/magnetar-sdk`, `crates/cargo-magnetar`, `crates/magnetar-verifier-wasm`, & `contracts/`: High-level Rust Prover/Verifier SDK + distributed continuation coordinator, `cargo magnetar` CLI, WebAssembly verifier (`magnetar-verifier-wasm`), and BN254 Groth16 EVM settlement verifier ([`MagnetarVerifier.sol`](contracts/src/MagnetarVerifier.sol)).
- `benchmarks/ethproofs_csp` & `benchmarks/stark_comparison`: Reproducible **Ethproofs Client-Side Proving (CSP)** suite ([`benchmarks/ethproofs_csp/REPORT.md`](benchmarks/ethproofs_csp/REPORT.md)) and cross-system STARK/zkVM suite vs **Stwo v2.3.0**, **SP1 v5.2.4**, and **RISC Zero v3.2.0** ([`benchmarks/stark_comparison/REPORT.md`](benchmarks/stark_comparison/REPORT.md)).

## Project Status & Milestones

All protocol, ISA, coprocessor, zero-knowledge, recursion, GPU, client-side benchmark, and formal-verification milestones are complete and passing across the workspace (`163+` unit, guest-parity, recursion E2E, and Lean 4 differential parity tests with **0 failures**):

| Milestone | Scope | Status | Key Highlights |
|---|---|---:|---|
| **Core & PCS** | Construction 1–3 + Grover PQ `128-bit` M2 PCS | Done | MosaicPCS + Ring Switching + DP-optimal Ligerito (`inv_rate = 8`, `Q = 145`, `pow_bits = 22`: `142.4-bit` classical / `131.4-bit` Grover PQ per level); 512 MiB streaming threshold cutting $2^{22}$ peak RAM from `4.46 GiB` to **`2.43 GiB`**. |
| **RV64IMAC & ELF** | Full ISA, 2 GiB Sparse RAM & Profiler | Done | RV64I + RV64M + 22 RV64A atomics + RV64C compressed decoding, 28-bit (2 GiB) paged `SparseInitialRam`, hardened ELF64 loader & `PreprocessedRom::validate()`. |
| **11 Precompiles** | GKR Bus & Bit- Sliced Dual-R1CS Coprocessors | Done | Flat CSR + 64-way bitsliced witness/R1CS provers for `SHA-256`, `Keccak`, `BLAKE3`, Carry-Save/Kronecker `UINT256` (`2×` smaller witness & $s_1$), `GF(2^128)` (`mul`/`dot16`/`mul16`), `MUL32×8`, `NTT_BFLY8`, `M31×8`, and zero-$s_1$ `GF(2^254)`. |
| **Continuations & IVC** | $O(1)$ RAM Linkage & 6-ELF Tree Recursion | Done | Parallel `prove_segmented` / `prove_segmented_zk`, `TAG_MEM_CONT` + `MemScrub`, `CommittedRom`, 6 bare-metal pure-RV64I lift/join/IVC verifier ELFs, SDK/WASM/Solidity verifiers. |
| **120-bit ZK Layer** | Unified `ZkSmallVectorPcs` & Zero-Leakage Recursion | Done | Single-Merkle-tree `ZkSmallVectorPcs` (`-20 KiB`), shared-context masked sumchecks & Beaver triples, blinded `MemCont`, telescoping ZK continuation salt-ring, and zero speed penalty at $2^{20}$–$2^{22}$ cycles. |
| **CUDA GPU Backend** | Four-Step SoA-LUT NTT, GPU PoW & ZK Sumchecks | Done | `70.6 ms` $2^{22}$ Ligerito GPU commit, `5.0×–8.6×` faster GPU PoW + Ligerito open (`31.3 ms` at $2^{22}$), and zero-spill 5-array Dual-R1CS + ZK-masked Gruen sumchecks. |
| **Lean 4 Proofs & Audit** | 5-Layer Formal Proofs + 12 Security Fixes | Done | `7,059`-line pure Lean 4 proof suite (`0 sorry`, `0` custom axioms) + resolution of all 12 audit findings (`CRITICAL-1`, `HIGH-1..4`, `MEDIUM-1..5`, `LOW-1..2`) across host, guest ELFs, WASM, SDK, and Solidity. |

---

## Formal Cryptographic Verification in Lean 4 (`formal/`)

MagnetarVM includes a self-contained, 5-layer machine-checked cryptographic specification and soundness/HVZK proof suite in pure **Lean 4 (`v4.32.0`)** under [`formal/`](formal/), built with **zero external dependencies** (no Mathlib required), **zero `sorry`**, **zero custom `axiom`s**, and **zero `native_decide`** (`Lean.ofReduceBool`). Every flagship theorem is mechanically audited during `lake build` in [`AxiomCheck.lean`](formal/MagnetarFormal/AxiomCheck.lean) to depend solely on Lean's kernel axioms (`[propext, Classical.choice, Quot.sound]`), and [`lean_formal_parity.rs`](crates/magnetar-fast/tests/lean_formal_parity.rs) executes the compiled Lean binary `magnetar_check` to cross-check live Rust field tables, NTT twiddles, coprocessor specs, and security regressions bit-for-bit.

| Layer | Lean 4 Modules | Verified Rust Modules | Key Machine-Checked Theorems |
|---|---|---|---|
| **Layer 1: Algebra, NTT & Ring-Switching** | [`Field.lean`](formal/MagnetarFormal/Field.lean), [`FieldIrred.lean`](formal/MagnetarFormal/FieldIrred.lean), [`Ntt.lean`](formal/MagnetarFormal/Ntt.lean), [`RingSwitch.lean`](formal/MagnetarFormal/RingSwitch.lean) | `field.rs`, `ntt.rs`, `mosaic.rs` | Constructive polynomial Bézout & Rabin irreducibility `polyP_isIrred` ($X^{128}+X^7+X^2+X+1$ irreducible over $\mathbb{F}_2$), `gfMul_gfInv`, `gfMul_eq_zero_iff`, hardware kernel equivalence `mulKaratsubaNeon_eq_gfMul` / `mulFixedNeon_eq_gfMul` / `reduceNeon_eq`, additive NTT invertibility `nttButterfly_left_inv`, and Diamond–Posen `ringSwitch_hypercube_sum_identity`. |
| **Layer 2: Coprocessor Dual-R1CS & MulDiv** | [`Coprocessor.lean`](formal/MagnetarFormal/Coprocessor.lean) | `precompile/*.rs`, `muldiv.rs` | Bit-sliced `s1Row_iff_gf128_r1cs`, constant-1 wire split `col_const_one_split_sound`, $8\times 16$ Kronecker non-wraparound `kronecker8x16_s2_sound` ($\deg \le 127 < 128$), `uint256_modmul_active_row_unique`, `gfb254_canonical_127bit_out`, `sha256_csa32_mod_exact`, `keccak_chi_iota_sound`, `m31_canonical_lt_prime`, and RV64M `muldiv_b_is_zero_unique` / `muldiv_div_by_zero_scratch_independent`. |
| **Layer 3: Transcript, Ligerito PQ & 120-bit HVZK** | [`PcsZk.lean`](formal/MagnetarFormal/PcsZk.lean) | `transcript.rs`, `merkle.rs`, `ligerito.rs`, `zk_sumcheck.rs` | Prefix-free `encodeTranscript_injective`, `merklePath_binding`, omitted-$c_1$ `roundPoly_eval0_xor_eval1_eq_claim`, constructive degree-3 root bound `deg3_at_most_three_roots`, `ligerito_classical_142bit_soundness`, `ligerito_grover_pq_128bit_soundness` ($>131 \ge 128$ bits PQ), `char2MaskPoly_total_sum`, Beaver `blindedProduct_soundness_at_most_one_challenge` ($\le \frac{1}{2^{128}-1}$), perfect HVZK bijection `blindedProduct_hvzk_bijection`, and `zkSmallDims_sound`. |
| **Layer 4: Shout, Twist, CPU R1CS & GKR Bus** | [`CpuMemBus.lean`](formal/MagnetarFormal/CpuMemBus.lean) | `twist_shout.rs`, `rv64i.rs`, `router.rs`, `bus.rs` | Characteristic-2 Frobenius cubic one-hotness **`binaryShout_cubic_one_hot_iff`** (ruling out all $\|S\| \ge 2$ cancellation sets), `binaryTwist_unroll_and_raw`, `x0_zero_invariant_under_valid_rom`, `binaryRouter_shift64_sound`, and GKR non-zero root soundness `gkrTreeProd_nonzero_forces_all_leaves_nonzero`. |
| **Layer 5: ZK Output Filter & Continuations** | [`Continuation.lean`](formal/MagnetarFormal/Continuation.lean) | `continuation.rs`, `mem_cont.rs`, `tree_recursion.rs` | Single-segment ZK output subcube isolation & binding `committedZk_deltaLink_privacy_and_binding` (`x36..x39` bound with zero weight on all 60 private registers), cross-segment offline RAM causal chain **`memCont_causal_chain_exact`**, and end-to-end multi-segment soundness **`segmented_fixed_end_to_end_soundness`**. |

---

## Performance Benchmarks

> **Security & Hardware Note:** Unless otherwise noted, all current benchmarks below run at **rate `1/8` (`LIGERITO_LOG_INV_RATE = 3`), `Q = 145` queries + `22-bit` Fiat–Shamir PoW grinding** (`142.36-bit` classical / `131.36-bit` Grover post-quantum query soundness per level, `128.78-bit` union-bounded across 6 levels; conservative `~104–110-bit` BCIKS20 UDR over $\mathbb{F}_{2^{128}}$) and **120-bit Zero-Knowledge** (`ZkMode::Standard`, `LIGERITO_ZK_BLIND_ROWS = 256`) on **Apple M3 Pro** (6 P-cores @ 4.05 GHz + 6 E-cores, 36 GiB RAM, 150 GB/s DRAM, native `arm64`). Reference paper figures ([papers/magnetar-2026-2423.pdf](papers/magnetar-2026-2423.pdf)) were measured on **Apple M4 Max** (12 P-cores @ 4.5 GHz, 546 GB/s DRAM, Non-ZK).

### 1. Ethproofs Client-Side Proving (CSP) Benchmarks (`120-bit ZK` + Grover PQ `128-bit`, 8 Threads)

Measured with [`bench_ethproofs_csp.rs`](crates/magnetar-fast/examples/bench_ethproofs_csp.rs) (`--mode zk --threads 8`, matching the 8-core count of Ethproofs' `mac2.metal` Apple M1 reference host) using `prove_single_segment_with_hints_zk` / `verify_single_segment_zk` (`CommittedZkProof`). Full competitor breakdown lives in [`benchmarks/ethproofs_csp/REPORT.md`](benchmarks/ethproofs_csp/REPORT.md):

| Target | Feature / Input | ZK Prove (8T) | ZK Verify | ZK Proof Size | Guest Cycles (Padded) | Precompile Calls | Guest ELF |
|---|---|---:|---:|---:|---:|---:|---:|
| **`sha256`** | `128 / 256 / 512 B` | **49.8 / 56.3 / 65.2 ms** | **3.7–4.2 ms** | **274.0 / 274.0 / 297.8 KiB** *(≤ 300 KiB M2)* | `1,165–3,005` ($2^{11}$–$2^{12}$) | `3 / 5 / 9` | 16.6 KiB |
| **`sha256`** | `1024 / 2048 B` | **92.1 / 81.8 ms** | **4.0–4.2 ms** | **326.0 / 348.6 KiB** | `5,450–10,335` ($2^{13}$–$2^{14}$) | `17 / 33` | 16.6 KiB |
| **`keccak`** | `128 / 256 / 512 B` | **36.7 / 44.2 / 82.6 ms** | **4.4–4.5 ms** | **277.4 / 301.4 / 327.7 KiB** | `1,598–4,924` ($2^{11}$–$2^{13}$) | `1 / 2 / 4` | 16.4 KiB |
| **`keccak`** | `1024 / 2048 B` | **127.8 / 81.8 ms** | **4.6–4.7 ms** | **332.3 / 350.9 KiB** | `9,349–18,223` ($2^{14}$–$2^{15}$) | `8 / 16` | 16.4 KiB |
| **`blake3`** | `128 / 256 / 512 B` | **37.5 / 65.8 / 40.8 ms** | **2.9 ms** | **274.4 / 272.0 / 294.2 KiB** *(≤ 300 KiB M2)* | `2,704–5,798` ($2^{12}$–$2^{13}$) | `2 / 4 / 8` | 19.8 KiB |
| **`blake3`** | `1024 / 2048 B` | **72.5 / 78.1 ms** | **3.1 ms** | **318.1 / 339.1 KiB** | `9,916–18,568` ($2^{14}$–$2^{15}$) | `16 / 33` | 19.8 KiB |
| **`ecdsa`** | `secp256k1` (`32 B`, hinted) | **566.5 ms** | **19.8 ms** | **492.5 KiB** | `181,302` ($2^{18}$) | `509` (`uint256`) | 63.3 KiB |
| **`ecdsa`** | `secp256r1 / P-256` (`32 B`, hinted) | **585.7 ms** | **20.2 ms** | **493.4 KiB** | `222,246` ($2^{18}$) | `811` (`uint256`) | 51.3 KiB |
| **`poseidon`** | `BN254 Fr` (`2 / 4 / 8 / 12 / 16` elems) | **384.8 / 625.5 / 1,186.3 / 1,487.0 / 2,213.1 ms** | **6.0–6.5 ms** | **437.9 – 592.1 KiB** | `32,889–260,484` ($2^{16}$–$2^{18}$) | `599–4,792` (`uint256`) | 42.0 KiB |
| **`poseidon2`** | `BN254 Fr` (`2 / 4 / 8 / 12 / 16` elems) | **165.9 / 257.3 / 482.7 / 683.2 / 850.9 ms** | **5.6–6.4 ms** | **378.2 – 483.2 KiB** | `20,868–163,529` ($2^{15}$–$2^{18}$) | `240–1,920` (`uint256`) | 23.8 KiB |

- **Peak Memory (`sha256` 128–2048 B, 10-run `/usr/bin/time` avg)**: **`69.5 – 132.5 MiB`** (all workloads including ECDSA & Poseidon stay `< 2.5 GiB`, well within the 16 GiB client limit).

### 2. End-to-End zkVM Scaling & Zero-Knowledge Overhead (`bench_magnetar`, Apple M3 Pro)

#### Cross-Scale Comparison (`erc20-mixed-block`, Non-ZK vs 120-bit ZK)

| Scale | Mode / Reference | Prove Time | Throughput (Mcyc/s) | Verify Time | Proof Size | Peak Memory (`RSS` / `phys_footprint`) |
|---|---|---:|---:|---:|---:|---:|
| $2^{16}$ | Paper (M4 Max 12P, Non-ZK) | 35 ms | 1.87 | 8.0 ms | 380 KiB | 0.20 GiB |
| $2^{16}$ | **`magnetar-fast` (M3 Pro 6T, Non-ZK / 120-bit ZK)** | **165.2 / 116.3 ms** *(other ZK workloads 88.3–156.5 ms)* | **0.40 / 0.56** *(up to 0.74)* | **1.07 / 1.38 ms** | **241.6 / 319.0 KiB** | **0.15 / 0.17 GiB** |
| $2^{18}$ | Paper (M4 Max 12P, Non-ZK) | 59 ms | 4.44 | 9.0 ms | 462 KiB | 0.40 GiB |
| $2^{18}$ | **`magnetar-fast` (M3 Pro 8T, Non-ZK / 120-bit ZK)** | **283.7 / 258.4 ms** | **0.92 / 1.01** | **1.23 / 1.54 ms** | **289.1 / 377.1 KiB** | **0.59 / 0.68 GiB** |
| $2^{20}$ | Paper (M4 Max 12P, Non-ZK) | 157 ms | 6.68 | 10.0 ms | 529 KiB | 1.60 GiB |
| $2^{20}$ | **`magnetar-fast` (M3 Pro 8T, Non-ZK / 120-bit ZK)** | **885.1 / 862.5 ms** | **1.18 / 1.22** | **1.33 / 1.60 ms** | **345.5 / 436.5 KiB** | **0.92 / 1.01 GiB** |
| $2^{22}$ | Paper (M4 Max 12P, Non-ZK) | 547 ms | 7.2–8.7 | 11–13 ms | ~600 KiB | 6.0–6.8 GiB *(opt 4.0 GiB)* |
| $2^{22}$ | **`magnetar-fast` (M3 Pro 12T, Non-ZK / 120-bit ZK)** | **3,048.5 / 2,983.8 ms** | **1.38 / 1.41** | **1.61 / 2.06 ms** | **442.6 / 559.8 KiB** | **2.43 / 2.43 GiB** |

> *Note:* At $2^{16}$, deterministic 22-bit Fiat–Shamir PoW grinding contributes ~20–60 ms depending on the transcript hash draw (explaining why single-seed ZK runs can finish faster than Non-ZK); at $2^{20}$–$2^{22}$, shared-context `ZkProverCtx` + single-tree `ZkSmallVectorPcs` achieves **essentially zero proving-time and zero peak-RAM overhead** for 120-bit ZK while cutting $2^{22}$ peak RAM by **45.5%** (`4.46 GiB -> 2.43 GiB`) and ZK proof size by **26%–33%** compared to v1.

#### $2^{22}$ Cycles (4,194,304 cycles) — All 5 Workloads (Apple M3 Pro, 12 Threads)

| Workload ($2^{22}$ cycles) | Mode | Prove (M3 Pro) | Throughput | Verify (Statement-Only) | Proof Size | Peak RSS | Stage Breakdown (ms) |
|---|---|---:|---:|---:|---:|---:|---|
| `hot-cell-inc` | `NONE` | **2,880.9 ms** | **1.46 Mcyc/s** | **1.27 ms** | **443.2 KiB** | **2.79 GiB** | `pack=16 commit=731 vs=646 reg=234 ram=156 routers=74 shout=70 open=955` |
| `fibonacci` | `NONE` | **2,912.7 ms** | **1.44 Mcyc/s** | **1.22 ms** | **443.6 KiB** | **2.79 GiB** | `pack=15 commit=745 vs=677 reg=254 ram=146 routers=42 shout=70 open=964` |
| `sha256-mix` | `NONE` | **2,938.9 ms** | **1.43 Mcyc/s** | **1.31 ms** | **445.2 KiB** | **2.94 GiB** | `pack=20 commit=731 vs=708 reg=270 ram=151 routers=56 shout=85 open=917` |
| `stream-copy` | `NONE` | **3,014.8 ms** | **1.39 Mcyc/s** | **2.01 ms** | **444.2 KiB** | **2.94 GiB** | `pack=16 commit=735 vs=654 reg=258 ram=213 routers=67 shout=82 open=991` |
| `erc20-mixed-block` | `NONE` | **3,048.5 ms** | **1.38 Mcyc/s** | **1.61 ms** | **442.6 KiB** | **2.43 GiB** | `pack=37 commit=748 vs=681 reg=280 ram=176 routers=83 shout=84 open=960` |
| `erc20-mixed-block` | **`120-bit ZK`** | **2,983.8 ms** | **1.41 Mcyc/s** | **2.06 ms** | **559.8 KiB** | **2.43 GiB** | `pack=39 commit=763 vs=668 reg=258 ram=169 routers=76 shout=79 open=931` |

### 3. CUDA GPU Prover Acceleration (`--features cuda`)

Enabling `--features cuda` dynamically loads `libcuda.so` / `nvcuda.dll` (falling back seamlessly to CPU if absent or `MAGNETAR_NO_GPU=1`) and offloads Ligerito commitment, recursive folding, 22-bit PoW grinding, and both Non-ZK and 120-bit ZK masked sumchecks:

- **Four-Step Shared-Memory SoA-LUT Additive NTT + Fused Davies–Meyer SHA-256**: Eliminates 4-bank `LDS.128` conflicts via `256×8` (4 KiB) coalesced tiles with 32-bit SoA `ByteLut256SoA` / `__syncwarp` `WarpNibLut16SoA`, cutting **`2^22` Ligerito commit to `70.6 ms`** and accelerating recursive `8192×16` levels by **`5.2×` (`10.4 ms -> 2.0 ms`)**.
- **GPU 22-Bit Fiat–Shamir PoW Grinding (`sha256_pow_grind_kernel`)**: 9-round SHA-256 midstate + `atomicMin` preserves bit-for-bit identical minimum nonces to the CPU prover while accelerating **Ligerito `open` by `5.0×–8.6×`** (**`202.8 ms -> 31.3 ms` at `2^22`**, **`165.5 ms -> 19.2 ms` at `2^18`**) and `ZkSmallVectorPcs` PoW grinding.
- **Zero-Spill 5-Array Dual-R1CS & ZK Masked Gruen Sumchecks**: Eliminates the 255-register ceiling and 368-byte local-memory spilling via `template<bool NEED_Q1>`, deferred $256 \to 128$-bit reduction (formally justified by `MagnetarFormal.Field.reduceNeon_eq`), shared-memory `eq_lo`, and callback-driven `prove_product2_rounds_with_cb_cuda` / `prove_eq_dual_r1cs_gruen_with_cb_cuda` across `VirtualSpartan`, `MulDiv`, all 10 `Precompile` coprocessors, and `ZkRoundMasker`.

### 4. Precompile Acceleration & Self-Referential Recursion (`bench_recursion`, Apple M3 Pro)

- **`SYS_GF128_DOT16` vs Scalar `SYS_GF128_MUL`** (128 × 16-elem $\mathbb{F}_{2^{128}}$ dot products = 2,048 muls):
  - Scalar `SYS_GF128_MUL`: `68,228` cyc ($2^{17}$), `2,048` calls, prove `510.4 ms`, proof `335.1 KiB`
  - Batched `SYS_GF128_DOT16`: **`10,500` cyc** ($2^{14}$), `128` calls, prove **`66.9 ms`**, proof **`246.8 KiB`** (**`6.50×`** fewer cycles, **`7.63×`** faster proving)
- **6 Bare-Metal Pure-RV64I Verifier ELFs (`magnetar-recursion-guest`)**: Full Non-ZK & 120-bit ZK tree recursion (`wrap_leaf`, `wrap_leaf_zk`, `merge_two`, `step_ivc`) and multi-segment continuation compression (`WrapContSeg`, `MergeCont`, `FinalizeCont`, and `WrapContSegZk` / `MergeContZk` / `FinalizeContZk` with zeroed intermediate MPCs and telescoping salt-ring privacy).

### 5. Cross-System STARK & zkVM Comparison (Apple M3 Pro, CPU-Only 12 Threads)

> *Baseline note:* The cross-system Stage A / Stage B suite in [`benchmarks/stark_comparison/REPORT.md`](benchmarks/stark_comparison/REPORT.md) was recorded under an aligned rate-`1/4`, `120-bit` UDR configuration (`Q = 182`, no PoW) across isolated `/usr/bin/time -l` subprocesses; MagnetarVM's subsequent rate-`1/8` + unified-`ZkSmallVectorPcs` upgrades reduce MagnetarVM's ZK proof sizes and $2^{20}$/$2^{22}$ peak RAM even further (see Sections 1–2 above).

- **PCS Head-to-Head (`64 MiB` raw witness, rate `1/4` aligned at `120-bit` security)**:
  - **Magnetar Ligerito (`none` / `zk`)**: Total Prove **`133.8` / `135.8 ms`** (`478.5` / `471.4 MiB/s`), Verify **`0.83` / `1.02 ms`**, Proof `334.8` / `401.3 KiB`, Peak RSS **`441.7` / `463.8 MiB`**.
  - **Stwo v2.3.0 Circle PCS (`aligned_120b`, blowup=4, `pow_bits=20`)**: Total Prove `1,306.7 ms` (`49.0 MiB/s`, **`9.6×–9.8×` slower**), Verify `2.61 ms`, Proof `218.3 KiB`, Peak RSS `1,619.2 MiB` (**`3.5×–3.7×` higher**).

| Workload (12 CPU Threads, Apple M3 Pro) | MagnetarVM `none` / `zk` (120b) | SP1 v5.2.4 `core` (100b) | RISC Zero v3.2.0 `composite` (100b) | Verify (Mag-ZK / SP1 / R0) |
|---|---:|---:|---:|---:|
| `sha256_precompile` (1,024 blocks) | 671.4 / **780.8 ms** (324 MiB) | 21,501.9 ms (**27.5×**, 4,533 MiB) | 34,065.7 ms (**43.6×**, 1,822 MiB) | 14.9 / 391.0 / 13.0 ms |
| `keccak_precompile` (256 perms) | 1,003.8 / **823.0 ms** (490 MiB) | 10,732.2 ms (**13.0×**, 3,735 MiB) | 91,018.7 ms (**110.6×**, 4,022 MiB) | 17.7 / 559.3 / 23.1 ms |
| `fibonacci` (209,708 iters / 1M Mag cyc) | 1,068.2 / **1,054.6 ms** (1,427 MiB*) | 36,978.6 ms (**35.1×**, 5,848 MiB) | 202,993.7 ms (**192.5×**, 6,509 MiB) | 3.9 / 404.2 / 36.5 ms |
| `erc20-mixed-block` (2,336 tx / 65K Mag cyc) | 96.9 / **96.9 ms** (104 MiB) | 8,713.6 ms (**89.9×**, 6,165 MiB) | 21,788.1 ms (**224.8×**, 2,376 MiB) | 3.2 / 133.7 / 11.6 ms |
| `stream-copy` (7,274 words / 65K Mag cyc) | 85.9 / **97.4 ms** (101 MiB) | 7,590.6 ms (**78.0×**, 6,241 MiB) | 23,360.4 ms (**240.0×**, 2,377 MiB) | 4.0 / 138.6 / 13.2 ms |
| `hot-cell-inc` (13,094 ops / 65K Mag cyc) | 78.5 / **92.2 ms** (94 MiB) | 7,907.7 ms (**85.8×**, 4,717 MiB) | 24,068.2 ms (**261.2×**, 2,374 MiB) | 3.2 / 141.7 / 12.5 ms |
| `hint_commit_zk` (1 hint + commit) | **8.9 ms** (12.3 MiB) | 6,040.3 ms (**676.7×**, 5,136 MiB) | 3,064.7 ms (**343.3×**, 320 MiB) | 2.4 / 141.2 / 10.1 ms |

---

## Roadmap

- **Ethereum L1 Real-Time Proving (`revm` / `levm`)**: End-to-end Ethereum L1 block execution guest + multi-GPU cluster orchestration targeting sub-10s L1 proving.
- **Automated `soundcalc` UDR Accounting**: Direct integration with `ethereum/soundcalc` for automated unique-decoding / list-decoding soundness reporting across all trace sizes.
- **Native Prime-Field Hash Coprocessors**: Dedicated `BN254 Fr` S-box / Poseidon2 coprocessor to eliminate emulated 256-bit modular multiplications on large algebraic hash arities.
- **Additional Prover Backends**: Apple Metal compute shaders and AVX-512 `VPCLMULQDQ` / `GFNI` x86_64 kernels.

---

## Build, Formal Verification, Test & Benchmark

```bash
# 1. Build & verify the 5-layer pure Lean 4 formal proof suite (0 sorry, 0 custom axioms)
cd formal && lake build MagnetarFormal magnetar_check && ./.lake/build/bin/magnetar_check && cd ..

# 2. Build all 6 bare-metal pure-RV64I recursion verifier ELFs (required before recursion E2E tests)
bash crates/magnetar-recursion-guest/build-elf.sh

# 3. Run full workspace tests (unit + Lean 4 differential parity + recursion_e2e + continuation_recursion_e2e + zk_e2e)
RUSTFLAGS="-C target-cpu=native" cargo test --workspace --release --offline -- --test-threads=1

# 4. Run the Ethproofs Client-Side Proving (CSP) benchmark suite (7 RV64IMAC guests, 120-bit ZK)
bash benchmarks/ethproofs_csp/build_guests.sh
RUSTFLAGS="-C target-cpu=native" cargo run --release -p magnetar-fast --example bench_ethproofs_csp --offline -- --target all --mode zk --threads 8 --runs 3

# 5. Benchmark end-to-end RV64I workloads across scales (Non-ZK vs 120-bit ZK side-by-side)
RAYON_NUM_THREADS=6  RUSTFLAGS="-C target-cpu=native" cargo run --release -p magnetar-fast --example bench_magnetar --offline -- 16 all compare
RAYON_NUM_THREADS=8  RUSTFLAGS="-C target-cpu=native" cargo run --release -p magnetar-fast --example bench_magnetar --offline -- 20 erc20 compare
/usr/bin/time -l env RAYON_NUM_THREADS=12 RUSTFLAGS="-C target-cpu=native" cargo run --release -p magnetar-fast --example bench_magnetar --offline -- 22 erc20 zk

# 6. Run CUDA GPU benchmarks (on Linux/Windows hosts with NVIDIA CUDA Toolkit)
cargo test --release --features cuda -p magnetar-fast
cargo run --release --features cuda -p magnetar-fast --example bench_gpu

# 7. Run cross-system Stage A (Stwo) and Stage B (SP1 + RISC Zero) benchmarks
bash benchmarks/stark_comparison/run_stage_a.sh
bash benchmarks/stark_comparison/run_stage_b.sh
python3 benchmarks/stark_comparison/render_report.py
```
