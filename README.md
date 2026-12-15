# MagnetarVM

High-speed, post-quantum RV64I zkVM implementing **Magnetar** ([papers/magnetar-2026-2423.pdf](papers/magnetar-2026-2423.pdf)) from standard SHA-256 hashes over `GF(2^128)`.

## Workspace Layout

- `crates/magnetar-fast`: Complete paper-faithful Magnetar Construction 1–3 implementation:
  - `field.rs`: Pure-NEON ARM64 `vmull_p64` / x86_64 `PCLMULQDQ` `GF(2^128)` arithmetic, deferred-reduction `dot` & `product2_sum`, zero-allocation dyadic parallel in-place `fold_lsb_in_place`.
  - `merkle.rs`: Hardware ARMv8 `vsha256*` Merkle tree (~8.5 GB/s) + pruned batched authentication paths with leaf/internal domain separation.
  - `ntt.rs` & `ligerito.rs`: Two-level L2/L1 cache-blocked additive NTT + Multilinear Ligerito PCS (`inv_rate = 4`, `Q = 182` queries, independent random query batching, canonical config verification).
  - `mosaic.rs`: MosaicPCS + Diamond–Posen Ring Switching (single commitment `cm_G`, single Ligerito opening).
  - `rv64i.rs` & `virtual_spartan.rs`: Full 47-op RV64I preprocessor (including 2-uop `JALR`, 6/8-uop register shifts, strict load/store alignment, trap isolation) + 56 B/cycle SoA executor + Dual SIMD R1CS (`s1` 128 bit rows, `s2` 57 packed rows) + Construction 2 Virtual Spartan & PC continuity.
  - `twist_shout.rs` & `router.rs`: Linear-time 64-chunk Sparse-to-Dense `BinaryTwist` (Registers & RAM), Batched `BinaryShout` (Bytecode ROM), Frobenius One-Hot Collision Check, and Shift/Store `BinaryRouter`s (Paper Eqs. 5 & 6).
  - `magnetar.rs`: End-to-end `prove_magnetar` and 100% statement-only `verify_magnetar`.
  - `workloads.rs` & `examples/bench_magnetar.rs`: 5 RV64I benchmark suites (`erc20-mixed-block`, `fibonacci`, `hot-cell-inc`, `stream-copy`, `sha256-mix`).
- `crates/magnetar-spec`: RV64I instruction encoding/decoding and `ProgramImage` / `MachineConfig` types.
- `papers/magnetar-2026-2423.pdf`: Reference Magnetar specification.

## Performance (Apple M3 Pro, 6 P-cores + 6 E-cores, 150 GB/s DRAM)

All proofs verified end-to-end with the statement-only verifier (`Q = 182` queries, SHA-256):

| Scale | Workload | Prove | Throughput | Verify | Proof Size | Peak Memory (`phys_footprint`) |
|---|---|---:|---:|---:|---:|---:|
| $2^{16}$ (65,536 cyc) | `erc20-mixed-block` (6T) | ~73–79 ms | 0.83–0.89 Mcyc/s | ~1.2 ms | 279.8 KiB | 0.10 GiB |
| $2^{16}$ (65,536 cyc) | `stream-copy` / `sha256-mix` (6T) | ~62–67 ms | 0.98–1.06 Mcyc/s | ~1.2–1.9 ms | 279 KiB | 0.11 GiB |
| $2^{18}$ (262,144 cyc) | `erc20-mixed-block` (8T) | ~232 ms | 1.13 Mcyc/s | ~1.3 ms | 315 KiB | 0.34 GiB |
| $2^{20}$ (1,048,576 cyc) | `erc20-mixed-block` (8T) | ~732 ms | 1.43 Mcyc/s | ~1.5 ms | 396 KiB | 1.37 GiB |
| $2^{22}$ (4,194,304 cyc) | `erc20-mixed-block` / `sha256-mix` | ~2.8–3.1 s | 1.34–1.49 Mcyc/s | ~1.7–2.0 ms | 512 KiB | **4.44–4.46 GiB** |

## Build, Test & Benchmark

```bash
# Run full workspace tests (unit + tamper + adversarial soundness regressions)
RUSTFLAGS="-C target-cpu=native" cargo test --workspace --release --offline

# Benchmark all 5 workloads at 2^16 cycles
RAYON_NUM_THREADS=6 RUSTFLAGS="-C target-cpu=native" cargo run --release -p magnetar-fast --example bench_magnetar --offline -- 16 all

# Benchmark 2^22 cycles with memory footprint measurement
/usr/bin/time -l env RUSTFLAGS="-C target-cpu=native" cargo run --release -p magnetar-fast --example bench_magnetar --offline -- 22 erc20
```
