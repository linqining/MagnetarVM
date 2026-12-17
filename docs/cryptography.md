# Cryptography Deep-Dive

MagnetarVM implements the **Magnetar** protocol ([papers/magnetar-2026-2423.pdf](../papers/magnetar-2026-2423.pdf)) over the binary extension field `GF(2^128)` with SHA-256 commitments, extended with a **120-bit Zero-Knowledge** layer (`ZkMode::Standard`).

---

## 1. Binary Field Arithmetic (`crates/magnetar-fast/src/field.rs`)

- **Field Definition**:
  $$K = \mathbb{F}_{2^{128}} \cong \mathbb{F}_2[X] / (X^{128} + X^7 + X^2 + X + 1)$$
  (polynomial basis matching the standard GHASH modulus `0x87`).
- **Hardware Acceleration**:
  - **ARM64 (Apple Silicon / Graviton)**: 100% NEON register-resident `vmull_p64` / `vmull_high_p64` with 2-pmull `0x87` reduction (zero NEON-to-GPR register transfers) plus 3-pmull `mul_u64_neon` and deferred-reduction `dot_neon` / `product2_sum`.
  - **x86_64**: `PCLMULQDQ` + `SSE2` kernels (`mul_x86`, `mul_u64_x86`, `square_x86`, `dot_x86`) with compile-time and runtime CPUID detection (`is_x86_feature_detected!("pclmulqdq")`).

---

## 2. MosaicPCS & Multilinear Ligerito PCS (`mosaic.rs`, `ligerito.rs`, `ntt.rs`)

### Ligerito Reed–Solomon PCS
- Uses a cache-blocked **additive NTT** over $\mathbb{F}_{2^{128}}$ (`ntt.rs`) combined with a Reed–Solomon inverse rate `inv_rate = 4` and **`Q = 182`** Merkle leaf queries targeting **120-bit conjectured security** under the Unique Decoding Radius (UDR).
- Hardware SHA-256 Merkle trees (`merkle.rs`) use ARMv8 `vsha256*` (~8.5 GB/s) and x86_64 SHA-NI with pruned multi-proof sibling deduplication (`PrunedMerkleProof`).

### MosaicPCS & Diamond–Posen Ring Switching
- Rather than committing a wide homogeneous trace matrix, **MosaicPCS** packs **23–25 heterogeneous bit-width and word-width trace components** under a strict **`<= 1,024` committed bits per cycle** budget.
- All components pack into a single unified commitment `cm_G`, opened with batched sumchecks and Ring Switching to a single `verify_multilinear` / `verify_multilinear_zk` opening.

---

## 3. CPU Constraints, Memory Checking & Precompiles

### Virtual Spartan (`virtual_spartan.rs` & `rv64i.rs`)
- **Harvard RV64IM Execution**: Compiles every `RV64IM` opcode into a 56 B/cycle Struct-of-Arrays (SoA) trace across 64 virtual 64-bit registers (`x0..x31` architectural, `x32..x35` virtual micro-op scratch, `x36..x39` `SYS_COMMIT` public outputs).
- **Dual-CPU R1CS**: Construction 2 Virtual Spartan checks instruction semantics, `PC`/`mPC` control-flow continuity (including 2-micro-op `JALR`), and trap isolation (`F-1..F-5`).

### Twist & Shout (`twist_shout.rs`, `router.rs`)
- **BinaryTwist**: Linear-time Sparse-to-Dense offline memory checking for both the 64-entry register file and arbitrary sparse RAM (`ram_addr_bits` in `4..=28`, up to 2 GiB).
- **BinaryShout + Frobenius One-Hot Collision Check**: Proves ROM instruction fetch and one-hot address virtualization using minimal field multiplications.
- **BinaryRouter**: Dedicated bit-level routers for variable shifts and sub-word loads/stores (`LB/LH/LW/LD`, `SB/SH/SW/SD`).

### Characteristic-2 GKR Bus & Coprocessors (`bus.rs`, `muldiv.rs`, `precompile/`)
- A log-depth `GF(2^128)` GKR grand-product accumulator bus links CPU DMA stub rows to specialized bit-level R1CS coprocessors:
  - `muldiv.rs`: All 13 `RV64M` multiply/divide/remainder instructions (zero overhead when traces contain no `M` ops).
  - `precompile/sha256.rs`: 64-round FIPS 180-4 compression (`SYS_SHA256_COMPRESS`).
  - `precompile/keccak.rs`: Degree-2 algebraic `Keccak-f[1600]` permutation (`40,128 <= 65,536` witness bits/call, `SYS_KECCAK_PERMUTE`).
  - `precompile/gf128.rs`: Direct `GF(2^128)` multiplication (`SYS_GF128_MUL`) and 16-lane batched dot product (`SYS_GF128_DOT16`, delivering a **7.63x** proving speedup over scalar calls).

---

## 4. 120-bit Zero-Knowledge Layer (`ZkMode::Standard`)

Implemented across `rng.rs`, `zk_sumcheck.rs`, `ligerito.rs`, `mosaic.rs`, and `magnetar.rs`:
1. **SHA-256 CTR DRBG (`ZkRng`)**: OS `/dev/urandom` entropy (or explicit 256-bit seed in tests).
2. **ZK-Ligerito**: Prepends 256 random blinding rows and uses masked folding polynomials so queried Merkle leaves leak zero information about trace polynomials.
3. **Libra-Style Masked Sumchecks & Beaver Products (`ZkSmallVectorPcs`)**: Masks every sumcheck round polynomial with low-degree random masking polynomials whose evaluations are committed in a shared `ZkProverCtx` / `ZkVerifierCtx` auxiliary opening.
4. **Private Register Protection (`CommittedZkProof`)**: Restricts `RegEndLink` (`DeltaLinkProof`) to reveal **only** the 4 `SYS_COMMIT` words `x36..x39`, keeping all other registers (`x1..x35`, `x40..x63`) hidden.

On Apple M3 Pro (`2^16` cycles), turning on full 120-bit ZK adds only **+5.8% to +11.9%** proving overhead (`77.4–98.1 ms` vs `73.2–89.9 ms` Non-ZK).
