# Continuations, Self-Referential Recursion & IVC

MagnetarVM supports arbitrarily long guest programs via **fixed-window parallel continuations** (`continuation.rs`, `mem_cont.rs`) and constant-size proof aggregation via **self-referential 2-to-1 tree recursion and IVC** (`tree_recursion.rs`, `magnetar-recursion-guest`).

---

## 1. Fixed-Window Continuations (`continuation.rs`, `mem_cont.rs`)

When a program exceeds a single segment window ($T_{\text{seg}} = 2^{\text{window\_log\_cycles}}$), `prove_segmented_with_hints` / `prove_segmented_with_hints_zk` split execution into uniform windows proved in parallel across CPU cores via `rayon`:

1. **Control-Flow & Register Continuity**:
   - Each segment proves `(start_mpc, final_mpc, next_mpc)` plus a `RegEndLink` (`DeltaLinkProof`) binding the final register state to the next segment's `start_regs`.
   - In `SegmentedZkProof` (`ZkMode::Standard`), intermediate boundary register arrays are **never exposed in plaintext** — they are bound via `SaltedBoundaryCommitment` (`SHA-256` with per-boundary blinding salt) and proved inside the blinded `ZkProverCtx`.
2. **$O(1)$-Bit Cross-Segment RAM Linkage (`TAG_MEM_CONT`)**:
   - Checking memory consistency across segments does **not** add per-cycle witness columns (`<= 1,024` committed bits/cycle is strictly preserved).
   - Instead, `mem_cont.rs` tracks the set of `(word_addr, ts, val)` touched in each segment and links cumulative read/write multisets ($M_s = M_0^{\text{pub}} + \sum_{u < s} \Delta_u$) using a 2-pass offline memory check (`MemScrub` + `RamDeltaLink`), rejecting any omitted touched address or forged word.
3. **Precompile Stub Boundary Guard**:
   - Multi-cycle DMA stubs (`SYS_SHA256_COMPRESS`, `SYS_KECCAK_PERMUTE`, `SYS_GF128_DOT16`, etc.) are atomic across segment boundaries (`CrossSegmentPrecompileStub`). Choosing `window_log_cycles >= 14` (`16,384+` cycles) ensures generous room for precompile stubs in production workloads.

---

## 2. Self-Referential Recursion & IVC (`tree_recursion.rs`)

`crates/magnetar-recursion-guest` compiles MagnetarVM's `#![no_std]` verifier (`magnetar-verifier-guest`) to bare-metal pure-RV64I (`riscv64i-unknown-none-elf`), fitting cleanly inside `.text = 130,640 B <= 131,072 B` (128 KiB ROM) with zero compressed (`C`) or floating-point instructions.

### Precompile Acceleration Inside the Verifier Guest
To avoid million-cycle software arithmetic inside the recursive circuit, `magnetar-verifier-guest` dispatches hot cryptographic operations to native MagnetarVM precompiles:
- `SYS_SHA256_COMPRESS` (`0x0101`) — Fiat–Shamir `GuestTranscript` and Merkle branch verification.
- `SYS_GF128_MUL` (`0x0103`) & `SYS_GF128_DOT16` (`0x0104`) — `GF(2^128)` sumchecks and Ligerito inner-product folding (**7.63x** faster proving on 16-lane dot products).

### Proof Topology Modes

| Mode | Guest Operation | Public Binding | Use Case |
| :--- | :--- | :--- | :--- |
| **`WrapLeaf` / `WrapLeafZk`** | Verifies 1 base `CommittedProof` / `CommittedZkProof` inside the recursion guest against a succinct `CommittedRomHeader` | `RecursionStatement` `(verifier_rom_digest, base_rom_digest, pub_io_digest, depth=1)` | Normalize any base proof into the uniform recursive format |
| **`MergeTwo` / `MergeTwoZk`** | Verifies 2 child proofs of equal `RecursionStatement` tree depth and folds them into 1 parent proof | Combined `pub_io_digest`, `depth + 1` | Logarithmic-depth parallel 2-to-1 tree aggregation |
| **`StepIvc` / `StepIvcZk`** | Verifies 1 running accumulator proof + 1 new segment leaf and advances the state root in $O(1)$ memory | Rolling IVC state & step count | Streaming / unbounded computations |

### Measured Recursion Benchmarks (Apple M3 Pro, `examples/bench_recursion.rs`)

| Operation | Guest Cycles (Padded) | Precompiles (`sha256` / `gf128` / `dot16`) | Prove | Verify | Proof Size | Peak RSS |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| `wrap_leaf` (depth 1, Non-ZK) | 4,347,344 ($2^{23}$) | 2,387 / 43,503 / 1,565 | 27.21 s | 25.48 ms | 847.7 KiB | 4.66 GiB |
| `wrap_leaf_zk` (depth 1, **120-bit ZK**) | 4,347,344 ($2^{23}$) | 2,387 / 43,503 / 1,565 | **20.63 s** | **30.70 ms** | **1,297.5 KiB** | 7.13 GiB |
| `step_ivc` (depth 2, self-referential) | 31,725,250 ($2^{25}$) | 30,056 / 268,121 / 13,737 | 153.76 s | 29.96 ms | 953.7 KiB | 7.13 GiB |
