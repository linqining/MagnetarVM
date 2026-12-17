# MagnetarVM Architecture

MagnetarVM is an **RV64IM** binary-field zkVM designed for high single-node CPU throughput and low memory footprint, grounded in the Magnetar design (ePrint 2026/2423) and extended with 120-bit Zero-Knowledge, fixed-window continuations, and self-referential recursion / IVC.

```mermaid
flowchart LR
    Guest["Rust #![no_std] Guest<br/>(RV64IM ELF64 + Precompiles)"] --> Exec["56 B/cyc SoA Executor<br/>+ Sparse Paged RAM (up to 2 GiB)"]
    Exec --> Trace["Twist & Shout + Virtual Spartan<br/>+ Char-2 GKR Bus (SHA256 / Keccak / GF128)"]
    Trace --> PCS["MosaicPCS + Ligerito RS PCS<br/>(<= 1024 bits/cyc, 120-bit Libra ZK)"]
    PCS --> Fold["Continuations (O(1) RAM)<br/>& Self-Referential IVC / Tree"]
    Fold --> Ver["Browser WASM (275 KiB)<br/>or EVM BN254 Settlement"]
```

For full mathematical & implementation details, see [Cryptography Deep-Dive](cryptography.md) and [Continuations, Recursion & IVC](continuations-and-recursion.md).

## 1. Execution Model (Harvard RV64IM + Virtual Instructions)

- **ISA**: Full 64-bit little-endian `RV64IM` (`I` base integer + `M` multiply/divide/remainder), statically linked ELF64 binaries without compressed (`C`) or dynamic relocation sections.
- **Harvard Memory**:
  - **ROM**: Read-only preprocessed virtual bytecode table (`PreprocessedRom`), bound via a SHA-256 ROM digest (or succinct `CommittedRomHeader` in recursive mode).
  - **Sparse RAM**: Configurable `2^ram_addr_bits` 64-bit words (`ram_addr_bits` in `4..=28`, multiple of 4, up to **2 GiB**), stored sparsely with `O(|non-zero|)` memory via `SparseInitialRam` / `PagedRam`.
- **Virtual Registers**: 64 virtual 64-bit registers (`x0..x63`):
  - `x0..x31`: Architectural RISC-V registers (`x0` hardwired to 0).
  - `x32..x35`: Scratch registers for multi-micro-op virtual expansions (e.g., variable shifts, `M` extension).
  - `x36..x39`: Public output registers populated by `SYS_COMMIT` (32-byte digest).

## 2. Cryptographic Stack

| Layer | Primitive | Role |
| :--- | :--- | :--- |
| **Base / Extension Field** | `GF(2^128)` (PCLMULQDQ / PMULL) | Native binary-tower arithmetic for bit-level witnesses |
| **Polynomial Commitment** | **MosaicPCS** (23–25 heterogeneous bit/word components, `<= 1024` committed bits/cycle) over **Ligerito** binary-field Reed-Solomon PCS | Compact, streaming-friendly commitment to execution traces |
| **Instruction & Memory Checking** | **Twist & Shout** (offline memory checking + one-hot address virtualization) | `O(T)` register file, ROM fetch, and sparse RAM soundness |
| **CPU Constraints** | **Virtual Spartan** (dual-CPU R1CS) + **LogUp** range/lookup bus | Enforces ALU, branches, jumps, loads/stores, and `M`-extension ops |
| **Precompile Acceleration** | **GKR** layered circuits + LogUp bus (`SHA-256`, `Keccak-f[1600]`, `GF(2^128)` mul & 16-lane dot product) | 100x–500x fewer cycles for cryptographic workloads |
| **Zero-Knowledge (120-bit)** | **Libra** linear-time ZK sumcheck masks + **Ligerito** salted/masked RS openings + **RPO** blinded `DeltaLink` / `MemCont` | Full witness hiding across single-shot, segmented, and recursive proofs |

## 3. Continuations (Fixed-Window Segments)

Programs exceeding a single window (`T_seg = 2^window_log_cycles`) are split into fixed power-of-two segments and proved in parallel via `rayon`:
- **Control flow & Registers**: Linked across segment boundaries using `RegEndLink` (`DeltaLinkProof`) and salted boundary commitments in ZK mode.
- **Cross-Segment RAM**: Checked in `O(1)` extra per-cycle committed bits via 2-pass `TAG_MEM_CONT` (`MemScrub` / `MemCont`) over touched addresses, preserving `<= 1024` committed bits/cycle.

## 4. Self-Referential Recursion & IVC

`magnetar-recursion-guest` compiles the Magnetar verifier itself to bare-metal RV64IM, accelerated by the `SYS_GF128_MUL`, `SYS_GF128_DOT16`, and `SYS_SHA256_COMPRESS` precompiles:
- **2-to-1 Tree Recursion**: `WrapLeaf` + `MergeTwo` folds arbitrarily many segments into a single constant-size proof.
- **IVC (Incrementally Verifiable Computation)**: `StepIvc` folds each new segment into a running accumulator proof (`O(1)` memory for unbounded streams).
- Both Non-ZK and full 120-bit ZK modes (`WrapLeafZk`, `MergeTwoZk`, `StepIvcZk`) are implemented and verified end-to-end.
