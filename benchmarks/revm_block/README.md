# MagnetarVM × REVM v43.0.3 Stateless Ethereum L1 Block Proving Benchmark (`eth-act/ere`)

End-to-end **Ethereum L1 stateless block validation & post-quantum EVM proving benchmark** running upstream [`revm v43.0.3`](https://github.com/bluealloy/revm) (`SpecId::PRAGUE`) inside a bare-metal `riscv64imac-unknown-none-elf` MagnetarVM guest (`guest/`) with hardware-accelerated cryptographic precompiles, Yellow Paper Sparse Merkle Patricia Trie (`ExecutionWitness`) verification, and an [`eth-act/ere`](https://github.com/eth-act/ere)-compatible unified `zkVMProver` / `zkVMVerifier` host adapter (`host/src/ere_adapter.rs`).

## Architecture & Hardware Precompile Acceleration

- **64-Bit Word-Unrolled Bare-Metal Memory Intrinsics (`crates/magnetar-guest/src/memops.rs`)**:
  - Overrides `compiler_builtins` byte-by-byte loops with strictly RV64-aligned `4 × u64` (`ld`/`sd`) + shift-stitch `fast_memcpy`, `fast_memmove`, `fast_memset`, and `fast_memcmp`.
- **`native_keccak256` (`alloy-primitives/native-keccak`)**:
  - Routes all EVM `KECCAK256` opcodes, RLP block headers, EIP-2718 transaction signing hashes, 2048-bit `logs_bloom`, and Sparse Merkle Patricia Trie node preimage checks directly to `SYS_KECCAK_PERMUTE` (`0x0102` GKR Keccak-f[1600] coprocessor).
- **`revm::install_crypto(MagnetarRevmCrypto)`**:
  - `0x01` (`ECRECOVER`) & L1 sender recovery → Stream-hinted 6D GLV-LLL `SYS_UINT256_MODMUL` (`0x0109`, `~503` modmuls/sig vs `7,929` unhinted — `15.7×` reduction, with 100% deterministic fallback),
  - `0x02` (`SHA256`) → `SYS_SHA256_COMPRESS` (`0x0101`),
  - `0x100` (`P256VERIFY` / RIP-7212) → `SYS_UINT256_MODMUL` (`0x0109`).
- **Full Ethereum L1 Stateless Validation (`guest/src/sparse_mpt.rs`, `guest/src/stateless_l1.rs`)**:
  1. Decodes RLP `parent_header_rlp` & `header_rlp`, verifying `keccak256(parent_header_rlp) == header.parent_hash` and `block_hash = keccak256(header_rlp)`.
  2. Verifies `transactions_root` via Ordered MPT, decodes raw EIP-2718 (`0x02` EIP-1559) signed envelopes, enforces EIP-2 low-`s`, and recovers `caller` via `ecrecover`.
  3. Authenticates `ExecutionWitness.state_nodes` by `keccak256(node_rlp)` against `parent.state_root` (account & storage MPT inclusion/non-inclusion proofs + `keccak256(code) == code_hash`) inside a witness-omission-proof `CacheDB<VerifiedWitnessExtDb>`.
  4. Executes the full block in `revm v43.0.3` (`SpecId::PRAGUE`), credits EIP-4895 validator withdrawals, and verifies `gas_used`, 2048-bit `logs_bloom`, `withdrawals_root`, and `receipts_root`.
  5. Applies post-execution account & storage updates (including `SSTORE → 0` MPT branch collapse and EIP-161 empty-account clearing) into the Sparse MPT and asserts `computed_state_root == header.state_root`.
- **Post-Quantum Binary-Field On-Chain Settlement (`MagnetarVerifier.sol`, Zero BN254), CUDA GPU Acceleration (`--features cuda`), & `128 MiB` Bare-Metal RV64 Continuation Recursion**:
  - Compresses 120-bit HVZK proofs into Profile A (`>130.4-bit` Grover post-quantum, `GF(2^128) → GF(2^256)` + `Keccak-256` BaseFold) EVM calldata (`116.16–119.12 KiB`, well below Ethproofs M2 `≤ 300 KiB`).
  - Automatically detects and offloads Ligerito/MosaicPCS commitments, `GF(2^256)` Keccak `DualBaseFold` compression (`2.28×–4.29×` speedup, `466.9–569.1 ms`), 22-bit SHA-256 & 24-bit Keccak-256 PoW grinding, `BinaryShout` histograms, and 5-array + `s1` bitmask Dual-R1CS / ZK Gruen sumchecks to NVIDIA GPUs when built with `--features cuda` (`ProverResourceType::Gpu`).
  - Verifies multi-coprocessor (`Keccak + Uint256 + Sha256 + MulDiv + MemCont`) continuation segments inside the bare-metal pure-RV64I (`128 MiB` `2^{24}` sparse RAM) `cont-lift-zk-guest` / `cont-join-zk-guest` ELFs (`~65.5M–69.9M` cycles/segment, `~6.8–6.9 MiB` active RAM), with full `WrapContSegZk → MergeContZk → FinalizeContZk → PQ EVM` proving available via `--full-rv64-tree-prove` (on `>= 64 GiB` RAM / GPU hosts).
  - Backed by 32 zero-`sorry` Lean 4 formal proofs in [`formal/MagnetarFormal/RevmStateless.lean`](../../formal/MagnetarFormal/RevmStateless.lean) covering 64-bit shift-stitch `memops`, hinted `0x01 ECRECOVER` uniqueness, canonical RLP, EIP-2/EIP-1559, 2048-bit Bloom, 16-ary Sparse MPT `insert`/`delete`/branch collapse + EIP-161, witness-omission immunity, 4-phase L1 block transition soundness, and 128 MiB RV64 recursion salt-ring invariants.

## Workloads & Measured Performance

Measured under Rate `1/8`, `Q = 145` queries + `22-bit` SHA-256 PoW (`120-bit` HVZK) and Profile A PQ EVM `DualBaseFold` (Rate `1/128`, `Q = 35` + `24-bit` Keccak-256 PoW, `>130.4-bit` Grover post-quantum, `0` BN254) on **Intel Core i9-14900HX CPU** vs **NVIDIA GeForce RTX 4060 Laptop GPU (8 GiB VRAM, `--features cuda`)** (with **Apple M3 Pro CPU** shown for ARM64 reference):

- **One-Time Key Setup (`setup_elf` + `CommittedRom::from_rom` + PQ EVM VK)**: `92.2 ms` ELF preprocess; `261.2 ms` CPU ROM commit / `1,850.1 ms` GPU pre-warm (native `fatbin`, includes `2^{24}` Keccak BaseFold VK commitment).

| Workload | EVM Gas | Active RV64 Cycles (Padded, `cyc/gas`) | Coprocessor Calls | 120-bit ZK Prove (CUDA GPU / i9 CPU / M3 Pro) | PQ EVM Compress (CUDA GPU / i9 CPU) | ZK Proof / PQ Calldata | Verify (ZK / PQ EVM) |
|---|---:|---:|---|---:|---:|---:|---:|
| **1. `eth_transfers_5tx`** (5× EIP-1559 ETH) | `105,000` | **`176,437`** ($2^{18}$, **`1.68`**) | `KECCAK=23, MULDIV=1634` | **`2,228.7 ms`** / `2,551.4 ms` / `1.30 s` | **`569.1 ms`** / `1,299.8 ms` (**`2.28×`**) | `858.38` / **`116.16 KiB`** | `18.09` / **`1.75 ms`** |
| **2. `erc20_pure_8tx`** (8× ERC-20 `transfer`) | `268,524` | **`413,811`** ($2^{19}$, **`1.54`**) | `KECCAK=66, MULDIV=3582` | **`2,648.0 ms`** / `3,983.3 ms` (**`1.50×`**) / `1.74 s` | **`550.0 ms`** / `1,693.7 ms` (**`3.08×`**) | `888.65` / **`118.19 KiB`** | `16.50` / **`1.92 ms`** |
| **3. `erc20_precompiles_8tx`** (6× ERC-20 + `0x01`/`0x02` + ETH) | `292,694` | **`556,166`** ($2^{20}$, **`1.90`**) | `KECCAK=61, SHA256=3, U256=506, MULDIV=4238` | **`4,414.5 ms`** / `5,804.5 ms` (**`1.31×`**) / `2.83 s` | **`551.3 ms`** / `1,864.6 ms` (**`3.38×`**) | `980.85` / **`116.34 KiB`** | `17.41` / **`1.76 ms`** |
| **4. `l1_signed_block_4tx`** (4× Streamed `secp256k1` + ERC-20 + ETH) | `109,134` | **`818,386`** ($2^{20}$, **`7.50`**) | `KECCAK=35, U256=2013, MULDIV=4581` | **`4,420.8 ms`** / `6,070.3 ms` (**`1.37×`**) / — | **`466.9 ms`** / `2,003.7 ms` (**`4.29×`**) | `983.79` / **`118.50 KiB`** | `15.71` / **`1.54 ms`** |
| **5. `stateless_l1_erc20_withdrawals_6tx`** (`eth-act/ere`, Full RLP + Sparse MPT + Withdrawals) | `186,211` | **`1,889,530`** ($2^{21}$, **`10.15`**) | `KECCAK=275, U256=3062, MULDIV=8144` | **`5,923.4 ms`** / `8,895.4 ms` (**`1.50×`**) / `5.16 s` *(2-seg: **`7.92 s`** GPU / `10.33 s` CPU)* | **`7,052.4 ms`** / `11,248.3 ms` e2e (**`1.60×`**) | `1,035.20` / **`117.56 KiB`** | `16.92` / **`2.51 ms`** |
| **6. `stateless_l1_mixed_defi_precompiles_8tx`** (`eth-act/ere`, Full RLP + Sparse MPT + `0x01`/`0x02`) | `290,094` | **`2,644,563`** ($2^{22}$, **`9.12`**) | `KECCAK=349, SHA256=3, U256=4582, MULDIV=11839` | **`10,793.1 ms`** / `17,414.9 ms` (**`1.61×`**) / `10.06 s` *(2-seg: **`12.30 s`** GPU / `14.59 s` CPU)* | **`11,396.1 ms`** / `17,843.0 ms` e2e (**`1.57×`**) | `1,069.52` / **`119.12 KiB`** | `22.02` / **`1.70 ms`** |

## Build & Run

```bash
# 1. Build the bare-metal RV64IMAC revm + stateless L1 guest ELF
cd benchmarks/revm_block/guest && cargo build --release && cd ../../..

# 2a. Run all 6 workloads on CPU (Phase 1 microbenchmarks + Phase 2 Stateless L1 & eth-act/ere suite)
RUSTFLAGS="-C target-cpu=native" cargo run --release --manifest-path benchmarks/revm_block/host/Cargo.toml

# 2b. Run all 6 workloads with NVIDIA CUDA GPU acceleration (`--features cuda`, auto-falls back if MAGNETAR_NO_GPU=1)
RUSTFLAGS="-C target-cpu=native" cargo run --release --features cuda --manifest-path benchmarks/revm_block/host/Cargo.toml

# Run only Phase 2 Stateless L1 Mainnet Block + eth-act/ere benchmarks:
RUSTFLAGS="-C target-cpu=native" cargo run --release --features cuda --manifest-path benchmarks/revm_block/host/Cargo.toml -- --l1-only

# Run full `2^26`/`2^27` RV64 tree proving (`WrapContSegZk -> MergeContZk -> FinalizeContZk -> PQ EVM`, requires >= 64 GiB RAM):
RUSTFLAGS="-C target-cpu=native" cargo run --release --features cuda --manifest-path benchmarks/revm_block/host/Cargo.toml -- --full-rv64-tree-prove
```
