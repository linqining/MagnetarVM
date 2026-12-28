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
- **Post-Quantum Binary-Field On-Chain Settlement (`MagnetarVerifier.sol`, Zero BN254) & `128 MiB` Bare-Metal RV64 Continuation Recursion**:
  - Compresses 120-bit HVZK proofs into Profile A (`>130.4-bit` Grover post-quantum, `GF(2^128) → GF(2^256)` + `Keccak-256` BaseFold) EVM calldata (`~116–119 KiB`, well below Ethproofs M2 `≤ 300 KiB`).
  - Verifies multi-coprocessor (`Keccak + Uint256 + Sha256 + MulDiv + MemCont`) continuation segments inside the bare-metal pure-RV64I (`128 MiB` `2^{24}` sparse RAM) `cont-lift-zk-guest` / `cont-join-zk-guest` ELFs (`~66.3M–70.5M` cycles/segment, `~6.8–6.9 MiB` active RAM), with full `WrapContSegZk → MergeContZk → FinalizeContZk → PQ EVM` proving available via `--full-rv64-tree-prove` (on `>= 64 GiB` RAM / GPU hosts).

## Workloads

1. **`eth_transfers_5tx`**: 5 EIP-1559 ETH value transfers (`105,000` gas, `1.69–1.73 cyc/gas`).
2. **`erc20_pure_8tx`**: 8 ERC-20 `transfer(address,uint256)` calls (`268,524` gas, `1.56–1.59 cyc/gas`).
3. **`erc20_precompiles_8tx`**: 6 ERC-20 transfers + EVM `0x02 SHA256` & stream-hinted `0x01 ECRECOVER` contract call + 1 ETH transfer (`292,694` gas, `1.94–1.97 cyc/gas`, `UINT256_MODMUL = 506`).
4. **`l1_signed_block_4tx`**: 4 L1 transactions with zero-copy streamed `SYS_HINT` `secp256k1` signature verification (`~835k` cycles).
5. **`stateless_l1_erc20_withdrawals_6tx` (`eth-act/ere`, `128 MiB` Sparse RAM `2^24`)**: Full RLP header + 6 signed EIP-1559 txs (`SSTORE → 0` storage MPT branch collapse, EIP-2930 access list, fresh EOA non-inclusion proof) + 2 EIP-4895 withdrawals against a 266-account / 72-slot Sparse MPT (`1.94M` cycles, `116.47 KiB` PQ EVM calldata).
6. **`stateless_l1_mixed_defi_precompiles_8tx` (`eth-act/ere`, `128 MiB` Sparse RAM `2^24`)**: Full RLP header + 8 signed EIP-1559 txs (6 ERC-20 + `0x01`/`0x02` precompile contract + fresh EOA ETH transfer) + 2 EIP-4895 withdrawals (`2.72M` cycles, 2-segment continuation `10.23 s`, `119.12 KiB` PQ EVM calldata).

## Build & Run

```bash
# 1. Build the bare-metal RV64IMAC revm + stateless L1 guest ELF
cd benchmarks/revm_block/guest && cargo build --release && cd ../../..

# 2. Run all 6 workloads (Phase 1 microbenchmarks + Phase 2 Stateless L1 & eth-act/ere suite)
RUSTFLAGS="-C target-cpu=native" cargo run --release --manifest-path benchmarks/revm_block/host/Cargo.toml

# Run only Phase 2 Stateless L1 Mainnet Block + eth-act/ere benchmarks:
RUSTFLAGS="-C target-cpu=native" cargo run --release --manifest-path benchmarks/revm_block/host/Cargo.toml -- --l1-only

# Run full `2^26`/`2^27` RV64 tree proving (`WrapContSegZk -> MergeContZk -> FinalizeContZk -> PQ EVM`, requires >= 64 GiB RAM):
RUSTFLAGS="-C target-cpu=native" cargo run --release --manifest-path benchmarks/revm_block/host/Cargo.toml -- --full-rv64-tree-prove
```
