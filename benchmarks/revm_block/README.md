# MagnetarVM × REVM Stateless Ethereum Block Benchmark

Minimal end-to-end **Ethereum stateless block proving benchmark** running upstream [`revm v43.0.3`](https://github.com/bluealloy/revm) (`SpecId::PRAGUE`) inside a bare-metal `riscv64imac-unknown-none-elf` MagnetarVM guest (`guest/`) with hardware-accelerated cryptographic precompiles:

- **`native_keccak256` (`alloy-primitives/native-keccak`)** → `SYS_KECCAK_PERMUTE` (`0x0102` GKR Keccak-f[1600] coprocessor) for all EVM `KECCAK256` opcodes, bytecode hashing, Solidity mapping slots, receipts commitments, and pre/post state roots.
- **`revm::install_crypto(MagnetarRevmCrypto)`**:
  - `0x02` (`SHA256`) → `SYS_SHA256_COMPRESS` (`0x0101` GKR SHA-256 coprocessor),
  - `0x01` (`ECRECOVER`) → `SYS_UINT256_MODMUL` (`0x0109` 256-bit modular multiplication coprocessor) + `SYS_KECCAK_PERMUTE`,
  - `0x100` (`P256VERIFY` / RIP-7212) → `SYS_UINT256_MODMUL` (`0x0109`),
  - L1 transaction sender `secp256k1` ECDSA signature verification (`ecdsa_verify_prehashed_with_hints`, 6D GLV-LLL + EIP-2 low-`s` + `keccak256(pubkey)[12..32] == caller`).

## Workloads

1. **`eth_transfers_5tx`**: 5 EIP-1559 ETH value transfers (`105,000` EVM gas) + coinbase priority fees + basefee burn + pre/post Keccak state root.
2. **`erc20_defi_8tx`**: 6 Solidity-layout ERC-20 `transfer(address,uint256)` calls (`KECCAK256` mapping slot derivation, `SLOAD`, checked balance transfer, `SSTORE`, `LOG3 Transfer`), 1 EVM contract calling precompiles `0x02` (`SHA256`) and `0x01` (`ECRECOVER`) via `STATICCALL`, and 1 native ETH transfer — proved across **Single-Shot 120-bit ZK**, **Multi-Segment Continuations (`SegmentedZkTree` + `CommittedRom`)**, **Bare-Metal RV64 Tree Recursion (`ContinuationRecursiveZk`)**, and **Post-Quantum Binary-Field EVM Settlement Compression (`EvmSettlementBundle`, `< 128 KiB` calldata)**.
3. **`l1_signed_block_4tx`**: Full L1 stateless block where every transaction's `secp256k1` ECDSA signature is verified inside the guest prior to `revm` execution.

## Build & Run

```bash
# 1. Build the bare-metal RV64IMAC revm guest ELF
cd benchmarks/revm_block/guest && cargo build --release && cd ../../..

# 2. Run the full benchmark suite (single-shot + continuations + recursion + PQ EVM compression)
RUSTFLAGS="-C target-cpu=native" cargo run --release --manifest-path benchmarks/revm_block/host/Cargo.toml

# Fast single-shot-only run (skipping continuation recursion):
RUSTFLAGS="-C target-cpu=native" cargo run --release --manifest-path benchmarks/revm_block/host/Cargo.toml -- --skip-recursion
```
