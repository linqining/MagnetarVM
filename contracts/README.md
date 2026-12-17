# MagnetarVM EVM Settlement Contracts

Solidity (`0.8.24`) settlement layer for verifying **MagnetarVM** 120-bit ZK proofs on Ethereum and EVM-compatible L2s via a BN254 Groth16 outer-SNARK wrapper.

## How Statement Binding Works

MagnetarVM's native proofs (`CommittedZkProof` / `StepIvcZk`) operate over `GF(2^128)` + SHA-256 (post-quantum, ~230–600 KiB, ~1–4 ms native verify). For compact L1 EVM settlement (~256 bytes, ~220k gas via EIP-196/197 precompiles `0x06`/`0x07`/`0x08`), an outer BN254 Groth16 circuit verifies the MagnetarVM verifier statement and exposes a single canonical 253-bit public input:

```text
publicInput = uint256(SHA-256("magnetar-evm-v1" || romDigest || initialRamDigest || publicOutputsDigest)) & ((1 << 253) - 1)
```

This matches `magnetar_sdk::evm::EvmPublicStatement::to_bn254_public_input()` byte-for-byte.

## Testing with Foundry

```bash
cd contracts
forge test -vvv
```
