# MagnetarVM Post-Quantum Binary-Field EVM Verifier

Pure binary-field (`GF(2^128)` / `GF(2^256)`) + `Keccak-256` on-chain settlement contracts (`Solidity 0.8.24` / Yul) for verifying **MagnetarVM** 120-bit Zero-Knowledge proofs on Ethereum L1 and EVM-compatible L2s.

- **Zero Elliptic Curves / Zero BN254 / Zero Trusted Setup**: All BN254 Groth16 pairings (`0x06`/`0x07`/`0x08`) and 253-bit scalar truncations (`MASK_253`) have been completely eliminated.
- **Profile A (Strict >128-Bit Grover Post-Quantum)**:
  - Quadratic binary tower $\mathbb{F}_{2^{256}} = \mathbb{F}_{2^{128}}[Y]/(Y^2 + Y + X^{127})$ over $\mathbb{F}_{2^{128}} = \mathbb{F}_2[X]/(X^{128} + X^7 + X^2 + X + 1)$,
  - Correlated-coset Lin–Chung–Han Additive Reed–Solomon BaseFold (`LOG_INV_RATE = 7` / Rate `1/128`, `numQueries = 35`, `powBits = 24`) achieving **`35 * log2(32/3) + 24/2 = 131.53 > 128` bits Grover post-quantum soundness** (`143.53` bits classical) under the unconditional BCIKS20 Johnson bound,
  - Holographic `8 + 8` sub-column Plonk + Zero-Table 32-bit Frobenius Ring-Switching + Commit-Free Fused Dual-GKR Copy-Permutation Grand-Product under a single universal `vkRoot`,
  - **`116.31 KiB` (`119,104` B) `< 128 KiB`** calldata proof size (strictly below Ethereum's 128 KiB P2P transaction gossip limit), `~535 ms` single-CPU compression time, and `< 24 KiB` EIP-170 runtime bytecode,
  - Machine-checked **Lean 4.32.2** formal proofs (`formal/MagnetarFormal/EvmVerifier.lean`, `0 sorry`, `0` custom axioms, `0 native_decide`).

## Full 256-Bit Statement Binding

```text
statementHash = SHA-256("magnetar-evm-pq-v2" || romDigest || initialRamDigest || publicOutputsDigest)
```

Matches `magnetar_sdk::evm::EvmPublicStatement::statement_hash()` byte-for-byte with zero bit truncation.

## Testing with Foundry

```bash
cd contracts
forge build --sizes
forge test --gas-report -vvv
```
