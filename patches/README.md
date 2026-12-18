# MagnetarVM `[patch.crates-io]` Accelerated Crypto Patches

Drop-in `#![no_std]` Cargo patch crates that transparently route standard Rust cryptographic APIs to MagnetarVM's hardware-accelerated RISC-V precompile syscalls when compiled for `riscv64`:

| Crate | Version | Precompile Syscall | Notes |
|---|---|---|---|
| `patches/sha2` | `0.10.9` | `SYS_SHA256_COMPRESS (0x0101)` | `Sha256`, `Digest`, `compress256` |
| `patches/tiny-keccak` | `2.0.2` | `SYS_KECCAK_PERMUTE (0x0102)` | `Keccak`, `Sha3`, `Shake`, `keccakf` |
| `patches/blake3` | `1.5.5` | `SYS_BLAKE3_COMPRESS (0x0108)` | `Hasher`, `hash`, `keyed_hash`, `derive_key`, XOF |
| `patches/stwo` | `2.3.0` | `SYS_M31_MUL8 (0x010B)` | `M31`, `CM31`, `QM31` (`mul`, `mul_cm31`, `mul_m31`) Circle STARK verifier |

## Usage in Guest `Cargo.toml`

```toml
[patch.crates-io]
sha2 = { path = "../../patches/sha2" }
tiny-keccak = { path = "../../patches/tiny-keccak" }
blake3 = { path = "../../patches/blake3" }
```

On non-`riscv64` targets (e.g. `cargo test` on host), all three crates seamlessly run bit-exact reference fallbacks.
