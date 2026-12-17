# MagnetarVM Starter Template

A minimal end-to-end **MagnetarVM** application demonstrating:
- A `no_std` RISC-V (`RV64IM`) guest using `magnetar-guest` (`io::read_bytes`, `precompile::sha256`, `io::commit_digest`).
- A host prover & verifier using `magnetar-sdk` (`ProverClient`, `StdinBuilder`, 120-bit ZK proof generation and verification).

## Quickstart

```bash
# 1. Ensure rust-src is installed (once, for building pure uncompressed RV64IM core/alloc)
rustup component add rust-src

# 2. Build the guest ELF
cargo run --release -p cargo-magnetar -- build --manifest-path guest/Cargo.toml

# 3. Execute, prove (120-bit ZK), and verify from the host
RUSTFLAGS="-C target-cpu=native" cargo run --release --manifest-path host/Cargo.toml
```

Or scaffold a brand new project anywhere with the CLI:

```bash
cargo run --release -p cargo-magnetar -- new my-zk-app
```
