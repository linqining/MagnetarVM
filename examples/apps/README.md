# MagnetarVM Showcase Applications

Real-world end-to-end applications demonstrating **MagnetarVM**'s 120-bit Zero-Knowledge RV64IM proving, ~100 MiB memory footprint, and accelerated cryptographic precompiles:

| App | Use Case | Key Features Demonstrated |
| :--- | :--- | :--- |
| [`zk-credential/`](zk-credential/README.md) | Client-side private age & Merkle membership credential | Private `SYS_HINT` witness, `precompile::sha256` Merkle path + nullifier, age threshold (`>= 18`), 120-bit ZK proof |
| [`rollup-batch/`](rollup-batch/README.md) | Lightweight token rollup batch state transition | Batch transfer validation, balance conservation, pre/post state root commitment, 120-bit ZK proof & WASM verifier fixture export |

## Running Any Demo

```bash
# 1. Build the pure uncompressed RV64IM guest ELF
cargo run --release -p cargo-magnetar -- build --manifest-path examples/apps/zk-credential/guest/Cargo.toml

# 2. Run the host prover & verifier
RUSTFLAGS="-C target-cpu=native" cargo run --release --manifest-path examples/apps/zk-credential/host/Cargo.toml
```
