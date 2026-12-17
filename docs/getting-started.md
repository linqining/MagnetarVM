# Getting Started with MagnetarVM

This guide walks you from a clean checkout to proving and verifying your first 120-bit Zero-Knowledge RV64IM guest program in ~5 minutes.

## 1. Prerequisites

- **Rust toolchain** (1.80+ recommended): install via [rustup.rs](https://rustup.rs/).
- **Rust standard library sources** (for compiling pure uncompressed RV64IM `core`/`alloc` without 16-bit RVC instructions):
  ```bash
  rustup component add rust-src
  ```
- **Hardware acceleration** (recommended): pass `RUSTFLAGS="-C target-cpu=native"` when building or running the host prover to enable hardware `PCLMULQDQ` / `PMULL` carry-less multiplication and `SHA-NI` / ARMv8 SHA-2 extensions.

## 2. Verify Your Local Build

From the repository root:

```bash
RUSTFLAGS="-C target-cpu=native" cargo test --workspace --offline
```

## 3. Scaffold a Project with `cargo-magnetar`

You can either run the checked-in template at [`templates/starter/`](../templates/starter/README.md) or scaffold a new project:

```bash
cargo run --release -p cargo-magnetar -- new my-zk-app
cd my-zk-app
```

This creates:
- `guest/` — a `#![no_std]` RV64IM binary using `magnetar-guest`.
- `host/` — a Rust host binary using `magnetar-sdk`.

## 4. Build the Guest & Run the Host

```bash
# Compile guest to RV64IM (no compressed instructions)
cargo run --release -p cargo-magnetar -- build --manifest-path guest/Cargo.toml

# Execute, generate a 120-bit ZK proof, and verify it
RUSTFLAGS="-C target-cpu=native" cargo run --release --manifest-path host/Cargo.toml
```

## 5. Prove, Verify & Profile Directly from the CLI

```bash
# Profile virtual cycles by opcode category and .symtab function
cargo run --release -p cargo-magnetar -- profile --elf path/to/guest.elf

# Generate a 120-bit ZK proof and save both proof and verifying key
cargo run --release -p cargo-magnetar -- prove \
  --elf path/to/guest.elf \
  --stdin-hex 68656c6c6f \
  --zk \
  --out proof.bin \
  --vk-out vk.bin

# Verify the proof offline
cargo run --release -p cargo-magnetar -- verify --proof proof.bin --vk vk.bin
```

## Next Steps

- Learn how the guest runtime, allocator, and precompiles work in the [Guest Development Guide](guest-guide.md).
- Explore the host proving modes (single-shot vs. segmented continuations, Non-ZK vs. 120-bit ZK) in the [Host SDK Reference](sdk-reference.md).
