# Contributing to MagnetarVM

Thank you for your interest in contributing to MagnetarVM!

## Workspace Overview

- `crates/magnetar-spec`: RV64I/M/A/C/F/D instruction codec, syscall ABI, `ProgramImage`, and `MachineConfig`.
- `crates/magnetar-fast`: Core prover, statement-only verifier, 120-bit ZK layer, continuations, ELF64 loader, cycle profiler, and recursive prover orchestrator.
- `crates/magnetar-verifier-guest`: Zero-dependency `#![no_std]` recursive verifier library (`nonzk` and `zk` features).
- `crates/magnetar-recursion-guest`: Bare-metal `riscv64i-unknown-none-elf` recursive verifier binaries (`magnetar-recursion-guest` and `magnetar-recursion-zk-guest`), excluded from the default host workspace and built via `crates/magnetar-recursion-guest/build-elf.sh`.
- `crates/magnetar-guest`: `#![no_std]` guest runtime crate (`entrypoint!`, `io::read`, `io::commit`, allocator, precompile helpers).
- `crates/magnetar-sdk`: High-level host SDK (`ProverClient`, `StdinBuilder`, `PublicOutputs`, single/segmented/ZK prove & verify).
- `crates/cargo-magnetar`: CLI tool (`cargo magnetar new / build / prove / verify / profile`).

## Development Prerequisites

- Rust toolchain (`rustup`, stable 1.85+ with `rust-src` component for `build-std` when rebuilding bare-metal recursion ELFs).
- Optional RISC-V target for guest applications: `rustup target add riscv64imac-unknown-none-elf` (or `riscv64i-unknown-none-elf` custom JSON spec for `magnetar-recursion-guest`).

## Building & Testing

```bash
# 1. Build both bare-metal recursive verifier ELFs (nonzk + zk)
bash crates/magnetar-recursion-guest/build-elf.sh

# 2. Check workspace & examples with zero warnings
RUSTFLAGS="-C target-cpu=native" cargo check --workspace --examples

# 3. Run the full workspace test suite
RUSTFLAGS="-C target-cpu=native" cargo test --workspace

# 4. Run formatting & lint checks
cargo fmt --all -- --check
cargo clippy --workspace --all-targets
```

## Pull Request Guidelines

1. **Zero warnings & clean formatting**: Ensure `cargo fmt --all -- --check` and `cargo check --workspace --examples` produce 0 warnings.
2. **Preserve 120-bit soundness & host/guest parity**: Any change to transcript absorption order, R1CS row order, wire encoding, or Ligerito/MosaicPCS parameters must be mirrored in both `magnetar-fast` and `magnetar-verifier-guest`, and verified with `full_verify_parity` and `recursive_vm`.
3. **Respect the `128 KiB` ROM ceiling**: Changes to `magnetar-verifier-guest` must keep both bare-metal ELFs in `magnetar-recursion-guest` at `.text <= 131,072` bytes (`rom_addr_bits <= 16`).
4. **Add tamper / negative tests**: New cryptographic constraints or syscalls should include at least one adversarial tamper test proving invalid witnesses are rejected.

## Licensing

By contributing, you agree that your contributions will be dual-licensed under the [MIT License](LICENSE-MIT) and the [Apache License, Version 2.0](LICENSE-APACHE).
