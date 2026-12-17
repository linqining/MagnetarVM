# MagnetarVM Documentation

Welcome to the **MagnetarVM** documentation hub. MagnetarVM is a high-performance, 120-bit Zero-Knowledge **RV64IM** zkVM built over `GF(2^128)` with MosaicPCS, Ligerito Reed-Solomon PCS, Twist & Shout memory checking, GKR precompiles, and full self-referential ZK recursion / IVC.

## Contents

| Guide | Description |
| :--- | :--- |
| [Getting Started](getting-started.md) | Prerequisites, `cargo-magnetar` CLI, and a 5-minute end-to-end SHA-256 proof tutorial |
| [Architecture](architecture.md) | Cryptographic stack, Harvard RV64IM execution model, 120-bit ZK, continuations, and recursion |
| [Guest Development Guide](guest-guide.md) | Writing `no_std` RV64IM guests with `magnetar-guest`, memory map, precompiles, and profiling |
| [Host SDK Reference](sdk-reference.md) | `ProverClient`, `StdinBuilder`, `PublicOutputs`, `ProofBundle`, ZK & segmented proving |
| [Syscall & ABI Specification](syscall-abi.md) | Complete register conventions, `ecall` numbers, DMA precompiles, and `SYS_COMMIT` semantics |
| [Security & Audit Scope](security-and-audit.md) | 120-bit UDR assumptions, F-1..F-5 boundary defenses, EVM outer wrapper, and audit checklist |

## Quick Links

- Starter template: [`templates/starter/`](../templates/starter/README.md)
- Main README: [English](../README.md) · [简体中文](../README.zh-CN.md)
- Security & Threat Model: [`SECURITY.md`](../SECURITY.md)
- Contributing Guide: [`CONTRIBUTING.md`](../CONTRIBUTING.md)
