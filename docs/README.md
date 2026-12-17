# MagnetarVM Documentation

Welcome to the **MagnetarVM** documentation hub. MagnetarVM is a high-performance, 120-bit Zero-Knowledge **RV64IM** zkVM built over `GF(2^128)` with MosaicPCS, Ligerito Reed-Solomon PCS, Twist & Shout memory checking, GKR precompiles, and full self-referential ZK recursion / IVC.

## Contents

### Overview & Commercial Value
| Guide | Description |
| :--- | :--- |
| [Getting Started](getting-started.md) | Prerequisites, `cargo-magnetar` CLI, and a 5-minute end-to-end SHA-256 proof tutorial |
| [Commercial Use Cases & Edge Economics](commercial-use-cases.md) | Client-side TCO economics, PII/GDPR compliance, dual settlement, and honest competitive trade-offs |
| [Roadmap & Milestones](roadmap.md) | Delivered milestones (`Phases 0–9` + `v0.1`) and Q1–Q4 production roadmap |

### Developer Guides
| Guide | Description |
| :--- | :--- |
| [Guest Development Guide](guest-guide.md) | Writing `no_std` RV64IM guests with `magnetar-guest`, memory map, precompiles, and profiling |
| [Host SDK Reference](sdk-reference.md) | `ProverClient`, `StdinBuilder`, `PublicOutputs`, `ProofBundle`, ZK & segmented proving |
| [CLI Reference (`cargo-magnetar`)](cli-reference.md) | Complete CLI commands (`new`, `build`, `prove`, `verify`, `profile`) and Docker usage |
| [Syscall & ABI Specification](syscall-abi.md) | Complete register conventions, `ecall` numbers, DMA precompiles, and `SYS_COMMIT` semantics |

### Protocol, Cryptography & Security
| Guide | Description |
| :--- | :--- |
| [System Architecture](architecture.md) | Harvard RV64IM execution model, cryptographic stack, continuations, and recursion overview |
| [Cryptography Deep-Dive](cryptography.md) | `GF(2^128)`, MosaicPCS, Ligerito PCS, Twist & Shout, Virtual Spartan, GKR bus, and 120-bit ZK |
| [Continuations, Recursion & IVC](continuations-and-recursion.md) | Fixed-window segments, `TAG_MEM_CONT` $O(1)$ RAM check, `WrapLeaf`, `MergeTwo`, and `StepIvc` |
| [Benchmarks & Comparison Methodology](benchmarks.md) | Reproducing `bench_magnetar`, `bench_recursion`, and Stage A/B comparisons vs Stwo / SP1 / RISC Zero |
| [Browser WASM & EVM Settlement](settlement-and-wasm.md) | Zero-dep `magnetar_verifier.wasm` JS C-ABI + `MagnetarVerifier.sol` BN254 settlement bridge |
| [Security & Audit Scope](security-and-audit.md) | 120-bit UDR assumptions, F-1..F-5 boundary defenses, EVM outer wrapper, and audit checklist |

## Quick Links

- Starter template: [`templates/starter/`](../templates/starter/README.md)
- Main README: [English](../README.md) · [简体中文](../README.zh-CN.md)
- Security & Threat Model: [`SECURITY.md`](../SECURITY.md)
- Contributing Guide: [`CONTRIBUTING.md`](../CONTRIBUTING.md)
