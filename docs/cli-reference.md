# CLI Reference (`cargo-magnetar`)

`cargo-magnetar` is MagnetarVM's developer CLI for scaffolding guest/host applications, compiling pure uncompressed `RV64IM` ELFs, generating 120-bit ZK proofs, verifying bundles offline, and profiling execution hotspots.

Invoke either directly (`cargo-magnetar <CMD>`) or via Cargo (`cargo magnetar <CMD>`).

---

## Commands

### `new <DIR> [--name <PKG>]`
Scaffolds a complete `guest/` + `host/` workspace pre-configured with `riscv64im-unknown-none-elf.json`, `memory.x`, `magnetar-guest`, and `magnetar-sdk`:

```bash
cargo run --release -p cargo-magnetar -- new my-zk-app
```

### `build [--manifest-path <PATH>] [--offline]`
Compiles a guest crate to bare-metal pure uncompressed `RV64IM` (`RUSTC_BOOTSTRAP=1 cargo build -Z build-std=core,alloc -Z json-target-spec --release`), automatically isolating host `RUSTFLAGS` so native host flags (e.g., `-C target-cpu=native`) never leak into the RISC-V cross-compilation:

```bash
rustup component add rust-src   # one-time prerequisite
cargo run --release -p cargo-magnetar -- build --manifest-path guest/Cargo.toml
```

### `prove --elf <PATH> [OPTIONS]`
Executes an RV64IM ELF binary and writes a serialized `ProofBundle` (plus optional `VerifyingKey`):

| Flag | Default | Description |
| :--- | :---: | :--- |
| `--elf <PATH>` | *(required)* | Path to statically linked RV64IM ELF64 binary |
| `--stdin-hex <HEX>` | empty | Hex-encoded private byte slice (`len`-prefixed via `SYS_HINT`) |
| `--stdin-file <PATH>` | empty | Read private bytes from a local file (`len`-prefixed via `SYS_HINT`) |
| `--zk` | `false` | Enable 120-bit Zero-Knowledge (`ZkMode::Standard`) |
| `--segment-log <N>` | none (single-shot) | Enable parallel continuations with $2^N$ cycle windows |
| `--ram-bits <N>` | `20` (8 MiB) | Sparse RAM width (multiple of 4 in `4..=28`, up to 2 GiB) |
| `--max-cycles <N>` | `4194304` ($2^{22}$) | Max virtual cycle budget for single-shot proving |
| `--out <PATH>` | `proof.bin` | Output file path for serialized `ProofBundle` |
| `--vk-out <PATH>` | none | Optional output path for serialized `VerifyingKey` |

### `verify --proof <PATH> --vk <PATH>`
Verifies any `ProofBundle` (`Single`, `SingleZk`, `Segmented`, `SegmentedZk`) against a serialized `VerifyingKey` (re-validating ROM & initial RAM digests):

```bash
cargo run --release -p cargo-magnetar -- verify --proof proof.bin --vk vk.bin
```

### `profile --elf <PATH> [--ram-bits <N>] [--max-cycles <N>]`
Runs the cycle profiler (`profiler.rs`) and prints a breakdown of active vs padded cycles, sparse RAM footprint, opcode categories, and `.symtab` hot functions with estimated proving latencies.

---

## Reproducible Docker Image

Build and run `cargo-magnetar` inside the multi-stage container defined in [`Dockerfile`](../Dockerfile):

```bash
docker build -t magnetarvm:latest .
docker run --rm -v "$PWD":/work -w /work magnetarvm:latest profile --elf path/to/guest.elf
```
