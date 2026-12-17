# Host SDK Reference (`magnetar-sdk`)

`magnetar-sdk` provides a single ergonomic host API for loading ELF64 binaries, executing dry runs, profiling cycles, generating transparent or 120-bit ZK proofs (single-shot or segmented), and verifying serialized proof bundles.

## Core Types

### `ProverClient`

| Method | Description |
| :--- | :--- |
| `ProverClient::new()` | Create a local CPU prover/verifier client |
| `setup_elf(&elf_bytes)` | Load an RV64IM ELF with default 8 MiB sparse RAM (`ram_addr_bits = 20`), returning `(ProvingKey, VerifyingKey)` |
| `setup_elf_with_ram_bits(&elf_bytes, bits)` | Load an ELF with custom sparse RAM width (`4..=28`, multiple of 4) |
| `setup_program(&program, &config, bits, ram)` | Setup directly from an in-memory `ProgramImage` |
| `execute(&pk, &stdin)` | Fast dry-run execution returning `ExecutionSummary` (`public_outputs`, `executed_cycles`, `log_cycles`) |
| `profile(&pk, max_cycles)` | Produce a `CycleProfile` broken down by opcode category and `.symtab` function symbols |
| `prove(&pk, &stdin)` | Return a fluent `ProveBuilder` |
| `verify(&vk, &bundle)` | Cryptographically verify any `ProofBundle` variant and its `public_outputs` |

### `ProveBuilder`

Configure proving mode before calling `.run()`:

```rust
// Transparent single-shot proof
let proof = client.prove(&pk, &stdin).run()?;

// 120-bit Zero-Knowledge single-shot proof (OS entropy)
let zk_proof = client.prove(&pk, &stdin).zk().run()?;

// 120-bit Zero-Knowledge multi-segment continuation proof (2^16 cycles/segment)
let seg_proof = client
    .prove(&pk, &stdin)
    .zk()
    .segment_log_cycles(16)
    .max_segments(256)
    .run()?;
```

Available builder modifiers:
- `.zk()` — enable 120-bit Zero-Knowledge witness & opening masking.
- `.seed([u8; 32])` — deterministic RNG seed for reproducible ZK tests/benchmarks.
- `.max_cycles(usize)` — override single-shot cycle limit (default `2^22`).
- `.segment_log_cycles(usize)` — switch to fixed-window parallel continuations (`2^N` cycles per segment).
- `.max_segments(usize)` — override maximum segment count (default `1024`).

### `StdinBuilder` & `PublicOutputs`

- `StdinBuilder`: `write_u64`, `write_u32`, `write_u128`, `write_bytes`, `write_fixed`, `write_serialize` (bincode).
- `PublicOutputs`: `as_bytes() -> &[u8; 32]`, `as_u64s() -> [u64; 4]`, `matches_sha256_of(&[u8]) -> bool`.

### Serialization (`ProofBundle` & `VerifyingKey`)

Both `ProofBundle` and `VerifyingKey` serialize cleanly with `to_bytes()` / `from_bytes()` (`bincode`). `VerifyingKey::from_bytes` automatically re-validates both the ROM digest and initial sparse RAM digest upon deserialization.
