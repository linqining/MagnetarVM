# Syscall & ABI Specification

MagnetarVM follows the standard RISC-V `ecall` convention: the syscall number is passed in `a7` (`x17`), arguments in `a0..a3` (`x10..x13`), and return values in `a0` (`x10`) (and `a1` for 128-bit returns).

All constants are defined in [`crates/magnetar-spec/src/syscall.rs`](../crates/magnetar-spec/src/syscall.rs) and wrapped safely in [`crates/magnetar-guest/src/syscall.rs`](../crates/magnetar-guest/src/syscall.rs).

## Syscall Table

| Syscall | `a7` (`x17`) | Arguments | Return / Effect |
| :--- | :---: | :--- | :--- |
| `SYS_EXIT` | `93` | `a0`: exit code | Halts execution cleanly (transitions to `halt_mpc`). Non-zero exit codes or `ebreak` trap execution. |
| `SYS_HINT` | `1000` | — | Pops and returns the next private `u64` word from the host `HintTape` in `a0`. |
| `SYS_HINT_LEN` | `1002` | — | Returns the number of unread `u64` words remaining in `HintTape` in `a0`. |
| `SYS_COMMIT` | `1003` | `a0`: `digest_ptr` (`*const [u8; 32]`, 8-byte aligned in RAM) | Reads 4 × `u64` words from `*digest_ptr` into public output virtual registers `x36..x39`, cryptographically bound to the proof. |
| `SYS_SHA256_COMPRESS` | `0x0101` (257) | `a0`: `state_ptr` (`*mut [u32; 8]`), `a1`: `block_ptr` (`*const [u32; 16]`) | Runs one SHA-256 compression round in-place on `*state_ptr` via the GKR SHA-256 precompile. Both pointers must be 8-byte aligned in RAM. |
| `SYS_KECCAK_PERMUTE` | `0x0102` (258) | `a0`: `state_ptr` (`*mut [u64; 25]`) | Runs `Keccak-f[1600]` in-place on `*state_ptr` via the GKR Keccak precompile. Pointer must be 8-byte aligned in RAM. |
| `SYS_GF128_MUL` | `0x0103` (259) | `a0`: `a_lo`, `a1`: `a_hi`, `a2`: `b_lo`, `a3`: `b_hi` | Computes `a * b` in `GF(2^128)` (`x^128 + x^7 + x^2 + x + 1`), returning `(lo, hi)` in `(a0, a1)`. |
| `SYS_GF128_DOT16` | `0x0104` (260) | `a0`: `a_ptr` (`*const [u128; 16]`), `a1`: `b_ptr` (`*const [u128; 16]`) | Computes `sum_{i=0..15} a[i] * b[i]` in `GF(2^128)`, returning `(lo, hi)` in `(a0, a1)`. Both pointers must be 8-byte aligned in RAM. |

## Alignment & Safety Rules

1. **8-byte DMA alignment**: All pointer arguments to `SYS_SHA256_COMPRESS`, `SYS_KECCAK_PERMUTE`, and `SYS_GF128_DOT16` must be 8-byte aligned and lie strictly within the configured sparse RAM window `[ram_base, ram_base + 8 * 2^ram_addr_bits)`.
2. **Non-overlapping DMA**: For `SYS_SHA256_COMPRESS`, `state_ptr` (32 bytes) and `block_ptr` (64 bytes) should not overlap.
3. **Public Output Binding**: Only the final values of `x36..x39` set by `SYS_COMMIT` are revealed in 120-bit ZK proofs; all other registers (`x1..x35`, `x40..x63`) and RAM contents remain hidden.
