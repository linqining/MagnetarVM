# Guest Development Guide

Guest programs are standard `#![no_std]` Rust binaries compiled to bare-metal `RV64IM` and linked with `magnetar-guest`.

## 1. Crate Setup

Add `magnetar-guest` to your guest `Cargo.toml`:

```toml
[dependencies]
magnetar-guest = { path = "../../crates/magnetar-guest" }

[profile.release]
opt-level = 3
lto = true
codegen-units = 1
panic = "abort"
```

Configure `.cargo/config.toml` to use the pure uncompressed `riscv64im-unknown-none-elf.json` target spec (which disables compressed `C` and atomic `A` extensions across both your crate and `core`/`alloc`) and apply `memory.x`:

```toml
[build]
target = "riscv64im-unknown-none-elf.json"

[target.'cfg(target_arch = "riscv64")']
rustflags = [
    "-C", "code-model=medium",
    "-C", "relocation-model=static",
    "-C", "link-arg=-Tmemory.x",
]
```

Build the guest with `cargo-magnetar build --manifest-path guest/Cargo.toml` (which runs `RUSTC_BOOTSTRAP=1 cargo build -Z build-std=core,alloc -Z json-target-spec --release`).

## 2. Entrypoint & Runtime (`rt` feature)

By default, `magnetar-guest` enables the `rt` feature on `target_arch = "riscv64"`, which provides:
- `_start`: initializes `__global_pointer$`, `_stack_top`, calls your `entrypoint!(main)` function, and exits via `SYS_EXIT(0)`.
- `#[global_allocator]`: an O(1) segregated-bin + bump allocator spanning `[_heap_start, _heap_end)`.
- `#[panic_handler]`: traps via `ebreak` so panicking guests never produce valid proofs.

```rust
#![no_std]
#![no_main]

extern crate alloc;
use magnetar_guest::{entrypoint, io, precompile};

entrypoint!(main);

fn main() {
    let input = io::read_bytes();
    let digest = precompile::sha256(&input);
    io::commit_digest(&digest);
}
```

## 3. Reading Private Inputs & Committing Public Outputs

All functions in `magnetar_guest::io` match `magnetar_sdk::StdinBuilder` and `PublicOutputs`:

| Guest (`magnetar_guest::io`) | Host (`magnetar_sdk`) | Wire Format |
| :--- | :--- | :--- |
| `read_u64()` | `stdin.write_u64(v)` | 1 `u64` word |
| `read_u32()` | `stdin.write_u32(v)` | 1 zero-extended `u64` word |
| `read_u128()` | `stdin.write_u128(v)` | 2 LE `u64` words `(lo, hi)` |
| `read_bytes() -> Vec<u8>` | `stdin.write_bytes(&b)` | `len: u64` + `ceil(len/8)` LE `u64` words |
| `read_fixed::<N>() -> [u8; N]` | `stdin.write_fixed(&b)` | `ceil(N/8)` LE `u64` words |
| `commit_digest(&[u8; 32])` | `PublicOutputs::as_bytes()` | 4 LE `u64` words in `x36..x39` |
| `commit_bytes(&[u8])` | `PublicOutputs::matches_sha256_of(&b)` | Commits `SHA-256(bytes)` via precompile |

## 4. Using Cryptographic Precompiles

Always prefer `magnetar_guest::precompile` over pure-Rust loops for hashing and binary-field math:

- `precompile::sha256(&[u8]) -> [u8; 32]` / `precompile::Sha256Hasher` (hardware-proven GKR SHA-256 compression)
- `precompile::keccak_f1600(&mut [u64; 25])` (GKR Keccak-f[1600] permutation)
- `precompile::gf128_mul(a: u128, b: u128) -> u128` (carry-less `GF(2^128)` multiplication)
- `precompile::gf128_dot16(a: &[u128; 16], b: &[u128; 16]) -> u128` (16-lane `GF(2^128)` inner product)

All precompile functions automatically fall back to exact software implementations on non-RISC-V hosts, so you can unit-test guest logic natively with `cargo test`.

## 5. Memory Map & `ram_addr_bits`

The default `memory.x` maps:
- **ROM**: `0x0002_0000`, `128 KiB` (`PF_R | PF_X`)
- **RAM**: `0x1000_0000`, `8 MiB` (`PF_R | PF_W`, matching `DEFAULT_RAM_ADDR_BITS = 20`)

If your guest needs more RAM (up to **2 GiB**), increase `LENGTH` in `memory.x` and pass the corresponding `ram_addr_bits` (`24` = 128 MiB, `28` = 2 GiB) to `ProverClient::setup_elf_with_ram_bits` or `--ram-bits`.
