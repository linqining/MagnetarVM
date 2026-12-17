# Rollup-Batch: Lightweight Token Rollup State Transition

Demonstrates a verifiable **token rollup state transition** in MagnetarVM:

1. Reads an initial account balance table (`N` accounts) and a batch of `M` transfers `(from, to, amount)` from private `SYS_HINT` inputs.
2. Computes `pre_state_root = SHA-256(balances_before)` via `precompile::sha256`.
3. Validates every transfer (`from < N`, `to < N`, `balances[from] >= amount`, overflow-safe addition) and applies it.
4. Verifies total supply conservation (`sum(balances_after) == sum(balances_before)`).
5. Computes `post_state_root = SHA-256(balances_after)` and commits `SHA-256(pre_state_root || post_state_root || tx_count)` via `SYS_COMMIT`.

## Build & Run

```bash
cargo run --release -p cargo-magnetar -- build --manifest-path examples/apps/rollup-batch/guest/Cargo.toml
RUSTFLAGS="-C target-cpu=native" cargo run --release --manifest-path examples/apps/rollup-batch/host/Cargo.toml
```

To also export a browser-verifiable 120-bit ZK fixture for `magnetar-verifier-wasm`:

```bash
RUSTFLAGS="-C target-cpu=native" cargo run --release --manifest-path examples/apps/rollup-batch/host/Cargo.toml -- --export-wasm-fixture website/assets
```
