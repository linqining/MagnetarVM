# ZK-Credential: Client-Side Private Age & Merkle Membership Proof

Demonstrates MagnetarVM's flagship **client-side privacy** workload: a user proves on their own laptop/device (~100 MiB RAM, sub-second 120-bit ZK proof) that:

1. They know a private identity record `(secret_key, birth_year, salt)`.
2. Its leaf hash `SHA-256(secret_key || birth_year || salt)` is a valid member of a public **Merkle tree** (verified via a private Merkle inclusion path).
3. They satisfy an age policy (`current_year - birth_year >= min_age`, e.g., `>= 18`).
4. They output a deterministic **nullifier** `SHA-256("nullifier" || secret_key || scope)` to prevent double-spending/Sybil reuse without revealing their identity or exact birth year.

The guest commits `SHA-256(merkle_root || nullifier || current_year || min_age)` via `SYS_COMMIT` (`x36..x39`).

## Build & Run

```bash
cargo run --release -p cargo-magnetar -- build --manifest-path examples/apps/zk-credential/guest/Cargo.toml
RUSTFLAGS="-C target-cpu=native" cargo run --release --manifest-path examples/apps/zk-credential/host/Cargo.toml
```
