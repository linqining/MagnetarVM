# MagnetarVM Website

Static, zero-build-step landing page featuring:
- Interactive Stage A & Stage B benchmark explorer (real measurements vs. Stwo, SP1 v5, and RISC Zero)
- Live Browser WASM Verifier powered by `crates/magnetar-verifier-wasm` (`assets/magnetar_verifier.wasm`, 275 KiB) verifying a real 120-bit ZK `rollup-batch` proof in-browser
- 5-minute quickstart and showcase gallery

## Local Preview

```bash
python3 -m http.server 8000 --directory website
# Open http://localhost:8000
```

## Rebuilding WASM & Proof Fixture

```bash
# 1. Rebuild 275 KiB browser WASM verifier
cargo build -p magnetar-verifier-wasm --target wasm32-unknown-unknown --release
cp target/wasm32-unknown-unknown/release/magnetar_verifier_wasm.wasm website/assets/magnetar_verifier.wasm

# 2. Regenerate the 120-bit ZK rollup-batch fixture
cargo run --release -p cargo-magnetar -- build --manifest-path examples/apps/rollup-batch/guest/Cargo.toml
RUSTFLAGS="-C target-cpu=native" cargo run --release --manifest-path examples/apps/rollup-batch/host/Cargo.toml -- --export-wasm-fixture website/assets
```
