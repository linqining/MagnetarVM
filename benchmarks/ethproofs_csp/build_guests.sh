#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
GUEST_DIR="$SCRIPT_DIR/guests"

cd "$GUEST_DIR"
cargo build --release --offline --target riscv64imac-unknown-none-elf

OUT_DIR="$GUEST_DIR/target/riscv64imac-unknown-none-elf/release"
echo "=== Built Ethproofs CSP RV64IMAC Guest ELFs ==="
for name in sha256 keccak blake3 ecdsa_secp256k1 ecdsa_p256 poseidon poseidon2; do
  bin="$OUT_DIR/$name"
  if [[ ! -f "$bin" ]]; then
    echo "MISSING ELF: $bin" >&2
    exit 1
  fi
  sz=$(wc -c < "$bin" | tr -d ' ')
  printf "  %-18s %8s bytes\n" "$name" "$sz"
done
