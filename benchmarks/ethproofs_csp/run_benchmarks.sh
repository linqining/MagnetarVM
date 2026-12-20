#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
RES_DIR="$SCRIPT_DIR/results"
mkdir -p "$RES_DIR"

echo "==> Step 1: Building 7 RV64IMAC bare-metal guest ELFs"
bash "$SCRIPT_DIR/build_guests.sh"

echo "==> Step 2: Building bench_ethproofs_csp (release, target-cpu=native)"
cd "$ROOT_DIR"
RUSTFLAGS="-C target-cpu=native" cargo build --release -p magnetar-fast --example bench_ethproofs_csp --offline
BIN="$ROOT_DIR/target/release/examples/bench_ethproofs_csp"

echo "==> Step 3: Running timing suite (ZK, 12 threads)"
"$BIN" --target all --mode zk --threads 12 --runs 3 --json-out "$RES_DIR/zk_12t.json"

echo "==> Step 4: Running timing suite (ZK, 8 threads — M1 core count match)"
"$BIN" --target all --mode zk --threads 8 --runs 3 --json-out "$RES_DIR/zk_8t.json"

echo "==> Step 5: Running timing suite (Non-ZK reference, 12 threads)"
"$BIN" --target all --mode none --threads 12 --runs 3 --json-out "$RES_DIR/none_12t.json"

echo "==> Step 6: Measuring isolated Peak RSS via /usr/bin/time -l (ZK, 8 threads)"
RSS_CSV="$RES_DIR/rss_isolated_zk_8t.csv"
echo "target,size,max_rss_bytes,phys_footprint_bytes" > "$RSS_CSV"

measure_rss() {
  local target="$1" size="$2"
  local out
  out=$(/usr/bin/time -l "$BIN" --target "$target" --size "$size" --mode zk --threads 8 --mem-only 2>&1 >/dev/null)
  local rss phys
  rss=$(echo "$out" | awk '/maximum resident set size/ {print $1; exit}')
  phys=$(echo "$out" | awk '/peak memory footprint/ {print $1; exit}')
  echo "${target},${size},${rss:-0},${phys:-0}" >> "$RSS_CSV"
  printf "  %-18s size=%-4s rss=%9.2f MiB  phys=%9.2f MiB\n" \
    "$target" "$size" \
    "$(awk -v v="${rss:-0}" 'BEGIN {printf "%.2f", v/1048576}')" \
    "$(awk -v v="${phys:-0}" 'BEGIN {printf "%.2f", v/1048576}')"
}

for sz in 128 256 512 1024 2048; do
  measure_rss sha256 "$sz"
done
for sz in 128 256 512 1024 2048; do
  measure_rss keccak "$sz"
done
for sz in 128 256 512 1024 2048; do
  measure_rss blake3 "$sz"
done
measure_rss ecdsa_secp256k1 32
measure_rss ecdsa_p256 32
for sz in 2 4 8 12 16; do
  measure_rss poseidon "$sz"
done
for sz in 2 4 8 12 16; do
  measure_rss poseidon2 "$sz"
done

echo "==> Done! Results in $RES_DIR"
