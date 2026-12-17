#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
STARK_DIR="$ROOT_DIR/benchmarks/stark_comparison"
STWO_BENCH_DIR="$STARK_DIR/stwo_bench"
RESULTS_DIR="$STARK_DIR/results"
OUT_CSV="$RESULTS_DIR/stage_a.csv"
TMP_OUT="$(mktemp)"
TMP_TIME="$(mktemp)"
trap 'rm -f "$TMP_OUT" "$TMP_TIME"' EXIT

mkdir -p "$RESULTS_DIR"

echo "[Stage A] Building MagnetarVM bench_stark_suite (release, target-cpu=native)..."
(cd "$ROOT_DIR" && RUSTFLAGS="-C target-cpu=native" cargo build --release -p magnetar-fast --example bench_stark_suite --offline)

echo "[Stage A] Building Stwo stwo_bench (release, target-cpu=native, opt-level=3)..."
(cd "$STWO_BENCH_DIR" && RUSTFLAGS="-C target-cpu=native -C opt-level=3" cargo +nightly-2026-01-15 build --release --offline)

MAGNETAR_BIN="$ROOT_DIR/target/release/examples/bench_stark_suite"
STWO_BIN="$STWO_BENCH_DIR/target/release/stwo_bench"

echo "system,tier,workload,scale,units,hash,security_bits,zk_mode,threads,commit_ms,prove_ms,verify_ms,proof_bytes,peak_rss_mib,throughput_unit,throughput_val" > "$OUT_CSV"

# Runs one isolated benchmark subprocess wrapped in `/usr/bin/time -l`, extracting the exact
# OS-reported `maximum resident set size` (bytes -> MiB) and writing field 14 cleanly.
run_isolated() {
    local threads="$1"
    shift
    echo "  -> threads=$threads $*"
    : > "$TMP_OUT"
    : > "$TMP_TIME"
    RAYON_NUM_THREADS="$threads" /usr/bin/time -l "$@" --threads "$threads" --no-header >"$TMP_OUT" 2>"$TMP_TIME"
    local max_rss_bytes
    max_rss_bytes=$(awk '/maximum resident set size/{print $1; exit}' "$TMP_TIME")
    if [[ -z "${max_rss_bytes:-}" ]]; then
        echo "ERROR: Failed to parse maximum resident set size from /usr/bin/time -l for: $*" >&2
        cat "$TMP_TIME" >&2
        exit 1
    fi
    python3 - "$TMP_OUT" "$max_rss_bytes" >> "$OUT_CSV" <<'PY'
import sys
out_path, rss_bytes = sys.argv[1], int(sys.argv[2])
rss_mib = rss_bytes / (1024.0 * 1024.0)
with open(out_path) as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        cols = line.split(",")
        if len(cols) != 16:
            raise SystemExit(f"Unexpected CSV column count ({len(cols)}): {line}")
        cols[13] = f"{rss_mib:.2f}"
        print(",".join(cols))
PY
}

echo "[Stage A] Running full matrix @ 12 threads..."

# Tier 1: PCS (1, 4, 16, 64 MiB)
for mib in 1 4 16 64; do
    for zk in none zk; do
        run_isolated 12 "$MAGNETAR_BIN" --suite pcs --workload ligerito --scale "$mib" --zk-mode "$zk"
    done
    for cfg in default_96b aligned_120b; do
        run_isolated 12 "$STWO_BIN" --suite pcs --workload circle_pcs --scale "$mib" --config "$cfg"
    done
done

# Tier 2: Bitwise Hash
for blocks in 64 256 1024; do
    for zk in none zk; do
        run_isolated 12 "$MAGNETAR_BIN" --suite hash --workload sha256_precompile --scale "$blocks" --zk-mode "$zk"
    done
done

for perms in 16 64 256; do
    for zk in none zk; do
        run_isolated 12 "$MAGNETAR_BIN" --suite hash --workload keccak_precompile --scale "$perms" --zk-mode "$zk"
    done
done

for inst in 256 1024 4096; do
    for cfg in default_96b aligned_120b; do
        run_isolated 12 "$STWO_BIN" --suite blake --workload blake2s --scale "$inst" --config "$cfg"
    done
done

# Tier 2: Arithmetic (Fibonacci)
for steps in 65536 262144 1048576; do
    for zk in none zk; do
        run_isolated 12 "$MAGNETAR_BIN" --suite vm --workload fibonacci --scale "$steps" --zk-mode "$zk"
    done
    for cfg in default_96b aligned_120b; do
        run_isolated 12 "$STWO_BIN" --suite fib --workload wide_fibonacci --scale "$steps" --config "$cfg"
    done
done

# Tier 3: MagnetarVM Full zkVM Baseline (ready for Stage B SP1 / RISC Zero)
for wl in erc20-mixed-block stream-copy hot-cell-inc; do
    for zk in none zk; do
        run_isolated 12 "$MAGNETAR_BIN" --suite vm --workload "$wl" --scale 65536 --zk-mode "$zk"
    done
done
run_isolated 12 "$MAGNETAR_BIN" --suite vm --workload hint_commit_zk --zk-mode zk

echo "[Stage A] Running 6-thread P-core scaling subset..."
for zk in none zk; do
    run_isolated 6 "$MAGNETAR_BIN" --suite pcs --workload ligerito --scale 16 --zk-mode "$zk"
    run_isolated 6 "$MAGNETAR_BIN" --suite hash --workload sha256_precompile --scale 256 --zk-mode "$zk"
    run_isolated 6 "$MAGNETAR_BIN" --suite vm --workload fibonacci --scale 262144 --zk-mode "$zk"
    run_isolated 6 "$MAGNETAR_BIN" --suite vm --workload erc20-mixed-block --scale 65536 --zk-mode "$zk"
done
for cfg in default_96b aligned_120b; do
    run_isolated 6 "$STWO_BIN" --suite pcs --workload circle_pcs --scale 16 --config "$cfg"
    run_isolated 6 "$STWO_BIN" --suite blake --workload blake2s --scale 1024 --config "$cfg"
    run_isolated 6 "$STWO_BIN" --suite fib --workload wide_fibonacci --scale 262144 --config "$cfg"
done

echo "[Stage A] Done. CSV written to: $OUT_CSV"
