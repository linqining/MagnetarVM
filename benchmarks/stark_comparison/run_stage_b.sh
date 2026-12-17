#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
STARK_DIR="$ROOT_DIR/benchmarks/stark_comparison"
SP1_DIR="$STARK_DIR/sp1_bench"
R0_DIR="$STARK_DIR/risc0_bench"
RESULTS_DIR="$STARK_DIR/results"
OUT_CSV="$RESULTS_DIR/stage_b.csv"
CYCLES_LOG="$RESULTS_DIR/stage_b_cycles.log"

mkdir -p "$RESULTS_DIR"

echo "[Stage B] Verifying sp1_bench (arm64, release, offline)..."
(cd "$SP1_DIR" && arch -arm64 env RUSTFLAGS="-C target-cpu=native" cargo build --release --offline)

echo "[Stage B] Verifying risc0_bench (arm64, release, offline)..."
(cd "$R0_DIR" && arch -arm64 env RUSTFLAGS="-C target-cpu=native" cargo build --release --offline)

SP1_BIN="$SP1_DIR/target/release/sp1_bench"
R0_BIN="$R0_DIR/target/release/risc0_bench"

echo "system,tier,workload,scale,units,hash,security_bits,zk_mode,threads,commit_ms,prove_ms,verify_ms,proof_bytes,peak_rss_mib,throughput_unit,throughput_val" > "$OUT_CSV"
: > "$CYCLES_LOG"

run_isolated() {
    local threads="$1"
    shift
    echo "  -> threads=$threads $*"
    python3 - "$threads" "$OUT_CSV" "$CYCLES_LOG" "$@" <<'PY'
import os
import re
import subprocess
import sys

threads = sys.argv[1]
out_csv = sys.argv[2]
cycles_log = sys.argv[3]
cmd = sys.argv[4:] + ["--threads", threads, "--no-header"]

env = os.environ.copy()
env["RAYON_NUM_THREADS"] = threads

try:
    res = subprocess.run(
        ["arch", "-arm64", "/usr/bin/time", "-l", *cmd],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
except subprocess.TimeoutExpired as exc:
    raise SystemExit(f"TIMEOUT (>300s) for command: {' '.join(cmd)}\nstderr={exc.stderr}")

if res.returncode != 0:
    raise SystemExit(
        f"FAILED (rc={res.returncode}) for command: {' '.join(cmd)}\nstdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    )

m = re.search(r"(\d+)\s+maximum resident set size", res.stderr)
if not m:
    raise SystemExit(f"Failed to parse maximum resident set size from /usr/bin/time -l:\n{res.stderr}")
rss_mib = int(m.group(1)) / (1024.0 * 1024.0)

cycle_lines = [ln.strip() for ln in res.stderr.splitlines() if ln.strip().startswith("CYCLES:")]
if cycle_lines:
    with open(cycles_log, "a") as cf:
        for ln in cycle_lines:
            cf.write(ln + "\n")

csv_lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
if not csv_lines:
    raise SystemExit(f"No CSV output produced by: {' '.join(cmd)}\nstderr:\n{res.stderr}")

with open(out_csv, "a") as f:
    for line in csv_lines:
        cols = line.split(",")
        if len(cols) != 16:
            raise SystemExit(f"Unexpected CSV column count ({len(cols)}): {line}")
        cols[13] = f"{rss_mib:.2f}"
        f.write(",".join(cols) + "\n")
PY
}

echo "[Stage B] Running SP1 v5.2.4 + RISC Zero v3.2.0 @ 12 threads..."

# Tier 2: Bitwise Hash Precompiles
for blocks in 64 256 1024; do
    run_isolated 12 "$SP1_BIN" --workload sha256_precompile --scale "$blocks" --mode core
    run_isolated 12 "$R0_BIN" --workload sha256_precompile --scale "$blocks" --mode composite
done

for perms in 16 64 256; do
    run_isolated 12 "$SP1_BIN" --workload keccak_precompile --scale "$perms" --mode core
    run_isolated 12 "$R0_BIN" --workload keccak_precompile --scale "$perms" --mode composite
done

# Tier 2: Arithmetic (Fibonacci matched iterations)
for cyc in 65536 262144 1048576; do
    run_isolated 12 "$SP1_BIN" --workload fibonacci --scale "$cyc" --mode core
    run_isolated 12 "$R0_BIN" --workload fibonacci --scale "$cyc" --mode composite
done

# Tier 3: Full General-Purpose zkVM Workloads
for wl in erc20-mixed-block stream-copy hot-cell-inc; do
    run_isolated 12 "$SP1_BIN" --workload "$wl" --scale 65536 --mode core
    run_isolated 12 "$R0_BIN" --workload "$wl" --scale 65536 --mode composite
done
run_isolated 12 "$SP1_BIN" --workload hint_commit_zk --scale 32 --mode core
run_isolated 12 "$R0_BIN" --workload hint_commit_zk --scale 32 --mode composite

# Tier 3: Recursion / Constant-Size Compressed Spot Check
run_isolated 12 "$SP1_BIN" --workload erc20-mixed-block --scale 65536 --mode compressed
run_isolated 12 "$R0_BIN" --workload erc20-mixed-block --scale 65536 --mode succinct

echo "[Stage B] Done. CSV written to: $OUT_CSV"
