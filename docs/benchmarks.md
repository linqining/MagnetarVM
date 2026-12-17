# Benchmarks & Comparison Methodology

Every performance figure reported in the MagnetarVM repository and website comes directly from reproducible benchmark harnesses committed in the tree.

---

## 1. Benchmark Harnesses & How to Run Them

### Native Prover & ZK Overhead (`bench_magnetar`)
Measures single-node proving time, statement-only verification time, proof size, and stage breakdowns across all 5 core workloads (`erc20-mixed-block`, `sha256-mix`, `fibonacci`, `stream-copy`, `hot-cell-inc`):

```bash
# Side-by-side Non-ZK vs 120-bit ZK at 2^16 cycles (6 threads)
RAYON_NUM_THREADS=6 RUSTFLAGS="-C target-cpu=native" \
  cargo run --release -p magnetar-fast --example bench_magnetar --offline -- 16 all compare

# Large 2^22 cycles (4,194,304 cycles) with exact OS RSS measurement
/usr/bin/time -l env RUSTFLAGS="-C target-cpu=native" \
  cargo run --release -p magnetar-fast --example bench_magnetar --offline -- 22 erc20
```

### Recursion & Precompile Speedup (`bench_recursion`)
Benchmarks `SYS_GF128_DOT16` vs scalar `SYS_GF128_MUL`, `wrap_leaf`, `wrap_leaf_zk`, and `step_ivc` (requires building the bare-metal verifier ELF first):

```bash
bash crates/magnetar-recursion-guest/build-elf.sh
RUSTFLAGS="-C target-cpu=native" \
  cargo run --release -p magnetar-fast --example bench_recursion --offline -- --mode all --ivc-leaves 2
```

### Cross-System STARK & zkVM Suite (`benchmarks/stark_comparison/`)
Compares **MagnetarVM** head-to-head against **Stwo v2.3.0**, **SP1 v5.2.4**, and **RISC Zero v3.2.0** on identical CPU-only hardware using `/usr/bin/time -l` per isolated subprocess:

```bash
bash benchmarks/stark_comparison/run_stage_a.sh   # Stage A: Magnetar vs Stwo Circle STARK
bash benchmarks/stark_comparison/run_stage_b.sh   # Stage B: Magnetar vs SP1 v5 & RISC Zero v3
python3 benchmarks/stark_comparison/render_report.py
```

Raw CSV outputs live in [`benchmarks/stark_comparison/results/stage_a.csv`](../benchmarks/stark_comparison/results/stage_a.csv) and [`stage_b.csv`](../benchmarks/stark_comparison/results/stage_b.csv), with full methodology notes in [`REPORT.md`](../benchmarks/stark_comparison/REPORT.md).

---

## 2. Fairness Methodology

1. **Isolated Subprocesses**: Every data point executes in its own fresh process so memory allocators and thread pools never share resident pages; `/usr/bin/time -l` (macOS) captures true OS `maximum resident set size`.
2. **Exact Same Guest Workloads (Stage B)**: SP1, RISC Zero, and MagnetarVM execute identical iteration counts (`209,708` Fibonacci steps, `1,024` SHA-256 blocks, `256` Keccak-f[1600] permutations, `2,336` ERC-20 mixed transitions, etc.) using each zkVM's native SHA-256/Keccak precompiles.
3. **CPU-Only Parity**: On Apple Silicon M3 Pro (12 CPU threads), all three systems run in CPU-only mode (`SP1 ProverClient::builder().cpu()`, `RISC Zero LocalProver` CPU-only) to avoid mixing CPU and Metal/CUDA GPU results.
4. **Security Alignment**: MagnetarVM runs at **120-bit** UDR security (`Q = 182`, `inv_rate = 4`, SHA-256); Stwo Stage A includes both `default_96b` and `aligned_120b` (`blowup = 4`, `pow_bits = 20`); SP1/RISC Zero run at their default ~100-bit configurations.

---

## 3. Summary Results (Apple M3 Pro, 12 Threads)

### Stage B: General-Purpose zkVMs (120-bit ZK Magnetar vs SP1 v5.2.4 & RISC Zero v3.2.0)

| Workload | MagnetarVM ZK (120b) | SP1 v5.2.4 `core` | RISC Zero v3.2.0 `composite` | Peak RSS (Mag / SP1 / R0) |
| :--- | ---: | ---: | ---: | :--- |
| `erc20-mixed-block` (65K cyc) | **96.9 ms** | 8,713.6 ms (89.9x) | 21,788.1 ms (224.8x) | **104 MiB** / 6,165 MiB / 2,376 MiB |
| `fibonacci` (65K cyc) | **123.5 ms** | 10,112.8 ms (81.9x) | 23,854.3 ms (193.1x) | **94 MiB** / 3,896 MiB / 2,375 MiB |
| `fibonacci` (1M cyc) | **1,054.6 ms** | 36,978.6 ms (35.1x) | 202,993.7 ms (192.5x) | **1,427 MiB** / 5,848 MiB / 6,509 MiB |
| `sha256_precompile` (1,024 blk) | **780.8 ms** | 21,501.9 ms (27.5x) | 34,065.7 ms (43.6x) | **324 MiB** / 4,533 MiB / 1,822 MiB |
| `keccak_precompile` (256 perm) | **823.0 ms** | 10,732.2 ms (13.0x) | 91,018.7 ms (110.6x) | **490 MiB** / 3,735 MiB / 4,022 MiB |
| `hint_commit_zk` (1 hint+commit) | **8.9 ms** | 6,040.3 ms (676.7x) | 3,064.7 ms (343.3x) | **12 MiB** / 5,136 MiB / 320 MiB |
