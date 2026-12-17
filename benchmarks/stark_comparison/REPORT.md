# MagnetarVM vs STARK Performance Comparison Report (Stage A + Stage B)

> Generated: 2026-12-17 00:39 | Branch: `bench/stark-comparison` | Source CSV: [`results/stage_a.csv`](file:///Users/mac/projects/MagnetarVM/benchmarks/stark_comparison/results/stage_a.csv) + [`results/stage_b.csv`](file:///Users/mac/projects/MagnetarVM/benchmarks/stark_comparison/results/stage_b.csv)

## 1. Hardware & Software Environment

- **Host**: Apple M3 Pro | **RAM**: 36 GiB | **OS**: Darwin 27.0.1 (arm64) (all Stage A & Stage B binaries verified `arm64` native)
- **MagnetarVM**: [`bench_stark_suite.rs`](file:///Users/mac/projects/MagnetarVM/crates/magnetar-fast/examples/bench_stark_suite.rs) (RV64IM, `GF(2^128)` Ligerito/MosaicPCS + GKR/Twist/Shout, SHA-256 Merkle, `RUSTFLAGS="-C target-cpu=native"`)
- **Stwo Circle STARK (Stage A)**: upstream v2.3.0 (`/Users/mac/projects/stwo`, unmodified) linked from [`stwo_bench`](file:///Users/mac/projects/MagnetarVM/benchmarks/stark_comparison/stwo_bench/src/main.rs) (`M31`, Blake2s Merkle, `nightly-2026-01-15`, `prover` + `parallel`)
- **SP1 v5.2.4 (Stage B)**: [`sp1_bench`](file:///Users/mac/projects/MagnetarVM/benchmarks/stark_comparison/sp1_bench/host/src/main.rs) (`ProverClient::builder().cpu().build()`, BabyBear Poseidon2 STARK, `core` & `compressed`, RV32IM `+succinct`)
- **RISC Zero v3.2.0 (Stage B)**: [`risc0_bench`](file:///Users/mac/projects/MagnetarVM/benchmarks/stark_comparison/risc0_bench/host/src/main.rs) (`LocalProver` CPU-only without Metal GPU, BabyBear Poseidon2 STARK, `composite` & `succinct`, RV32IM)
- **Memory measurement**: Every `(system, workload, scale, mode, threads)` point runs in an isolated `arch -arm64` subprocess wrapped by `/usr/bin/time -l`, capturing exact `maximum resident set size` (`ru_maxrss`).

## 2. Fairness & Parameter Alignment

1. **Security Level & RS Rate**:
   - MagnetarVM targets **120-bit** provable proximity-gap soundness ($1/4$ RS rate, $Q=182$, both `none` and `zk` modes).
   - Stwo runs under `default_96b` (`pow_bits=26`, blowup=2, `queries=70` -> 96-bit) and `aligned_120b` (`pow_bits=20`, blowup=4, `queries=50` -> 120-bit).
   - SP1 v5.2.4 (`core`/`compressed`) and RISC Zero v3.2.0 (`composite`/`succinct`) use their standard production BabyBear Poseidon2 STARK settings (~100-bit security, both CPU-only with identical 12 threads).
2. **Identical Guest Computation Across zkVMs (Stage B)**:
   - MagnetarVM (`RV64IM`), SP1 (`RV32IM`), and RISC Zero (`RV32IM`) execute the **exact same Rust iteration counts** (`param`) and verify identical `sha256_precompile` (`0xba7816bf`), `keccak_precompile` (`0xf1258f7940e1dde7`), `fibonacci`, `erc20-mixed-block`, `stream-copy`, `hot-cell-inc`, and `hint_commit_zk` outputs. Native precompiles are used for SHA-256 and Keccak across all three zkVMs.
3. **Stwo v2.3.0 Poseidon Note**:
   - Upstream Stwo v2.3.0 marks `poseidon/mod.rs` tests `#[ignore = "AIRs with constraint degree >= 2 are not supported yet in the lifted protocol."]`; therefore `poseidon` is omitted from Stwo while `blake2s` and `wide_fibonacci` are verified end-to-end.

## 3. Cross-zkVM Head-to-Head Summary (12-Core Apple M3 Pro CPU Only)

| Workload | MagnetarVM (none / zk) | SP1 v5.2.4 Core (vs Mag-ZK) | RISC Zero v3.2.0 Composite (vs Mag-ZK) | Proof Size (Mag-ZK / SP1 / R0) |
| --- | --- | --- | --- | --- |
| 1,024 SHA-256 blocks | 671.4 (none) / 780.8 (zk) ms | 21501.9 ms (27.5x vs Mag-ZK) / 4532.98 MiB | 34065.7 ms (43.6x vs Mag-ZK) / 1821.92 MiB | 587 / 5541 / 250 KiB |
| 256 Keccak-f[1600] perms | 1003.8 (none) / 823.0 (zk) ms | 10732.2 ms (13.0x vs Mag-ZK) / 3735.36 MiB | 91018.7 ms (110.6x vs Mag-ZK) / 4021.88 MiB | 588 / 5650 / 479 KiB |
| Fibonacci (209,708 iters) | 1068.2 (none) / 1054.6 (zk) ms | 36978.6 ms (35.1x vs Mag-ZK) / 5848.48 MiB | 202993.7 ms (192.5x vs Mag-ZK) / 6508.72 MiB | 601 / 6080 / 788 KiB |
| ERC-20 Mixed Block (2,336 tx) | 96.9 (none) / 96.9 (zk) ms | 8713.6 ms (89.9x vs Mag-ZK) / 6164.91 MiB | 21788.1 ms (224.8x vs Mag-ZK) / 2375.98 MiB | 476 / 1757 / 250 KiB |
| Stream Copy (7,274 words) | 85.9 (none) / 97.4 (zk) ms | 7590.6 ms (78.0x vs Mag-ZK) / 6241.33 MiB | 23360.4 ms (240.0x vs Mag-ZK) / 2377.22 MiB | 479 / 1757 / 250 KiB |
| Hot Cell Increment (13,094 ops) | 78.5 (none) / 92.2 (zk) ms | 7907.7 ms (85.8x vs Mag-ZK) / 4716.97 MiB | 24068.2 ms (261.2x vs Mag-ZK) / 2374.22 MiB | 481 / 1757 / 250 KiB |
| Minimal Hint + Commit Baseline | 8.9 ms / 12.31 MiB | 6040.3 ms (676.7x vs Mag-ZK) / 5135.69 MiB | 3064.7 ms (343.3x vs Mag-ZK) / 319.66 MiB | 226 / 1757 / 204 KiB |

## 4. Tier 1 — Polynomial Commitment Scheme (PCS): Ligerito (`GF(2^128)`) vs Stwo Circle PCS (`M31`)

| Witness Size | System | Config / Mode | Security | Commit (ms) | Total Prove (ms) | Verify (ms) | Proof Size | Peak RSS (MiB) | Throughput |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 MiB | magnetar | ZK=none | 120-bit | 2.56 | 4.47 | 0.53 | 181.8 KiB (186,128 B) | 11.45 | 223.74 MiB/s |
| 1 MiB | magnetar | ZK=zk | 120-bit | 3.27 | 6.91 | 0.49 | 232.7 KiB (238,312 B) | 11.17 | 144.76 MiB/s |
| 1 MiB | stwo | FRI-blowup=2 | 96-bit | 2.61 | 1482.26 | 1.05 | 98.9 KiB (101,312 B) | 16.64 | 0.67 MiB/s |
| 1 MiB | stwo | FRI-blowup=4 | 120-bit | 5.85 | 115.00 | 1.75 | 95.7 KiB (98,000 B) | 31.22 | 8.70 MiB/s |
| 4 MiB | magnetar | ZK=none | 120-bit | 17.48 | 23.19 | 0.38 | 229.6 KiB (235,088 B) | 32.64 | 172.51 MiB/s |
| 4 MiB | magnetar | ZK=zk | 120-bit | 8.03 | 11.88 | 0.69 | 288.3 KiB (295,240 B) | 34.11 | 336.66 MiB/s |
| 4 MiB | stwo | FRI-blowup=2 | 96-bit | 10.17 | 451.21 | 1.43 | 143.8 KiB (147,264 B) | 55.88 | 8.87 MiB/s |
| 4 MiB | stwo | FRI-blowup=4 | 120-bit | 20.11 | 152.16 | 1.15 | 126.2 KiB (129,280 B) | 108.33 | 26.29 MiB/s |
| 16 MiB | magnetar | ZK=none | 120-bit | 27.08 | 33.80 | 0.54 | 277.7 KiB (284,400 B) | 114.88 | 473.31 MiB/s |
| 16 MiB | magnetar | ZK=zk | 120-bit | 23.76 | 38.40 | 0.95 | 362.4 KiB (371,072 B) | 121.12 | 416.71 MiB/s |
| 16 MiB | stwo | FRI-blowup=2 | 96-bit | 43.28 | 983.02 | 1.64 | 194.7 KiB (199,376 B) | 219.58 | 16.28 MiB/s |
| 16 MiB | stwo | FRI-blowup=4 | 120-bit | 61.39 | 378.63 | 1.36 | 170.4 KiB (174,528 B) | 441.62 | 42.26 MiB/s |
| 64 MiB | magnetar | ZK=none | 120-bit | 115.30 | 133.76 | 0.83 | 334.8 KiB (342,864 B) | 441.72 | 478.47 MiB/s |
| 64 MiB | magnetar | ZK=zk | 120-bit | 108.90 | 135.76 | 1.02 | 401.3 KiB (410,928 B) | 463.84 | 471.43 MiB/s |
| 64 MiB | stwo | FRI-blowup=2 | 96-bit | 164.51 | 958.58 | 2.03 | 254.3 KiB (260,416 B) | 891.81 | 66.77 MiB/s |
| 64 MiB | stwo | FRI-blowup=4 | 120-bit | 270.21 | 1306.74 | 2.61 | 218.3 KiB (223,504 B) | 1619.17 | 48.98 MiB/s |

## 5. Tier 2 — Bitwise Hash Proofs: Magnetar vs SP1 vs RISC Zero vs Stwo `blake2s`

| System | Workload | Scale | Config / Mode | Security | Commit (ms) | Total Prove (ms) | Verify (ms) | Proof Size | Peak RSS (MiB) | Executed Cycles | Throughput |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| stwo | blake2s | 256 instances | blowup=2 | 96-bit | — | 2222.20 | 6.28 | 965.2 KiB (988,416 B) | 607.22 | — | 115.20 inst/s |
| stwo | blake2s | 256 instances | blowup=4 | 120-bit | — | 1706.99 | 4.61 | 735.7 KiB (753,360 B) | 1053.62 | — | 149.97 inst/s |
| stwo | blake2s | 1,024 instances | blowup=2 | 96-bit | — | 2707.79 | 5.79 | 966.1 KiB (989,264 B) | 670.83 | — | 378.17 inst/s |
| stwo | blake2s | 1,024 instances | blowup=4 | 120-bit | — | 1597.68 | 4.96 | 734.5 KiB (752,144 B) | 1182.88 | — | 640.93 inst/s |
| stwo | blake2s | 4,096 instances | blowup=2 | 96-bit | — | 3385.46 | 5.42 | 965.1 KiB (988,256 B) | 931.33 | — | 1209.88 inst/s |
| stwo | blake2s | 4,096 instances | blowup=4 | 120-bit | — | 2450.62 | 4.54 | 738.5 KiB (756,240 B) | 1489.66 | — | 1671.41 inst/s |
| magnetar | keccak_precompile | 16 perms | zk=none | 120-bit | 1.30 | 92.84 | 12.77 | 204.3 KiB (209,236 B) | 207.47 | — | 172.33 perms/s |
| magnetar | keccak_precompile | 16 perms | zk=zk | 120-bit | 2.43 | 117.83 | 16.77 | 468.7 KiB (479,932 B) | 214.48 | — | 135.79 perms/s |
| sp1 | keccak_precompile | 16 perms | core | 100-bit | — | 8108.45 | 529.66 | 5.52 MiB (5,785,689 B) | 2991.38 | 5,583 | 1.97 perms/s |
| risc0 | keccak_precompile | 16 perms | composite | 100-bit | — | 57265.19 | 21.06 | 434.0 KiB (444,459 B) | 3258.50 | 65,536 | 0.28 perms/s |
| magnetar | keccak_precompile | 64 perms | zk=none | 120-bit | 4.49 | 270.40 | 15.60 | 244.4 KiB (250,276 B) | 315.20 | — | 236.68 perms/s |
| magnetar | keccak_precompile | 64 perms | zk=zk | 120-bit | 5.60 | 246.17 | 15.62 | 518.7 KiB (531,180 B) | 341.94 | — | 259.98 perms/s |
| sp1 | keccak_precompile | 64 perms | core | 100-bit | — | 9350.17 | 537.30 | 5.52 MiB (5,785,689 B) | 3431.14 | 6,159 | 6.84 perms/s |
| risc0 | keccak_precompile | 64 perms | composite | 100-bit | — | 94075.27 | 22.27 | 456.5 KiB (467,499 B) | 3977.39 | 131,072 | 0.68 perms/s |
| magnetar | keccak_precompile | 256 perms | zk=none | 120-bit | 41.87 | 1003.80 | 11.14 | 311.1 KiB (318,580 B) | 474.80 | — | 255.03 perms/s |
| magnetar | keccak_precompile | 256 perms | zk=zk | 120-bit | 30.03 | 823.01 | 17.72 | 588.9 KiB (602,988 B) | 490.42 | — | 311.05 perms/s |
| sp1 | keccak_precompile | 256 perms | core | 100-bit | — | 10732.17 | 559.32 | 5.52 MiB (5,785,689 B) | 3735.36 | 8,463 | 23.85 perms/s |
| risc0 | keccak_precompile | 256 perms | composite | 100-bit | — | 91018.75 | 23.05 | 479.9 KiB (491,435 B) | 4021.88 | 524,288 | 2.81 perms/s |
| magnetar | sha256_precompile | 64 blocks | zk=none | 120-bit | 0.90 | 106.83 | 9.64 | 205.0 KiB (209,908 B) | 143.03 | — | 599.10 blocks/s |
| magnetar | sha256_precompile | 64 blocks | zk=zk | 120-bit | 2.36 | 99.44 | 13.64 | 483.3 KiB (494,916 B) | 144.28 | — | 643.63 blocks/s |
| sp1 | sha256_precompile | 64 blocks | core | 100-bit | — | 15444.15 | 399.06 | 5.41 MiB (5,674,589 B) | 3123.06 | 10,408 | 4.14 blocks/s |
| risc0 | sha256_precompile | 64 blocks | composite | 100-bit | — | 7165.32 | 10.63 | 216.1 KiB (221,326 B) | 613.73 | 65,536 | 8.93 blocks/s |
| magnetar | sha256_precompile | 256 blocks | zk=none | 120-bit | 4.80 | 239.99 | 10.81 | 244.4 KiB (250,308 B) | 182.25 | — | 1066.72 blocks/s |
| magnetar | sha256_precompile | 256 blocks | zk=zk | 120-bit | 3.69 | 258.11 | 14.11 | 521.0 KiB (533,468 B) | 199.50 | — | 991.82 blocks/s |
| sp1 | sha256_precompile | 256 blocks | core | 100-bit | — | 18280.20 | 579.37 | 5.41 MiB (5,674,589 B) | 2590.52 | 25,384 | 14.00 blocks/s |
| risc0 | sha256_precompile | 256 blocks | composite | 100-bit | — | 13274.92 | 11.53 | 238.6 KiB (244,366 B) | 1216.92 | 131,072 | 19.28 blocks/s |
| magnetar | sha256_precompile | 1,024 blocks | zk=none | 120-bit | 15.94 | 671.38 | 9.93 | 311.6 KiB (319,028 B) | 307.95 | — | 1525.21 blocks/s |
| magnetar | sha256_precompile | 1,024 blocks | zk=zk | 120-bit | 13.63 | 780.78 | 14.92 | 587.4 KiB (601,468 B) | 324.44 | — | 1311.51 blocks/s |
| sp1 | sha256_precompile | 1,024 blocks | core | 100-bit | — | 21501.94 | 390.95 | 5.41 MiB (5,674,589 B) | 4532.98 | 85,288 | 47.62 blocks/s |
| risc0 | sha256_precompile | 1,024 blocks | composite | 100-bit | — | 34065.66 | 13.03 | 250.1 KiB (256,078 B) | 1821.92 | 262,144 | 30.06 blocks/s |

*Note: Stwo `prove_blake`, SP1 `prove`, and RISC Zero `prove_with_opts` bundle commitment inside `Total Prove` (`Commit` shows `—`).*

## 6. Tier 2 — Arithmetic / Transition Benchmarks: zkVMs (`fibonacci`) vs Stwo `wide_fibonacci` AIR

| Scale | System | Workload | Config / Mode | Security | Commit (ms) | Total Prove (ms) | Verify (ms) | Proof Size | Peak RSS (MiB) | Executed Cycles | Throughput |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 65,536 cycles | magnetar | fibonacci | zk=none | 120-bit | 12.26 | 91.62 | 1.02 | 282.8 KiB (289,542 B) | 93.89 | — | 0.7149 Mcyc/s |
| 65,536 cycles | magnetar | fibonacci | zk=zk | 120-bit | 18.98 | 123.52 | 3.25 | 477.5 KiB (488,910 B) | 94.23 | — | 0.5303 Mcyc/s |
| 65,536 cycles | sp1 | fibonacci | core | 100-bit | — | 10112.81 | 138.14 | 1.72 MiB (1,799,812 B) | 3895.98 | 136,294 | 0.0065 Mcyc/s |
| 65,536 cycles | risc0 | fibonacci | composite | 100-bit | — | 23854.29 | 12.13 | 250.1 KiB (256,078 B) | 2374.56 | 262,144 | 0.0027 Mcyc/s |
| 65,536 steps | stwo | wide_fibonacci | blowup=2 | 96-bit | 2.57 | 132.26 | 1.04 | 67.5 KiB (69,088 B) | 7.05 | — | 0.4955 Mstep/s |
| 65,536 steps | stwo | wide_fibonacci | blowup=4 | 120-bit | 1.56 | 115.17 | 0.61 | 61.2 KiB (62,624 B) | 7.86 | — | 0.5690 Mstep/s |
| 262,144 cycles | magnetar | fibonacci | zk=none | 120-bit | 54.88 | 287.71 | 1.39 | 327.2 KiB (335,014 B) | 347.03 | — | 0.9110 Mcyc/s |
| 262,144 cycles | magnetar | fibonacci | zk=zk | 120-bit | 79.26 | 318.52 | 3.81 | 543.9 KiB (556,918 B) | 358.53 | — | 0.8229 Mcyc/s |
| 262,144 cycles | sp1 | fibonacci | core | 100-bit | — | 24409.33 | 135.10 | 1.79 MiB (1,875,844 B) | 4975.17 | 529,514 | 0.0107 Mcyc/s |
| 262,144 cycles | risc0 | fibonacci | composite | 100-bit | — | 108156.03 | 13.76 | 275.0 KiB (281,550 B) | 5751.52 | 1,048,576 | 0.0024 Mcyc/s |
| 262,144 steps | stwo | wide_fibonacci | blowup=2 | 96-bit | 4.06 | 410.50 | 0.85 | 94.6 KiB (96,912 B) | 11.09 | — | 0.6386 Mstep/s |
| 262,144 steps | stwo | wide_fibonacci | blowup=4 | 120-bit | 5.38 | 91.54 | 0.80 | 86.0 KiB (88,096 B) | 13.97 | — | 2.8636 Mstep/s |
| 1,048,576 cycles | magnetar | fibonacci | zk=none | 120-bit | 201.50 | 1068.21 | 1.39 | 401.1 KiB (410,758 B) | 1378.34 | — | 0.9816 Mcyc/s |
| 1,048,576 cycles | magnetar | fibonacci | zk=zk | 120-bit | 192.72 | 1054.59 | 3.89 | 601.5 KiB (615,894 B) | 1426.83 | — | 0.9943 Mcyc/s |
| 1,048,576 cycles | sp1 | fibonacci | core | 100-bit | — | 36978.64 | 404.19 | 5.94 MiB (6,225,925 B) | 5848.48 | 2,102,374 | 0.0284 Mcyc/s |
| 1,048,576 cycles | risc0 | fibonacci | composite | 100-bit | — | 202993.71 | 36.53 | 788.2 KiB (807,098 B) | 6508.72 | 2,228,224 | 0.0052 Mcyc/s |
| 1,048,576 steps | stwo | wide_fibonacci | blowup=2 | 96-bit | 21.43 | 317.68 | 1.12 | 128.1 KiB (131,200 B) | 24.28 | — | 3.3007 Mstep/s |
| 1,048,576 steps | stwo | wide_fibonacci | blowup=4 | 120-bit | 24.16 | 111.67 | 1.05 | 110.8 KiB (113,424 B) | 37.66 | — | 9.3902 Mstep/s |

## 7. Tier 3 — General-Purpose zkVM End-to-End Comparison (MagnetarVM vs SP1 vs RISC Zero)

| System | Workload | Scale | Mode | Security | Commit (ms) | Total Prove (ms) | Verify (ms) | Proof Size | Peak RSS (MiB) | Executed Cycles | Throughput |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| magnetar | erc20-mixed-block | 65,536 cycles | none | 120-bit | 11.74 | 96.95 | 1.25 | 283.0 KiB (289,798 B) | 102.55 | 65,536 | 0.6748 Mcyc/s |
| magnetar | erc20-mixed-block | 65,536 cycles | zk | 120-bit | 12.74 | 96.93 | 3.23 | 476.1 KiB (487,502 B) | 103.64 | 65,536 | 0.6749 Mcyc/s |
| sp1 | erc20-mixed-block | 65,536 cycles | compressed | 100-bit | — | 16127.83 | 66.41 | 1.25 MiB (1,315,562 B) | 5906.97 | 137,891 | 0.0041 Mcyc/s |
| sp1 | erc20-mixed-block | 65,536 cycles | core | 100-bit | — | 8713.55 | 133.73 | 1.72 MiB (1,799,812 B) | 6164.91 | 137,891 | 0.0075 Mcyc/s |
| risc0 | erc20-mixed-block | 65,536 cycles | composite | 100-bit | — | 21788.12 | 11.59 | 250.1 KiB (256,078 B) | 2375.98 | 262,144 | 0.0030 Mcyc/s |
| risc0 | erc20-mixed-block | 65,536 cycles | succinct | 100-bit | — | 34605.65 | 11.34 | 218.1 KiB (223,290 B) | 2438.48 | 262,144 | 0.0019 Mcyc/s |
| magnetar | hint_commit_zk | 32 cycles | zk | 120-bit | 0.25 | 8.93 | 2.43 | 226.2 KiB (231,622 B) | 12.31 | 32 | 0.0036 Mcyc/s |
| sp1 | hint_commit_zk | 32 cycles | core | 100-bit | — | 6040.27 | 141.21 | 1.72 MiB (1,799,812 B) | 5135.69 | 5,365 | 0.0000 Mcyc/s |
| risc0 | hint_commit_zk | 32 cycles | composite | 100-bit | — | 3064.66 | 10.13 | 204.8 KiB (209,678 B) | 319.66 | 32,768 | 0.0000 Mcyc/s |
| magnetar | hot-cell-inc | 65,536 cycles | none | 120-bit | 10.76 | 78.50 | 0.99 | 283.2 KiB (290,022 B) | 91.17 | 65,536 | 0.8344 Mcyc/s |
| magnetar | hot-cell-inc | 65,536 cycles | zk | 120-bit | 11.93 | 92.15 | 3.15 | 481.5 KiB (493,070 B) | 93.61 | 65,536 | 0.7108 Mcyc/s |
| sp1 | hot-cell-inc | 65,536 cycles | core | 100-bit | — | 7907.67 | 141.72 | 1.72 MiB (1,799,812 B) | 4716.97 | 123,112 | 0.0083 Mcyc/s |
| risc0 | hot-cell-inc | 65,536 cycles | composite | 100-bit | — | 24068.19 | 12.46 | 250.1 KiB (256,078 B) | 2374.22 | 262,144 | 0.0027 Mcyc/s |
| magnetar | stream-copy | 65,536 cycles | none | 120-bit | 10.62 | 85.91 | 2.09 | 283.0 KiB (289,766 B) | 100.27 | 65,536 | 0.7621 Mcyc/s |
| magnetar | stream-copy | 65,536 cycles | zk | 120-bit | 12.73 | 97.36 | 3.95 | 480.0 KiB (491,502 B) | 100.70 | 65,536 | 0.6725 Mcyc/s |
| sp1 | stream-copy | 65,536 cycles | core | 100-bit | — | 7590.57 | 138.55 | 1.72 MiB (1,799,812 B) | 6241.33 | 152,190 | 0.0086 Mcyc/s |
| risc0 | stream-copy | 65,536 cycles | composite | 100-bit | — | 23360.44 | 13.24 | 250.1 KiB (256,078 B) | 2377.22 | 262,144 | 0.0028 Mcyc/s |

## 8. Multi-Thread Scaling (Stage A: 6 P-Cores vs 12 Total Cores)

| System | Workload | Scale | Config | 6 Threads | 12 Threads | Speedup (12 vs 6) | Peak RSS (6 -> 12) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| magnetar | ligerito | 16 MiB | 120b / zk=none | 37.47 ms | 33.80 ms | 1.11x | 114.06 -> 114.88 MiB |
| magnetar | ligerito | 16 MiB | 120b / zk=zk | 40.57 ms | 38.40 ms | 1.06x | 120.38 -> 121.12 MiB |
| stwo | circle_pcs | 16 MiB | 96b / zk=none | 985.95 ms | 983.02 ms | 1.00x | 218.80 -> 219.58 MiB |
| stwo | circle_pcs | 16 MiB | 120b / zk=none | 342.52 ms | 378.63 ms | 0.90x | 435.83 -> 441.62 MiB |
| magnetar | sha256_precompile | 256 blocks | 120b / zk=none | 224.26 ms | 239.99 ms | 0.93x | 125.41 -> 182.25 MiB |
| magnetar | sha256_precompile | 256 blocks | 120b / zk=zk | 203.66 ms | 258.11 ms | 0.79x | 145.75 -> 199.50 MiB |
| stwo | blake2s | 1024 instances | 96b / zk=none | 3223.11 ms | 2707.79 ms | 1.19x | 668.77 -> 670.83 MiB |
| stwo | blake2s | 1024 instances | 120b / zk=none | 2325.83 ms | 1597.68 ms | 1.46x | 1171.98 -> 1182.88 MiB |
| magnetar | fibonacci | 262144 cycles | 120b / zk=none | 299.68 ms | 287.71 ms | 1.04x | 343.78 -> 347.03 MiB |
| stwo | wide_fibonacci | 262144 steps | 120b / zk=none | 85.63 ms | 91.54 ms | 0.94x | 13.45 -> 13.97 MiB |
| magnetar | erc20-mixed-block | 65536 cycles | 120b / zk=none | 101.57 ms | 96.95 ms | 1.05x | 97.14 -> 102.55 MiB |
| magnetar | erc20-mixed-block | 65536 cycles | 120b / zk=zk | 130.81 ms | 96.93 ms | 1.35x | 99.56 -> 103.64 MiB |

## 9. Key Takeaways

- **Pure PCS vs FRI (Tier 1)**: MagnetarVM's binary-field Ligerito PCS proves 64 MiB at 120-bit security in ~134–136 ms (vs 1307 ms for Stwo Circle PCS at matched rate $1/4$) with ~3.5x lower isolated RSS.
- **Full zkVM vs BabyBear STARK zkVMs (Stage B)**: Look at `Proof Size`, `Peak RSS`, and `Total Prove` across MagnetarVM (`none` & `zk`), SP1 `core`/`compressed`, and RISC Zero `composite`/`succinct` directly in Sections 3, 5, 6, and 7 above.
- **Precompiles**: All three zkVMs leverage custom SHA-256 / Keccak constraints/precompiles, exposing the tradeoff between Magnetar's sumcheck+GKR binary circuit vs SP1/RISC Zero's AIR chip architecture.
