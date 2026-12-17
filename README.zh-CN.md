# MagnetarVM

基于二进制扩域 `GF(2^128)` 与标准 SHA-256 的高速抗量子 RV64IM zkVM，忠实实现 **Magnetar**（[papers/magnetar-2026-2423.pdf](papers/magnetar-2026-2423.pdf)）Construction 1–3，完整支持密码学预编译、$O(1)$ 边界多段 Continuation、自指树状递归 / IVC 以及 120-bit 零知识层（`ZkMode::Standard`）。

> 英文版请见 [README.md](README.md) · 安全策略请见 [SECURITY.md](SECURITY.md) · 详细文档请见 [docs/README.md](docs/README.md)

## 目录结构

- `crates/magnetar-fast`：Magnetar Construction 1–3 核心证明器、纯声明验证器、多段续传、递归编排与 120-bit 零知识层：
  - **PCS 与密码学原语**：`field.rs`（ARM64 NEON `vmull_p64` / x86_64 `PCLMULQDQ` + 便携标量回退的 `GF(2^128)` 算术、延迟归约点积与 sum-check 累加、原地零分配折叠 `fold_lsb_in_place`）、`merkle.rs`（ARMv8 `vsha256*` / x86_64 `SHA-NI` 硬件加速 Merkle 树与域分离剪枝证明）、`ntt.rs` & `ligerito.rs`（缓存分块加法 NTT + Multilinear Ligerito PCS & ZK-Ligerito，`inv_rate = 4`、`Q = 182` 次查询、规范配置绑定）、`mosaic.rs`（MosaicPCS + Diamond–Posen Ring Switching，全局单承诺 `cm_G` 与单次打开）。
  - **RV64IM CPU、内存与分析工具**：`rv64i.rs` & `virtual_spartan.rs`（完整 47 条 RV64I + RV64M 指令预处理、2-uop `JALR`、严格对齐与陷阱隔离、56 B/cyc SoA 执行器、Dual SIMD R1CS 与 Construction 2 Virtual Spartan）、`twist_shout.rs` & `router.rs`（线性时间稀疏-转-稠密 `BinaryTwist`、批处理 `BinaryShout`、Frobenius One-Hot 碰撞检查、Shift/Store `BinaryRouter`）、`sparse_ram.rs`（4 KiB 分页稀疏 RAM，最高支持 28-bit / 2 GiB）、`elf.rs`（零依赖 RISC-V ELF64 加载器）、`profiler.rs`（周期/指令/RAM/符号热点分析器）。
  - **GKR 总线与协处理器**：`bus.rs`（特征 2 `GF(2^128)` GKR 累乘总线）、`muldiv.rs`（原生 13 指令 RV64M 协处理器）、`precompile/{mod,sha256,keccak,gf128}.rs`（`SYS_SHA256_COMPRESS`、`SYS_KECCAK_PERMUTE`、`SYS_GF128_MUL` 与批处理 `SYS_GF128_DOT16` 比特级 R1CS 协处理器）。
  - **多段续传与自指递归**：`mem_cont.rs`（跨段 $O(1)$ 边界离线内存校验 `TAG_MEM_CONT`，支持 Non-ZK 与 120-bit ZK）、`continuation.rs`（并行固定窗口 `prove_segmented` / `verify_segmented` 与全段零知识 `prove_segmented_zk` / `verify_segmented_zk` + `SaltedBoundaryCommitment`）、`guest_wire.rs`（面向裸机验证器的紧凑二进制 Wire 编码器，含 Non-ZK 与 ZK 编码）、`tree_recursion.rs`（`CommittedProof`、`CommittedZkProof` 与 `RecursiveProver::{wrap_leaf, merge_two, step_ivc, prove_tree, wrap_leaf_zk, wrap_leaf_zk_committed, merge_two_zk, step_ivc_zk, prove_tree_zk}`）。
  - **120-bit 零知识层**：`rng.rs`（`ZkMode`、SHA-256 CTR DRBG `ZkRng`）、`zk_sumcheck.rs`（`ZkSmallVectorPcs`、Libra 风格掩码 Sum-check、Beaver `BlindedProductProof`、共享 `ZkProverCtx` / `ZkVerifierCtx`）、`magnetar.rs`（`prove_magnetar_zk*` / `verify_magnetar_zk*`）及 `tests/zk_e2e.rs`。
- `crates/magnetar-spec`：RV64I/M/A/C/F/D 指令编解码、Syscall ABI（`SYS_SHA256_COMPRESS`、`SYS_KECCAK_PERMUTE`、`SYS_GF128_MUL`、`SYS_GF128_DOT16`、`SYS_HINT`、`SYS_HINT_LEN`、`SYS_COMMIT`、`SYS_EXIT`）、`ProgramImage` 与 `MachineConfig`。
- `crates/magnetar-verifier-guest`：零依赖 `#![no_std]` 递归验证器库（支持 `nonzk` / `zk` 特性开关），提供宿主与客户机字节级一致的验证逻辑。
- `crates/magnetar-recursion-guest`：纯 RV64I 裸机递归验证器二进制（`magnetar-recursion-guest` 非 ZK 版 `.text = 119,948 B`，`magnetar-recursion-zk-guest` 120-bit ZK 版 `.text = 130,988 B`，均严格控制在 `128 KiB` ROM 上限以内）。
- `crates/magnetar-guest`：面向应用开发者的 `#![no_std]` Guest 运行时（`entrypoint!`、`io::read`、`io::commit`、内存分配器与预编译安全封装）。
- `crates/magnetar-sdk`：面向宿主端的高层开发包（`ProverClient`、`StdinBuilder`、`PublicOutputs`，支持单段/多段/ZK 证明与验证）。
- `crates/cargo-magnetar`：CLI 开发工具（`cargo magnetar new / build / prove / verify / profile`）。
- `benchmarks/stark_comparison`：跨系统 STARK & zkVM 对比评测套件（**MagnetarVM** vs **Stwo v2.3.0**、**SP1 v5.2.4**、**RISC Zero v3.2.0**，完整报告见 [REPORT.md](benchmarks/stark_comparison/REPORT.md)）。
- `papers/magnetar-2026-2423.pdf`：Magnetar 参考论文。

## 项目进展

核心协议、工程加速、递归聚合、120-bit 零知识与跨系统对比评测（**Phases 0–9 + P0/P1 加固**）均已实现并通过工作区全量测试：

| 阶段 | 里程碑 | 状态 | 核心成果 |
|---|---|---:|---|
| **Core** | Magnetar Construction 1–3 与安全性加固 | 已完成 | MosaicPCS + Ring Switching + Ligerito PCS（`Q = 182`，120-bit UDR SHA-256）；$2^{22}$ 周期峰值内存 4.41–4.47 GiB；完成 `F-1..F-5` 边界与陷阱隔离加固。 |
| **Phase 1–2** | ELF64 加载器、热点分析器与 2 GiB 稀疏 RAM | 已完成 | 零依赖 RISC-V ELF64 加载器（`elf.rs`）、周期/符号分析器（`profiler.rs`）、4 KiB 分页稀疏 RAM（最高 `ram_addr_bits = 28` / 2 GiB）。 |
| **Phase 3–4** | 特征 2 GKR 总线、原生 RV64M 与密码学预编译 | 已完成 | 对数深度 `GF(2^128)` GKR 总线、13 条 RV64M 乘除指令、SHA-256 / Keccak / GF128 / `SYS_GF128_DOT16` 比特级协处理器。 |
| **Phase 5–6** | 多段续传、$O(1)$ 跨段内存与 `SYS_HINT` | 已完成 | 并行固定窗口多段续传（Non-ZK 与全段 120-bit ZK）、$O(1)$ 边界离线内存校验、私密输入流 `SYS_HINT` 与 32 字节公开承诺 `SYS_COMMIT`。 |
| **Phase 7–8** | 120-bit 零知识层与自指树状递归 / IVC | 已完成 | 完整 `ZkMode::Standard`、双裸机纯 RV64I 验证器 ELF（`nonzk` + `zk` 均 `<= 128 KiB`）、自指 `wrap_leaf*` / `merge_two*` / `step_ivc*` / `prove_tree*` 与全量篡改/HVZK 测试。 |
| **Phase 9** | 跨平台 SIMD 与 STARK / zkVM 评测体系 | 已完成 | ARMv8 NEON + x86_64 `PCLMULQDQ`/`SHA-NI` + 标量回退；完成与 Stwo、SP1、RISC Zero 的 Stage A/B 同机对比评测。 |

## 实测性能对比（Apple M3 Pro，纯 CPU）

> **硬件说明**：本地实测平台为 **Apple M3 Pro**（6 P-cores @ 4.05 GHz + 6 E-cores，150 GB/s 内存带宽）；论文参考数据基于 **Apple M4 Max**（12 P-cores，546 GB/s）。全部证明均通过 120-bit UDR 安全参数的纯声明验证器（`Q = 182`，标准 SHA-256）。

### 1. 跨规模性能（`erc20-mixed-block`）

| 规模 | 实现 | Prove 时间 | 吞吐 (Mcyc/s) | Verify 时间 | 证明大小 | 峰值内存 (`ru_maxrss` / `phys_footprint`) |
|---|---|---:|---:|---:|---:|---:|
| $2^{16}$ | 论文（M4 Max 12P） | 35 ms *(折算 M3 Pro ~77 ms)* | 1.87 | 8.0 ms | 380 KiB | 0.20 GiB |
| $2^{16}$ | **`magnetar-fast` (M3 Pro 6T)** | **73.3 ms** *(其余负载 58.2–62.0 ms)* | **0.89** *(最高 1.13)* | **1.14 ms** | **274.6 KiB** | **0.09 GiB** |
| $2^{18}$ | **`magnetar-fast` (M3 Pro 8T)** | **231.6 ms** | **1.13** | **1.32 ms** | **310.3 KiB** | **0.34 GiB** |
| $2^{20}$ | **`magnetar-fast` (M3 Pro 8T)** | **732.0 ms** | **1.43** | **1.49 ms** | **390.3 KiB** | **1.37 GiB** |
| $2^{22}$ | 论文（M4 Max 12P） | 547 ms | 7.2–8.7 | 11–13 ms | ~600 KiB | 6.0–6.8 GiB *(优化 4.0 GiB)* |
| $2^{22}$ | **`magnetar-fast` (M3 Pro 12T)** | **3,124.0 ms** | **1.34** | **1.71 ms** | **502.0 KiB** | **4.46 GiB** |

### 2. 零知识开销（`ZkMode::None` vs `ZkMode::Standard`）

| 规模 | 负载 | None Prove | ZK Prove | 证明开销 | None Verify | ZK Verify | None / ZK 体积 | 峰值 RSS (None / ZK) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| $2^{16}$ (6T) | `erc20-mixed-block` | 89.9 ms | **98.1 ms** | **+9.1%** | 1.15 ms | 3.32 ms | 283.0 / 476.1 KiB | 97.8 / 104.2 MiB |
| $2^{16}$ (6T) | `fibonacci` | 73.2 ms | **77.4 ms** | **+5.8%** | 1.01 ms | 2.98 ms | 282.8 / 477.5 KiB | 105.3 / 105.7 MiB |
| $2^{16}$ (6T) | `sha256-mix` | 84.1 ms | **94.2 ms** | **+11.9%** | 1.15 ms | 3.16 ms | 282.9 / 480.6 KiB | 111.3 / 111.4 MiB |
| $2^{20}$ (8T) | `erc20-mixed-block` | 955.4 ms | **1,135.2 ms** | **+18.8%** | 1.56 ms | 3.70 ms | 399.0 / 603.7 KiB | 1.36 / 1.42 GiB |

### 3. 通用 zkVM 横向对比（MagnetarVM vs SP1 v5.2.4 vs RISC Zero v3.2.0，纯 CPU 12 线程）

完整 95 组数据与分析见 [benchmarks/stark_comparison/REPORT.md](benchmarks/stark_comparison/REPORT.md)：

| 负载 | MagnetarVM `none` / `zk` (120b) | SP1 v5.2.4 `core` (100b) | RISC Zero v3.2.0 `composite` (100b) | Verify (Mag-ZK / SP1 / R0) | 证明体积 (Mag-ZK / SP1 / R0) |
|---|---:|---:|---:|---:|---:|
| `sha256_precompile` (1,024 块) | 671.4 / **780.8 ms** (324 MiB) | 21,501.9 ms (**27.5×**, 4,533 MiB) | 34,065.7 ms (**43.6×**, 1,822 MiB) | 14.9 / 391.0 / 13.0 ms | 587 / 5,541 / 250 KiB |
| `keccak_precompile` (256 次) | 1,003.8 / **823.0 ms** (490 MiB) | 10,732.2 ms (**13.0×**, 3,735 MiB) | 91,018.7 ms (**110.6×**, 4,022 MiB) | 17.7 / 559.3 / 23.1 ms | 589 / 5,650 / 480 KiB |
| `fibonacci` (209,708 次迭代) | 1,068.2 / **1,054.6 ms** (1,427 MiB) | 36,978.6 ms (**35.1×**, 5,848 MiB) | 202,993.7 ms (**192.5×**, 6,509 MiB) | 3.9 / 404.2 / 36.5 ms | 601 / 6,080 / 788 KiB |
| `erc20-mixed-block` (2,336 tx) | 96.9 / **96.9 ms** (104 MiB) | 8,713.6 ms (**89.9×**, 6,165 MiB) | 21,788.1 ms (**224.8×**, 2,376 MiB) | 3.2 / 133.7 / 11.6 ms | 476 / 1,757 / 250 KiB |
| `hint_commit_zk` (1 hint + commit) | **8.9 ms** (12.3 MiB) | 6,040.3 ms (**676.7×**, 5,136 MiB) | 3,064.7 ms (**343.3×**, 320 MiB) | 2.4 / 141.2 / 10.1 ms | 226 / 1,757 / 205 KiB |

## 构建、测试与基准

```bash
# 构建裸机递归验证器 ELF（nonzk + zk 两个版本）
bash crates/magnetar-recursion-guest/build-elf.sh

# 运行全工作区测试（含单元测试、ZK/HVZK、跨段续传、宿主/客户机一致性与裸机递归测试）
RUSTFLAGS="-C target-cpu=native" cargo test --workspace --release --offline -- --test-threads=1

# 运行 2^16 周期 Non-ZK vs 120-bit ZK 对比基准
RAYON_NUM_THREADS=6 RUSTFLAGS="-C target-cpu=native" cargo run --release -p magnetar-fast --example bench_magnetar --offline -- 16 all compare

# 运行 2^22 周期基准并测量峰值内存
/usr/bin/time -l env RUSTFLAGS="-C target-cpu=native" cargo run --release -p magnetar-fast --example bench_magnetar --offline -- 22 erc20
```

## 开源协议

本项目采用 [MIT License](LICENSE-MIT) 与 [Apache License 2.0](LICENSE-APACHE) 双重许可。
