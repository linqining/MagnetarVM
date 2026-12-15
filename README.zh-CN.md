# MagnetarVM

基于标准 SHA-256 哈希与二进制扩域 `GF(2^128)` 的高速抗量子 RV64I zkVM，忠实实现论文 **Magnetar**（[papers/magnetar-2026-2423.pdf](papers/magnetar-2026-2423.pdf)）Construction 1–3。

## 目录结构

- `crates/magnetar-fast`：完整的 Magnetar 证明与纯声明验证实现：
  - `field.rs`：纯 NEON ARM64 `vmull_p64` / x86_64 `PCLMULQDQ` `GF(2^128)` 域运算、延迟归约点积与 sum-check 累加、零分配原地并行二分折叠 `fold_lsb_in_place`。
  - `merkle.rs`：ARMv8 硬件 `vsha256*` Merkle 树（~8.5 GB/s）与带叶子/内部节点域分离的剪枝批量证明。
  - `ntt.rs`、`ligerito.rs`：L2/L1 两级缓存分块加法 NTT + Multilinear Ligerito PCS（`inv_rate = 4`、`Q = 182` 查询、独立随机查询批处理、严格规范配置校验）。
  - `mosaic.rs`：MosaicPCS + Diamond–Posen Ring Switching（全局仅 1 个承诺 `cm_G`、1 次 Ligerito 打开）。
  - `rv64i.rs`、`virtual_spartan.rs`：完整 47 条 RV64I 指令预处理（含 2-uop `JALR`、6/8-uop 寄存器移位、访存对齐约束、`EBREAK`/越界陷阱隔离）、56 B/cyc 紧凑执行器、Dual SIMD R1CS（`s1` 128 位行 + `s2` 57 打包行）与 Construction 2 Virtual Spartan。
  - `twist_shout.rs`、`router.rs`：线性时间 64-chunk 稀疏-转-稠密 `BinaryTwist`（寄存器与 RAM）、批处理 `BinaryShout`（字节码 ROM）、Frobenius One-Hot 碰撞检查、以及 Shift/Store `BinaryRouter`（论文 Eq. 5 & 6）。
  - `magnetar.rs`：端到端 `prove_magnetar` 与 100% 纯声明验证器 `verify_magnetar`。
  - `workloads.rs`、`examples/bench_magnetar.rs`：5 个 RV64I 基准负载（`erc20-mixed-block`、`fibonacci`、`hot-cell-inc`、`stream-copy`、`sha256-mix`）。
- `crates/magnetar-spec`：RV64I 指令编解码与 `ProgramImage` / `MachineConfig` 基础定义。
- `papers/magnetar-2026-2423.pdf`：Magnetar 参考论文。

## 实测性能（Apple M3 Pro，6P + 6E，150 GB/s 带宽）

全部通过纯声明验证器端到端校验（`Q = 182`，SHA-256）：

| 规模 | 负载 | Prove | 吞吐 | Verify | 证明大小 | 峰值内存 (`phys_footprint`) |
|---|---|---:|---:|---:|---:|---:|
| $2^{16}$ (65,536 cyc) | `erc20-mixed-block` (6T) | ~73–79 ms | 0.83–0.89 Mcyc/s | ~1.2 ms | 279.8 KiB | 0.10 GiB |
| $2^{16}$ (65,536 cyc) | `stream-copy` / `sha256-mix` (6T) | ~62–67 ms | 0.98–1.06 Mcyc/s | ~1.2–1.9 ms | 279 KiB | 0.11 GiB |
| $2^{18}$ (262,144 cyc) | `erc20-mixed-block` (8T) | ~232 ms | 1.13 Mcyc/s | ~1.3 ms | 315 KiB | 0.34 GiB |
| $2^{20}$ (1,048,576 cyc) | `erc20-mixed-block` (8T) | ~732 ms | 1.43 Mcyc/s | ~1.5 ms | 396 KiB | 1.37 GiB |
| $2^{22}$ (4,194,304 cyc) | `erc20-mixed-block` / `sha256-mix` | ~2.8–3.1 s | 1.34–1.49 Mcyc/s | ~1.7–2.0 ms | 512 KiB | **4.44–4.46 GiB** |

## 构建、测试与基准

```bash
# 运行全部工作区测试（含单元测试、篡改测试与对抗安全回归测试）
RUSTFLAGS="-C target-cpu=native" cargo test --workspace --release --offline

# 运行 2^16 全 5 个负载基准
RAYON_NUM_THREADS=6 RUSTFLAGS="-C target-cpu=native" cargo run --release -p magnetar-fast --example bench_magnetar --offline -- 16 all

# 运行 2^22 周期基准并测量峰值内存
/usr/bin/time -l env RUSTFLAGS="-C target-cpu=native" cargo run --release -p magnetar-fast --example bench_magnetar --offline -- 22 erc20
```
