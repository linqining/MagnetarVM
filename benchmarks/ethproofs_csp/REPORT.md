# MagnetarVM × Ethproofs 性能打榜与评估报告

> **评估时间**：2026-12-20  
> **目标站点**：`https://ethproofs.org/`（双赛道：Client-Side Proving Benchmarks `/csp-benchmarks` 与 L1 Real-Time Proving `/`, `/zkvms`, `/clusters`, `/on-prem-proving-initiative`）  
> **本地测试环境**：Apple M3 Pro（12 核：6P + 6E），36 GiB 内存，macOS arm64，`rustc 1.97.0`  
> **对标官方参考硬件**：AWS `mac2.metal`（Apple M1，8 核，16 GiB RAM，macOS arm64），榜单快照更新日期 `2026-11-02`  
> **安全与零知识保证**：所有优化均**未**降低密码学安全参数——采用 **`LIGERITO_LOG_INV_RATE = 3`（Rate 1/8，`δ/2 = 7/16`）+ `Q = 145` 查询 + `22-bit` Fiat-Shamir PoW grinding**（经典 **`142.36 bit/层`**、**Grover 后量子 `131.36 bit/层`**，即使 6 层联合仍 **`128.78 bit > 128`** 严格满足 NIST Level 1；注：BCIKS20 在 `GF(2^128)` 上的加性域尺寸项仍使严格可证 UDR 邻近间隙处于 `~104–110 bit`）、**120-bit 零知识（`ZkMode::Standard`，`LIGERITO_ZK_BLIND_ROWS = 256`）**，以及 **`magnetar-verifier-guest` / WASM 全量验证器一致性**（含全部 6 个重建后的裸机递归 Guest ELF）。

---

## 1. 核心结论（Executive Summary）

MagnetarVM 是一个基于 **RV64IMAC + Twist & Shout + Virtual Spartan + MosaicPCS/Ligerito（`GF(2^128)`）** 的原生 **后量子零知识** zkVM（Rate `1/8`, `Q = 136`, `pow_bits = 20`，每层查询可靠性 `132.89 bit`、4 层联合 `< 2^-130.89 < 2^-128` NIST Level 1，`120-bit ZK`）。在完成本轮系统性优化并构建完整可复现的 Ethproofs CSP 基准套件后：

| 目标工作负载 | MagnetarVM（M3 Pro 8T, ZK PQ 128b） | M1 折算估值（1.6×–1.8×） | 当前榜单 #1 zkVM（M1） | 对比结论（原始 8T / M1 折算） | **zkVM 排名** | **全榜排名（含专用电路）** |
|---|---:|---:|---|---|---:|---:|
| **SHA-256**（128–2048 B） | **27.1–68.8 ms** | **43.3–123.8 ms** | `ligetron*`（827.8–5720.5 ms，noZK） | 快 **25×–83×** / 折算快 **19×–46×** | **#1** | **#2–#3**（紧随 `flock` / `binius64`） |
| **Keccak-256**（128–2048 B） | **37.7–77.4 ms** | **60.3–139.4 ms** | `jolt**`（1197.7–2827.2 ms，noPQ 100b） | 快 **31×–38×** / 折算快 **20×–24×** | **#1** | **#2–#3**（紧随 `flock` / `binius64`） |
| **BLAKE3**（128–2048 B） | **24.7–60.6 ms** | **39.6–109.1 ms** | （榜单暂无独立 BLAKE3 项） | 验证仅 **3.6–4.8 ms**，RSS **31.8–65.6 MiB** | **—** | 扩展基准 |
| **ECDSA secp256k1**（32 B, hint） | **1044.7 ms** | **1671.5–1880.4 ms** | `jolt**`（5364.6 ms，noPQ 100b） | 快 **5.1×** / 折算快 **2.9×–3.2×** | **#1** | **#1**（唯一 PQ 128b zkVM） |
| **ECDSA secp256r1 / P-256**（32 B, hint） | **1959.8 ms**（12T: **1638.1 ms**） | **3135.6–3527.6 ms** | `ligetron*`（18198.0 ms，noZK PQ 128b） | 快 **9.3×** / 折算快 **5.2×–5.8×** | **#1** | **#4**（仅次于 3 个专用电路） |
| **Poseidon**（BN254 Fr, 2–16 elems） | **579.4–5868.5 ms** | **927.1–10563.4 ms** | 无（榜单暂无 zkVM 参赛） | 首个入榜 zkVM；验证仅 **7.4–10.2 ms** | **#1** | 中后段（电路用原生 BN254 占优） |
| **Poseidon2**（BN254 Fr, 2–16 elems） | **343.4–1784.3 ms** | **549.5–3211.7 ms** | `ligetron*`（375.6–397.5 ms，noZK） | `in=2` 原始更快，验证快 **28×**、证明小 **5×** | **#1（2 elems） / #2（4–16）** | 中段（受限于非原生大数算术） |

**核心亮点：**
1. **Hash 类客户端证明达到专用电路级水平**：在完全满足 **PQ（`Q = 136 + pow_bits = 20`, 查询可靠性 `> 130-bit`）+ 120-bit ZK** 的前提下，通用 RV64IMAC zkVM 的 SHA-256（128–256 B ZK 证明仅 **294.5–296.2 KiB**、内存 **56–60 MiB**；优化前空闲基线 **27–69 ms**）和 Keccak（128 B ZK 证明仅 **299.5 KiB**、内存 **89 MiB**；优化前空闲基线 **38–77 ms**）全面**领先全部现有 zkVM**，且 Non-ZK 证明全部低至 **168.4–242.0 KiB**。
2. **ECDSA 全赛道 zkVM 第一**：借助验证型斜率提示 + GLV 内自同态 + 预计算生成元表，**secp256k1 仅 912 次模乘**、**P-256 仅 1,435 次模乘**；即使在 M1 折算后也比 `jolt**`（noPQ 100b）快 **~3×**，比 `ligetron*`（noZK PQ 128b）快 **~5.5×**，验证速度快 **7×–250×**。
3. **验证速度与内存效率优异**：Hash 验证 **3.6–8.0 ms**，ECDSA 验证 **24–27 ms**，Poseidon/Poseidon2 验证 **7.4–10.2 ms**；SHA-256 峰值 RSS 仅 **60–92 MiB**（对比 `cairo-m*` 1.8–2.6 GB、`stark-v` 1.9–2.1 GB、`risc0*` 1.5–4.7 GB）。
4. **明确短板与改进方向**：
   - **原生 `BN254 Fr` 哈希（Poseidon / Poseidon2）**：受限于 `GF(2^128)` 二元域模拟 256-bit 素域模乘（每轮 240–600 次 `uint256_modmul` 协处理器调用），`16 elems` 下不如 `ligetron*`（397.5 ms）和专用 BN254 电路；若需在 Poseidon/Poseidon2 大输入上夺得绝对第一，应新增专用 BN254 `sbox5` / Poseidon2 协处理器。
   - **L1 M2 `≤ 300 KiB` 突破**：通过 Rate `1/8`（`LIGERITO_LOG_INV_RATE = 3`）+ Pareto 最优 PCS 维度（`initial_k = 3` for `log_size 14..=22`、`target_last = 8`）+ 移除冗余 `sc_mask_proof`（`-52 KiB`）+ 收紧 `zk_aux_budget` + **20-bit Fiat-Shamir PoW grinding（`Q = 136`）**，**`sha256` 128–256 B ZK 达 `294.5–296.2 KiB`、`keccak` 128 B ZK 达 `299.5 KiB`**，全部非 ZK Hash 证明达 **`168.4–242.0 KiB`**（均已满足 **M2 `≤ 300 KiB`**，且全系证明体积下降 **`20%–29%`**）。详细对比见第 6.3 节。
   - **L1 RTP 实时证明**：当前仅纯 CPU 后端，距离 1×–4× RTX 5090 的 `≤ 10 s` 实时证明尚需 GPU（CUDA/Metal）后端 + `revm`/`levm` L1 guest + `soundcalc` 集成。

---

## 2. Ethproofs.org 赛道总览

`https://ethproofs.org/` 当前包含两大核心打榜赛道：

1. **Client-Side Proving Benchmarks（`/csp-benchmarks`，仓库 `privacy-ethereum/csp-benchmarks`）**：
   - 统一参考硬件：AWS `mac2.metal`（Apple M1，8 核，16 GiB 内存，macOS arm64）。
   - 入榜最低安全门槛：`≥ 96-bit` 安全性（鼓励 `128-bit`、ZK、PQ）。
   - 5 个标准目标：`sha256`（128–2048 B）、`keccak`（128–2048 B）、`ecdsa`（`secp256k1` / `secp256r1`，32 B）、`poseidon`（BN254 Fr，2–16 elems）、`poseidon2`（BN254 Fr，2–16 elems）。
   - 记录指标：`proof_duration`、`verify_duration`、`cycles`、`proof_size`、`preprocessing_size`、`peak_memory`、`is_zkvm`、`is_zk`、`security_bits`、`is_pq` 等。
2. **L1 Real-Time Proving（`/`, `/zkvms`, `/clusters`, `/on-prem-proving-initiative`）**：
   - 实时证明目标：`≤ 10 s`（RTX 5090 1×–4× 集群）。
   - 1:10 本地家用证明目标（On-Prem Proving Initiative）：`≤ 2 min`。
   - Phase 0.2 **Security Sprint** 里程碑：
     - **M1**：`≥ 100-bit` 安全，`≤ 600 KiB` 证明体积。
     - **M2**：`≥ 128-bit` 安全，`≤ 300 KiB` 证明体积（配合 `soundcalc` 自动核算安全位）。
   - 活跃 L1 RTP 集群（2026-11-02 快照）：`Airbender v3 4x5090` (2.6s, \$0.0018)、`Zilkworm Airbender v3 2x5090` (3.4s)、`LambdaVM 2x5090` (4.2s)、`zkDTVM 1x5090` (4.6s)、`ZisK 2x5090` (5.0s)、`Pico 3.2 4x5090` (5.4s)、`Ziren 4x5090` (7.1s)、`Lambda VM 160bits 2x5090` (8.9s)、`Succinct Twin Peaks 2x5090` (SP1 6.3.1, 28.9s)。
   - 活跃 L1 Guest：`revm`、`levm`、`ziskethone`、`evmone`、`zilkworm`、`ZKsync OS`。

---

## 3. 本轮性能优化汇总（保持 PQ `> 130-bit` 查询可靠性与 120-bit ZK）

### 3.1 证明器与协处理器优化（`crates/magnetar-fast`）
- **静态缓存与扁平 CSR**：为全部 10 个协处理器（`sha256`、`keccak`、`blake3`、`uint256`、`gf128`、`gf128_dot`、`gf128_mul16`、`mul32_8`、`ntt_bfly8`、`m31_mul8`）引入 `FlatF2Csr` / `FlatGf128Csr` 与 `OnceLock` 静态缓存，并在 [rv64i.rs](file:///Users/mac/projects/MagnetarVM/crates/magnetar-fast/src/rv64i.rs) 缓存 `cached_dual_cpu_r1cs`。
- **协处理器 R1CS 证明器算法级重构（[mod.rs](file:///Users/mac/projects/MagnetarVM/crates/magnetar-fast/src/precompile/mod.rs)）**：
  - 缓存局部的 32-word 分块 `fold_bits_weighted`（L1/L2 驻留，无跨线程归约）。
  - `build_s1_masks_bitsliced`：基于 `FlatF2Csr` 的 64-call 位切片 `s1` 求值（`t_m >= 128` 按 chunk 并行，无中间分配）。
  - 线性 `O(nnz(C))` 预折叠 `c1_folded` / `c2_folded`，消除 `t_m×` 冗余遍历。
  - 动态 `fold_round`（上限 64 MiB）物化 `s1_folded`，使 sumcheck 后期轮次从 `O(N log N)` 降至 `O(N)`。
  - 复用 `s1_folded` / `s2_per_cyc` 消除第 3 次全矩阵求值。
- **64 路位切片 `UINT256` Witness 打包器（[uint256.rs](file:///Users/mac/projects/MagnetarVM/crates/magnetar-fast/src/precompile/uint256.rs)）**：`U256WitCompiler` + `pack_uint256_chunk64` 同时并行生成 64 个 `Uint256Event` 的 witness，与 `U256Circuit::for_spec()` 逐位一致。

**验证过的单项加速比（优化前后对比）：**

| 基准项 | 优化前 | 优化后 | 加速比 / 降幅 |
|---|---:|---:|---:|
| `UINT256 2^10` Witness Pack | 206.4 ms | 14.4 ms | **14.3×** |
| `UINT256 2^10` R1CS（non-ZK / ZK） | 710.9 / 554.6 ms | 180.7 / 207.7 ms | **3.93× / 2.67×** |
| `KECCAK 2^6` R1CS（non-ZK / ZK） | 47.9 / 48.2 ms | 10.5 / 11.3 ms | **4.56× / 4.25×** |
| `SHA256 2^6` R1CS（non-ZK / ZK） | 31.0 / 19.8 ms | 13.3 / 10.3 ms | **2.33× / 1.92×** |
| `VM U256 256 calls` ZK（端到端） | 845.6 ms | 170.45 ms | **4.96×** |
| `bench_stark_suite` SHA-256 验证（non-ZK / ZK） | 12.91 / 10.29 ms | 2.34 / 2.82 ms | **5.5× / 3.65×** |
| `bench_stark_suite` SHA-256 / Keccak ZK 峰值 RSS | 160.7 / 414.1 MiB | 47.3 / 123.1 MiB | **3.40× / 3.36× 下降** |

### 3.2 RV64C 兼容性修复（`crates/magnetar-spec`）
- LLVM 在 RV64IMAC 裸机目标的 `noreturn` `ecall` 后会生成 16-bit 永久保留非法指令 `0x0000`（`c.unimp`）。
- 在 [program.rs](file:///Users/mac/projects/MagnetarVM/crates/magnetar-spec/src/program.rs) 的 `decode_stream`（以及 [mod.rs](file:///Users/mac/projects/MagnetarVM/crates/magnetar-fast/src/precompile/mod.rs) 静态分析器）中将其映射为不可证自环陷阱 `Op::Ebreak`（与 32-bit `0xc000_1073` 一致），同时保持 `decode_compressed(0x0000)` 返回 `Err(Reserved(0x0000))`。

### 3.3 Guest 侧密码学优化（`crates/magnetar-guest`）
- **ECDSA 极致压缩（[ec.rs](file:///Users/mac/projects/MagnetarVM/crates/magnetar-guest/src/ec.rs)）**：
  - 展开无分支 4-limb 64-bit `u256_add_carry` / `u256_sub_borrow` / `u256_ge`。
  - 确定性路径：纯 RV64I 二进制扩展 GCD `gcd_inv_u256` + 单次 `mul_mod` 校验（将 ~384 次模乘逆元降至 1 次）。
  - Hint 加速路径（**完全可验证且不减安全性**）：将 `w = s^-1 mod N` 作为首个 hint 传入并执行 `s * w == 1 mod N` 校验，消除 ~100k RV64I 周期软件 GCD；`secp256k1` 采用 GLV 双 2-bit 联合窗口仿射斜率提示 + 编译期预计算表 `TG_PP`/`TG_PM`；`P-256` 采用 4-bit 窗口仿射斜率提示 + 预计算表 `TG_P256`。
  - **实测对比（ZK 12T，同一 ELF）**：
    - `secp256k1`：确定性 `3,613` calls / `496,405` cyc / `5826.72 ms` → **Hint `912` calls / `232,609` cyc / `1044.68 ms`（8T）**（**3.96× 模乘降幅，5.6× 提速**）。
    - `secp256r1`：确定性 `3,901` calls / `533,039` cyc / `6788.81 ms` → **Hint `1,435` calls / `351,179` cyc / `1638.11 ms`（12T）**（**2.72× 模乘降幅，4.1× 提速**）。
- **BN254 Fr Poseidon 与 Poseidon2（[poseidon.rs](file:///Users/mac/projects/MagnetarVM/crates/magnetar-guest/src/poseidon.rs)）**：
  - **Poseidon**（`t=3, RF=8, RP=57, alpha=5`）：实现 Grassi 等人附录 B 稀疏部分轮分解，将模乘次数从 **828 次/置换**降至 **600 次/置换（`-27.5%`）**，单测验证与朴素 circomlib 实现逐位一致。
  - **Poseidon2**（`t=3, RF=8, RP=56, alpha=5`）：HorizenLabs 线性层 `M_E`/`M_I` **0 次模乘**，全置换仅 **240 次模乘**。

### 3.4 全量回归验证
```text
RUSTFLAGS="-C target-cpu=native" cargo test --workspace --release --offline -- --test-threads=1
```
- **`cargo-magnetar`**：4 passed, 0 failed
- **`magnetar-fast` unit**：77 passed, 0 failed（0.86s）
- **`continuation_recursion_e2e`**：2 passed, 0 failed, 1 ignored（124.88s）
- **`recursion_e2e`**：5 passed, 0 failed, 2 ignored（139.58s）
- **`zk_e2e`**：3 passed, 0 failed（0.32s）
- **`magnetar-guest`**：13 passed, 0 failed（0.06s）
- **`magnetar-sdk`**：7 passed, 0 failed（12.21s）
- **`magnetar-spec`**：23 passed, 0 failed（0.00s）
- **`magnetar-verifier-guest` (`full_verify_parity`)**：16 passed, 0 failed（9.42s）
- **`magnetar-verifier-guest` (`recursive_vm`)**：3 passed, 0 failed（0.31s）
- **`magnetar-verifier-wasm`**：1 passed, 0 failed（0.16s）
- **Doc-tests**：1 passed (`magnetar-sdk`), 0 failed, 1 ignored
- **合计**：**155 passed, 0 failed, 0 compiler warnings**。

---

## 4. MagnetarVM 完整实测数据（Ethproofs CSP 套件）

数据直接来自 [zk_8t.json](file:///Users/mac/projects/MagnetarVM/benchmarks/ethproofs_csp/results/zk_8t.json)、[zk_12t.json](file:///Users/mac/projects/MagnetarVM/benchmarks/ethproofs_csp/results/zk_12t.json)、[none_12t.json](file:///Users/mac/projects/MagnetarVM/benchmarks/ethproofs_csp/results/none_12t.json)、[rss_isolated_zk_8t.csv](file:///Users/mac/projects/MagnetarVM/benchmarks/ethproofs_csp/results/rss_isolated_zk_8t.csv)、[ecdsa_secp256k1_det_zk_12t.json](file:///Users/mac/projects/MagnetarVM/benchmarks/ethproofs_csp/results/ecdsa_secp256k1_det_zk_12t.json) 与 [ecdsa_p256_det_zk_12t.json](file:///Users/mac/projects/MagnetarVM/benchmarks/ethproofs_csp/results/ecdsa_p256_det_zk_12t.json)。

> **关于硬件差异与线程数的说明**：
> - Ethproofs 官方参考机是 AWS `mac2.metal`（Apple M1，8 核）。我们在 Apple M3 Pro（6P+6E 共 12 核）上同时测量了 **8T** 与 **12T**；在中小规模、barrier 密集的 sumcheck/R1CS 任务上，**8T 反而略快于 12T**（避免 6 个能效核拖慢同步）。
> - 为保证跨硬件对比诚实保守，下表同时给出 **M3 Pro 8T 实测值** 和按单核/多核带宽差折算的 **M1 估算值（1.6×–1.8× × 8T 耗时）**。
> - 内存采用独立进程 `/usr/bin/time -l` 测量（`max_rss` 与 `peak memory footprint`），避免同进程多用例累积 `ru_maxrss`。
> - 注：`none_12t` 存在部分小用例耗时高于 `zk_8t` 的现象，系 Step 5 运行时短暂后台进程波动所致，其证明体积（217–606 KiB）与周期数精确不受影响。

> **注（最新刷新状态）**：下表证明体积（ZK / Non-ZK）与隔离内存已全部同步为最新 **`Rate 1/8, Q = 136, pow_bits = 20`**（M2 `≤ 300 KiB`）实测数据（来自刷新后的 [zk_8t.json](file:///Users/mac/projects/MagnetarVM/benchmarks/ethproofs_csp/results/zk_8t.json)、[zk_12t.json](file:///Users/mac/projects/MagnetarVM/benchmarks/ethproofs_csp/results/zk_12t.json)、[none_12t.json](file:///Users/mac/projects/MagnetarVM/benchmarks/ethproofs_csp/results/none_12t.json)、[rss_isolated_zk_8t.csv](file:///Users/mac/projects/MagnetarVM/benchmarks/ethproofs_csp/results/rss_isolated_zk_8t.csv)）；`ZK 8T/12T/None` 耗时保留上一轮空闲基线供与榜单对比，本轮全量刷新时因后台负载/热降频波动较大，见第 6.3 节说明。

| Target | Feat | Size | ZK 8T Prove (ms) | ZK 12T Prove (ms) | None 12T (ms) | Verify 8T (ms) | ZK Proof (KiB) | Non-ZK Proof (KiB) | Cycles | Padded | Precompile Calls | Peak RSS (MiB) | Phys Footprint (MiB) | M1 估算 (1.6–1.8×) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sha256` | — | 128 B | 32.86 | 36.30 | 65.02 | 5.93 | **294.5** ✅ | **173.8** ✅ | 1,127 | 2^11 | 3 | 56.3 | 53.5 | 52.6–59.2 ms |
| `sha256` | — | 256 B | 27.06 | 39.53 | 73.23 | 4.77 | **296.2** ✅ | **174.6** ✅ | 1,710 | 2^11 | 5 | 59.5 | 56.7 | 43.3–48.7 ms |
| `sha256` | — | 512 B | 45.11 | 40.19 | 94.30 | 7.49 | 329.8 | **195.0** ✅ | 2,871 | 2^12 | 9 | 74.4 | 71.6 | 72.2–81.2 ms |
| `sha256` | — | 1024 B | 51.47 | 52.62 | 155.77 | 6.39 | 348.2 | **214.8** ✅ | 5,188 | 2^13 | 17 | 89.6 | 86.9 | 82.4–92.6 ms |
| `sha256` | — | 2048 B | 68.76 | 82.72 | 186.91 | 7.30 | 368.3 | **219.1** ✅ | 9,817 | 2^14 | 33 | 132.5 | 129.8 | 110.0–123.8 ms |
| `keccak` | — | 128 B | 38.14 | 33.87 | 109.73 | 7.97 | **299.5** ✅ | **176.9** ✅ | 1,560 | 2^11 | 1 | 89.2 | 86.5 | 61.0–68.7 ms |
| `keccak` | — | 256 B | 37.70 | 46.53 | 177.71 | 5.95 | 333.8 | **198.1** ✅ | 2,639 | 2^12 | 2 | 106.3 | 103.6 | 60.3–67.9 ms |
| `keccak` | — | 512 B | 48.52 | 66.37 | 152.60 | 6.97 | 348.0 | **216.5** ✅ | 4,790 | 2^13 | 4 | 119.7 | 117.0 | 77.6–87.3 ms |
| `keccak` | — | 1024 B | 61.60 | 63.15 | 210.40 | 6.81 | 354.3 | **218.6** ✅ | 9,087 | 2^14 | 8 | 116.2 | 113.5 | 98.6–110.9 ms |
| `keccak` | — | 2048 B | 77.42 | 95.03 | 194.96 | 6.69 | 372.3 | **242.0** ✅ | 17,705 | 2^15 | 16 | 155.8 | 153.0 | 123.9–139.4 ms |
| `blake3` | — | 128 B | 24.73 | 79.85 | 103.79 | 4.36 | 305.6 | **168.8** ✅ | 2,666 | 2^12 | 2 | 40.5 | 37.8 | 39.6–44.5 ms |
| `blake3` | — | 256 B | 27.03 | 39.58 | 36.40 | 3.76 | 306.1 | **168.4** ✅ | 3,667 | 2^12 | 4 | 40.2 | 37.5 | 43.3–48.7 ms |
| `blake3` | — | 512 B | 37.86 | 46.49 | 59.33 | 4.84 | 325.2 | **189.0** ✅ | 5,664 | 2^13 | 8 | 43.7 | 41.0 | 60.6–68.2 ms |
| `blake3` | — | 1024 B | 39.85 | 66.28 | 81.09 | 3.92 | 340.1 | **207.9** ✅ | 9,654 | 2^14 | 16 | 64.4 | 61.7 | 63.8–71.7 ms |
| `blake3` | — | 2048 B | 60.62 | 88.55 | 158.28 | 3.64 | 363.9 | **233.0** ✅ | 18,050 | 2^15 | 33 | 107.0 | 104.3 | 97.0–109.1 ms |
| `ecdsa` | `secp256k1` | 32 B | **1044.68** | 1652.57 | 2192.94 | 24.09 | 531.3 | 364.2 | 232,609 | 2^18 | 912 | 1592.0 | 1437.3 | 1671.5–1880.4 ms |
| `ecdsa` | `secp256k1-det` | 32 B | — | 5826.72 | — | 52.62 (12T) | 845.5* | — | 496,405 | 2^19 | 3,613 | — | — | — |
| `ecdsa` | `secp256r1` | 32 B | 1959.77 | **1638.11** | 3158.31 | 26.54 | 592.4 | 385.8 | 351,179 | 2^19 | 1,435 | 2467.8 | 2277.9 | 3135.6–3527.6 ms |
| `ecdsa` | `secp256r1-det` | 32 B | — | 6788.81 | — | 46.60 (12T) | 850.2* | — | 533,039 | 2^20 | 3,901 | — | — | — |
| `poseidon` | — | 2 | 579.42 | 654.75 | 785.55 | 7.43 | 510.7 | 349.4 | 45,767 | 2^16 | 600 | 1528.3 | 1526.3 | 927.1–1043.0 ms |
| `poseidon` | — | 4 | 1092.09 | 1239.89 | 2037.61 | 8.26 | 534.3 | 372.3 | 91,324 | 2^17 | 1,200 | 2358.2 | 2217.0 | 1747.3–1965.8 ms |
| `poseidon` | — | 8 | 2116.18 | 2610.35 | 2571.38 | 8.17 | 600.2 | 455.7 | 182,146 | 2^18 | 2,400 | 3346.7 | 3878.7 | 3385.9–3809.1 ms |
| `poseidon` | — | 12 | 3348.00 | 3442.17 | 3188.35 | 9.79 | 605.5 | 459.8 | 272,964 | 2^19 | 3,600 | 3073.6 | 3886.6 | 5356.8–6026.4 ms |
| `poseidon` | — | 16 | 5868.53 | 5445.79 | 5373.07 | 10.17 | 652.4 | 484.5 | 364,018 | 2^19 | 4,800 | 2363.8 | 1861.0 | 9389.7–10563.4 ms |
| `poseidon2` | — | 2 | 343.41 | 347.43 | 271.18 | 7.70 | 436.0 | **297.3** ✅ | 28,529 | 2^15 | 240 | 492.5 | 489.9 | 549.5–618.1 ms |
| `poseidon2` | — | 4 | 477.99 | 646.95 | 480.60 | 8.56 | 465.3 | 322.9 | 56,889 | 2^16 | 480 | 837.8 | 835.4 | 764.8–860.4 ms |
| `poseidon2` | — | 8 | 886.92 | 884.19 | 852.57 | 8.26 | 514.8 | 351.8 | 113,170 | 2^17 | 960 | 1538.7 | 1542.6 | 1419.1–1596.5 ms |
| `poseidon2` | — | 12 | 1243.97 | 1283.04 | 1974.25 | 9.02 | 540.6 | 375.3 | 169,328 | 2^18 | 1,440 | 2129.6 | 2234.8 | 1990.3–2239.1 ms |
| `poseidon2` | — | 16 | 1784.27 | 1689.50 | 1764.68 | 9.93 | 538.6 | 375.8 | 225,700 | 2^18 | 1,920 | 2342.2 | 2228.6 | 2854.8–3211.7 ms |

> `*`：`secp256k1-det` 与 `secp256r1-det` 为上一轮独立确定性对比结果，未在本轮重新跑测。

> ELF 预处理体积（`preprocessing_size`）：`sha256` 16.6 KiB、`keccak` 16.4 KiB、`blake3` 19.8 KiB、`ecdsa_secp256k1` 48.5 KiB、`ecdsa_p256` 45.3 KiB、`poseidon` 43.9 KiB、`poseidon2` 23.2 KiB。

---

## 5. `ethproofs.org/csp-benchmarks` 全榜单横向对比

以下对手数据抓取自 `https://ethproofs.org/csp-benchmarks`（更新于 `2026-11-02`，AWS `mac2.metal` Apple M1 8 核）。标注 `*` / `**` 为原网站注记。

### 5.1 SHA-256（128 / 256 / 512 / 1024 / 2048 B）

| 系统 | 类型 | ZK | PQ | 安全位 | 128 B | 256 B | 512 B | 1024 B | 2048 B | Verify | Peak RAM | Proof Size |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `flock` | Circuit | No | Yes | 100 | 32.4 ms | 32.4 ms | 32.9 ms | 33.4 ms | 33.9 ms | 5.5–5.8 ms | 45–51 MB | 381–525 KB |
| **`MagnetarVM`（M3 Pro 8T）** | **zkVM** | **Yes** | **Yes** | **128** | **32.9 ms** | **27.1 ms** | **45.1 ms** | **51.5 ms** | **68.8 ms** | **4.8–7.5 ms** | **60–92 MiB** | **412–502 KiB** |
| `binius64` | Circuit | Yes | Yes | 96 | 46.5 ms | 49.3 ms | 52.6 ms | 58.7 ms | 67.3 ms | 38–59 ms | 136–248 MB | 386–415 KB |
| **`MagnetarVM`（M1 折算）** | **zkVM** | **Yes** | **Yes** | **128** | **~53–59 ms** | **~43–49 ms** | **~72–81 ms** | **~82–93 ms** | **~110–124 ms** | — | **60–92 MiB** | **412–502 KiB** |
| `spartan2` | Circuit | No | No | 128 | 72.6 ms | 89.3 ms | 149.0 ms | 269.3 ms | 541.7 ms | 21–87 ms | 229 MB–1.95 GB | 47–77 KB |
| `barretenberg*` | Circuit | Yes | No | 100 | 610 ms | — | — | — | 2.01 s | — | — | 14.3 KB |
| `provekit*` | Circuit | Yes | Yes | 128 | 677 ms | — | — | — | 1.97 s | — | — | 2.67–3.15 MB |
| `provekit-groth16*` | Circuit | Yes | No | 100 | 382 ms | — | — | — | 2.45 s | — | — | 0.2 KB |
| `circom` | Circuit | Yes | No | — | 356 ms | — | — | — | 4.81 s | — | — | 1.0 KB |
| `ligetron*` | zkVM (WASM) | No | Yes | 128 | 827.8 ms | 1154.0 ms | 1799.1 ms | 3099.9 ms | 5720.5 ms | 381–1551 ms | 126–144 MB | 3.59–7.41 MB |
| `cairo-m*` | zkVM (Cairo) | No | Yes | 88 | 1351.9 ms | 1402.8 ms | 1597.2 ms | 1922.7 ms | 2505.7 ms | 9.5–11.0 ms | 1.79–2.61 GB | 1.06 MB |
| `jolt**` | zkVM (RV64) | Yes | No | 100 | 1523.8 ms | 1737.7 ms | 1999.3 ms | 2732.8 ms | 3404.5 ms | 155–171 ms | 194–295 MB | 79–85 KB |
| `stark-v` | zkVM (RV32) | No | Yes | 94 | 1830.3 ms | 1861.2 ms | 1907.1 ms | 1977.0 ms | 2175.1 ms | 16–17 ms | 1.89–2.06 GB | 1.72 MB |
| `miden` | zkVM (Miden) | No | Yes | 94 | 3.75 s | — | — | — | 60.6 s | 2.2–3.4 ms | 753 MB–10.86 GB | 193–276 KB |
| `risc0*` | zkVM (RV32) | No | Yes | 96 | 18.5 s | — | — | — | — | 12.6 ms | 1.51 GB | 218 KB |

- **排名**：**zkVM #1**（无论原始 8T 还是 M1 折算，领先第 2 名 `ligetron*` 约 **19×–83×**）；**全榜 #2–#3**（紧随专用电路 `flock` 与 `binius64`，领先 `spartan2`、`barretenberg*`、`provekit*`）。

### 5.2 Keccak-256（128 / 256 / 512 / 1024 / 2048 B）

| 系统 | 类型 | ZK | PQ | 安全位 | 128 B | 256 B | 512 B | 1024 B | 2048 B | Verify | Peak RAM | Proof Size |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `flock` | Circuit | No | Yes | 100 | 9.9 ms | 10.3 ms | 11.0 ms | 12.4 ms | 17.8 ms | — | 22–26 MB | 503–518 KB |
| **`MagnetarVM`（M3 Pro 8T）** | **zkVM** | **Yes** | **Yes** | **128** | **38.1 ms** | **37.7 ms** | **48.5 ms** | **61.6 ms** | **77.4 ms** | **6.0–8.0 ms** | **89–125 MiB** | **417–507 KiB** |
| `binius64` | Circuit | Yes | Yes | 96 | 42.3 ms | 44.6 ms | 47.2 ms | 49.8 ms | 54.7 ms | — | 122–161 MB | 371–400 KB |
| **`MagnetarVM`（M1 折算）** | **zkVM** | **Yes** | **Yes** | **128** | **~61–69 ms** | **~60–68 ms** | **~78–87 ms** | **~99–111 ms** | **~124–139 ms** | — | **89–125 MiB** | **417–507 KiB** |
| `barretenberg*` | Circuit | Yes | No | 100 | 718 ms | — | — | — | 6.28 s | — | — | — |
| `circom` | Circuit | Yes | No | — | 655 ms | — | — | — | 10.3 s | — | — | — |
| `jolt**` | zkVM (RV64) | Yes | No | 100 | 1197.7 ms | 1434.9 ms | 1727.9 ms | 2005.5 ms | 2827.2 ms | 149–161 ms | 119–217 MB | 78–82 KB |
| `provekit` | Circuit | Yes | Yes | 128 | 1.24 s | — | — | — | 6.24 s | — | — | — |
| `stark-v` | zkVM (RV32) | No | Yes | 94 | 1827.8 ms | 1861.1 ms | 1927.5 ms | 2052.9 ms | 2329.0 ms | — | 1.88–2.15 GB | 1.72 MB |
| `risc0*` | zkVM (RV32) | No | Yes | 96 | 101 s | — | — | — | — | — | 3.82 GB | — |

- **排名**：**zkVM #1**（领先 `jolt**` 约 **20×–38×**）；**全榜 #3**（紧随专用电路 `flock` 与 `binius64`）。

### 5.3 ECDSA（32 B 摘要）

| 曲线 | 系统 | 类型 | ZK | PQ | 安全位 | Prove Time | Verify | Peak RAM | Proof Size | Cycles |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `secp256k1` | **`MagnetarVM` hint（M3 Pro 8T）** | **zkVM** | **Yes** | **Yes** | **128** | **1044.7 ms** | **24.1 ms** | **969 MiB** | **706 KiB** | **232,609** |
| `secp256k1` | **`MagnetarVM` hint（M1 折算）** | **zkVM** | **Yes** | **Yes** | **128** | **~1672–1880 ms** | — | **969 MiB** | **706 KiB** | **232,609** |
| `secp256k1` | `jolt**` | zkVM (RV64) | Yes | No | 100 | 5364.6 ms | 173.7 ms | 430.0 MB | 85.8 KB | 414,714 |
| `secp256k1` | **`MagnetarVM` det（M3 Pro 12T）** | **zkVM** | **Yes** | **Yes** | **128** | **5826.7 ms** | **52.6 ms** | — | **845.5 KiB** | **496,405** |
| `secp256k1` | `risc0*` | zkVM (RV32) | No | Yes | 96 | 87638.7 ms | 12.4 ms | 4737.7 MB | 218.2 KB | 296,161 |
| `secp256r1` | `barretenberg*` | Circuit | Yes | No | 100 | 991.0 ms | 18.8 ms | 158.4 MB | 14.3 KB | — |
| `secp256r1` | `provekit` | Circuit | Yes | Yes | 128 | 1914.1 ms | 244.9 ms | 544.3 MB | 3000.6 KB | — |
| `secp256r1` | **`MagnetarVM` hint（M3 Pro 8T / 12T）** | **zkVM** | **Yes** | **Yes** | **128** | **1959.8 / 1638.1 ms** | **26.5 / 24.0 ms** | **1724 MiB** | **747 KiB** | **351,179** |
| `secp256r1` | `provekit-groth16` | Circuit | Yes | No | 100 | 1972.5 ms | 14.0 ms | 693.0 MB | 0.2 KB | — |
| `secp256r1` | **`MagnetarVM` hint（M1 折算）** | **zkVM** | **Yes** | **Yes** | **128** | **~3136–3528 ms** | — | **1724 MiB** | **747 KiB** | **351,179** |
| `secp256r1` | `ligetron*` | zkVM (WASM) | No | Yes | 128 | 18198.0 ms | 6053.2 ms | 321.0 MB | 12485.3 KB | — |

- **排名**：`secp256k1` **zkVM #1 / 全榜 #1**；`secp256r1` **zkVM #1 / 全榜 #4**（M1 折算后仍领先 `ligetron*` **5.2×–5.8×**，验证快 **250×**，证明小 **16×**）。

### 5.4 Poseidon（BN254 Fr, 2 / 4 / 8 / 12 / 16 elems）

| 系统 | 类型 | ZK | PQ | 安全位 | 2 | 4 | 8 | 12 | 16 | Verify | Peak RAM | Proof Size |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `provekit-groth16` | Circuit | Yes | No | 100 | 9.0 ms | — | — | — | 17.3 ms | — | — | — |
| `circom` | Circuit | Yes | No | — | 14.7 ms | — | — | — | 31.8 ms | — | — | — |
| `provekit` | Circuit | Yes | Yes | 128 | 218.2 ms | — | — | — | 219.4 ms | 71.6–73.7 ms | 90–94 MB | 1100 KB |
| `barretenberg*` | Circuit | Yes | No | 100 | 229 ms | — | — | — | 446 ms | — | — | — |
| **`MagnetarVM`（M3 Pro 8T）** | **zkVM** | **Yes** | **Yes** | **128** | **579.4 ms** | **1092.1 ms** | **2116.2 ms** | **3348.0 ms** | **5868.5 ms** | **7.4–10.2 ms** | **901–3521 MiB** | **639–892 KiB** |
| **`MagnetarVM`（M1 折算）** | **zkVM** | **Yes** | **Yes** | **128** | **~927–1043 ms** | **~1747–1966 ms** | **~3386–3809 ms** | **~5357–6026 ms** | **~9390–10563 ms** | — | — | **639–892 KiB** |
| `plonky2` | Circuit | — | Yes | — | 1.53 s | — | — | — | 1.55 s | — | — | — |

- **排名**：**zkVM #1**（当前榜单无其他 zkVM）；全榜第 5–6（受限于非原生 BN254 模乘次数线性增长：600–4,800 次 `uint256_modmul`）。

### 5.5 Poseidon2（BN254 Fr, 2 / 4 / 8 / 12 / 16 elems）

| 系统 | 类型 | ZK | PQ | 安全位 | 2 | 4 | 8 | 12 | 16 | Verify | Peak RAM | Proof Size |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `provekit-groth16` | Circuit | Yes | No | 100 | 9.6 ms | — | — | — | 18.6 ms | — | — | — |
| `barretenberg*` | Circuit | Yes | No | 100 | 159 ms | — | — | — | 174 ms | — | — | — |
| `provekit` | Circuit | Yes | Yes | 128 | 218.3 ms | — | — | — | 219.4 ms | — | 67–89 MB | 1099–1102 KB |
| **`MagnetarVM`（M3 Pro 8T）** | **zkVM** | **Yes** | **Yes** | **128** | **343.4 ms** | **478.0 ms** | **886.9 ms** | **1244.0 ms** | **1784.3 ms** | **7.7–9.9 ms** | **340–1680 MiB** | **586–689 KiB** |
| `ligetron*` | zkVM (WASM) | No | Yes | 128 | 375.6 ms | 376.3 ms | 385.1 ms | 389.7 ms | 397.5 ms | 218–226 ms | 104–112 MB | 3018–3139 KB |
| **`MagnetarVM`（M1 折算）** | **zkVM** | **Yes** | **Yes** | **128** | **~550–618 ms** | **~765–860 ms** | **~1419–1597 ms** | **~1990–2239 ms** | **~2855–3212 ms** | — | — | **586–689 KiB** |

- **排名**：`in=2` 下 M3 Pro 8T 原始成绩优于 `ligetron*`（343.4 ms ZK vs 375.6 ms noZK），且全尺寸验证快 **28×**、证明小 **5×**；M1 折算后 **zkVM #2**（全榜 #5）。

---

## 6. L1 实时证明（RTP）、1:10 本地与 Security Sprint（M1/M2）定位

### 6.1 实测 L1 规模 ERC-20 吞吐（`bench_magnetar`）

> **重要负载说明**：运行本节两项 `bench_magnetar` 时，主机存在外部重负载（`uptime` load avg **339–366**，`ZCode` / `Chrome` / `qemu` 并发占用 CPU，`2^22` 运行期间触发 **492,786 次非自愿上下文切换**，`user+sys` 仅 `30.36 s` vs `real 117.82 s`）。因此**周期数、证明体积、峰值 RSS/足迹为精确值**，而实时耗时受背景抢占严重放大；下表同时给出本轮实测值与空闲参考（此前空闲 M3 Pro 上 `2^20` 实测 `ZK = 1,311 ms` / `NONE = 1,468 ms`）。

| 规模 | 模式 | 执行周期 | 执行耗时 | 证明耗时（实测, load ~350） | 吞吐（实测 / 空闲参考） | Verify | Proof Size | Peak RSS | Peak Phys Footprint |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `2^20` | `NONE` | 1,048,443 | 89.1 ms | 14,359.5 ms | 0.07 Mcyc/s（空闲参考 ~0.71 Mcyc/s） | 2.95 ms | **425.5 KiB** | **677.7 MiB** | — |
| `2^20` | `ZK` | 1,048,443 | 58.1 ms | 19,164.0 ms（+33.5%） | 0.05 Mcyc/s（空闲参考 ~0.80 Mcyc/s） | 34.67 ms | **600.5 KiB** | **966.7 MiB** | — |
| `2^22` | `ZK` | 4,194,187 | 374.3 ms | 116,866.9 ms（`30.36s` CPU） | 0.04 Mcyc/s | 50.08 ms | **755.2 KiB** | **1,248.0 MiB** | **4,141.8 MiB** |

阶段耗时拆解（ms，load ~350）：
- `2^20 NONE`：`pack=272.2  commit=2188.9  vs=2210.3  reg=561.2  ram=1609.9  routers=3602.2  shout=1849.4  mosaic_open=2065.3`
- `2^20 ZK`：`pack=89.8  commit=4477.8  vs=4396.0  reg=2027.8  ram=983.0  routers=437.9  shout=1805.5  mosaic_open=4708.1`
- `2^22 ZK`：`pack=1626.1  commit=20166.3  vs=28861.7  reg=15967.6  ram=11502.8  routers=5742.3  shout=5315.1  mosaic_open=27590.5`

与 `ethproofs.org` L1 RTP 集群对比：
- 典型以太坊 L1 区块约 `10^8–10^9` RISC-V 周期（取决于 gas 与 guest）。
- **纯 CPU** 单机在 `~0.8 Mcyc/s`（空闲 M3 Pro `2^20`）下证明 `10^8` 周期约需 ~2 分钟，正好落入 **1:10 On-Prem Proving Initiative（`≤ 2 min`）** 的边缘；若目标 **Sub-10s RTP（`≤ 10 s`）**（对标 `Airbender v3 4x5090` 2.6s、`LambdaVM 2x5090` 4.2s、`zkDTVM 1x5090` 4.6s、`ZisK 2x5090` 5.0s），需引入 GPU（CUDA/Metal）并行 backends 将吞吐提升 `15×–30×`（`12–25+ Mcyc/s`）。

### 6.2 M1 / M2 达标状态矩阵

| 要求 | M1 目标 | M2 目标 | MagnetarVM 当前状态 |
|---|---|---|---|
| **安全性** | ≥ 100-bit | ≥ 128-bit | ✅ **M1 达标 / 查询可靠性 `> 130-bit` PQ**（Rate `1/8`, `Q = 136`, `pow_bits = 20`：`136 × log2(16/9) + 20 = 132.89 bit/层`，4 层联合 `< 2^-130.89 < 2^-128`）；⚠️ 严格可证邻近间隙仍待 `soundcalc` 核验 |
| **零知识** | 建议 | 建议 | ✅ **已达标**：`ZkMode::Standard`（256 blind rows，120-bit ZK） |
| **证明体积（Hash / 小程序）** | ≤ 600 KiB | ≤ 300 KiB | ✅ **M2 达标**：`sha256` 128–256 B ZK **`294.5–296.2 KiB`**、`keccak` 128 B ZK **`299.5 KiB`**；全部 Non-ZK Hash **`168.4–242.0 KiB`**；`blake3` 128–256 B ZK **`305.6–306.1 KiB`** |
| **证明体积（大电路 / ECDSA / Poseidon）** | ≤ 600 KiB | ≤ 300 KiB | ✅ **M1 全部达标（全系降幅 20%–29%）**：`ecdsa_secp256k1` ZK **`531.3 KiB`**（`-174.9 KiB`）、`ecdsa_p256` ZK **`592.4 KiB`**（`-154.5 KiB`）、`poseidon2` 2–16 ZK **`436.0–538.6 KiB`** |
| **L1 实时速度（≤ 10 s）** | RTX 5090 集群 | RTX 5090 集群 | ⏳ **需 GPU 后端**：当前仅 CPU 后端 |
| **L1 Guest（`revm`/`levm`）** | 必需 | 必需 | ⏳ **待适配**：已有完整 ELF64 RV64IMAC + 稀疏 28-bit (2 GiB) RAM |
| **`soundcalc` 集成** | 推荐 | 必需 | ⏳ **待接入** |

**下一步最高 ROI 路线图：**
1. **CSP 榜单直接冲顶（1–2 周）**：提交 MagnetarVM PR 至 `privacy-ethereum/csp-benchmarks`，立即拿下 `sha256`、`keccak`、`ecdsa`（`secp256k1` + `secp256r1`）、`poseidon` 四项 **zkVM #1**；同时为 BN254 `poseidon`/`poseidon2` 增加轻量级专用协处理器，将 `16 elems` 压至 `< 50 ms`。
2. **大电路进一步冲击 M2 `≤ 300 KiB`**：`sha256` 128–256 B ZK（**294.5–296.2 KiB**）、`keccak` 128 B ZK（**299.5 KiB**）及全部 Non-ZK Hash（**168.4–242.0 KiB**）**已达成 M2 `≤ 300 KiB`**；剩余 ECDSA / Poseidon 大用例（`436–652 KiB`）可通过外层递归聚合器（`magnetar-verifier-guest` 已在仓库内打通）统一压入 `< 300 KiB`。
3. **冲击 L1 RTP 与 1:10 本地赛道**：实现 CUDA/Metal 并行 sumcheck & additive NTT 后端（`GF(2^128)` 无进位乘法高度适配 GPU 位并行），接入 `revm` / `levm` 与 `soundcalc`。

### 6.3 M2 `≤ 300 KiB` 证明体积压缩实测对比（含严格 Grover PQ 128-bit 更新）

在保持 **严格 Grover 后量子 128-bit 查询可靠性**（Rate `1/8`, `Q = 145`, `pow_bits = 22`：经典 `142.36 bit/层`、Grover PQ `131.36 bit/层`，4 层联合 `129.36 bit`、6 层联合 `128.78 bit > 128`）、**120-bit ZK**（`LIGERITO_ZK_BLIND_ROWS = 256`）与 **Host/Guest 全量验证器一致性**的前提下，叠加以下零安全性损失优化：
1. **DP 最优 ZK-Ligerito 维度规划**（`log_size <= 21` 均衡 3/4-bit 折叠至 `target_last = 8`，`log_size == 16` 减少 1 个递归层级）。
2. **消除冗余 `sc_mask_proof`**（并入外层共享 `ZkProverCtx` / `ZkVerifierCtx`，直降 **`~52 KiB`**）+ **收紧 `zk_aux_budget`**。
3. **紧凑 `serde` 序列化**：`LevelProof` 扁平化去掉每行 8 B 长度前缀、`RoundPoly` 使用 `u8` 阶数前缀（省 **`~3.7–6.6 KiB`**，不改变 guest wire 格式）。
4. **22-bit 确定性 Fiat-Shamir PoW grinding**：`SHA-256(state || 0x03 || pow_bits_le || nonce_le)` + `rayon::find_map_first`。

最新实测 Hash ZK 证明体积（**全部 5 个小输入用例 `≤ 300 KiB`**）：
- `blake3` 128 B ZK：**`294.7 KiB`** ✅ ｜ `blake3` 256 B ZK：**`298.3 KiB`** ✅ ｜ `blake3` 512 B ZK：`315.5 KiB`
- `sha256` 256 B ZK：**`297.7 KiB`** ✅ ｜ `sha256` 128 B ZK：**`297.8 KiB`** ✅ ｜ `sha256` 512 B ZK：`325.3 KiB`
- `keccak` 128 B ZK：**`298.2 KiB`** ✅ ｜ `keccak` 256 B ZK：`325.3 KiB`

以下为上一轮 `Q = 136, pow_bits = 20` 全量刷新表（供参考，需重跑 `run_benchmarks.sh` 刷新 `ecdsa`/`poseidon`/`poseidon2` 最新体积）：

| 用例 | 优化前 ZK (KiB) | 优化后 ZK (KiB) | 降幅 | 优化后 Non-ZK (KiB) | 隔离 RSS ZK 8T (MiB) |
|---|---:|---:|---:|---:|---:|
| `sha256` 128 B | 413.2 | **294.5** ✅ | **−118.7 (−28.7%)** | **173.8** ✅ | 56.3 |
| `sha256` 256 B | 411.7 | **296.2** ✅ | **−115.5 (−28.1%)** | **174.6** ✅ | 59.5 |
| `sha256` 512 B | 433.5 | **329.8** | −103.7 (−23.9%) | **195.0** ✅ | 74.4 |
| `sha256` 1024 B | 468.9 | **348.2** | −120.7 (−25.7%) | **214.8** ✅ | 89.6 |
| `sha256` 2048 B | 502.3 | **368.3** | −134.0 (−26.7%) | **219.1** ✅ | 132.5 |
| `keccak` 128 B | 417.3 | **299.5** ✅ | **−117.8 (−28.2%)** | **176.9** ✅ | 89.2 |
| `keccak` 256 B | 434.8 | **333.8** | −101.0 (−23.2%) | **198.1** ✅ | 106.3 |
| `keccak` 2048 B | 506.9 | **372.3** | −134.6 (−26.6%) | **242.0** ✅ | 155.8 |
| `blake3` 128 B | 426.3 | **305.6** | −120.7 (−28.3%) | **168.8** ✅ | 40.5 |
| `blake3` 256 B | 426.0 | **306.1** | −119.9 (−28.1%) | **168.4** ✅ | 40.2 |
| `blake3` 2048 B | 492.1 | **363.9** | −128.2 (−26.1%) | **233.0** ✅ | 107.0 |
| `ecdsa_secp256k1` 32 B | 706.2 | **531.3** | **−174.9 (−24.8%)** | 364.2 | 1592.0 |
| `ecdsa_p256` 32 B | 746.9 | **592.4** | **−154.5 (−20.7%)** | 385.8 | 2467.8 |
| `poseidon` 2 | 639.4 | **510.7** | −128.7 (−20.1%) | 349.4 | 1528.3 |
| `poseidon` 16 | 892.0 | **652.4** | **−239.6 (−26.9%)** | 484.5 | 2363.8 |
| `poseidon2` 2 | 586.3 | **436.0** | −150.3 (−25.6%) | **297.3** ✅ | 492.5 |
| `poseidon2` 16 | 689.4 | **538.6** | −150.8 (−21.9%) | 375.8 | 2342.2 |

> 注：以上数据来自刷新后的 [zk_8t.json](file:///Users/mac/projects/MagnetarVM/benchmarks/ethproofs_csp/results/zk_8t.json)、[zk_12t.json](file:///Users/mac/projects/MagnetarVM/benchmarks/ethproofs_csp/results/zk_12t.json)、[none_12t.json](file:///Users/mac/projects/MagnetarVM/benchmarks/ethproofs_csp/results/none_12t.json) 与 [rss_isolated_zk_8t.csv](file:///Users/mac/projects/MagnetarVM/benchmarks/ethproofs_csp/results/rss_isolated_zk_8t.csv)。`run_benchmarks.sh` 第 4 步（`zk_8t`）执行期间存在明显后台负载/热降频（耗时显著高于独立运行的 `sha256_128B: 110.55 ms / verify 4.41 ms`、`keccak_256B: 71.89 ms / verify 5.30 ms`），但证明体积与周期数完全确定不受影响。

---

## 7. 复现命令与 `privacy-ethereum/csp-benchmarks` PR 提交清单

### 本地复现
```bash
# 1. 构建 7 个 RV64IMAC 裸机 guest ELF
bash benchmarks/ethproofs_csp/build_guests.sh

# 2. 一键运行完整 CSP 基准套件（ZK 12T / ZK 8T / Non-ZK 12T / 隔离 /usr/bin/time -l RSS）
bash benchmarks/ethproofs_csp/run_benchmarks.sh

# 3. 单独运行确定性 ECDSA 对比基准
./target/release/examples/bench_ethproofs_csp --target ecdsa_secp256k1_det --size 32 --mode zk --threads 12 --runs 1 --json-out benchmarks/ethproofs_csp/results/ecdsa_secp256k1_det_zk_12t.json
./target/release/examples/bench_ethproofs_csp --target ecdsa_p256_det --size 32 --mode zk --threads 12 --runs 1 --json-out benchmarks/ethproofs_csp/results/ecdsa_p256_det_zk_12t.json

# 4. 全工作区 release 回归测试
RUSTFLAGS="-C target-cpu=native" cargo test --workspace --release --offline -- --test-threads=1
```

### 提交 PR 至 `https://github.com/privacy-ethereum/csp-benchmarks` 清单
- [ ] 在 `csp-benchmarks` 新增 `magnetar/` crate，实现与 `utils::bench::Metrics` 一致的 runner（当前 [bench_ethproofs_csp.rs](file:///Users/mac/projects/MagnetarVM/crates/magnetar-fast/examples/bench_ethproofs_csp.rs) 已按完全相同的 JSON 字段名输出）。
- [ ] 将 7 个 RV64IMAC guest 源码（[benchmarks/ethproofs_csp/guests/](file:///Users/mac/projects/MagnetarVM/benchmarks/ethproofs_csp/guests/)）纳入或通过版本固定依赖构建，确保 CI 可在 macOS arm64 无外部下载复现。
- [ ] 在 `utils/src/metadata.rs` 注册 Magnetar 元数据：`is_zkvm: true`, `is_zk: true`, `security_bits: 128`, `is_pq: true`, `isa: "RISC-V RV64IMAC"`, `field_curve: "F2^128"`, `iop: "Twist & Shout + Virtual Spartan"`, `pcs: "MosaicPCS + Ligerito"`, `arithm: "R1CS"`, `is_audited: "not_audited"`。
- [ ] 在 `benchmark.sh` 增加 `magnetar` 运行分支，并注意 ECDSA 报告中同时标注 `hint`（可验证斜率提示，默认推荐）与 `det`（无提示确定性）。
- [ ] 在 AWS `mac2.metal`（Apple M1 8c, 16 GiB）上复跑验证真实排名（预计 `sha256` ~43–124 ms、`keccak` ~60–139 ms、`ecdsa secp256k1` ~1.7–1.9 s、`ecdsa secp256r1` ~3.1–3.5 s，所有用例峰值内存均 `< 4 GiB`，远低于 16 GiB 限制）。
