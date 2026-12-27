# MagnetarVM

基于二进制扩域 $\mathbb{F}_{2^{128}}$ 与标准 SHA-256 的高速后量子 **RV64IMAC** zkVM，忠实实现 **Magnetar**（[papers/magnetar-2026-2423.pdf](papers/magnetar-2026-2423.pdf)）Construction 1–3，完整支持 **11 个专用 Dual-R1CS 密码学与代数预编译协处理器**、$O(1)$ 边界多段 Continuation、自指树状递归 / IVC、可选 **CUDA GPU 加速后端**、**120-bit 零知识层**（`ZkMode::Standard`），以及**五层零 `sorry` 纯 Lean 4 形式化密码学安全证明库**（[`formal/`](formal/)）。

> 英文版请见 [README.md](README.md) · 安全策略请见 [SECURITY.md](SECURITY.md) · 详细文档请见 [docs/README.md](docs/README.md)

## 目录结构

- `formal/`：**7,000+ 行纯 Lean 4（`v4.32.0`）形式化密码学证明库**（`0` 外部依赖、`0 sorry`、`0` 自定义公理、`0 native_decide`），在构建期由 [`AxiomCheck.lean`](formal/MagnetarFormal/AxiomCheck.lean) 通过 `#print axioms` 机械审计公理闭包，并由 [`lean_formal_parity.rs`](crates/magnetar-fast/tests/lean_formal_parity.rs) 调用编译产物 `magnetar_check` 与 Rust 核心算子逐位差分对标。
- `crates/magnetar-fast`：Magnetar Construction 1–3 核心证明器、纯声明验证器、多段续传、树状递归编排、可选 CUDA GPU 后端与 120-bit 零知识层：
  - **PCS 与密码学原语**：`field.rs`（ARMv8 NEON `vmull_p64` / x86_64 `PCLMULQDQ` $\mathbb{F}_{2^{128}}$ 算术、延迟归约点积与 `product2_sum`、原地零分配折叠 `fold_lsb_in_place`）、`merkle.rs`（ARMv8 `vsha256*` 硬件加速 Merkle 树 ~8.5 GB/s、4 路硬件 SHA-256 PoW 碰撞搜索与剪枝证明）、`ntt.rs` & `ligerito.rs`（缓存分块加法 NTT + DP 最优维度 Ligerito / ZK-Ligerito：Rate `1/8`、`Q = 145` 次查询 + `22-bit` Fiat–Shamir PoW，提供 `> 128-bit` Grover 后量子查询可靠性与 `≤ 300 KiB` M2 证明体积；512 MiB 以上自动启用流式码字承诺）、`mosaic.rs`（MosaicPCS + Diamond–Posen 环切换，全局单承诺 `cm_G` 与单次打开）。
  - **CUDA GPU 加速后端（`--features cuda`）**：`gpu.rs` & `cuda/magnetar_kernels.cu`（零外部依赖动态加载 `libcuda` / `nvcuda`，四步 `256×8` 共享内存 SoA-LUT 加法 NTT、融合寄存器驻留 Davies–Meyer SHA-256 叶节点哈希、GPU 22-bit SHA-256 中间态 PoW 搜索、显存驻留 `GpuCommit` 复用池，以及零寄存器溢出的 5 数组 Dual-R1CS 与 ZK 掩码 Gruen Sum-check）。
  - **RV64IMAC CPU、内存与分析工具**：`rv64i.rs` & `virtual_spartan.rs`（完整 RV64I + RV64M + 22 条 RV64A 原子指令 + RV64C 压缩指令展开、严格对齐与不可证 `trap_mpc` 陷阱隔离、电路内 `REG_HINT_REM` 私密输入剩余长度约束、全面硬化的 `PreprocessedRom::validate()`、Dual SIMD R1CS 与 Construction 2 Virtual Spartan）、`twist_shout.rs` & `router.rs`（线性时间稀疏-转-稠密 `BinaryTwist`、批处理 `BinaryShout`、特征 2 Frobenius 三次独热校验、Shift/Store `BinaryRouter`）、`sparse_ram.rs`（4 KiB 分页稀疏 RAM，最高支持 28-bit / 2 GiB）、`elf.rs`（硬化零依赖 RISC-V ELF64 加载器）、`profiler.rs`（周期/指令/RAM/符号热点分析器）。
  - **GKR 总线与 11 个预编译协处理器**：`bus.rs`（带根乘积非零强制校验的特征 2 $\mathbb{F}_{2^{128}}$ GKR 累乘总线）、`muldiv.rs`（原生 13 指令 RV64M 协处理器），以及 `precompile/` 下的 11 个比特级/位切片 Dual-R1CS 协处理器：`SYS_SHA256_COMPRESS`、`SYS_KECCAK_PERMUTE`、`SYS_BLAKE3_COMPRESS`、`SYS_UINT256_MODMUL`（Carry-Save + $8\times 16$ Kronecker 256-bit 模乘）、`SYS_GF128_MUL`、`SYS_GF128_DOT16`、`SYS_GF128_MUL16`、`SYS_MUL32_8`、`SYS_NTT_BFLY8`、`SYS_M31_MUL8` 与 `SYS_GFB254_MUL`（零 $s_1$ $\mathbb{F}_{2^{254}}$ 二元塔域乘法）。
  - **多段续传与自指树状递归**：`mem_cont.rs`（跨段 $O(1)$ 边界离线内存校验 `TAG_MEM_CONT`，含 ZK `m_init_eval` 盲化）、`continuation.rs`（并行固定窗口 `prove_segmented` / `prove_segmented_zk`，全段强制 `DeltaLinkProof` 与 ZK 伸缩闭合盐环边界隐私保护）、`guest_wire.rs`、`tree_recursion.rs`（`CommittedProof`、`CommittedZkProof`、`RecursiveProver` 与带应用 VK 绑定的 `ContinuationRecursiveProver`）。
  - **120-bit 零知识层**：`rng.rs`（`ZkMode`、脱敏 SHA-256 CTR DRBG `ZkRng`）、`zk_sumcheck.rs`（单 Merkle 树合并的 `ZkSmallVectorPcs`、Libra 风格 `Char2MaskPoly` 掩码 Sum-check、Beaver `BlindedProductProof` 与零线宽开销 `prove_nonzero`、共享 `ZkProverCtx` / `ZkVerifierCtx`）及 `tests/zk_e2e.rs`。
- `crates/magnetar-guest`：面向应用开发者的 `#![no_std]` Guest 运行时、系统调用封装、`io::commit_digest` / `HintTape` 读取器、基于 LLL 短向量分解 + 可验证仿射斜率提示的 `secp256k1` / `P-256` ECDSA（`ec.rs`），以及稀疏/延迟归约 `BN254 Fr` Poseidon 与 Poseidon2（`poseidon.rs`）。
- `crates/magnetar-verifier-guest` & `crates/magnetar-recursion-guest`：零依赖 `#![no_std]` 验证器（支持 `Non-ZK`、`120-bit ZK` 与多段续传 Lift/Join），通过 `build-elf.sh` 编译为 6 个纯 RV64I（`riscv64i-unknown-none-elf`）裸机递归验证器固件。
- `crates/magnetar-sdk`、`crates/cargo-magnetar`、`crates/magnetar-verifier-wasm` & `contracts/`：宿主高层 SDK 与分布式多机续传协调器、`cargo magnetar` CLI、WebAssembly 验证器，以及链上 BN254 Groth16 结算验证合约（[`MagnetarVerifier.sol`](contracts/src/MagnetarVerifier.sol)）。
- `benchmarks/ethproofs_csp` & `benchmarks/stark_comparison`：可复现的 **Ethproofs 客户端证明（CSP）打榜基准套件**（[`benchmarks/ethproofs_csp/REPORT.md`](benchmarks/ethproofs_csp/REPORT.md)）与跨系统 STARK/zkVM 同机评测套件（对比 **Stwo v2.3.0**、**SP1 v5.2.4**、**RISC Zero v3.2.0**，见 [`benchmarks/stark_comparison/REPORT.md`](benchmarks/stark_comparison/REPORT.md)）。

## 项目里程碑状态

全部核心协议、ISA 扩展、预编译协处理器、120-bit 零知识、自指树状递归、CUDA GPU 后端、客户端打榜基准及 Lean 4 形式化安全证明均已落地，工作区 `163+` 项单元、客户机一致性、裸机递归与形式化差分回归测试 **0 失败**：

| 里程碑 | 范围 | 状态 | 核心成果 |
|---|---|---:|---|
| **核心协议与 PCS** | Construction 1–3 + Grover PQ `128-bit` M2 PCS | 已完成 | MosaicPCS + 环切换 + DP 最优 Ligerito（Rate `1/8`, `Q = 145`, `pow_bits = 22`：单层经典 `142.4-bit` / Grover PQ `131.4-bit`）；512 MiB 流式阈值将 $2^{22}$ 峰值内存从 `4.46 GiB` 压降至 **`2.43 GiB`**。 |
| **RV64IMAC 与加载器** | 完整指令集、2 GiB 稀疏 RAM 与分析器 | 已完成 | RV64I + RV64M + 22 条 RV64A 原子指令 + RV64C 压缩指令、28-bit（2 GiB）分页 `SparseInitialRam`、硬化 ELF64 加载器与 `PreprocessedRom::validate()`。 |
| **11 个预编译协处理器** | GKR 总线与 64 路位切片 Dual-R1CS | 已完成 | 扁平 CSR + 64 路位切片证明器覆盖 `SHA-256`、`Keccak`、`BLAKE3`、Carry-Save/Kronecker `UINT256`（Witness 与 $s_1$ 减半）、`GF(2^128)`（`mul`/`dot16`/`mul16`）、`MUL32×8`、`NTT_BFLY8`、`M31×8` 与零 $s_1$ `GF(2^254)`。 |
| **多段续传与树递归** | $O(1)$ 跨段内存连接与 6-ELF 自指递归 | 已完成 | 并行 `prove_segmented` / `prove_segmented_zk`、`TAG_MEM_CONT` + `MemScrub`、`CommittedRom`、6 个裸机纯 RV64I Lift/Join/IVC 验证固件，以及 SDK/WASM/Solidity 验证器。 |
| **120-bit 零知识层** | 单树 `ZkSmallVectorPcs` 与零泄漏递归 | 已完成 | `ZkSmallVectorPcs` 单 Merkle 树合并（`-20 KiB`）、共享上下文掩码 Sum-check 与 Beaver 乘法三元组、盲化 `MemCont`、闭合盐环 ZK 递归续传，$2^{20}$–$2^{22}$ 周期实现零耗时/零内存额外开销。 |
| **CUDA GPU 后端** | 四步 SoA-LUT NTT、GPU PoW 与 ZK Sum-check | 已完成 | $2^{22}$ Ligerito GPU 承诺仅 `70.6 ms`，GPU PoW + Ligerito 打开提速 `5.0×–8.6×`（$2^{22}$ 仅 `31.3 ms`），零寄存器溢出 5 数组 Dual-R1CS 与 ZK 掩码 Gruen Sum-check。 |
| **Lean 4 证明与安全审计** | 五层形式化安全证明 + 12 项审计加固 | 已完成 | `7,059` 行纯 Lean 4 零 `sorry` 证明库 + 全量修复 12 项安全审计发现（`CRITICAL-1`、`HIGH-1..4`、`MEDIUM-1..5`、`LOW-1..2`），覆盖 Host、裸机递归 ELF、WASM、SDK 与 Solidity。 |

---

## Lean 4 形式化密码学验证（`formal/`）

MagnetarVM 在 [`formal/`](formal/) 目录下内置了一套零外部依赖（不依赖 Mathlib）的五层 **纯 Lean 4（`v4.32.0`）** 密码学形式化规范与可靠性（Soundness）/ 零知识（HVZK）证明套件：**`0 sorry`、`0` 自定义 `axiom`、`0 native_decide`（`Lean.ofReduceBool`）**。每次执行 `lake build` 时，[`AxiomCheck.lean`](formal/MagnetarFormal/AxiomCheck.lean) 均通过 `#print axioms` 机械验证全部核心定理仅依赖 Lean 4 标准内核公理（`[propext, Classical.choice, Quot.sound]`）；同时 Rust 集成测试 [`lean_formal_parity.rs`](crates/magnetar-fast/tests/lean_formal_parity.rs) 直接调用编译生成的 `magnetar_check` 二进制，对域参数、NTT 旋转因子、协处理器约束规范与安全回归用例进行逐位交叉校验。

| 验证层级 | Lean 4 模块 | 对应验证的 Rust 模块 | 核心机器验证定理 |
|---|---|---|---|
| **Layer 1：二元域代数、NTT 与环切换** | [`Field.lean`](formal/MagnetarFormal/Field.lean), [`FieldIrred.lean`](formal/MagnetarFormal/FieldIrred.lean), [`Ntt.lean`](formal/MagnetarFormal/Ntt.lean), [`RingSwitch.lean`](formal/MagnetarFormal/RingSwitch.lean) | `field.rs`, `ntt.rs`, `mosaic.rs` | 构造性多项式 Bézout 引理与 Rabin 不可约判别定理 `polyP_isIrred`（证毕 $X^{128}+X^7+X^2+X+1$ 在 $\mathbb{F}_2$ 上不可约，从而无零因子 `gfMul_eq_zero_iff` 且 `gfMul_gfInv` 逆元完备）、硬件算子等价性 `mulKaratsubaNeon_eq_gfMul` / `mulFixedNeon_eq_gfMul` / `reduceNeon_eq`、加法 NTT 可逆性 `nttButterfly_left_inv` 以及 Diamond–Posen 环切换恒等式 `ringSwitch_hypercube_sum_identity`。 |
| **Layer 2：协处理器 Dual-R1CS 与 MulDiv** | [`Coprocessor.lean`](formal/MagnetarFormal/Coprocessor.lean) | `precompile/*.rs`, `muldiv.rs` | 位切片等价定理 `s1Row_iff_gf128_r1cs`、常数 1 列拆分 `col_const_one_split_sound`、$8\times 16$ Kronecker 无模回绕定理 `kronecker8x16_s2_sound`（次数 $\le 127 < 128$）、`uint256_modmul_active_row_unique`、`gfb254_canonical_127bit_out`、`sha256_csa32_mod_exact`、`keccak_chi_iota_sound`、`m31_canonical_lt_prime` 以及 RV64M 除零/有符号溢出唯一解定理 `muldiv_b_is_zero_unique` / `muldiv_div_by_zero_scratch_independent`。 |
| **Layer 3：Transcript、Ligerito PQ 与 120-bit HVZK** | [`PcsZk.lean`](formal/MagnetarFormal/PcsZk.lean) | `transcript.rs`, `merkle.rs`, `ligerito.rs`, `zk_sumcheck.rs` | 无前缀碰撞单射编码 `encodeTranscript_injective`、`merklePath_binding`、省略 $c_1$ 项和校验 `roundPoly_eval0_xor_eval1_eq_claim`、构造性三次多项式根上界 `deg3_at_most_three_roots`、`ligerito_classical_142bit_soundness`、`ligerito_grover_pq_128bit_soundness`（$>131 \ge 128$ bit 后量子）、`char2MaskPoly_total_sum`、Beaver 盲化乘积可靠性 `blindedProduct_soundness_at_most_one_challenge`（误差 $\le \frac{1}{2^{128}-1}$）、完美 HVZK 双射 `blindedProduct_hvzk_bijection` 与 `zkSmallDims_sound`。 |
| **Layer 4：Shout、Twist、CPU R1CS 与 GKR 总线** | [`CpuMemBus.lean`](formal/MagnetarFormal/CpuMemBus.lean) | `twist_shout.rs`, `rv64i.rs`, `router.rs`, `bus.rs` | 特征 2 Frobenius 三次独热充要主定理 **`binaryShout_cubic_one_hot_iff`**（彻底排除一切 $\|S\| \ge 2$ 偶数抵消作弊支撑集）、`binaryTwist_unroll_and_raw`、`x0_zero_invariant_under_valid_rom`、`binaryRouter_shift64_sound` 以及非零根乘积定理 `gkrTreeProd_nonzero_forces_all_leaves_nonzero`。 |
| **Layer 5：ZK 输出子立方体过滤与跨段续传** | [`Continuation.lean`](formal/MagnetarFormal/Continuation.lean) | `continuation.rs`, `mem_cont.rs`, `tree_recursion.rs` | 单段 ZK 输出寄存器投影零泄漏与绑定定理 `committedZk_deltaLink_privacy_and_binding`（仅绑定 `x36..x39`，其余 60 个私有寄存器权重恒为 0）、跨段离线内存因果链主定理 **`memCont_causal_chain_exact`**，以及全段 `DeltaLinkProof` 端到端续传可靠性定理 **`segmented_fixed_end_to_end_soundness`**。 |

---

## 实测性能基准

> **安全参数与硬件说明**：除第 5 节历史横向对比另有注明外，下文全部实测数据均运行在 **Rate `1/8`（`LIGERITO_LOG_INV_RATE = 3`）、`Q = 145` 次查询 + `22-bit` Fiat–Shamir PoW**（单层经典 `142.36-bit` / Grover 后量子 `131.36-bit` 查询可靠性，6 层联合仍达 `128.78-bit`；$\mathbb{F}_{2^{128}}$ 上 BCIKS20 UDR 保守安全位 `~104–110 bit`）以及 **120-bit 零知识**（`ZkMode::Standard`, `LIGERITO_ZK_BLIND_ROWS = 256`）配置下。本地 CPU 平台为 **Apple M3 Pro**（6 P-cores @ 4.05 GHz + 6 E-cores，36 GiB 内存，150 GB/s 带宽，原生 `arm64`）；论文参考数据（[papers/magnetar-2026-2423.pdf](papers/magnetar-2026-2423.pdf)）基于 **Apple M4 Max**（12 P-cores @ 4.5 GHz，546 GB/s 带宽，Non-ZK）。

### 1. Ethproofs 客户端证明（CSP）基准套件（`120-bit ZK` + Grover PQ `128-bit`，8 线程）

使用 [`bench_ethproofs_csp.rs`](crates/magnetar-fast/examples/bench_ethproofs_csp.rs)（`--mode zk --threads 8`，对齐 Ethproofs 官方参考机 `mac2.metal` Apple M1 的 8 核线程数），通过单段 `prove_single_segment_with_hints_zk` / `verify_single_segment_zk`（`CommittedZkProof`）端到端测量；与榜单各系统的详细对比见 [`benchmarks/ethproofs_csp/REPORT.md`](benchmarks/ethproofs_csp/REPORT.md)：

| 赛道 | 变体 / 输入规模 | ZK 证明耗时 (8T) | ZK 验证耗时 | ZK 证明体积 | 客户机周期（填充后） | 预编译调用数 | Guest ELF |
|---|---|---:|---:|---:|---:|---:|---:|
| **`sha256`** | `128 / 256 / 512 B` | **49.8 / 56.3 / 65.2 ms** | **3.7–4.2 ms** | **274.0 / 274.0 / 297.8 KiB** *(≤ 300 KiB M2)* | `1,165–3,005` ($2^{11}$–$2^{12}$) | `3 / 5 / 9` | 16.6 KiB |
| **`sha256`** | `1024 / 2048 B` | **92.1 / 81.8 ms** | **4.0–4.2 ms** | **326.0 / 348.6 KiB** | `5,450–10,335` ($2^{13}$–$2^{14}$) | `17 / 33` | 16.6 KiB |
| **`keccak`** | `128 / 256 / 512 B` | **36.7 / 44.2 / 82.6 ms** | **4.4–4.5 ms** | **277.4 / 301.4 / 327.7 KiB** | `1,598–4,924` ($2^{11}$–$2^{13}$) | `1 / 2 / 4` | 16.4 KiB |
| **`keccak`** | `1024 / 2048 B` | **127.8 / 81.8 ms** | **4.6–4.7 ms** | **332.3 / 350.9 KiB** | `9,349–18,223` ($2^{14}$–$2^{15}$) | `8 / 16` | 16.4 KiB |
| **`blake3`** | `128 / 256 / 512 B` | **37.5 / 65.8 / 40.8 ms** | **2.9 ms** | **274.4 / 272.0 / 294.2 KiB** *(≤ 300 KiB M2)* | `2,704–5,798` ($2^{12}$–$2^{13}$) | `2 / 4 / 8` | 19.8 KiB |
| **`blake3`** | `1024 / 2048 B` | **72.5 / 78.1 ms** | **3.1 ms** | **318.1 / 339.1 KiB** | `9,916–18,568` ($2^{14}$–$2^{15}$) | `16 / 33` | 19.8 KiB |
| **`ecdsa`** | `secp256k1`（`32 B`，斜率提示） | **566.5 ms** | **19.8 ms** | **492.5 KiB** | `181,302` ($2^{18}$) | `509` (`uint256`) | 63.3 KiB |
| **`ecdsa`** | `secp256r1 / P-256`（`32 B`，斜率提示） | **585.7 ms** | **20.2 ms** | **493.4 KiB** | `222,246` ($2^{18}$) | `811` (`uint256`) | 51.3 KiB |
| **`poseidon`** | `BN254 Fr`（`2 / 4 / 8 / 12 / 16` 元素） | **384.8 / 625.5 / 1,186.3 / 1,487.0 / 2,213.1 ms** | **6.0–6.5 ms** | **437.9 – 592.1 KiB** | `32,889–260,484` ($2^{16}$–$2^{18}$) | `599–4,792` (`uint256`) | 42.0 KiB |
| **`poseidon2`** | `BN254 Fr`（`2 / 4 / 8 / 12 / 16` 元素） | **165.9 / 257.3 / 482.7 / 683.2 / 850.9 ms** | **5.6–6.4 ms** | **378.2 – 483.2 KiB** | `20,868–163,529` ($2^{15}$–$2^{18}$) | `240–1,920` (`uint256`) | 23.8 KiB |

- **客户端峰值内存（`sha256` 128–2048 B，10 轮独立 `/usr/bin/time` 均值）**：**`69.5 – 132.5 MiB`**（含 ECDSA 与 Poseidon 在内的全套负载峰值内存均 `< 2.5 GiB`，远低于 16 GiB 客户端门槛）。

### 2. 跨规模端到端扩展与零知识开销（`bench_magnetar`，Apple M3 Pro）

#### 跨规模性能与 120-bit ZK 对比（`erc20-mixed-block`）

| 规模 | 模式 / 参考基线 | Prove 时间 | 吞吐 (Mcyc/s) | Verify 时间 | 证明大小 | 峰值内存 (`RSS` / `phys_footprint`) |
|---|---|---:|---:|---:|---:|---:|
| $2^{16}$ | 论文（M4 Max 12P, Non-ZK） | 35 ms | 1.87 | 8.0 ms | 380 KiB | 0.20 GiB |
| $2^{16}$ | **`magnetar-fast` (M3 Pro 6T, Non-ZK / 120-bit ZK)** | **165.2 / 116.3 ms** *(其余 ZK 负载 88.3–156.5 ms)* | **0.40 / 0.56** *(最高 0.74)* | **1.07 / 1.38 ms** | **241.6 / 319.0 KiB** | **0.15 / 0.17 GiB** |
| $2^{18}$ | 论文（M4 Max 12P, Non-ZK） | 59 ms | 4.44 | 9.0 ms | 462 KiB | 0.40 GiB |
| $2^{18}$ | **`magnetar-fast` (M3 Pro 8T, Non-ZK / 120-bit ZK)** | **283.7 / 258.4 ms** | **0.92 / 1.01** | **1.23 / 1.54 ms** | **289.1 / 377.1 KiB** | **0.59 / 0.68 GiB** |
| $2^{20}$ | 论文（M4 Max 12P, Non-ZK） | 157 ms | 6.68 | 10.0 ms | 529 KiB | 1.60 GiB |
| $2^{20}$ | **`magnetar-fast` (M3 Pro 8T, Non-ZK / 120-bit ZK)** | **885.1 / 862.5 ms** | **1.18 / 1.22** | **1.33 / 1.60 ms** | **345.5 / 436.5 KiB** | **0.92 / 1.01 GiB** |
| $2^{22}$ | 论文（M4 Max 12P, Non-ZK） | 547 ms | 7.2–8.7 | 11–13 ms | ~600 KiB | 6.0–6.8 GiB *(优化 4.0 GiB)* |
| $2^{22}$ | **`magnetar-fast` (M3 Pro 12T, Non-ZK / 120-bit ZK)** | **3,048.5 / 2,983.8 ms** | **1.38 / 1.41** | **1.61 / 2.06 ms** | **442.6 / 559.8 KiB** | **2.43 / 2.43 GiB** |

> *说明*：$2^{16}$ 小规模下 22-bit 确定性 Fiat–Shamir PoW 搜索根据哈希抽样带有约 ~20–60 ms 的随机尾延迟；在 $2^{20}$–$2^{22}$ 主力规模下，共享上下文 `ZkProverCtx` + 单树 `ZkSmallVectorPcs` 实现了**近乎零耗时开销与零额外内存开销的 120-bit 零知识证明**，同时相比 v1 将 $2^{22}$ 峰值内存降低了 **45.5%**（`4.46 GiB -> 2.43 GiB`），ZK 证明体积缩减了 **26%–33%**。

#### $2^{22}$ 周期（4,194,304 周期）全 5 类工作负载表现（Apple M3 Pro，12 线程）

| 负载（$2^{22}$ 周期） | 模式 | Prove (M3 Pro) | 吞吐 | Verify (纯声明) | 证明大小 | 峰值 RSS | 阶段耗时拆解 (ms) |
|---|---|---:|---:|---:|---:|---:|---|
| `hot-cell-inc` | `NONE` | **2,880.9 ms** | **1.46 Mcyc/s** | **1.27 ms** | **443.2 KiB** | **2.79 GiB** | `pack=16 commit=731 vs=646 reg=234 ram=156 routers=74 shout=70 open=955` |
| `fibonacci` | `NONE` | **2,912.7 ms** | **1.44 Mcyc/s** | **1.22 ms** | **443.6 KiB** | **2.79 GiB** | `pack=15 commit=745 vs=677 reg=254 ram=146 routers=42 shout=70 open=964` |
| `sha256-mix` | `NONE` | **2,938.9 ms** | **1.43 Mcyc/s** | **1.31 ms** | **445.2 KiB** | **2.94 GiB** | `pack=20 commit=731 vs=708 reg=270 ram=151 routers=56 shout=85 open=917` |
| `stream-copy` | `NONE` | **3,014.8 ms** | **1.39 Mcyc/s** | **2.01 ms** | **444.2 KiB** | **2.94 GiB** | `pack=16 commit=735 vs=654 reg=258 ram=213 routers=67 shout=82 open=991` |
| `erc20-mixed-block` | `NONE` | **3,048.5 ms** | **1.38 Mcyc/s** | **1.61 ms** | **442.6 KiB** | **2.43 GiB** | `pack=37 commit=748 vs=681 reg=280 ram=176 routers=83 shout=84 open=960` |
| `erc20-mixed-block` | **`120-bit ZK`** | **2,983.8 ms** | **1.41 Mcyc/s** | **2.06 ms** | **559.8 KiB** | **2.43 GiB** | `pack=39 commit=763 vs=668 reg=258 ram=169 routers=76 shout=79 open=931` |

### 3. CUDA GPU 证明加速（`--features cuda`）

启用 `--features cuda` 时动态加载 `libcuda.so` / `nvcuda.dll`（无 GPU 或设置 `MAGNETAR_NO_GPU=1` 时无缝回退至 CPU），对 Ligerito 承诺、递归折叠、22-bit PoW 搜索以及 Non-ZK / 120-bit ZK 掩码 Sum-check 进行全链路硬件卸载：

- **四步共享内存 SoA-LUT 加法 NTT + 融合 Davies–Meyer SHA-256**：采用 `256×8`（4 KiB）合并访存分块与 32-bit SoA `ByteLut256SoA` / `__syncwarp` `WarpNibLut16SoA` 消除 4-bank `LDS.128` 冲突，将 **`2^22` Ligerito 承诺压至 `70.6 ms`**，递归 `8192×16` 层提速 **`5.2×`（`10.4 ms -> 2.0 ms`）**。
- **GPU 22-Bit Fiat–Shamir PoW 碰撞搜索（`sha256_pow_grind_kernel`）**：利用 9 轮 SHA-256 中间态与 `atomicMin` 保证与 CPU 逐位一致的最小 Nonce，同时将 **Ligerito `open` 提速 `5.0×–8.6×`**（**`2^22` 从 `202.8 ms` 降至 `31.3 ms`**，**`2^18` 从 `165.5 ms` 降至 `19.2 ms`**）并同步加速 `ZkSmallVectorPcs` PoW。
- **零寄存器溢出 5 数组 Dual-R1CS 与 ZK 掩码 Gruen Sum-check**：通过 `template<bool NEED_Q1>`、延迟 $256 \to 128$-bit 约简（由 `MagnetarFormal.Field.reduceNeon_eq` 形式化证毕）、共享内存 `eq_lo` 以及回调式 `prove_product2_rounds_with_cb_cuda` / `prove_eq_dual_r1cs_gruen_with_cb_cuda`，消除 255 寄存器上限与 368 字节 Local Memory 溢出，全面打通 `VirtualSpartan`、`MulDiv`、全部 10 个 `Precompile` 协处理器与 `ZkRoundMasker`。

### 4. 预编译加速与 6-ELF 自指树状递归

- **`SYS_GF128_DOT16` 对比标量 `SYS_GF128_MUL`**（128 × 16 元素 $\mathbb{F}_{2^{128}}$ 点积 = 2,048 次域乘）：标量调用需 `68,228` 周期（`510.4 ms`），批处理 `SYS_GF128_DOT16` 仅需 **`10,500` 周期**、证明耗时 **`66.9 ms`**（周期减少 **`6.50×`**，证明提速 **`7.63×`**）。
- **6 个裸机纯 RV64I 递归验证器固件（`magnetar-recursion-guest`）**：完整支持 Non-ZK 与 120-bit ZK 树递归（`wrap_leaf`、`wrap_leaf_zk`、`merge_two`、`step_ivc`）以及多段续传树压缩（`WrapContSeg` / `MergeCont` / `FinalizeCont` 与零化中间 MPC、闭合盐环隐私保护的 `WrapContSegZk` / `MergeContZk` / `FinalizeContZk`）。

### 5. 跨系统 STARK & 通用 zkVM 横向对比（Apple M3 Pro，纯 CPU 12 线程）

> *基线说明*：[`benchmarks/stark_comparison/REPORT.md`](benchmarks/stark_comparison/REPORT.md) 中的 Stage A / Stage B 95 组同机评测采集于对齐的 Rate `1/4`、`120-bit` UDR（`Q = 182`，无 PoW）基线；此后 MagnetarVM 的 Rate `1/8` + 单树 `ZkSmallVectorPcs` 升级进一步大幅降低了 ZK 证明体积与大轨迹内存占用（详见上文第 1–2 节）。

- **PCS 同尺寸对比（`64 MiB` 原始 Witness，对齐 `120-bit` 安全性）**：Magnetar Ligerito（`none` / `zk`）总证明 **`133.8` / `135.8 ms`**（`478.5` / `471.4 MiB/s`）、验证 **`0.83` / `1.02 ms`**、峰值 RSS **`441.7` / `463.8 MiB`**；对比 **Stwo v2.3.0 Circle PCS**（`aligned_120b`）总证明 `1,306.7 ms`（快 **`9.6×–9.8×`**）、峰值 RSS `1,619.2 MiB`（省 **`3.5×–3.7×`**）。

| 负载（Apple M3 Pro，纯 CPU 12 线程） | MagnetarVM `none` / `zk` (120b) | SP1 v5.2.4 `core` (100b) | RISC Zero v3.2.0 `composite` (100b) | Verify (Mag-ZK / SP1 / R0) |
|---|---:|---:|---:|---:|
| `sha256_precompile` (1,024 块) | 671.4 / **780.8 ms** (324 MiB) | 21,501.9 ms (**27.5×**, 4,533 MiB) | 34,065.7 ms (**43.6×**, 1,822 MiB) | 14.9 / 391.0 / 13.0 ms |
| `keccak_precompile` (256 次) | 1,003.8 / **823.0 ms** (490 MiB) | 10,732.2 ms (**13.0×**, 3,735 MiB) | 91,018.7 ms (**110.6×**, 4,022 MiB) | 17.7 / 559.3 / 23.1 ms |
| `fibonacci` (209,708 次迭代 / 1M cyc) | 1,068.2 / **1,054.6 ms** (1,427 MiB*) | 36,978.6 ms (**35.1×**, 5,848 MiB) | 202,993.7 ms (**192.5×**, 6,509 MiB) | 3.9 / 404.2 / 36.5 ms |
| `erc20-mixed-block` (2,336 tx / 65K cyc) | 96.9 / **96.9 ms** (104 MiB) | 8,713.6 ms (**89.9×**, 6,165 MiB) | 21,788.1 ms (**224.8×**, 2,376 MiB) | 3.2 / 133.7 / 11.6 ms |
| `stream-copy` (7,274 words / 65K cyc) | 85.9 / **97.4 ms** (101 MiB) | 7,590.6 ms (**78.0×**, 6,241 MiB) | 23,360.4 ms (**240.0×**, 2,377 MiB) | 4.0 / 138.6 / 13.2 ms |
| `hot-cell-inc` (13,094 ops / 65K cyc) | 78.5 / **92.2 ms** (94 MiB) | 7,907.7 ms (**85.8×**, 4,717 MiB) | 24,068.2 ms (**261.2×**, 2,374 MiB) | 3.2 / 141.7 / 12.5 ms |
| `hint_commit_zk` (1 hint + commit) | **8.9 ms** (12.3 MiB) | 6,040.3 ms (**676.7×**, 5,136 MiB) | 3,064.7 ms (**343.3×**, 320 MiB) | 2.4 / 141.2 / 10.1 ms |

---

## 后续路线图（Roadmap）

- **以太坊 L1 实时证明（`revm` / `levm`）**：适配完整以太坊 L1 区块执行 Guest 与多 GPU 集群编排，冲击 `< 10 s` L1 实时证明。
- **`soundcalc` 自动化 UDR 核算集成**：直接对接 `ethereum/soundcalc`，对各轨迹规模输出自动化唯一译码 / 列表译码安全位报告。
- **原生素域哈希协处理器**：新增专用 `BN254 Fr` S-box / Poseidon2 协处理器，消除大输入代数哈希中的模拟 256-bit 模乘开销。
- **更多硬件证明后端**：扩展 Apple Metal 计算着色器与 x86_64 AVX-512 `VPCLMULQDQ` / `GFNI` 算子。

---

## 构建、形式化验证、测试与基准

```bash
# 1. 构建并校验五层纯 Lean 4 形式化证明库（0 sorry, 0 自定义公理）
cd formal && lake build MagnetarFormal magnetar_check && ./.lake/build/bin/magnetar_check && cd ..

# 2. 构建全部 6 个裸机纯 RV64I 递归验证器固件（运行递归 E2E 测试前必需）
bash crates/magnetar-recursion-guest/build-elf.sh

# 3. 运行工作区全量测试（含单测、Lean 4 差分对标、裸机递归、续传递归与 ZK/防篡改测试）
RUSTFLAGS="-C target-cpu=native" cargo test --workspace --release --offline -- --test-threads=1

# 4. 构建并运行 Ethproofs 客户端证明（CSP）基准套件（7 个 RV64IMAC Guest，120-bit ZK）
bash benchmarks/ethproofs_csp/build_guests.sh
RUSTFLAGS="-C target-cpu=native" cargo run --release -p magnetar-fast --example bench_ethproofs_csp --offline -- --target all --mode zk --threads 8 --runs 3

# 5. 运行跨规模 Non-ZK vs 120-bit ZK 对比基准及 2^22 峰值内存测量
RAYON_NUM_THREADS=6  RUSTFLAGS="-C target-cpu=native" cargo run --release -p magnetar-fast --example bench_magnetar --offline -- 16 all compare
RAYON_NUM_THREADS=8  RUSTFLAGS="-C target-cpu=native" cargo run --release -p magnetar-fast --example bench_magnetar --offline -- 20 erc20 compare
/usr/bin/time -l env RAYON_NUM_THREADS=12 RUSTFLAGS="-C target-cpu=native" cargo run --release -p magnetar-fast --example bench_magnetar --offline -- 22 erc20 zk

# 6. 运行 CUDA GPU 加速测试与基准（需配备 NVIDIA CUDA Toolkit 的 Linux/Windows 环境）
cargo test --release --features cuda -p magnetar-fast
cargo run --release --features cuda -p magnetar-fast --example bench_gpu

# 7. 运行跨系统 Stage A（Stwo）与 Stage B（SP1 + RISC Zero）对比基准
bash benchmarks/stark_comparison/run_stage_a.sh
bash benchmarks/stark_comparison/run_stage_b.sh
python3 benchmarks/stark_comparison/render_report.py
```

## 开源协议

本项目采用 [MIT License](LICENSE-MIT) 与 [Apache License 2.0](LICENSE-APACHE) 双重许可。
