# MagnetarVM

基于二进制扩域 $\mathbb{F}_{2^{128}}$ 与标准 SHA-256 的高速后量子 **RV64IMAC** zkVM，忠实实现 **Magnetar**（[papers/magnetar-2026-2423.pdf](papers/magnetar-2026-2423.pdf)）Construction 1–3，完整支持 **11 个专用 Dual-R1CS 密码学与代数预编译协处理器**、$O(1)$ 边界多段 Continuation、自指树状递归 / IVC、零椭圆曲线后量子二元域 EVM 链上验证合约（`MagnetarVerifier.sol`，`< 120 KiB` calldata）、裸机**以太坊 L1 无状态区块证明（`revm v43.0.3` × `eth-act/ere`）**、可选 **CUDA GPU 加速后端**、**120-bit 零知识层**（`ZkMode::Standard`），以及**八层零 `sorry` 纯 Lean 4 形式化密码学安全证明库**（[`formal/`](formal/)）。

> 英文版请见 [README.md](README.md) · 安全策略请见 [SECURITY.md](SECURITY.md) · 详细文档请见 [docs/README.md](docs/README.md)

## 目录结构

- `formal/`：**~11,500 行八层纯 Lean 4（`v4.32.2`）形式化密码学证明库**（`0` 外部依赖、`0 sorry`、`0` 自定义公理、`0 native_decide`，详见 [`formal/README.md`](formal/README.md)），同时覆盖核心 zkVM、后量子二元域 EVM BaseFold 压缩与无状态 L1 `revm` 运行时的**完备性（Completeness）、知识可靠性（Knowledge Soundness）与 120-bit 完美统计零知识（HVZK）**，在构建期由 [`AxiomCheck.lean`](formal/MagnetarFormal/AxiomCheck.lean) 通过 `#print axioms` 机械审计公理闭包，并由 [`lean_formal_parity.rs`](crates/magnetar-fast/tests/lean_formal_parity.rs) 调用编译产物 `magnetar_check` 与 Rust 核心算子逐位差分对标。
- `crates/magnetar-fast`：Magnetar Construction 1–3 核心证明器、纯声明验证器、多段续传、树状递归编排、可选 CUDA GPU 后端与 120-bit 零知识层：
  - **PCS 与密码学原语**：`field.rs`（ARMv8 NEON `vmull_p64` / x86_64 `PCLMULQDQ` $\mathbb{F}_{2^{128}}$ 算术、未约简 256-bit 延迟归约点积 / `product2_sum` / `dual_r1cs_gruen_range`、单次调度多数组原地折叠 `fold_lsb_many_in_place`）、`sumcheck.rs`（Gruen `eq` 因子分解 Sum-check 与 $\mathbb{F}_2$ 线性子空间 $H_k$ 上的商多项式 Univariate Skip $q(t)=Z_{H_k}(t)\cdot h(t)$）、`merkle.rs`（ARMv8 `vsha256*` 硬件加速 Merkle 树 ~8.5 GB/s、4 路硬件 SHA-256 PoW 碰撞搜索与剪枝证明）、`ntt.rs` & `ligerito.rs`（缓存分块加法 NTT + DP 最优维度 Ligerito / ZK-Ligerito：Rate `1/8`、`Q = 145` 次查询 + `22-bit` Fiat–Shamir PoW，提供 `> 128-bit` Grover 后量子查询可靠性与 `≤ 300 KiB` M2 证明体积；512 MiB 以上自动启用流式码字承诺）、`mosaic.rs`（MosaicPCS + 组件主序 `1/4` 融合 Phase 1b + `1/4` 规模 $\mathbb{F}_2$-线性复合 `ByteBitLut` Diamond–Posen 环切换，全局单承诺 `cm_G` 与单次打开）。
  - **CUDA GPU 加速后端（`--features cuda`）**：`gpu.rs`、`build.rs` & `cuda/magnetar_kernels.cu`（构建期预编译原生 `fatbin` + 零外部依赖动态加载 `libcuda` / `nvcuda`，共 26 个零寄存器溢出算子：四步 `256×8` 共享内存 SoA-LUT 加法 NTT、融合 Davies–Meyer SHA-256 与 Keccak-256 叶节点哈希、GPU 22-bit SHA-256 与 24-bit Keccak-256 PoW 搜索、流式/显存驻留 `GpuCommit` 与 `MosaicPCS` Phase 1b、`GF(2^256)` `DualBaseFold` 后量子 EVM 压缩、`BinaryShout` L2 `atomicXor` 直方图、GKR 总线树归约，以及零溢出的 5 数组 + `s1` 位掩码 Dual-R1CS 与 ZK 掩码 Gruen Sum-check）。
  - **RV64IMAC CPU、内存与分析工具**：`rv64i.rs` & `virtual_spartan.rs`（完整 RV64I + RV64M + 22 条 RV64A 原子指令 + RV64C 压缩指令展开、严格对齐与不可证 `trap_mpc` 陷阱隔离、电路内 `REG_HINT_REM` 私密输入剩余长度约束、全面硬化的 `PreprocessedRom::validate()`、搭载 Quotient Univariate Skip $k_1=4, k_2=3$ + 两趟 `GF(2)` 半字节分桶张量与单趟 `58×52` `GF(2)×u64` Feature-Gram 延迟物化的 Dual SIMD R1CS 与 Construction 2 Virtual Spartan，将 $2^{22}$ Virtual Spartan 提速 `2.2×–2.3×`）、`twist_shout.rs` & `router.rs`（支持 2 轮 `u8` 小域数字 `T/4` 延迟物化的线性时间稀疏-转-稠密 `BinaryTwist` 与批处理 `BinaryShout`、特征 2 Frobenius 三次独热校验、Shift/Store `BinaryRouter`）、`sparse_ram.rs`（4 KiB 分页稀疏 RAM，最高支持 28-bit / 2 GiB）、`elf.rs`（硬化零依赖 RISC-V ELF64 加载器）、`profiler.rs`（周期/指令/RAM/符号热点分析器）。
  - **GKR 总线与 11 个预编译协处理器**：`bus.rs`（带根乘积非零强制校验的特征 2 $\mathbb{F}_{2^{128}}$ GKR 累乘总线）、`muldiv.rs`（原生 13 指令 RV64M 协处理器），以及 `precompile/` 下支持 4 轮扁平 `GF(2)` 位掩码延迟物化与零 `pmull` Round 0/1 查表折叠的 11 个 Dual-R1CS 协处理器：`SYS_SHA256_COMPRESS`、`SYS_KECCAK_PERMUTE`、`SYS_BLAKE3_COMPRESS`、`SYS_UINT256_MODMUL`（Carry-Save + $8\times 16$ Kronecker 256-bit 模乘）、`SYS_GF128_MUL`、`SYS_GF128_DOT16`、`SYS_GF128_MUL16`、`SYS_MUL32_8`、`SYS_NTT_BFLY8`、`SYS_M31_MUL8` 与 `SYS_GFB254_MUL`（零 $s_1$ $\mathbb{F}_{2^{254}}$ 二元塔域乘法）。
  - **多段续传与自指树状递归**：`mem_cont.rs`（跨段 $O(1)$ 边界离线内存校验 `TAG_MEM_CONT`，含 ZK `m_init_eval` 盲化）、`continuation.rs`（并行固定窗口 `prove_segmented` / `prove_segmented_zk`，全段强制 `DeltaLinkProof` 与 ZK 伸缩闭合盐环边界隐私保护）、`guest_wire.rs`、`tree_recursion.rs`（`CommittedProof`、`CommittedZkProof`、`RecursiveProver` 与带应用 VK 绑定的 `ContinuationRecursiveProver`）。
  - **120-bit 零知识层**：`rng.rs`（`ZkMode`、脱敏 SHA-256 CTR DRBG `ZkRng`）、`zk_sumcheck.rs`（单 Merkle 树合并的 `ZkSmallVectorPcs`、Libra 风格 `Char2MaskPoly` 掩码 Sum-check、Beaver `BlindedProductProof` 与零线宽开销 `prove_nonzero`、共享 `ZkProverCtx` / `ZkVerifierCtx`）及 `tests/zk_e2e.rs`。
- `crates/magnetar-guest`：面向应用开发者的 `#![no_std]` Guest 运行时、系统调用封装、严格对齐的 64 位展开与移位拼接裸机内存原语 `memcpy`/`memmove`/`memset`/`memcmp`（`memops.rs`）、`io::commit_digest` / `HintTape` 读取器、基于 LLL 短向量分解 + 可验证仿射斜率提示的 `secp256k1` / `P-256` ECDSA（`ec.rs`），以及稀疏/延迟归约 `BN254 Fr` Poseidon 与 Poseidon2（`poseidon.rs`）。
- `crates/magnetar-verifier-guest` & `crates/magnetar-recursion-guest`：零依赖 `#![no_std]` 验证器（支持 `Non-ZK`、`120-bit ZK` 与多段续传 Lift/Join），通过 `build-elf.sh` 编译为 6 个纯 RV64I（`riscv64i-unknown-none-elf`）裸机递归验证器固件。
- `crates/magnetar-sdk`、`crates/cargo-magnetar`、`crates/magnetar-verifier-wasm` & `contracts/`：宿主高层 SDK 与分布式多机续传协调器、`cargo magnetar` CLI、WebAssembly 验证器，以及**零椭圆曲线后量子二元域 `GF(2^256)` BaseFold 链上结算验证合约**（[`MagnetarVerifier.sol`](contracts/src/MagnetarVerifier.sol)，`< 120 KiB` calldata，`> 130.4-bit` Grover 抗量子，零 BN254）。
- `benchmarks/revm_block`、`benchmarks/ethproofs_csp` & `benchmarks/stark_comparison`：端到端**以太坊 L1 无状态区块验证与 `eth-act/ere` 基准套件**（裸机 `revm v43.0.3` + 黄皮书稀疏 MPT / RLP / EIP-4895 提款，见 [`benchmarks/revm_block/README.md`](benchmarks/revm_block/README.md)）、可复现的 **Ethproofs 客户端证明（CSP）打榜基准套件**（[`benchmarks/ethproofs_csp/REPORT.md`](benchmarks/ethproofs_csp/REPORT.md)）与跨系统 STARK/zkVM 同机评测套件（对比 **Stwo v2.3.0**、**SP1 v5.2.4**、**RISC Zero v3.2.0**，见 [`benchmarks/stark_comparison/REPORT.md`](benchmarks/stark_comparison/REPORT.md)）。

## 项目里程碑状态

全部核心协议、ISA 扩展、预编译协处理器、120-bit 零知识、自指树状递归、CUDA GPU 后端、客户端打榜基准及 Lean 4 形式化安全证明均已落地，工作区 `163+` 项单元、客户机一致性、裸机递归与形式化差分回归测试 **0 失败**：

| 里程碑 | 范围 | 状态 | 核心成果 |
|---|---|---:|---|
| **核心协议与 PCS** | Construction 1–3 + Grover PQ `128-bit` M2 PCS | 已完成 | MosaicPCS + `1/4` 规模 $\mathbb{F}_2$-线性 `ByteBitLut` 环切换 + DP 最优 Ligerito（Rate `1/8`, `Q = 145`, `pow_bits = 22`：单层经典 `142.4-bit` / Grover PQ `131.4-bit`）；Quotient Univariate Skip（$k_1=4, k_2=3$）+ `GF(2)` Feature-Gram 延迟物化使 $2^{22}$ Virtual Spartan 提速 `2.2×–2.3×`、全流程证明压至 `2.25–2.47 s`、ZK 峰值内存仅 **`2.48 GiB`**。 |
| **RV64IMAC 与加载器** | 完整指令集、2 GiB 稀疏 RAM 与分析器 | 已完成 | RV64I + RV64M + 22 条 RV64A 原子指令 + RV64C 压缩指令、28-bit（2 GiB）分页 `SparseInitialRam`、硬化 ELF64 加载器与 `PreprocessedRom::validate()`。 |
| **11 个预编译协处理器** | GKR 总线与 64 路位切片 Dual-R1CS | 已完成 | 扁平 CSR + 64 路位切片证明器（含 4 轮 `GF(2)` 位掩码延迟物化）覆盖 `SHA-256`、`Keccak`、`BLAKE3`、Carry-Save/Kronecker `UINT256`（Witness 与 $s_1$ 减半）、`GF(2^128)`（`mul`/`dot16`/`mul16`）、`MUL32×8`、`NTT_BFLY8`、`M31×8` 与零 $s_1$ `GF(2^254)`。 |
| **多段续传与树递归** | $O(1)$ 跨段内存连接与 6-ELF 自指递归 | 已完成 | 并行 `prove_segmented` / `prove_segmented_zk`、`TAG_MEM_CONT` + `MemScrub`、`CommittedRom`、同步支持 Univariate Skip 的 6 个裸机纯 RV64I Lift/Join/IVC 验证固件，以及 SDK/WASM/Solidity 验证器。 |
| **120-bit 零知识层** | 单树 `ZkSmallVectorPcs` 与零泄漏递归 | 已完成 | `ZkSmallVectorPcs` 单 Merkle 树合并（`-20 KiB`）、共享上下文掩码 Sum-check、盲化商多项式 Univariate Skip 与 Beaver 乘法三元组、盲化 `MemCont`、闭合盐环 ZK 递归续传，$2^{18}$–$2^{22}$ 周期实现零耗时/零内存额外开销。 |
| **CUDA GPU 后端** | 原生 `fatbin` NTT、`MosaicPCS`、`DualBaseFold` 与 ZK Sum-check | 已完成 | $2^{22}$ Ligerito GPU 承诺仅 `70.6 ms`，GPU PoW + Ligerito 打开提速 `5.0×–8.6×`（$2^{22}$ 仅 `31.3 ms`），**后量子 EVM `DualBaseFold` 压缩提速 `2.28×–4.29×`（`467–569 ms`）**，显存驻留 `MosaicPCS` Phase 1b，零溢出 5 数组 + `s1` 位掩码 Dual-R1CS 与 ZK Gruen Sum-check。 |
| **后量子 EVM 与 L1 无状态区块 (`revm`)** | 零 BN254 `GF(2^256)` 链上合约 + `revm v43.0.3` × `eth-act/ere` | 已完成 | `MagnetarVerifier.sol`（`GF128Lib.sol` Yul stride-5 `clmul16`、`> 130.4-bit` Grover PQ BaseFold，`116.16–119.12 KiB <= 300 KiB` M2 calldata）；裸机 RV64IMAC `revm v43.0.3`（纯 EVM/ERC-20 仅 **`1.54–1.68 cyc/gas`**）+ 完整 Prague RLP/EIP-1559/稀疏 MPT/`SSTORE->0` 折叠/EIP-4895 提款与 `128 MiB` 稀疏 RAM `eth-act/ere` 适配（CUDA GPU `5.92–10.79 s` / M3 Pro CPU `5.16–10.06 s`）。 |
| **Lean 4 证明与安全审计** | 八层形式化安全证明 + 12 项审计加固 | 已完成 | `~11,500` 行纯 Lean 4（`v4.32.2`）零 `sorry` 证明库（覆盖核心 zkVM、后量子 EVM BaseFold、CCS 及 32 项无状态 L1 `revm` / MPT / RLP / 递归定理的**完备性、可靠性与完美 HVZK**）+ 全量修复 12 项安全审计发现，覆盖 Host、裸机递归 ELF、WASM、SDK 与 Solidity。 |

---

## Lean 4 形式化密码学验证（`formal/`）

MagnetarVM 在 [`formal/`](formal/) 目录下内置了一套零外部依赖（不依赖 Mathlib）的八层 **纯 Lean 4（`v4.32.2`）** 密码学形式化规范，对**完备性（Completeness）、知识可靠性（Knowledge Soundness）与 120-bit 完美统计零知识（HVZK）** 给出端到端机器检查证明（分定理覆盖矩阵详见 [`formal/README.md`](formal/README.md)）：**`0 sorry`、`0` 自定义 `axiom`、`0 native_decide`（`Lean.ofReduceBool`）**。每次执行 `lake build` 时，[`AxiomCheck.lean`](formal/MagnetarFormal/AxiomCheck.lean) 均通过 `#print axioms` 机械验证全部核心定理仅依赖 Lean 4 标准内核公理（`[propext, Classical.choice, Quot.sound]`）；同时 Rust 集成测试 [`lean_formal_parity.rs`](crates/magnetar-fast/tests/lean_formal_parity.rs) 直接调用编译生成的 `magnetar_check` 二进制，对域参数、NTT 旋转因子、Univariate Skip 重心 Lagrange 行权重、EVM `GF(2^256)` 二元塔域算子、`revm` 移位拼接 `memops` / MPT Hex-Prefix 向量、协处理器约束规范与安全回归用例进行逐位交叉校验。

| 验证层级 | Lean 4 模块 | 对应验证的 Rust 模块 | 核心机器验证定理 |
|---|---|---|---|
| **Layer 1：二元域代数、NTT 与环切换** | [`Field.lean`](formal/MagnetarFormal/Field.lean), [`FieldIrred.lean`](formal/MagnetarFormal/FieldIrred.lean), [`Ntt.lean`](formal/MagnetarFormal/Ntt.lean), [`RingSwitch.lean`](formal/MagnetarFormal/RingSwitch.lean) | `field.rs`, `ntt.rs`, `mosaic.rs` | 构造性多项式 Bézout 引理与 Rabin 不可约判别定理 `polyP_isIrred`（证毕 $X^{128}+X^7+X^2+X+1$ 在 $\mathbb{F}_2$ 上不可约，从而无零因子 `gfMul_eq_zero_iff` 且 `gfMul_gfInv` 逆元完备）、硬件算子与 256-bit 延迟 `clmul` 等价性 `mulKaratsubaNeon_eq_gfMul` / `mulFixedNeon_eq_gfMul` / `reduceNeon_eq` / `deferredClmulSum_eq_gfMulSum`、加法 NTT 可逆性 `nttButterfly_left_inv` 以及 Diamond–Posen + 复合 `ByteBitLut` 环切换恒等式 `ringSwitch_hypercube_sum_identity` / `rsCompositeLaneLut_sound`。 |
| **Layer 2：协处理器 Dual-R1CS 与 MulDiv** | [`Coprocessor.lean`](formal/MagnetarFormal/Coprocessor.lean) | `precompile/*.rs`, `muldiv.rs` | 位切片等价定理 `s1Row_iff_gf128_r1cs`、常数 1 列拆分 `col_const_one_split_sound`、$8\times 16$ Kronecker 无模回绕定理 `kronecker8x16_s2_sound`（次数 $\le 127 < 128$）、`uint256_modmul_active_row_unique`、`gfb254_canonical_127bit_out`、`sha256_csa32_mod_exact`、`keccak_chi_iota_sound`、`m31_canonical_lt_prime` 以及 RV64M 除零/有符号溢出唯一解定理 `muldiv_b_is_zero_unique` / `muldiv_div_by_zero_scratch_independent`。 |
| **Layer 3：Transcript、Univariate Skip、Ligerito PQ 与 120-bit HVZK** | [`PcsZk.lean`](formal/MagnetarFormal/PcsZk.lean) | `transcript.rs`, `sumcheck.rs`, `merkle.rs`, `ligerito.rs`, `zk_sumcheck.rs` | 无前缀碰撞单射编码 `encodeTranscript_injective`、`merklePath_binding`、省略 $c_1$ 项和校验 `roundPoly_eval0_xor_eval1_eq_claim`、任意次数构造性 Schwartz–Zippel 根上界 `evalUnivar_allZero_of_nodup_roots`、商多项式 Univariate Skip 与重心 Lagrange 定理组 `univariateSkipVanish_eq_domainVanishProd` / `univariateSkipVanish_eq_zero_iff` / `univariateSkipLagrange_eq_quot_div_deriv` / `univariateSkipLagrange_kronecker` / `zkUnivariateSkip_hvzk_and_completeness`、`ligerito_classical_142bit_soundness`、`ligerito_grover_pq_128bit_soundness`（$>131 \ge 128$ bit 后量子）、`char2MaskPoly_total_sum`、Beaver 乘积完备性/可靠性/完美 HVZK `blindedProduct_completeness` / `blindedProduct_soundness_at_most_one_challenge` / `blindedProduct_hvzk_bijection` 与 `zkSmallDims_sound`。 |
| **Layer 4：Shout、Twist、CPU R1CS、Feature-Gram 与 GKR 总线** | [`CpuMemBus.lean`](formal/MagnetarFormal/CpuMemBus.lean) | `twist_shout.rs`, `virtual_spartan.rs`, `rv64i.rs`, `router.rs`, `bus.rs` | 特征 2 Frobenius 三次独热充要主定理 **`binaryShout_cubic_one_hot_iff`**（彻底排除一切 $\|S\| \ge 2$ 偶数抵消作弊支撑集）、`binaryTwist_unroll_and_raw`、`x0_zero_invariant_under_valid_rom`、`binaryRouter_shift64_sound`、`VirtualSpartan` Feature-Gram 与 2 轮 `T/4` 延迟折叠定理 `featureGram_bilinear_deferral_sound` / `quarterFold2Round_sound` 以及非零根乘积定理 `gkrTreeProd_nonzero_forces_all_leaves_nonzero`。 |
| **Layer 5：ZK 输出子立方体过滤与跨段续传** | [`Continuation.lean`](formal/MagnetarFormal/Continuation.lean) | `continuation.rs`, `mem_cont.rs`, `tree_recursion.rs` | 单段 ZK 输出寄存器投影零泄漏与绑定定理 `committedZk_deltaLink_privacy_and_binding`（仅绑定 `x36..x39`，其余 60 个私有寄存器权重恒为 0）、跨段离线内存因果链主定理 **`memCont_causal_chain_exact`**，以及全段 `DeltaLinkProof` 端到端续传可靠性定理 **`segmented_fixed_end_to_end_soundness`**。 |
| **Layer 6 & 7：后量子 `GF(2^256)` EVM 验证器与统一 CCS** | [`EvmVerifier.lean`](formal/MagnetarFormal/EvmVerifier.lean), [`Ccs.lean`](formal/MagnetarFormal/Ccs.lean) | `GF128Lib.sol`, `MagnetarVerifier.sol`, `gf256.rs`, `keccak_pcs.rs`, `evm_compress.rs`, `ccs.rs` | Yul stride-5 256-bit `mul` 无进位核 `kronecker16_stride5_mul_eq_clmul16`、$\mathbb{F}_{2^{256}} = \mathbb{F}_{2^{128}}[Y]/(Y^2 + Y + X^{127})$ Artin–Schreier 不可约与完备域公理 `artinSchreier_x127_no_root` / `gf256Mul_gf256Inv` / `gf256Mul_eq_zero_iff`、Profile A BaseFold Grover 后量子 `> 128-bit` 可靠性、外层确定性压缩 HVZK 保持定理 `deterministicOuter_preserves_hvzk` 以及统一结构化 CCS `r1cs_iff_ccs` / `air_iff_structured_ccs`。 |
| **Layer 8：裸机 `revm` `memops`、Hinted `0x01 ECRECOVER` 与无状态 L1 共识** | [`RevmStateless.lean`](formal/MagnetarFormal/RevmStateless.lean) | `magnetar-guest/src/memops.rs`, `benchmarks/revm_block/guest/src/*.rs`, `magnetar-recursion-guest` | 共 32 条机器验证定理：64 位非对齐移位拼接精确性与访存不越界 `shiftStitch64_byte_exact` / `shiftStitch_unroll4_word4_in_bounds`、Hint 版 `0x01 ECRECOVER` 零伪造唯一性 **`hinted_ecrecover_iff_canonical_spec`**、规范 RLP 无前缀单射 `rlpDecode_injective_on_canonical`、EIP-2 低 `s` 与 EIP-1559 费用守恒、2048-bit Bloom 幂等合并、黄皮书 Hex-Prefix 双射与 16 叉稀疏 MPT `insert`/`delete`/分支折叠 + EIP-161 空账户清理（`sparseMpt_hashStub_root_eq_full`、`mptDelete_branch_collapse_unique`、`eip161_isEmpty_iff_all_zero`）、防见证遗漏 **`verifiedWitnessDb_sound`**、四阶段 L1 无状态区块状态转换可靠性 **`statelessL1_end_to_end_block_soundness`** 以及 `128 MiB` RV64 递归伸缩闭合盐环与 `u256WireId` 边界定理。 |

---

## 实测性能基准

> **安全参数与硬件说明**：除第 5 节历史横向对比另有注明外，下文全部实测数据均运行在 **Rate `1/8`（`LIGERITO_LOG_INV_RATE = 3`）、`Q = 145` 次查询 + `22-bit` Fiat–Shamir PoW**（单层经典 `142.36-bit` / Grover 后量子 `131.36-bit` 查询可靠性，6 层联合仍达 `128.78-bit`；$\mathbb{F}_{2^{128}}$ 上 BCIKS20 UDR 保守安全位 `~104–110 bit`）以及 **120-bit 零知识**（`ZkMode::Standard`, `LIGERITO_ZK_BLIND_ROWS = 256`）配置下。本地 CPU 平台为 **Apple M3 Pro**（6 P-cores @ 4.05 GHz + 6 E-cores，36 GiB 内存，150 GB/s 带宽，原生 `arm64`）；论文参考数据（[papers/magnetar-2026-2423.pdf](papers/magnetar-2026-2423.pdf)）基于 **Apple M4 Max**（12 P-cores @ 4.5 GHz，546 GB/s 带宽，Non-ZK）。

### 1. Ethproofs 客户端证明（CSP）基准套件（`120-bit ZK` + Grover PQ `128-bit`，8 线程）

使用 [`bench_ethproofs_csp.rs`](crates/magnetar-fast/examples/bench_ethproofs_csp.rs)（`--mode zk --threads 8`，对齐 Ethproofs 官方参考机 `mac2.metal` Apple M1 的 8 核线程数），通过单段 `prove_single_segment_with_hints_zk` / `verify_single_segment_zk`（`CommittedZkProof`）端到端测量；与榜单各系统的详细对比见 [`benchmarks/ethproofs_csp/REPORT.md`](benchmarks/ethproofs_csp/REPORT.md)：

| 赛道 | 变体 / 输入规模 | ZK 证明耗时 (8T) | ZK 验证耗时 | ZK 证明体积 | 客户机周期（填充后） | 预编译调用数 | Guest ELF |
|---|---|---:|---:|---:|---:|---:|---:|
| **`sha256`** | `128 / 256 / 512 B` | **51.5 / 52.7 / 63.2 ms** | **4.0–4.5 ms** | **275.2 / 272.6 / 299.1 KiB** *(≤ 300 KiB M2)* | `1,165–3,005` ($2^{11}$–$2^{12}$) | `3 / 5 / 9` | 16.6 KiB |
| **`sha256`** | `1024 / 2048 B` | **74.0 / 83.1 ms** | **4.3–4.4 ms** | **327.7 / 348.2 KiB** | `5,450–10,335` ($2^{13}$–$2^{14}$) | `17 / 33` | 16.6 KiB |
| **`keccak`** | `128 / 256 / 512 B` | **48.4 / 58.4 / 69.4 ms** | **4.6–4.8 ms** | **276.3 / 302.6 / 326.4 KiB** | `1,598–4,924` ($2^{11}$–$2^{13}$) | `1 / 2 / 4` | 16.4 KiB |
| **`keccak`** | `1024 / 2048 B` | **79.9 / 96.7 ms** | **4.8 ms** | **331.4 / 350.7 KiB** | `9,349–18,223` ($2^{14}$–$2^{15}$) | `8 / 16` | 16.4 KiB |
| **`blake3`** | `128 / 256 / 512 B` | **47.6 / 45.5 / 42.3 ms** | **3.0–3.2 ms** | **273.8 / 271.9 / 296.2 KiB** *(≤ 300 KiB M2)* | `2,704–5,798` ($2^{12}$–$2^{13}$) | `2 / 4 / 8` | 19.8 KiB |
| **`blake3`** | `1024 / 2048 B` | **77.4 / 95.4 ms** | **3.3 ms** | **319.7 / 341.1 KiB** | `9,916–18,568` ($2^{14}$–$2^{15}$) | `16 / 33` | 19.8 KiB |
| **`ecdsa`** | `secp256k1`（`32 B`，斜率提示） | **524.4 ms** | **20.5 ms** | **491.0 KiB** | `181,302` ($2^{18}$) | `509` (`uint256`) | 63.3 KiB |
| **`ecdsa`** | `secp256r1 / P-256`（`32 B`，斜率提示） | **547.7 ms** | **20.5 ms** | **493.2 KiB** | `222,246` ($2^{18}$) | `811` (`uint256`) | 51.3 KiB |
| **`poseidon`** | `BN254 Fr`（`2 / 4 / 8 / 12 / 16` 元素） | **368.9 / 578.4 / 1,141.7 / 1,384.0 / 2,094.5 ms** | **6.0–6.8 ms** | **440.2 – 595.7 KiB** | `32,889–260,484` ($2^{16}$–$2^{18}$) | `599–4,792` (`uint256`) | 42.0 KiB |
| **`poseidon2`** | `BN254 Fr`（`2 / 4 / 8 / 12 / 16` 元素） | **161.9 / 261.7 / 457.4 / 665.2 / 764.1 ms** | **5.8–6.2 ms** | **378.6 – 485.0 KiB** | `20,868–163,529` ($2^{15}$–$2^{18}$) | `240–1,920` (`uint256`) | 23.8 KiB |

- **客户端峰值内存（`sha256` 128–2048 B，10 轮独立 `/usr/bin/time` 均值）**：**`69.5 – 132.5 MiB`**（含 ECDSA 与 Poseidon 在内的全套负载峰值内存均 `< 2.5 GiB`，远低于 16 GiB 客户端门槛）。

### 2. 跨规模端到端扩展与零知识开销（`bench_magnetar`，Apple M3 Pro）

#### 跨规模性能与 120-bit ZK 对比（`erc20-mixed-block`）

| 规模 | 模式 / 参考基线 | Prove 时间 | 吞吐 (Mcyc/s) | Verify 时间 | 证明大小 | 峰值内存 (`RSS` / `phys_footprint`) |
|---|---|---:|---:|---:|---:|---:|
| $2^{16}$ | 论文（M4 Max 12P, Non-ZK） | 35 ms | 1.87 | 8.0 ms | 380 KiB | 0.20 GiB |
| $2^{16}$ | **`magnetar-fast` (M3 Pro 6T, Non-ZK / 120-bit ZK)** | **176.8 / 106.5 ms** *(其余 ZK 负载 79.8–137.4 ms)* | **0.37 / 0.62** *(最高 0.82)* | **1.02 / 1.32 ms** | **240.9 / 319.5 KiB** | **0.16 / 0.18 GiB** |
| $2^{18}$ | 论文（M4 Max 12P, Non-ZK） | 59 ms | 4.44 | 9.0 ms | 462 KiB | 0.40 GiB |
| $2^{18}$ | **`magnetar-fast` (M3 Pro 8T, Non-ZK / 120-bit ZK)** | **254.2 / 205.9 ms** | **1.03 / 1.27** | **1.31 / 1.51 ms** | **289.5 / 378.3 KiB** | **0.58 / 0.67 GiB** |
| $2^{20}$ | 论文（M4 Max 12P, Non-ZK） | 157 ms | 6.68 | 10.0 ms | 529 KiB | 1.60 GiB |
| $2^{20}$ | **`magnetar-fast` (M3 Pro 8T, Non-ZK / 120-bit ZK)** | **746.1 / 730.5 ms** | **1.41 / 1.44** | **1.34 / 1.61 ms** | **343.2 / 439.2 KiB** | **0.92 / 1.00 GiB** |
| $2^{22}$ | 论文（M4 Max 12P, Non-ZK） | 547 ms | 7.2–8.7 | 11–13 ms | ~600 KiB | 6.0–6.8 GiB *(优化 4.0 GiB)* |
| $2^{22}$ | **`magnetar-fast` (M3 Pro 12T, Non-ZK / 120-bit ZK)** | **2,435.6 / 2,404.8 ms** | **1.72 / 1.74** | **1.57 / 2.10 ms** | **444.4 / 557.1 KiB** | **2.47 / 2.48 GiB** |

> *说明*：$2^{16}$ 小规模下 22-bit 确定性 Fiat–Shamir PoW 搜索根据哈希抽样带有约 ~20–60 ms 的随机尾延迟；在 $2^{20}$–$2^{22}$ 主力规模下，Quotient Univariate Skip（$k_1=4, k_2=3$）+ `GF(2)` Feature-Gram 与 `1/4` 规模小域延迟物化将 Virtual Spartan（`vs`）阶段提速 **`2.2×–2.3×`**（`~670–700 ms -> ~267–310 ms`），配合共享上下文 `ZkProverCtx` + 单树 `ZkSmallVectorPcs` 实现了**近乎零耗时开销与零额外内存开销的 120-bit 零知识证明**（单进程 `/usr/bin/time -l` 峰值 RSS 仅 `2.48 GiB`，对比 v1 的 `4.46 GiB`）。

#### $2^{22}$ 周期（4,194,304 周期）全 5 类工作负载表现（Apple M3 Pro，12 线程）

| 负载（$2^{22}$ 周期） | 模式 | Prove (M3 Pro) | 吞吐 | Verify (纯声明) | 证明大小 | 峰值 RSS | 阶段耗时拆解 (ms) |
|---|---|---:|---:|---:|---:|---:|---|
| `fibonacci` | `NONE` | **2,249.4 ms** | **1.86 Mcyc/s** | **1.48 ms** | **444.6 KiB** | **2.84 GiB** | `pack=15 commit=682 vs=292 reg=212 ram=121 routers=44 shout=63 open=822` |
| `hot-cell-inc` | `NONE` | **2,268.6 ms** | **1.85 Mcyc/s** | **1.27 ms** | **444.4 KiB** | **2.84 GiB** | `pack=16 commit=715 vs=267 reg=190 ram=126 routers=74 shout=67 open=814` |
| `stream-copy` | `NONE` | **2,360.8 ms** | **1.78 Mcyc/s** | **1.94 ms** | **444.2 KiB** | **2.99 GiB** | `pack=16 commit=682 vs=284 reg=223 ram=178 routers=68 shout=75 open=836` |
| `erc20-mixed-block` | `NONE` | **2,435.6 ms** | **1.72 Mcyc/s** | **1.57 ms** | **444.4 KiB** | **2.47 GiB** | `pack=35 commit=706 vs=310 reg=235 ram=149 routers=80 shout=71 open=850` |
| `sha256-mix` | `NONE` | **2,471.3 ms** | **1.70 Mcyc/s** | **1.32 ms** | **444.9 KiB** | **2.99 GiB** | `pack=15 commit=717 vs=303 reg=238 ram=126 routers=58 shout=78 open=936` |
| `erc20-mixed-block` | **`120-bit ZK`** | **2,404.8 ms** | **1.74 Mcyc/s** | **2.10 ms** | **557.1 KiB** | **2.48 GiB** | `pack=15 commit=691 vs=304 reg=230 ram=148 routers=79 shout=71 open=865` |

### 3. CUDA GPU 证明加速（`--features cuda`）

启用 `--features cuda` 时在构建期将 26 个零溢出 CUDA 核预编译为原生 `fatbin`（`build.rs`，消除运行期 JIT 编译冷启动），并动态加载 `libcuda.so` / `nvcuda.dll`（无 GPU 或设置 `MAGNETAR_NO_GPU=1` 时无缝回退至 CPU），对 Ligerito 与 `MosaicPCS` 承诺、后量子 `GF(2^256)` Keccak `DualBaseFold` 压缩、22-bit/24-bit PoW 搜索以及 Non-ZK / 120-bit ZK 掩码 Sum-check 进行全链路硬件卸载：

- **四步共享内存 SoA-LUT 加法 NTT、流式 `GpuCommit` 与显存驻留 `MosaicPCS`**：采用 `256×8`（4 KiB）合并访存分块与 32-bit SoA `ByteLut256SoA` / `__syncwarp` `WarpNibLut16SoA` 消除 4-bank `LDS.128` 冲突，将 **`2^22` Ligerito 承诺压至 `70.6 ms`**，递归 `8192×16` 层提速 **`5.2×`（`10.4 ms -> 2.0 ms`）**；通过 `mosaic_phase1b_pack_kernel` 将 `MosaicPCS` Phase 1b `1/4` 融合表全程驻留显存，并在 `codeword > free_vram`（如 8 GiB 显存卡大表）时自动启用流式 GPU 承诺。
- **GPU 22-Bit SHA-256 / 24-Bit Keccak-256 PoW 搜索 + `GF(2^256)` `DualBaseFold` 后量子压缩**：利用 9 轮 SHA-256 中间态（`sha256_pow_grind_kernel`）与完整 24 轮 `Keccak-f[1600]`（`keccak256_pow_grind_kernel`）配合 `atomicMin` 保证与 CPU 逐位一致的最小 Nonce，将 **Ligerito `open` 提速 `5.0×–8.6×`**（**`2^22` 从 `202.8 ms` 降至 `31.3 ms`**，**`2^18` 从 `165.5 ms` 降至 `19.2 ms`**），同时将**后量子 EVM `DualBaseFold` 证明压缩提速 `2.28×–4.29×`（从 `1.30–2.00 s` 压至 `466.9–569.1 ms`）**。
- **零寄存器溢出 5 数组与 `s1` 位掩码 Dual-R1CS + ZK 掩码 Gruen Sum-check**：通过 `template<bool NEED_Q1>`、延迟 $256 \to 128$-bit 约简（由 `MagnetarFormal.Field.reduceNeon_eq` 形式化证毕）、GPU 位切片 `s1` 位掩码折叠（`dual_r1cs_s1_bitmask_fold_kernel`）、L2 共享内存 `atomicXor` `BinaryShout` 直方图以及回调式 `prove_product2_rounds_with_cb_cuda` / `prove_eq_dual_r1cs_gruen_with_cb_cuda`，在 `sm_89` 全部 26 个算子上实现 `0 bytes spill stores/loads`，全面打通 `VirtualSpartan`、`MulDiv`、全部 11 个 `Precompile` 协处理器、`GkrBus` 与 `ZkRoundMasker`。

### 4. 预编译加速与 6-ELF 自指树状递归

- **`SYS_GF128_DOT16` 对比标量 `SYS_GF128_MUL`**（128 × 16 元素 $\mathbb{F}_{2^{128}}$ 点积 = 2,048 次域乘）：标量调用需 `68,228` 周期（`510.4 ms`），批处理 `SYS_GF128_DOT16` 仅需 **`10,500` 周期**、证明耗时 **`66.9 ms`**（周期减少 **`6.50×`**，证明提速 **`7.63×`**）。
- **6 个裸机纯 RV64I 递归验证器固件（`magnetar-recursion-guest`，`128 MiB` `2^{24}` 稀疏内存）**：完整支持 Non-ZK 与 120-bit ZK 树递归（`wrap_leaf`、`wrap_leaf_zk`、`merge_two`、`step_ivc`）以及多协处理器（`Keccak + Uint256 + Sha256 + MulDiv + MemCont`）多段续传树压缩（`WrapContSeg` / `MergeCont` / `FinalizeCont` 与集成 `SYS_GF128_DOT16` 流式 `eval_keccak_at`、无分支统一线池 `eval_uint256_at`、零化中间 MPC 及闭合盐环隐私保护的 `WrapContSegZk` / `MergeContZk` / `FinalizeContZk`）。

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

### 6. 以太坊 L1 无状态区块证明基准（`revm v43.0.3` × `eth-act/ere`，零 BN254）

使用 [`benchmarks/revm_block`](benchmarks/revm_block/README.md) 在 **x86_64 + CUDA GPU**（Intel Core i9-14900HX CPU vs **NVIDIA GeForce RTX 4060 Laptop GPU 8 GiB 显存**，`--features cuda`）与 **Apple M3 Pro**（ARM64 CPU）双平台上实测：将上游 `#![no_std]` **`revm v43.0.3`（`SpecId::PRAGUE`）** 编译至裸机 `riscv64imac-unknown-none-elf`，接入 `native_keccak256 -> SYS_KECCAK_PERMUTE`、流式 Hint 加速 `0x01 ECRECOVER` 与 L1 交易发送者恢复（单次签名仅 `~503` 次 `SYS_UINT256_MODMUL`，减少 `15.7×`）、64 位移位拼接 `memops.rs`、以太坊黄皮书稀疏 MPT（`ExecutionWitness`）预状态/后状态校验（含 `SSTORE -> 0` 分支折叠、EIP-4895 提款、2048-bit `logs_bloom` 与防遗漏状态库 `VerifiedWitnessExtDb`），并通过 [`eth-act/ere`](benchmarks/revm_block/host/src/ere_adapter.rs) `zkVMProver` / `zkVMVerifier` 接口在 `128 MiB`（`2^{24}` 字）稀疏虚拟内存上生成后量子二元域链上证明：

| 工作负载 | EVM Gas | RV64 活跃周期 (`cyc/gas`) | 120-bit ZK 证明 (RTX 4060 GPU / i9-14900HX CPU) | 120-bit ZK 证明 (M3 Pro CPU) | PQ EVM 压缩 (GPU / CPU) | 后量子 EVM Calldata (`≤ 300 KiB` M2，0 BN254) | PQ EVM 验证 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `eth_transfers_5tx` (5× EIP-1559 ETH 转账) | `105,000` | **`176,437` (`1.68`)** | **`2.23 s`** / `2.55 s` (`1.14×`) | `1.30 s` | **`569.1 ms`** / `1.30 s` (**`2.28×`**) | **`116.16 KiB`** | `1.75 ms` (`0.82 ms` M3) |
| `erc20_pure_8tx` (8× ERC-20 `SLOAD`/`SSTORE`/`LOG3`) | `268,524` | **`413,811` (`1.54`)** | **`2.65 s`** / `3.98 s` (**`1.50×`**) | `1.74–1.95 s` | **`550.0 ms`** / `1.69 s` (**`3.08×`**) | **`118.19 KiB`** | `1.92 ms` (`0.76 ms` M3) |
| `erc20_precompiles_8tx` (6× ERC-20 + `0x01`/`0x02` + ETH) | `292,694` | **`556,166` (`1.90`)** | **`4.41 s`** / `5.80 s` (**`1.31×`**) | `2.83–3.12 s` | **`551.3 ms`** / `1.86 s` (**`3.38×`**) | **`116.34 KiB`** | `1.76 ms` (`0.74 ms` M3) |
| `l1_signed_block_4tx` (4× 流式 `secp256k1` 验签 + ERC-20 + ETH) | `109,134` | **`818,386` (`7.50`)** | **`4.42 s`** / `6.07 s` (**`1.37×`**) | — | **`466.9 ms`** / `2.00 s` (**`4.29×`**) | **`118.50 KiB`** | `1.54 ms` |
| **`stateless_l1_erc20_withdrawals_6tx` (`ere`，完整 RLP + 稀疏 MPT + 提款)** | `186,211` | **`1,889,530` (`10.15`)** | **`5.92 s`** / `8.90 s` (**`1.50×`**；2 段 `7.92 s`) | **`5.16 s`**（2 段 `5.10 s`） | **`7.05 s`** / `11.25 s` 全链路 (**`1.60×`**) | **`117.56 KiB`** | **`2.51 ms`** (`0.82 ms` M3) |
| **`stateless_l1_mixed_defi_precompiles_8tx` (`ere`，完整 RLP + 稀疏 MPT + `0x01`/`0x02`)** | `290,094` | **`2,644,563` (`9.12`)** | **`10.79 s`** / `17.41 s` (**`1.61×`**；2 段 `12.30 s`) | **`10.06 s`**（2 段 `10.87 s`） | **`11.40 s`** / `17.84 s` 全链路 (**`1.57×`**) | **`119.12 KiB`** | **`1.70 ms`** (`0.85 ms` M3) |

---

## 后续路线图（Roadmap）

- **全尺寸 36M-Gas 主网 RPC 见证流水线与多 GPU `< 10 s` L1 实时证明**：对接主网在线 `debug_executionWitness` RPC 至裸机 `revm v43.0.3` + 稀疏 MPT `eth-act/ere` Guest，并结合多 GPU / 大内存节点（`>= 64 GiB` RAM / VRAM 承载 `2^{26}`–`2^{27}` `WrapContSegZk -> MergeContZk -> FinalizeContZk` 全树递归证明）集群编排冲击 `< 10 s` 以太坊主网实时区块证明。
- **`soundcalc` 自动化 UDR 核算集成**：直接对接 `ethereum/soundcalc`，对各轨迹规模输出自动化唯一译码 / 列表译码安全位报告。
- **原生素域哈希协处理器**：新增专用 `BN254 Fr` S-box / Poseidon2 协处理器，消除大输入代数哈希中的模拟 256-bit 模乘开销。
- **更多硬件证明后端**：扩展 Apple Metal 计算着色器与 x86_64 AVX-512 `VPCLMULQDQ` / `GFNI` 算子。

---

## 构建、形式化验证、测试与基准

```bash
# 1. 构建并校验八层纯 Lean 4 形式化证明库（0 sorry, 0 自定义公理）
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

# 8. 构建并运行以太坊 L1 无状态区块（`revm v43.0.3` + 稀疏 MPT/RLP + `eth-act/ere`）基准套件
(cd benchmarks/revm_block/guest && cargo build --release)
RUSTFLAGS="-C target-cpu=native" cargo run --release --manifest-path benchmarks/revm_block/host/Cargo.toml
# 启用 NVIDIA CUDA GPU 加速运行（`--features cuda`）：
RUSTFLAGS="-C target-cpu=native" cargo run --release --features cuda --manifest-path benchmarks/revm_block/host/Cargo.toml
```

## 开源协议

本项目采用 [MIT License](LICENSE-MIT) 与 [Apache License 2.0](LICENSE-APACHE) 双重许可。
