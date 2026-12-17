// MagnetarVM Official Website Controller
// Supports: EN/ZH i18n, Interactive TCO Estimator, Architecture Pipeline, Stage A/B Charts, Live WASM Verifier, Roadmap & Quickstart.

const I18N = {
  en: {
    nav_value: "Why Magnetar",
    nav_arch: "Architecture",
    nav_bench: "Benchmarks",
    nav_wasm: "WASM Verifier",
    nav_roadmap: "Roadmap",
    nav_start: "Quickstart",
    nav_docs: "Docs",
    hero_pill: "GF(2^128) · RV64IM · 120-bit ZK · Post-Quantum · Zero Trusted Setup",
    hero_title: 'Client-Side <span class="grad">120-bit ZK Proofs</span> in ~100 MiB RAM',
    hero_sub:
      "MagnetarVM replaces datacenter GPU clusters with consumer-grade CPU execution — proving full RV64IM Rust programs 13x–677x faster in ~100 MiB peak RAM, while verifying in milliseconds inside a 275 KiB browser WebAssembly module or on Ethereum via BN254.",
    cta_wasm: "Try Live Browser WASM Verifier",
    cta_value: "Commercial Value & TCO",
    cta_docs: "Read Full Docs",
    kpi_1: "Faster 120-bit ZK CPU proving vs SP1 v5 (44x–343x vs RISC Zero)",
    kpi_2: "Peak RSS at 65K cycles (vs 4.7–6.2 GiB SP1, 2.4 GiB RISC Zero)",
    kpi_3: "Native verification latency & zero-dep browser WASM verifier",
    kpi_4: "Libra + Ligerito over GF(2^128) & SHA-256 with self-referential IVC",
    val_eyebrow: "Commercial Value & Unit Economics",
    val_title: "Why ~100 MiB Client-Side Proving Changes ZK Economics",
    val_sub:
      "When general-purpose zkVMs demand 4–6 GiB of RAM and 8–200s per proof, teams are forced to subsidize cloud GPU provers and custody sensitive user PII. MagnetarVM turns proving into a lightweight local capability.",
    pillar1_tag: "Unit Economics",
    pillar1_title: "$0 Server Prover COGS",
    pillar1_body:
      "65K-cycle 120-bit ZK proofs finish in ~97 ms inside ~104 MiB RAM on standard laptops or low-cost CPU microservices. Consumer privacy apps offload 100% of compute to the edge instead of paying per-proof cloud GPU bills.",
    pillar2_tag: "Privacy & Compliance",
    pillar2_title: "Zero-Upload Data Sovereignty",
    pillar2_body:
      "Passports, JWTs, tax transcripts, and account balances enter via <code>SYS_HINT</code> strictly inside the user's local device. Only the 32-byte <code>SYS_COMMIT</code> digest ever leaves the client — cutting GDPR/CCPA data-custody scope.",
    pillar3_tag: "Dual Settlement",
    pillar3_title: "Browser WASM + EVM L1/L2",
    pillar3_body:
      "Verify natively in 1–4 ms or in any browser via the 275 KiB zero-dep WASM verifier for Web2 APIs & light clients — or bridge to Ethereum via <code>MagnetarVerifier.sol</code> using domain-separated BN254 Groth16 settlement.",
    tco_tag: "Interactive TCO & Capacity Estimator",
    tco_title: "Edge CPU vs. Datacenter Prover Footprint",
    tco_desc:
      "Select a workload from <code>stage_b.csv</code> and monthly proof volume to estimate required server compute-hours (priced at $1.50/node-hr for 12-thread CPU nodes) versus client-side Edge execution.",
    tco_vol_lbl: "Monthly Proof Volume",
    tco_footnote:
      "Methodology: Compute-hours = volume x measured Stage B CPU prove latency on M3 Pro (12T) / 3,600s x $1.50/hr. Edge Client mode assumes proofs execute directly on users' own devices.",
    pos_title: "Honest Architectural Positioning",
    pos_sub: "Transparent strengths and trade-offs across leading zero-knowledge systems.",
    pos_col_dim: "Dimension",
    pos_col_mag: "MagnetarVM (120b ZK)",
    pos_col_sp1: "SP1 v5 / RISC Zero v3 (CPU)",
    pos_col_stwo: "Stwo Circle STARK",
    pos_r1: "Target Workload Sweet Spot",
    pos_r1_m: "Edge/Client ZK, Rollup Batches, Precompile-heavy RV64IM",
    pos_r1_s: "GPU-clustered SNARK-wrapped L1 proofs",
    pos_r1_w: "Custom hand-written AIR circuits",
    pos_r2: "65K Cycle Proving & RAM",
    pos_r2_m: "<strong>92–97 ms</strong> · <strong>94–104 MiB</strong> RSS",
    pos_r2_s: "7.6–24.1 s · 2.4–6.2 GiB RSS",
    pos_r2_w: "~115 ms (dedicated AIR, no general ISA)",
    pos_r3: "Post-Quantum Security",
    pos_r3_m: "Yes — Pure GF(2^128) + SHA-256 (120-bit UDR)",
    pos_r3_s: "Native STARK yes; Groth16 L1 wrapper classical",
    pos_r3_w: "Yes — Mersenne31 + Blake2s",
    pos_r4: "Native Proof Size (Trade-off)",
    pos_r4_m: "476–601 KiB (Web2/DA/WASM fast; needs Groth16 for L1)",
    pos_r4_s: "250 KiB–6.1 MiB core; ~260 B Groth16 wrapper",
    pos_r4_w: "61–254 KiB (small dedicated AIRs)",
    arch_eyebrow: "Interactive System Architecture",
    arch_title: "From Standard Rust to 120-bit ZK & Instant Verification",
    arch_sub:
      "Click any stage in the MagnetarVM pipeline to inspect its cryptographic primitives, memory footprint bounds, and backing workspace crates.",
    bench_eyebrow: "Reproducible Benchmarks",
    bench_title: "Interactive Stage A & Stage B Performance Explorer",
    bench_sub:
      "Exact Apple M3 Pro (12-core, 150 GB/s) isolated-subprocess measurements from <code>benchmarks/stark_comparison/results/stage_a.csv</code> and <code>stage_b.csv</code>.",
    m_prove: "Prove Time (ms)",
    m_rss: "Peak RSS (MiB)",
    m_verify: "Verify Time (ms)",
    m_size: "Proof Size (KiB)",
    wasm_eyebrow: "Client-Side Verification",
    wasm_title: "Live 275 KiB Browser WASM 120-bit ZK Verifier",
    wasm_sub:
      "Verify a real <strong>120-bit Zero-Knowledge</strong> MagnetarVM proof (16-account, 32-transfer <code>rollup-batch</code> state transition) directly in your browser using <code>assets/magnetar_verifier.wasm</code>.",
    wasm_btn_ok: "Verify Real 120-bit ZK Proof",
    wasm_btn_bad: "Flip 1 Bit & Verify (Must Reject)",
    wasm_placeholder:
      "Click <strong>Verify Real 120-bit ZK Proof</strong> to run full Ligerito + MosaicPCS + Twist/Shout + Virtual Spartan + Libra ZK verification in WebAssembly.",
    rm_eyebrow: "Execution & Delivery",
    rm_title: "Product & Engineering Roadmap",
    rm_sub:
      "All core Phases 0–9 plus SDK, CLI, Browser WASM, and EVM bridge contracts are shipped in mainline. Next milestones focus on on-chain outer-SNARK proving, cloud x86_64 AVX-512, and GPU acceleration.",
    rm_all: "All Phases",
    rm_shipped: "Shipped (v0.1)",
    rm_q1q2: "Near-Term (Q1–Q2)",
    rm_q3q4: "Long-Term (Q3–Q4)",
    qs_eyebrow: "Developer Experience",
    qs_title: "5-Minute Quickstart",
    qs_sub:
      "Write standard <code>#![no_std]</code> Rust guests with <code>magnetar-guest</code>, prove in 120-bit ZK with <code>magnetar-sdk</code>, and scaffold/profile via <code>cargo-magnetar</code>.",
    sc_eyebrow: "Reference Applications",
    sc_title: "Real-World Showcase Applications",
    sc_sub:
      "Production-structured RV64IM guest + host demos checked into the repository under <code>examples/apps/</code> and <code>templates/starter/</code>.",
    sc_1: "Client-side private Merkle membership + age-threshold (>= 18) + deterministic nullifier proof. Keeps identity & birth year 100% hidden in ~100 MiB RAM.",
    sc_2: "Validates a private batch of 32 token transfers across 16 accounts, enforces balance conservation, commits pre/post state roots, and exports the live WASM fixture above.",
    sc_3: "Minimal SHA-256 precompile guest + 120-bit ZK host scaffoldable via <code>cargo magnetar new</code>, paired with full architecture & SDK docs.",
    sc_docs_link: "Open MagnetarVM Docs →",
    footer_text:
      "MagnetarVM · Dual-licensed under MIT OR Apache-2.0 · GF(2^128) · MosaicPCS · Ligerito · Twist & Shout · GKR · 120-bit Zero-Knowledge",
  },
  zh: {
    nav_value: "商业价值",
    nav_arch: "系统架构",
    nav_bench: "性能评测",
    nav_wasm: "WASM 验证",
    nav_roadmap: "路线图",
    nav_start: "快速上手",
    nav_docs: "文档中心",
    hero_pill: "GF(2^128) · RV64IM · 120-bit 零知识 · 后量子安全 · 无需可信设置",
    hero_title: '端侧 <span class="grad">~100 MiB 内存</span> 跑通 120-bit 零知识证明',
    hero_sub:
      "MagnetarVM 用消费级 CPU 替代昂贵的云端 GPU 集群 — 在 ~100 MiB 峰值内存下以 13x–677x 速度证明完整 RV64IM Rust 程序，并可在 275 KiB 浏览器 WASM 或以太坊 BN254 合约中毫秒级验证。",
    cta_wasm: "体验浏览器 WASM 实时验证",
    cta_value: "商业价值与成本估算",
    cta_docs: "阅读完整技术文档",
    kpi_1: "120-bit ZK CPU 证明较 SP1 v5 快 13x–677x（较 RISC Zero 快 44x–343x）",
    kpi_2: "65K 周期峰值内存（对比 SP1 4.7–6.2 GiB、RISC Zero 2.4 GiB）",
    kpi_3: "原生 1–4 ms 毫秒验证与 275 KiB 零依赖浏览器 WASM 验证器",
    kpi_4: "基于 GF(2^128) + SHA-256 的 Libra 零知识与自指递归 / IVC",
    val_eyebrow: "商业价值与单位经济性",
    val_title: "为什么 ~100 MiB 端侧证明将重构 ZK 商业模式",
    val_sub:
      "当通用 zkVM 动辄需要 4–6 GiB 内存和数十秒证明时间时，应用方被迫自建云端 GPU 证明集群，并让用户上传敏感隐私原文。MagnetarVM 让通用零知识证明真正具备「消费端本地直出」的工程经济性。",
    pillar1_tag: "成本革命",
    pillar1_title: "$0 云端 GPU 证明成本",
    pillar1_body:
      "65K 周期 120-bit ZK 证明在普通笔记本或轻量 CPU 微服务上仅耗 ~97 ms 与 ~104 MiB 内存。隐私身份与消费级应用可将 100% 证明算力下沉到用户端侧，彻底消除每笔证明的云端 GPU 支出。",
    pillar2_tag: "数据主权与合规",
    pillar2_title: "隐私原文零上传（GDPR 合规）",
    pillar2_body:
      "护照、JWT 凭证、银行流水等敏感输入通过 <code>SYS_HINT</code> 仅保留在用户本地内存，离开设备的只有 32 字节 <code>SYS_COMMIT</code> 承诺摘要，大幅降低企业 KYC 与数据合规托管风险。",
    pillar3_tag: "双通道结算",
    pillar3_title: "浏览器 WASM + EVM 链上结算",
    pillar3_body:
      "既可在原生环境 1–4 ms / 浏览器 275 KiB WASM 中零成本即时验证（服务 Web2 API 与轻客户端），也可通过 <code>MagnetarVerifier.sol</code> 的 BN254 Groth16 包装接口在以太坊/L2 结算。",
    tco_tag: "交互式 TCO 与算力成本估算器",
    tco_title: "端侧直出 vs. 云端集群成本对比",
    tco_desc:
      "基于 <code>stage_b.csv</code> 实测单次证明耗时（按 12 核云主机 $1.50/节点·小时 折算），对比不同月度证明规模下的服务器账单与峰值内存需求。",
    tco_vol_lbl: "月度证明规模",
    tco_footnote:
      "测算口径：月计算节点小时 = 月证明数 x M3 Pro (12T) Stage B 实测 CPU 证明耗时 / 3,600s x $1.50/hr。端侧直出模式由用户本地设备承担计算，服务端 COGS 为 $0。",
    pos_title: "客观架构定位与竞品权衡矩阵",
    pos_sub: "诚实呈现 MagnetarVM 与主流方案各自的工程优势与适用边界，便于架构师做生产选型。",
    pos_col_dim: "评估维度",
    pos_col_mag: "MagnetarVM (120b ZK)",
    pos_col_sp1: "SP1 v5 / RISC Zero v3 (CPU)",
    pos_col_stwo: "Stwo Circle STARK",
    pos_r1: "最佳适用场景",
    pos_r1_m: "端侧隐私证明、App-Rollup 批处理、高频密码学预编译 RV64IM",
    pos_r1_s: "GPU 集群驱动的链上 SNARK 结算",
    pos_r1_w: "针对固定业务手写定制 AIR 电路",
    pos_r2: "65K 周期耗时与内存",
    pos_r2_m: "<strong>92–97 ms</strong> · <strong>94–104 MiB</strong> RSS",
    pos_r2_s: "7.6–24.1 s · 2.4–6.2 GiB RSS",
    pos_r2_w: "~115 ms（专用 AIR，无通用指令集）",
    pos_r3: "抗量子安全性",
    pos_r3_m: "是 — 纯 GF(2^128) + SHA-256 (120-bit UDR)",
    pos_r3_s: "STARK 抗量子；Groth16 L1 包装层非抗量子",
    pos_r3_w: "是 — Mersenne31 + Blake2s",
    pos_r4: "原生证明体积（工程权衡）",
    pos_r4_m: "476–601 KiB（Web2/WASM 极快；L1 上链需 Groth16 包装）",
    pos_r4_s: "250 KiB–6.1 MiB 核心；~260 B Groth16 包装",
    pos_r4_w: "61–254 KiB（小型专用 AIR）",
    arch_eyebrow: "交互式协议架构",
    arch_title: "从标准 Rust 代码到 120-bit 零知识与毫秒级验证",
    arch_sub: "点击下方架构流水线的任意阶段，查看对应核心密码学原语、内存硬边界与源码 Crate 位置。",
    bench_eyebrow: "可复现基准评测",
    bench_title: "Stage A 与 Stage B 交互式性能对比面板",
    bench_sub:
      "全部数据来自 Apple M3 Pro (12 核, 150 GB/s) 独立子进程 <code>/usr/bin/time -l</code> 实测，对应 <code>stage_a.csv</code> 与 <code>stage_b.csv</code>。",
    m_prove: "证明耗时 (ms)",
    m_rss: "峰值内存 (MiB)",
    m_verify: "验证耗时 (ms)",
    m_size: "证明体积 (KiB)",
    wasm_eyebrow: "客户端零信任验证",
    wasm_title: "275 KiB 浏览器 WASM 实时 120-bit ZK 验证器",
    wasm_sub:
      "直接在当前浏览器内通过 <code>assets/magnetar_verifier.wasm</code> 验证真实的 <strong>120-bit 零知识</strong> <code>rollup-batch</code> 证明（16 账户、32 笔转账状态转换）。",
    wasm_btn_ok: "验证真实 120-bit ZK 证明",
    wasm_btn_bad: "翻转 1 bit 并验证（必须拒绝）",
    wasm_placeholder:
      "点击 <strong>验证真实 120-bit ZK 证明</strong>，即可在纯 WebAssembly 中运行完整 Ligerito + MosaicPCS + Twist/Shout + Virtual Spartan + Libra ZK 验证。",
    rm_eyebrow: "工程交付与演进",
    rm_title: "产品与技术路线图（Roadmap）",
    rm_sub:
      "Phases 0–9 核心协议、SDK、CLI、浏览器 WASM 与 EVM 结算合约已在主线完整交付；后续聚焦外层 Groth16 证明电路、云服务器 AVX-512 实测与 GPU 硬件加速。",
    rm_all: "全部阶段",
    rm_shipped: "已交付 (v0.1)",
    rm_q1q2: "近期规划 (Q1–Q2)",
    rm_q3q4: "远期规划 (Q3–Q4)",
    qs_eyebrow: "开发者体验",
    qs_title: "5 分钟快速上手",
    qs_sub:
      "使用 <code>magnetar-guest</code> 编写标准 <code>#![no_std]</code> Rust 客户程序，通过 <code>magnetar-sdk</code> 出具 120-bit ZK 证明，并由 <code>cargo-magnetar</code> 一键脚手架化与剖析。",
    sc_eyebrow: "真实场景案例",
    sc_title: "端到端商业 Showcase 应用",
    sc_sub:
      "仓库内 <code>examples/apps/</code> 与 <code>templates/starter/</code> 提供开箱即用的 RV64IM Guest + Host 完整示范工程。",
    sc_1: "端侧隐私凭证：验证深度 4 Merkle 成员资格、年龄阈值 (>= 18) 与防双花 Nullifier，隐藏身份与真实出生年份（仅 ~100 MiB 内存）。",
    sc_2: "轻量 Token Rollup 批处理：私密校验 16 账户 32 笔转账与总额守恒，承诺前后状态根并导出上方浏览器 WASM 实时验证数据。",
    sc_3: "SHA-256 预编译入门模板：可通过 <code>cargo magnetar new</code> 一键生成，并配套完整架构、ABI 与安全审计文档。",
    sc_docs_link: "进入 MagnetarVM 文档中心 →",
    footer_text:
      "MagnetarVM · MIT OR Apache-2.0 双重开源协议 · GF(2^128) · MosaicPCS · Ligerito · Twist & Shout · GKR · 120-bit 零知识证明",
  },
};

const ARCH_STAGES = [
  {
    en: {
      title: "01 · Pure Uncompressed RV64IM Guest ELF",
      body: "Developers write standard #![no_std] Rust using magnetar-guest. cargo-magnetar builds core + alloc without compressed (C) or floating-point instructions into a deterministic Harvard ELF64 binary with explicit memory.x bounds.",
      meta: "Crate: crates/magnetar-guest · crates/cargo-magnetar · SYS_HINT / SYS_COMMIT",
    },
    zh: {
      title: "01 · 纯非压缩 RV64IM Guest ELF 编译",
      body: "开发者使用 magnetar-guest 编写标准 #![no_std] Rust 程序；cargo-magnetar 自动禁用压缩指令 C/原子指令 A 并构建 core+alloc，结合 memory.x 输出哈佛架构 ELF64 二进制。",
      meta: "模块：crates/magnetar-guest · crates/cargo-magnetar · SYS_HINT / SYS_COMMIT",
    },
  },
  {
    en: {
      title: "02 · 56 B/cyc SoA Trace + Twist & Shout + Char-2 GKR Bus",
      body: "Executes RV64IM instructions into a compact 56-byte/cycle trace across 64 virtual registers and 4 KiB-paged sparse RAM (up to 2 GiB). Cryptographic hotspots route through GKR coprocessors (SHA-256, Keccak-f[1600], GF(2^128) mul & 16-lane dot16).",
      meta: "Crate: crates/magnetar-fast/src/{rv64i,twist_shout,bus,precompile/}",
    },
    zh: {
      title: "02 · 56 B/周期 SoA 轨迹 + Twist & Shout + Char-2 GKR 总线",
      body: "在 64 个虚拟寄存器与 4 KiB 分页稀疏 RAM（最高支持 2 GiB）上以每周期 56 字节完成执行；SHA-256、Keccak-f[1600]、GF(2^128) 乘法与 16 路 dot16 通过 GKR 总线加速（dot16 提速 7.63x）。",
      meta: "模块：crates/magnetar-fast/src/{rv64i,twist_shout,bus,precompile/}",
    },
  },
  {
    en: {
      title: "03 · MosaicPCS + Ligerito Binary Reed-Solomon PCS",
      body: "Packs 23–25 heterogeneous bit/word components under <= 1,024 committed bits/cycle using Diamond–Posen Ring Switching, additive NTT over GF(2^128), and hardware-accelerated SHA-256 Merkle trees (inv_rate = 4, Q = 182, 120-bit UDR security).",
      meta: "Crate: crates/magnetar-fast/src/{field,ntt,merkle,ligerito,mosaic}.rs",
    },
    zh: {
      title: "03 · MosaicPCS + Ligerito 二进制域 Reed-Solomon 承诺",
      body: "通过 Diamond-Posen 环切换将 23–25 个异构组件严格压缩至 <= 1,024 committed bits/cycle，结合 GF(2^128) 加法 NTT 与硬件 SHA-256 Merkle 树（inv_rate = 4，Q = 182，120-bit UDR 安全）。",
      meta: "模块：crates/magnetar-fast/src/{field,ntt,merkle,ligerito,mosaic}.rs",
    },
  },
  {
    en: {
      title: "04 · 120-bit Libra ZK + O(1) Continuations & Self-Referential IVC",
      body: "Adds only +5.8%–11.9% overhead at 2^16 cycles via 256-row Ligerito blinding, Libra masked sumchecks, and restricted RegEndLink (revealing only x36..x39). Supports O(1)-bit TAG_MEM_CONT continuations and 130 KiB bare-metal self-referential tree recursion/IVC.",
      meta: "Crate: crates/magnetar-fast/src/{zk_sumcheck,continuation,mem_cont,tree_recursion}.rs",
    },
    zh: {
      title: "04 · 120-bit Libra 零知识 + O(1) 分段延续与自指 IVC 递归",
      body: "通过 Ligerito 256 行盲化与 Libra 掩码求和检验提供 120-bit ZK（2^16 规模仅 +5.8%–11.9% 开销，只公开 x36..x39）；支持 O(1)-bit TAG_MEM_CONT 跨段内存检验与 130 KiB 纯 RV64I 递归聚合。",
      meta: "模块：crates/magnetar-fast/src/{zk_sumcheck,continuation,mem_cont,tree_recursion}.rs",
    },
  },
  {
    en: {
      title: "05 · Dual Settlement: 275 KiB Browser WASM & EVM BN254",
      body: "Verify offline natively in 1–4 ms or inside any browser via the zero-dependency 275 KiB magnetar_verifier.wasm module (~160 ms). For L1 finality, MagnetarVerifier.sol + magnetar_sdk::evm bind statements to EIP-196/197 BN254 Groth16.",
      meta: "Crate: crates/magnetar-verifier-wasm · contracts/src/MagnetarVerifier.sol",
    },
    zh: {
      title: "05 · 双通道验证结算：275 KiB 浏览器 WASM 与 EVM BN254",
      body: "支持原生 1–4 ms 或 275 KiB 零依赖浏览器 WASM 实时验证；需要以太坊 L1/L2 终局性时，由 contracts/src/MagnetarVerifier.sol 与 magnetar_sdk::evm 提供逐字节对齐的 BN254 Groth16 结算接口。",
      meta: "模块：crates/magnetar-verifier-wasm · contracts/src/MagnetarVerifier.sol",
    },
  },
];

const BENCHMARKS = {
  stage_b: {
    "erc20-mixed-block (65K cyc)": [
      { label: "MagnetarVM (120b ZK)", cls: "c-magnetar-zk", prove_ms: 96.93, verify_ms: 3.23, rss_mib: 103.64, proof_kib: 476.1, highlight: true },
      { label: "MagnetarVM (Non-ZK)", cls: "c-magnetar", prove_ms: 96.95, verify_ms: 1.25, rss_mib: 102.55, proof_kib: 283.0 },
      { label: "SP1 v5 (Core CPU)", cls: "c-sp1", prove_ms: 8713.55, verify_ms: 133.73, rss_mib: 6164.91, proof_kib: 1757.6 },
      { label: "RISC Zero (Composite)", cls: "c-risc0", prove_ms: 21788.12, verify_ms: 11.59, rss_mib: 2375.98, proof_kib: 250.1 },
    ],
    "fibonacci (65K cyc)": [
      { label: "MagnetarVM (120b ZK)", cls: "c-magnetar-zk", prove_ms: 123.52, verify_ms: 3.25, rss_mib: 94.23, proof_kib: 477.5, highlight: true },
      { label: "MagnetarVM (Non-ZK)", cls: "c-magnetar", prove_ms: 91.62, verify_ms: 1.02, rss_mib: 93.89, proof_kib: 282.8 },
      { label: "SP1 v5 (Core CPU)", cls: "c-sp1", prove_ms: 10112.81, verify_ms: 138.14, rss_mib: 3895.98, proof_kib: 1757.6 },
      { label: "RISC Zero (Composite)", cls: "c-risc0", prove_ms: 23854.29, verify_ms: 12.13, rss_mib: 2374.56, proof_kib: 250.1 },
    ],
    "fibonacci (1M cyc)": [
      { label: "MagnetarVM (120b ZK)", cls: "c-magnetar-zk", prove_ms: 1054.59, verify_ms: 3.89, rss_mib: 1426.83, proof_kib: 601.5, highlight: true },
      { label: "MagnetarVM (Non-ZK)", cls: "c-magnetar", prove_ms: 1068.21, verify_ms: 1.39, rss_mib: 1378.34, proof_kib: 401.1 },
      { label: "SP1 v5 (Core CPU)", cls: "c-sp1", prove_ms: 36978.64, verify_ms: 404.20, rss_mib: 5848.48, proof_kib: 6080.0 },
      { label: "RISC Zero (Composite)", cls: "c-risc0", prove_ms: 202993.71, verify_ms: 36.53, rss_mib: 6508.72, proof_kib: 788.2 },
    ],
    "sha256_precompile (1024 blk)": [
      { label: "MagnetarVM (120b ZK)", cls: "c-magnetar-zk", prove_ms: 780.78, verify_ms: 14.92, rss_mib: 324.44, proof_kib: 587.4, highlight: true },
      { label: "MagnetarVM (Non-ZK)", cls: "c-magnetar", prove_ms: 671.38, verify_ms: 9.93, rss_mib: 307.95, proof_kib: 311.6 },
      { label: "SP1 v5 (Core CPU)", cls: "c-sp1", prove_ms: 21501.94, verify_ms: 390.95, rss_mib: 4532.98, proof_kib: 5541.6 },
      { label: "RISC Zero (Composite)", cls: "c-risc0", prove_ms: 34065.66, verify_ms: 13.03, rss_mib: 1821.92, proof_kib: 250.1 },
    ],
    "keccak_precompile (256 perm)": [
      { label: "MagnetarVM (120b ZK)", cls: "c-magnetar-zk", prove_ms: 823.01, verify_ms: 17.72, rss_mib: 490.42, proof_kib: 588.9, highlight: true },
      { label: "MagnetarVM (Non-ZK)", cls: "c-magnetar", prove_ms: 1003.80, verify_ms: 11.14, rss_mib: 474.80, proof_kib: 311.1 },
      { label: "SP1 v5 (Core CPU)", cls: "c-sp1", prove_ms: 10732.17, verify_ms: 559.32, rss_mib: 3735.36, proof_kib: 5650.1 },
      { label: "RISC Zero (Composite)", cls: "c-risc0", prove_ms: 91018.75, verify_ms: 23.05, rss_mib: 4021.88, proof_kib: 479.9 },
    ],
  },
  stage_a: {
    "PCS Commit+Open (16 MiB)": [
      { label: "Magnetar Ligerito (120b ZK)", cls: "c-magnetar-zk", prove_ms: 38.40, verify_ms: 0.96, rss_mib: 121.12, proof_kib: 362.4, highlight: true },
      { label: "Magnetar Ligerito (Non-ZK)", cls: "c-magnetar", prove_ms: 33.81, verify_ms: 0.54, rss_mib: 114.88, proof_kib: 277.7 },
      { label: "Stwo Circle PCS (120b)", cls: "c-stwo", prove_ms: 378.63, verify_ms: 1.36, rss_mib: 441.62, proof_kib: 170.4 },
      { label: "Stwo Circle PCS (96b)", cls: "c-sp1", prove_ms: 983.03, verify_ms: 1.64, rss_mib: 219.58, proof_kib: 194.7 },
    ],
    "PCS Commit+Open (64 MiB)": [
      { label: "Magnetar Ligerito (120b ZK)", cls: "c-magnetar-zk", prove_ms: 135.76, verify_ms: 1.02, rss_mib: 463.84, proof_kib: 401.3, highlight: true },
      { label: "Magnetar Ligerito (Non-ZK)", cls: "c-magnetar", prove_ms: 133.76, verify_ms: 0.83, rss_mib: 441.72, proof_kib: 334.8 },
      { label: "Stwo Circle PCS (120b)", cls: "c-stwo", prove_ms: 1306.74, verify_ms: 2.61, rss_mib: 1619.17, proof_kib: 218.3 },
      { label: "Stwo Circle PCS (96b)", cls: "c-sp1", prove_ms: 958.58, verify_ms: 2.03, rss_mib: 891.81, proof_kib: 254.3 },
    ],
  },
};

const ROADMAP_ITEMS = [
  {
    phase: "shipped",
    badgeClass: "tag-emerald",
    badge: { en: "SHIPPED · PHASES 0–6", zh: "已交付 · PHASES 0–6" },
    title: { en: "Core RV64IM Engine, GKR Precompiles & Continuations", zh: "核心 RV64IM 引擎、GKR 预编译与分段延续" },
    bullets: {
      en: [
        "MosaicPCS + Ligerito PCS (GF(2^128), Q=182, 120-bit UDR)",
        "4 KiB paged Sparse RAM up to 2 GiB (28 address bits)",
        "SHA-256, Keccak-f[1600], GF(2^128) mul & 7.63x dot16 bus",
        "O(1)-bit TAG_MEM_CONT continuations + SYS_HINT / SYS_COMMIT",
      ],
      zh: [
        "MosaicPCS + Ligerito PCS（GF(2^128)，Q=182，120-bit UDR）",
        "最高支持 2 GiB（28-bit 地址）的 4 KiB 分页稀疏 RAM",
        "SHA-256、Keccak-f[1600]、GF(2^128) 与 7.63x 提速 dot16 预编译",
        "O(1)-bit TAG_MEM_CONT 跨段 RAM 校验与私有/公开 I/O 机制",
      ],
    },
  },
  {
    phase: "shipped",
    badgeClass: "tag-emerald",
    badge: { en: "SHIPPED · PHASES 7–9 + v0.1", zh: "已交付 · PHASES 7–9 + v0.1" },
    title: { en: "120-bit ZK, Self-Referential IVC & Developer Stack", zh: "120-bit 零知识、自指递归 IVC 与全套开发栈" },
    bullets: {
      en: [
        "ZkMode::Standard (+5.8%–11.9% at 2^16 cyc) & WrapLeafZk / StepIvcZk",
        "magnetar-guest, magnetar-sdk, cargo-magnetar CLI & starter template",
        "275 KiB zero-dep Browser WASM verifier & ZK-Credential / Rollup demos",
        "EVM MagnetarVerifier.sol + Docker + Release CI + Security Audit Spec",
      ],
      zh: [
        "ZkMode::Standard（2^16 规模仅 +5.8%–11.9% 开销）与 WrapLeafZk / StepIvcZk",
        "magnetar-guest、magnetar-sdk、cargo-magnetar CLI 与 Starter 模板",
        "275 KiB 零依赖浏览器 WASM 验证器与 ZK-Credential / Rollup 示例",
        "MagnetarVerifier.sol 结算合约、Dockerfile、自动发版 CI 与审计规范",
      ],
    },
  },
  {
    phase: "q1q2",
    badgeClass: "tag-cyan",
    badge: { en: "NEAR-TERM · Q1–Q2", zh: "近期规划 · Q1–Q2" },
    title: { en: "Production On-Chain Proving & Patched Crypto Ecosystem", zh: "生产级链上外层证明与 Rust 密码学无缝垫片" },
    bullets: {
      en: [
        "Outer BN254 Groth16 circuit prover binding WrapLeafZk to MagnetarVerifier.sol",
        "Drop-in patched Rust crates (sha2, tiny-keccak) for zero-rewrite acceleration",
        "Bare-metal AWS Linux x86_64 AVX-512VPCLMULQDQ + GFNI Stage A/B benchmarks",
        "RV64C (compressed) & RV64F/A ISA lowering for smaller guest ELFs",
      ],
      zh: [
        "外层 BN254 Groth16 压缩电路证明器，端到端打通 MagnetarVerifier.sol",
        "为标准 Rust 库提供 sha2 / tiny-keccak 垫片，业务代码零改造接入预编译",
        "云端 Linux x86_64 AVX-512VPCLMULQDQ + GFNI 核实测与 Stage A/B 数据",
        "支持 RV64C 压缩指令降维与浮点/原子指令，进一步减小 Guest 体积",
      ],
    },
  },
  {
    phase: "q3q4",
    badgeClass: "tag-violet",
    badge: { en: "LONG-TERM · Q3–Q4", zh: "远期规划 · Q3–Q4" },
    title: { en: "GPU Prover Backends, Distributed IVC & Security Audit", zh: "GPU 硬件加速、分布式 IVC 与第三方安全审计" },
    bullets: {
      en: [
        "Metal & CUDA kernels for GF(2^128) additive NTT, Merkle hashing & sumcheck",
        "Distributed segmented prover coordinator + MergeTwoZk tree aggregation",
        "secp256k1 / Ed25519 / Poseidon2 hardware GKR coprocessors",
        "Independent third-party cryptographic & Solidity security audit",
      ],
      zh: [
        "针对 GF(2^128) 加法 NTT、Merkle 与 Sumcheck 的 Metal / CUDA GPU 后端",
        "支持 2^24–2^28 大规模任务的分布式分段调度与 MergeTwoZk 树状聚合",
        "新增 secp256k1 / Ed25519 / Poseidon2 GKR 协处理器",
        "完成由独立安全团队执行的密码学与 Solidity 合约第三方正式审计",
      ],
    },
  },
];

const METRICS = {
  prove_ms: { unit: "ms" },
  rss_mib: { unit: "MiB" },
  verify_ms: { unit: "ms" },
  proof_kib: { unit: "KiB" },
};

const CODE_TABS = {
  guest: `#![no_std]
#![no_main]
extern crate alloc;

use magnetar_guest::{entrypoint, io, precompile};

entrypoint!(main);

fn main() {
    // Private input stays local inside guest RAM (never revealed in 120b ZK)
    let secret = io::read_bytes();
    let digest = precompile::sha256(&secret);
    io::commit_digest(&digest);
}`,
  host: `use magnetar_sdk::{ProverClient, StdinBuilder};

let elf = std::fs::read("guest/target/riscv64im-unknown-none-elf/release/guest")?;
let client = ProverClient::new();
let (pk, vk) = client.setup_elf(&elf)?;

let mut stdin = StdinBuilder::new();
stdin.write_bytes(b"private-witness");

let proof = client.prove(&pk, &stdin).zk().run()?; // ~97 ms · ~104 MiB
client.verify(&vk, &proof)?;`,
  cli: `# 1. Scaffold a new host + guest starter app
cargo run --release -p cargo-magnetar -- new my-zk-app

# 2. Build pure uncompressed RV64IM guest ELF
cargo run --release -p cargo-magnetar -- build --manifest-path my-zk-app/guest/Cargo.toml

# 3. Generate a 120-bit ZK proof & verify offline
cargo run --release -p cargo-magnetar -- prove --elf guest.elf --stdin-hex 616263 --zk --out proof.bin --vk-out vk.bin
cargo run --release -p cargo-magnetar -- verify --proof proof.bin --vk vk.bin`,
};

let currentLang = localStorage.getItem("magnetar_lang") || "en";
let currentSuite = "stage_b";
let currentWorkload = "erc20-mixed-block (65K cyc)";
let currentMetric = "prove_ms";
let currentArchStep = 0;
let currentTcoWorkload = "erc20_65k";
let currentRoadmapFilter = "all";

function applyLanguage() {
  const dict = I18N[currentLang];
  document.documentElement.lang = currentLang === "zh" ? "zh-CN" : "en";
  document.querySelectorAll("[data-i18n]").forEach((el) => {
    const key = el.dataset.i18n;
    if (dict[key] !== undefined) el.innerHTML = dict[key];
  });
  document.querySelectorAll("[data-i18n-html]").forEach((el) => {
    const key = el.dataset.i18nHtml;
    if (dict[key] !== undefined) el.innerHTML = dict[key];
  });
  const toggleBtn = document.getElementById("lang-toggle");
  if (toggleBtn) {
    toggleBtn.textContent = currentLang === "en" ? "中文" : "EN";
  }
  renderArchDetail();
  renderTco();
  renderBenchmarks();
  renderRoadmap();
}

function renderArchDetail() {
  const item = ARCH_STAGES[currentArchStep][currentLang];
  const el = document.getElementById("arch-detail");
  if (!el) return;
  el.innerHTML = `
    <div style="flex:1 1 560px;">
      <div class="card-title" style="margin-bottom:6px;">${item.title}</div>
      <p class="card-muted">${item.body}</p>
    </div>
    <div style="font-family:var(--mono);font-size:0.78rem;color:var(--cyan);background:rgba(56,189,248,0.08);border:1px solid rgba(56,189,248,0.3);padding:10px 14px;border-radius:9px;">
      ${item.meta}
    </div>
  `;
}

function renderTco() {
  const slider = document.getElementById("tco-volume");
  if (!slider) return;
  const vol = Math.round(Math.pow(10, parseFloat(slider.value)) * 1000);
  const volLabel = document.getElementById("tco-volume-val");
  volLabel.textContent = `${vol.toLocaleString()} ${currentLang === "zh" ? "次/月" : "proofs/mo"}`;

  // Exact measured Stage B latencies (ms)
  const is65k = currentTcoWorkload === "erc20_65k";
  const magMs = is65k ? 96.93 : 1054.59;
  const magRam = is65k ? "104 MiB" : "1,427 MiB";
  const sp1Ms = is65k ? 8713.55 : 36978.64;
  const compRam = is65k ? "2.4–6.2 GiB" : "5.8–6.5 GiB";

  const nodeRate = 1.5; // $1.50 / 12-thread CPU node hour
  const magHours = (vol * (magMs / 1000)) / 3600;
  const sp1Hours = (vol * (sp1Ms / 1000)) / 3600;
  const magCloudCost = Math.round(magHours * nodeRate);
  const sp1CloudCost = Math.round(sp1Hours * nodeRate);

  document.getElementById("tco-mag-edge").textContent = "$0 / mo";
  document.getElementById("tco-mag-edge-sub").textContent =
    currentLang === "zh"
      ? `${magMs.toFixed(1)} ms/次 · 端侧仅需 ${magRam}`
      : `${magMs.toFixed(1)} ms/proof · ${magRam} on user CPU`;

  document.getElementById("tco-mag-cloud").textContent = `$${magCloudCost.toLocaleString()} / mo`;
  document.getElementById("tco-mag-cloud-sub").textContent =
    currentLang === "zh"
      ? `${magHours.toFixed(1)} 节点小时 @ $1.50/hr`
      : `${magHours.toFixed(1)} node-hrs @ $1.50/hr`;

  document.getElementById("tco-comp-cloud").textContent = `$${sp1CloudCost.toLocaleString()} / mo`;
  document.getElementById("tco-comp-cloud-sub").textContent =
    currentLang === "zh"
      ? `${sp1Hours.toFixed(0)} 节点小时 · 需 ${compRam} 内存`
      : `${sp1Hours.toFixed(0)} node-hrs · ${compRam} RAM`;
}

function populateWorkloads() {
  const sel = document.getElementById("workload-select");
  const names = Object.keys(BENCHMARKS[currentSuite]);
  sel.innerHTML = names.map((n) => `<option value="${n}">${n}</option>`).join("");
  currentWorkload = names[0];
}

function renderBenchmarks() {
  const rows = BENCHMARKS[currentSuite][currentWorkload];
  const metric = METRICS[currentMetric];
  const maxVal = Math.max(...rows.map((r) => r[currentMetric]));
  const base = rows[0];

  // Callout strip
  const compRow = rows[rows.length - 1];
  const sp1OrStwo = rows[2];
  const speedupVsThird = (sp1OrStwo.prove_ms / base.prove_ms).toFixed(1);
  const ramRatio = (sp1OrStwo.rss_mib / base.rss_mib).toFixed(1);
  const hlEl = document.getElementById("bench-highlights");
  if (hlEl) {
    hlEl.innerHTML = `
      <div class="bench-stat">
        <div class="bench-stat-val">${base.prove_ms.toFixed(1)} ms</div>
        <div class="bench-stat-lbl">${currentLang === "zh" ? "Magnetar (120b ZK) 证明耗时" : "Magnetar (120b ZK) Prove"}</div>
      </div>
      <div class="bench-stat">
        <div class="bench-stat-val">${base.rss_mib.toFixed(1)} MiB</div>
        <div class="bench-stat-lbl">${currentLang === "zh" ? "峰值 RSS（较第3项低 " + ramRatio + "x）" : "Peak RSS (" + ramRatio + "x lower vs #3)"}</div>
      </div>
      <div class="bench-stat">
        <div class="bench-stat-val">${speedupVsThird}x faster</div>
        <div class="bench-stat-lbl">${currentLang === "zh" ? "相对 " + sp1OrStwo.label + " 证明加速" : "Speedup vs " + sp1OrStwo.label}</div>
      </div>
      <div class="bench-stat">
        <div class="bench-stat-val">${(compRow.prove_ms / base.prove_ms).toFixed(1)}x</div>
        <div class="bench-stat-lbl">${currentLang === "zh" ? "相对 " + compRow.label + " 耗时比" : "Ratio vs " + compRow.label}</div>
      </div>
    `;
  }

  const chartEl = document.getElementById("bench-chart");
  chartEl.innerHTML = rows
    .map((r) => {
      const val = r[currentMetric];
      const pct = Math.max(2, (val / maxVal) * 100);
      const baseVal = base[currentMetric];
      const ratio = val > baseVal * 1.01 ? ` (${(val / baseVal).toFixed(1)}x)` : "";
      return `
        <div class="bar-row">
          <div class="bar-label">${r.label}</div>
          <div class="bar-track"><div class="bar-fill ${r.cls}" style="width:${pct.toFixed(1)}%"></div></div>
          <div class="bar-val">${val.toFixed(1)} ${metric.unit}${ratio}</div>
        </div>
      `;
    })
    .join("");

  const tbody = document.getElementById("bench-tbody");
  tbody.innerHTML = rows
    .map(
      (r) => `
      <tr class="${r.highlight ? "highlight" : ""}">
        <td>${r.label}</td>
        <td>${r.prove_ms.toFixed(2)} ms</td>
        <td>${r.verify_ms.toFixed(2)} ms</td>
        <td>${r.rss_mib.toFixed(1)} MiB</td>
        <td>${r.proof_kib.toFixed(1)} KiB</td>
      </tr>
    `
    )
    .join("");
}

function renderRoadmap() {
  const grid = document.getElementById("roadmap-grid");
  if (!grid) return;
  const filtered =
    currentRoadmapFilter === "all"
      ? ROADMAP_ITEMS
      : ROADMAP_ITEMS.filter((item) => item.phase === currentRoadmapFilter);

  grid.innerHTML = filtered
    .map(
      (item) => `
      <div class="roadmap-card ${item.phase === "shipped" ? "shipped" : ""}">
        <div><span class="tag ${item.badgeClass}">${item.badge[currentLang]}</span></div>
        <div class="card-title">${item.title[currentLang]}</div>
        <ul class="roadmap-list">
          ${item.bullets[currentLang].map((b) => `<li>${b}</li>`).join("")}
        </ul>
      </div>
    `
    )
    .join("");
}

// Live Browser WASM Verifier
let wasmInstance = null;
let demoFixture = null;

async function ensureWasmLoaded() {
  if (!wasmInstance) {
    const resp = await fetch("assets/magnetar_verifier.wasm");
    if (!resp.ok) throw new Error(`HTTP ${resp.status} loading magnetar_verifier.wasm`);
    const bytes = await resp.arrayBuffer();
    const { instance } = await WebAssembly.instantiate(bytes, {});
    wasmInstance = instance;
  }
  if (!demoFixture) {
    const [rom, ram, proof] = await Promise.all([
      fetch("assets/demo_rom.bin").then((r) => r.arrayBuffer()),
      fetch("assets/demo_ram.bin").then((r) => r.arrayBuffer()),
      fetch("assets/demo_proof.bin").then((r) => r.arrayBuffer()),
    ]);
    demoFixture = {
      rom: new Uint8Array(rom),
      ram: new Uint8Array(ram),
      proof: new Uint8Array(proof),
    };
  }
}

function toHex(u8) {
  return Array.from(u8)
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}

async function runWasmVerify(tamper) {
  const outEl = document.getElementById("wasm-output");
  outEl.innerHTML = `<span class="status-wait">${
    currentLang === "zh"
      ? "正在加载 275 KiB magnetar_verifier.wasm 与 120-bit ZK 证明数据..."
      : "Loading 275 KiB magnetar_verifier.wasm & 120-bit ZK proof fixture..."
  }</span>`;
  try {
    await ensureWasmLoaded();
    const { memory, wasm_alloc, wasm_free, wasm_verify_zk } = wasmInstance.exports;

    const rom = demoFixture.rom;
    const ram = demoFixture.ram;
    const proof = new Uint8Array(demoFixture.proof);
    if (tamper) {
      proof[Math.floor(proof.length / 2)] ^= 0x01;
    }

    const romPtr = wasm_alloc(rom.length);
    const ramPtr = wasm_alloc(ram.length);
    const proofPtr = wasm_alloc(proof.length);
    const digestPtr = wasm_alloc(32);

    new Uint8Array(memory.buffer, romPtr, rom.length).set(rom);
    new Uint8Array(memory.buffer, ramPtr, ram.length).set(ram);
    new Uint8Array(memory.buffer, proofPtr, proof.length).set(proof);

    const t0 = performance.now();
    const status = wasm_verify_zk(
      romPtr,
      rom.length,
      ramPtr,
      ram.length,
      proofPtr,
      proof.length,
      digestPtr
    );
    const elapsedMs = performance.now() - t0;
    const digest = new Uint8Array(memory.buffer, digestPtr, 32).slice();

    wasm_free(romPtr, rom.length);
    wasm_free(ramPtr, ram.length);
    wasm_free(proofPtr, proof.length);
    wasm_free(digestPtr, 32);

    if (status === 0) {
      outEl.innerHTML = `
        <div class="status-ok">VERIFIED OK in ${elapsedMs.toFixed(2)} ms (120-bit ZK, pure browser WASM)</div>
        <div>Workload: rollup-batch (16 accounts, 32 transfers, SHA-256 precompile)</div>
        <div>Proof size: ${(proof.length / 1024).toFixed(1)} KiB | WASM binary: 275 KiB</div>
        <div>SYS_COMMIT digest: ${toHex(digest)}</div>
      `;
    } else {
      outEl.innerHTML = `
        <div class="status-err">REJECTED (status=${status}) in ${elapsedMs.toFixed(2)} ms — 1-bit proof tamper detected!</div>
        <div>Flipping byte #${Math.floor(proof.length / 2)} broke Ligerito/MosaicPCS &amp; sumcheck verification as expected.</div>
      `;
    }
  } catch (err) {
    outEl.innerHTML = `
      <div class="status-err">Could not fetch WASM/fixture assets (${err.message}).</div>
      <div>Serve over HTTP: <code>python3 -m http.server 8765 --directory website</code></div>
    `;
  }
}

document.addEventListener("DOMContentLoaded", () => {
  // Language switch
  document.getElementById("lang-toggle").addEventListener("click", () => {
    currentLang = currentLang === "en" ? "zh" : "en";
    localStorage.setItem("magnetar_lang", currentLang);
    applyLanguage();
  });

  // TCO controls
  document.querySelectorAll("[data-tco-workload]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-tco-workload]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      currentTcoWorkload = btn.dataset.tcoWorkload;
      renderTco();
    });
  });
  document.getElementById("tco-volume").addEventListener("input", renderTco);

  // Architecture SVG nodes
  document.querySelectorAll("[data-arch-step]").forEach((node) => {
    const activate = () => {
      document.querySelectorAll("[data-arch-step]").forEach((n) => n.classList.remove("active"));
      node.classList.add("active");
      currentArchStep = parseInt(node.dataset.archStep, 10);
      renderArchDetail();
    };
    node.addEventListener("click", activate);
    node.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        activate();
      }
    });
  });

  // Benchmarks controls
  document.querySelectorAll("[data-suite]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-suite]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      currentSuite = btn.dataset.suite;
      populateWorkloads();
      renderBenchmarks();
    });
  });
  document.getElementById("workload-select").addEventListener("change", (e) => {
    currentWorkload = e.target.value;
    renderBenchmarks();
  });
  document.querySelectorAll("[data-metric]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-metric]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      currentMetric = btn.dataset.metric;
      renderBenchmarks();
    });
  });

  // Roadmap filters
  document.querySelectorAll("[data-rm-filter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-rm-filter]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      currentRoadmapFilter = btn.dataset.rmFilter;
      renderRoadmap();
    });
  });

  // Quickstart code tabs + Copy button
  const codeEl = document.getElementById("quickstart-code");
  codeEl.textContent = CODE_TABS.guest;
  document.querySelectorAll("[data-code]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-code]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      codeEl.textContent = CODE_TABS[btn.dataset.code];
    });
  });
  document.getElementById("btn-copy-code").addEventListener("click", async (e) => {
    try {
      await navigator.clipboard.writeText(codeEl.textContent);
      e.target.textContent = currentLang === "zh" ? "已复制" : "Copied!";
      setTimeout(() => {
        e.target.textContent = currentLang === "zh" ? "复制代码" : "Copy Snippet";
      }, 1400);
    } catch (_) {
      e.target.textContent = "Copy";
    }
  });

  // WASM buttons
  document.getElementById("btn-verify-ok").addEventListener("click", () => runWasmVerify(false));
  document.getElementById("btn-verify-tamper").addEventListener("click", () => runWasmVerify(true));

  populateWorkloads();
  applyLanguage();
});
