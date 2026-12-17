// Structured bilingual (EN + ZH) technical & commercial documentation synced with docs/*.md
// Keeping content self-contained inside website/ allows standalone static hosting without parent folder access.

const DOCS_GROUPS = [
  {
    id: "overview",
    title: { en: "Overview & Commercial Value", zh: "概览与商业价值" },
    pages: [
      {
        id: "getting-started",
        title: { en: "Getting Started (5-Min Tutorial)", zh: "5 分钟快速上手" },
        source: "docs/getting-started.md",
        html: {
          en: `
            <h1>Getting Started with MagnetarVM</h1>
            <p>Go from a clean checkout to compiling, proving in <strong>120-bit Zero-Knowledge</strong>, and verifying an RV64IM guest ELF in ~5 minutes.</p>
            <h2>1. Prerequisites</h2>
            <ul>
              <li><strong>Rust toolchain (1.80+)</strong> via <code>rustup.rs</code>.</li>
              <li><strong><code>rust-src</code> component</strong> (compiles pure uncompressed RV64IM <code>core</code>/<code>alloc</code> without 16-bit RVC instructions):
                <pre>rustup component add rust-src</pre>
              </li>
              <li><strong>Native SIMD</strong>: pass <code>RUSTFLAGS="-C target-cpu=native"</code> on the host to enable NEON <code>vmull_p64</code>/<code>vsha256*</code> (ARM64) or <code>PCLMULQDQ</code>/<code>SHA-NI</code> (x86_64).</li>
            </ul>
            <h2>2. Scaffold, Build &amp; Run</h2>
            <pre># 1. Scaffold a ready-to-run host + guest project
cargo run --release -p cargo-magnetar -- new my-zk-app
cd my-zk-app

# 2. Build pure uncompressed RV64IM guest ELF
cargo run --release -p cargo-magnetar -- build --manifest-path guest/Cargo.toml

# 3. Execute, generate 120-bit ZK proof (~97 ms / ~104 MiB), and verify
RUSTFLAGS="-C target-cpu=native" cargo run --release --manifest-path host/Cargo.toml</pre>
            <h2>3. Direct CLI Prove, Verify &amp; Profile</h2>
            <pre># Profile virtual cycles and .symtab function hotspots
cargo run --release -p cargo-magnetar -- profile --elf path/to/guest.elf

# Prove with 120-bit ZK and save ProofBundle + VerifyingKey
cargo run --release -p cargo-magnetar -- prove --elf guest.elf --stdin-hex 616263 --zk --out proof.bin --vk-out vk.bin

# Verify offline
cargo run --release -p cargo-magnetar -- verify --proof proof.bin --vk vk.bin</pre>
          `,
          zh: `
            <h1>MagnetarVM 快速上手（5 分钟教程）</h1>
            <p>只需约 5 分钟，即可完成从环境准备到编译纯 RV64IM Guest ELF、生成 <strong>120-bit 零知识证明</strong>并完成本地验证。</p>
            <h2>1. 前置依赖</h2>
            <ul>
              <li><strong>Rust 工具链（1.80+）</strong>：通过 <code>rustup.rs</code> 安装。</li>
              <li><strong><code>rust-src</code> 组件</strong>（用于构建不含 16-bit 压缩指令 RVC 的纯 RV64IM <code>core</code>/<code>alloc</code>）：
                <pre>rustup component add rust-src</pre>
              </li>
              <li><strong>原生硬件加速</strong>：在 Host 端传入 <code>RUSTFLAGS="-C target-cpu=native"</code>，启用 ARM64 NEON <code>vmull_p64</code>/<code>vsha256*</code> 或 x86_64 <code>PCLMULQDQ</code>/<code>SHA-NI</code>。</li>
            </ul>
            <h2>2. 一键初始化、编译与运行</h2>
            <pre># 1. 创建完整的 host + guest 脚手架工程
cargo run --release -p cargo-magnetar -- new my-zk-app
cd my-zk-app

# 2. 编译纯非压缩 RV64IM Guest ELF
cargo run --release -p cargo-magnetar -- build --manifest-path guest/Cargo.toml

# 3. 执行并生成 120-bit ZK 证明（约 97 ms / ~104 MiB）与验证
RUSTFLAGS="-C target-cpu=native" cargo run --release --manifest-path host/Cargo.toml</pre>
            <h2>3. 直接使用 CLI 进行证明、验证与剖析</h2>
            <pre># 按指令类别与 .symtab 函数符号剖析虚拟周期热点
cargo run --release -p cargo-magnetar -- profile --elf path/to/guest.elf

# 生成 120-bit ZK 证明并保存 ProofBundle 与 VerifyingKey
cargo run --release -p cargo-magnetar -- prove --elf guest.elf --stdin-hex 616263 --zk --out proof.bin --vk-out vk.bin

# 离线验证证明
cargo run --release -p cargo-magnetar -- verify --proof proof.bin --vk vk.bin</pre>
          `,
        },
      },
      {
        id: "commercial-use-cases",
        title: { en: "Commercial Value & Edge Economics", zh: "商业价值与边缘计算经济学" },
        source: "docs/commercial-use-cases.md",
        html: {
          en: `
            <h1>Commercial Use Cases &amp; Edge Economics</h1>
            <p>General-purpose BabyBear STARK zkVMs typically consume <strong>2.4–6.2 GiB RAM</strong> and <strong>8–200+ seconds</strong> of CPU time at 65K cycles, forcing teams to run cloud GPU prover clusters and ask users to upload raw private data. MagnetarVM runs 120-bit ZK RV64IM proofs in <strong>93–104 MiB RSS</strong> and <strong>~97 ms</strong> on ordinary CPUs.</p>
            <h2>Three Commercial Pillars</h2>
            <ol>
              <li><strong>$0 Cloud GPU COGS (Edge-First Proving)</strong>: Consumer privacy &amp; compliance apps run proving directly on users' laptops or lightweight CPU microservices instead of renting GPU clusters.</li>
              <li><strong>Zero-Upload PII Sovereignty</strong>: Passports, JWTs, bank statements, and keys enter <code>SYS_HINT</code> strictly inside local RAM; only the 32-byte <code>SYS_COMMIT</code> digest leaves the device (GDPR/CCPA minimization).</li>
              <li><strong>Dual Settlement (275 KiB Browser WASM + EVM L1/L2)</strong>: Verify natively in 1–4 ms, inside any browser via <code>magnetar_verifier.wasm</code>, or settle on Ethereum using <code>contracts/src/MagnetarVerifier.sol</code>.</li>
            </ol>
            <h2>Flagship Commercial Verticals</h2>
            <ul>
              <li><strong>Client-Side Identity / ZK-KYC</strong> (<code>examples/apps/zk-credential/</code>): Depth-4 Merkle allowlist membership + age threshold + nullifier in <strong>4,080 cycles / 86.33 ms</strong>.</li>
              <li><strong>App-Specific Rollup Sequencers</strong> (<code>examples/apps/rollup-batch/</code>): Batch transfer verification &amp; state-root proof in <strong>6,360 cycles / 103.20 ms</strong>.</li>
              <li><strong>DePIN &amp; Edge Audit Telemetry</strong>: Post-quantum <code>GF(2^128)</code> + SHA-256 attestations on resource-constrained ARM64/x86_64 edge nodes.</li>
            </ul>
            <h2>Honest Trade-Off Positioning</h2>
            <p>MagnetarVM's native STARK proofs are <code>~226–601 KiB</code> — ideal for Web2 APIs, light clients, and DA, while Ethereum L1 calldata settlement uses the outer BN254 Groth16 wrapper interface defined in <code>contracts/src/MagnetarVerifier.sol</code>.</p>
          `,
          zh: `
            <h1>商业应用场景与边缘计算经济学</h1>
            <p>传统通用 BabyBear STARK zkVM 在 65K 周期规模下往往需要 <strong>2.4–6.2 GiB 内存</strong> 与 <strong>8–200+ 秒</strong> CPU 计算耗时，迫使团队租赁云端 GPU 集群并让用户上传敏感隐私原文。MagnetarVM 仅需 <strong>93–104 MiB 峰值内存</strong> 与 <strong>~97 ms</strong> 即可在普通 CPU 上完成 120-bit ZK 证明。</p>
            <h2>三大核心商业支柱</h2>
            <ol>
              <li><strong>$0 云端 GPU 算力成本（端侧直出架构）</strong>：消费级隐私与合规应用可直接在用户笔记本或轻量级 CPU 微服务上出证明，摆脱高昂的按次云端 GPU 账单。</li>
              <li><strong>零上传数据主权（GDPR / CCPA 合规）</strong>：护照、JWT 凭证、银行流水等通过 <code>SYS_HINT</code> 严格滞留在本地内存中，离开设备的仅有 32 字节 <code>SYS_COMMIT</code> 摘要。</li>
              <li><strong>双通道结算（275 KiB 浏览器 WASM + EVM L1/L2）</strong>：原生 1–4 ms 或浏览器 <code>magnetar_verifier.wasm</code> 毫秒级验证服务 Web2/轻客户端；需要链上终局性时通过 <code>contracts/src/MagnetarVerifier.sol</code> 完成 BN254 Groth16 结算。</li>
            </ol>
            <h2>高价值商业落地场景</h2>
            <ul>
              <li><strong>客户端隐私身份 / ZK-KYC</strong>（<code>examples/apps/zk-credential/</code>）：深度 4 Merkle 成员资格 + 年龄阈值 + 防双花 Nullifier，实测 <strong>4,080 周期 / 86.33 ms</strong>。</li>
              <li><strong>应用专属 Rollup 与游戏批处理</strong>（<code>examples/apps/rollup-batch/</code>）：16 账户 32 笔转账余额守恒与状态根证明，实测 <strong>6,360 周期 / 103.20 ms</strong>。</li>
              <li><strong>DePIN 边缘设备可信遥测与审计</strong>：在资源受限的 ARM64/x86_64 边缘网关上生成抗量子 <code>GF(2^128)</code> + SHA-256 完整性凭证。</li>
            </ul>
            <h2>客观技术权衡</h2>
            <p>MagnetarVM 原生 STARK 证明体积约 <code>~226–601 KiB</code>（极适合 Web2 API、浏览器与轻客户端），若需直接上链至以太坊 L1 Calldata，可通过 <code>contracts/src/MagnetarVerifier.sol</code> 对接外层 BN254 Groth16 压缩接口。</p>
          `,
        },
      },
      {
        id: "roadmap",
        title: { en: "Roadmap & Milestones", zh: "产品与技术路线图" },
        source: "docs/roadmap.md",
        html: {
          en: `
            <h1>Roadmap &amp; Milestones</h1>
            <h2>Shipped in Mainline (Phases 0–9 + v0.1)</h2>
            <ul>
              <li><strong>Phases 0–4</strong>: MosaicPCS + Ligerito PCS (120-bit UDR), Harvard RV64IM, sparse 2 GiB RAM, GKR Char-2 bus, native RV64M, SHA-256 / Keccak-f[1600] / GF(2^128) / dot16 precompiles.</li>
              <li><strong>Phases 5–7</strong>: Parallel continuations with <code>O(1)</code>-bit <code>TAG_MEM_CONT</code> RAM check, <code>SYS_HINT</code>/<code>SYS_COMMIT</code>, 130 KiB bare-metal pure-RV64I verifier ELF, self-referential <code>WrapLeaf</code>/<code>MergeTwo</code>/<code>StepIvc</code>.</li>
              <li><strong>Phases 8–9 &amp; Ecosystem</strong>: <code>ZkMode::Standard</code>, Stage A/B benchmarks, <code>magnetar-guest</code>, <code>magnetar-sdk</code>, <code>cargo-magnetar</code>, <code>magnetar-verifier-wasm</code>, <code>contracts/MagnetarVerifier.sol</code>, Dockerfile &amp; Release CI.</li>
            </ul>
            <h2>Near-Term (Q1–Q2)</h2>
            <ul>
              <li><strong>Outer BN254 Groth16 Prover Crate</strong>: End-to-end SNARK compression of <code>WrapLeafZk</code>/<code>StepIvcZk</code> matching <code>MagnetarVerifier.sol</code>.</li>
              <li><strong>Patched Rust Crypto Crates</strong>: Drop-in <code>sha2</code> and <code>tiny-keccak</code> shims invoking Magnetar precompiles automatically.</li>
              <li><strong>Cloud Linux x86_64 AVX-512 / GFNI</strong>: Full datacenter x86_64 benchmark baselines alongside Apple Silicon.</li>
              <li><strong>Extended ISA (<code>RV64C/F/A</code>)</strong>: Compressed instruction lowering and broader Rust ecosystem support.</li>
            </ul>
            <h2>Long-Term (Q3–Q4)</h2>
            <ul>
              <li><strong>Metal &amp; CUDA GPU Backends</strong> for additive NTT, Merkle trees, and sumchecks.</li>
              <li><strong>Distributed Prover Coordinator</strong> for multi-node 2^24–2^28 cycle workloads.</li>
              <li><strong>Independent Security Audit</strong> covering PCS, VM soundness, recursion, and EVM settlement.</li>
            </ul>
          `,
          zh: `
            <h1>产品与技术路线图（Roadmap）</h1>
            <h2>主线已交付能力（Phases 0–9 + v0.1）</h2>
            <ul>
              <li><strong>Phases 0–4</strong>：MosaicPCS + Ligerito PCS（120-bit UDR）、哈佛架构 RV64IM、2 GiB 稀疏内存、Char-2 GKR 总线、原生 RV64M、SHA-256 / Keccak-f[1600] / GF(2^128) / dot16 预编译。</li>
              <li><strong>Phases 5–7</strong>：<code>O(1)</code>-bit <code>TAG_MEM_CONT</code> 跨段延续、<code>SYS_HINT</code>/<code>SYS_COMMIT</code>、130 KiB 纯 RV64I 自指递归验证 ELF、<code>WrapLeaf</code>/<code>MergeTwo</code>/<code>StepIvc</code> 全模式。</li>
              <li><strong>Phases 8–9 与开发者生态</strong>：<code>ZkMode::Standard</code>、Stage A/B 实测评测、<code>magnetar-guest</code>、<code>magnetar-sdk</code>、<code>cargo-magnetar</code>、<code>magnetar-verifier-wasm</code>、<code>MagnetarVerifier.sol</code>、Dockerfile 与 Release CI。</li>
            </ul>
            <h2>近期规划（Q1–Q2）</h2>
            <ul>
              <li><strong>外层 BN254 Groth16 证明器包</strong>：端到端压缩 <code>WrapLeafZk</code>/<code>StepIvcZk</code> 至 256 字节并对接 <code>MagnetarVerifier.sol</code>。</li>
              <li><strong>Rust 生态加密库无缝垫片</strong>：提供 <code>sha2</code>、<code>tiny-keccak</code> 等 patched crates，现有代码零修改触发预编译。</li>
              <li><strong>云端 Linux x86_64 AVX-512 / GFNI 实测</strong>：补齐 AWS / 裸金属服务器多核基准矩阵。</li>
              <li><strong>扩展指令集（<code>RV64C/F/A</code>）</strong>：支持压缩指令降维与原子/浮点兼容。</li>
            </ul>
            <h2>远期规划（Q3–Q4）</h2>
            <ul>
              <li><strong>Metal &amp; CUDA GPU 加速后端</strong>：将加法 NTT、Merkle 哈希与 Sumcheck 卸载至消费级及数据中心 GPU。</li>
              <li><strong>分布式多机协同证明器</strong>：多节点并行证明 2^24–2^28 周期大程序并通过 <code>MergeTwoZk</code> 聚合成单个常量大小证明。</li>
              <li><strong>第三方独立安全审计</strong>：全面审计 PCS、VM 约束完备性、递归与 EVM 合约。</li>
            </ul>
          `,
        },
      },
    ],
  },
  {
    id: "dev",
    title: { en: "Developer Guides", zh: "开发者指南" },
    pages: [
      {
        id: "guest-guide",
        title: { en: "Guest Development (magnetar-guest)", zh: "Guest 开发指南 (magnetar-guest)" },
        source: "docs/guest-guide.md",
        html: {
          en: `
            <h1>Guest Development Guide (<code>magnetar-guest</code>)</h1>
            <p>Guest programs are <code>#![no_std]</code> Rust binaries compiled to bare-metal uncompressed <code>RV64IM</code> using <code>riscv64im-unknown-none-elf.json</code> and <code>memory.x</code>.</p>
            <h2>Runtime &amp; Allocator (<code>rt</code> feature)</h2>
            <ul>
              <li><code>entrypoint!(main)</code> wires <code>_start</code> (sets <code>__global_pointer$</code> and <code>_stack_top</code>, halts via <code>SYS_EXIT(0)</code>).</li>
              <li><strong>O(1) Segregated-Bin + Bump Allocator</strong> spanning <code>[_heap_start, _heap_end)</code> for <code>alloc::vec::Vec</code> etc.</li>
              <li><strong>Trapping Panic Handler</strong> executes <code>ebreak</code> so panicking guests can never produce valid proofs.</li>
            </ul>
            <h2>Guest I/O &amp; Precompiles</h2>
            <pre>use magnetar_guest::{entrypoint, io, precompile};

entrypoint!(main);

fn main() {
    let secret = io::read_bytes();       // matches StdinBuilder::write_bytes
    let digest = precompile::sha256(&amp;secret);
    io::commit_digest(&amp;digest);          // binds 32 bytes to x36..x39
}</pre>
            <p>All precompiles (<code>sha256</code>, <code>keccak_f1600</code>, <code>gf128_mul</code>, <code>gf128_dot16</code>) automatically fall back to exact software implementations on non-RISC-V hosts for native <code>cargo test</code> unit testing.</p>
          `,
          zh: `
            <h1>Guest 开发指南（<code>magnetar-guest</code>）</h1>
            <p>Guest 程序使用标准 <code>#![no_std]</code> Rust 编写，配合 <code>riscv64im-unknown-none-elf.json</code> 与 <code>memory.x</code> 编译为纯非压缩 <code>RV64IM</code> 裸机 ELF。</p>
            <h2>运行时与内存分配器（<code>rt</code> 特性）</h2>
            <ul>
              <li><code>entrypoint!(main)</code> 自动生成 <code>_start</code>（初始化 <code>__global_pointer$</code> 与 <code>_stack_top</code>，返回后调用 <code>SYS_EXIT(0)</code> 停机）。</li>
              <li><strong>O(1) Segregated-Bin + Bump 堆分配器</strong>：管理 <code>[_heap_start, _heap_end)</code>，支持 <code>alloc::vec::Vec</code> 等动态容器。</li>
              <li><strong>安全 Panic 处理</strong>：执行 <code>ebreak</code> 陷阱，保证触发 panic 的执行轨迹绝对无法出合法证明。</li>
            </ul>
            <h2>私有输入与预编译接口</h2>
            <pre>use magnetar_guest::{entrypoint, io, precompile};

entrypoint!(main);

fn main() {
    let secret = io::read_bytes();       // 与 Host StdinBuilder::write_bytes 字节对齐
    let digest = precompile::sha256(&amp;secret);
    io::commit_digest(&amp;digest);          // 将 32 字节摘要绑定至公开寄存器 x36..x39
}</pre>
            <p>所有预编译（<code>sha256</code>、<code>keccak_f1600</code>、<code>gf128_mul</code>、<code>gf128_dot16</code>）在非 RISC-V 宿主机上均自动退化为等价软件实现，方便直接用 <code>cargo test</code> 原生跑通单元测试。</p>
          `,
        },
      },
      {
        id: "sdk-reference",
        title: { en: "Host SDK Reference (magnetar-sdk)", zh: "Host SDK 参考 (magnetar-sdk)" },
        source: "docs/sdk-reference.md",
        html: {
          en: `
            <h1>Host SDK Reference (<code>magnetar-sdk</code>)</h1>
            <p><code>magnetar-sdk</code> unifies ELF loading, dry-run execution, cycle profiling, single-shot/segmented proving (Non-ZK &amp; 120-bit ZK), proof serialization, and EVM statement derivation.</p>
            <h2>Core Workflow</h2>
            <pre>use magnetar_sdk::{ProverClient, StdinBuilder};
use magnetar_sdk::evm::EvmPublicStatement;

let client = ProverClient::new();
let (pk, vk) = client.setup_elf(&amp;elf_bytes)?;

let mut stdin = StdinBuilder::new();
stdin.write_bytes(b"witness");

// Dry-run execution (no proof)
let summary = client.execute(&amp;pk, &amp;stdin)?;

// 120-bit ZK single-shot (or add .segment_log_cycles(16) for segmented continuations)
let bundle = client.prove(&amp;pk, &amp;stdin).zk().run()?;
client.verify(&amp;vk, &amp;bundle)?;

// Optional EVM BN254 statement derivation
let evm_stmt = EvmPublicStatement::from_vk_and_bundle(&amp;vk, &amp;bundle);
let bn254_scalar = evm_stmt.to_bn254_public_input();</pre>
          `,
          zh: `
            <h1>Host SDK API 参考（<code>magnetar-sdk</code>）</h1>
            <p><code>magnetar-sdk</code> 为 Host 端提供统一接口，封装了 ELF 加载、空跑执行、周期剖析、单段/分段证明生成（透明与 120-bit 零知识）、序列化及 EVM 陈述桥接。</p>
            <h2>标准调用流程</h2>
            <pre>use magnetar_sdk::{ProverClient, StdinBuilder};
use magnetar_sdk::evm::EvmPublicStatement;

let client = ProverClient::new();
let (pk, vk) = client.setup_elf(&amp;elf_bytes)?;

let mut stdin = StdinBuilder::new();
stdin.write_bytes(b"witness");

// 快速空跑执行（不出密码学证明，返回周期数与公开摘要）
let summary = client.execute(&amp;pk, &amp;stdin)?;

// 生成 120-bit ZK 单段证明（若需分段延续可链式调用 .segment_log_cycles(16)）
let bundle = client.prove(&amp;pk, &amp;stdin).zk().run()?;
client.verify(&amp;vk, &amp;bundle)?;

// 派生可对接 MagnetarVerifier.sol 的 253-bit BN254 公开输入标量
let evm_stmt = EvmPublicStatement::from_vk_and_bundle(&amp;vk, &amp;bundle);
let bn254_scalar = evm_stmt.to_bn254_public_input();</pre>
          `,
        },
      },
      {
        id: "cli-reference",
        title: { en: "CLI Reference (cargo-magnetar)", zh: "CLI 工具手册 (cargo-magnetar)" },
        source: "docs/cli-reference.md",
        html: {
          en: `
            <h1>CLI Reference (<code>cargo-magnetar</code>)</h1>
            <p>Invoke directly (<code>cargo-magnetar &lt;cmd&gt;</code>) or as a Cargo subcommand (<code>cargo magnetar &lt;cmd&gt;</code>):</p>
            <ul>
              <li><code>new &lt;DIR&gt; [--name &lt;PKG&gt;]</code> — Scaffold complete <code>guest/</code> + <code>host/</code> workspace.</li>
              <li><code>build [--manifest-path &lt;PATH&gt;] [--offline]</code> — Build pure uncompressed RV64IM ELF via <code>-Z build-std=core,alloc</code> with host <code>RUSTFLAGS</code> isolated.</li>
              <li><code>prove --elf &lt;PATH&gt; [--stdin-hex|--stdin-file] [--zk] [--segment-log N] [--ram-bits N] [--out proof.bin] [--vk-out vk.bin]</code></li>
              <li><code>verify --proof &lt;PATH&gt; --vk &lt;PATH&gt;</code></li>
              <li><code>profile --elf &lt;PATH&gt; [--ram-bits N] [--max-cycles N]</code> — Opcode/RAM/<code>.symtab</code> hotspot profiler.</li>
            </ul>
            <h2>Docker Reproducible Image</h2>
            <pre>docker build -t magnetarvm:latest .
docker run --rm -v "$PWD":/work -w /work magnetarvm:latest help</pre>
          `,
          zh: `
            <h1>CLI 工具手册（<code>cargo-magnetar</code>）</h1>
            <p>支持直接运行（<code>cargo-magnetar &lt;cmd&gt;</code>）或作为 Cargo 子命令运行（<code>cargo magnetar &lt;cmd&gt;</code>）：</p>
            <ul>
              <li><code>new &lt;DIR&gt; [--name &lt;PKG&gt;]</code> — 一键生成包含 <code>riscv64im-unknown-none-elf.json</code> 与 <code>memory.x</code> 的完整 <code>guest/</code> + <code>host/</code> 工程。</li>
              <li><code>build [--manifest-path &lt;PATH&gt;] [--offline]</code> — 自动隔离宿主机 <code>RUSTFLAGS</code> 并调用 <code>-Z build-std=core,alloc</code> 构建纯 RV64IM ELF。</li>
              <li><code>prove --elf &lt;PATH&gt; [--stdin-hex|--stdin-file] [--zk] [--segment-log N] [--ram-bits N] [--out proof.bin] [--vk-out vk.bin]</code> — 执行并导出证明与验证密钥。</li>
              <li><code>verify --proof &lt;PATH&gt; --vk &lt;PATH&gt;</code> — 离线校验 <code>ProofBundle</code> 与 <code>VerifyingKey</code>。</li>
              <li><code>profile --elf &lt;PATH&gt; [--ram-bits N] [--max-cycles N]</code> — 输出指令分类、内存占用与 <code>.symtab</code> 热点函数报告。</li>
            </ul>
            <h2>Docker 可复现容器镜像</h2>
            <pre>docker build -t magnetarvm:latest .
docker run --rm -v "$PWD":/work -w /work magnetarvm:latest help</pre>
          `,
        },
      },
      {
        id: "syscall-abi",
        title: { en: "Syscall & ABI Specification", zh: "Syscall 与 ABI 规范" },
        source: "docs/syscall-abi.md",
        html: {
          en: `
            <h1>Syscall &amp; ABI Specification</h1>
            <p>Syscall numbers are passed in <code>a7</code> (<code>x17</code>), arguments in <code>a0..a3</code>, and results in <code>a0</code> (and <code>a1</code> for 128-bit returns). All DMA pointers must be <strong>8-byte aligned</strong> inside configured sparse RAM.</p>
            <div class="table-wrap"><table class="mono-table">
              <thead><tr><th>Syscall</th><th>a7</th><th>Arguments</th><th>Effect / Return</th></tr></thead>
              <tbody>
                <tr><td>SYS_EXIT</td><td>93</td><td>a0: exit_code</td><td>Halts cleanly at code=0; non-zero traps</td></tr>
                <tr><td>SYS_HINT</td><td>1000</td><td>—</td><td>Pops next u64 word from HintTape into a0</td></tr>
                <tr><td>SYS_HINT_LEN</td><td>1002</td><td>—</td><td>Unread u64 words remaining in a0</td></tr>
                <tr><td>SYS_COMMIT</td><td>1003</td><td>a0: *const [u8; 32]</td><td>Reads 4x u64 words into public outputs x36..x39</td></tr>
                <tr><td>SYS_SHA256_COMPRESS</td><td>0x0101</td><td>a0: *mut [u32;8], a1: *const [u32;16]</td><td>GKR SHA-256 compression round</td></tr>
                <tr><td>SYS_KECCAK_PERMUTE</td><td>0x0102</td><td>a0: *mut [u64;25]</td><td>GKR Keccak-f[1600] permutation</td></tr>
                <tr><td>SYS_GF128_MUL</td><td>0x0103</td><td>a0..a3: (a_lo,a_hi,b_lo,b_hi)</td><td>Returns (a * b) in GF(2^128) in (a0,a1)</td></tr>
                <tr><td>SYS_GF128_DOT16</td><td>0x0104</td><td>a0: *const [u128;16], a1: *const [u128;16]</td><td>Returns 16-lane GF(2^128) dot product in (a0,a1)</td></tr>
              </tbody>
            </table></div>
          `,
          zh: `
            <h1>Syscall 系统调用与 ABI 规范</h1>
            <p>系统调用号通过 <code>a7</code>（<code>x17</code>）传入，参数通过 <code>a0..a3</code> 传递，返回值位于 <code>a0</code>（128 位返回使用 <code>a0, a1</code>）。所有 DMA 指针必须在已配置的稀疏 RAM 范围内且保持 <strong>8 字节对齐</strong>。</p>
            <div class="table-wrap"><table class="mono-table">
              <thead><tr><th>系统调用</th><th>a7</th><th>参数寄存器</th><th>语义 / 返回值</th></tr></thead>
              <tbody>
                <tr><td>SYS_EXIT</td><td>93</td><td>a0: exit_code</td><td>exit_code=0 正常停机；非零或 ebreak 触发陷阱拒绝出证明</td></tr>
                <tr><td>SYS_HINT</td><td>1000</td><td>—</td><td>从 Host HintTape 弹出下一个私有 u64 字至 a0</td></tr>
                <tr><td>SYS_HINT_LEN</td><td>1002</td><td>—</td><td>返回 HintTape 中尚未读取的剩余 u64 字数至 a0</td></tr>
                <tr><td>SYS_COMMIT</td><td>1003</td><td>a0: *const [u8; 32]</td><td>读取 4 个 u64 字写入公开输出虚拟寄存器 x36..x39</td></tr>
                <tr><td>SYS_SHA256_COMPRESS</td><td>0x0101</td><td>a0: *mut [u32;8], a1: *const [u32;16]</td><td>调用 GKR SHA-256 协处理器原地完成一轮压缩</td></tr>
                <tr><td>SYS_KECCAK_PERMUTE</td><td>0x0102</td><td>a0: *mut [u64;25]</td><td>调用 GKR Keccak-f[1600] 协处理器原地完成置换</td></tr>
                <tr><td>SYS_GF128_MUL</td><td>0x0103</td><td>a0..a3: (a_lo,a_hi,b_lo,b_hi)</td><td>计算 GF(2^128) 乘法并由 (a0, a1) 返回 128-bit 结果</td></tr>
                <tr><td>SYS_GF128_DOT16</td><td>0x0104</td><td>a0: *const [u128;16], a1: *const [u128;16]</td><td>计算 16 路 GF(2^128) 内积并由 (a0, a1) 返回结果</td></tr>
              </tbody>
            </table></div>
          `,
        },
      },
    ],
  },
  {
    id: "protocol",
    title: { en: "Protocol & Benchmarks", zh: "底层协议与评测" },
    pages: [
      {
        id: "architecture",
        title: { en: "System Architecture", zh: "系统架构总览" },
        source: "docs/architecture.md",
        html: {
          en: `
            <h1>MagnetarVM System Architecture</h1>
            <p>Implements Magnetar (ePrint 2026/2423) over <code>GF(2^128)</code> with SHA-256 commitments, Harvard <code>RV64IM</code> execution (56 B/cycle SoA), 64 virtual registers (<code>x0..x63</code>), and sparse 4 KiB-paged RAM up to <strong>2 GiB</strong>.</p>
            <ul>
              <li><strong>CPU &amp; Memory Checking</strong>: Construction 2 Virtual Spartan + Twist &amp; Shout (<code>SparseInitialRam</code>, Frobenius one-hot collision check, Bit-level Shift/Store routers).</li>
              <li><strong>Polynomial Commitment</strong>: MosaicPCS (23–25 heterogeneous components, <code>&lt;= 1,024</code> committed bits/cycle) over Ligerito Reed–Solomon PCS (<code>inv_rate = 4</code>, <code>Q = 182</code>).</li>
              <li><strong>Precompiles &amp; ZK</strong>: Char-2 GKR bus + 120-bit Libra ZK masking + fixed-window <code>TAG_MEM_CONT</code> continuations + self-referential tree recursion / IVC.</li>
            </ul>
          `,
          zh: `
            <h1>MagnetarVM 系统架构总览</h1>
            <p>基于 Magnetar 论文（ePrint 2026/2423）在 <code>GF(2^128)</code> 与 SHA-256 上构建，采用哈佛架构 <code>RV64IM</code>（每周期 56 字节 SoA 轨迹）、64 个虚拟寄存器（<code>x0..x63</code>）及最高支持 <strong>2 GiB</strong> 的 4 KiB 分页稀疏内存。</p>
            <ul>
              <li><strong>CPU 约束与内存检查</strong>：Construction 2 Virtual Spartan 双 CPU R1CS + Twist &amp; Shout 离线内存检查 + Frobenius One-Hot 碰撞检测 + 位级移位/访存路由器。</li>
              <li><strong>多项式承诺栈</strong>：MosaicPCS（23–25 个异构组件，严格控制在 <code>&lt;= 1,024</code> committed bits/cycle）配合 Ligerito RS PCS（<code>inv_rate = 4</code>，<code>Q = 182</code>）。</li>
              <li><strong>预编译与零知识扩展</strong>：Char-2 GKR 协处理器总线 + 120-bit Libra ZK 掩码层 + <code>O(1)</code>-bit 跨段 <code>TAG_MEM_CONT</code> 延续 + 自指树状递归/IVC。</li>
            </ul>
          `,
        },
      },
      {
        id: "cryptography",
        title: { en: "Cryptography Deep-Dive", zh: "密码学底层深潜" },
        source: "docs/cryptography.md",
        html: {
          en: `
            <h1>Cryptography Deep-Dive</h1>
            <h2>GF(2^128) &amp; Hardware Kernels</h2>
            <p>Primary field <code>F_2[X]/(X^128 + X^7 + X^2 + X + 1)</code> (GHASH modulus <code>0x87</code>). Accelerated with register-resident NEON <code>vmull_p64</code> (ARM64) and <code>PCLMULQDQ</code> <code>mul_x86</code>/<code>mul_u64_x86</code>/<code>dot_x86</code> (x86_64).</p>
            <h2>MosaicPCS &amp; Ligerito PCS</h2>
            <p>Additive NTT over GF(2^128) paired with hardware SHA-256 Merkle trees (ARMv8 <code>vsha256*</code> ~8.5 GB/s, x86_64 SHA-NI) and pruned sibling multi-proofs targeting <strong>120-bit UDR security</strong>.</p>
            <h2>120-bit Zero-Knowledge Layer (<code>ZkMode::Standard</code>)</h2>
            <p>Combines SHA-256 CTR DRBG (<code>ZkRng</code>), 256-row blinded ZK-Ligerito folding, Libra masked sumchecks &amp; Beaver products (<code>zk_sumcheck.rs</code>), and restricted <code>CommittedZkProof</code> revealing only <code>x36..x39</code> — adding only <strong>+5.8%–11.9%</strong> proving overhead at <code>2^16</code> cycles.</p>
          `,
          zh: `
            <h1>密码学底层原语深潜</h1>
            <h2>GF(2^128) 二进制域与硬件指令内核</h2>
            <p>主扩域采用 <code>F_2[X]/(X^128 + X^7 + X^2 + X + 1)</code>（GHASH 模数 <code>0x87</code>），在 ARM64 使用全程寄存器驻留 NEON <code>vmull_p64</code>（零跨寄存器域搬运），在 x86_64 使用 <code>PCLMULQDQ</code> <code>mul_x86</code> / <code>mul_u64_x86</code> / <code>dot_x86</code> 内核。</p>
            <h2>MosaicPCS 与 Ligerito 承诺方案</h2>
            <p>结合 GF(2^128) 缓存分块加法 NTT 与硬件 SHA-256 Merkle 树（ARMv8 <code>vsha256*</code> ~8.5 GB/s 及 x86_64 SHA-NI），通过去重剪枝多叶路径（<code>PrunedMerkleProof</code>）在唯一译码半径（UDR）下达到 <strong>120-bit 安全级别</strong>。</p>
            <h2>120-bit 零知识层（<code>ZkMode::Standard</code>）</h2>
            <p>组合 SHA-256 CTR DRBG（<code>ZkRng</code>）、256 行盲化 ZK-Ligerito 折叠、Libra 线性时间掩码 Sumcheck 与 Beaver 乘积证明（<code>zk_sumcheck.rs</code>），并将 <code>CommittedZkProof</code> 的 <code>RegEndLink</code> 严格限制于 <code>x36..x39</code> 公开摘要 — 在 <code>2^16</code> 周期仅带来 <strong>+5.8%–11.9%</strong> 证明耗时开销。</p>
          `,
        },
      },
      {
        id: "continuations",
        title: { en: "Continuations, Recursion & IVC", zh: "分段延续与自指递归 IVC" },
        source: "docs/continuations-and-recursion.md",
        html: {
          en: `
            <h1>Continuations, Self-Referential Recursion &amp; IVC</h1>
            <h2>O(1)-Bit Cross-Segment Continuations</h2>
            <p>Segments execute fixed <code>2^window_log_cycles</code> windows proved in parallel via <code>rayon</code>. Cross-segment RAM consistency is enforced in <code>O(1)</code> extra bits/cycle via 2-pass <code>TAG_MEM_CONT</code> (<code>mem_cont.rs</code>), with <code>SaltedBoundaryCommitment</code> hiding intermediate registers in ZK mode.</p>
            <h2>Self-Referential Tree Recursion &amp; IVC</h2>
            <p><code>crates/magnetar-recursion-guest</code> compiles Magnetar's verifier into a <strong>130,640 B</strong> pure-RV64I ELF accelerated by <code>SYS_SHA256_COMPRESS</code>, <code>SYS_GF128_MUL</code>, and <code>SYS_GF128_DOT16</code> (<strong>7.63x</strong> proving speedup):</p>
            <ul>
              <li><code>wrap_leaf_zk</code> (depth 1, 120-bit ZK): 4,347,344 cyc, <strong>20.63 s prove</strong>, <strong>30.70 ms verify</strong>, 1,297.5 KiB proof.</li>
              <li><code>step_ivc</code> (depth 2, self-referential): 31,725,250 cyc, 153.76 s prove, 29.96 ms verify, 953.7 KiB proof.</li>
            </ul>
          `,
          zh: `
            <h1>分段延续与自指递归 IVC</h1>
            <h2>O(1)-bit 跨段并行延续（Continuations）</h2>
            <p>长程序按固定窗口 <code>2^window_log_cycles</code> 切片，经由 <code>rayon</code> 多核并行出证明；通过两趟 <code>TAG_MEM_CONT</code> 离线内存集合相等性检验（<code>mem_cont.rs</code>）在 <strong>0 额外每周期比特</strong>下完成跨段 RAM 绑定，ZK 模式下用 <code>SaltedBoundaryCommitment</code> 隐藏段间明文寄存器。</p>
            <h2>自指树状递归与增量可验证计算（IVC）</h2>
            <p><code>crates/magnetar-recursion-guest</code> 将 Magnetar 验证器自身编译为 <strong>130,640 B</strong> 纯 RV64I ELF，并借助 <code>SYS_SHA256_COMPRESS</code>、<code>SYS_GF128_MUL</code> 与 <code>SYS_GF128_DOT16</code>（<strong>7.63x</strong> 加速）：</p>
            <ul>
              <li><code>wrap_leaf_zk</code>（深度 1，120-bit ZK）：4,347,344 周期，<strong>20.63 s 证明</strong>，<strong>30.70 ms 验证</strong>，证明体积 1,297.5 KiB。</li>
              <li><code>step_ivc</code>（深度 2，自指累加器）：31,725,250 周期，153.76 s 证明，29.96 ms 验证，证明体积 953.7 KiB。</li>
            </ul>
          `,
        },
      },
      {
        id: "benchmarks",
        title: { en: "Benchmarks & Reproducibility", zh: "基准测试与复现方法" },
        source: "docs/benchmarks.md",
        html: {
          en: `
            <h1>Benchmarks &amp; Comparison Methodology</h1>
            <p>All published numbers come from isolated subprocesses wrapped with <code>/usr/bin/time -l</code> on Apple M3 Pro (12-core, 150 GB/s DRAM, CPU-only).</p>
            <pre># Non-ZK vs 120-bit ZK across all 5 workloads (2^16)
RAYON_NUM_THREADS=6 RUSTFLAGS="-C target-cpu=native" \
  cargo run --release -p magnetar-fast --example bench_magnetar --offline -- 16 all compare

# Stage A (vs Stwo v2.3.0) &amp; Stage B (vs SP1 v5.2.4 + RISC Zero v3.2.0)
bash benchmarks/stark_comparison/run_stage_a.sh
bash benchmarks/stark_comparison/run_stage_b.sh
python3 benchmarks/stark_comparison/render_report.py</pre>
          `,
          zh: `
            <h1>基准测试与跨系统复现方法</h1>
            <p>所有公布数据均在 Apple M3 Pro（12 核，150 GB/s 内存，纯 CPU 模式）上以独立子进程配合 <code>/usr/bin/time -l</code> 精确测得物理峰值驻留内存（Peak RSS）与端到端耗时。</p>
            <pre># 对比 Non-ZK 与 120-bit ZK 在 2^16 周期下全部 5 个负载的表现
RAYON_NUM_THREADS=6 RUSTFLAGS="-C target-cpu=native" \
  cargo run --release -p magnetar-fast --example bench_magnetar --offline -- 16 all compare

# 运行 Stage A（对比 Stwo v2.3.0）与 Stage B（对比 SP1 v5.2.4 &amp; RISC Zero v3.2.0）
bash benchmarks/stark_comparison/run_stage_a.sh
bash benchmarks/stark_comparison/run_stage_b.sh
python3 benchmarks/stark_comparison/render_report.py</pre>
          `,
        },
      },
    ],
  },
  {
    id: "settlement",
    title: { en: "Settlement & Security", zh: "验证结算与安全规范" },
    pages: [
      {
        id: "settlement-and-wasm",
        title: { en: "Browser WASM & EVM Settlement", zh: "浏览器 WASM 与 EVM 结算" },
        source: "docs/settlement-and-wasm.md",
        html: {
          en: `
            <h1>Browser WASM &amp; On-Chain EVM Settlement</h1>
            <h2>Browser WASM Verifier (275 KiB, Zero Dependencies)</h2>
            <p><code>crates/magnetar-verifier-wasm</code> exposes <code>wasm_alloc</code>, <code>wasm_free</code>, and <code>wasm_verify_zk</code> (returning <code>0</code> on valid proof + 32-byte <code>SYS_COMMIT</code> digest, or <code>1..=4</code> on error/tamper).</p>
            <h2>EVM BN254 Groth16 Settlement Contract</h2>
            <p><code>contracts/src/MagnetarVerifier.sol</code> verifies outer BN254 Groth16 proofs via EIP-196/197 precompiles (<code>0x06/0x07/0x08</code>), deriving the exact 253-bit scalar matching <code>magnetar_sdk::evm::EvmPublicStatement::to_bn254_public_input()</code>:</p>
            <pre>publicInput = uint256(sha256("magnetar-evm-v1" || romDigest || initialRamDigest || publicOutputsDigest)) &amp; ((1 &lt;&lt; 253) - 1)</pre>
          `,
          zh: `
            <h1>浏览器 WASM 与 EVM 链上结算</h1>
            <h2>浏览器 WASM 验证器（275 KiB 零依赖）</h2>
            <p><code>crates/magnetar-verifier-wasm</code> 导出极简线性内存 C-ABI：<code>wasm_alloc</code>、<code>wasm_free</code> 与 <code>wasm_verify_zk</code>（合法时返回 <code>0</code> 并输出 32 字节 <code>SYS_COMMIT</code> 摘要，格式错误或篡改返回 <code>1..=4</code>）。</p>
            <h2>EVM BN254 Groth16 结算合约</h2>
            <p><code>contracts/src/MagnetarVerifier.sol</code> 通过 EIP-196/197 预编译（<code>0x06/0x07/0x08</code>）验证外层 BN254 Groth16 证明，并与 <code>magnetar_sdk::evm::EvmPublicStatement::to_bn254_public_input()</code> 逐字节一致地派生 253-bit 公开输入标量：</p>
            <pre>publicInput = uint256(sha256("magnetar-evm-v1" || romDigest || initialRamDigest || publicOutputsDigest)) &amp; ((1 &lt;&lt; 253) - 1)</pre>
          `,
        },
      },
      {
        id: "security-and-audit",
        title: { en: "Security Model & Audit Scope", zh: "安全模型与审计范围" },
        source: "docs/security-and-audit.md",
        html: {
          en: `
            <h1>Cryptographic Security &amp; Audit Scope</h1>
            <h2>F-1..F-5 Hardening Matrix</h2>
            <ul>
              <li><strong>F-1</strong>: Unaligned/OOB memory traps + strict shift-router soundness.</li>
              <li><strong>F-2</strong>: ELF64 loader statically rejects <code>PT_TLS</code>, <code>ET_DYN</code> relocations, writable code, and RVC compressed instructions.</li>
              <li><strong>F-3</strong>: <code>CommittedZkProof</code> binds only <code>x36..x39</code>; <code>SegmentedZkProof</code> hides boundary registers behind salted SHA-256 commitments.</li>
              <li><strong>F-4</strong>: 2-pass <code>TAG_MEM_CONT</code> rejects any forged or omitted touched RAM word across segments.</li>
              <li><strong>F-5</strong>: Differential parity tests lock bit-exact behavior across host, recursion guest, and browser WASM verifier.</li>
            </ul>
            <p>See <code>SECURITY.md</code> for responsible disclosure and <code>docs/security-and-audit.md</code> for full file-level audit scope.</p>
          `,
          zh: `
            <h1>密码学安全模型与第三方审计范围</h1>
            <h2>F-1..F-5 边界安全加固矩阵</h2>
            <ul>
              <li><strong>F-1</strong>：非对齐/越界访存触发硬件陷阱，强制约束移位路由器完备性。</li>
              <li><strong>F-2</strong>：ELF64 加载器静态拒绝 <code>PT_TLS</code>、动态重定位（<code>ET_DYN</code>）、可写代码段与 RVC 压缩指令。</li>
              <li><strong>F-3</strong>：<code>CommittedZkProof</code> 仅暴露 <code>x36..x39</code>；<code>SegmentedZkProof</code> 使用加盐 SHA-256 承诺隐藏段间明文寄存器。</li>
              <li><strong>F-4</strong>：两趟 <code>TAG_MEM_CONT</code> 跨段离线内存检验拒绝任何伪造或漏报的被访问字地址。</li>
              <li><strong>F-5</strong>：差分一致性测试套件（<code>full_verify_parity</code> / <code>recursive_vm</code> / <code>zk_e2e</code>）锁死 Host、递归 Guest 与 WASM 验证器比特级一致。</li>
            </ul>
            <p>漏洞披露请参见根目录 <code>SECURITY.md</code>，完整源码审计文件清单请参见 <code>docs/security-and-audit.md</code>。</p>
          `,
        },
      },
    ],
  },
];
