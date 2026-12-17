// Real benchmark measurements from benchmarks/stark_comparison/results/stage_a.csv & stage_b.csv
// Platform: Apple M3 Pro (12-core ARMv8, 150 GB/s), 12 threads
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

const METRICS = {
  prove_ms: { label: "Prove Time (ms, lower is better)", unit: "ms" },
  rss_mib: { label: "Peak RSS Memory (MiB, lower is better)", unit: "MiB" },
  verify_ms: { label: "Verify Time (ms, lower is better)", unit: "ms" },
  proof_kib: { label: "Proof Size (KiB, lower is better)", unit: "KiB" },
};

let currentSuite = "stage_b";
let currentWorkload = "erc20-mixed-block (65K cyc)";
let currentMetric = "prove_ms";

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
  const baseVal = rows[0][currentMetric];

  const chartEl = document.getElementById("bench-chart");
  chartEl.innerHTML = rows
    .map((r) => {
      const val = r[currentMetric];
      const pct = Math.max(2, (val / maxVal) * 100);
      const ratio = val > baseVal ? ` (${(val / baseVal).toFixed(1)}x)` : "";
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
  outEl.innerHTML = `<span class="status-wait">Loading 275 KiB magnetar_verifier.wasm & 120-bit ZK proof fixture...</span>`;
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
        <div>Flipping byte #${Math.floor(proof.length / 2)} broke Ligerito/MosaicPCS & sumcheck verification as expected.</div>
      `;
    }
  } catch (err) {
    outEl.innerHTML = `
      <div class="status-err">Could not fetch WASM/fixture assets (${err.message}).</div>
      <div>Serve this folder over HTTP: <code>python3 -m http.server 8000 --directory website</code></div>
    `;
  }
}

// Code Tabs
const CODE_TABS = {
  guest: `#![no_std]
#![no_main]
extern crate alloc;

use magnetar_guest::{entrypoint, io, precompile};

entrypoint!(main);

fn main() {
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

let proof = client.prove(&pk, &stdin).zk().run()?; // 120-bit ZK
client.verify(&vk, &proof)?;`,
  cli: `# 1. Scaffold a new host + guest project
cargo run --release -p cargo-magnetar -- new my-zk-app

# 2. Compile pure uncompressed RV64IM guest ELF
cargo run --release -p cargo-magnetar -- build --manifest-path my-zk-app/guest/Cargo.toml

# 3. Prove in 120-bit ZK & verify offline
cargo run --release -p cargo-magnetar -- prove --elf guest.elf --stdin-hex 616263 --zk --out proof.bin --vk-out vk.bin
cargo run --release -p cargo-magnetar -- verify --proof proof.bin --vk vk.bin`,
};

document.addEventListener("DOMContentLoaded", () => {
  // Suite tabs
  document.querySelectorAll("[data-suite]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-suite]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      currentSuite = btn.dataset.suite;
      populateWorkloads();
      renderBenchmarks();
    });
  });

  // Workload dropdown
  document.getElementById("workload-select").addEventListener("change", (e) => {
    currentWorkload = e.target.value;
    renderBenchmarks();
  });

  // Metric tabs
  document.querySelectorAll("[data-metric]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-metric]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      currentMetric = btn.dataset.metric;
      renderBenchmarks();
    });
  });

  // Code tabs
  const codeEl = document.getElementById("quickstart-code");
  codeEl.textContent = CODE_TABS.guest;
  document.querySelectorAll("[data-code]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-code]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      codeEl.textContent = CODE_TABS[btn.dataset.code];
    });
  });

  // WASM buttons
  document.getElementById("btn-verify-ok").addEventListener("click", () => runWasmVerify(false));
  document.getElementById("btn-verify-tamper").addEventListener("click", () => runWasmVerify(true));

  populateWorkloads();
  renderBenchmarks();
});
