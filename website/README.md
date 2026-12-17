# MagnetarVM Website (`website/`)

Self-contained static web application (zero npm build steps required) featuring:
- **Commercial Value & Interactive TCO Estimator**: Client-side ~100 MiB proving economics, GDPR/PII data-sovereignty narrative, and honest competitive trade-offs.
- **Interactive 5-Stage Architecture Pipeline**: Clickable SVG diagram detailing `magnetar-guest`, RV64IM/Twist&Shout/GKR, `MosaicPCS`/`Ligerito`, 120-bit ZK/IVC, and WASM/EVM dual settlement.
- **Interactive Stage A & Stage B Benchmark Explorer**: Real Apple M3 Pro CSV measurements (`stage_a.csv`, `stage_b.csv`) vs Stwo, SP1 v5.2.4, and RISC Zero v3.2.0.
- **Live Browser WASM Verifier**: Loads `assets/magnetar_verifier.wasm` (275 KiB) to verify a real 524.4 KiB `rollup-batch` 120-bit ZK proof in-browser with 1-bit tamper rejection.
- **Product & Engineering Roadmap + Searchable Docs Reader (`docs.html`)** with instant **EN / 中文** bilingual toggle.

## Local Preview

```bash
python3 -m http.server 8765 --directory website
# Open http://localhost:8765/index.html or http://localhost:8765/docs.html
```

## GitHub Pages Deployment

The repository includes [`.github/workflows/pages.yml`](../.github/workflows/pages.yml) and `website/.nojekyll`. Every asset and link in `website/` uses relative paths so it works seamlessly at both project subpaths (`https://<org>.github.io/MagnetarVM/`) and custom domains:

1. Push the repository to GitHub on `main`.
2. In GitHub **Settings → Pages → Build and deployment**, set **Source** to **GitHub Actions**.
3. The `Deploy Website to GitHub Pages` workflow automatically verifies links and publishes `website/`.
