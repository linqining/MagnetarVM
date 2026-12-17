# Security Policy

## Cryptographic Assumptions & Security Parameters

MagnetarVM implements the Magnetar zkVM protocol (`papers/magnetar-2026-2423.pdf`) targeting **120-bit provable post-quantum soundness** in the Random Oracle Model using only standard SHA-256 and Reed–Solomon unique-decoding-radius (UDR) proximity gaps over `GF(2^128)`:

- **Polynomial Commitment Scheme (Ligerito / MosaicPCS)**:
  - Inverse rate `inv_rate = 4` (rate $\rho = 1/4$), `Q = 182` independent Merkle-verified queries per folding level (enforced as `LIGERITO_QUERIES_120BIT = 182` by both host and guest verifiers).
  - Domain-separated SHA-256 leaf and internal Merkle hashing (`0x00` leaf prefix, `0x01` node prefix).
  - Canonical configuration binding (`cfg.absorb_into(transcript)`) preventing prover-chosen parameter weakening.
- **Zero-Knowledge Layer (`ZkMode::Standard`)**:
  - 256 blinding rows per Level-0 Ligerito column (`LIGERITO_ZK_BLIND_ROWS = 256`), masked final folding (`yr_masked`), and `ZkSmallVectorPcs` with `Q = 182` queries.
  - Libra-style characteristic-2 masked sum-checks (`Char2MaskPoly`) and Beaver-style `BlindedProductProof` over a shared pre-committed auxiliary blinding vector (`cm_zk_aux`).
  - Salted boundary commitments (`SaltedBoundaryCommitment`) for multi-segment continuations and restricted-subcube `CommittedZkProof` binding only the 4 `SYS_COMMIT` public output registers (`x36..x39`).
- **Soundness Hardening (`F-1..F-5`)**:
  - Strict instruction decoding, memory alignment enforcement, trap-state isolation (`trap_mpc != halt_mpc`), `unimp` (`0xc000_1073`) lowered to unprovable `Op::Ebreak`, and statement-only verification (verifier never reads execution witnesses).

## Audit Status

> **Important:** MagnetarVM has **not yet undergone a formal third-party cryptographic security audit**. While the workspace includes extensive soundness, HVZK indistinguishability, host/guest parity, and adversarial tamper test suites, treat this software as experimental before deploying in high-value production systems.

## Reporting a Vulnerability

If you discover a soundness bug, zero-knowledge leakage, guest-sandbox escape, or verifier discrepancy:

1. **Do not** open a public GitHub issue with exploit details.
2. Report privately via GitHub Security Advisories (Repository -> **Security** -> **Advisories** -> **Report a vulnerability**) or contact the maintainers directly.
3. Include a minimal reproduction test case (preferably as a `#[test]` under `crates/magnetar-fast` or `crates/magnetar-verifier-guest`), the affected commit SHA, and the impact class (soundness / completeness / ZK leakage / DoS).

We aim to acknowledge reports within 48 hours and coordinate a fix and disclosure timeline with the reporter.
