# `formal/` — Pure Lean 4 Formal Verification Suite (`MagnetarFormal`)

This directory contains a self-contained **Lean 4 (`v4.32.2`)** formal verification package (`MagnetarFormal`, **8 layers, ~10,000 lines**) for `MagnetarVM`'s production prover (`crates/magnetar-fast`), `#![no_std]` bare-metal RISC-V recursion verifier (`crates/magnetar-verifier-guest`), post-quantum binary-field EVM settlement verifier (`contracts/src/MagnetarVerifier.sol`), and bare-metal `revm` / stateless Ethereum L1 runtime (`crates/magnetar-guest` & `benchmarks/revm_block`).

## Trust & Hygiene Guarantees

- **Zero External Dependencies**: Pure Lean 4 standard library (`leanprover/lean4:v4.32.2`), no Mathlib or third-party packages required.
- **Zero `sorry` / Zero Custom `axiom`s / Zero `native_decide`**: Enforced at compile time by [`AxiomCheck.lean`](./MagnetarFormal/AxiomCheck.lean) (`#print axioms` on every flagship theorem confirms dependence exclusively on Lean's standard kernel axioms `propext`, `Classical.choice`, and `Quot.sound`, with zero `sorryAx` and zero `Lean.ofReduceBool`).
- **Rust ↔ Lean Differential Parity**: [`Main.lean`](./Main.lean) compiles to `./.lake/build/bin/magnetar_check`, whose exact outputs (`GF(2^128)` Karatsuba/Fixed NEON multiplication, squaring, Itoh–Tsujii inversion, Frobenius `BinaryShout` challenges, additive NTT subspace twiddles, `ZkSmallVectorPcs` matrix dimensions, and RV64M signed division overflow/div-by-zero edge cases) are cross-checked bit-for-bit by [`crates/magnetar-fast/tests/lean_formal_parity.rs`](../crates/magnetar-fast/tests/lean_formal_parity.rs).

---

## Quick Start

```bash
cd formal
lake build MagnetarFormal magnetar_check
./.lake/build/bin/magnetar_check

# Run the Rust <-> Lean 4 differential parity & security regression suite:
cd ..
cargo test --release -p magnetar-fast --test lean_formal_parity
```

---

## Coverage Matrix: Completeness, Knowledge Soundness, and Perfect HVZK

Unlike high-level paper idealizations, `MagnetarFormal` directly models the concrete bit-level optimizations, compact polynomial encodings, and zero-knowledge blinding relations implemented in Rust across all three cryptographic properties:

### 1. Completeness (Honest Prover Acceptance & Exact Algebraic Equivalence)

| Protocol / Optimization | Theorem(s) | File | What Is Proven |
| :--- | :--- | :--- | :--- |
| **Hardware SIMD `GF(2^128)` Kernels & 256-Bit Deferred `clmul`** | `mulKaratsubaNeon_eq_gfMul`, `mulFixedNeon_eq_gfMul`, `squareFast_eq_gfSquare`, `deferredClmulSum_eq_gfMulSum`, `gfMul_gfInv` | [`Field.lean`](./MagnetarFormal/Field.lean), [`FieldIrred.lean`](./MagnetarFormal/FieldIrred.lean) | ARM64 NEON / x86 `PCLMULQDQ` 2-`pmull` reduction, 10-instruction `FixedGf128`, byte-table squaring, unreduced 256-bit XOR accumulation (`dual_r1cs_gruen_range`), and 12-mul Itoh–Tsujii inversion match mathematical $\mathbb{F}_2[X]/(X^{128}+X^7+X^2+X+1)$ arithmetic bit-for-bit. |
| **128-Bit Subcube Packing & Additive NTT** | `unpack_packBits128`, `pack_unpackBits128`, `nttButterfly_left_inv` | [`Ntt.lean`](./MagnetarFormal/Ntt.lean) | Exact invertibility of `MosaicPCS` 128-bit word packing and in-place additive Reed–Solomon NTT butterflies. |
| **Diamond–Posen Ring Switching & Composite `ByteBitLut`** | `ringSwitch_hypercube_sum_identity`, `rsCompositeLaneLut_sound` | [`RingSwitch.lean`](./MagnetarFormal/RingSwitch.lean) | Honest partial bit-plane evaluations `rs_partials[0..128]` recompose to $v_G$, and quarter-size $\mathbb{F}_2$-linear composite `ByteBitLut` (`rs_lane_basis_weights`) matches two-lane Ring-Switching folding bit-for-bit. |
| **Compact `RoundPoly` & `Char2MaskPoly`** | `roundPoly_eval0_xor_eval1_eq_claim`, `char2MaskPoly_total_sum` | [`PcsZk.lean`](./MagnetarFormal/PcsZk.lean) | Omitting $c_1$ via $c_1 = \text{claim} \oplus \sum_{k \ge 2} c_k$ satisfies $p(0) \oplus p(1) = \text{claim}$ unconditionally; `Char2MaskPoly::total_sum()` equals the exact $2^n$-point hypercube sum. |
| **Quotient Univariate Skip & Barycentric Lagrange (`s1` $k_1=4$, `s2` $k_2=3$)** | `univariateSkipVanish_eq_domainVanishProd`, `univariateSkipQuotient_zero_on_domain`, `univariateSkipLagrange_eq_quot_div_deriv`, `univariateSkipLagrange_kronecker`, `zkUnivariateSkip_hvzk_and_completeness` | [`PcsZk.lean`](./MagnetarFormal/PcsZk.lean) | $O(k)$ linearized $\mathbb{F}_2$-subspace vanishing & uniform derivative $\Pi_k = Z'_{H_k}(\omega_u)$ in `sumcheck.rs` and `#![no_std]` `magnetar-verifier-guest` equal $\prod_{u < 2^k}(t \oplus \omega_u)$ and yield exact barycentric Lagrange basis weights ($L_u(\omega_v) = \delta_{u,v}$); ZK quotient blinding reconstructs $Z_{H_k}(r_{\text{uni}}) h(r_{\text{uni}})$. |
| **Feature-Gram Deferral & 2-Round Quarter-Size `T/4` Folding** | `featureGram_bilinear_deferral_sound`, `boolPairLut_eq_smallFieldPairLut`, `quarterFold2Round_sound` | [`CpuMemBus.lean`](./MagnetarFormal/CpuMemBus.lean) | Single-pass `VirtualSpartan` `58×52` Feature-Gram matrix `G_2` & `8×8` correlation matrix `M_1`, zero-`pmull` Boolean pair LUTs, and 2-round `u8`-digit quarter-size (`T/4`) deferred materialization (`twist_shout.rs`, `precompile/mod.rs`) match unoptimized trace-wide evaluations bit-for-bit. |
| **ZK Beaver Product & Delta-Link** | `blindedProduct_completeness`, `committedZk_deltaLink_privacy_and_binding` | [`PcsZk.lean`](./MagnetarFormal/PcsZk.lean), [`Continuation.lean`](./MagnetarFormal/Continuation.lean) | Honest witnesses `a * b + c = target` and adjacent continuation register commitments satisfy all `ZkSmallVectorPcs` linear claims for every verifier challenge. |
| **Dual SIMD R1CS, Twist, Shout & Continuations** | `s1Row_iff_gf128_r1cs` (`.mp`), `sha256_csa32_mod_exact`, `binaryShout_cubic_one_hot_iff` (`.mpr`), `binaryTwist_unroll_and_raw`, `memCont_causal_chain_exact` | [`Coprocessor.lean`](./MagnetarFormal/Coprocessor.lean), [`CpuMemBus.lean`](./MagnetarFormal/CpuMemBus.lean), [`Continuation.lean`](./MagnetarFormal/Continuation.lean) | Honest $\mathbb{F}_2$ witness rows, 32-bit carry-save adders, one-hot lookup digits, incremental read/write memory traces, and multi-segment memory histories satisfy all algebraic constraints. |
| **Post-Quantum Binary-Field EVM Verifier & Unified CCS** | `kronecker16_stride5_mul_eq_clmul16`, `mulX127Fast_eq_gfMul`, `gf256Mul_gf256Inv`, `r1cs_iff_ccs`, `air_iff_structured_ccs` | [`EvmVerifier.lean`](./MagnetarFormal/EvmVerifier.lean), [`Ccs.lean`](./MagnetarFormal/Ccs.lean) | Yul stride-5 256-bit integer `mul` carryless 16-bit kernel, `GF(2^256) = GF(2^128)[Y]/(Y^2 + Y + X^{127})` Karatsuba/Galois-norm arithmetic, and unified R1CS/Plonkish/AIR Structured CCS embeddings are exact. |
| **Bare-Metal `revm` 64-Bit `memops`, Stateless L1 RLP/Bloom/MPT & `128 MiB` RV64 Recursion** | `shiftStitch64_byte_exact`, `hinted_ecrecover_iff_canonical_spec` (`.mpr`), `rlpDecodeBytesStream_append_roundtrip`, `rlpDecodeU64Stream_append_roundtrip`, `hpDecode_hpEncode_roundtrip`, `blockBloomUnion_bit_iff`, `mptGet_mptInsert_exact`, `mptGet_mptDelete_exact`, `collapseBranch_preserves_get`, `sparseMpt_hashStub_root_eq_full`, `zkTelescopingGpRing_telescopes_exact`, `keccak_c_const_dyadic_collapse` | [`RevmStateless.lean`](./MagnetarFormal/RevmStateless.lean) | Unaligned 64-bit shift-stitch `fast_memcpy` is byte-exact, stream-hinted `0x01 ECRECOVER` accepts canonical signer, Yellow Paper RLP & Hex-Prefix codecs roundtrip prefix-free, 16-ary `SparseMpt` `insert`/`delete` (`SSTORE → 0` branch collapse & EIP-161 clearing) preserve exact trie semantics, ZK continuation salt-ring products telescope cleanly, and streamed `keccak_c_const` (`75` terms) matches the `38,400`-row R1CS constant sum bit-for-bit. |

> **Scope Note on Witness Generation**: Algebraic protocol completeness (`honest witness => constraints & verifier equations hold`) is machine-checked in Lean 4 above; deterministic Imperative Rust trace execution (`execute_compact_sparse` -> `prove_magnetar[_zk]` -> `verify_magnetar[_zk]`) is verified end-to-end across all RV64IMAC + 11 coprocessor + recursion test suites (`cargo test --workspace`).

---

### 2. Knowledge Soundness (Classical `> 142`-Bit & Strict Grover Post-Quantum `≥ 128`-Bit)

| Layer | Theorem(s) | File | Soundness Guarantee |
| :--- | :--- | :--- | :--- |
| **Layer 1 (`GF(2^128)` Field)** | `polyP_isIrred`, `gfMul_eq_zero_iff` | [`FieldIrred.lean`](./MagnetarFormal/FieldIrred.lean) | $P(X) = X^{128} + X^7 + X^2 + X + 1$ is irreducible over $\mathbb{F}_2$ (`gcd(X^{2^{64}} + X, P) = 1`, $X^{2^{128}} \equiv X \pmod P$); zero-divisor freedom guarantees exact Schwartz–Zippel root bounds. |
| **Layer 2 (Coprocessor & RV64M)** | `s1Row_iff_gf128_r1cs`, `col_const_one_split_sound`, `kronecker8x16_s2_sound`, `m31_canonical_lt_prime`, `muldiv_b_is_zero_unique`, `muldiv_div_by_zero_scratch_independent` | [`Coprocessor.lean`](./MagnetarFormal/Coprocessor.lean) | $\mathbb{F}_2$ bit-constraints lift without false roots into $\mathbb{F}_{2^{128}}$; Mersenne-31 outputs exclude $2^{31}-1$ (`all_ones == 0`); RV64M division by zero & `-2^{63} / -1` overflow cannot be forged via unconstrained quotient/remainder scratch wires. |
| **Layer 3 (Transcript, Merkle, Sum-Check, Univariate Skip & Ligerito)** | `encodeTranscript_injective`, `merklePath_binding`, `evalUnivar_allZero_of_nodup_roots`, `univariateSkipVanish_eq_zero_iff`, `ligerito_classical_142bit_soundness`, `ligerito_grover_pq_128bit_soundness`, `blindedProduct_soundness_at_most_one_challenge` | [`PcsZk.lean`](./MagnetarFormal/PcsZk.lean) | Prefix-free Fiat–Shamir transcript framing prevents collision/boundary-shift attacks; constructive arbitrary-degree Schwartz–Zippel root bound covers every sum-check & Univariate-Skip polynomial (up to degree 30); $(9/16)^{145} \cdot 2^{-22} < 2^{-142}$ classical and $(9/16)^{145} \cdot 2^{-11} < 2^{-131} \le 2^{-128}$ Grover PQ soundness; dishonest Beaver product passes for at most $1 / (2^{128}-1)$ challenges. |
| **Layer 4 (`BinaryShout`, `BinaryTwist`, CPU & GKR Bus)** | `binaryShout_cubic_one_hot_iff`, `x0_zero_invariant_under_valid_rom`, `gkrTreeProd_nonzero_forces_all_leaves_nonzero` | [`CpuMemBus.lean`](./MagnetarFormal/CpuMemBus.lean) | Cubic Frobenius check $b^3 = b$ + row-sum $1$ over $\{0,1\}^W$ forces exact Hamming-weight-1 one-hotness whenever $2 \nmid (W - 1)$ or per-bit Booleanity holds via `MosaicPCS`; `x0` remains `0`; non-zero char-2 GKR bus root forbids zero leaves. |
| **Layer 5 (Segmented Continuations)** | `segmented_fixed_end_to_end_soundness` | [`Continuation.lean`](./MagnetarFormal/Continuation.lean) | Enforcing terminal `final_mpc == halt_mpc` + contiguous `next_after_end` PC/register/memory boundary links guarantees full multi-segment execution soundness. |
| **Layer 6 (`GF(2^256)` PQ EVM BaseFold Verifier)** | `artinSchreier_x127_no_root`, `gf256Mul_eq_zero_iff`, `basefold_profileA_grover_pq_128bit_soundness` | [`EvmVerifier.lean`](./MagnetarFormal/EvmVerifier.lean) | Artin–Schreier irreducibility of $Y^2 + Y + X^{127}$ over $\mathbb{F}_{2^{128}}$ ensures zero-divisor-free $\mathbb{F}_{2^{256}}$ challenges; Profile A BaseFold achieves $> 130.4$-bit Grover post-quantum soundness inside the BCIKS20/Johnson radius with zero BN254 assumptions. |
| **Layer 7 (Unified Structured CCS)** | `ccs_deg_d_schwartz_zippel`, `alpha_batch_at_most_one_root` | [`Ccs.lean`](./MagnetarFormal/Ccs.lean) | Arbitrary-degree Structured CCS & $\alpha$-power constraint batching preserve tight Schwartz–Zippel soundness error bounds. |
| **Layer 8 (`revm` `memops`, Hinted `0x01 ECRECOVER`, Stateless L1 RLP/Bloom/MPT & RV64 Verifier)** | `shiftStitch_word1_in_bounds`, `shiftStitch_unroll4_word4_in_bounds`, `diffU64Le_isolates_first_diff_byte`, `hinted_ecrecover_iff_canonical_spec` (`.mp`), `eip2_lowS_unique_of_malleability_pair`, `ecrecover_recid_unique_affine_coords`, `rlpEncodeBytes_rlpDecodeBytes_canonical`, `rlpEncodeU64_injective`, `hpEncode_injective`, `hpEncode_hpDecode_canonical`, `bloomBitCoord_in_bounds_and_bijective`, `eip161_postState_clears_iff_empty`, `emptyDb_silent_zero_forgery`, `verifiedWitnessDb_sound`, `statelessL1_end_to_end_consensus_soundness`, `u256WireId_pack_unpack_and_fanin_bound` | [`RevmStateless.lean`](./MagnetarFormal/RevmStateless.lean) | Shift-stitch `u64` loads stay in bounds; hinted `ecrecover` + EIP-2 low-`s` + `recid` uniquely pin `Q` and `(x, y)` with zero malleability; RLP & Hex-Prefix encodings are canonical bijections; `VerifiedWitnessExtDb` and 4-phase L1 validation eliminate `EmptyDB` witness-omission attacks; `Uint256EvalStream` `U256WireId` `(arena_idx << 8) \| fanin` never overflows across Dadda/Karatsuba stages. |

---

### 3. 120-Bit Perfect Statistical Honest-Verifier Zero-Knowledge (HVZK)

| Mechanism | Theorem(s) | File | Zero-Knowledge Guarantee |
| :--- | :--- | :--- | :--- |
| **Masked Sum-Check Rounds (`Char2MaskPoly`)** | `maskScalar_bijection` | [`PcsZk.lean`](./MagnetarFormal/PcsZk.lean) | Every masked round coefficient $w_c \oplus \rho \cdot m_c$ (`ρ ≠ 0`) is an exact two-sided bijection on $\mathbb{F}_{2^{128}}$. |
| **Blinded Quotient Univariate Skip** | `zkUnivariateSkip_hvzk_and_completeness` | [`PcsZk.lean`](./MagnetarFormal/PcsZk.lean) | Pointwise blinding $\tilde{h}_d = h_d \oplus \mu_d$ (`d = 0..2^k-2`) is an exact involution on $\mathbb{F}_{2^{128}}^{2^k - 1}$, making `sent_h` uniformly random and independent of the witness quotient $h$. |
| **Non-Linear Wire Products (`BlindedProductProof`)** | `blindedProduct_hvzk_bijection` | [`PcsZk.lean`](./MagnetarFormal/PcsZk.lean) | Two-sided $\mathbb{F}_{2^{128}}^4 \leftrightarrow \mathbb{F}_{2^{128}}^4$ bijection between masks $(m_a, m_b, s_a, m_c)$ and transcript view $(a_{\text{blind}}, b_{\text{blind}}, c_{\text{blind}}, z)$. |
| **`ZkSmallVectorPcs` & One-Time Mask Guard** | `zkSmallDims_sound`, `two_openings_expose_secret` | [`PcsZk.lean`](./MagnetarFormal/PcsZk.lean) | `ZK_SMALL_BLIND_LEN = 256 > Q = 145` leaves `111` unqueried random elements per column across all `log_m ∈ 9..=22`; proves formally why `assert!(!self.opened)` is mandatory. |
| **Continuation Boundary & Recursive Salt-Ring Privacy (`CommittedZkProof`, `WrapContSegZk`)** | `committedZk_deltaLink_privacy_and_binding`, `zkTelescopingGp_hvzk_bijection` | [`Continuation.lean`](./MagnetarFormal/Continuation.lean), [`RevmStateless.lean`](./MagnetarFormal/RevmStateless.lean) | Salted register boundary commitments hide intermediate architectural register states, and multiplicative `GF(2^{128})^\times` PRF salt-ring factors form an exact two-sided bijection hiding per-segment and intermediate subtree `MemCont` Grand-Products. |
| **Outer Post-Quantum EVM Compression (`evm_compress.rs`)** | `deterministicOuter_preserves_hvzk`, `dataProcessing_fiber_contraction` | [`EvmVerifier.lean`](./MagnetarFormal/EvmVerifier.lean) | Compressing an HVZK inner proof through the deterministic `GF(2^256)` BaseFold EVM compressor preserves exact simulator indistinguishability (Data Processing Inequality). |

---

## Module Layout

- [`MagnetarFormal.lean`](./MagnetarFormal.lean) — Umbrella import for Layers 1–8 and `AxiomCheck`.
- [`MagnetarFormal/Field.lean`](./MagnetarFormal/Field.lean) — `Gf128` polynomial ring, hardware Karatsuba/Fixed NEON 2-`pmull` kernels, squaring, and Rabin's $X^{2^{64}} + X$ GCD witness.
- [`MagnetarFormal/FieldIrred.lean`](./MagnetarFormal/FieldIrred.lean) — Irreducibility of $X^{128} + X^7 + X^2 + X + 1$, Itoh–Tsujii field inverse, and `gfMul_eq_zero_iff`.
- [`MagnetarFormal/Ntt.lean`](./MagnetarFormal/Ntt.lean) — 128-bit subcube packing bijection and additive Reed–Solomon NTT butterfly invertibility.
- [`MagnetarFormal/RingSwitch.lean`](./MagnetarFormal/RingSwitch.lean) — `[DP24]` Ring-Switching bit-plane recomposition and hypercube sum identity.
- [`MagnetarFormal/Coprocessor.lean`](./MagnetarFormal/Coprocessor.lean) — Dual-R1CS `s1`/`s2` lifting, `COL_CONST_ONE`, SHA-256 32-bit CSA, M31 canonical guard, and RV64M `MulDiv`.
- [`MagnetarFormal/PcsZk.lean`](./MagnetarFormal/PcsZk.lean) — Prefix-free Fiat–Shamir `Transcript`, Merkle binding, `RoundPoly`, arbitrary-degree Schwartz–Zippel, **Quotient Univariate Skip**, Ligerito classical & Grover PQ bounds, and 120-bit HVZK primitives.
- [`MagnetarFormal/CpuMemBus.lean`](./MagnetarFormal/CpuMemBus.lean) — `BinaryShout`, `BinaryTwist`, RV64I `x0 = 0` & ROM validation invariants, `SYS_HINT_LEN` bound, and char-2 GKR Grand-Product bus.
- [`MagnetarFormal/Continuation.lean`](./MagnetarFormal/Continuation.lean) — `MemCont` causal chain, `CommittedZkProof` register privacy, and multi-segment continuation soundness.
- [`MagnetarFormal/EvmVerifier.lean`](./MagnetarFormal/EvmVerifier.lean) — Yul stride-5 `clmul16`, Artin–Schreier `GF(2^256)` tower field, 32-bit Frobenius Ring-Switching, Profile A Grover PQ BaseFold soundness, and HVZK preservation.
- [`MagnetarFormal/Ccs.lean`](./MagnetarFormal/Ccs.lean) — Unified Structured CCS (`R1CS + Plonkish + AIR + Frobenius + Shift`) & Schwartz–Zippel batching.
- [`MagnetarFormal/RevmStateless.lean`](./MagnetarFormal/RevmStateless.lean) — Bare-metal 64-bit shift-stitch `memops`, stream-hinted `0x01 ECRECOVER` uniqueness, Yellow Paper Hex-Prefix MPT bijection, Sparse MPT hash-stub equivalence, and `VerifiedWitnessExtDb` witness-omission immunity.
- [`MagnetarFormal/AxiomCheck.lean`](./MagnetarFormal/AxiomCheck.lean) — `#print axioms` audit over all flagship theorems.
- [`Main.lean`](./Main.lean) — Executable `magnetar_check` test-vector emitter for Rust differential parity testing.
