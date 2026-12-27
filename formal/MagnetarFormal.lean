import MagnetarFormal.Field
import MagnetarFormal.FieldIrred
import MagnetarFormal.Ntt
import MagnetarFormal.RingSwitch
import MagnetarFormal.Coprocessor
import MagnetarFormal.PcsZk
import MagnetarFormal.CpuMemBus
import MagnetarFormal.Continuation
import MagnetarFormal.EvmVerifier
import MagnetarFormal.Ccs
import MagnetarFormal.RevmStateless
import MagnetarFormal.AxiomCheck

/-!
# `MagnetarFormal`: Pure Lean 4 Cryptographic Verification Suite for `MagnetarVM`

Machine-checked formal proofs (Lean `v4.32.2`, zero external dependencies, zero `sorry`, zero
custom `axiom`s, zero `native_decide`) covering **Completeness**, **Knowledge Soundness**
(classical `> 142`-bit & strict Grover post-quantum `> 130 ≥ 128`-bit), and **120-Bit Perfect
Statistical HVZK** across Layers 1–8 of `MagnetarVM` (`crates/magnetar-fast`,
`crates/magnetar-verifier-guest`, `crates/magnetar-guest`, `contracts/src/MagnetarVerifier.sol`,
and `benchmarks/revm_block`):

- `MagnetarFormal.Field` & `MagnetarFormal.FieldIrred`: `GF(2)[X] / (X^128 + X^7 + X^2 + X + 1)`
  commutative ring & irreducibility (Rabin's criterion), ARM64 NEON / x86 PCLMULQDQ 2-`pmull`
  reduction equivalence, `FixedGf128` 10-instruction multiplication equivalence, and Itoh–Tsujii
  inversion (`a * a⁻¹ = 1`).
- `MagnetarFormal.Ntt` & `MagnetarFormal.RingSwitch`: 128-bit packing bijection, additive NTT
  butterfly invertibility, and Diamond–Posen (`[DP24]`) Ring-Switching hypercube sum identity.
- `MagnetarFormal.Coprocessor`: Dual-R1CS `s1` (`GF(2) ↔ GF(2^128)` exact equivalence),
  `COL_CONST_ONE` inhomogeneous soundness, `8 × 16` Kronecker `s2` decomposition, SHA-256 32-bit
  carry-save adder exactness, M31 canonical `< 2^31 - 1` guard, and RV64M `MulDiv` uniqueness.
- `MagnetarFormal.PcsZk`: Prefix-free injective Fiat–Shamir `Transcript` framing, Merkle domain
  separation & path binding, omitted-`c_1` `RoundPoly` sum identity, constructive Schwartz–Zippel
  root bounds over `Gf128` for arbitrary polynomial degree `d`, **Quotient Univariate Skip**
  (`O(k)` linearized `F_2`-subspace vanishing equivalence, zero-on-domain guarantee, and ZK
  quotient blinding HVZK bijection & completeness), Ligerito classical `142`-bit & Grover PQ
  `131`-bit query+PoW bounds, `Char2MaskPoly`, `BlindedProductProof`, and `ZkSmallVectorPcs`.
- `MagnetarFormal.CpuMemBus` & `MagnetarFormal.Continuation`: `BinaryShout` cubic Frobenius
  one-hotness (`iff`), `BinaryTwist` increment unrolling, RV64I `x0 = 0` invariant, characteristic-2
  GKR Grand-Product bus tree soundness, `MemCont` causal memory chain across segments, and
  `CommittedZkProof` delta-link register privacy & binding.
- `MagnetarFormal.AxiomCheck`: Compile-time `#print axioms` audit for every flagship theorem.
-/
