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

/-!
# Soundness & Axiom Hygiene Audit (`#print axioms`)

Inspected during `lake build` to confirm that every flagship theorem across Layers 1–5 depends
exclusively on Lean 4's standard foundational axioms (`propext`, `Classical.choice`, `Quot.sound`),
with **zero `sorryAx`**, **zero `Lean.ofReduceBool` (`native_decide`)**, and **zero custom `axiom`s**.
-/

-- Layer 1: Binary Extension Field GF(2^128), Irreducibility, Additive NTT, & Ring-Switching
#print axioms MagnetarFormal.Field.mulKaratsubaNeon_eq_gfMul
#print axioms MagnetarFormal.Field.mulFixedNeon_eq_gfMul
#print axioms MagnetarFormal.Field.deferredClmulSum_eq_gfMulSum
#print axioms MagnetarFormal.Field.rabinY64_is_unit
#print axioms MagnetarFormal.FieldIrred.polyP_isIrred
#print axioms MagnetarFormal.FieldIrred.gfMul_gfInv
#print axioms MagnetarFormal.FieldIrred.gfMul_eq_zero_iff
#print axioms MagnetarFormal.Ntt.packBits128_inj
#print axioms MagnetarFormal.Ntt.nttButterfly_left_inv
#print axioms MagnetarFormal.RingSwitch.ringSwitch_hypercube_sum_identity
#print axioms MagnetarFormal.RingSwitch.rsCompositeLaneLut_sound

-- Layer 2: Coprocessor Dual-R1CS & RV64M MulDiv
#print axioms MagnetarFormal.Coprocessor.s1Row_iff_gf128_r1cs
#print axioms MagnetarFormal.Coprocessor.col_const_one_split_sound
#print axioms MagnetarFormal.Coprocessor.kronecker8x16_s2_sound
#print axioms MagnetarFormal.Coprocessor.sha256_csa32_mod_exact
#print axioms MagnetarFormal.Coprocessor.m31_canonical_lt_prime
#print axioms MagnetarFormal.Coprocessor.muldiv_b_is_zero_unique
#print axioms MagnetarFormal.Coprocessor.muldiv_div_by_zero_scratch_independent

-- Layer 3: Fiat–Shamir Transcript, Merkle Binding, Sumcheck, Univariate Skip, Ligerito PQ Soundness, & 120-Bit HVZK
#print axioms MagnetarFormal.PcsZk.encodeTranscript_injective
#print axioms MagnetarFormal.PcsZk.merklePath_binding
#print axioms MagnetarFormal.PcsZk.roundPoly_eval0_xor_eval1_eq_claim
#print axioms MagnetarFormal.PcsZk.deg3_at_most_three_roots
#print axioms MagnetarFormal.PcsZk.evalUnivar_allZero_of_nodup_roots
#print axioms MagnetarFormal.PcsZk.univariateSkipVanish_eq_domainVanishProd
#print axioms MagnetarFormal.PcsZk.univariateSkipVanish_eq_zero_iff
#print axioms MagnetarFormal.PcsZk.univariateSkipQuotient_zero_on_domain
#print axioms MagnetarFormal.PcsZk.zkUnivariateSkip_hvzk_and_completeness
#print axioms MagnetarFormal.PcsZk.univariateSkipLagrange_eq_quot_div_deriv
#print axioms MagnetarFormal.PcsZk.univariateSkipLagrange_kronecker
#print axioms MagnetarFormal.PcsZk.ligerito_classical_142bit_soundness
#print axioms MagnetarFormal.PcsZk.ligerito_grover_pq_128bit_soundness
#print axioms MagnetarFormal.PcsZk.char2MaskPoly_total_sum
#print axioms MagnetarFormal.PcsZk.blindedProduct_completeness
#print axioms MagnetarFormal.PcsZk.blindedProduct_soundness_at_most_one_challenge
#print axioms MagnetarFormal.PcsZk.blindedProduct_hvzk_bijection
#print axioms MagnetarFormal.PcsZk.zkSmallDims_sound

-- Layer 4: BinaryShout Cubic One-Hotness, BinaryTwist Memory Checking, VirtualSpartan, & GKR Bus
#print axioms MagnetarFormal.CpuMemBus.binaryShout_cubic_one_hot_iff
#print axioms MagnetarFormal.CpuMemBus.binaryTwist_unroll_and_raw
#print axioms MagnetarFormal.CpuMemBus.x0_zero_invariant_under_valid_rom
#print axioms MagnetarFormal.CpuMemBus.unvalidated_rom_x0_mutation_and_flag_cancellation
#print axioms MagnetarFormal.CpuMemBus.sys_hint_len_unconstrained_forgery
#print axioms MagnetarFormal.CpuMemBus.gkrTreeProd_nonzero_forces_all_leaves_nonzero
#print axioms MagnetarFormal.CpuMemBus.featureGram_bilinear_deferral_sound
#print axioms MagnetarFormal.CpuMemBus.quarterFold2Round_sound

-- Layer 5: CommittedZkProof Subcube Privacy, MemCont Causal Chain, & Continuation Forgery vs Fix
#print axioms MagnetarFormal.Continuation.committedZk_deltaLink_privacy_and_binding
#print axioms MagnetarFormal.Continuation.memCont_causal_chain_exact
#print axioms MagnetarFormal.Continuation.segmented_current_final_end_regs_forgery
#print axioms MagnetarFormal.Continuation.segmented_fixed_end_to_end_soundness

-- Layer 6: Post-Quantum Binary-Field EVM Verifier (`GF128Lib.sol`, `gf256.rs`, `keccak_pcs.rs`, `evm_compress.rs`)
#print axioms MagnetarFormal.EvmVerifier.kronecker16_stride5_mul_eq_clmul16
#print axioms MagnetarFormal.EvmVerifier.mulX127Fast_eq_gfMul
#print axioms MagnetarFormal.EvmVerifier.trace_gammaX127_eq_one
#print axioms MagnetarFormal.EvmVerifier.artinSchreier_x127_no_root
#print axioms MagnetarFormal.EvmVerifier.gf256Norm_eq_zero_iff
#print axioms MagnetarFormal.EvmVerifier.gf256Mul_gf256Inv
#print axioms MagnetarFormal.EvmVerifier.gf256Mul_eq_zero_iff
#print axioms MagnetarFormal.EvmVerifier.frob128Poly_add
#print axioms MagnetarFormal.EvmVerifier.basefold_profileA_grover_pq_128bit_soundness
#print axioms MagnetarFormal.EvmVerifier.deterministicOuter_preserves_hvzk
#print axioms MagnetarFormal.EvmVerifier.dataProcessing_fiber_contraction

-- Layer 7: Unified Structured CCS (R1CS + Plonkish + AIR + Frobenius + Shift + Batching)
#print axioms MagnetarFormal.Ccs.isTrans_eq_one_xor_isLast
#print axioms MagnetarFormal.Ccs.r1cs_iff_ccs
#print axioms MagnetarFormal.Ccs.air_iff_structured_ccs
#print axioms MagnetarFormal.Ccs.frobenius_pow2k_linear
#print axioms MagnetarFormal.Ccs.frobenius_x7_deg3_exact
#print axioms MagnetarFormal.Ccs.inc_shift_exact
#print axioms MagnetarFormal.Ccs.ccs_deg_d_schwartz_zippel
#print axioms MagnetarFormal.Ccs.alpha_batch_at_most_one_root

-- Layer 8: Bare-Metal REVM 64-Bit Memory Ops, Hinted 0x01 ECRECOVER, Stateless L1 RLP/Bloom/MPT, & 128M RV64 Recursion
#print axioms MagnetarFormal.RevmStateless.shiftStitch64_byte_exact
#print axioms MagnetarFormal.RevmStateless.shiftStitch_word1_in_bounds
#print axioms MagnetarFormal.RevmStateless.shiftStitch_unroll4_word4_in_bounds
#print axioms MagnetarFormal.RevmStateless.diffU64Le_isolates_first_diff_byte
#print axioms MagnetarFormal.RevmStateless.hinted_ecrecover_iff_canonical_spec
#print axioms MagnetarFormal.RevmStateless.hpDecode_hpEncode_roundtrip
#print axioms MagnetarFormal.RevmStateless.hpEncode_injective
#print axioms MagnetarFormal.RevmStateless.hpEncode_hpDecode_canonical
#print axioms MagnetarFormal.RevmStateless.sparseMpt_hashStub_root_eq_full
#print axioms MagnetarFormal.RevmStateless.emptyDb_silent_zero_forgery
#print axioms MagnetarFormal.RevmStateless.verifiedWitnessDb_sound
#print axioms MagnetarFormal.RevmStateless.beBytesToNat_natToBeBytes_roundtrip
#print axioms MagnetarFormal.RevmStateless.natToBeBytes_beBytesToNat_canonical
#print axioms MagnetarFormal.RevmStateless.rlpDecodeBytesStream_append_roundtrip
#print axioms MagnetarFormal.RevmStateless.rlpEncodeBytes_rlpDecodeBytes_canonical
#print axioms MagnetarFormal.RevmStateless.rlpDecodeU64Stream_append_roundtrip
#print axioms MagnetarFormal.RevmStateless.rlpEncodeU64_injective
#print axioms MagnetarFormal.RevmStateless.eip2_lowS_unique_of_malleability_pair
#print axioms MagnetarFormal.RevmStateless.ecrecover_recid_unique_affine_coords
#print axioms MagnetarFormal.RevmStateless.bloomBitCoord_in_bounds_and_bijective
#print axioms MagnetarFormal.RevmStateless.blockBloomUnion_bit_iff
#print axioms MagnetarFormal.RevmStateless.collapseExt_preserves_get
#print axioms MagnetarFormal.RevmStateless.collapseBranch_preserves_get
#print axioms MagnetarFormal.RevmStateless.mptGet_mptInsert_exact
#print axioms MagnetarFormal.RevmStateless.mptGet_mptDelete_exact
#print axioms MagnetarFormal.RevmStateless.eip161_postState_clears_iff_empty
#print axioms MagnetarFormal.RevmStateless.statelessL1_end_to_end_consensus_soundness
#print axioms MagnetarFormal.RevmStateless.zkTelescopingGpRing_telescopes_exact
#print axioms MagnetarFormal.RevmStateless.zkTelescopingGp_hvzk_bijection
#print axioms MagnetarFormal.RevmStateless.eqBoolVec_dyadic_prefix_sum_collapse
#print axioms MagnetarFormal.RevmStateless.keccak_c_const_dyadic_collapse
#print axioms MagnetarFormal.RevmStateless.u256WireId_pack_unpack_and_fanin_bound
