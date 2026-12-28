import MagnetarFormal

open MagnetarFormal.Field
open MagnetarFormal.Ntt
open MagnetarFormal.Coprocessor
open MagnetarFormal.PcsZk
open MagnetarFormal.CpuMemBus
open MagnetarFormal.Continuation
open MagnetarFormal.EvmVerifier
open MagnetarFormal.RevmStateless

/-- Fast Itoh–Tsujii inverse using proven-equivalent `mulKaratsubaNeon` and `squareFast` for CLI execution. -/
def gfInvExec (self : Gf128) : Gf128 :=
  if self == 0#128 then 0#128
  else
    let sq := squareFast
    let mul := mulKaratsubaNeon
    let rec pow2kExec (x : Gf128) : Nat → Gf128
      | 0 => x
      | k + 1 => sq (pow2kExec x k)
    let x1 := self
    let x2 := mul (sq x1) x1
    let x3 := mul (sq x2) x1
    let x6 := mul (pow2kExec x3 3) x3
    let x7 := mul (sq x6) x1
    let x14 := mul (pow2kExec x7 7) x7
    let x15 := mul (sq x14) x1
    let x30 := mul (pow2kExec x15 15) x15
    let x31 := mul (sq x30) x1
    let x62 := mul (pow2kExec x31 31) x31
    let x63 := mul (sq x62) x1
    let x126 := mul (pow2kExec x63 63) x63
    let x127 := mul (sq x126) x1
    sq x127

/-- Compute additive NTT subspace pivots `sk_vk[0..4]` matching `BinaryRsCode::new`. -/
def nttSkVk4 : List Gf128 :=
  let s0 : List Gf128 := (List.range 6).map (fun b => BitVec.ofNat 128 (1 <<< b))
  let step (s : List Gf128) (k : Nat) : Gf128 × List Gf128 :=
    let piv := s.getD k 0#128
    let sNext := (List.range 6).map (fun b =>
      if b ≤ k then s.getD b 0#128
      else
        let v := s.getD b 0#128
        mulKaratsubaNeon v (v ^^^ piv))
    (piv, sNext)
  let (p0, s1) := step s0 0
  let (p1, s2) := step s1 1
  let (p2, s3) := step s2 2
  let (p3, _)  := step s3 3
  [p0, p1, p2, p3]

def main : IO Unit := do
  let a : Gf128 := 0x0123456789abcdef_fedcba9876543210#128
  let b : Gf128 := 0xf0e1d2c3b4a59687_78695a4b3c2d1e0f#128
  let prod := mulKaratsubaNeon a b
  let prodFixed := mulFixedNeon a b
  let sqA := squareFast a
  let invA := gfInvExec a
  let checkOne := mulKaratsubaNeon a invA
  let shoutC := 1#128 ^^^ a ^^^ mulKaratsubaNeon a a
  let shoutRp := mulKaratsubaNeon (mulKaratsubaNeon a (mulKaratsubaNeon a a)) (gfInvExec shoutC)

  IO.println s!"POLY_MOD={polyMod.toNat}"
  IO.println s!"RABIN_Y64={rabinY64Val.toNat}"
  IO.println s!"RABIN_U64={rabinU64Val.toNat}"
  IO.println s!"GF_A={a.toNat}"
  IO.println s!"GF_B={b.toNat}"
  IO.println s!"GF_PROD={prod.toNat}"
  IO.println s!"GF_PROD_FIXED={prodFixed.toNat}"
  IO.println s!"GF_SQA={sqA.toNat}"
  IO.println s!"GF_INVA={invA.toNat}"
  IO.println s!"GF_CHECK_ONE={checkOne.toNat}"
  IO.println s!"GF_MULX_B={(mulX b).toNat}"
  IO.println s!"SHOUT_C1_A={shoutC.toNat}"
  IO.println s!"SHOUT_RP_A={shoutRp.toNat}"

  let pivots := nttSkVk4
  for idx in [0:4] do
    IO.println s!"NTT_SKVK_{idx}={(pivots.getD idx 0#128).toNat}"

  for logM in [9:23] do
    let (lr, ld, lk) := zkSmallDims logM
    IO.println s!"ZK_DIMS_{logM}={lr},{ld},{lk}"

  let divOverflow64 := muldivDivMux false false true
    0x8000000000000000#64 0xFFFFFFFFFFFFFFFF#64 0x8000000000000000#64 0#64
  let remOverflow64 := muldivDivMux true false true
    0x8000000000000000#64 0xFFFFFFFFFFFFFFFF#64 0x8000000000000000#64 0#64
  let divwOverflow32 := muldivDivMux false true true
    0x0000000080000000#64 0x00000000FFFFFFFF#64 0x0000000080000000#64 0#64
  let divZero := muldivDivMux false false true 0x123456789abcdef0#64 0#64 0xdead#64 0xbeef#64
  let remwZero := muldivDivMux true true true 0x0000000080000001#64 0#64 0xdead#64 0xbeef#64
  IO.println s!"MULDIV_DIV_OVF64={divOverflow64.toNat}"
  IO.println s!"MULDIV_REM_OVF64={remOverflow64.toNat}"
  IO.println s!"MULDIV_DIVW_OVF32={divwOverflow32.toNat}"
  IO.println s!"MULDIV_DIV_ZERO={divZero.toNat}"
  IO.println s!"MULDIV_REMW_ZERO={remwZero.toNat}"

  -- Quotient Univariate Skip (`k = 4` for Virtual Spartan `s1`, `k = 3` for `s2`) & Deferred 256-bit clmul
  let c : Gf128 := 0x13579bdf2468ace0_0eca8642fdb97531#128
  let d : Gf128 := 0xdeadbeefcafebabe_0102030405060708#128
  let defSum := deferredClmulSum [(a, b), (c, d), (a ^^^ c, b ^^^ d)]
  IO.println s!"DEFERRED_CLMUL_SUM3={defSum.toNat}"
  IO.println s!"USKIP_Z4_A={(univariateSkipVanish 4 a).toNat}"
  IO.println s!"USKIP_PI4={(univariateSkipDeriv 4).toNat}"
  for u in [0:16] do
    IO.println s!"USKIP_LAG4_{u}={(univariateSkipLagrange 4 u a).toNat}"
  IO.println s!"USKIP_Z3_B={(univariateSkipVanish 3 b).toNat}"
  IO.println s!"USKIP_PI3={(univariateSkipDeriv 3).toNat}"
  for u in [0:8] do
    IO.println s!"USKIP_LAG3_{u}={(univariateSkipLagrange 3 u b).toNat}"

  -- Layer 6: EVM Verifier Yul Stride-5 clmul16, `mul_x127`, & `GF(2^256)` quadratic tower parity
  let cl16 := clmul16Stride5 0xbeef#16 0xcafe#16
  let mx127A := mulX127Fast a
  let zA : Gf256 := (a, b)
  let zB : Gf256 := (c, d)
  let zProd := gf256Mul zA zB
  let zNormA := gf256Norm zA
  IO.println s!"EVM_CLMUL16_BEEF_CAFE={cl16.toNat}"
  IO.println s!"EVM_MULX127_A={mx127A.toNat}"
  IO.println s!"EVM_GF256_PROD_LO={zProd.1.toNat}"
  IO.println s!"EVM_GF256_PROD_HI={zProd.2.toNat}"
  IO.println s!"EVM_GF256_NORMA={zNormA.toNat}"
  IO.println s!"EVM_BASEFOLD_LOG_INV_RATE={basefoldLogInvRate}"
  IO.println s!"EVM_BASEFOLD_QUERIES={basefoldProfileAQueries}"
  IO.println s!"EVM_BASEFOLD_POW_BITS={basefoldPowBits}"

  -- Layer 8: Bare-Metal REVM Shift-Stitch `fast_memcpy` & Yellow Paper Hex-Prefix Nibble Codec
  let w0 : BitVec 64 := 0x0807060504030201#64
  let w1 : BitVec 64 := 0x100f0e0d0c0b0a09#64
  let stitch3 := shiftStitch64 w0 w1 3
  IO.println s!"REVM_STITCH64_OFF3={stitch3.toNat}"
  let hpOddLeaf := hpEncode [1#4, 0xa#4, 0xf#4] true
  let hpEvenExt := hpEncode [0xc#4, 0x0#4, 0xd#4, 0xe#4] false
  IO.println s!"REVM_HP_ODD_LEAF_B0={(hpOddLeaf.getD 0 0#8).toNat}"
  IO.println s!"REVM_HP_ODD_LEAF_B1={(hpOddLeaf.getD 1 0#8).toNat}"
  IO.println s!"REVM_HP_EVEN_EXT_B0={(hpEvenExt.getD 0 0#8).toNat}"
  IO.println s!"REVM_HP_EVEN_EXT_B1={(hpEvenExt.getD 1 0#8).toNat}"
  IO.println s!"REVM_HP_EVEN_EXT_B2={(hpEvenExt.getD 2 0#8).toNat}"

  -- Canonical RLP u64 / long-string framing, 2048-bit logs_bloom, 16-ary SparseMpt collapse, & RV64 recursion vectors
  let rlpU0 := rlpEncodeU64 0#64
  let rlpU127 := rlpEncodeU64 127#64
  let rlpU128 := rlpEncodeU64 128#64
  let rlpU1024 := rlpEncodeU64 1024#64
  let rlpLong56 := rlpEncodeBytes (List.replicate 56 0xab#8)
  IO.println s!"REVM_RLP_U0_B0={(rlpU0.getD 0 0#8).toNat}"
  IO.println s!"REVM_RLP_U127_B0={(rlpU127.getD 0 0#8).toNat}"
  IO.println s!"REVM_RLP_U128_B0={(rlpU128.getD 0 0#8).toNat}"
  IO.println s!"REVM_RLP_U128_B1={(rlpU128.getD 1 0#8).toNat}"
  IO.println s!"REVM_RLP_U1024_B0={(rlpU1024.getD 0 0#8).toNat}"
  IO.println s!"REVM_RLP_U1024_B1={(rlpU1024.getD 1 0#8).toNat}"
  IO.println s!"REVM_RLP_U1024_B2={(rlpU1024.getD 2 0#8).toNat}"
  IO.println s!"REVM_RLP_LONG56_B0={(rlpLong56.getD 0 0#8).toNat}"
  IO.println s!"REVM_RLP_LONG56_B1={(rlpLong56.getD 1 0#8).toNat}"
  let bpos := bloomBitPos 0xdd#8 0xf2#8
  let (bByte, bBit) := bloomCoordOfPos bpos
  IO.println s!"REVM_BLOOM_DDF2_POS={bpos}"
  IO.println s!"REVM_BLOOM_DDF2_BYTE={bByte}"
  IO.println s!"REVM_BLOOM_DDF2_BIT={bBit}"
  let wirePacked := packU256WireId 145123#32 11#32
  IO.println s!"REVM_U256_WIRE_PACK={wirePacked.toNat}"
  let t0 : MptTrie Nat := MptTrie.empty
  let t1 := mptInsert t0 [⟨3, by decide⟩, ⟨7, by decide⟩, ⟨12, by decide⟩] 25000
  let t2 := mptInsert t1 [⟨3, by decide⟩, ⟨9, by decide⟩, ⟨4, by decide⟩] 1000000
  let t3 := mptDelete t2 [⟨3, by decide⟩, ⟨7, by decide⟩, ⟨12, by decide⟩]
  IO.println s!"REVM_MPT_COLLAPSE_DEL={(mptGet t3 [⟨3, by decide⟩, ⟨7, by decide⟩, ⟨12, by decide⟩]).getD 999}"
  IO.println s!"REVM_MPT_COLLAPSE_SIB={(mptGet t3 [⟨3, by decide⟩, ⟨9, by decide⟩, ⟨4, by decide⟩]).getD 0}"
