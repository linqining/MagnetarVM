import MagnetarFormal.Field
import MagnetarFormal.FieldIrred
import MagnetarFormal.Ntt
import MagnetarFormal.RingSwitch

/-!
# Layer 3: Fiat–Shamir Transcript Framing, Merkle Binding, Sumcheck / Ligerito PCS & 120-Bit HVZK
(`transcript.rs`, `merkle.rs`, `sumcheck.rs`, `ligerito.rs`, `zk_sumcheck.rs`)

Formalizes and proves:
1. **Fiat–Shamir `Transcript` Prefix-Free Injective Framing (`transcript.rs:15-135`)**:
   - Exact framing of `absorb_bytes` (`0x01 || u32LE(|label|) || label || u64LE(|data|) || data`),
     `squeeze_block` (`0x02 || u64LE(counter)`), and `verify_pow` (`0x03 || u64LE(nonce)`),
   - Strict prefix-free injectivity over arbitrary valid transcript histories (`encodeTranscript_injective`),
     ruling out tag-confusion, length-extension, and boundary-shift collisions.
2. **Merkle Commitment Domain Separation & Path Binding (`merkle.rs`)**:
   - `SHA256_LEAF_IV ≠ SHA256_NODE_IV` domain separation,
   - Completeness and collision-resistant binding of Merkle path openings (`merklePath_binding`).
3. **Characteristic-2 Compact `RoundPoly` Sumcheck, Quotient Univariate Skip, & Arbitrary-Degree Schwartz–Zippel Bounds (`sumcheck.rs`, `virtual_spartan.rs`)**:
   - Exact identity `p(0) ⊕ p(1) = claim` for omitted-`c_1` compact `RoundPoly`,
   - Constructive Schwartz–Zippel root bounds over `Gf128` for degree 1 (`≤ 1` root),
     degree 2 (`≤ 2` roots), degree 3 (`≤ 3` roots), AND arbitrary degree `d` (`evalUnivar_allZero_of_nodup_roots`,
     covering Frobenius degree 4, `AddrVirt` degree `≤ 9`, and Univariate-Skip degrees `14` and `30`) using `FieldIrred`,
   - Quotient Univariate Skip (`s1` `k_1 = 4`, `s2` `k_2 = 3`): exact equivalence between the `O(k)` linearized
     `F_2`-subspace recursion `univariateSkipVanish k t` and the domain product `∏_{u < 2^k} (t ⊕ u)`, exact
     zero-on-domain guarantee (`q(u) = Z_{H_k}(u) * h(u) = 0` for all `u < 2^k`), and ZK quotient blinding
     completeness & two-sided `Gf128^(2^k - 1)` HVZK bijection (`zkUnivariateSkip_hvzk_bijection`).
4. **Ligerito Query + 22-Bit PoW Classical & Grover Post-Quantum Soundness (`ligerito.rs`)**:
   - `(9/16)^145 * 2^(-22) < 2^(-142)` (`> 142`-bit classical query+PoW soundness),
   - `(9/16)^145 * 2^(-11) < 2^(-131) ≤ 2^(-128)` (`> 131`-bit strict Grover PQ soundness).
5. **120-Bit Honest-Verifier Zero-Knowledge (`Char2MaskPoly`, `BlindedProductProof`, `ZkSmallVectorPcs`)**:
   - `Char2MaskPoly` exact hypercube sum (`total_sum()`), round-polynomial consistency, and
     uniform wire-coefficient bijection for any nonzero challenge `ρ ≠ 0`,
   - `BlindedProductProof` completeness, exact soundness error `≤ 1 / (2^128 - 1)` over `e ∈ Gf128 \ {0}`,
     and exact two-sided `Gf128^4 ↔ Gf128^4` HVZK mask-to-view bijection,
   - `ZkSmallVectorPcs` dimension invariants (`log_m ∈ 9..=22`, `256 > 145`), one-time pad bijection,
     and formal proof that reusing a one-time mask across two distinct challenges `ζ_1 ≠ ζ_2` leaks
     the secret payload (`two_openings_recover_secret`, justifying `assert!(!self.opened)`).
-/

namespace MagnetarFormal.PcsZk

open MagnetarFormal.Field
open MagnetarFormal.FieldIrred
open MagnetarFormal.Ntt

/-! ## 1. Fiat–Shamir `Transcript` Prefix-Free Injective Framing (`transcript.rs`) -/

/-- Little-endian `k`-byte encoding of a natural number `n < 256^k`. -/
def leBytes : Nat → Nat → List UInt8
  | 0, _ => []
  | k + 1, n => UInt8.ofNat (n % 256) :: leBytes k (n / 256)

def leBytesToNat : List UInt8 → Nat
  | [] => 0
  | b :: bs => b.toNat + 256 * leBytesToNat bs

theorem leBytes_length (k n : Nat) : (leBytes k n).length = k := by
  induction k generalizing n with
  | zero => rfl
  | succ k ih => simp [leBytes, ih]

theorem leBytesToNat_leBytes : ∀ (k n : Nat), n < 256 ^ k → leBytesToNat (leBytes k n) = n
  | 0, n, h => by simp at h; subst h; rfl
  | k + 1, n, h => by
    dsimp only [leBytes, leBytesToNat]
    have hmod_lt : n % 256 < 256 := Nat.mod_lt n (by omega)
    have hu8 : (UInt8.ofNat (n % 256)).toNat = n % 256 := Nat.mod_eq_of_lt hmod_lt
    have hdiv_lt : n / 256 < 256 ^ k := by
      rw [Nat.pow_succ, Nat.mul_comm] at h
      exact Nat.div_lt_of_lt_mul h
    rw [hu8, leBytesToNat_leBytes k (n / 256) hdiv_lt]
    exact Nat.mod_add_div n 256

theorem leBytes_inj (k a b : Nat) (ha : a < 256 ^ k) (hb : b < 256 ^ k)
    (heq : leBytes k a = leBytes k b) : a = b := by
  rw [← leBytesToNat_leBytes k a ha, ← leBytesToNat_leBytes k b hb, heq]

inductive TranscriptEvent where
  | absorb (label : List UInt8) (data : List UInt8)
  | squeeze (counter : Nat)
  | powCheck (nonce : Nat)
  deriving DecidableEq

def TranscriptEvent.Valid : TranscriptEvent → Prop
  | .absorb label data => label.length < 256 ^ 4 ∧ data.length < 256 ^ 8
  | .squeeze counter => counter < 256 ^ 8
  | .powCheck nonce => nonce < 256 ^ 8

/-- Exact byte framing of each `Transcript` domain-separated operation (`transcript.rs:24-125`). -/
def encodeEvent : TranscriptEvent → List UInt8
  | .absorb label data =>
      (0x01 : UInt8) :: (leBytes 4 label.length ++ label ++ leBytes 8 data.length ++ data)
  | .squeeze counter =>
      (0x02 : UInt8) :: leBytes 8 counter
  | .powCheck nonce =>
      (0x03 : UInt8) :: leBytes 8 nonce

private theorem append_eq_append_of_length_eq {α : Type} :
    ∀ {l1 l2 r1 r2 : List α}, l1.length = l2.length → l1 ++ r1 = l2 ++ r2 → l1 = l2 ∧ r1 = r2
  | [], [], r1, r2, _, h => ⟨rfl, h⟩
  | [], _ :: _, _, _, hlen, _ => by simp at hlen
  | _ :: _, [], _, _, hlen, _ => by simp at hlen
  | a :: as, b :: bs, r1, r2, hlen, h => by
    simp only [List.cons_append] at h
    injection h with hab htail
    rcases append_eq_append_of_length_eq (Nat.succ.inj hlen) htail with ⟨has, hr⟩
    subst hab; subst has
    exact ⟨rfl, hr⟩

/-- **Prefix-Free Event Framing Theorem**:
    No valid `TranscriptEvent` encoding can be a prefix of a different valid `TranscriptEvent`! -/
theorem encodeEvent_prefix_injective {e1 e2 : TranscriptEvent} {rest1 rest2 : List UInt8}
    (hv1 : e1.Valid) (hv2 : e2.Valid)
    (heq : encodeEvent e1 ++ rest1 = encodeEvent e2 ++ rest2) :
    e1 = e2 ∧ rest1 = rest2 := by
  cases e1 with
  | absorb lbl1 dat1 =>
    cases e2 with
    | absorb lbl2 dat2 =>
      dsimp only [encodeEvent, List.cons_append] at heq
      injection heq with _ hbody
      simp only [List.append_assoc] at hbody
      rcases append_eq_append_of_length_eq
        (by rw [leBytes_length, leBytes_length]) hbody with ⟨hllen_bytes, h1⟩
      have hllen : lbl1.length = lbl2.length :=
        leBytes_inj 4 lbl1.length lbl2.length hv1.1 hv2.1 hllen_bytes
      rcases append_eq_append_of_length_eq hllen h1 with ⟨hlbl, h2⟩
      rcases append_eq_append_of_length_eq
        (by rw [leBytes_length, leBytes_length]) h2 with ⟨hdlen_bytes, h3⟩
      have hdlen : dat1.length = dat2.length :=
        leBytes_inj 8 dat1.length dat2.length hv1.2 hv2.2 hdlen_bytes
      rcases append_eq_append_of_length_eq hdlen h3 with ⟨hdat, hrest⟩
      subst hlbl; subst hdat
      exact ⟨rfl, hrest⟩
    | squeeze _ =>
      dsimp only [encodeEvent, List.cons_append] at heq
      injection heq with htag _; exact absurd htag (by decide)
    | powCheck _ =>
      dsimp only [encodeEvent, List.cons_append] at heq
      injection heq with htag _; exact absurd htag (by decide)
  | squeeze c1 =>
    cases e2 with
    | absorb _ _ =>
      dsimp only [encodeEvent, List.cons_append] at heq
      injection heq with htag _; exact absurd htag (by decide)
    | squeeze c2 =>
      dsimp only [encodeEvent, List.cons_append] at heq
      injection heq with _ hbody
      rcases append_eq_append_of_length_eq
        (by rw [leBytes_length, leBytes_length]) hbody with ⟨hc_bytes, hrest⟩
      have hc : c1 = c2 := leBytes_inj 8 c1 c2 hv1 hv2 hc_bytes
      subst hc
      exact ⟨rfl, hrest⟩
    | powCheck _ =>
      dsimp only [encodeEvent, List.cons_append] at heq
      injection heq with htag _; exact absurd htag (by decide)
  | powCheck n1 =>
    cases e2 with
    | absorb _ _ =>
      dsimp only [encodeEvent, List.cons_append] at heq
      injection heq with htag _; exact absurd htag (by decide)
    | squeeze _ =>
      dsimp only [encodeEvent, List.cons_append] at heq
      injection heq with htag _; exact absurd htag (by decide)
    | powCheck n2 =>
      dsimp only [encodeEvent, List.cons_append] at heq
      injection heq with _ hbody
      rcases append_eq_append_of_length_eq
        (by rw [leBytes_length, leBytes_length]) hbody with ⟨hn_bytes, hrest⟩
      have hn : n1 = n2 := leBytes_inj 8 n1 n2 hv1 hv2 hn_bytes
      subst hn
      exact ⟨rfl, hrest⟩

def encodeTranscript : List TranscriptEvent → List UInt8
  | [] => []
  | e :: es => encodeEvent e ++ encodeTranscript es

/-- **Master Fiat–Shamir Transcript Framing Theorem**:
    `encodeTranscript` is strictly injective over all valid transcript event histories! -/
theorem encodeTranscript_injective :
    ∀ {t1 t2 : List TranscriptEvent},
      (∀ e ∈ t1, e.Valid) → (∀ e ∈ t2, e.Valid) →
      encodeTranscript t1 = encodeTranscript t2 → t1 = t2
  | [], [], _, _, _ => rfl
  | [], e2 :: _, _, _, heq => by
    cases e2 <;> simp [encodeTranscript, encodeEvent] at heq
  | e1 :: _, [], _, _, heq => by
    cases e1 <;> simp [encodeTranscript, encodeEvent] at heq
  | e1 :: es1, e2 :: es2, hv1, hv2, heq => by
    dsimp only [encodeTranscript] at heq
    rcases encodeEvent_prefix_injective
      (hv1 e1 List.mem_cons_self) (hv2 e2 List.mem_cons_self) heq with ⟨he, hrest⟩
    subst he
    congr 1
    exact encodeTranscript_injective
      (fun x hx => hv1 x (List.mem_cons_of_mem _ hx))
      (fun x hx => hv2 x (List.mem_cons_of_mem _ hx))
      hrest

/-! ## 2. Merkle Commitment Domain Separation & Path Binding (`merkle.rs`) -/

def sha256LeafIv0 : UInt32 := 0x6a09e667 ^^^ 0x01010101
def sha256NodeIv0 : UInt32 := 0x6a09e667 ^^^ 0x02020202

theorem merkle_leaf_node_iv_distinct : sha256LeafIv0 ≠ sha256NodeIv0 := by decide

def buildMerkleRoot {Digest Leaf : Type}
    (hashLeaf : Leaf → Digest) (hashNode : Digest → Digest → Digest) :
    Nat → (Nat → Leaf) → Nat → Digest
  | 0, leaves, base => hashLeaf (leaves base)
  | d + 1, leaves, base =>
    let left := buildMerkleRoot hashLeaf hashNode d leaves (2 * base)
    let right := buildMerkleRoot hashLeaf hashNode d leaves (2 * base + 1)
    hashNode left right

def computeMerklePathRoot {Digest Leaf : Type}
    (hashLeaf : Leaf → Digest) (hashNode : Digest → Digest → Digest) :
    Nat → Leaf → List Digest → Digest
  | _, leaf, [] => hashLeaf leaf
  | idx, leaf, sib :: sibs =>
    let child := computeMerklePathRoot hashLeaf hashNode (idx % (2 ^ sibs.length)) leaf sibs
    if idx / (2 ^ sibs.length) % 2 = 0 then
      hashNode child sib
    else
      hashNode sib child

/-- Honest sibling path from root down to leaf `idx < 2^depth`. -/
def honestMerklePath {Digest Leaf : Type}
    (hashLeaf : Leaf → Digest) (hashNode : Digest → Digest → Digest) :
    Nat → (Nat → Leaf) → Nat → Nat → List Digest
  | 0, _, _, _ => []
  | d + 1, leaves, base, idx =>
    let bit := idx / (2 ^ d)
    let rem := idx % (2 ^ d)
    if bit = 0 then
      let sib := buildMerkleRoot hashLeaf hashNode d leaves (2 * base + 1)
      sib :: honestMerklePath hashLeaf hashNode d leaves (2 * base) rem
    else
      let sib := buildMerkleRoot hashLeaf hashNode d leaves (2 * base)
      sib :: honestMerklePath hashLeaf hashNode d leaves (2 * base + 1) rem

theorem honestMerklePath_length {Digest Leaf : Type}
    (hashLeaf : Leaf → Digest) (hashNode : Digest → Digest → Digest) :
    ∀ (d : Nat) (leaves : Nat → Leaf) (base idx : Nat),
      (honestMerklePath hashLeaf hashNode d leaves base idx).length = d
  | 0, _, _, _ => rfl
  | d + 1, leaves, base, idx => by
    dsimp only [honestMerklePath]
    by_cases h : idx / (2 ^ d) = 0
    · simp [h, honestMerklePath_length hashLeaf hashNode d]
    · simp [h, honestMerklePath_length hashLeaf hashNode d]

/-- **Merkle Opening Binding Theorem**:
    If `hashLeaf` and `hashNode` are collision-free (injective on distinct inputs), then any
    two valid openings `(leaf1, sibs1)` and `(leaf2, sibs2)` of depth `d` at query index `idx < 2^d`
    against the same root MUST open the exact same leaf `leaf1 = leaf2`! -/
theorem merklePath_binding {Digest Leaf : Type}
    (hashLeaf : Leaf → Digest) (hashNode : Digest → Digest → Digest)
    (hinjLeaf : ∀ a b, hashLeaf a = hashLeaf b → a = b)
    (hinjNode : ∀ l1 r1 l2 r2, hashNode l1 r1 = hashNode l2 r2 → l1 = l2 ∧ r1 = r2) :
    ∀ (d idx : Nat) (leaf1 leaf2 : Leaf) (sibs1 sibs2 : List Digest),
      sibs1.length = d → sibs2.length = d →
      computeMerklePathRoot hashLeaf hashNode idx leaf1 sibs1 =
        computeMerklePathRoot hashLeaf hashNode idx leaf2 sibs2 →
      leaf1 = leaf2
  | 0, idx, leaf1, leaf2, [], [], _, _, heq => hinjLeaf leaf1 leaf2 heq
  | 0, _, _, _, _ :: _, _, h1, _, _ => by simp at h1
  | 0, _, _, _, [], _ :: _, _, h2, _ => by simp at h2
  | d + 1, idx, leaf1, leaf2, s1 :: ss1, s2 :: ss2, h1, h2, heq => by
    have hss1 : ss1.length = d := Nat.succ.inj h1
    have hss2 : ss2.length = d := Nat.succ.inj h2
    dsimp only [computeMerklePathRoot] at heq
    rw [hss1, hss2] at heq
    by_cases hdir : idx / (2 ^ d) % 2 = 0
    · simp only [hdir, ite_true] at heq
      rcases hinjNode _ _ _ _ heq with ⟨hchild, _⟩
      exact merklePath_binding hashLeaf hashNode hinjLeaf hinjNode d (idx % (2 ^ d))
        leaf1 leaf2 ss1 ss2 hss1 hss2 hchild
    · simp only [hdir, ite_false] at heq
      rcases hinjNode _ _ _ _ heq with ⟨_, hchild⟩
      exact merklePath_binding hashLeaf hashNode hinjLeaf hinjNode d (idx % (2 ^ d))
        leaf1 leaf2 ss1 ss2 hss1 hss2 hchild
  | d + 1, _, _, _, [], _, h1, _, _ => by simp at h1
  | d + 1, _, _, _, _ :: _, [], _, h2, _ => by simp at h2

/-! ## 3. Characteristic-2 Compact `RoundPoly` Sumcheck & Schwartz–Zippel Root Bounds (`sumcheck.rs`) -/

/-- Compact `RoundPoly` omitting `c_1` (`coeffs = [c_0, c_2, ..., c_d]`, `sumcheck.rs:21-52`). -/
structure RoundPoly where
  c0 : Gf128
  higher : List Gf128

def xorList : List Gf128 → Gf128
  | [] => 0#128
  | x :: xs => x ^^^ xorList xs

def evalHigherAt : List Gf128 → Nat → Gf128 → Gf128
  | [], _, _ => 0#128
  | c :: cs, deg, x => gfMul c (gfPow x deg) ^^^ evalHigherAt cs (deg + 1) x

def roundPolyC1 (rp : RoundPoly) (claim : Gf128) : Gf128 :=
  claim ^^^ xorList rp.higher

def roundPolyEval (rp : RoundPoly) (claim x : Gf128) : Gf128 :=
  rp.c0 ^^^ gfMul (roundPolyC1 rp claim) x ^^^ evalHigherAt rp.higher 2 x

private theorem gfPow_zero_succ (k : Nat) : gfPow 0#128 (k + 1) = 0#128 := by
  dsimp only [gfPow]; rw [gfMul_zero_left]

private theorem gfPow_one_all : ∀ k : Nat, gfPow 1#128 k = 1#128
  | 0 => rfl
  | k + 1 => by dsimp only [gfPow]; rw [one_gfMul, gfPow_one_all k]

private theorem evalHigherAt_zero : ∀ (cs : List Gf128) (k : Nat),
    evalHigherAt cs (k + 1) 0#128 = 0#128
  | [], _ => rfl
  | c :: cs, k => by
    dsimp only [evalHigherAt]
    rw [gfPow_zero_succ k, gfMul_zero_right, BitVec.zero_xor, evalHigherAt_zero cs (k + 1)]

private theorem evalHigherAt_one : ∀ (cs : List Gf128) (k : Nat),
    evalHigherAt cs k 1#128 = xorList cs
  | [], _ => rfl
  | c :: cs, k => by
    dsimp only [evalHigherAt, xorList]
    rw [gfPow_one_all k, gfMul_one, evalHigherAt_one cs (k + 1)]

/-- **Theorem (`RoundPoly` Omitted-`c_1` Sum Identity, `sumcheck.rs:35-52`)**:
    In characteristic 2, reconstructing `c_1 = claim ⊕ ∑_{k ≥ 2} c_k` guarantees
    `p(0) ⊕ p(1) = claim` unconditionally for EVERY `RoundPoly` and `claim`! -/
theorem roundPoly_eval0_xor_eval1_eq_claim (rp : RoundPoly) (claim : Gf128) :
    roundPolyEval rp claim 0#128 ^^^ roundPolyEval rp claim 1#128 = claim := by
  unfold roundPolyEval roundPolyC1
  rw [gfMul_zero_right, gfMul_one, evalHigherAt_zero rp.higher 1, evalHigherAt_one rp.higher 2]
  apply BitVec.eq_of_getLsbD_eq
  intro i _
  simp only [BitVec.getLsbD_xor, BitVec.getLsbD_zero]
  cases rp.c0.getLsbD i <;> cases claim.getLsbD i <;> cases (xorList rp.higher).getLsbD i <;> rfl

/-- **Constructive Schwartz–Zippel Degree-1 Bound over `Gf128`**:
    A degree-1 polynomial `c0 + c1 * x` vanishing at 2 distinct points `r1 ≠ r2` is identically 0! -/
theorem deg1_at_most_one_root {c0 c1 r1 r2 : Gf128} (hne : r1 ≠ r2)
    (h1 : c0 ^^^ gfMul c1 r1 = 0#128)
    (h2 : c0 ^^^ gfMul c1 r2 = 0#128) :
    c0 = 0#128 ∧ c1 = 0#128 := by
  have hdiff : gfMul c1 (r1 ^^^ r2) = 0#128 := by
    rw [gfMul_xor_right]
    have hx : (c0 ^^^ gfMul c1 r1) ^^^ (c0 ^^^ gfMul c1 r2) = 0#128 := by
      rw [h1, h2]; rfl
    have hrearr : (c0 ^^^ gfMul c1 r1) ^^^ (c0 ^^^ gfMul c1 r2) =
        gfMul c1 r1 ^^^ gfMul c1 r2 := by
      apply BitVec.eq_of_getLsbD_eq; intro i _; simp only [BitVec.getLsbD_xor]
      cases c0.getLsbD i <;> cases (gfMul c1 r1).getLsbD i <;> cases (gfMul c1 r2).getLsbD i <;> rfl
    rw [← hrearr, hx]
  have hr_ne : r1 ^^^ r2 ≠ 0#128 := by
    intro hz
    apply hne
    calc r1 = r1 ^^^ 0#128 := BitVec.xor_zero.symm
      _ = r1 ^^^ (r1 ^^^ r2) := by rw [hz]
      _ = r2 := by rw [← BitVec.xor_assoc, BitVec.xor_self, BitVec.zero_xor]
  have hc1 : c1 = 0#128 := by
    cases (gfMul_eq_zero_iff c1 (r1 ^^^ r2)).mp hdiff with
    | inl h => exact h
    | inr h => exact absurd h hr_ne
  have hc0 : c0 = 0#128 := by
    rw [hc1, gfMul_zero_left, BitVec.xor_zero] at h1
    exact h1
  exact ⟨hc0, hc1⟩

private theorem xor_eq_zero_iff_eq (a b : Gf128) : (a ^^^ b = 0#128) ↔ a = b := by
  constructor
  · intro h
    calc a = a ^^^ 0#128 := BitVec.xor_zero.symm
      _ = a ^^^ (a ^^^ b) := by rw [h]
      _ = b := by rw [← BitVec.xor_assoc, BitVec.xor_self, BitVec.zero_xor]
  · intro h; subst h; exact BitVec.xor_self

/-- **Constructive Schwartz–Zippel Degree-2 Bound over `Gf128`**:
    A degree-2 polynomial `c0 + c1*x + c2*x^2` vanishing at 3 distinct points in `Gf128` is identically 0! -/
theorem deg2_at_most_two_roots {c0 c1 c2 r1 r2 r3 : Gf128}
    (h12 : r1 ≠ r2) (h13 : r1 ≠ r3) (h23 : r2 ≠ r3)
    (hr1 : c0 ^^^ gfMul c1 r1 ^^^ gfMul c2 (gfMul r1 r1) = 0#128)
    (hr2 : c0 ^^^ gfMul c1 r2 ^^^ gfMul c2 (gfMul r2 r2) = 0#128)
    (hr3 : c0 ^^^ gfMul c1 r3 ^^^ gfMul c2 (gfMul r3 r3) = 0#128) :
    c0 = 0#128 ∧ c1 = 0#128 ∧ c2 = 0#128 := by
  -- Factor `P(x) ^ P(r1) = (x ^ r1) * (c1 ^ c2 * (x ^ r1))`!
  have hfac : ∀ x : Gf128,
      (c0 ^^^ gfMul c1 x ^^^ gfMul c2 (gfMul x x)) ^^^
      (c0 ^^^ gfMul c1 r1 ^^^ gfMul c2 (gfMul r1 r1)) =
      gfMul (x ^^^ r1) ((c1 ^^^ gfMul c2 r1) ^^^ gfMul c2 x) := by
    intro x
    have hsq : gfMul x x ^^^ gfMul r1 r1 = gfMul (x ^^^ r1) (x ^^^ r1) := by
      change gfSquare x ^^^ gfSquare r1 = gfSquare (x ^^^ r1)
      exact (gfSquare_xor x r1).symm
    have hmul : gfMul (x ^^^ r1) ((c1 ^^^ gfMul c2 r1) ^^^ gfMul c2 x) =
        gfMul c1 (x ^^^ r1) ^^^ gfMul c2 (gfMul (x ^^^ r1) (x ^^^ r1)) := by
      have hlin : (c1 ^^^ gfMul c2 r1) ^^^ gfMul c2 x = c1 ^^^ gfMul c2 (x ^^^ r1) := by
        rw [gfMul_xor_right, gfMul_comm c2 x, gfMul_comm c2 r1]
        apply BitVec.eq_of_getLsbD_eq; intro i _; simp only [BitVec.getLsbD_xor]
        cases c1.getLsbD i <;> cases (gfMul x c2).getLsbD i <;> cases (gfMul r1 c2).getLsbD i <;> rfl
      rw [hlin, gfMul_xor_right, gfMul_comm (x ^^^ r1) c1,
          ← gfMul_assoc (x ^^^ r1) c2 (x ^^^ r1), gfMul_comm (x ^^^ r1) c2, gfMul_assoc]
    rw [hmul, ← hsq, gfMul_xor_right, gfMul_xor_right]
    apply BitVec.eq_of_getLsbD_eq; intro i _; simp only [BitVec.getLsbD_xor]
    cases c0.getLsbD i <;> cases (gfMul c1 x).getLsbD i <;> cases (gfMul c1 r1).getLsbD i <;>
      cases (gfMul c2 (gfMul x x)).getLsbD i <;> cases (gfMul c2 (gfMul r1 r1)).getLsbD i <;> rfl
  have hq2 : (c1 ^^^ gfMul c2 r1) ^^^ gfMul c2 r2 = 0#128 := by
    have hf2 := hfac r2
    rw [hr2, hr1, BitVec.xor_self] at hf2
    have hne : r2 ^^^ r1 ≠ 0#128 := fun hz => h12 ((xor_eq_zero_iff_eq r2 r1).mp hz).symm
    cases (gfMul_eq_zero_iff _ _).mp hf2.symm with
    | inl h => exact absurd h hne
    | inr h => exact h
  have hq3 : (c1 ^^^ gfMul c2 r1) ^^^ gfMul c2 r3 = 0#128 := by
    have hf3 := hfac r3
    rw [hr3, hr1, BitVec.xor_self] at hf3
    have hne : r3 ^^^ r1 ≠ 0#128 := fun hz => h13 ((xor_eq_zero_iff_eq r3 r1).mp hz).symm
    cases (gfMul_eq_zero_iff _ _).mp hf3.symm with
    | inl h => exact absurd h hne
    | inr h => exact h
  rcases deg1_at_most_one_root h23 hq2 hq3 with ⟨hc1_part, hc2⟩
  have hc1 : c1 = 0#128 := by
    rw [hc2, gfMul_zero_left, BitVec.xor_zero] at hc1_part
    exact hc1_part
  have hc0 : c0 = 0#128 := by
    rw [hc1, hc2, gfMul_zero_left, gfMul_zero_left, BitVec.xor_zero, BitVec.xor_zero] at hr1
    exact hr1
  exact ⟨hc0, hc1, hc2⟩

/-- **Constructive Schwartz–Zippel Degree-3 Bound over `Gf128`**:
    A degree-3 polynomial `c0 + c1*x + c2*x^2 + c3*x^3` (covering Gruen degree-3 Spartan/Shout
    sumcheck rounds!) vanishing at 4 distinct points in `Gf128` is identically 0! -/
theorem deg3_at_most_three_roots {c0 c1 c2 c3 r1 r2 r3 r4 : Gf128}
    (h12 : r1 ≠ r2) (h13 : r1 ≠ r3) (h14 : r1 ≠ r4)
    (h23 : r2 ≠ r3) (h24 : r2 ≠ r4) (h34 : r3 ≠ r4)
    (hr1 : c0 ^^^ gfMul c1 r1 ^^^ gfMul c2 (gfMul r1 r1) ^^^ gfMul c3 (gfMul r1 (gfMul r1 r1)) = 0#128)
    (hr2 : c0 ^^^ gfMul c1 r2 ^^^ gfMul c2 (gfMul r2 r2) ^^^ gfMul c3 (gfMul r2 (gfMul r2 r2)) = 0#128)
    (hr3 : c0 ^^^ gfMul c1 r3 ^^^ gfMul c2 (gfMul r3 r3) ^^^ gfMul c3 (gfMul r3 (gfMul r3 r3)) = 0#128)
    (hr4 : c0 ^^^ gfMul c1 r4 ^^^ gfMul c2 (gfMul r4 r4) ^^^ gfMul c3 (gfMul r4 (gfMul r4 r4)) = 0#128) :
    c0 = 0#128 ∧ c1 = 0#128 ∧ c2 = 0#128 ∧ c3 = 0#128 := by
  let d0 := c1 ^^^ gfMul c2 r1 ^^^ gfMul c3 (gfMul r1 r1)
  let d1 := c2 ^^^ gfMul c3 r1
  -- In char 2, `(x ^ r1) * (d0 ^ d1 * x ^ c3 * x^2) = P(x) ^ P(r1)`!
  have hfac : ∀ x : Gf128,
      (c0 ^^^ gfMul c1 x ^^^ gfMul c2 (gfMul x x) ^^^ gfMul c3 (gfMul x (gfMul x x))) ^^^
      (c0 ^^^ gfMul c1 r1 ^^^ gfMul c2 (gfMul r1 r1) ^^^ gfMul c3 (gfMul r1 (gfMul r1 r1))) =
      gfMul (x ^^^ r1) (d0 ^^^ gfMul d1 x ^^^ gfMul c3 (gfMul x x)) := by
    intro x
    dsimp only [d0, d1]
    rw [gfMul_xor_right, gfMul_xor_right, gfMul_xor_left, gfMul_xor_left]
    simp only [gfMul_xor_left, gfMul_xor_right]
    -- Align every monomial via commutativity & associativity of `gfMul`
    have hx_c1 : gfMul x c1 = gfMul c1 x := gfMul_comm x c1
    have hr_c1 : gfMul r1 c1 = gfMul c1 r1 := gfMul_comm r1 c1
    have hx_c2r : gfMul x (gfMul c2 r1) = gfMul c2 (gfMul r1 x) := by
      rw [← gfMul_assoc, gfMul_comm x c2, gfMul_assoc, gfMul_comm x r1]
    have hr_c2r : gfMul r1 (gfMul c2 r1) = gfMul c2 (gfMul r1 r1) := by
      rw [← gfMul_assoc, gfMul_comm r1 c2, gfMul_assoc]
    have hx_c3rr : gfMul x (gfMul c3 (gfMul r1 r1)) = gfMul c3 (gfMul x (gfMul r1 r1)) := by
      rw [← gfMul_assoc, gfMul_comm x c3, gfMul_assoc]
    have hr_c3rr : gfMul r1 (gfMul c3 (gfMul r1 r1)) = gfMul c3 (gfMul r1 (gfMul r1 r1)) := by
      rw [← gfMul_assoc, gfMul_comm r1 c3, gfMul_assoc]
    have hx_c2x : gfMul x (gfMul c2 x) = gfMul c2 (gfMul x x) := by
      rw [← gfMul_assoc, gfMul_comm x c2, gfMul_assoc]
    have hr_c2x : gfMul r1 (gfMul c2 x) = gfMul c2 (gfMul r1 x) := by
      rw [← gfMul_assoc, gfMul_comm r1 c2, gfMul_assoc]
    have hx_c3rx : gfMul x (gfMul (gfMul c3 r1) x) = gfMul c3 (gfMul r1 (gfMul x x)) := by
      rw [gfMul_assoc c3 r1 x, ← gfMul_assoc x c3 (gfMul r1 x), gfMul_comm x c3,
          gfMul_assoc c3 x (gfMul r1 x), ← gfMul_assoc x r1 x, gfMul_comm x r1, gfMul_assoc r1 x x]
    have hr_c3rx : gfMul r1 (gfMul (gfMul c3 r1) x) = gfMul c3 (gfMul x (gfMul r1 r1)) := by
      rw [gfMul_comm (gfMul c3 r1) x, ← gfMul_assoc r1 x (gfMul c3 r1),
          gfMul_comm (gfMul r1 x) (gfMul c3 r1), gfMul_assoc c3 r1 (gfMul r1 x),
          ← gfMul_assoc r1 r1 x, gfMul_comm (gfMul r1 r1) x]
    have hx_c3xx : gfMul x (gfMul c3 (gfMul x x)) = gfMul c3 (gfMul x (gfMul x x)) := by
      rw [← gfMul_assoc, gfMul_comm x c3, gfMul_assoc]
    have hr_c3xx : gfMul r1 (gfMul c3 (gfMul x x)) = gfMul c3 (gfMul r1 (gfMul x x)) := by
      rw [← gfMul_assoc, gfMul_comm r1 c3, gfMul_assoc]
    rw [hx_c1, hr_c1, hx_c2r, hr_c2r, hx_c3rr, hr_c3rr, hx_c2x, hr_c2x,
        hx_c3rx, hr_c3rx, hx_c3xx, hr_c3xx]
    apply BitVec.eq_of_getLsbD_eq; intro i _; simp only [BitVec.getLsbD_xor]
    cases c0.getLsbD i <;>
      cases (gfMul c1 x).getLsbD i <;> cases (gfMul c1 r1).getLsbD i <;>
      cases (gfMul c2 (gfMul x x)).getLsbD i <;> cases (gfMul c2 (gfMul r1 r1)).getLsbD i <;>
      cases (gfMul c2 (gfMul r1 x)).getLsbD i <;>
      cases (gfMul c3 (gfMul x (gfMul x x))).getLsbD i <;>
      cases (gfMul c3 (gfMul r1 (gfMul r1 r1))).getLsbD i <;>
      cases (gfMul c3 (gfMul x (gfMul r1 r1))).getLsbD i <;>
      cases (gfMul c3 (gfMul r1 (gfMul x x))).getLsbD i <;> rfl
  have hq : ∀ x, x ≠ r1 →
      c0 ^^^ gfMul c1 x ^^^ gfMul c2 (gfMul x x) ^^^ gfMul c3 (gfMul x (gfMul x x)) = 0#128 →
      d0 ^^^ gfMul d1 x ^^^ gfMul c3 (gfMul x x) = 0#128 := by
    intro x hne hx0
    have hf := hfac x
    rw [hx0, hr1, BitVec.xor_self] at hf
    have hxr_ne : x ^^^ r1 ≠ 0#128 := fun hz => hne ((xor_eq_zero_iff_eq x r1).mp hz)
    cases (gfMul_eq_zero_iff _ _).mp hf.symm with
    | inl h => exact absurd h hxr_ne
    | inr h => exact h
  rcases deg2_at_most_two_roots h23 h24 h34
    (hq r2 h12.symm hr2) (hq r3 h13.symm hr3) (hq r4 h14.symm hr4) with ⟨hd0, hd1, hc3⟩
  have hc2 : c2 = 0#128 := by
    dsimp only [d1] at hd1
    rw [hc3, gfMul_zero_left, BitVec.xor_zero] at hd1
    exact hd1
  have hc1 : c1 = 0#128 := by
    dsimp only [d0] at hd0
    rw [hc2, hc3, gfMul_zero_left, gfMul_zero_left, BitVec.xor_zero, BitVec.xor_zero] at hd0
    exact hd0
  have hc0 : c0 = 0#128 := by
    rw [hc1, hc2, hc3, gfMul_zero_left, gfMul_zero_left, gfMul_zero_left,
        BitVec.xor_zero, BitVec.xor_zero, BitVec.xor_zero] at hr1
    exact hr1
  exact ⟨hc0, hc1, hc2, hc3⟩

/-! ## 4. Ligerito Query + 22-Bit PoW Classical & Grover Post-Quantum Soundness (`ligerito.rs`) -/

def ligeritoQueries : Nat := 145
def ligeritoPowBits : Nat := 22
def ligeritoGroverPowBits : Nat := 11

set_option exponentiation.threshold 2000 in
set_option maxRecDepth 20000 in
/-- **Classical Query + PoW Soundness Bound (`ligerito.rs:34-55`)**:
    `(9/16)^145 * 2^(-22) < 2^(-142)` (`> 142` bits classical soundness)! -/
theorem ligerito_classical_142bit_soundness :
    (9 ^ ligeritoQueries) * (2 ^ 142) < 2 ^ (4 * ligeritoQueries + ligeritoPowBits) := by
  decide

set_option exponentiation.threshold 2000 in
set_option maxRecDepth 20000 in
/-- **Strict Grover Post-Quantum Query + PoW Soundness Bound**:
    Under Grover's quadratic PoW speedup (`22 / 2 = 11` effective PQ PoW bits),
    `(9/16)^145 * 2^(-11) < 2^(-131) ≤ 2^(-128)` (`> 131 ≥ 128` bits Grover PQ soundness)! -/
theorem ligerito_grover_pq_128bit_soundness :
    (9 ^ ligeritoQueries) * (2 ^ 131) < 2 ^ (4 * ligeritoQueries + ligeritoGroverPowBits) ∧
    (9 ^ ligeritoQueries) * (2 ^ 128) < 2 ^ (4 * ligeritoQueries + ligeritoGroverPowBits) := by
  decide

/-! ## 5. 120-Bit Honest-Verifier Zero-Knowledge (`Char2MaskPoly`, `BlindedProductProof`, `ZkSmallVectorPcs`) -/

/-- Univariate polynomial evaluation `c_0 + c_1*t + ...` over `Gf128`. -/
def evalUnivar : List Gf128 → Gf128 → Gf128
  | [], _ => 0#128
  | c :: cs, t => c ^^^ gfMul t (evalUnivar cs t)

def univarPairSum : List Gf128 → Gf128
  | [] => 0#128
  | _ :: cs => xorList cs

theorem evalUnivar_zero_xor_one (coeffs : List Gf128) :
    evalUnivar coeffs 0#128 ^^^ evalUnivar coeffs 1#128 = univarPairSum coeffs := by
  cases coeffs with
  | nil => rfl
  | cons c0 cs =>
    dsimp only [evalUnivar, univarPairSum]
    rw [gfMul_zero_left, BitVec.xor_zero, one_gfMul]
    have h1 : ∀ l : List Gf128, evalUnivar l 1#128 = xorList l := by
      intro l; induction l with
      | nil => rfl
      | cons a as ih => dsimp only [evalUnivar, xorList]; rw [one_gfMul, ih]
    rw [h1 cs, ← BitVec.xor_assoc, BitVec.xor_self, BitVec.zero_xor]

/-- Exact recursive evaluation of `Char2MaskPoly` (`zk_sumcheck.rs:115-128`):
    `acc_{k+1} = (1 + r_k) * acc_k + g_k(r_k)`. -/
def evalChar2MaskAux (acc : Gf128) : List (List Gf128) → List Gf128 → Gf128
  | [], _ => acc
  | _, [] => acc
  | g :: gs, r :: rs =>
    let nextAcc := gfMul (1#128 ^^^ r) acc ^^^ evalUnivar g r
    evalChar2MaskAux nextAcc gs rs

/-- Hypercube sum over all `2^m` Boolean assignments to the remaining `m` variables. -/
def hypercubeSumMask (acc : Gf128) : List (List Gf128) → Gf128
  | [] => acc
  | g :: gs =>
    hypercubeSumMask (gfMul (1#128 ^^^ 0#128) acc ^^^ evalUnivar g 0#128) gs ^^^
    hypercubeSumMask (gfMul (1#128 ^^^ 1#128) acc ^^^ evalUnivar g 1#128) gs

private theorem hypercubeSumMask_linear :
    ∀ (gs : List (List Gf128)) (acc1 acc2 : Gf128),
      hypercubeSumMask (acc1 ^^^ acc2) gs =
        hypercubeSumMask acc1 gs ^^^ hypercubeSumMask acc2 gs ^^^
        (match gs with | [] => 0#128 | g :: rest => hypercubeSumMask 0#128 (g :: rest)) := by
  intro gs
  induction gs with
  | nil =>
    intro acc1 acc2
    simp [hypercubeSumMask]
  | cons g rest ih =>
    intro acc1 acc2
    dsimp only [hypercubeSumMask]
    simp only [BitVec.xor_zero, BitVec.xor_self, one_gfMul, gfMul_zero_left, BitVec.zero_xor]
    -- At `r = 0`: `acc1 ^ acc2 ^ g(0)`; at `r = 1`: `g(1)` (independent of `acc`!)
    rw [ih (acc1 ^^^ acc2) (evalUnivar g 0#128),
        ih acc1 (evalUnivar g 0#128),
        ih acc2 (evalUnivar g 0#128),
        ih acc1 acc2]
    cases rest with
    | nil =>
      dsimp only [hypercubeSumMask]
      apply BitVec.eq_of_getLsbD_eq; intro i _; simp only [BitVec.getLsbD_xor, BitVec.getLsbD_zero]
      cases acc1.getLsbD i <;> cases acc2.getLsbD i <;>
        cases (evalUnivar g 0#128).getLsbD i <;> cases (evalUnivar g 1#128).getLsbD i <;> rfl
    | cons g2 rest2 =>
      let C := hypercubeSumMask 0#128 (g2 :: rest2)
      let H0 := hypercubeSumMask (evalUnivar g 0#128) (g2 :: rest2)
      let H1 := hypercubeSumMask (evalUnivar g 1#128) (g2 :: rest2)
      let A1 := hypercubeSumMask acc1 (g2 :: rest2)
      let A2 := hypercubeSumMask acc2 (g2 :: rest2)
      change ((A1 ^^^ A2 ^^^ C ^^^ H0 ^^^ C) ^^^ H1) =
        ((A1 ^^^ H0 ^^^ C) ^^^ H1) ^^^ ((A2 ^^^ H0 ^^^ C) ^^^ H1) ^^^ (H0 ^^^ H1)
      apply BitVec.eq_of_getLsbD_eq; intro i _; simp only [BitVec.getLsbD_xor]
      cases A1.getLsbD i <;> cases A2.getLsbD i <;> cases C.getLsbD i <;>
        cases H0.getLsbD i <;> cases H1.getLsbD i <;> rfl

/-- **Theorem (`Char2MaskPoly::total_sum` Exactness, `zk_sumcheck.rs:88-95`)**:
    Because `(1 + x_k)` vanishes at `x_k = 1` and equals `1` at `x_k = 0`, for EVERY `acc` and
    non-empty `g :: gs`, `hypercubeSumMask acc (g :: gs) = acc ⊕ univarPairSum g`!
    In particular, at `acc = 0`, the `n`-variable hypercube sum equals `univarPairSum g_0`! -/
theorem char2MaskPoly_hypercube_sum_eq :
    ∀ (gs : List (List Gf128)) (g : List Gf128) (acc : Gf128),
      hypercubeSumMask acc (g :: gs) = acc ^^^ univarPairSum g
  | [], g, acc => by
    dsimp only [hypercubeSumMask]
    simp only [BitVec.xor_zero, BitVec.xor_self, one_gfMul, gfMul_zero_left, BitVec.zero_xor]
    rw [BitVec.xor_assoc, evalUnivar_zero_xor_one]
  | g2 :: rest, g, acc => by
    have hstep : hypercubeSumMask acc (g :: g2 :: rest) =
        hypercubeSumMask (gfMul (1#128 ^^^ 0#128) acc ^^^ evalUnivar g 0#128) (g2 :: rest) ^^^
        hypercubeSumMask (gfMul (1#128 ^^^ 1#128) acc ^^^ evalUnivar g 1#128) (g2 :: rest) := rfl
    rw [hstep]
    simp only [BitVec.xor_zero, BitVec.xor_self, one_gfMul, gfMul_zero_left, BitVec.zero_xor]
    rw [char2MaskPoly_hypercube_sum_eq rest g2 (acc ^^^ evalUnivar g 0#128),
        char2MaskPoly_hypercube_sum_eq rest g2 (evalUnivar g 1#128)]
    have hrearr :
        ((acc ^^^ evalUnivar g 0#128) ^^^ univarPairSum g2) ^^^
        (evalUnivar g 1#128 ^^^ univarPairSum g2) =
        acc ^^^ (evalUnivar g 0#128 ^^^ evalUnivar g 1#128) := by
      apply BitVec.eq_of_getLsbD_eq; intro i _; simp only [BitVec.getLsbD_xor]
      cases acc.getLsbD i <;> cases (evalUnivar g 0#128).getLsbD i <;>
        cases (evalUnivar g 1#128).getLsbD i <;> cases (univarPairSum g2).getLsbD i <;> rfl
    rw [hrearr, evalUnivar_zero_xor_one]

theorem char2MaskPoly_total_sum (g0 : List Gf128) (gs : List (List Gf128)) :
    hypercubeSumMask 0#128 (g0 :: gs) = univarPairSum g0 := by
  rw [char2MaskPoly_hypercube_sum_eq gs g0 0#128, BitVec.zero_xor]

/-- **Theorem (Masked Sumcheck Round Wire Uniformity)**:
    For ANY nonzero challenge `ρ ≠ 0#128` and ANY underlying witness round coefficient `w_c`,
    the masked round wire `w_c ⊕ ρ * m_c` is a two-sided bijection in `m_c : Gf128`! -/
def maskScalar (w rho m : Gf128) : Gf128 := w ^^^ gfMul rho m
def unmaskScalar (w rho sent : Gf128) : Gf128 := gfMul (gfInv rho) (sent ^^^ w)

theorem maskScalar_bijection (w rho : Gf128) (hrho : rho ≠ 0#128) :
    (∀ m, unmaskScalar w rho (maskScalar w rho m) = m) ∧
    (∀ sent, maskScalar w rho (unmaskScalar w rho sent) = sent) := by
  refine ⟨?_, ?_⟩
  · intro m
    unfold maskScalar unmaskScalar
    have hcancel : (w ^^^ gfMul rho m) ^^^ w = gfMul rho m := by
      rw [BitVec.xor_comm, ← BitVec.xor_assoc, BitVec.xor_self, BitVec.zero_xor]
    rw [hcancel, ← gfMul_assoc, gfInv_gfMul rho hrho, one_gfMul]
  · intro sent
    unfold maskScalar unmaskScalar
    rw [← gfMul_assoc, gfMul_gfInv rho hrho, one_gfMul]
    calc w ^^^ (sent ^^^ w)
      _ = sent ^^^ (w ^^^ w) := by rw [BitVec.xor_comm w (sent ^^^ w), BitVec.xor_assoc]
      _ = sent := by rw [BitVec.xor_self, BitVec.xor_zero]

/-! ### `BlindedProductProof` Completeness, Soundness & Perfect HVZK (`zk_sumcheck.rs:1205-1350`) -/

structure BlindedProductView where
  a_blind : Gf128
  b_blind : Gf128
  c_blind : Gf128
  z : Gf128
  deriving DecidableEq

/-- The 3 `ZkSmallVectorPcs` linear claims emitted by `append_blinded_product_claims`
    against the 6 committed slots `[m_a, m_b, m_ab, s_a, s_ab, m_c]`. -/
def blindedProductLinearClaimsHold
    (m_a m_b m_ab s_a s_ab m_c : Gf128)
    (view : BlindedProductView) (target e : Gf128) : Prop :=
  -- Claim 1: e * m_a + s_a == z
  (gfMul e m_a ^^^ s_a = view.z) ∧
  -- Claim 2: z * m_b + e * m_ab + s_ab == 0
  (gfMul view.z m_b ^^^ gfMul e m_ab ^^^ s_ab = 0#128) ∧
  -- Claim 3: b_blind * m_a + a_blind * m_b + m_ab + m_c == a_blind * b_blind + c_blind + target
  (gfMul view.b_blind m_a ^^^ gfMul view.a_blind m_b ^^^ m_ab ^^^ m_c =
    gfMul view.a_blind view.b_blind ^^^ view.c_blind ^^^ target)

/-- **Theorem (`BlindedProductProof` Completeness)**:
    For ANY `a, b, c, target` with `a * b + c = target`, honest masks `[m_a, m_b, m_a*m_b, s_a, s_a*m_b, m_c]`
    satisfy all 3 linear claims for EVERY challenge `e`! -/
theorem blindedProduct_completeness (a b c target m_a m_b s_a m_c e : Gf128)
    (hrel : gfMul a b ^^^ c = target) :
    let view : BlindedProductView := {
      a_blind := a ^^^ m_a
      b_blind := b ^^^ m_b
      c_blind := c ^^^ m_c
      z := s_a ^^^ gfMul e m_a
    }
    blindedProductLinearClaimsHold m_a m_b (gfMul m_a m_b) s_a (gfMul s_a m_b) m_c view target e := by
  intro view
  refine ⟨?_, ?_, ?_⟩
  · dsimp only [view]; exact BitVec.xor_comm _ _
  · dsimp only [view]
    rw [gfMul_xor_left, gfMul_assoc e m_a m_b]
    apply BitVec.eq_of_getLsbD_eq; intro i _; simp only [BitVec.getLsbD_xor, BitVec.getLsbD_zero]
    cases (gfMul s_a m_b).getLsbD i <;> cases (gfMul e (gfMul m_a m_b)).getLsbD i <;> rfl
  · dsimp only [view]
    rw [← hrel]
    simp only [gfMul_xor_left, gfMul_xor_right]
    rw [gfMul_comm b m_a, gfMul_comm m_b m_a]
    apply BitVec.eq_of_getLsbD_eq; intro i _; simp only [BitVec.getLsbD_xor]
    cases (gfMul a b).getLsbD i <;> cases (gfMul a m_b).getLsbD i <;>
      cases (gfMul m_a b).getLsbD i <;> cases (gfMul m_a m_b).getLsbD i <;>
      cases c.getLsbD i <;> cases m_c.getLsbD i <;> rfl

/-- **Theorem (`BlindedProductProof` Exact `1 / (2^128 - 1)` Soundness)**:
    Let `a := a_blind ⊕ m_a`, `b := b_blind ⊕ m_b`, `c := c_blind ⊕ m_c`.
    If `a * b ⊕ c ≠ target` (dishonest multiplication claim!), then for ANY committed 6-slot
    vector `[m_a, m_b, m_ab, s_a, s_ab, m_c]` and ANY `(a_blind, b_blind, c_blind)`,
    there is **AT MOST ONE** challenge `e : Gf128` for which ANY `z` satisfies the 3 claims! -/
theorem blindedProduct_soundness_at_most_one_challenge
    (m_a m_b m_ab s_a s_ab m_c a_blind b_blind c_blind target e1 e2 z1 z2 : Gf128)
    (hbad : gfMul (a_blind ^^^ m_a) (b_blind ^^^ m_b) ^^^ (c_blind ^^^ m_c) ≠ target)
    (hc1 : blindedProductLinearClaimsHold m_a m_b m_ab s_a s_ab m_c
      ⟨a_blind, b_blind, c_blind, z1⟩ target e1)
    (hc2 : blindedProductLinearClaimsHold m_a m_b m_ab s_a s_ab m_c
      ⟨a_blind, b_blind, c_blind, z2⟩ target e2) :
    e1 = e2 := by
  rcases hc1 with ⟨hz1, hsac1, hrel1⟩
  rcases hc2 with ⟨hz2, hsac2, _⟩
  dsimp only at hz1 hsac1 hrel1 hz2 hsac2
  -- First prove `m_ab ≠ gfMul m_a m_b` (otherwise `a * b ^ c = target` would hold!)
  have hmab_ne : gfMul m_a m_b ^^^ m_ab ≠ 0#128 := by
    intro hzero
    have hmab_eq : m_ab = gfMul m_a m_b := ((xor_eq_zero_iff_eq _ _).mp hzero).symm
    apply hbad
    have htarget : target = gfMul (a_blind ^^^ m_a) (b_blind ^^^ m_b) ^^^ (c_blind ^^^ m_c) := by
      have h3 := hrel1
      rw [hmab_eq] at h3
      have hsolve : ∀ u v t : Gf128, u = v ^^^ t → t = u ^^^ v := by
        intro u v t huv; subst huv
        rw [BitVec.xor_comm (v ^^^ t) v, ← BitVec.xor_assoc, BitVec.xor_self, BitVec.zero_xor]
      have ht := hsolve _ (gfMul a_blind b_blind ^^^ c_blind) target h3
      rw [ht]
      simp only [gfMul_xor_left, gfMul_xor_right]
      rw [gfMul_comm m_a b_blind]
      apply BitVec.eq_of_getLsbD_eq; intro i _; simp only [BitVec.getLsbD_xor]
      cases (gfMul a_blind b_blind).getLsbD i <;> cases (gfMul a_blind m_b).getLsbD i <;>
        cases (gfMul b_blind m_a).getLsbD i <;> cases (gfMul m_a m_b).getLsbD i <;>
        cases c_blind.getLsbD i <;> cases m_c.getLsbD i <;> rfl
    exact htarget.symm
  -- Substitute `z1` and `z2` into Claim 2: `e * (m_a * m_b ^ m_ab) = s_a * m_b ^ s_ab`!
  have heq_e : ∀ e z : Gf128,
      gfMul e m_a ^^^ s_a = z →
      gfMul z m_b ^^^ gfMul e m_ab ^^^ s_ab = 0#128 →
      gfMul (gfMul m_a m_b ^^^ m_ab) e = gfMul s_a m_b ^^^ s_ab := by
    intro e z hz hsac
    rw [← hz, gfMul_xor_left, gfMul_assoc e m_a m_b] at hsac
    have hrearr : (gfMul e (gfMul m_a m_b) ^^^ gfMul s_a m_b ^^^ gfMul e m_ab ^^^ s_ab) =
        gfMul (gfMul m_a m_b ^^^ m_ab) e ^^^ (gfMul s_a m_b ^^^ s_ab) := by
      rw [gfMul_xor_left, gfMul_comm (gfMul m_a m_b) e, gfMul_comm m_ab e]
      apply BitVec.eq_of_getLsbD_eq; intro i _; simp only [BitVec.getLsbD_xor]
      cases (gfMul e (gfMul m_a m_b)).getLsbD i <;> cases (gfMul s_a m_b).getLsbD i <;>
        cases (gfMul e m_ab).getLsbD i <;> cases s_ab.getLsbD i <;> rfl
    rw [hrearr] at hsac
    exact (xor_eq_zero_iff_eq _ _).mp hsac
  have h1 := heq_e e1 z1 hz1 hsac1
  have h2 := heq_e e2 z2 hz2 hsac2
  exact gfMul_cancel_left hmab_ne (h1.trans h2.symm)

/-- **Theorem (`BlindedProductProof` Perfect Statistical HVZK Bijection)**:
    For ANY private witness `(a, b, c)` and ANY challenge `e`, the mapping from the 4 random masks
    `(m_a, m_b, s_a, m_c)` to the verifier's view `(a_blind, b_blind, c_blind, z)` is an
    EXACT two-sided bijection on `Gf128^4` (so `(a_blind, b_blind, c_blind, z)` is uniformly
    distributed on `Gf128^4` and 100% independent of `(a, b, c)`)! -/
def blindedProductMaskToView (a b c e : Gf128) (masks : Gf128 × Gf128 × Gf128 × Gf128) :
    BlindedProductView :=
  let (m_a, m_b, s_a, m_c) := masks
  { a_blind := a ^^^ m_a
    b_blind := b ^^^ m_b
    c_blind := c ^^^ m_c
    z := s_a ^^^ gfMul e m_a }

def blindedProductViewToMask (a b c e : Gf128) (view : BlindedProductView) :
    Gf128 × Gf128 × Gf128 × Gf128 :=
  let m_a := a ^^^ view.a_blind
  let m_b := b ^^^ view.b_blind
  let m_c := c ^^^ view.c_blind
  let s_a := view.z ^^^ gfMul e m_a
  (m_a, m_b, s_a, m_c)

theorem blindedProduct_hvzk_bijection (a b c e : Gf128) :
    (∀ m, blindedProductViewToMask a b c e (blindedProductMaskToView a b c e m) = m) ∧
    (∀ v, blindedProductMaskToView a b c e (blindedProductViewToMask a b c e v) = v) := by
  have hcancel : ∀ x y : Gf128, x ^^^ (x ^^^ y) = y := by
    intro x y; rw [← BitVec.xor_assoc, BitVec.xor_self, BitVec.zero_xor]
  have hcancel2 : ∀ x y : Gf128, (x ^^^ y) ^^^ y = x := by
    intro x y; rw [BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero]
  refine ⟨?_, ?_⟩
  · rintro ⟨m_a, m_b, s_a, m_c⟩
    dsimp only [blindedProductMaskToView, blindedProductViewToMask]
    rw [hcancel a m_a, hcancel b m_b, hcancel c m_c, hcancel2 s_a (gfMul e m_a)]
  · rintro ⟨ab, bb, cb, zv⟩
    dsimp only [blindedProductMaskToView, blindedProductViewToMask]
    rw [hcancel a ab, hcancel b bb, hcancel c cb, hcancel2 zv (gfMul e (a ^^^ ab))]

/-! ### `ZkSmallVectorPcs` Dimension Safety & One-Time-Pad Opening Guard (`zk_sumcheck.rs:425-445`) -/

def zkSmallBlindLen : Nat := 256

def zkSmallDims (log_m : Nat) : Nat × Nat × Nat :=
  if log_m ≤ 11 then (9, 8, log_m - 8)
  else if log_m ≤ 13 then (10, 9, log_m - 9)
  else (11, 10, log_m - 10)

/-- **Theorem (`ZkSmallVectorPcs` Blinding Margin & Matrix Capacity)**:
    1. `ZK_SMALL_BLIND_LEN = 256 > LIGERITO_QUERIES = 145` (`111` unqueried random elements per column!),
    2. For all `log_m ∈ 9..=22`, `256 + 2^log_data ≤ 2^log_r` and `2^log_data * 2^log_k = 2^log_m`! -/
theorem zkSmallDims_sound :
    ligeritoQueries < zkSmallBlindLen ∧
    ∀ m : Fin 14,
      let log_m := m.val + 9
      let (log_r, log_data, log_k) := zkSmallDims log_m
      zkSmallBlindLen + (2 ^ log_data) ≤ (2 ^ log_r) ∧
      (2 ^ log_data) * (2 ^ log_k) = (2 ^ log_m) := by
  decide

/-- **Theorem (Necessity of `assert!(!self.opened)` in `ZkSmallVectorPcs`)**:
    Opening the SAME one-time-masked vector `m_masked_i = secret + ζ_i * u_m` at two distinct
    challenges `ζ_1 ≠ ζ_2` uniquely exposes `u_m` and `secret`! -/
theorem two_openings_expose_secret {secret u_m z1 z2 : Gf128} (hne : z1 ≠ z2) :
    let m1 := secret ^^^ gfMul z1 u_m
    let m2 := secret ^^^ gfMul z2 u_m
    let rec_u := gfMul (gfInv (z1 ^^^ z2)) (m1 ^^^ m2)
    rec_u = u_m ∧ (m1 ^^^ gfMul z1 rec_u) = secret := by
  intro m1 m2 rec_u
  have hz_ne : z1 ^^^ z2 ≠ 0#128 := fun hz => hne ((xor_eq_zero_iff_eq z1 z2).mp hz)
  have hdiff : m1 ^^^ m2 = gfMul (z1 ^^^ z2) u_m := by
    dsimp only [m1, m2]
    rw [gfMul_xor_left]
    apply BitVec.eq_of_getLsbD_eq; intro i _; simp only [BitVec.getLsbD_xor]
    cases secret.getLsbD i <;> cases (gfMul z1 u_m).getLsbD i <;> cases (gfMul z2 u_m).getLsbD i <;> rfl
  have hrec : rec_u = u_m := by
    dsimp only [rec_u]
    rw [hdiff, ← gfMul_assoc, gfInv_gfMul _ hz_ne, one_gfMul]
  refine ⟨hrec, ?_⟩
  rw [hrec]
  dsimp only [m1]
  rw [BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero]

/-! ## 6. Arbitrary-Degree Constructive Schwartz–Zippel & Quotient Univariate Skip (`sumcheck.rs`, `virtual_spartan.rs`) -/

/-- Exact synthetic division of `evalUnivar coeffs t` by `(t ⊕ r)` over `Gf128`. -/
def polyQuot (r : Gf128) : List Gf128 → List Gf128
  | [] => []
  | [_] => []
  | _ :: c1 :: cs => evalUnivar (c1 :: cs) r :: polyQuot r (c1 :: cs)

theorem polyQuot_length (r : Gf128) : ∀ (c : Gf128) (cs : List Gf128),
    (polyQuot r (c :: cs)).length = cs.length
  | _, [] => rfl
  | _, c1 :: cs => by
    change (evalUnivar (c1 :: cs) r :: polyQuot r (c1 :: cs)).length = (c1 :: cs).length
    simp only [List.length_cons]
    rw [polyQuot_length r c1 cs]

/-- **Polynomial Remainder / Factor Identity over `Gf128`**:
    For ANY polynomial `coeffs` and ANY `t, r : Gf128`,
    `evalUnivar coeffs t ⊕ evalUnivar coeffs r = (t ⊕ r) * evalUnivar (polyQuot r coeffs) t`! -/
theorem evalUnivar_xor_eq_mul_polyQuot (r : Gf128) :
    ∀ (coeffs : List Gf128) (t : Gf128),
      evalUnivar coeffs t ^^^ evalUnivar coeffs r =
        gfMul (t ^^^ r) (evalUnivar (polyQuot r coeffs) t)
  | [], t => by
    dsimp only [evalUnivar, polyQuot]
    rw [BitVec.xor_self, gfMul_zero_right]
  | [c0], t => by
    dsimp only [evalUnivar, polyQuot]
    rw [gfMul_zero_right, gfMul_zero_right, BitVec.xor_zero, BitVec.xor_self, gfMul_zero_right]
  | c :: c1 :: cs, t => by
    let tail := c1 :: cs
    have hq_def : polyQuot r (c :: tail) = evalUnivar tail r :: polyQuot r tail := rfl
    rw [hq_def]
    change (c ^^^ gfMul t (evalUnivar tail t)) ^^^ (c ^^^ gfMul r (evalUnivar tail r)) =
      gfMul (t ^^^ r) (evalUnivar tail r ^^^ gfMul t (evalUnivar (polyQuot r tail) t))
    have ih := evalUnivar_xor_eq_mul_polyQuot r tail t
    have hcancel_c :
        (c ^^^ gfMul t (evalUnivar tail t)) ^^^ (c ^^^ gfMul r (evalUnivar tail r)) =
        gfMul t (evalUnivar tail t) ^^^ gfMul r (evalUnivar tail r) := by
      apply BitVec.eq_of_getLsbD_eq; intro i _; simp only [BitVec.getLsbD_xor]
      cases c.getLsbD i <;> cases (gfMul t (evalUnivar tail t)).getLsbD i <;>
        cases (gfMul r (evalUnivar tail r)).getLsbD i <;> rfl
    rw [hcancel_c]
    rw [gfMul_xor_right, ← gfMul_assoc (t ^^^ r) t (evalUnivar (polyQuot r tail) t),
        gfMul_comm (t ^^^ r) t, gfMul_assoc t (t ^^^ r) (evalUnivar (polyQuot r tail) t),
        ← ih, gfMul_xor_left, gfMul_xor_right]
    apply BitVec.eq_of_getLsbD_eq; intro i _; simp only [BitVec.getLsbD_xor]
    cases (gfMul t (evalUnivar tail t)).getLsbD i <;>
      cases (gfMul t (evalUnivar tail r)).getLsbD i <;>
      cases (gfMul r (evalUnivar tail r)).getLsbD i <;> rfl

/-- **Arbitrary-Degree Constructive Schwartz–Zippel Theorem over `Gf128`**:
    Any polynomial `coeffs` (`deg < coeffs.length`) vanishing on `roots.length = coeffs.length`
    pairwise-distinct points in `Gf128` has ALL coefficients identically `0#128`!
    Covers Univariate-Skip degree `30` (`k_1 = 4`) & degree `14` (`k_2 = 3`), Frobenius degree `4`,
    and `AddrVirt` degree `d + 1 ≤ 9`. -/
theorem evalUnivar_allZero_of_nodup_roots :
    ∀ (coeffs roots : List Gf128),
      roots.Nodup →
      roots.length = coeffs.length →
      (∀ r ∈ roots, evalUnivar coeffs r = 0#128) →
      ∀ c ∈ coeffs, c = 0#128
  | [], [], _, _, _, _, hc => nomatch hc
  | [], _ :: _, _, hlen, _, _, _ => by simp at hlen
  | _ :: _, [], _, hlen, _, _, _ => by simp at hlen
  | c0 :: cs, r0 :: rs, hnodup, hlen, hroots, c, hc => by
    rcases List.nodup_cons.mp hnodup with ⟨hr0_not_mem, hrs_nodup⟩
    have hr0_zero : evalUnivar (c0 :: cs) r0 = 0#128 := hroots r0 List.mem_cons_self
    have hq_roots : ∀ r ∈ rs, evalUnivar (polyQuot r0 (c0 :: cs)) r = 0#128 := by
      intro r hr_mem
      have hr_ne : r ≠ r0 := fun heq => hr0_not_mem (heq ▸ hr_mem)
      have hfac := evalUnivar_xor_eq_mul_polyQuot r0 (c0 :: cs) r
      rw [hroots r (List.mem_cons_of_mem _ hr_mem), hr0_zero, BitVec.xor_self] at hfac
      have hdiff_ne : r ^^^ r0 ≠ 0#128 := fun hz => hr_ne ((xor_eq_zero_iff_eq r r0).mp hz)
      cases (gfMul_eq_zero_iff _ _).mp hfac.symm with
      | inl h => exact absurd h hdiff_ne
      | inr h => exact h
    have hq_len : rs.length = (polyQuot r0 (c0 :: cs)).length := by
      rw [polyQuot_length]; exact Nat.succ.inj hlen
    have hq_allZero := evalUnivar_allZero_of_nodup_roots
      (polyQuot r0 (c0 :: cs)) rs hrs_nodup hq_len hq_roots
    -- Recover `∀ x ∈ cs, x = 0#128` from `polyQuot r0 (c0 :: cs)` being all-zero!
    have hcs_zero : ∀ (sub : List Gf128) (a : Gf128),
        (∀ q ∈ polyQuot r0 (a :: sub), q = 0#128) → ∀ x ∈ sub, x = 0#128 := by
      intro sub
      induction sub with
      | nil => intro _ _ _ hx; nomatch hx
      | cons b rest ih =>
        intro a hqa x hx
        have hq_cons : polyQuot r0 (a :: b :: rest) = evalUnivar (b :: rest) r0 :: polyQuot r0 (b :: rest) := rfl
        rw [hq_cons] at hqa
        have hev_b : evalUnivar (b :: rest) r0 = 0#128 := hqa _ List.mem_cons_self
        have hrest_zero : ∀ y ∈ rest, y = 0#128 :=
          ih b (fun q hq => hqa q (List.mem_cons_of_mem _ hq))
        have hev_rest_zero : ∀ l : List Gf128, (∀ y ∈ l, y = 0#128) → evalUnivar l r0 = 0#128 := by
          intro l hl; induction l with
          | nil => rfl
          | cons u us ihu =>
            dsimp only [evalUnivar]
            rw [hl u List.mem_cons_self, ihu (fun y hy => hl y (List.mem_cons_of_mem _ hy)),
                gfMul_zero_right, BitVec.xor_zero]
        dsimp only [evalUnivar] at hev_b
        rw [hev_rest_zero rest hrest_zero, gfMul_zero_right, BitVec.xor_zero] at hev_b
        rcases List.mem_cons.mp hx with rfl | hmem
        · exact hev_b
        · exact hrest_zero x hmem
    have hcs_all : ∀ x ∈ cs, x = 0#128 := hcs_zero cs c0 hq_allZero
    have hev_cs_zero : evalUnivar cs r0 = 0#128 := by
      clear hr0_zero hq_allZero hcs_zero hq_roots hroots hlen hnodup hr0_not_mem hrs_nodup hq_len hc
      induction cs with
      | nil => rfl
      | cons u us ihu =>
        dsimp only [evalUnivar]
        rw [hcs_all u List.mem_cons_self,
            ihu (fun y hy => hcs_all y (List.mem_cons_of_mem _ hy)),
            gfMul_zero_right, BitVec.xor_zero]
    have hc0_zero : c0 = 0#128 := by
      dsimp only [evalUnivar] at hr0_zero
      rw [hev_cs_zero, gfMul_zero_right, BitVec.xor_zero] at hr0_zero
      exact hr0_zero
    rcases List.mem_cons.mp hc with rfl | hmem
    · exact hc0_zero
    · exact hcs_all c hmem

/-- Exact `O(k)` linearized `F_2`-subspace polynomial evaluator (`sumcheck.rs`:
    `univariate_skip_vanishing_and_deriv` and `magnetar-verifier-guest/src/transcript.rs`). -/
def subspaceStep (W : Gf128 → Gf128) (b : Gf128) (t : Gf128) : Gf128 :=
  gfSquare (W t) ^^^ gfMul (W b) (W t)

def univariateSkipVanish : Nat → Gf128 → Gf128
  | 0, t => t
  | k + 1, t => subspaceStep (univariateSkipVanish k) (BitVec.ofNat 128 (2 ^ k)) t

/-- Explicit domain vanishing product `∏_{u = 0}^{2^k - 1} (t ⊕ BitVec.ofNat 128 u)`. -/
def domainVanishProd : Nat → Gf128 → Gf128
  | 0, t => t
  | k + 1, t =>
    gfMul (domainVanishProd k t) (domainVanishProd k (t ^^^ BitVec.ofNat 128 (2 ^ k)))

theorem univariateSkipVanish_linear :
    ∀ (k : Nat) (x y : Gf128),
      univariateSkipVanish k (x ^^^ y) =
        univariateSkipVanish k x ^^^ univariateSkipVanish k y
  | 0, _, _ => rfl
  | k + 1, x, y => by
    dsimp only [univariateSkipVanish, subspaceStep]
    rw [univariateSkipVanish_linear k x y,
        gfSquare_xor,
        gfMul_xor_right]
    apply BitVec.eq_of_getLsbD_eq; intro i _; simp only [BitVec.getLsbD_xor]
    cases (gfSquare (univariateSkipVanish k x)).getLsbD i <;>
      cases (gfSquare (univariateSkipVanish k y)).getLsbD i <;>
      cases (gfMul (univariateSkipVanish k (BitVec.ofNat 128 (2 ^ k))) (univariateSkipVanish k x)).getLsbD i <;>
      cases (gfMul (univariateSkipVanish k (BitVec.ofNat 128 (2 ^ k))) (univariateSkipVanish k y)).getLsbD i <;> rfl

/-- **Theorem (`O(k)` Subspace Vanishing Equivalence for ALL `k ∈ ℕ`)**:
    The `O(k)` linearized recursion `univariateSkipVanish k t` implemented in Rust (`sumcheck.rs`
    and `#![no_std]` `magnetar-verifier-guest`) equals `domainVanishProd k t` identically! -/
theorem univariateSkipVanish_eq_domainVanishProd :
    ∀ (k : Nat) (t : Gf128),
      univariateSkipVanish k t = domainVanishProd k t
  | 0, _ => rfl
  | k + 1, t => by
    dsimp only [univariateSkipVanish, domainVanishProd, subspaceStep]
    let b := BitVec.ofNat 128 (2 ^ k)
    change gfSquare (univariateSkipVanish k t) ^^^
        gfMul (univariateSkipVanish k b) (univariateSkipVanish k t) =
      gfMul (domainVanishProd k t) (domainVanishProd k (t ^^^ b))
    rw [← univariateSkipVanish_eq_domainVanishProd k t,
        ← univariateSkipVanish_eq_domainVanishProd k (t ^^^ b),
        univariateSkipVanish_linear k t b,
        gfMul_xor_right,
        gfMul_comm (univariateSkipVanish k t) (univariateSkipVanish k b)]
    rfl

private theorem ofNat_xor_pow2_of_lt {k u : Nat} (_hk : k < 128) (hu : u < 2 ^ k) :
    (BitVec.ofNat 128 (u + 2 ^ k)) ^^^ (BitVec.ofNat 128 (2 ^ k)) = BitVec.ofNat 128 u := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [BitVec.getLsbD_xor, BitVec.getLsbD_ofNat, hi, decide_true, Bool.true_and]
  have h1 : (2 ^ k).testBit i = decide (k = i) := @Nat.testBit_two_pow k i
  by_cases hik : i < k
  · have hne : ¬(k = i) := Ne.symm (Nat.ne_of_lt hik)
    simp only [h1, hne, decide_false, Bool.xor_false]
    rw [Nat.testBit_eq_decide_div_mod_eq, Nat.testBit_eq_decide_div_mod_eq]
    have hdiv : (u + 2 ^ k) / 2 ^ i % 2 = u / 2 ^ i % 2 := by
      have hdvd : 2 ^ i * 2 ∣ 2 ^ k := by
        rw [← Nat.pow_succ]; exact Nat.pow_dvd_pow 2 hik
      rcases hdvd with ⟨m, hm⟩
      rw [hm, Nat.mul_assoc, Nat.add_mul_div_left _ _ (Nat.two_pow_pos i),
          Nat.add_mul_mod_self_left]
    rw [hdiv]
  · have hge : k ≤ i := Nat.le_of_not_lt hik
    have hu_bit : u.testBit i = false := Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hu (Nat.pow_le_pow_right (by omega) hge))
    rw [hu_bit]
    by_cases heq : k = i
    · subst heq
      simp only [h1, decide_true, Bool.xor_true]
      have hdiv : (u + 2 ^ k) / 2 ^ k = 1 := by
        rw [Nat.add_div_right u (Nat.two_pow_pos k),
            Nat.div_eq_of_lt hu]
      rw [Nat.testBit_eq_decide_div_mod_eq, hdiv]; rfl
    · have hgt : k < i := Nat.lt_of_le_of_ne hge heq
      simp only [h1, heq, decide_false, Bool.xor_false]
      have hlt2 : u + 2 ^ k < 2 ^ i := by
        have : 2 ^ (k + 1) ≤ 2 ^ i := Nat.pow_le_pow_right (by omega) hgt
        rw [Nat.pow_succ] at this
        omega
      exact Nat.testBit_lt_two_pow hlt2

/-- **Theorem (`univariateSkipVanish` Exact Domain Roots for ALL `k < 128`)**:
    `univariateSkipVanish k t = 0#128` if and only if `t` lies in the `F_2`-subspace domain
    `H_k = {BitVec.ofNat 128 u | u < 2^k}`! -/
theorem univariateSkipVanish_eq_zero_iff :
    ∀ (k : Nat), k < 128 → ∀ (t : Gf128),
      univariateSkipVanish k t = 0#128 ↔ ∃ u < 2 ^ k, t = BitVec.ofNat 128 u
  | 0, _, t => by
    dsimp only [univariateSkipVanish]
    constructor
    · intro ht; exact ⟨0, by decide, ht⟩
    · rintro ⟨u, hu, ht⟩
      have h0 : u = 0 := Nat.lt_one_iff.mp hu
      rw [ht, h0]
  | k + 1, hk, t => by
    rw [univariateSkipVanish_eq_domainVanishProd (k + 1) t]
    dsimp only [domainVanishProd]
    rw [← univariateSkipVanish_eq_domainVanishProd k t,
        ← univariateSkipVanish_eq_domainVanishProd k (t ^^^ BitVec.ofNat 128 (2 ^ k)),
        gfMul_eq_zero_iff,
        univariateSkipVanish_eq_zero_iff k (by omega) t,
        univariateSkipVanish_eq_zero_iff k (by omega) (t ^^^ BitVec.ofNat 128 (2 ^ k))]
    constructor
    · rintro (⟨u, hu, rfl⟩ | ⟨u, hu, htx⟩)
      · exact ⟨u, by have := Nat.pow_le_pow_right (n := 2) (by omega) (Nat.le_succ k); omega, rfl⟩
      · refine ⟨u + 2 ^ k, by rw [Nat.pow_succ]; omega, ?_⟩
        have h1 := ofNat_xor_pow2_of_lt (by omega : k < 128) hu
        calc t = (t ^^^ BitVec.ofNat 128 (2 ^ k)) ^^^ BitVec.ofNat 128 (2 ^ k) := by
              rw [BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero]
          _ = BitVec.ofNat 128 u ^^^ BitVec.ofNat 128 (2 ^ k) := by rw [htx]
          _ = BitVec.ofNat 128 (u + 2 ^ k) := by
              rw [← h1, BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero]
    · rintro ⟨u, hu, rfl⟩
      by_cases hlt : u < 2 ^ k
      · exact Or.inl ⟨u, hlt, rfl⟩
      · right
        have hge : 2 ^ k ≤ u := Nat.le_of_not_lt hlt
        let u0 := u - 2 ^ k
        have hu0 : u0 < 2 ^ k := by rw [Nat.pow_succ] at hu; omega
        have hsum : u0 + 2 ^ k = u := Nat.sub_add_cancel hge
        refine ⟨u0, hu0, ?_⟩
        rw [← hsum]
        exact ofNat_xor_pow2_of_lt (by omega) hu0

/-- **Theorem (Quotient Univariate-Skip Zero-Check Soundness & Completeness)**:
    For ANY quotient polynomial `h : List Gf128` (`q(t) := Z_{H_k}(t) * h(t)`),
    `q(u) = 0#128` holds identically at EVERY point `u ∈ H_k` (`u < 2^k`)! -/
theorem univariateSkipQuotient_zero_on_domain (k u : Nat) (hk : k < 128) (hu : u < 2 ^ k)
    (h : List Gf128) :
    let omega_u := BitVec.ofNat 128 u
    gfMul (univariateSkipVanish k omega_u) (evalUnivar h omega_u) = 0#128 := by
  intro omega_u
  have hz : univariateSkipVanish k omega_u = 0#128 :=
    (univariateSkipVanish_eq_zero_iff k hk omega_u).mpr ⟨u, hu, rfl⟩
  rw [hz, gfMul_zero_left]

/-- Pointwise XOR blinding of a quotient coefficient vector `h` by mask `mu`. -/
def xorPoly : List Gf128 → List Gf128 → List Gf128
  | [], _ => []
  | _, [] => []
  | a :: as, b :: bs => (a ^^^ b) :: xorPoly as bs

theorem evalUnivar_xorPoly :
    ∀ (h mu : List Gf128) (t : Gf128),
      h.length = mu.length →
      evalUnivar (xorPoly h mu) t = evalUnivar h t ^^^ evalUnivar mu t
  | [], [], _, _ => by simp [xorPoly, evalUnivar]
  | [], _ :: _, _, hlen => by simp at hlen
  | _ :: _, [], _, hlen => by simp at hlen
  | a :: as, b :: bs, t, hlen => by
    dsimp only [xorPoly, evalUnivar]
    rw [evalUnivar_xorPoly as bs t (Nat.succ.inj hlen), gfMul_xor_right]
    apply BitVec.eq_of_getLsbD_eq; intro i _; simp only [BitVec.getLsbD_xor]
    cases a.getLsbD i <;> cases b.getLsbD i <;>
      cases (gfMul t (evalUnivar as t)).getLsbD i <;>
      cases (gfMul t (evalUnivar bs t)).getLsbD i <;> rfl

/-- **Theorem (ZK Quotient Univariate-Skip Completeness & Perfect HVZK Bijection,
    `zk_sumcheck.rs:blind_univariate_skip_quotient`)**:
    1. **Two-Sided HVZK Bijection**: For every secret quotient `h`, `mu ↦ xorPoly h mu` is a
       strict involution (`xorPoly h (xorPoly h v) = v`) on length-`|h|` vectors over `Gf128`,
       so `sent_h` is uniformly random on `Gf128^(2^k - 1)` and independent of `h`!
    2. **Linear Claim Completeness**: At any challenge `r_uni`, combining the public offset
       `Z_{H_k}(r_uni) * sent_h(r_uni)` with the committed mask linear combination
       `Z_{H_k}(r_uni) * mu(r_uni)` reconstructs the exact unblinded claim
       `Z_{H_k}(r_uni) * h(r_uni)`! -/
theorem zkUnivariateSkip_hvzk_and_completeness :
    ∀ (k : Nat) (h v : List Gf128) (r_uni : Gf128),
      h.length = v.length →
      xorPoly h (xorPoly h v) = v ∧
      (gfMul (univariateSkipVanish k r_uni) (evalUnivar (xorPoly h v) r_uni) ^^^
       gfMul (univariateSkipVanish k r_uni) (evalUnivar v r_uni) =
       gfMul (univariateSkipVanish k r_uni) (evalUnivar h r_uni)) := by
  intro k h v r_uni hlen
  have hinv : ∀ (l1 l2 : List Gf128), l1.length = l2.length → xorPoly l1 (xorPoly l1 l2) = l2 := by
    intro l1; induction l1 with
    | nil =>
      intro l2 hl; cases l2 with
      | nil => rfl
      | cons _ _ => simp at hl
    | cons a as ih =>
      intro l2 hl; cases l2 with
      | nil => simp at hl
      | cons b bs =>
        dsimp only [xorPoly]
        rw [← BitVec.xor_assoc, BitVec.xor_self, BitVec.zero_xor, ih bs (Nat.succ.inj hl)]
  refine ⟨hinv h v hlen, ?_⟩
  rw [evalUnivar_xorPoly h v r_uni hlen, gfMul_xor_right,
      BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero]

/-- Uniform formal derivative `Π_k = Z'_{H_k}(ω_u) = ∏_{i=0}^{k-1} W_i(2^i)` computed in `O(k)` steps
    by `univariate_skip_vanishing_and_deriv` (`sumcheck.rs`, `magnetar-verifier-guest/src/transcript.rs`). -/
def univariateSkipDeriv : Nat → Gf128
  | 0 => 1#128
  | k + 1 => gfMul (univariateSkipDeriv k) (univariateSkipVanish k (BitVec.ofNat 128 (2 ^ k)))

/-- `Π_k ≠ 0` for every subspace dimension `k < 128`, guaranteeing invertibility in `univariate_skip_row_weights`. -/
theorem univariateSkipDeriv_nonzero :
    ∀ (k : Nat), k < 128 → univariateSkipDeriv k ≠ 0#128
  | 0, _ => by decide
  | k + 1, hk => by
    dsimp only [univariateSkipDeriv]
    intro hz
    cases (gfMul_eq_zero_iff _ _).mp hz with
    | inl hderiv => exact univariateSkipDeriv_nonzero k (by omega) hderiv
    | inr hvan =>
      rcases (univariateSkipVanish_eq_zero_iff k (by omega) _).mp hvan with ⟨u, hu, heq⟩
      have hpow_lt : 2 ^ k < 2 ^ 128 := Nat.pow_lt_pow_right (by omega) (by omega)
      have hu_lt : u < 2 ^ 128 := Nat.lt_trans hu hpow_lt
      have hnat := congrArg BitVec.toNat heq
      simp only [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hpow_lt, Nat.mod_eq_of_lt hu_lt] at hnat
      omega

/-- Exact deflated product `∏_{v < 2^k, v ≠ u} (t ⊕ ω_v)` without the `(t ⊕ ω_u)` root factor. -/
def domainQuotProd : Nat → Nat → Gf128 → Gf128
  | 0, _, _ => 1#128
  | k + 1, u, t =>
    let b := BitVec.ofNat 128 (2 ^ k)
    if u < 2 ^ k then
      gfMul (domainQuotProd k u t) (domainVanishProd k (t ^^^ b))
    else
      gfMul (domainVanishProd k t) (domainQuotProd k (u - 2 ^ k) (t ^^^ b))

/-- Factor theorem for `Z_{H_k}(t)`: `Z_{H_k}(t) = (t ⊕ ω_u) * domainQuotProd k u t` for every `u < 2^k`. -/
theorem univariateSkipVanish_eq_mul_domainQuotProd :
    ∀ (k u : Nat), k < 128 → u < 2 ^ k → ∀ (t : Gf128),
      univariateSkipVanish k t = gfMul (t ^^^ BitVec.ofNat 128 u) (domainQuotProd k u t)
  | 0, u, _, hu, t => by
    have hu0 : u = 0 := Nat.lt_one_iff.mp hu
    subst hu0
    dsimp only [univariateSkipVanish, domainQuotProd]
    have h0 : BitVec.ofNat 128 0 = 0#128 := rfl
    rw [h0, BitVec.xor_zero, gfMul_one]
  | k + 1, u, hk, hu, t => by
    rw [univariateSkipVanish_eq_domainVanishProd (k + 1) t]
    dsimp only [domainVanishProd, domainQuotProd]
    let b := BitVec.ofNat 128 (2 ^ k)
    by_cases hlt : u < 2 ^ k
    · simp only [hlt, ite_true]
      rw [← univariateSkipVanish_eq_domainVanishProd k t,
          univariateSkipVanish_eq_mul_domainQuotProd k u (by omega) hlt t,
          gfMul_assoc]
    · simp only [hlt, ite_false]
      have hge : 2 ^ k ≤ u := Nat.le_of_not_lt hlt
      let u0 := u - 2 ^ k
      have hu0 : u0 < 2 ^ k := by rw [Nat.pow_succ] at hu; omega
      have hsum : u0 + 2 ^ k = u := Nat.sub_add_cancel hge
      have hxor_u : (t ^^^ b) ^^^ BitVec.ofNat 128 u0 = t ^^^ BitVec.ofNat 128 u := by
        have h1 := ofNat_xor_pow2_of_lt (by omega : k < 128) hu0
        rw [hsum] at h1
        calc (t ^^^ b) ^^^ BitVec.ofNat 128 u0
          _ = t ^^^ (BitVec.ofNat 128 u0 ^^^ b) := by
              rw [BitVec.xor_assoc, BitVec.xor_comm b]
          _ = t ^^^ BitVec.ofNat 128 u := by
              rw [← h1, BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero]
      rw [← univariateSkipVanish_eq_domainVanishProd k (t ^^^ b),
          univariateSkipVanish_eq_mul_domainQuotProd k u0 (by omega) hu0 (t ^^^ b),
          hxor_u,
          ← gfMul_assoc (domainVanishProd k t),
          gfMul_comm (domainVanishProd k t) (t ^^^ BitVec.ofNat 128 u),
          gfMul_assoc]

/-- **Uniform Subspace Derivative Theorem**:
    Because `H_k` is an `F_2`-linear subspace, `∏_{v < 2^k, v ≠ u} (ω_u ⊕ ω_v)` equals `Π_k`
    (`univariateSkipDeriv k`) **independently of `u ∈ H_k`**! -/
theorem domainQuotProd_at_self_eq_deriv :
    ∀ (k u : Nat), k < 128 → u < 2 ^ k →
      domainQuotProd k u (BitVec.ofNat 128 u) = univariateSkipDeriv k
  | 0, _, _, _ => rfl
  | k + 1, u, hk, hu => by
    dsimp only [domainQuotProd, univariateSkipDeriv]
    let b := BitVec.ofNat 128 (2 ^ k)
    by_cases hlt : u < 2 ^ k
    · simp only [hlt, ite_true]
      have hvu : univariateSkipVanish k (BitVec.ofNat 128 u) = 0#128 :=
        (univariateSkipVanish_eq_zero_iff k (by omega) _).mpr ⟨u, hlt, rfl⟩
      rw [domainQuotProd_at_self_eq_deriv k u (by omega) hlt,
          ← univariateSkipVanish_eq_domainVanishProd k _,
          univariateSkipVanish_linear, hvu, BitVec.zero_xor]
    · simp only [hlt, ite_false]
      have hge : 2 ^ k ≤ u := Nat.le_of_not_lt hlt
      let u0 := u - 2 ^ k
      have hu0 : u0 < 2 ^ k := by rw [Nat.pow_succ] at hu; omega
      have hsum : u0 + 2 ^ k = u := Nat.sub_add_cancel hge
      have h1 : BitVec.ofNat 128 u ^^^ b = BitVec.ofNat 128 u0 := by
        rw [← hsum]; exact ofNat_xor_pow2_of_lt (by omega) hu0
      have h2 : BitVec.ofNat 128 u = BitVec.ofNat 128 u0 ^^^ b := by
        rw [← h1, BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero]
      have hvu0 : univariateSkipVanish k (BitVec.ofNat 128 u0) = 0#128 :=
        (univariateSkipVanish_eq_zero_iff k (by omega) _).mpr ⟨u0, hu0, rfl⟩
      rw [h1, domainQuotProd_at_self_eq_deriv k u0 (by omega) hu0,
          ← univariateSkipVanish_eq_domainVanishProd k _,
          h2, univariateSkipVanish_linear, hvu0, BitVec.zero_xor,
          gfMul_comm]

/-- Barycentric Lagrange basis evaluator `L_{H_k, u}(t)` matching `univariate_skip_lagrange_evals`
    (`sumcheck.rs`) and `univariate_skip_row_weights` (`magnetar-verifier-guest/src/transcript.rs`). -/
def univariateSkipLagrange (k u : Nat) (t : Gf128) : Gf128 :=
  let omega_u := BitVec.ofNat 128 u
  if t == omega_u then 1#128
  else gfMul (univariateSkipVanish k t) (gfInv (gfMul (univariateSkipDeriv k) (t ^^^ omega_u)))

/-- **Theorem (Barycentric Subspace Lagrange Equivalence & Kronecker-Delta Soundness)**:
    1. For EVERY `t ∈ GF(2^128)` (both on and off `H_k`), the closed-form barycentric evaluator
       `univariateSkipLagrange k u t` equals the true Lagrange basis polynomial
       `(∏_{v ≠ u} (t ⊕ ω_v)) * Π_k^{-1}`!
    2. On `H_k`, `univariateSkipLagrange k u ω_v = δ_{u,v}` (`1#128` if `u = v`, `0#128` otherwise)! -/
theorem univariateSkipLagrange_eq_quot_div_deriv (k u : Nat) (hk : k < 128) (hu : u < 2 ^ k)
    (t : Gf128) :
    univariateSkipLagrange k u t =
      gfMul (domainQuotProd k u t) (gfInv (univariateSkipDeriv k)) := by
  unfold univariateSkipLagrange
  let omega_u := BitVec.ofNat 128 u
  have hpi_nz : univariateSkipDeriv k ≠ 0#128 := univariateSkipDeriv_nonzero k hk
  by_cases hteq : t = omega_u
  · subst hteq
    dsimp only [omega_u]
    simp only [beq_self_eq_true, ite_true]
    rw [domainQuotProd_at_self_eq_deriv k u hk hu, gfMul_gfInv _ hpi_nz]
  · have hbeq : (t == omega_u) = false := beq_false_of_ne hteq
    simp only [omega_u, hbeq, Bool.false_eq_true, ite_false]
    have hdiff_nz : t ^^^ omega_u ≠ 0#128 := fun hz => hteq ((xor_eq_zero_iff_eq t omega_u).mp hz)
    let D := gfMul (univariateSkipDeriv k) (t ^^^ omega_u)
    have hD_nz : D ≠ 0#128 := fun hz => by
      cases (gfMul_eq_zero_iff _ _).mp hz with
      | inl h1 => exact hpi_nz h1
      | inr h2 => exact hdiff_nz h2
    have hmulD :
        gfMul (gfMul (domainQuotProd k u t) (gfInv (univariateSkipDeriv k))) D =
          univariateSkipVanish k t := by
      dsimp only [D]
      calc gfMul (gfMul (domainQuotProd k u t) (gfInv (univariateSkipDeriv k)))
                 (gfMul (univariateSkipDeriv k) (t ^^^ omega_u))
        _ = gfMul (domainQuotProd k u t)
              (gfMul (gfMul (gfInv (univariateSkipDeriv k)) (univariateSkipDeriv k)) (t ^^^ omega_u)) := by
            rw [gfMul_assoc (domainQuotProd k u t), ← gfMul_assoc (gfInv (univariateSkipDeriv k))]
        _ = gfMul (domainQuotProd k u t) (t ^^^ omega_u) := by
            rw [gfInv_gfMul _ hpi_nz, one_gfMul]
        _ = gfMul (t ^^^ omega_u) (domainQuotProd k u t) := gfMul_comm _ _
        _ = univariateSkipVanish k t :=
            (univariateSkipVanish_eq_mul_domainQuotProd k u hk hu t).symm
    calc gfMul (univariateSkipVanish k t) (gfInv D)
      _ = gfMul (gfMul (gfMul (domainQuotProd k u t) (gfInv (univariateSkipDeriv k))) D) (gfInv D) := by
          rw [hmulD]
      _ = gfMul (domainQuotProd k u t) (gfInv (univariateSkipDeriv k)) := by
          rw [gfMul_assoc, gfMul_gfInv D hD_nz, gfMul_one]

theorem univariateSkipLagrange_kronecker (k u v : Nat) (hk : k < 128) (hu : u < 2 ^ k) (hv : v < 2 ^ k) :
    univariateSkipLagrange k u (BitVec.ofNat 128 v) = if u = v then 1#128 else 0#128 := by
  by_cases huv : u = v
  · subst huv
    unfold univariateSkipLagrange
    simp
  · simp only [huv, ite_false]
    have hpow_lt : 2 ^ k < 2 ^ 128 := Nat.pow_lt_pow_right (by omega) hk
    have hbv_ne : BitVec.ofNat 128 v ≠ BitVec.ofNat 128 u := by
      intro heq
      have hnat := congrArg BitVec.toNat heq
      simp only [BitVec.toNat_ofNat,
        Nat.mod_eq_of_lt (Nat.lt_trans hv hpow_lt),
        Nat.mod_eq_of_lt (Nat.lt_trans hu hpow_lt)] at hnat
      exact huv hnat.symm
    unfold univariateSkipLagrange
    have hbeq : (BitVec.ofNat 128 v == BitVec.ofNat 128 u) = false := beq_false_of_ne hbv_ne
    simp only [hbeq, Bool.false_eq_true, ite_false]
    have hz : univariateSkipVanish k (BitVec.ofNat 128 v) = 0#128 :=
      (univariateSkipVanish_eq_zero_iff k hk _).mpr ⟨v, hv, rfl⟩
    rw [hz, gfMul_zero_left]

end MagnetarFormal.PcsZk
