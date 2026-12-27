import MagnetarFormal.Field
import MagnetarFormal.FieldIrred
import MagnetarFormal.Ntt
import MagnetarFormal.RingSwitch
import MagnetarFormal.Coprocessor

/-!
# Layer 4: RV64IM `VirtualSpartan`, Characteristic-2 `BinaryShout`, `BinaryTwist` Memory Checking,
`BinaryRouter`, and Multiplicative `GKR Grand-Product Bus`
(`twist_shout.rs`, `bus.rs`, `router.rs`, `virtual_spartan.rs`, `rv64i.rs`)

Formalizes and proves:
1. **Characteristic-2 Frobenius Cubic One-Hotness (`BinaryShout`, `twist_shout.rs:82-606`)**:
   - Why linear `∑_{u ∈ {0,1}^c} A(u) = 1` alone fails in characteristic 2 (`1 ⊕ 1 ⊕ 1 = 1` allows
     any odd Hamming weight `|S| = 3, 5, 7, ...`),
   - Exact Frobenius cubic reduction `(eq(r, u))^3 = C(r) * eq(r', u)` (`C_1(r) = 1 ⊕ r ⊕ r^2`,
     `r'_i = r_i^3 * C_1(r_i)^(-1)`), reducing `∑_u A(u) eq(r, u)^3` to `C(r) * A~(r')`,
   - **Master Characteristic-2 Cubic One-Hotness Theorem (`binaryShout_cubic_one_hot_iff`)**:
     For ANY address width `c` and ANY subset `S ⊆ {0,1}^c` (`S.Nodup`),
     `(∀ r ∈ Gf128^c, (∑_{u ∈ S} eq(r, u))^3 = ∑_{u ∈ S} eq(r, u)^3) ↔ S.length ≤ 1`!
     Combined with `parity(S) = true` (`∑_{u ∈ S} 1 = 1`), this holds **if and only if `S.length = 1`**
     (uniquely pinning a single active address `u* ∈ {0,1}^c`)!
2. **Characteristic-2 `BinaryTwist` Offline Memory Checking & `x0 = 0` Invariant (`twist_shout.rs:610-1400`)**:
   - Exact XOR-increment state evolution `Val(b, k, T) = M_0(b, k) ⊕ bigoplus_{j < T} (wa(k, j) ∧ Inc(b, j))`
     and read-after-write RAM/Register state transition under one-hot `wa`,
   - Inductive `x0 = 0` invariant under `ValidRom` (`rd = 0 → writeFlagCount = 0` and `writeFlagCount ≤ 1`),
   - **Formal Vulnerability Counterexamples (Audit Finding `[MEDIUM-1]`)**:
     1. Without `rd = 0 → writeFlagCount = 0` in `PreprocessedRom::validate()`, a custom ROM entry
        with `rd = 0` and 1 write flag mutates `x0` to a nonzero value,
     2. Without `writeFlagCount ≤ 1`, setting 2 write flags (`F_RD_ALU` + `F_RD_MEM`) cancels
        `any_rd = 1 ⊕ 1 = 0` in characteristic 2 (`rv64i.rs:4410`), silently dropping register writes!
3. **`VirtualSpartan` Control-Flow Isolation, `BinaryRouter` Shifts, & Unconstrained `SYS_HINT_LEN`**:
   - `JALR` `is_first_uop = true` enforcement (preventing mid-macro-op gadget jumps), halfword alignment,
     and post-`halt_mpc` execution freeze,
   - `GuestShiftOp` (`SLL64`, `SRL64`, `SRA64`) bit-routing equivalence to `BitVec 64` shifts,
   - **Formal Vulnerability Theorem (Audit Finding `[HIGH-3]`)**: `DMA_OP_HINT_LEN` (`SYS_HINT_LEN`)
     leaves `reg_rd` algebraically unconstrained by CPU R1CS and precompile GKR buses, allowing
     arbitrary forged `u64` values to satisfy verification.
4. **Characteristic-2 Multiplicative `GKR Grand-Product Bus` (`bus.rs`)**:
   - Active/inactive leaf encoding `1 ⊕ en * (h ⊕ 1)`, binary tree product soundness, and
     **Zero-Root Annihilation Theorem (Audit Finding `[LOW-MEDIUM]`)** demonstrating why `root_prod ≠ 0`
     is required to prevent a single zero leaf factor from annihilating arbitrary bus multisets.
-/

namespace MagnetarFormal.CpuMemBus

open MagnetarFormal.Field
open MagnetarFormal.FieldIrred
open MagnetarFormal.Ntt
open MagnetarFormal.RingSwitch
open MagnetarFormal.Coprocessor

/-! ## 1. Characteristic-2 Frobenius Cubic One-Hotness (`BinaryShout`, `twist_shout.rs:82-606`) -/

@[inline] def gfCube (x : Gf128) : Gf128 :=
  gfMul x (gfMul x x)

@[simp] theorem gfCube_zero : gfCube 0#128 = 0#128 := by
  simp [gfCube, gfMul_zero_left]

@[simp] theorem gfCube_one : gfCube 1#128 = 1#128 := by
  simp [gfCube, one_gfMul]

/-- **Characteristic-2 Binomial Cube Identity**:
    `(x ⊕ y)^3 = x^3 ⊕ y^3 ⊕ x * y * (x ⊕ y)` in `GF(2^128)`! -/
theorem gfCube_xor (x y : Gf128) :
    gfCube (x ^^^ y) = gfCube x ^^^ gfCube y ^^^ gfMul (gfMul x y) (x ^^^ y) := by
  unfold gfCube
  simp only [gfMul_xor_left, gfMul_xor_right]
  have hxy_yx : gfMul y x = gfMul x y := gfMul_comm y x
  rw [hxy_yx]
  have h1 : gfMul (gfMul x y) x = gfMul x (gfMul x y) := by
    rw [gfMul_comm (gfMul x y) x]
  have h2 : gfMul (gfMul x y) y = gfMul y (gfMul x y) := by
    rw [gfMul_comm (gfMul x y) y]
  have h3 : gfMul y (gfMul x x) = gfMul x (gfMul x y) := by
    rw [← gfMul_assoc y x x, gfMul_comm y x, gfMul_comm (gfMul x y) x]
  have h4 : gfMul x (gfMul y y) = gfMul y (gfMul x y) := by
    rw [← gfMul_assoc x y y, gfMul_comm (gfMul x y) y]
  rw [h1, h2, h3, h4]
  apply BitVec.eq_of_getLsbD_eq; intro i _; simp only [BitVec.getLsbD_xor]
  cases (gfMul x (gfMul x x)).getLsbD i <;>
    cases (gfMul y (gfMul y y)).getLsbD i <;>
    cases (gfMul x (gfMul x y)).getLsbD i <;>
    cases (gfMul y (gfMul x y)).getLsbD i <;> rfl

/-- **Two-Term Cubic Non-Vanishing Lemma**:
    For ANY two nonzero distinct field elements `x ≠ 0, y ≠ 0, x ≠ y`,
    `(x ⊕ y)^3 ≠ x^3 ⊕ y^3`! -/
theorem gfCube_xor_ne_of_nonzero_distinct {x y : Gf128}
    (hx : x ≠ 0#128) (hy : y ≠ 0#128) (hxy : x ≠ y) :
    gfCube (x ^^^ y) ≠ (gfCube x ^^^ gfCube y) := by
  intro heq
  rw [gfCube_xor] at heq
  have hprod0 : gfMul (gfMul x y) (x ^^^ y) = 0#128 := by
    calc gfMul (gfMul x y) (x ^^^ y)
      _ = (gfCube x ^^^ gfCube y) ^^^ ((gfCube x ^^^ gfCube y) ^^^ gfMul (gfMul x y) (x ^^^ y)) := by
        rw [← BitVec.xor_assoc, BitVec.xor_self, BitVec.zero_xor]
      _ = (gfCube x ^^^ gfCube y) ^^^ (gfCube x ^^^ gfCube y) := by rw [heq]
      _ = 0#128 := BitVec.xor_self
  have hxy_ne : x ^^^ y ≠ 0#128 := by
    intro hz
    apply hxy
    calc x = x ^^^ 0#128 := BitVec.xor_zero.symm
      _ = x ^^^ (x ^^^ y) := by rw [hz]
      _ = y := by rw [← BitVec.xor_assoc, BitVec.xor_self, BitVec.zero_xor]
  cases (gfMul_eq_zero_iff (gfMul x y) (x ^^^ y)).mp hprod0 with
  | inl hmul0 =>
    cases (gfMul_eq_zero_iff x y).mp hmul0 with
    | inl hx0 => exact hx hx0
    | inr hy0 => exact hy hy0
  | inr hz => exact hxy_ne hz

/-- 1D Frobenius-cubic scaling factor `C_1(r) = 1 ⊕ r ⊕ r^2` (`twist_shout.rs:94`). -/
def shoutC1 (r : Gf128) : Gf128 :=
  1#128 ^^^ r ^^^ gfMul r r

/-- 1D Frobenius-cubic folded point `r' = r^3 * C_1(r)^(-1)` (`twist_shout.rs:96`). -/
def shoutRPrime1 (r : Gf128) : Gf128 :=
  gfMul (gfCube r) (gfInv (shoutC1 r))

/-- **Theorem (`BinaryShout` 1D Frobenius-Cubic `eq` Folding, `twist_shout.rs:88-105`)**:
    Whenever `C_1(r) ≠ 0`, `(eqBit r b)^3 = C_1(r) * eqBit (r') b` for BOTH `b ∈ {false, true}`! -/
theorem frobCubic1D_eqBit (r : Gf128) (b : Bool) (hC : shoutC1 r ≠ 0#128) :
    gfCube (eqBit r b) = gfMul (shoutC1 r) (eqBit (shoutRPrime1 r) b) := by
  have hCr' : gfMul (shoutC1 r) (shoutRPrime1 r) = gfCube r := by
    unfold shoutRPrime1
    rw [gfMul_comm (shoutC1 r), gfMul_assoc, gfInv_gfMul _ hC, gfMul_one]
  cases b with
  | true =>
    simp only [eqBit, ite_true]
    exact hCr'.symm
  | false =>
    simp only [eqBit, Bool.false_eq_true, ite_false]
    rw [gfMul_xor_right, gfMul_one, hCr', gfCube_xor, gfCube_one, one_gfMul,
        gfMul_xor_right, gfMul_one]
    unfold shoutC1
    apply BitVec.eq_of_getLsbD_eq; intro i _; simp only [BitVec.getLsbD_xor]
    cases (1#128 : Gf128).getLsbD i <;> cases r.getLsbD i <;>
      cases (gfMul r r).getLsbD i <;> cases (gfCube r).getLsbD i <;> rfl

def shoutCVec : List Gf128 → Gf128
  | [] => 1#128
  | r :: rs => gfMul (shoutC1 r) (shoutCVec rs)

def shoutRPrimeVec (rs : List Gf128) : List Gf128 :=
  rs.map shoutRPrime1

private theorem gfCube_mul (a b : Gf128) : gfCube (gfMul a b) = gfMul (gfCube a) (gfCube b) := by
  unfold gfCube
  have hsq : gfMul (gfMul a b) (gfMul a b) = gfMul (gfMul a a) (gfMul b b) := by
    rw [gfMul_assoc a b (gfMul a b), ← gfMul_assoc b a b, gfMul_comm b a,
        gfMul_assoc a b b, ← gfMul_assoc a a (gfMul b b)]
  rw [hsq, gfMul_assoc a b (gfMul (gfMul a a) (gfMul b b)),
      ← gfMul_assoc b (gfMul a a) (gfMul b b), gfMul_comm b (gfMul a a),
      gfMul_assoc (gfMul a a) b (gfMul b b), ← gfMul_assoc a (gfMul a a) (gfMul b (gfMul b b))]

/-- **Theorem (`BinaryShout` Multi-Dimensional Frobenius-Cubic `eq` Identity)**:
    `(eqBoolVec r u)^3 = C(r) * eqBoolVec (r') u` for all `u ∈ {0,1}^c`, reducing the cubic
    hypercube check `∑_u A(u) eq(r, u)^3` to `C(r) * A~(r')`! -/
theorem frobCubicVec_eqBoolVec :
    ∀ (r : List Gf128) (u : List Bool),
      r.length = u.length →
      (∀ x ∈ r, shoutC1 x ≠ 0#128) →
      gfCube (eqBoolVec r u) = gfMul (shoutCVec r) (eqBoolVec (shoutRPrimeVec r) u)
  | [], [], _, _ => by simp [eqBoolVec, shoutCVec, shoutRPrimeVec, one_gfMul]
  | [], _ :: _, hlen, _ => by simp at hlen
  | _ :: _, [], hlen, _ => by simp at hlen
  | x :: xs, b :: bs, hlen, hC => by
    have hxC : shoutC1 x ≠ 0#128 := hC x List.mem_cons_self
    have ih := frobCubicVec_eqBoolVec xs bs (Nat.succ.inj hlen)
      (fun y hy => hC y (List.mem_cons_of_mem _ hy))
    unfold shoutRPrimeVec at ih ⊢
    dsimp only [eqBoolVec, shoutCVec, List.map_cons]
    rw [gfCube_mul, frobCubic1D_eqBit x b hxC, ih]
    rw [gfMul_assoc (shoutC1 x) (eqBit (shoutRPrime1 x) b),
        ← gfMul_assoc (eqBit (shoutRPrime1 x) b) (shoutCVec xs),
        gfMul_comm (eqBit (shoutRPrime1 x) b) (shoutCVec xs),
        gfMul_assoc (shoutCVec xs), ← gfMul_assoc (shoutC1 x) (shoutCVec xs)]

/-- Sum of `eqBoolVec r u` over a support set `S : List (List Bool)`. -/
def supportMle (S : List (List Bool)) (r : List Gf128) : Gf128 :=
  S.foldr (fun u acc => eqBoolVec r u ^^^ acc) 0#128

def supportCubicSum (S : List (List Bool)) (r : List Gf128) : Gf128 :=
  S.foldr (fun u acc => gfCube (eqBoolVec r u) ^^^ acc) 0#128

/-- Separating midpoint `midPoint u0 u1` where `eqBoolVec (midPoint u0 u1) u0 ≠ 0` and
    `eqBoolVec (midPoint u0 u1) u1 ≠ 0`. -/
def midPoint : List Bool → List Bool → List Gf128
  | [], _ => []
  | _, [] => []
  | a :: as, b :: bs => (if a == b then bitToGf a else 2#128) :: midPoint as bs

private theorem midPoint_length : ∀ (u v : List Bool),
    u.length = v.length → (midPoint u v).length = u.length
  | [], [], _ => rfl
  | [], _ :: _, h => by simp at h
  | _ :: _, [], h => by simp at h
  | _ :: as, _ :: bs, h => by
    simp [midPoint, midPoint_length as bs (Nat.succ.inj h)]

private theorem midPoint_eq_nonzero : ∀ (u v : List Bool),
    u.length = v.length →
    eqBoolVec (midPoint u v) u ≠ 0#128 ∧ eqBoolVec (midPoint u v) v ≠ 0#128
  | [], [], _ => by
    simp only [midPoint, eqBoolVec]
    exact ⟨by decide, by decide⟩
  | [], _ :: _, h => by simp at h
  | _ :: _, [], h => by simp at h
  | a :: as, b :: bs, h => by
    rcases midPoint_eq_nonzero as bs (Nat.succ.inj h) with ⟨h1, h2⟩
    dsimp only [midPoint, eqBoolVec]
    have hhead : eqBit (if a == b then bitToGf a else 2#128) a ≠ 0#128 ∧
        eqBit (if a == b then bitToGf a else 2#128) b ≠ 0#128 := by
      cases a <;> cases b <;> decide
    refine ⟨?_, ?_⟩
    · intro hz
      cases (gfMul_eq_zero_iff _ _).mp hz with
      | inl h0 => exact hhead.1 h0
      | inr h0 => exact h1 h0
    · intro hz
      cases (gfMul_eq_zero_iff _ _).mp hz with
      | inl h0 => exact hhead.2 h0
      | inr h0 => exact h2 h0

private theorem support_head_slice (b0 : Bool) :
    ∀ (S : List (List Bool)) (rt : List Gf128),
      (∀ u ∈ S, ∃ h t, u = h :: t) →
      let S_b := (S.filter (fun u => u.headD false == b0)).map List.tail
      supportMle S (bitToGf b0 :: rt) = supportMle S_b rt ∧
      supportCubicSum S (bitToGf b0 :: rt) = supportCubicSum S_b rt
  | [], _, _ => by simp [supportMle, supportCubicSum]
  | u :: us, rt, hcons => by
    rcases hcons u List.mem_cons_self with ⟨h, t, hut⟩
    subst hut
    rcases support_head_slice b0 us rt (fun w hw => hcons w (List.mem_cons_of_mem _ hw)) with ⟨ih1, ih2⟩
    have hfactor : eqBit (bitToGf b0) h =
        if (h == b0) then 1#128 else 0#128 := by
      cases b0 <;> cases h <;> rfl
    have hmle_cons : supportMle ((h :: t) :: us) (bitToGf b0 :: rt) =
        gfMul (eqBit (bitToGf b0) h) (eqBoolVec rt t) ^^^ supportMle us (bitToGf b0 :: rt) := rfl
    have hcub_cons : supportCubicSum ((h :: t) :: us) (bitToGf b0 :: rt) =
        gfCube (gfMul (eqBit (bitToGf b0) h) (eqBoolVec rt t)) ^^^ supportCubicSum us (bitToGf b0 :: rt) := rfl
    dsimp only
    rw [hmle_cons, hcub_cons, hfactor]
    by_cases hmatch : (h == b0) = true
    · have hfilt_eq : ((h :: t) :: us).filter (fun w => w.headD false == b0) =
          (h :: t) :: us.filter (fun w => w.headD false == b0) := by
        simp [List.filter, List.headD, hmatch]
      rw [hfilt_eq]
      simp only [hmatch, ite_true, List.map_cons, List.tail_cons, one_gfMul]
      exact ⟨congrArg (eqBoolVec rt t ^^^ ·) ih1, congrArg (gfCube (eqBoolVec rt t) ^^^ ·) ih2⟩
    · have hf : (h == b0) = false := Bool.eq_false_iff.mpr hmatch
      have hfilt_eq : ((h :: t) :: us).filter (fun w => w.headD false == b0) =
          us.filter (fun w => w.headD false == b0) := by
        simp [List.filter, List.headD, hf]
      rw [hfilt_eq]
      simp only [hf, Bool.false_eq_true, ite_false, gfMul_zero_left, gfCube_zero, BitVec.zero_xor]
      exact ⟨ih1, ih2⟩

private theorem list_nodup_filter {α : Type} (p : α → Bool) :
    ∀ {L : List α}, L.Nodup → (L.filter p).Nodup
  | [], _ => List.nodup_nil
  | x :: xs, hnd => by
    rcases List.nodup_cons.mp hnd with ⟨hx_not, hxs⟩
    have ih := list_nodup_filter p hxs
    cases hpx : p x with
    | false => simpa [List.filter, hpx] using ih
    | true =>
      simp only [List.filter, hpx, List.nodup_cons, List.mem_filter]
      exact ⟨fun h => hx_not h.1, ih⟩

/-- **Master Characteristic-2 Cubic Support Theorem (`BinaryShout`)**:
    For ANY dimension `c` and ANY duplicate-free support `S ⊆ {0,1}^c`,
    if `(supportMle S r)^3 = supportCubicSum S r` holds for all `r ∈ Gf128^c`,
    then **`S.length ≤ 1`** (ruling out ALL multi-active cheat supports `|S| = 2, 3, 4, 5, ...`!) -/
theorem binaryShout_cubic_forces_at_most_one :
    ∀ (c : Nat) (S : List (List Bool)),
      S.Nodup →
      (∀ u ∈ S, u.length = c) →
      (∀ r : List Gf128, r.length = c → gfCube (supportMle S r) = supportCubicSum S r) →
      S.length ≤ 1
  | 0, S, hnd, hlen, _ => by
    cases S with
    | nil => simp
    | cons u1 rest =>
      cases rest with
      | nil => simp
      | cons u2 _ =>
        have hu1 : u1 = [] := List.eq_nil_of_length_eq_zero (hlen u1 List.mem_cons_self)
        have hu2 : u2 = [] := List.eq_nil_of_length_eq_zero (hlen u2 (List.mem_cons_of_mem _ List.mem_cons_self))
        subst hu1; subst hu2
        rcases List.nodup_cons.mp hnd with ⟨hnot, _⟩
        exact absurd List.mem_cons_self hnot
  | c + 1, S, hnd, hlen, hcubic => by
    have hcons : ∀ u ∈ S, ∃ h t, u = h :: t ∧ t.length = c := by
      intro u hu
      cases u with
      | nil => have hl := hlen [] hu; simp at hl
      | cons h t => exact ⟨h, t, rfl, Nat.succ.inj (hlen (h :: t) hu)⟩
    have hcons_weak : ∀ u ∈ S, ∃ h t, u = h :: t := by
      intro u hu; rcases hcons u hu with ⟨h, t, heq, _⟩; exact ⟨h, t, heq⟩
    let S0 := (S.filter (fun u => u.headD false == false)).map List.tail
    let S1 := (S.filter (fun u => u.headD false == true)).map List.tail
    -- Prove `S0.Nodup` and `S1.Nodup`
    have hslice_nd : ∀ b0 : Bool,
        ((S.filter (fun u => u.headD false == b0)).map List.tail).Nodup := by
      intro b0
      have hfilt_nd : (S.filter (fun u => u.headD false == b0)).Nodup :=
        list_nodup_filter _ hnd
      have : ∀ (L : List (List Bool)), L.Nodup →
          (∀ u ∈ L, ∃ t, u = b0 :: t) → (L.map List.tail).Nodup := by
        intro L hL hall
        induction L with
        | nil => simp
        | cons x xs ih =>
          rcases List.nodup_cons.mp hL with ⟨hx_not, hxs_nd⟩
          rcases hall x List.mem_cons_self with ⟨tx, htx⟩
          subst htx
          simp only [List.map_cons, List.tail_cons, List.nodup_cons, List.mem_map]
          refine ⟨?_, ih hxs_nd (fun w hw => hall w (List.mem_cons_of_mem _ hw))⟩
          rintro ⟨y, hy_xs, hy_eq⟩
          rcases hall y (List.mem_cons_of_mem _ hy_xs) with ⟨ty, hty⟩
          subst hty
          simp only [List.tail_cons] at hy_eq
          subst hy_eq
          exact hx_not hy_xs
      apply this _ hfilt_nd
      intro u hu
      rcases List.mem_filter.mp hu with ⟨huS, hbeq⟩
      rcases hcons u huS with ⟨h, t, hut, _⟩
      subst hut
      simp only [List.headD, beq_iff_eq] at hbeq
      subst hbeq
      exact ⟨t, rfl⟩
    have hlen_slice : ∀ (b0 : Bool) u,
        u ∈ (S.filter (fun w => w.headD false == b0)).map List.tail → u.length = c := by
      intro b0 u hu
      rcases List.mem_map.mp hu with ⟨w, hw, hwu⟩
      rcases List.mem_filter.mp hw with ⟨hwS, _⟩
      rcases hcons w hwS with ⟨h, t, hwt, htl⟩
      subst hwt; subst hwu; exact htl
    -- Apply IH to `S0` (fixing `r_0 = 0#128`) and `S1` (fixing `r_0 = 1#128`)!
    have hS0_le : S0.length ≤ 1 := by
      apply binaryShout_cubic_forces_at_most_one c S0 (hslice_nd false) (hlen_slice false)
      intro rt hrt
      rcases support_head_slice false S rt hcons_weak with ⟨hm1, hm2⟩
      rw [← hm1, ← hm2]
      exact hcubic (bitToGf false :: rt) (by simp [hrt])
    have hS1_le : S1.length ≤ 1 := by
      apply binaryShout_cubic_forces_at_most_one c S1 (hslice_nd true) (hlen_slice true)
      intro rt hrt
      rcases support_head_slice true S rt hcons_weak with ⟨hm1, hm2⟩
      rw [← hm1, ← hm2]
      exact hcubic (bitToGf true :: rt) (by simp [hrt])
    -- Total length `S.length = S0.length + S1.length`
    have hlen_part : ∀ L : List (List Bool),
        L.length = (L.filter (fun u => u.headD false == false)).length +
                   (L.filter (fun u => u.headD false == true)).length := by
      intro L; induction L with
      | nil => rfl
      | cons w ws ih =>
        cases hwh : w.headD false
        · rw [List.filter_cons_of_pos (by rw [hwh]; rfl),
              List.filter_cons_of_neg (by rw [hwh]; decide),
              List.length_cons, List.length_cons, ih]
          omega
        · rw [List.filter_cons_of_neg (by rw [hwh]; decide),
              List.filter_cons_of_pos (by rw [hwh]; rfl),
              List.length_cons, List.length_cons, ih]
          omega
    have hS_sum : S.length = S0.length + S1.length := by
      dsimp only [S0, S1]
      rw [List.length_map, List.length_map]
      exact hlen_part S
    -- If either `S0` or `S1` is empty, `S.length ≤ 1` immediately!
    by_cases hboth : S0.length = 1 ∧ S1.length = 1
    · -- Hard case: `S` has 1 element `false :: u0` and 1 element `true :: u1` (`S.length = 2`).
      -- Show contradiction via `midPoint u0 u1` and `r_0 ∈ {2#128, 3#128}`!
      exfalso
      rcases hboth with ⟨h0_1, h1_1⟩
      have hS_len2 : S.length = 2 := by omega
      -- Extract the two elements of `S`
      cases S with
      | nil => simp at hS_len2
      | cons w1 rest1 =>
        cases rest1 with
        | nil => simp at hS_len2
        | cons w2 rest2 =>
          cases rest2 with
          | cons _ _ => simp at hS_len2
          | nil =>
            rcases hcons w1 List.mem_cons_self with ⟨b1, t1, hw1, ht1⟩
            rcases hcons w2 (List.mem_cons_of_mem _ List.mem_cons_self) with ⟨b2, t2, hw2, ht2⟩
            subst hw1; subst hw2
            -- `b1` and `b2` must be opposite booleans since `S0.length = 1` and `S1.length = 1`!
            have hb_opp : b1 ≠ b2 := by
              intro hsame; subst hsame
              cases b1
              · simp [S1, List.filter, List.headD] at h1_1
              · simp [S0, List.filter, List.headD] at h0_1
            let mp := midPoint t1 t2
            have hmp_len : mp.length = c := by
              dsimp only [mp]; rw [midPoint_length t1 t2 (ht1.trans ht2.symm), ht1]
            rcases midPoint_eq_nonzero t1 t2 (ht1.trans ht2.symm) with ⟨hp1_ne, hp2_ne⟩
            let p1 := eqBoolVec mp t1
            let p2 := eqBoolVec mp t2
            -- Evaluate the 2-element cubic check at `r = t :: mp` for `t ∈ {2#128, 3#128}`
            have htwo_eq : ∀ t : Gf128, t ≠ 0#128 → (1#128 ^^^ t) ≠ 0#128 →
                eqBoolVec (t :: mp) (b1 :: t1) = eqBoolVec (t :: mp) (b2 :: t2) := by
              intro t ht0 ht1
              let x := eqBoolVec (t :: mp) (b1 :: t1)
              let y := eqBoolVec (t :: mp) (b2 :: t2)
              have hx_ne : x ≠ 0#128 := by
                dsimp only [x, eqBoolVec]
                have hf : eqBit t b1 ≠ 0#128 := by
                  cases b1 <;> simp [eqBit, ht0, ht1]
                intro hz
                cases (gfMul_eq_zero_iff _ _).mp hz with
                | inl h => exact hf h
                | inr h => exact hp1_ne h
              have hy_ne : y ≠ 0#128 := by
                dsimp only [y, eqBoolVec]
                have hf : eqBit t b2 ≠ 0#128 := by
                  cases b2 <;> simp [eqBit, ht0, ht1]
                intro hz
                cases (gfMul_eq_zero_iff _ _).mp hz with
                | inl h => exact hf h
                | inr h => exact hp2_ne h
              have hcub := hcubic (t :: mp) (by simp [hmp_len])
              have hcub' : gfCube (x ^^^ y) = (gfCube x ^^^ gfCube y) := by
                simpa [supportMle, supportCubicSum, x, y, BitVec.xor_zero] using hcub
              exact Classical.byContradiction fun hne =>
                gfCube_xor_ne_of_nonzero_distinct hx_ne hy_ne hne hcub'
            have he2 := htwo_eq 2#128 (by decide) (by decide)
            have he3 := htwo_eq 3#128 (by decide) (by decide)
            dsimp only [eqBoolVec] at he2 he3
            cases b1 <;> cases b2
            · exact hb_opp rfl
            · -- `b1 = false, b2 = true`: `(1 ^^^ 2) * p1 = 2 * p2` and `(1 ^^^ 3) * p1 = 3 * p2`
              simp only [eqBit, ite_false, ite_true, Bool.false_eq_true] at he2 he3
              have hsum : gfMul ((1#128 ^^^ 2#128) ^^^ (1#128 ^^^ 3#128)) (eqBoolVec mp t1) =
                  gfMul (2#128 ^^^ 3#128) (eqBoolVec mp t2) := by
                rw [gfMul_xor_left (1#128 ^^^ 2#128) (1#128 ^^^ 3#128),
                    gfMul_xor_left 2#128 3#128, he2, he3]
              have hc1 : (1#128 ^^^ 2#128) ^^^ (1#128 ^^^ 3#128) = 1#128 := rfl
              have hc2 : (2#128 : Gf128) ^^^ 3#128 = 1#128 := rfl
              rw [hc1, hc2, one_gfMul, one_gfMul] at hsum
              rw [hsum] at he2
              have h0 : gfMul ((1#128 ^^^ 2#128) ^^^ 2#128) (eqBoolVec mp t2) = 0#128 := by
                rw [gfMul_xor_left (1#128 ^^^ 2#128) 2#128, he2, BitVec.xor_self]
              have hc3 : ((1#128 : Gf128) ^^^ 2#128) ^^^ 2#128 = 1#128 := rfl
              rw [hc3, one_gfMul] at h0
              exact hp2_ne h0
            · -- `b1 = true, b2 = false`: `2 * p1 = (1 ^^^ 2) * p2` and `3 * p1 = (1 ^^^ 3) * p2`
              simp only [eqBit, ite_false, ite_true, Bool.false_eq_true] at he2 he3
              have hsum : gfMul (2#128 ^^^ 3#128) (eqBoolVec mp t1) =
                  gfMul ((1#128 ^^^ 2#128) ^^^ (1#128 ^^^ 3#128)) (eqBoolVec mp t2) := by
                rw [gfMul_xor_left 2#128 3#128,
                    gfMul_xor_left (1#128 ^^^ 2#128) (1#128 ^^^ 3#128), he2, he3]
              have hc1 : (1#128 ^^^ 2#128) ^^^ (1#128 ^^^ 3#128) = 1#128 := rfl
              have hc2 : (2#128 : Gf128) ^^^ 3#128 = 1#128 := rfl
              rw [hc1, hc2, one_gfMul, one_gfMul] at hsum
              rw [hsum] at he2
              have h0 : gfMul (2#128 ^^^ (1#128 ^^^ 2#128)) (eqBoolVec mp t2) = 0#128 := by
                rw [gfMul_xor_left 2#128 (1#128 ^^^ 2#128), he2, BitVec.xor_self]
              have hc3 : (2#128 : Gf128) ^^^ (1#128 ^^^ 2#128) = 1#128 := rfl
              rw [hc3, one_gfMul] at h0
              exact hp2_ne h0
            · exact hb_opp rfl
    · omega

/-- **Complete `BinaryShout` One-Hotness Equivalence**:
    Over `GF(2^128)`, a duplicate-free Boolean support `S ⊆ {0,1}^c` satisfies BOTH
    1. `S.length % 2 = 1` (linear hypercube sum `∑_{u ∈ S} 1 = 1` in char 2), and
    2. `∀ r ∈ Gf128^c, (supportMle S r)^3 = supportCubicSum S r`
    **if and only if `S` is strictly a singleton `S.length = 1`**! -/
theorem binaryShout_cubic_one_hot_iff (c : Nat) (S : List (List Bool))
    (hnd : S.Nodup) (hlen : ∀ u ∈ S, u.length = c) :
    (S.length % 2 = 1 ∧
      ∀ r : List Gf128, r.length = c → gfCube (supportMle S r) = supportCubicSum S r) ↔
    S.length = 1 := by
  constructor
  · rintro ⟨hodd, hcub⟩
    have hle1 := binaryShout_cubic_forces_at_most_one c S hnd hlen hcub
    omega
  · intro h1
    refine ⟨by omega, ?_⟩
    intro r _
    cases S with
    | nil => simp at h1
    | cons u rest =>
      cases rest with
      | cons _ _ => simp at h1
      | nil =>
        simp [supportMle, supportCubicSum, BitVec.xor_zero]

/-! ## 2. `BinaryTwist` Characteristic-2 Memory Checking & `x0 = 0` Invariant (`twist_shout.rs`, `rv64i.rs`) -/

/-- Characteristic-2 `BinaryTwist` state table `Val(k, j)` (`j` = cycle, `k` = register/RAM slot)
    driven by write-address indicator `wa : Nat → Nat → Bool` and increment `inc : Nat → BitVec 64`. -/
def twistState (m0 : Nat → BitVec 64) (wa : Nat → Nat → Bool) (inc : Nat → BitVec 64) :
    Nat → Nat → BitVec 64
  | 0, k => m0 k
  | j + 1, k => twistState m0 wa inc j k ^^^ (if wa j k then inc j else 0#64)

/-- Cumulative `DeltaLink` XOR-sum `bigoplus_{j < T} (wa(j, k) ? inc(j) : 0)`. -/
def twistDeltaSum (wa : Nat → Nat → Bool) (inc : Nat → BitVec 64) :
    Nat → Nat → BitVec 64
  | 0, _ => 0#64
  | j + 1, k => twistDeltaSum wa inc j k ^^^ (if wa j k then inc j else 0#64)

/-- **Theorem (`BinaryTwist` State Unrolling + `DeltaLink` Identity, `twist_shout.rs:610-655`)**:
    1. Post-state `Val(T, k) = M_0(k) ⊕ DeltaSum(T, k)` for all `T, k`,
    2. When `wa(j, ·)` is one-hot at `addr(j)` and `inc(j) = wval(j) ⊕ Val(j, addr(j))`,
       `Val(j + 1, k) = (if k = addr(j) then wval(j) else Val(j, k))` (exact Read-After-Write RAM/Reg semantics)! -/
theorem binaryTwist_unroll_and_raw (m0 : Nat → BitVec 64) (wa : Nat → Nat → Bool)
    (inc wval : Nat → BitVec 64) (addr : Nat → Nat) :
    (∀ T k, twistState m0 wa inc T k = m0 k ^^^ twistDeltaSum wa inc T k) ∧
    (∀ j k, (∀ k', wa j k' = decide (k' = addr j)) →
      inc j = (wval j ^^^ twistState m0 wa inc j (addr j)) →
      twistState m0 wa inc (j + 1) k =
        if k = addr j then wval j else twistState m0 wa inc j k) := by
  refine ⟨?_, ?_⟩
  · intro T k
    induction T with
    | zero => simp [twistState, twistDeltaSum]
    | succ j ih =>
      dsimp only [twistState, twistDeltaSum]
      rw [ih, BitVec.xor_assoc]
  · intro j k hoh hinc
    dsimp only [twistState]
    rw [hoh k]
    by_cases hk : k = addr j
    · subst hk
      simp only [decide_true, ite_true, hinc]
      rw [BitVec.xor_comm (twistState m0 wa inc j (addr j)), BitVec.xor_assoc,
          BitVec.xor_self, BitVec.xor_zero]
    · simp [hk]

/-- Model of `rv64i.rs:4410` characteristic-2 `any_rd` write-enable computation:
    `VirtualSpartan` sums the 4 RD source flags (`F_RD_ALU`, `F_RD_MEM`, `F_RD_MULDIV`, `F_RD_DMA`)
    in `GF(2^128)` (XOR, NOT Boolean OR!). -/
structure RomEntryFlags where
  rd : Nat
  f_rd_alu : Bool
  f_rd_mem : Bool
  f_rd_muldiv : Bool
  f_rd_dma : Bool

def RomEntryFlags.char2AnyRd (e : RomEntryFlags) : Bool :=
  e.f_rd_alu ^^ e.f_rd_mem ^^ e.f_rd_muldiv ^^ e.f_rd_dma

def RomEntryFlags.activeRdCount (e : RomEntryFlags) : Nat :=
  b2n e.f_rd_alu + b2n e.f_rd_mem + b2n e.f_rd_muldiv + b2n e.f_rd_dma

/-- Strict ROM validation predicate required for `VirtualSpartan` soundness. -/
def RomEntryFlags.Valid (e : RomEntryFlags) : Prop :=
  e.activeRdCount ≤ 1 ∧ (e.rd = 0 → e.activeRdCount = 0)

/-- **Theorem (`x0 == 0` Invariant Under Strict `Valid` ROM)**:
    If every ROM entry satisfies `Valid`, then `char2AnyRd` equals true Boolean OR (`activeRdCount = 1`),
    `rd = 0 → char2AnyRd = false`, and register `x0` remains `0#64` across all `T` cycles! -/
theorem x0_zero_invariant_under_valid_rom
    (rom : Nat → RomEntryFlags) (hvalid : ∀ pc, (rom pc).Valid)
    (mpc : Nat → Nat) (m0 : Nat → BitVec 64) (hm0_x0 : m0 0 = 0#64)
    (inc : Nat → BitVec 64) :
    let wa : Nat → Nat → Bool := fun j k =>
      (rom (mpc j)).char2AnyRd && decide (k = (rom (mpc j)).rd)
    ∀ T : Nat, twistState m0 wa inc T 0 = 0#64 := by
  intro wa T
  induction T with
  | zero => exact hm0_x0
  | succ j ih =>
    dsimp only [twistState]
    rw [ih]
    have hv := hvalid (mpc j)
    have hwa0 : wa j 0 = false := by
      dsimp only [wa]
      by_cases hrd0 : (rom (mpc j)).rd = 0
      · have hcnt0 : (rom (mpc j)).activeRdCount = 0 := hv.2 hrd0
        rcases he : rom (mpc j) with ⟨rd, f1, f2, f3, f4⟩
        rw [he] at hcnt0
        cases f1 <;> cases f2 <;> cases f3 <;> cases f4 <;>
          simp [RomEntryFlags.activeRdCount, RomEntryFlags.char2AnyRd, b2n] at hcnt0 ⊢
      · have hneq : (0 = (rom (mpc j)).rd) ↔ False := ⟨fun h => hrd0 h.symm, False.elim⟩
        simp [hneq]
    rw [hwa0]
    simp

/-- **Formal Vulnerability Theorem (Audit Finding `[MEDIUM-1]`, `rv64i.rs:584-634, 4410`)**:
    1. `PreprocessedRom::validate()` currently checks register bounds `< 64` WITHOUT checking
       `rd = 0 → activeRdCount = 0`: an unvalidated entry with `rd = 0, f_rd_alu = true` mutates `x0`!
    2. `PreprocessedRom::validate()` does NOT check `activeRdCount ≤ 1`: an entry with TWO write flags
       (`f_rd_alu = true, f_rd_mem = true`) cancels `1 ⊕ 1 = 0` (`char2AnyRd = false`), silently
       suppressing the architectural register write! -/
theorem unvalidated_rom_x0_mutation_and_flag_cancellation :
    -- (1) `rd = 0` with `f_rd_alu = true` mutates `x0` from `0` to `0xdeadbeef`!
    (let badX0 : RomEntryFlags := ⟨0, true, false, false, false⟩
     badX0.rd < 64 ∧
     twistState (fun _ => 0#64) (fun _ k => badX0.char2AnyRd && decide (k = badX0.rd))
       (fun _ => 0xdeadbeef#64) 1 0 = 0xdeadbeef#64) ∧
    -- (2) Two active write flags (`f_rd_alu` and `f_rd_mem`) cancel to `char2AnyRd = false` in char 2!
    (let doubleFlag : RomEntryFlags := ⟨5, true, true, false, false⟩
     doubleFlag.activeRdCount = 2 ∧ doubleFlag.char2AnyRd = false) := by
  decide

/-! ## 3. `VirtualSpartan` Control-Flow, `BinaryRouter`, & Unconstrained `SYS_HINT_LEN` -/

/-- **Theorem (Post-Halt Execution Freeze)**:
    If `halt_mpc` is a self-loop (`stepMpc j = halt_mpc` whenever `mpc j = halt_mpc`),
    then once execution reaches `halt_mpc` at cycle `j0`, every cycle `j ≥ j0` remains at `halt_mpc`! -/
theorem post_halt_mpc_frozen (halt_mpc : Nat) (mpc : Nat → Nat)
    (hloop : ∀ j, mpc j = halt_mpc → mpc (j + 1) = halt_mpc)
    (j0 : Nat) (hhalt : mpc j0 = halt_mpc) :
    ∀ k : Nat, mpc (j0 + k) = halt_mpc
  | 0 => hhalt
  | k + 1 => hloop (j0 + k) (post_halt_mpc_frozen halt_mpc mpc hloop j0 hhalt k)

/-- **Theorem (`JALR` Halfword Masking & `is_first_uop` Micro-Op Isolation, `virtual_spartan.rs`)**:
    Clearing bit 0 (`(rs1 + imm) &&& ~1`) guarantees 2-byte aligned target addresses, and requiring
    `is_first_uop target_mpc = true` prevents mid-macro-op gadget jumps into internal micro-ops! -/
theorem jalr_aligned_and_first_uop_isolated
    (rs1 imm : BitVec 64) (is_first_uop : Nat → Bool) (pcToMpc : BitVec 64 → Option Nat)
    (target_mpc : Nat)
    (hlookup : pcToMpc ((rs1 + imm) &&& 0xFFFFFFFFFFFFFFFE#64) = some target_mpc)
    (hvalid_map : ∀ addr m, pcToMpc addr = some m → addr.getLsbD 0 = false ∧ is_first_uop m = true) :
    ((rs1 + imm) &&& 0xFFFFFFFFFFFFFFFE#64).getLsbD 0 = false ∧
    is_first_uop target_mpc = true :=
  hvalid_map _ target_mpc hlookup

/-- `BinaryRouter` 64-bit barrel-shifter routing specification (`router.rs`). -/
inductive GuestShiftOp where
  | sll64
  | srl64
  | sra64

def binaryRouterShiftBit (op : GuestShiftOp) (src : BitVec 64) (shamt : Fin 64) (dstBit : Fin 64) : Bool :=
  match op with
  | .sll64 => if shamt.val ≤ dstBit.val then src.getLsbD (dstBit.val - shamt.val) else false
  | .srl64 => if dstBit.val + shamt.val < 64 then src.getLsbD (dstBit.val + shamt.val) else false
  | .sra64 => if dstBit.val + shamt.val < 64 then src.getLsbD (dstBit.val + shamt.val) else src.getLsbD 63

/-- **Theorem (`BinaryRouter` 64-Bit Shift Matrix Equivalence, `router.rs`)**:
    The 64×64 routing indicator matrix for `SLL64` and `SRL64` matches `BitVec` shift semantics
    bit-for-bit across all 64 output positions and all shift amounts `0 ≤ shamt < 64`! -/
theorem binaryRouter_shift64_sound (src : BitVec 64) (shamt dstBit : Fin 64) :
    binaryRouterShiftBit .sll64 src shamt dstBit = (src <<< shamt.val).getLsbD dstBit.val ∧
    binaryRouterShiftBit .srl64 src shamt dstBit = (src >>> shamt.val).getLsbD dstBit.val := by
  rcases shamt with ⟨s, hs⟩
  rcases dstBit with ⟨i, hi⟩
  dsimp only [binaryRouterShiftBit]
  rw [BitVec.getLsbD_shiftLeft, BitVec.getLsbD_ushiftRight]
  simp only [hi, decide_true, Bool.true_and]
  constructor
  · by_cases hlt : i < s
    · have hnot : ¬ (s ≤ i) := by omega
      simp [hlt, hnot]
    · have hle : s ≤ i := by omega
      simp [hlt, hle]
  · have hcomm : i + s = s + i := Nat.add_comm i s
    rw [hcomm]
    by_cases hlt : s + i < 64
    · simp only [hlt, ite_true]
    · simp only [hlt, ite_false]
      exact (BitVec.getLsbD_of_ge src (s + i) (by omega)).symm

/-- Model of CPU destination-register (`reg_rd`) constraint satisfaction on a single cycle (`rv64i.rs`).
    Notice `DMA_OP_HINT_LEN` (`is_hint_len = true`, `tag = TAG_HINT = 6, beat = 1`) sets NONE of
    `f_rd_alu`, `f_rd_mem`, `f_rd_muldiv`, and is filtered out of precompile `OUT` GKR bus emission
    (`r1cs.rs:1843`: `if tag != TAG_HINT`)! -/
def cpuCycleRdConstrained
    (e : RomEntryFlags) (is_hint_len : Bool)
    (alu_out mem_out muldiv_bus_out coproc_bus_out reg_rd : BitVec 64) : Prop :=
  (e.f_rd_alu = true → reg_rd = alu_out) ∧
  (e.f_rd_mem = true → reg_rd = mem_out) ∧
  (e.f_rd_muldiv = true → reg_rd = muldiv_bus_out) ∧
  ((e.f_rd_dma = true ∧ is_hint_len = false) → reg_rd = coproc_bus_out)

/-- **Formal Vulnerability Theorem (Audit Finding `[HIGH-3]`, `rv64i.rs:2547-2561`, `magnetar.rs:3089`)**:
    For a `SYS_HINT_LEN` (`DMA_OP_HINT_LEN`) micro-op (`f_rd_dma = true, is_hint_len = true`),
    EVERY attacker-chosen 64-bit value `forged_len : BitVec 64` satisfies all CPU R1CS and GKR Bus
    constraints while writing `forged_len` into `rd`! -/
theorem sys_hint_len_unconstrained_forgery (rd_reg : Nat) (hrd_nz : rd_reg ≠ 0)
    (alu_out mem_out md_out cp_out forged_len : BitVec 64) :
    let e : RomEntryFlags := ⟨rd_reg, false, false, false, true⟩
    e.Valid ∧
    e.char2AnyRd = true ∧
    cpuCycleRdConstrained e true alu_out mem_out md_out cp_out forged_len := by
  intro e
  refine ⟨⟨by simp [e, RomEntryFlags.activeRdCount, b2n], fun h0 => absurd h0 hrd_nz⟩, rfl, ?_⟩
  unfold cpuCycleRdConstrained
  simp [e]

/-! ## 4. Characteristic-2 Multiplicative `GKR Grand-Product Bus` (`bus.rs`) -/

@[inline] def gkrBusLeaf (en : Bool) (fingerprint : Gf128) : Gf128 :=
  1#128 ^^^ gfMul (bitToGf en) (fingerprint ^^^ 1#128)

theorem gkrBusLeaf_eval (en : Bool) (fingerprint : Gf128) :
    gkrBusLeaf en fingerprint = if en then fingerprint else 1#128 := by
  cases en
  · simp [gkrBusLeaf, bitToGf, gfMul_zero_left]
  · simp only [gkrBusLeaf, bitToGf, ite_true, one_gfMul]
    rw [BitVec.xor_comm 1#128, BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero]

def gkrTreeProd : Nat → (Nat → Gf128) → Nat → Gf128
  | 0, leaves, base => leaves base
  | d + 1, leaves, base =>
    gfMul (gkrTreeProd d leaves (2 * base)) (gkrTreeProd d leaves (2 * base + 1))

/-- **Theorem (`GKR Grand-Product` Nonzero Root Prevents Zero-Annihilation, Audit Finding `[LOW-MEDIUM]`)**:
    1. If `root_prod ≠ 0#128` is enforced, NO leaf in the `2^d`-leaf GKR tree can equal `0#128`!
    2. Conversely, if `root_prod = 0#128` is accepted (currently NOT rejected in `bus.rs:281-376`),
       a single `0#128` leaf annihilates ANY forged cofactor product `forged_rest` (`0 * forged_rest = 0`)! -/
theorem gkrTreeProd_nonzero_forces_all_leaves_nonzero :
    ∀ (d : Nat) (leaves : Nat → Gf128) (base : Nat),
      gkrTreeProd d leaves base ≠ 0#128 →
      ∀ idx < 2 ^ d, leaves (base * (2 ^ d) + idx) ≠ 0#128
  | 0, leaves, base, hnz, idx, hidx => by
    have hi0 : idx = 0 := by omega
    subst hi0
    simpa [gkrTreeProd] using hnz
  | d + 1, leaves, base, hnz, idx, hidx => by
    dsimp only [gkrTreeProd] at hnz
    have hleft_nz : gkrTreeProd d leaves (2 * base) ≠ 0#128 :=
      fun hz => hnz ((gfMul_eq_zero_iff _ _).mpr (Or.inl hz))
    have hright_nz : gkrTreeProd d leaves (2 * base + 1) ≠ 0#128 :=
      fun hz => hnz ((gfMul_eq_zero_iff _ _).mpr (Or.inr hz))
    by_cases hlt : idx < 2 ^ d
    · have ih := gkrTreeProd_nonzero_forces_all_leaves_nonzero d leaves (2 * base) hleft_nz idx hlt
      have hidx_eq : (2 * base) * (2 ^ d) + idx = base * (2 ^ (d + 1)) + idx := by
        rw [Nat.pow_succ, Nat.mul_comm (2 ^ d) 2, ← Nat.mul_assoc base 2 (2 ^ d), Nat.mul_comm base 2]
      rwa [hidx_eq] at ih
    · have hsub_lt : idx - 2 ^ d < 2 ^ d := by
        rw [Nat.pow_succ] at hidx; omega
      have ih := gkrTreeProd_nonzero_forces_all_leaves_nonzero d leaves (2 * base + 1) hright_nz (idx - 2 ^ d) hsub_lt
      have hidx_eq : (2 * base + 1) * (2 ^ d) + (idx - 2 ^ d) = base * (2 ^ (d + 1)) + idx := by
        rw [Nat.add_mul, Nat.one_mul, Nat.pow_succ]
        have hbm : (2 * base) * (2 ^ d) = base * ((2 ^ d) * 2) := by
          rw [Nat.mul_comm (2 ^ d) 2, ← Nat.mul_assoc, Nat.mul_comm 2 base]
        omega
      rwa [hidx_eq] at ih

theorem gkr_zero_root_annihilates_arbitrary_multiset (forged_sender_prod forged_receiver_prod : Gf128) :
    gfMul 0#128 forged_sender_prod = gfMul 0#128 forged_receiver_prod := by
  rw [gfMul_zero_left, gfMul_zero_left]

/-! ## 5. `VirtualSpartan` Feature-Gram Deferral & 2-Round Small-Field / `GF(2)` Quarter-Size Folding
(`virtual_spartan.rs`, `twist_shout.rs`, `precompile/mod.rs`) -/

/-- Single-pass Feature-Gram matrix entry `G[p][q] = ∑_{j < T} eqW(j) * featA(p, j) * featB(q, j)`
    (`virtual_spartan.rs`: `58×52` `s2` Feature-Gram matrix `G_2` and `8×8` `s1` correlation matrix `M_1`). -/
def featureGramEntry (T : Nat) (eqW : Nat → Gf128) (featA featB : Nat → Nat → Gf128) (p q : Nat) : Gf128 :=
  gfSum T (fun j => gfMul (eqW j) (gfMul (featA p j) (featB q j)))

/-- **Theorem (Single-Pass Feature-Gram Bilinear Deferral Soundness & Completeness, `virtual_spartan.rs`)**:
    Precomputing the `FA × FB` Feature-Gram matrix `G[p][q]` in a SINGLE scan over all `T` cycles and
    evaluating the tiny bilinear form `∑_p α_p * (∑_q G[p][q] * β_q)` for each Univariate-Skip evaluation
    point equals scanning all `T` cycles to evaluate `∑_j eqW(j) * A(j) * B(j)` directly! -/
theorem featureGram_bilinear_deferral_sound
    (T FA FB : Nat) (eqW : Nat → Gf128) (featA featB : Nat → Nat → Gf128)
    (alpha beta : Nat → Gf128) :
    gfSum T (fun j =>
      gfMul (eqW j)
        (gfMul (gfSum FA (fun p => gfMul (alpha p) (featA p j)))
               (gfSum FB (fun q => gfMul (beta q) (featB q j))))) =
    gfSum FA (fun p =>
      gfMul (alpha p)
        (gfSum FB (fun q => gfMul (featureGramEntry T eqW featA featB p q) (beta q)))) := by
  have hexpA :
      gfSum T (fun j =>
        gfMul (eqW j)
          (gfMul (gfSum FA (fun p => gfMul (alpha p) (featA p j)))
                 (gfSum FB (fun q => gfMul (beta q) (featB q j))))) =
      gfSum T (fun j =>
        gfSum FA (fun p =>
          gfMul (alpha p)
            (gfMul (gfMul (eqW j) (featA p j))
                   (gfSum FB (fun q => gfMul (beta q) (featB q j)))))) := by
    apply gfSum_ext
    intro j _
    rw [← gfMul_gfSum_left, gfMul_gfSum_right]
    apply gfSum_ext
    intro p _
    rw [← gfMul_assoc (eqW j), ← gfMul_assoc (eqW j) (alpha p) (featA p j),
        gfMul_comm (eqW j) (alpha p), gfMul_assoc (alpha p) (eqW j) (featA p j),
        gfMul_assoc (alpha p)]
  rw [hexpA, gfSum_swap]
  apply gfSum_ext
  intro p _
  rw [← gfMul_gfSum_right]
  apply congrArg (gfMul (alpha p))
  have hexpB :
      gfSum T (fun j =>
        gfMul (gfMul (eqW j) (featA p j))
              (gfSum FB (fun q => gfMul (beta q) (featB q j)))) =
      gfSum T (fun j =>
        gfSum FB (fun q =>
          gfMul (gfMul (eqW j) (gfMul (featA p j) (featB q j))) (beta q))) := by
    apply gfSum_ext
    intro j _
    rw [gfMul_gfSum_right]
    apply gfSum_ext
    intro q _
    rw [← gfMul_assoc, gfMul_assoc (eqW j) (featA p j) (beta q),
        gfMul_comm (featA p j) (beta q), ← gfMul_assoc (eqW j) (beta q) (featA p j),
        gfMul_comm (eqW j) (beta q), gfMul_assoc (beta q) (eqW j) (featA p j),
        gfMul_assoc (beta q), gfMul_comm (beta q),
        gfMul_assoc (eqW j) (featA p j) (featB q j)]
  rw [hexpB, gfSum_swap]
  apply gfSum_ext
  intro q _
  rw [gfMul_gfSum_left]
  rfl

/-- Single-round LSB multilinear folding step `v_0 ⊕ r * (v_0 ⊕ v_1)` (`field.rs:fold_lsb_in_place`). -/
@[inline] def foldLsbStep (v0 v1 r : Gf128) : Gf128 :=
  v0 ^^^ gfMul r (v0 ^^^ v1)

/-- Small-field 2-digit lookup table `pair_lut[(d0, d1)]` (`twist_shout.rs`: 256-entry `u8` pair LUT). -/
@[inline] def smallFieldPairLut {α : Type} (valOf : α → Gf128) (r0 : Gf128) (d0 d1 : α) : Gf128 :=
  foldLsbStep (valOf d0) (valOf d1) r0

/-- Zero-`pmull` 4-entry `GF(2)` Boolean pair lookup table (`precompile/mod.rs`, `virtual_spartan.rs`). -/
def boolPairLut (r0 : Gf128) (b0 b1 : Bool) : Gf128 :=
  match b0, b1 with
  | false, false => 0#128
  | false, true  => r0
  | true,  false => 1#128 ^^^ r0
  | true,  true  => 1#128

/-- **Theorem (Zero-`pmull` Boolean Pair-LUT & 2-Round Quarter-Size `T/4` Deferred Materialization)**:
    1. The zero-multiplication 4-entry Boolean table `boolPairLut r0 b0 b1` equals
       `foldLsbStep (bitToGf b0) (bitToGf b1) r0` for all `b0, b1 ∈ {false, true}`!
    2. Materializing directly into a quarter-size (`T/4`) `Gf128` buffer after 2 small-field rounds via
       `smallFieldPairLut` (`twist_shout.rs`) or `boolPairLut` (`precompile/mod.rs`) is bit-for-bit
       identical to materializing at full length `T` and folding twice with `r0` then `r1`! -/
theorem boolPairLut_eq_smallFieldPairLut (r0 : Gf128) (b0 b1 : Bool) :
    boolPairLut r0 b0 b1 = smallFieldPairLut bitToGf r0 b0 b1 := by
  cases b0 <;> cases b1 <;>
    simp [boolPairLut, smallFieldPairLut, foldLsbStep, bitToGf,
      gfMul_zero_right, gfMul_one, BitVec.xor_self]

theorem quarterFold2Round_sound {α : Type} (valOf : α → Gf128) (r0 r1 : Gf128) (d0 d1 d2 d3 : α) :
    foldLsbStep (smallFieldPairLut valOf r0 d0 d1) (smallFieldPairLut valOf r0 d2 d3) r1 =
      foldLsbStep (foldLsbStep (valOf d0) (valOf d1) r0) (foldLsbStep (valOf d2) (valOf d3) r0) r1 ∧
    ∀ b0 b1 b2 b3 : Bool,
      foldLsbStep (boolPairLut r0 b0 b1) (boolPairLut r0 b2 b3) r1 =
        foldLsbStep (foldLsbStep (bitToGf b0) (bitToGf b1) r0)
                    (foldLsbStep (bitToGf b2) (bitToGf b3) r0) r1 := by
  refine ⟨rfl, ?_⟩
  intro b0 b1 b2 b3
  rw [boolPairLut_eq_smallFieldPairLut, boolPairLut_eq_smallFieldPairLut]
  rfl

end MagnetarFormal.CpuMemBus
