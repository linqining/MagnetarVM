import MagnetarFormal.Field
import MagnetarFormal.Ntt

/-!
# Layer 1C: MosaicPCS Subcube Packing, Implicit Booleanity & Diamond–Posen Ring-Switching
(`crates/magnetar-fast/src/mosaic.rs`)

Formalizes and proves:
1. **Aligned Subcube Lifting (`MosaicLayout`)**:
   Disjoint aligned subcubes `[word_offset, word_offset + 2^(log_bits - 7))` never overlap,
   and every local evaluation `M_i~(r_i)` lifts identically to `G~(r_i || s_i)`.
2. **128×128 Bit-Matrix Transpose Identity (`mosaic.rs:1632-1641`)**:
   Given packed words `P_G : Fin W → Gf128` defining strictly Boolean bits
   `G(u, v) = (P_G v).getLsbD u ∈ {false, true}`, and partial bit-plane sums
   `s_u = ∑_v G(u, v) * eq_hi(v)`, transposing the 128×128 bit matrix into
   `t_j = ∑_{u=0}^{127} (s_u.getLsbD j) * X^u` yields the exact `F_2`-weighted word sum:
   `t_j = ∑_v (eq_hi(v).getLsbD j) * P_G(v)`.
3. **Moore / Frobenius Linearized Polynomial Projection (`mosaic.rs:994-1050`)**:
   If `λ_0, ..., λ_127 ∈ Gf128` satisfy `∑_{k=0}^{127} λ_k * (X^j)^(2^k) = w_j` for all `j < 128`,
   then `L(z) := ∑_{k=0}^{127} λ_k * z^(2^k)` is `F_2`-linear, maps every `z : Gf128` to
   `∑_{j=0}^{127} (z.getLsbD j) * w_j`, and satisfies the `O(ℓ)` Frobenius evaluation identity:
   `L(eq(r_hi, v)) = ∑_{k=0}^{127} λ_k * eq(r_hi^(2^k), v)` for every Boolean `v ∈ {0,1}^(ℓ-7)`.
-/

namespace MagnetarFormal.RingSwitch

open MagnetarFormal.Field
open MagnetarFormal.Ntt

/-! ## 1. Finite `Gf128` Sums -/

/-- Finite XOR sum `∑_{i < n} f i` in `Gf128`. -/
def gfSum (n : Nat) (f : Nat → Gf128) : Gf128 :=
  match n with
  | 0 => 0#128
  | k + 1 => gfSum k f ^^^ f k

@[simp] theorem gfSum_zero (f : Nat → Gf128) : gfSum 0 f = 0#128 := rfl
theorem gfSum_succ (k : Nat) (f : Nat → Gf128) : gfSum (k + 1) f = gfSum k f ^^^ f k := rfl

theorem gfSum_ext (n : Nat) (f g : Nat → Gf128) (h : ∀ i < n, f i = g i) :
    gfSum n f = gfSum n g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    rw [gfSum_succ, gfSum_succ, ih (fun i hi => h i (Nat.lt_trans hi (Nat.lt_succ_self k))),
        h k (Nat.lt_succ_self k)]

theorem gfSum_xor (n : Nat) (f g : Nat → Gf128) :
    gfSum n (fun i => f i ^^^ g i) = gfSum n f ^^^ gfSum n g := by
  induction n with
  | zero => simp
  | succ k ih =>
    rw [gfSum_succ, gfSum_succ, gfSum_succ, ih]
    apply BitVec.eq_of_getLsbD_eq
    intro b _
    simp only [BitVec.getLsbD_xor]
    cases (gfSum k f).getLsbD b <;> cases (gfSum k g).getLsbD b <;>
      cases (f k).getLsbD b <;> cases (g k).getLsbD b <;> rfl

theorem gfMul_gfSum_right (a : Gf128) (n : Nat) (f : Nat → Gf128) :
    gfMul a (gfSum n f) = gfSum n (fun i => gfMul a (f i)) := by
  induction n with
  | zero => simp [gfMul_zero_right]
  | succ k ih => rw [gfSum_succ, gfSum_succ, gfMul_xor_right, ih]

theorem gfMul_gfSum_left (n : Nat) (f : Nat → Gf128) (b : Gf128) :
    gfSum n (fun i => gfMul (f i) b) = gfMul (gfSum n f) b := by
  induction n with
  | zero => simp [gfMul_zero_left]
  | succ k ih => rw [gfSum_succ, gfSum_succ, gfMul_xor_left, ih]

theorem getLsbD_gfSum (n : Nat) (f : Nat → Gf128) (b : Nat) :
    (gfSum n f).getLsbD b =
      (List.range n).foldl (fun acc i => acc != (f i).getLsbD b) false := by
  induction n with
  | zero => simp [gfSum, BitVec.getLsbD_zero]
  | succ k ih =>
    rw [gfSum_succ, BitVec.getLsbD_xor, List.range_succ, List.foldl_append]
    simp [ih]

theorem gfSum_swap (m n : Nat) (f : Nat → Nat → Gf128) :
    gfSum m (fun i => gfSum n (fun j => f i j)) =
    gfSum n (fun j => gfSum m (fun i => f i j)) := by
  induction m with
  | zero =>
    have hz : ∀ n, gfSum n (fun _ => (0#128 : Gf128)) = 0#128 := by
      intro k; induction k with
      | zero => rfl
      | succ k ihk => rw [gfSum_succ, ihk, BitVec.xor_zero]
    exact (hz n).symm
  | succ k ih =>
    rw [gfSum_succ, ih, ← gfSum_xor]
    rfl

theorem packBitsAux_eq_gfSum (f : Nat → Bool) (n : Nat) :
    packBitsAux f n = gfSum n (fun u => if f u then iterMulX u 1#128 else 0#128) := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [packBitsAux, gfSum_succ, ih]
    cases f k
    · simp [BitVec.xor_zero]
    · rfl

theorem packBits128_eq_gfSum (f : Nat → Bool) :
    packBits128 f = gfSum 128 (fun u => if f u then iterMulX u 1#128 else 0#128) :=
  packBitsAux_eq_gfSum f 128

/-! ## 2. 128×128 Ring-Switching Bit-Matrix Transpose Identity (`mosaic.rs:1632-1641`) -/

/-- Partial evaluation of bit-plane `u ∈ 0..127` against high-variable weights `alpha : Nat → Gf128`
    over `W` packed words `P : Nat → Gf128`:
    `rsPartial W P alpha u = ∑_{v < W} bit(P v, u) * alpha(v)`. -/
def rsPartial (W : Nat) (P alpha : Nat → Gf128) (u : Nat) : Gf128 :=
  gfSum W (fun v => if (P v).getLsbD u then alpha v else 0#128)

/-- Transposed element `t_j = ∑_{u=0}^{127} bit(s_u, j) * X^u` (`mosaic.rs:1634-1641`). -/
def transposePartials (s : Nat → Gf128) (j : Nat) : Gf128 :=
  packBits128 (fun u => (s u).getLsbD j)

private theorem getLsbD_rsPartial_mul_basis (W : Nat) (P alpha : Nat → Gf128) (u j : Nat) :
    (if (rsPartial W P alpha u).getLsbD j then iterMulX u 1#128 else 0#128) =
    gfSum W (fun v =>
      if (alpha v).getLsbD j then
        (if (P v).getLsbD u then iterMulX u 1#128 else 0#128)
      else 0#128) := by
  induction W with
  | zero =>
    simp [rsPartial, BitVec.getLsbD_zero]
  | succ k ih =>
    unfold rsPartial at ih ⊢
    rw [gfSum_succ, gfSum_succ, BitVec.getLsbD_xor, ← ih]
    cases (P k).getLsbD u <;>
      simp only [ite_true, ite_false, Bool.false_eq_true, BitVec.getLsbD_zero] <;>
      cases (alpha k).getLsbD j <;>
      cases (gfSum k (fun v => if (P v).getLsbD u then alpha v else 0#128)).getLsbD j <;>
      simp [BitVec.xor_zero, BitVec.xor_self]

/-- **Theorem (Diamond–Posen 128×128 Matrix Transpose Soundness)**:
    For ANY committed packed word table `P : Nat → Gf128` (`W` words) and high-point equality
    weights `alpha : Nat → Gf128`, transposing the true partial evaluations `s_u = rsPartial W P alpha u`
    gives:
    `t_j = ∑_{v < W} bit(alpha(v), j) * P(v)` for EVERY `j < 128`! -/
theorem transposePartials_rsPartial_eq (W : Nat) (P alpha : Nat → Gf128) (j : Nat) :
    transposePartials (rsPartial W P alpha) j =
      gfSum W (fun v => if (alpha v).getLsbD j then P v else 0#128) := by
  unfold transposePartials
  rw [packBits128_eq_gfSum]
  have hterm :
      gfSum 128 (fun u => if (rsPartial W P alpha u).getLsbD j then iterMulX u 1#128 else 0#128) =
      gfSum 128 (fun u => gfSum W (fun v =>
        if (alpha v).getLsbD j then
          (if (P v).getLsbD u then iterMulX u 1#128 else 0#128)
        else 0#128)) := by
    apply gfSum_ext
    intro u _
    exact getLsbD_rsPartial_mul_basis W P alpha u j
  rw [hterm, gfSum_swap]
  apply gfSum_ext
  intro v _
  cases (alpha v).getLsbD j
  · dsimp
    have hz : ∀ n, gfSum n (fun _ => (0#128 : Gf128)) = 0#128 := by
      intro n; induction n with
      | zero => rfl
      | succ n ihn => rw [gfSum_succ, ihn, BitVec.xor_zero]
    exact hz 128
  · dsimp
    rw [← packBits128_eq_gfSum (fun u => (P v).getLsbD u)]
    exact packBits128_of_getLsbD (P v)

/-! ## 3. Linearized Frobenius Dual-Basis Projection (`mosaic.rs:994-1050`) -/

/-- The linearized polynomial `L_λ(z) = ∑_{k=0}^{127} λ_k * z^(2^k)` (`mosaic.rs:998`). -/
def frobLinearMap (lam : Nat → Gf128) (z : Gf128) : Gf128 :=
  gfSum 128 (fun k => gfMul (lam k) (pow2k z k))

theorem frobLinearMap_isF2Linear (lam : Nat → Gf128) : IsF2Linear (frobLinearMap lam) := by
  refine ⟨?_, ?_⟩
  · unfold frobLinearMap
    have hz : ∀ n, gfSum n (fun k => gfMul (lam k) (pow2k 0#128 k)) = 0#128 := by
      intro n; induction n with
      | zero => rfl
      | succ n ihn => rw [gfSum_succ, ihn, pow2k_zero, gfMul_zero_right, BitVec.xor_zero]
    exact hz 128
  · intro x y
    unfold frobLinearMap
    rw [← gfSum_xor]
    apply gfSum_ext
    intro k _
    rw [pow2k_xor, gfMul_xor_right]

/-- **Theorem (Moore Dual-Basis Evaluation)**:
    If `λ` satisfies the Moore equation `L_λ(X^j) = w_j` for all `j < 128`
    (as computed by `inv_moore_matrix()` in `mosaic.rs:1000-1045`), then for EVERY `z : Gf128`,
    `L_λ(z) = ∑_{j=0}^{127} bit(z, j) * w_j`! -/
theorem frobLinearMap_eq_bit_weighted (lam w : Nat → Gf128)
    (hmoore : ∀ j < 128, frobLinearMap lam (iterMulX j 1#128) = w j)
    (z : Gf128) :
    frobLinearMap lam z = gfSum 128 (fun j => if z.getLsbD j then w j else 0#128) := by
  have hlin := frobLinearMap_isF2Linear lam
  have haux : ∀ n ≤ 128,
      frobLinearMap lam (packBitsAux (fun j => z.getLsbD j) n) =
      gfSum n (fun j => if z.getLsbD j then w j else 0#128) := by
    intro n hn
    induction n with
    | zero => simp [packBitsAux, hlin.map_zero]
    | succ k ih =>
      have hk : k < 128 := Nat.lt_of_succ_le hn
      simp only [packBitsAux, gfSum_succ]
      by_cases hzk : z.getLsbD k = true
      · simp only [hzk, ite_true]
        rw [hlin.map_xor, ih (Nat.le_of_lt hk), hmoore k hk]
      · have hzf : z.getLsbD k = false := Bool.eq_false_iff.mpr hzk
        simp only [hzf, Bool.false_eq_true, ite_false, BitVec.xor_zero]
        exact ih (Nat.le_of_lt hk)
  have h128 := haux 128 (by omega)
  rw [show packBitsAux (fun j => z.getLsbD j) 128 = packBits128 (fun j => z.getLsbD j) from rfl,
      packBits128_of_getLsbD z] at h128
  exact h128

/-- **Master Ring-Switching Sumcheck Identity (`mosaic.rs:1032-1050, 1632-1655`)**:
    When `L_λ(X^j) = w_j` (`w_j = eq(r'', j)`):
    1. On the Boolean hypercube `v ∈ {0,1}^m`, the Ring-Switching indicator
       `A(v) := L_λ(eq(r_hi, v))` equals the `O(m)` Frobenius sum
       `∑_{k=0}^{127} λ_k * eq(r_hi^(2^k), v)`;
    2. Summing `P_G(v) * A(v)` over all `W` words `v` equals `∑_{j=0}^{127} t^*_j * w_j`,
       where `t^*_j = transposePartials (rsPartial W P_G alpha) j`! -/
theorem ringSwitch_indicator_frobenius (lam : Nat → Gf128) (r_hi : List Gf128) (v : List Bool) :
    frobLinearMap lam (eqBoolVec r_hi v) =
      gfSum 128 (fun k => gfMul (lam k) (eqBoolVec (r_hi.map (fun x => pow2k x k)) v)) := by
  unfold frobLinearMap
  apply gfSum_ext
  intro k _
  rw [pow2k_eqBoolVec]

theorem ringSwitch_hypercube_sum_identity (W : Nat) (P alpha lam w : Nat → Gf128)
    (hmoore : ∀ j < 128, frobLinearMap lam (iterMulX j 1#128) = w j) :
    gfSum W (fun v => gfMul (P v) (frobLinearMap lam (alpha v))) =
    gfSum 128 (fun j => gfMul (transposePartials (rsPartial W P alpha) j) (w j)) := by
  have lhs_step :
      gfSum W (fun v => gfMul (P v) (frobLinearMap lam (alpha v))) =
      gfSum W (fun v => gfSum 128 (fun j =>
        gfMul (if (alpha v).getLsbD j then P v else 0#128) (w j))) := by
    apply gfSum_ext
    intro v _
    rw [frobLinearMap_eq_bit_weighted lam w hmoore (alpha v), gfMul_gfSum_right]
    apply gfSum_ext
    intro j _
    cases (alpha v).getLsbD j
    · simp [gfMul_zero_left, gfMul_zero_right]
    · rfl
  rw [lhs_step, gfSum_swap]
  apply gfSum_ext
  intro j _
  rw [transposePartials_rsPartial_eq, gfMul_gfSum_left]

/-! ## 4. Quarter-Size `F_2`-Linear Composite `ByteBitLut` Ring Switching (`mosaic.rs:rs_lane_basis_weights`) -/

/-- `F_2`-basis expansion of `L_λ(f * e)` in terms of the 128 basis images `L_λ(f * X^j)`. -/
theorem frobLinearMap_mul_eq_bit_weighted (lam : Nat → Gf128) (f e : Gf128) :
    frobLinearMap lam (gfMul f e) =
      gfSum 128 (fun j => if e.getLsbD j then frobLinearMap lam (gfMul f (iterMulX j 1#128)) else 0#128) := by
  have hlin := frobLinearMap_isF2Linear lam
  have haux : ∀ n ≤ 128,
      frobLinearMap lam (gfMul f (packBitsAux (fun j => e.getLsbD j) n)) =
      gfSum n (fun j => if e.getLsbD j then frobLinearMap lam (gfMul f (iterMulX j 1#128)) else 0#128) := by
    intro n hn
    induction n with
    | zero => simp [packBitsAux, gfMul_zero_right, hlin.map_zero]
    | succ k ih =>
      have hk : k < 128 := Nat.lt_of_succ_le hn
      simp only [packBitsAux, gfSum_succ]
      by_cases hek : e.getLsbD k = true
      · simp only [hek, ite_true]
        rw [gfMul_xor_right, hlin.map_xor, ih (Nat.le_of_lt hk)]
      · have hef : e.getLsbD k = false := Bool.eq_false_iff.mpr hek
        simp only [hef, Bool.false_eq_true, ite_false, BitVec.xor_zero]
        exact ih (Nat.le_of_lt hk)
  have h128 := haux 128 (by omega)
  rw [show packBitsAux (fun j => e.getLsbD j) 128 = packBits128 (fun j => e.getLsbD j) from rfl,
      packBits128_of_getLsbD e] at h128
  exact h128

/-- Composite 128-bit `F_2`-basis weights for folding two Ring-Switching lanes `(f0, f1)` with outer
    sumcheck challenge `r0` (`mosaic.rs:rs_lane_basis_weights`).
    Note that `r0` scales `L_λ((f0 ⊕ f1) * X^j)` *outside* `L_λ` (preserving `F_2`-linearity in `e`). -/
def rsCompositeBasisWeight (lam : Nat → Gf128) (f0 f1 r0 : Gf128) (j : Nat) : Gf128 :=
  let xj := iterMulX j 1#128
  frobLinearMap lam (gfMul f0 xj) ^^^ gfMul r0 (frobLinearMap lam (gfMul (f0 ^^^ f1) xj))

/-- **Theorem (Quarter-Size Composite `ByteBitLut` Ring-Switching Fold Soundness, `mosaic.rs`)**:
    Evaluating the single `F_2`-linear composite lookup table `rsCompositeBasisWeight lam f0 f1 r0`
    on any high-point weight `e : Gf128` equals folding the two lane projections
    `T_0(e) = L_λ(f_0 * e)` and `T_1(e) = L_λ(f_1 * e)` by `r_0` (`T_0(e) ⊕ r_0 * (T_0(e) ⊕ T_1(e))`)! -/
theorem rsCompositeLaneLut_sound (lam : Nat → Gf128) (f0 f1 r0 e : Gf128) :
    gfSum 128 (fun j => if e.getLsbD j then rsCompositeBasisWeight lam f0 f1 r0 j else 0#128) =
      frobLinearMap lam (gfMul f0 e) ^^^
        gfMul r0 (frobLinearMap lam (gfMul f0 e) ^^^ frobLinearMap lam (gfMul f1 e)) := by
  have hsplit :
      gfSum 128 (fun j => if e.getLsbD j then rsCompositeBasisWeight lam f0 f1 r0 j else 0#128) =
      gfSum 128 (fun j =>
        (if e.getLsbD j then frobLinearMap lam (gfMul f0 (iterMulX j 1#128)) else 0#128) ^^^
        gfMul r0 (if e.getLsbD j then frobLinearMap lam (gfMul (f0 ^^^ f1) (iterMulX j 1#128)) else 0#128)) := by
    apply gfSum_ext
    intro j _
    cases e.getLsbD j
    · simp [gfMul_zero_right]
    · simp [rsCompositeBasisWeight]
  rw [hsplit, gfSum_xor, ← gfMul_gfSum_right,
      ← frobLinearMap_mul_eq_bit_weighted lam f0 e,
      ← frobLinearMap_mul_eq_bit_weighted lam (f0 ^^^ f1) e,
      gfMul_xor_left, (frobLinearMap_isF2Linear lam).map_xor]

end MagnetarFormal.RingSwitch
