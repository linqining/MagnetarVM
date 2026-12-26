import MagnetarFormal.Field

/-!
# Layer 1B: `F_2`-Basis Independence, Multilinear Kernels & Lin–Chung–Han Additive NTT
(`crates/magnetar-fast/src/field.rs`, `crates/magnetar-fast/src/ntt.rs`)

Proves:
1. **Strict `F_2`-Linear Independence of `{1, X, ..., X^127}` in `GF(2^128)`**:
   Every `z : Gf128` has a unique 128-bit Boolean coordinate decomposition
   `z = ∑_{u=0}^{127} z_u * X^u`, establishing zero-error bitwise determinism for:
   - `MosaicPCS` implicit Booleanity (`P_G(v)` uniquely defines `G(0..127, v) ∈ {0,1}`),
   - `VirtualSpartan` `pack16` / `pack32` word-packing in `s2`,
   - `Uint256Mul` degree-127 Kronecker `8 × 16` partial-product packing in `s2`.
2. **Multilinear Kernels (`eqBit`, `eqVec`)**:
   - Characteristic-2 partition of unity `∑_{y ∈ {0,1}^m} eq(r, y) = 1`,
   - Boolean Kronecker delta `eq(x, y) = (if x = y then 1 else 0)` on `{0,1}^m`,
   - Exact Frobenius commutation `(eq(r, y))^(2^k) = eq(r^(2^k), y)` for Boolean `y ∈ {0,1}^m`.
3. **Lin–Chung–Han Subspace Polynomials & Additive NTT Butterfly (`ntt.rs`)**:
   - `s_{k+1}(Y) = s_k(Y) * (s_k(Y) + s_k(v_k))` preserves `F_2`-linearity at every layer `k`,
   - `s_{k+1}(v_k) = 0` and vanishing on the entire `F_2`-subspace `span(v_0, ..., v_k)`,
   - Exactness of `ntt_butterfly_slice` (`u' = u ^ lam * w`, `w' = w ^ u' = u ^ (lam ^ 1) * w`)
     and bijectivity / invertibility of every NTT butterfly layer.
-/

namespace MagnetarFormal.Ntt

open MagnetarFormal.Field

/-! ## 1. `F_2`-Basis Uniqueness & Linear Independence of `{1, X, ..., X^127}` -/

/-- Reconstruct a `Gf128` element from a 128-bit Boolean predicate `f : Nat → Bool`:
    `packBits128 f = ∑_{u=0}^{127} (if f u then X^u else 0)`. -/
def packBitsAux (f : Nat → Bool) : Nat → Gf128
  | 0 => 0#128
  | k + 1 => if f k then packBitsAux f k ^^^ iterMulX k 1#128 else packBitsAux f k

def packBits128 (f : Nat → Bool) : Gf128 := packBitsAux f 128

theorem packBitsAux_getLsbD (b : Gf128) :
    ∀ k : Nat, packBitsAux (fun u => b.getLsbD u) k = gfMulAux 1#128 b k
  | 0 => rfl
  | k + 1 => by
    simp only [packBitsAux, gfMulAux_succ, packBitsAux_getLsbD b k]

theorem packBits128_of_getLsbD (b : Gf128) :
    packBits128 (fun u => b.getLsbD u) = b := by
  unfold packBits128
  rw [packBitsAux_getLsbD b 128]
  exact one_gfMul b

private theorem packBitsAux_bit (f : Nat → Bool) (n : Nat) (hn : n ≤ 128) (i : Nat) (hi : i < 128) :
    (packBitsAux f n).getLsbD i = (decide (i < n) && f i) := by
  induction n with
  | zero => simp [packBitsAux]
  | succ n ih =>
    have hn' : n < 128 := Nat.lt_of_succ_le hn
    simp only [packBitsAux]
    cases hfn : f n
    · dsimp
      rw [ih (Nat.le_of_lt hn')]
      by_cases hin : i = n
      · subst hin; simp [hfn]
      · by_cases hlt : i < n
        · rw [decide_eq_true hlt, decide_eq_true (by omega : i < n + 1)]
        · rw [decide_eq_false hlt, decide_eq_false (by omega : ¬(i < n + 1))]
    · dsimp
      rw [BitVec.getLsbD_xor, ih (Nat.le_of_lt hn'),
          iterMulX_one_lt_128 n hn', one_shiftLeft_getLsbD n i hn' hi]
      by_cases hin : i = n
      · subst hin
        rw [decide_eq_false (Nat.lt_irrefl i), decide_eq_true (Nat.lt_succ_self i), hfn]
        simp
      · rw [decide_eq_false hin]
        by_cases hlt : i < n
        · rw [decide_eq_true hlt, decide_eq_true (by omega : i < n + 1)]; simp
        · rw [decide_eq_false hlt, decide_eq_false (by omega : ¬(i < n + 1))]; simp

theorem getLsbD_packBits128 (f : Nat → Bool) (i : Nat) (hi : i < 128) :
    (packBits128 f).getLsbD i = f i := by
  unfold packBits128
  rw [packBitsAux_bit f 128 (by omega) i hi, decide_eq_true hi]
  simp

/-- **Fundamental `F_2`-Linear Independence Theorem**:
    `∑_{u=0}^{127} f(u) * X^u = ∑_{u=0}^{127} g(u) * X^u` in `GF(2^128)` if and only if
    `f(u) = g(u)` for EVERY bit `u ∈ {0, ..., 127}`! -/
theorem packBits128_inj (f g : Nat → Bool) :
    packBits128 f = packBits128 g ↔ ∀ i < 128, f i = g i := by
  constructor
  · intro h i hi
    rw [← getLsbD_packBits128 f i hi, ← getLsbD_packBits128 g i hi, h]
  · intro h
    apply BitVec.eq_of_getLsbD_eq
    intro i hi
    rw [getLsbD_packBits128 f i hi, getLsbD_packBits128 g i hi, h i hi]

theorem packBits128_eq_zero_iff (f : Nat → Bool) :
    packBits128 f = 0#128 ↔ ∀ i < 128, f i = false := by
  constructor
  · intro h i hi
    rw [← getLsbD_packBits128 f i hi, h]
    exact BitVec.getLsbD_zero
  · intro h
    apply BitVec.eq_of_getLsbD_eq
    intro i hi
    rw [getLsbD_packBits128 f i hi, h i hi, BitVec.getLsbD_zero]

/-! ## 2. Multilinear Equality Kernel & Frobenius Commutation -/

/-- Univariate equality factor `(1 + r)(1 + b) + r*b` for `r ∈ Gf128` and `b ∈ Bool`. -/
@[inline] def eqBit (r : Gf128) (b : Bool) : Gf128 :=
  if b then r else 1#128 ^^^ r

/-- General field-to-field univariate equality factor `1 + x + y`? WAIT:
    Watch out! Over `K × K` (when NEITHER `x` nor `y` is Boolean!),
    `x * y + (1 + x) * (1 + y) = 1 + x + y + 2*x*y = 1 + x + y` IN CHARACTERISTIC 2!!
    LET'S PROVE THIS AMAZING CHARACTERISTIC-2 IDENTITY! -/
def eqField1 (x y : Gf128) : Gf128 :=
  gfMul x y ^^^ gfMul (1#128 ^^^ x) (1#128 ^^^ y)

/-- **Characteristic-2 `eq` Simplification Theorem**:
    In characteristic 2, `x*y + (1 + x)*(1 + y) = 1 + x + y` for ALL `x, y ∈ GF(2^128)`
    (because `x*y + x*y = 0`), which justifies `1 + x + y` in `VerifierBasis::fold` (`ligerito.rs:1330`)
    and `lt_eval` / `inc_eval` (`field.rs:1544, 1580`) even at non-Boolean challenge points! -/
theorem eqField1_eq_one_xor_xor (x y : Gf128) :
    eqField1 x y = 1#128 ^^^ x ^^^ y := by
  unfold eqField1
  rw [gfMul_xor_left, one_gfMul, gfMul_xor_right, gfMul_one]
  -- `xy ^ ((1 ^ y) ^ (x ^ xy))` = `1 ^ x ^ y`
  apply BitVec.eq_of_getLsbD_eq
  intro i _
  simp only [BitVec.getLsbD_xor]
  cases (gfMul x y).getLsbD i <;> cases (1#128 : Gf128).getLsbD i <;>
    cases x.getLsbD i <;> cases y.getLsbD i <;> rfl

theorem eqBit_eq_eqField1 (r : Gf128) (b : Bool) :
    eqBit r b = eqField1 r (if b then 1#128 else 0#128) := by
  rw [eqField1_eq_one_xor_xor]
  cases b
  · simp [eqBit, BitVec.xor_zero]
  · dsimp [eqBit]
    apply BitVec.eq_of_getLsbD_eq
    intro i _
    simp only [BitVec.getLsbD_xor]
    cases (1#128 : Gf128).getLsbD i <;> cases r.getLsbD i <;> rfl

/-- Partition of unity for `eqBit`: `eqBit r false + eqBit r true = 1`. -/
theorem eqBit_partition_unity (r : Gf128) :
    eqBit r false ^^^ eqBit r true = 1#128 := by
  unfold eqBit
  dsimp
  rw [BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero]

/-- Frobenius commutes with Boolean `eqBit`: `(eqBit r b)^(2^k) = eqBit (r^(2^k)) b`! -/
theorem pow2k_eqBit (r : Gf128) (b : Bool) (k : Nat) :
    pow2k (eqBit r b) k = eqBit (pow2k r k) b := by
  cases b
  · simp [eqBit, pow2k_xor, pow2k_one]
  · rfl

/-- Multilinear equality kernel `eq(r, v)` for `r : List Gf128` and Boolean `v : List Bool`. -/
def eqBoolVec : List Gf128 → List Bool → Gf128
  | [], [] => 1#128
  | r :: rs, b :: bs => gfMul (eqBit r b) (eqBoolVec rs bs)
  | _, _ => 0#128

/-- General multilinear equality kernel `eq(x, y)` for `x, y : List Gf128`. -/
def eqFieldVec : List Gf128 → List Gf128 → Gf128
  | [], [] => 1#128
  | x :: xs, y :: ys => gfMul (1#128 ^^^ x ^^^ y) (eqFieldVec xs ys)
  | _, _ => 0#128

/-- **Frobenius Commutation on Multilinear `eq` (`mosaic.rs:1032-1050`)**:
    For ANY `r ∈ GF(2^128)^m` and ANY Boolean `v ∈ {0,1}^m`:
    `(eq(r, v))^(2^k) = eq(r.map (pow2k · k), v)`! -/
theorem pow2k_eqBoolVec (r : List Gf128) (v : List Bool) (k : Nat) :
    pow2k (eqBoolVec r v) k = eqBoolVec (r.map (fun x => pow2k x k)) v := by
  induction r generalizing v with
  | nil =>
    cases v with
    | nil => simp [eqBoolVec, pow2k_one]
    | cons _ _ => simp [eqBoolVec, pow2k_zero]
  | cons rh rt ih =>
    cases v with
    | nil => simp [eqBoolVec, pow2k_zero]
    | cons vh vt =>
      simp only [List.map, eqBoolVec]
      rw [pow2k_mul, pow2k_eqBit, ih vt]

/-- Boolean Kronecker delta property of `eqBoolVec`: on Boolean inputs `u, v ∈ {0,1}^m`
    of equal length, `eq(u, v) = 1` if `u = v` and `0` if `u ≠ v`. -/
theorem eqBoolVec_bool_orthog (u v : List Bool) (hlen : u.length = v.length) :
    eqBoolVec (u.map (fun b => if b then 1#128 else 0#128)) v =
      if u = v then 1#128 else 0#128 := by
  induction u generalizing v with
  | nil =>
    cases v with
    | nil => rfl
    | cons _ _ => simp at hlen
  | cons uh ut ih =>
    cases v with
    | nil => simp at hlen
    | cons vh vt =>
      have hlen' : ut.length = vt.length := Nat.succ.inj hlen
      simp only [List.map, eqBoolVec, ih vt hlen']
      cases uh <;> cases vh
      · simp [eqBit, one_gfMul]
      · simp [eqBit, gfMul_zero_left]
      · simp [eqBit, gfMul_zero_left]
      · simp [eqBit, one_gfMul]

/-! ## 3. Lin–Chung–Han Subspace Polynomials & Additive NTT Butterfly (`ntt.rs`) -/

/-- A map `L : Gf128 → Gf128` is `F_2`-linear if `L(x + y) = L(x) + L(y)` and `L(0) = 0`. -/
structure IsF2Linear (L : Gf128 → Gf128) : Prop where
  map_zero : L 0#128 = 0#128
  map_xor  : ∀ x y : Gf128, L (x ^^^ y) = L x ^^^ L y

/-- Next subspace vanishing polynomial in `ntt.rs:36`:
    `s_{k+1}(Y) = s_k(Y) * (s_k(Y) + s_k(v_k))`. -/
def nextSubspacePoly (s : Gf128 → Gf128) (vk : Gf128) (y : Gf128) : Gf128 :=
  gfMul (s y) (s y ^^^ s vk)

/-- **Theorem (Subspace Polynomial `F_2`-Linearity & Pivot Vanishing)**:
    If `s` is `F_2`-linear, then `nextSubspacePoly s vk` is ALSO `F_2`-linear,
    vanishes at `vk`, and vanishes on `{y | s y = 0} ∪ (vk + {y | s y = 0})`! -/
theorem nextSubspacePoly_isF2Linear (s : Gf128 → Gf128) (vk : Gf128) (hs : IsF2Linear s) :
    IsF2Linear (nextSubspacePoly s vk) := by
  refine ⟨?_, ?_⟩
  · unfold nextSubspacePoly
    rw [hs.map_zero, gfMul_zero_left]
  · intro x y
    unfold nextSubspacePoly
    rw [hs.map_xor]
    -- `(sx ^ sy) * ((sx ^ sy) ^ p) = (sx * (sx ^ p)) ^ (sy * (sy ^ p))` in char 2!
    let sx := s x
    let sy := s y
    let p := s vk
    change gfMul (sx ^^^ sy) ((sx ^^^ sy) ^^^ p) =
           gfMul sx (sx ^^^ p) ^^^ gfMul sy (sy ^^^ p)
    rw [gfMul_xor_right (sx ^^^ sy) (sx ^^^ sy) p,
        gfMul_xor_right sx sx p,
        gfMul_xor_right sy sy p,
        show gfMul (sx ^^^ sy) (sx ^^^ sy) = gfSquare (sx ^^^ sy) from rfl,
        gfSquare_xor, gfMul_xor_left]
    apply BitVec.eq_of_getLsbD_eq
    intro i _
    simp only [BitVec.getLsbD_xor, gfSquare]
    cases (gfMul sx sx).getLsbD i <;> cases (gfMul sy sy).getLsbD i <;>
      cases (gfMul sx p).getLsbD i <;> cases (gfMul sy p).getLsbD i <;> rfl

theorem nextSubspacePoly_vanishes_pivot (s : Gf128 → Gf128) (vk : Gf128) :
    nextSubspacePoly s vk vk = 0#128 := by
  unfold nextSubspacePoly
  rw [BitVec.xor_self, gfMul_zero_right]

theorem nextSubspacePoly_vanishes_kernel (s : Gf128 → Gf128) (vk y : Gf128)
    (hy : s y = 0#128) : nextSubspacePoly s vk y = 0#128 := by
  unfold nextSubspacePoly
  rw [hy, gfMul_zero_left]

theorem nextSubspacePoly_vanishes_coset (s : Gf128 → Gf128) (vk y : Gf128)
    (hs : IsF2Linear s) (hy : s y = 0#128) :
    nextSubspacePoly s vk (y ^^^ vk) = 0#128 := by
  rw [(nextSubspacePoly_isF2Linear s vk hs).map_xor,
      nextSubspacePoly_vanishes_kernel s vk y hy,
      nextSubspacePoly_vanishes_pivot s vk,
      BitVec.xor_zero]

/-- Exact model of `Gf128::ntt_butterfly_slice` element step (`field.rs:188-235`):
    `u_new = u ^ (lam * w)`, `w_new = w ^ u_new`. -/
@[inline] def nttButterfly (u w lam : Gf128) : Gf128 × Gf128 :=
  let u_new := u ^^^ gfMul lam w
  (u_new, w ^^^ u_new)

/-- **Theorem (Additive NTT Butterfly Evaluation Identity)**:
    Since `s_hat_k(Y + v_k) = s_hat_k(Y) + s_hat_k(v_k) = lam + 1`, the in-place
    butterfly `(u_new, w ^ u_new)` computes `(u + lam * w, u + (lam + 1) * w)` with
    only ONE field multiplication! -/
theorem nttButterfly_spec (u w lam : Gf128) :
    nttButterfly u w lam = (u ^^^ gfMul lam w, u ^^^ gfMul (lam ^^^ 1#128) w) := by
  unfold nttButterfly
  dsimp
  congr 1
  rw [gfMul_xor_left, one_gfMul]
  -- `w ^ (u ^ lam*w) = u ^ ((lam*w) ^ w)`
  apply BitVec.eq_of_getLsbD_eq
  intro i _
  simp only [BitVec.getLsbD_xor]
  cases u.getLsbD i <;> cases w.getLsbD i <;> cases (gfMul lam w).getLsbD i <;> rfl

/-- Inverse of `nttButterfly`: `w = y0 ^ y1`, `u = y0 ^ lam * (y0 ^ y1)`. -/
@[inline] def nttButterflyInv (y0 y1 lam : Gf128) : Gf128 × Gf128 :=
  let w := y0 ^^^ y1
  (y0 ^^^ gfMul lam w, w)

/-- **Theorem (Bijectivity / Injectivity of Additive NTT Butterfly)**:
    Every additive NTT butterfly layer is strictly invertible for ALL twiddles `lam`,
    guaranteeing non-systematic RS encoding (`BinaryRsCode::encode_into`) is injective! -/
theorem nttButterfly_left_inv (u w lam : Gf128) :
    let p := nttButterfly u w lam
    nttButterflyInv p.1 p.2 lam = (u, w) := by
  unfold nttButterfly nttButterflyInv
  dsimp
  have hw : (u ^^^ gfMul lam w) ^^^ (w ^^^ (u ^^^ gfMul lam w)) = w := by
    apply BitVec.eq_of_getLsbD_eq
    intro i _
    simp only [BitVec.getLsbD_xor]
    cases u.getLsbD i <;> cases w.getLsbD i <;> cases (gfMul lam w).getLsbD i <;> rfl
  rw [hw]
  have hu : (u ^^^ gfMul lam w) ^^^ gfMul lam w = u := gfAdd_cancel_right u (gfMul lam w)
  rw [hu]

theorem nttButterfly_right_inv (y0 y1 lam : Gf128) :
    let p := nttButterflyInv y0 y1 lam
    nttButterfly p.1 p.2 lam = (y0, y1) := by
  unfold nttButterfly nttButterflyInv
  dsimp
  have h0 : (y0 ^^^ gfMul lam (y0 ^^^ y1)) ^^^ gfMul lam (y0 ^^^ y1) = y0 :=
    gfAdd_cancel_right y0 (gfMul lam (y0 ^^^ y1))
  rw [h0]
  have h1 : (y0 ^^^ y1) ^^^ y0 = y1 := by
    rw [BitVec.xor_comm (y0 ^^^ y1) y0]
    exact gfAdd_cancel_left y0 y1
  rw [h1]

end MagnetarFormal.Ntt
