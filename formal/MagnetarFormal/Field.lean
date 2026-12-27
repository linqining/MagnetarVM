/-!
# Layer 1A: Binary Extension Field `GF(2^128)` (`crates/magnetar-fast/src/field.rs`)

Bit-accurate formalization of:
- `Gf128 := BitVec 128` representing `F_2[X] / (X^128 + X^7 + X^2 + X + 1)` (`0x87`).
- Full commutative ring axioms (`gfAdd`, `gfMul`), characteristic-2 identities, and Frobenius endomorphism.
- Hardware SIMD 2-`pmull` 256->128 `0x87` reduction (`reduce_neon_vec`, `field.rs:503`),
  3-`pmull` Karatsuba (`mul_neon_vec`, `field.rs:456`), 5-stage bit-interleaved squaring (`squareFast`),
  and 1-stage precomputed `FixedGf128` (`fixed_gf128_new_neon` + `mul_fixed_neon_vec`, `field.rs:607-702`).
- Verification of the Rabin generator conditions:
  1. `pow2k genX 128 = genX` (implying `∀ a : Gf128, pow2k a 128 = a` and `a * (a * gfInv a) = a`),
  2. `gfMul (pow2k genX 64 ^^^ genX) (gfInv (pow2k genX 64 ^^^ genX)) = 1#128` (`X^(2^64) + X` is a unit!).
-/

namespace MagnetarFormal.Field

abbrev Gf128 := BitVec 128

/-- Low 128-bit feedback polynomial `X^7 + X^2 + X + 1 = 0x87` for `X^128 ≡ 0x87`. -/
def polyMod : Gf128 := 0x87#128

def zero : Gf128 := 0#128
def one  : Gf128 := 1#128
def genX : Gf128 := 2#128

@[inline] def gfAdd (a b : Gf128) : Gf128 := a ^^^ b

/-- Exact model of `Gf128::mul_x` (`crates/magnetar-fast/src/field.rs:146`). -/
@[inline] def mulX (a : Gf128) : Gf128 :=
  (a <<< 1) ^^^ (if a.getLsbD 127 then polyMod else 0#128)

/-- Iterated `X^k * a` in `GF(2^128)`. -/
def iterMulX : Nat → Gf128 → Gf128
  | 0, a => a
  | k + 1, a => mulX (iterMulX k a)

theorem iterMulX_succ (k : Nat) (a : Gf128) : iterMulX (k + 1) a = mulX (iterMulX k a) := rfl

/-- Partial polynomial sum `∑_{i < n} b_i * (X^i * a)`. -/
def gfMulAux (a b : Gf128) : Nat → Gf128
  | 0 => 0#128
  | k + 1 =>
    let prev := gfMulAux a b k
    if b.getLsbD k then prev ^^^ iterMulX k a else prev

@[simp] theorem gfMulAux_zero (a b : Gf128) : gfMulAux a b 0 = 0#128 := rfl

theorem gfMulAux_succ (a b : Gf128) (k : Nat) :
    gfMulAux a b (k + 1) =
      if b.getLsbD k then gfMulAux a b k ^^^ iterMulX k a else gfMulAux a b k := rfl

/-- Canonical multiplication in `GF(2^128) = F_2[X] / (X^128 + X^7 + X^2 + X + 1)`. -/
def gfMul (a b : Gf128) : Gf128 := gfMulAux a b 128

@[inline] def gfSquare (a : Gf128) : Gf128 := gfMul a a

def pow2k (a : Gf128) : Nat → Gf128
  | 0 => a
  | k + 1 => gfSquare (pow2k a k)

def gfPow (a : Gf128) : Nat → Gf128
  | 0 => 1#128
  | n + 1 => gfMul a (gfPow a n)

/-- Exact model of `Gf128::inv` (`crates/magnetar-fast/src/field.rs:84-100`):
    returns `0` on `0` (matching `Option::None`) and `a^(2^128 - 2)` via Itoh–Tsujii. -/
def gfInv (self : Gf128) : Gf128 :=
  if self == 0#128 then 0#128
  else
    let x1 := self
    let x2 := gfMul (gfSquare x1) x1
    let x3 := gfMul (gfSquare x2) x1
    let x6 := gfMul (pow2k x3 3) x3
    let x7 := gfMul (gfSquare x6) x1
    let x14 := gfMul (pow2k x7 7) x7
    let x15 := gfMul (gfSquare x14) x1
    let x30 := gfMul (pow2k x15 15) x15
    let x31 := gfMul (gfSquare x30) x1
    let x62 := gfMul (pow2k x31 31) x31
    let x63 := gfMul (gfSquare x62) x1
    let x126 := gfMul (pow2k x63 63) x63
    let x127 := gfMul (gfSquare x126) x1
    gfSquare x127

/-! ## 1. Characteristic-2 Additive Group Laws -/

theorem gfAdd_comm (a b : Gf128) : gfAdd a b = gfAdd b a :=
  BitVec.xor_comm a b

theorem gfAdd_assoc (a b c : Gf128) : gfAdd (gfAdd a b) c = gfAdd a (gfAdd b c) :=
  BitVec.xor_assoc a b c

theorem gfAdd_zero (a : Gf128) : gfAdd a 0#128 = a :=
  BitVec.xor_zero

theorem zero_gfAdd (a : Gf128) : gfAdd 0#128 a = a :=
  BitVec.zero_xor

theorem gfAdd_self (a : Gf128) : gfAdd a a = 0#128 :=
  BitVec.xor_self

theorem gfAdd_cancel_left (a b : Gf128) : gfAdd a (gfAdd a b) = b := by
  rw [← gfAdd_assoc, gfAdd_self, zero_gfAdd]

theorem gfAdd_cancel_right (a b : Gf128) : gfAdd (gfAdd a b) b = a := by
  rw [gfAdd_assoc, gfAdd_self, gfAdd_zero]

/-! ## 2. Linearity of `mulX` and Commutative Ring Laws -/

theorem mulX_zero : mulX 0#128 = 0#128 := rfl

private theorem xor_four_rearrange {n : Nat} (p q r s : BitVec n) :
    (p ^^^ q) ^^^ (r ^^^ s) = (p ^^^ r) ^^^ (q ^^^ s) := by
  apply BitVec.eq_of_getLsbD_eq
  intro i _
  simp only [BitVec.getLsbD_xor]
  cases p.getLsbD i <;> cases q.getLsbD i <;> cases r.getLsbD i <;> cases s.getLsbD i <;> rfl

private theorem xor_three_cancel_mid {n : Nat} (p q r : BitVec n) :
    (p ^^^ r) ^^^ (q ^^^ r) = p ^^^ q := by
  apply BitVec.eq_of_getLsbD_eq
  intro i _
  simp only [BitVec.getLsbD_xor]
  cases p.getLsbD i <;> cases q.getLsbD i <;> cases r.getLsbD i <;> rfl

theorem shiftLeft_xor {n : Nat} (a b : BitVec n) (s : Nat) :
    (a ^^^ b) <<< s = (a <<< s) ^^^ (b <<< s) := by
  apply BitVec.eq_of_getLsbD_eq
  intro i _
  simp only [BitVec.getLsbD_xor, BitVec.getLsbD_shiftLeft]
  cases decide (i < n) <;> cases decide (i < s) <;>
    cases a.getLsbD (i - s) <;> cases b.getLsbD (i - s) <;> rfl

theorem mulX_xor (a b : Gf128) : mulX (a ^^^ b) = mulX a ^^^ mulX b := by
  unfold mulX
  rw [shiftLeft_xor, BitVec.getLsbD_xor]
  cases a.getLsbD 127 <;> cases b.getLsbD 127
  · dsimp; rw [BitVec.xor_zero, BitVec.xor_zero, BitVec.xor_zero]
  · dsimp; rw [BitVec.xor_zero, ← BitVec.xor_assoc]
  · dsimp
    rw [BitVec.xor_zero]
    calc (a <<< 1) ^^^ (b <<< 1) ^^^ polyMod
      _ = (a <<< 1) ^^^ ((b <<< 1) ^^^ polyMod) := BitVec.xor_assoc _ _ _
      _ = (a <<< 1) ^^^ (polyMod ^^^ (b <<< 1)) := by rw [BitVec.xor_comm (b <<< 1) polyMod]
      _ = ((a <<< 1) ^^^ polyMod) ^^^ (b <<< 1) := (BitVec.xor_assoc _ _ _).symm
  · dsimp
    rw [BitVec.xor_zero]
    exact (xor_three_cancel_mid (a <<< 1) (b <<< 1) polyMod).symm

theorem iterMulX_zero (k : Nat) : iterMulX k 0#128 = 0#128 := by
  induction k with
  | zero => rfl
  | succ k ih => simp [iterMulX, ih, mulX_zero]

theorem iterMulX_xor (k : Nat) (a b : Gf128) :
    iterMulX k (a ^^^ b) = iterMulX k a ^^^ iterMulX k b := by
  induction k with
  | zero => rfl
  | succ k ih => simp [iterMulX, ih, mulX_xor]

theorem iterMulX_succ_right (k : Nat) (a : Gf128) :
    iterMulX k (mulX a) = mulX (iterMulX k a) := by
  induction k with
  | zero => rfl
  | succ k ih => simp [iterMulX, ih]

theorem iterMulX_add (j k : Nat) (a : Gf128) :
    iterMulX (j + k) a = iterMulX j (iterMulX k a) := by
  induction j with
  | zero => simp [iterMulX]
  | succ j ih =>
    rw [Nat.succ_add]
    simp [iterMulX, ih]

theorem gfMulAux_zero_left (b : Gf128) (n : Nat) : gfMulAux 0#128 b n = 0#128 := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [gfMulAux_succ, ih, iterMulX_zero]
    cases b.getLsbD n <;> rfl

theorem gfMul_zero_left (b : Gf128) : gfMul 0#128 b = 0#128 :=
  gfMulAux_zero_left b 128

theorem gfMulAux_zero_right (a : Gf128) (n : Nat) : gfMulAux a 0#128 n = 0#128 := by
  induction n with
  | zero => rfl
  | succ n ih =>
    have hz : (0#128).getLsbD n = false := BitVec.getLsbD_zero
    rw [gfMulAux_succ, hz, ih]
    rfl

theorem gfMul_zero_right (a : Gf128) : gfMul a 0#128 = 0#128 :=
  gfMulAux_zero_right a 128

theorem gfMulAux_xor_left (a1 a2 b : Gf128) (n : Nat) :
    gfMulAux (a1 ^^^ a2) b n = gfMulAux a1 b n ^^^ gfMulAux a2 b n := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [gfMulAux_succ, gfMulAux_succ, gfMulAux_succ]
    cases b.getLsbD n
    · exact ih
    · dsimp
      rw [ih, iterMulX_xor]
      exact xor_four_rearrange _ _ _ _

theorem gfMul_xor_left (a1 a2 b : Gf128) :
    gfMul (a1 ^^^ a2) b = gfMul a1 b ^^^ gfMul a2 b :=
  gfMulAux_xor_left a1 a2 b 128

theorem gfMulAux_xor_right (a b1 b2 : Gf128) (n : Nat) :
    gfMulAux a (b1 ^^^ b2) n = gfMulAux a b1 n ^^^ gfMulAux a b2 n := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [gfMulAux_succ, gfMulAux_succ, gfMulAux_succ, BitVec.getLsbD_xor]
    cases b1.getLsbD n <;> cases b2.getLsbD n
    · exact ih
    · dsimp; rw [ih, BitVec.xor_assoc]
    · dsimp
      rw [ih]
      apply BitVec.eq_of_getLsbD_eq
      intro i _
      simp only [BitVec.getLsbD_xor]
      cases (gfMulAux a b1 n).getLsbD i <;> cases (gfMulAux a b2 n).getLsbD i <;>
        cases (iterMulX n a).getLsbD i <;> rfl
    · dsimp
      rw [ih]
      exact (xor_three_cancel_mid _ _ _).symm

theorem gfMul_xor_right (a b1 b2 : Gf128) :
    gfMul a (b1 ^^^ b2) = gfMul a b1 ^^^ gfMul a b2 :=
  gfMulAux_xor_right a b1 b2 128

theorem mulX_gfMulAux (a b : Gf128) (n : Nat) :
    gfMulAux (mulX a) b n = mulX (gfMulAux a b n) := by
  induction n with
  | zero => simp [mulX_zero]
  | succ n ih =>
    rw [gfMulAux_succ, gfMulAux_succ]
    cases b.getLsbD n
    · exact ih
    · dsimp; rw [ih, iterMulX_succ_right, mulX_xor]

theorem mulX_gfMul (a b : Gf128) : gfMul (mulX a) b = mulX (gfMul a b) :=
  mulX_gfMulAux a b 128

theorem iterMulX_gfMul (k : Nat) (a b : Gf128) :
    gfMul (iterMulX k a) b = iterMulX k (gfMul a b) := by
  induction k with
  | zero => rfl
  | succ k ih =>
    simp only [iterMulX]
    rw [mulX_gfMul, ih]

theorem one_shiftLeft_getLsbD (k i : Nat) (_hk : k < 128) (hi : i < 128) :
    (1#128 <<< k).getLsbD i = decide (i = k) := by
  rw [BitVec.getLsbD_shiftLeft]
  have h_i : decide (i < 128) = true := decide_eq_true hi
  rw [h_i]
  by_cases hik : i < k
  · have h_ik : decide (i < k) = true := decide_eq_true hik
    have h_ne : decide (i = k) = false := decide_eq_false (Nat.ne_of_lt hik)
    simp [h_ik, h_ne]
  · have h_ik : decide (i < k) = false := decide_eq_false hik
    have hsub : i - k < 128 := Nat.lt_of_le_of_lt (Nat.sub_le i k) hi
    have h1 : (1#128).getLsbD (i - k) = decide (i - k = 0) := by
      rw [BitVec.getLsbD_eq_getElem hsub]
      simp [BitVec.getElem_one]
    rw [h_ik, h1]
    by_cases heq : i = k
    · subst heq; simp
    · have hpos : i - k ≠ 0 := by omega
      have h_ne1 : decide (i - k = 0) = false := decide_eq_false hpos
      have h_ne2 : decide (i = k) = false := decide_eq_false heq
      simp [h_ne1, h_ne2]

theorem iterMulX_one_lt_128 (k : Nat) (hk : k < 128) :
    iterMulX k 1#128 = 1#128 <<< k := by
  induction k with
  | zero => rfl
  | succ k ih =>
    have hk' : k < 128 := Nat.lt_trans (Nat.lt_succ_self k) hk
    simp only [iterMulX, ih hk', mulX]
    have hmsb : (1#128 <<< k).getLsbD 127 = false := by
      rw [one_shiftLeft_getLsbD k 127 hk' (by omega)]
      exact decide_eq_false (by omega)
    rw [hmsb]
    dsimp
    rw [BitVec.xor_zero]
    apply BitVec.eq_of_getLsbD_eq
    intro i hi
    rw [BitVec.getLsbD_shiftLeft, one_shiftLeft_getLsbD (k + 1) i hk hi, decide_eq_true hi]
    cases i with
    | zero => simp
    | succ j =>
      have hj : j < 128 := by omega
      have h0 : decide (j + 1 < 1) = false := decide_eq_false (by omega)
      rw [h0]
      simp only [Bool.not_false, Bool.true_and, Nat.add_sub_cancel]
      rw [one_shiftLeft_getLsbD k j hk' hj]
      by_cases hjk : j = k
      · subst hjk; simp
      · rw [decide_eq_false hjk, decide_eq_false (by omega : j + 1 ≠ k + 1)]

private theorem decide_lt_succ_of_ne (i n : Nat) (hne : i ≠ n) :
    decide (i < n + 1) = decide (i < n) := by
  by_cases hlt : i < n
  · rw [decide_eq_true hlt, decide_eq_true (by omega)]
  · rw [decide_eq_false hlt, decide_eq_false (by omega)]

private theorem gfMulAux_one_left_getLsbD (b : Gf128) (n : Nat) (hn : n ≤ 128) (i : Nat) (hi : i < 128) :
    (gfMulAux 1#128 b n).getLsbD i = (decide (i < n) && b.getLsbD i) := by
  induction n with
  | zero => simp
  | succ n ih =>
    have hn' : n < 128 := Nat.lt_of_succ_le hn
    rw [gfMulAux_succ]
    cases hbn : b.getLsbD n
    · dsimp
      rw [ih (Nat.le_of_lt hn')]
      by_cases hin : i = n
      · subst hin; simp [hbn]
      · rw [decide_lt_succ_of_ne i n hin]
    · dsimp
      rw [BitVec.getLsbD_xor, ih (Nat.le_of_lt hn'),
          iterMulX_one_lt_128 n hn', one_shiftLeft_getLsbD n i hn' hi]
      by_cases hin : i = n
      · subst hin
        rw [decide_eq_false (Nat.lt_irrefl i), decide_eq_true (Nat.lt_succ_self i), hbn]
        simp
      · rw [decide_eq_false hin, decide_lt_succ_of_ne i n hin]
        simp

theorem one_gfMul (b : Gf128) : gfMul 1#128 b = b := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  unfold gfMul
  rw [gfMulAux_one_left_getLsbD b 128 (by omega) i hi, decide_eq_true hi]
  simp

private theorem gfMul_shiftLeft_one_right (a : Gf128) (k : Nat) (hk : k < 128) :
    gfMul a (1#128 <<< k) = iterMulX k a := by
  have haux : ∀ n ≤ 128, gfMulAux a (1#128 <<< k) n =
      if k < n then iterMulX k a else 0#128 := by
    intro n hn
    induction n with
    | zero => simp
    | succ n ihn =>
      have hn' : n < 128 := Nat.lt_of_succ_le hn
      rw [gfMulAux_succ, one_shiftLeft_getLsbD k n hk hn', ihn (Nat.le_of_lt hn')]
      by_cases hnk : n = k
      · subst hnk
        simp [Nat.lt_irrefl]
      · rw [decide_eq_false hnk]
        dsimp
        by_cases hkn : k < n
        · have hkn1 : k < n + 1 := by omega
          simp [hkn, hkn1]
        · have hkn1 : ¬(k < n + 1) := by omega
          simp [hkn, hkn1]
  unfold gfMul
  rw [haux 128 (by omega)]
  simp [hk]

theorem gfMul_one (a : Gf128) : gfMul a 1#128 = a := by
  have h0 : 1#128 = 1#128 <<< 0 := rfl
  rw [h0, gfMul_shiftLeft_one_right a 0 (by omega)]
  rfl

/-- Symbolic proof of `X^128 = 0x87` (zero kernel bit-blasting!). -/
theorem iterMulX_128_one : iterMulX 128 1#128 = polyMod := by
  show mulX (iterMulX 127 1#128) = polyMod
  rw [iterMulX_one_lt_128 127 (by omega)]
  unfold mulX
  have hmsb : (1#128 <<< 127).getLsbD 127 = true := by
    rw [one_shiftLeft_getLsbD 127 127 (by omega) (by omega)]
    rfl
  have hsh : (1#128 <<< 127) <<< 1 = 0#128 := by
    apply BitVec.eq_of_getLsbD_eq
    intro i hi
    rw [BitVec.getLsbD_shiftLeft, decide_eq_true hi, BitVec.getLsbD_zero]
    cases i with
    | zero => simp
    | succ j =>
      have h0 : decide (j + 1 < 1) = false := decide_eq_false (by omega)
      rw [h0]
      simp only [Bool.not_false, Bool.true_and, Nat.add_sub_cancel]
      rw [one_shiftLeft_getLsbD 127 j (by omega) (by omega)]
      exact decide_eq_false (by omega)
  rw [hmsb, hsh]
  dsimp
  exact BitVec.zero_xor

private theorem polyMod_decomp :
    polyMod = (1#128 <<< 0) ^^^ (1#128 <<< 1) ^^^ (1#128 <<< 2) ^^^ (1#128 <<< 7) := rfl

theorem iterMulX_128_eq_mul_polyMod (a : Gf128) :
    iterMulX 128 a = gfMul a polyMod := by
  have lhs : iterMulX 128 a = gfMul polyMod a := by
    calc iterMulX 128 a
      _ = iterMulX 128 (gfMul 1#128 a) := by rw [one_gfMul]
      _ = gfMul (iterMulX 128 1#128) a := (iterMulX_gfMul 128 1#128 a).symm
      _ = gfMul polyMod a := by rw [iterMulX_128_one]
  rw [lhs, polyMod_decomp]
  repeat rw [gfMul_xor_left]
  repeat rw [gfMul_xor_right]
  rw [← iterMulX_one_lt_128 0 (by omega), ← iterMulX_one_lt_128 1 (by omega),
      ← iterMulX_one_lt_128 2 (by omega), ← iterMulX_one_lt_128 7 (by omega)]
  simp only [iterMulX_gfMul, one_gfMul]
  rw [iterMulX_one_lt_128 0 (by omega), iterMulX_one_lt_128 1 (by omega),
      iterMulX_one_lt_128 2 (by omega), iterMulX_one_lt_128 7 (by omega)]
  rw [gfMul_shiftLeft_one_right a 0 (by omega),
      gfMul_shiftLeft_one_right a 1 (by omega),
      gfMul_shiftLeft_one_right a 2 (by omega),
      gfMul_shiftLeft_one_right a 7 (by omega)]

private theorem gfMulAux_shiftLeft1 (a b : Gf128) (n : Nat) (hn : n ≤ 127) :
    gfMulAux a (b <<< 1) (n + 1) = mulX (gfMulAux a b n) := by
  induction n with
  | zero =>
    have hb0 : (b <<< 1).getLsbD 0 = false := by
      rw [BitVec.getLsbD_shiftLeft]
      simp
    rw [gfMulAux_succ, hb0, gfMulAux_zero]
    simp [mulX_zero]
  | succ n ih =>
    have hn' : n ≤ 127 := Nat.le_of_succ_le hn
    have hlt : n + 1 < 128 := by omega
    have hbit : (b <<< 1).getLsbD (n + 1) = b.getLsbD n := by
      rw [BitVec.getLsbD_shiftLeft, decide_eq_true hlt]
      have h0 : decide (n + 1 < 1) = false := decide_eq_false (by omega)
      rw [h0]
      simp
    rw [gfMulAux_succ a (b <<< 1) (n + 1), hbit, ih hn', gfMulAux_succ a b n]
    cases b.getLsbD n
    · rfl
    · dsimp
      rw [mulX_xor]
      rfl

private theorem mulX_gfMulAux_succ (a b : Gf128) (k : Nat) :
    mulX (gfMulAux a b (k + 1)) =
      mulX (gfMulAux a b k) ^^^ (if b.getLsbD k then iterMulX (k + 1) a else 0#128) := by
  rw [gfMulAux_succ]
  cases b.getLsbD k
  · simp only [Bool.false_eq_true, ite_false, BitVec.xor_zero]
  · simp only [ite_true, mulX_xor, ← iterMulX_succ]

theorem gfMul_mulX (a b : Gf128) : gfMul a (mulX b) = mulX (gfMul a b) :=
  have h1 : gfMul a (mulX b) =
      gfMul a (b <<< 1) ^^^ gfMul a (if b.getLsbD 127 then polyMod else 0#128) :=
    gfMul_xor_right a (b <<< 1) (if b.getLsbD 127 then polyMod else 0#128)
  have h2 : gfMul a (b <<< 1) = mulX (gfMulAux a b 127) :=
    (congrArg (gfMulAux a (b <<< 1)) (rfl : 128 = 127 + 1)).trans
      (gfMulAux_shiftLeft1 a b 127 (by decide))
  have h3 : gfMul a (if b.getLsbD 127 then polyMod else 0#128) =
      (if b.getLsbD 127 then iterMulX (127 + 1) a else 0#128) := by
    cases b.getLsbD 127
    · exact gfMul_zero_right a
    · exact (iterMulX_128_eq_mul_polyMod a).symm.trans
        (congrArg (fun n => iterMulX n a) (rfl : 128 = 127 + 1))
  have h4 : mulX (gfMul a b) =
      mulX (gfMulAux a b 127) ^^^ (if b.getLsbD 127 then iterMulX (127 + 1) a else 0#128) :=
    (congrArg (fun n => mulX (gfMulAux a b n)) (rfl : 128 = 127 + 1)).trans
      (mulX_gfMulAux_succ a b 127)
  h1.trans ((congr (congrArg (· ^^^ ·) h2) h3).trans h4.symm)

theorem gfMul_iterMulX (k : Nat) (a b : Gf128) :
    gfMul a (iterMulX k b) = iterMulX k (gfMul a b) := by
  induction k with
  | zero => rfl
  | succ k ih =>
    simp only [iterMulX]
    rw [gfMul_mulX, ih]

theorem gfMul_comm (a b : Gf128) : gfMul a b = gfMul b a := by
  have haux : ∀ n, gfMul a (gfMulAux 1#128 b n) = gfMul (gfMulAux 1#128 b n) a := by
    intro n
    induction n with
    | zero => simp [gfMul_zero_left, gfMul_zero_right]
    | succ n ih =>
      rw [gfMulAux_succ]
      cases b.getLsbD n
      · exact ih
      · dsimp
        rw [gfMul_xor_right, gfMul_xor_left, ih,
            gfMul_iterMulX, iterMulX_gfMul, gfMul_one, one_gfMul]
  have h128 := haux 128
  rw [show gfMulAux 1#128 b 128 = gfMul 1#128 b from rfl, one_gfMul] at h128
  exact h128

theorem gfMul_assoc (a b c : Gf128) : gfMul (gfMul a b) c = gfMul a (gfMul b c) := by
  have haux : ∀ n, gfMul (gfMul a b) (gfMulAux 1#128 c n) =
      gfMul a (gfMul b (gfMulAux 1#128 c n)) := by
    intro n
    induction n with
    | zero => simp [gfMul_zero_right]
    | succ n ih =>
      rw [gfMulAux_succ]
      cases c.getLsbD n
      · exact ih
      · dsimp
        rw [gfMul_xor_right, gfMul_xor_right, gfMul_xor_right, ih,
            gfMul_iterMulX, gfMul_iterMulX, gfMul_iterMulX, gfMul_one, gfMul_one]
  have h128 := haux 128
  rw [show gfMulAux 1#128 c 128 = gfMul 1#128 c from rfl, one_gfMul] at h128
  exact h128

/-! ## 3. Frobenius Endomorphism (`x ↦ x^(2^k)`) -/

theorem gfSquare_xor (a b : Gf128) : gfSquare (a ^^^ b) = gfSquare a ^^^ gfSquare b := by
  unfold gfSquare
  rw [gfMul_xor_left, gfMul_xor_right, gfMul_xor_right, gfMul_comm b a]
  rw [BitVec.xor_assoc, ← BitVec.xor_assoc (gfMul a b) (gfMul a b) (gfMul b b),
      BitVec.xor_self, BitVec.zero_xor]

theorem gfSquare_mul (a b : Gf128) : gfSquare (gfMul a b) = gfMul (gfSquare a) (gfSquare b) := by
  unfold gfSquare
  rw [gfMul_assoc, ← gfMul_assoc b a b, gfMul_comm b a, gfMul_assoc, gfMul_assoc]

theorem gfSquare_one : gfSquare 1#128 = 1#128 := gfMul_one 1#128
theorem gfSquare_zero : gfSquare 0#128 = 0#128 := gfMul_zero_left 0#128

theorem pow2k_xor (a b : Gf128) (k : Nat) : pow2k (a ^^^ b) k = pow2k a k ^^^ pow2k b k := by
  induction k with
  | zero => rfl
  | succ k ih => simp [pow2k, ih, gfSquare_xor]

theorem pow2k_mul (a b : Gf128) (k : Nat) : pow2k (gfMul a b) k = gfMul (pow2k a k) (pow2k b k) := by
  induction k with
  | zero => rfl
  | succ k ih => simp [pow2k, ih, gfSquare_mul]

theorem pow2k_one (k : Nat) : pow2k 1#128 k = 1#128 := by
  induction k with
  | zero => rfl
  | succ k ih => simp [pow2k, ih, gfSquare_one]

theorem pow2k_zero (k : Nat) : pow2k 0#128 k = 0#128 := by
  induction k with
  | zero => rfl
  | succ k ih => simp [pow2k, ih, gfSquare_zero]

theorem pow2k_add (a : Gf128) (j k : Nat) : pow2k a (j + k) = pow2k (pow2k a k) j := by
  induction j with
  | zero => simp [pow2k]
  | succ j ih =>
    rw [Nat.succ_add]
    simp [pow2k, ih]

theorem mulX_one_eq_genX : mulX 1#128 = genX := rfl

theorem iterMulX_eq_gfPow_genX (k : Nat) (a : Gf128) :
    iterMulX k a = gfMul (gfPow genX k) a := by
  induction k with
  | zero => simp [iterMulX, gfPow, one_gfMul]
  | succ k ih =>
    simp only [iterMulX, gfPow, ih]
    have step1 : mulX (gfMul (gfPow genX k) a) = gfMul (mulX (gfPow genX k)) a :=
      (mulX_gfMul _ _).symm
    have step2 : mulX (gfPow genX k) = gfMul genX (gfPow genX k) := by
      calc mulX (gfPow genX k)
        _ = mulX (gfMul 1#128 (gfPow genX k)) := by rw [one_gfMul]
        _ = gfMul (mulX 1#128) (gfPow genX k) := (mulX_gfMul _ _).symm
        _ = gfMul genX (gfPow genX k) := by rw [mulX_one_eq_genX]
    rw [step1, step2]

theorem pow2k_gfPow (a : Gf128) (n k : Nat) :
    pow2k (gfPow a n) k = gfPow (pow2k a k) n := by
  induction n with
  | zero => simp [gfPow, pow2k_one]
  | succ n ih => simp [gfPow, pow2k_mul, ih]

/-! ## 4. Hardware SIMD 256->128 `0x87` Reduction, Karatsuba & `FixedGf128` Equivalence -/

def clmul64x87 (x : BitVec 64) : Gf128 :=
  let w : Gf128 := x.setWidth 128
  w ^^^ (w <<< 1) ^^^ (w <<< 2) ^^^ (w <<< 7)

/-- Exact model of `reduce_neon_vec(lo, hi)` (`crates/magnetar-fast/src/field.rs:503-515`). -/
def reduceNeon (lo hi : Gf128) : Gf128 :=
  let hi0 : BitVec 64 := hi.setWidth 64
  let hi1 : BitVec 64 := (hi >>> 64).setWidth 64
  let p1 : Gf128 := clmul64x87 hi1
  let p1_lo_shl64 : Gf128 := p1 <<< 64
  let p1_hi : BitVec 64 := (p1 >>> 64).setWidth 64
  let p0 : Gf128 := clmul64x87 (hi0 ^^^ p1_hi)
  lo ^^^ p0 ^^^ p1_lo_shl64

private theorem iterMulX_zext64_le (x : BitVec 64) (k : Nat) (hk : k ≤ 64) :
    iterMulX k (x.setWidth 128) = (x.setWidth 128) <<< k := by
  let w : Gf128 := x.setWidth 128
  induction k with
  | zero => simp [iterMulX]
  | succ k ih =>
    have hk' : k ≤ 64 := Nat.le_of_succ_le hk
    simp only [iterMulX, ih hk', mulX]
    have hmsb : (w <<< k).getLsbD 127 = false := by
      rw [BitVec.getLsbD_shiftLeft]
      have h127 : decide (127 < 128) = true := rfl
      have hnk : decide (127 < k) = false := decide_eq_false (by omega)
      rw [h127, hnk]
      simp only [Bool.not_false, Bool.true_and, w, BitVec.getLsbD_setWidth]
      rw [decide_eq_true (by omega : 127 - k < 128), BitVec.getLsbD_of_ge x (127 - k) (by omega)]
      rfl
    rw [hmsb]; dsimp; rw [BitVec.xor_zero]
    apply BitVec.eq_of_getLsbD_eq
    intro i hi
    simp only [BitVec.getLsbD_shiftLeft, decide_eq_true hi, Bool.true_and]
    cases i with
    | zero => simp
    | succ j =>
      have hj : j < 128 := by omega
      have h0 : decide (j + 1 < 1) = false := decide_eq_false (by omega)
      rw [h0]
      simp only [Bool.not_false, Bool.true_and, Nat.add_sub_cancel, decide_eq_true hj]
      by_cases hjk : j < k
      · rw [decide_eq_true hjk, decide_eq_true (by omega : j + 1 < k + 1)]; simp
      · rw [decide_eq_false hjk, decide_eq_false (by omega : ¬(j + 1 < k + 1))]
        have heq : j + 1 - (k + 1) = j - k := by omega
        simp [heq]

theorem clmul64x87_eq_gfMul (x : BitVec 64) :
    clmul64x87 x = gfMul (x.setWidth 128) polyMod := by
  let w : Gf128 := x.setWidth 128
  rw [polyMod_decomp]
  repeat rw [gfMul_xor_right]
  rw [gfMul_shiftLeft_one_right w 0 (by omega),
      gfMul_shiftLeft_one_right w 1 (by omega),
      gfMul_shiftLeft_one_right w 2 (by omega),
      gfMul_shiftLeft_one_right w 7 (by omega)]
  rw [iterMulX_zext64_le x 0 (by omega),
      iterMulX_zext64_le x 1 (by omega),
      iterMulX_zext64_le x 2 (by omega),
      iterMulX_zext64_le x 7 (by omega)]
  unfold clmul64x87
  simp only [BitVec.shiftLeft_zero]

theorem gf128_split64 (v : Gf128) :
    v = (v.setWidth 64).setWidth 128 ^^^ (((v >>> 64).setWidth 64).setWidth 128 <<< 64) := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [BitVec.getLsbD_xor, BitVec.getLsbD_shiftLeft, BitVec.getLsbD_setWidth,
    BitVec.getLsbD_ushiftRight, decide_eq_true hi, Bool.true_and]
  by_cases hi64 : i < 64
  · rw [decide_eq_true hi64]
    simp
  · rw [decide_eq_false hi64]
    have hsub64 : i - 64 < 64 := by omega
    have hsub128 : i - 64 < 128 := by omega
    rw [decide_eq_true hsub128, decide_eq_true hsub64]
    have hadd : 64 + (i - 64) = i := by omega
    simp [hadd]

/-- **Theorem (Hardware SIMD 2-`pmull` Reduction Soundness)**:
    For ALL 128-bit `(lo, hi)`, `reduceNeon lo hi` (`reduce_neon_vec` in `field.rs:503`)
    computes the exact algebraic value `lo + X^128 * hi` (`lo ^^^ gfMul hi polyMod`) in `GF(2^128)`! -/
theorem reduceNeon_eq (lo hi : Gf128) :
    reduceNeon lo hi = lo ^^^ gfMul hi polyMod := by
  unfold reduceNeon
  let hi0 : BitVec 64 := hi.setWidth 64
  let hi1 : BitVec 64 := (hi >>> 64).setWidth 64
  let p1 : Gf128 := clmul64x87 hi1
  let p1_lo : BitVec 64 := p1.setWidth 64
  let p1_hi : BitVec 64 := (p1 >>> 64).setWidth 64
  have hp1_shl : p1 <<< 64 = (p1_lo.setWidth 128) <<< 64 := by
    apply BitVec.eq_of_getLsbD_eq
    intro i hi_lt
    simp only [p1_lo, BitVec.getLsbD_shiftLeft, BitVec.getLsbD_setWidth,
      decide_eq_true hi_lt, Bool.true_and]
    by_cases h64 : i < 64
    · rw [decide_eq_true h64]; simp
    · rw [decide_eq_false h64]
      have hsub64 : i - 64 < 64 := by omega
      have hsub128 : i - 64 < 128 := by omega
      rw [decide_eq_true hsub128, decide_eq_true hsub64]
      simp
  have h_xor_zext : (hi0 ^^^ p1_hi).setWidth 128 = hi0.setWidth 128 ^^^ p1_hi.setWidth 128 := by
    apply BitVec.eq_of_getLsbD_eq
    intro i _
    simp only [BitVec.getLsbD_setWidth, BitVec.getLsbD_xor]
    cases decide (i < 128) <;> cases decide (i < 64) <;>
      cases hi0.getLsbD i <;> cases p1_hi.getLsbD i <;> rfl
  change lo ^^^ clmul64x87 (hi0 ^^^ p1_hi) ^^^ (p1 <<< 64) = lo ^^^ gfMul hi polyMod
  rw [clmul64x87_eq_gfMul, h_xor_zext, gfMul_xor_left, hp1_shl,
      ← iterMulX_zext64_le p1_lo 64 (by omega)]
  have hp1_split : iterMulX 64 p1 =
      iterMulX 64 (p1_lo.setWidth 128) ^^^ gfMul (p1_hi.setWidth 128) polyMod := by
    conv => lhs; rw [gf128_split64 p1]
    change iterMulX 64 (p1_lo.setWidth 128 ^^^ ((p1_hi.setWidth 128) <<< 64)) = _
    rw [← iterMulX_zext64_le p1_hi 64 (by omega), iterMulX_xor, ← iterMulX_add 64 64,
        show 64 + 64 = 128 from rfl, iterMulX_128_eq_mul_polyMod]
  have hhi_mul : gfMul hi polyMod = gfMul (hi0.setWidth 128) polyMod ^^^ iterMulX 64 p1 := by
    conv => lhs; rw [gf128_split64 hi]
    change gfMul (hi0.setWidth 128 ^^^ ((hi1.setWidth 128) <<< 64)) polyMod = _
    rw [← iterMulX_zext64_le hi1 64 (by omega), gfMul_xor_left, iterMulX_gfMul]
    have hp1_def : gfMul (hi1.setWidth 128) polyMod = p1 := (clmul64x87_eq_gfMul hi1).symm
    rw [hp1_def]
  rw [hhi_mul, hp1_split]
  apply BitVec.eq_of_getLsbD_eq
  intro i _
  simp only [BitVec.getLsbD_xor]
  cases lo.getLsbD i <;>
    cases (gfMul (hi0.setWidth 128) polyMod).getLsbD i <;>
    cases (gfMul (p1_hi.setWidth 128) polyMod).getLsbD i <;>
    cases (iterMulX 64 (p1_lo.setWidth 128)).getLsbD i <;> rfl

/-! ## 5. Hardware Karatsuba (`mul_neon_vec`), `mul_u64_neon`, & `FixedGf128` Equivalence -/

/-- Exact 64x64 -> 128 carryless polynomial multiply (`vmull_p64` / `pclmulqdq`). -/
def clmul64Aux (a b : BitVec 64) : Nat → Gf128
  | 0 => 0#128
  | k + 1 =>
    let prev := clmul64Aux a b k
    if b.getLsbD k then prev ^^^ ((a.setWidth 128) <<< k) else prev

def clmul64 (a b : BitVec 64) : Gf128 := clmul64Aux a b 64

theorem clmul64_eq_gfMul (a b : BitVec 64) :
    clmul64 a b = gfMul (a.setWidth 128) (b.setWidth 128) := by
  have hlow : ∀ n ≤ 64, clmul64Aux a b n = gfMulAux (a.setWidth 128) (b.setWidth 128) n := by
    intro n hn
    induction n with
    | zero => rfl
    | succ n ih =>
      have hn64 : n < 64 := Nat.lt_of_succ_le hn
      have hn128 : n < 128 := by omega
      simp only [clmul64Aux, gfMulAux_succ, ih (Nat.le_of_lt hn64)]
      have hb : (b.setWidth 128).getLsbD n = b.getLsbD n := by
        rw [BitVec.getLsbD_setWidth, decide_eq_true hn128]
        simp
      rw [hb, iterMulX_zext64_le a n (by omega)]
  have hhigh : ∀ m ≤ 64,
      gfMulAux (a.setWidth 128) (b.setWidth 128) (64 + m) =
      gfMulAux (a.setWidth 128) (b.setWidth 128) 64 := by
    intro m hm
    induction m with
    | zero => rfl
    | succ m ihm =>
      rw [Nat.add_succ, gfMulAux_succ]
      have hlt128 : 64 + m < 128 := by omega
      have hb0 : (b.setWidth 128).getLsbD (64 + m) = false := by
        rw [BitVec.getLsbD_setWidth, decide_eq_true hlt128]
        exact BitVec.getLsbD_of_ge b (64 + m) (by omega)
      rw [hb0]; dsimp; exact ihm (Nat.le_of_succ_le hm)
  unfold clmul64 gfMul
  rw [hlow 64 (by omega), ← hhigh 64 (by omega)]

theorem clmul64_msb_false (a b : BitVec 64) : (clmul64 a b).getLsbD 127 = false := by
  have haux : ∀ n ≤ 64, (clmul64Aux a b n).getLsbD 127 = false := by
    intro n hn
    induction n with
    | zero => simp [clmul64Aux]
    | succ n ih =>
      have hn64 : n < 64 := Nat.lt_of_succ_le hn
      dsimp only [clmul64Aux]
      cases b.getLsbD n
      · exact ih (Nat.le_of_lt hn64)
      · simp only [ite_true, BitVec.getLsbD_xor, ih (Nat.le_of_lt hn64), BitVec.getLsbD_shiftLeft]
        have h127 : decide (127 < 128) = true := rfl
        have hnn : decide (127 < n) = false := decide_eq_false (by omega)
        rw [h127, hnn]
        simp only [Bool.not_false, Bool.true_and, BitVec.getLsbD_setWidth,
          decide_eq_true (by omega : 127 - n < 128)]
        rw [BitVec.getLsbD_of_ge a (127 - n) (by omega)]
        rfl
  exact haux 64 (by omega)

/-- Single-stage 64-bit shift-and-reduce identity used by `mul_u64_neon` and `FixedGf128`. -/
theorem single_stage_reduce64 (q : Gf128) :
    iterMulX 64 q = (q <<< 64) ^^^ clmul64x87 ((q >>> 64).setWidth 64) := by
  let q0 : BitVec 64 := q.setWidth 64
  let q1 : BitVec 64 := (q >>> 64).setWidth 64
  have hshl : q <<< 64 = (q0.setWidth 128) <<< 64 := by
    apply BitVec.eq_of_getLsbD_eq
    intro i hi
    simp only [q0, BitVec.getLsbD_shiftLeft, BitVec.getLsbD_setWidth,
      decide_eq_true hi, Bool.true_and]
    by_cases h64 : i < 64
    · rw [decide_eq_true h64]; simp
    · rw [decide_eq_false h64]
      have hs64 : i - 64 < 64 := by omega
      have hs128 : i - 64 < 128 := by omega
      rw [decide_eq_true hs128, decide_eq_true hs64]
      simp
  conv => lhs; rw [gf128_split64 q]
  change iterMulX 64 (q0.setWidth 128 ^^^ ((q1.setWidth 128) <<< 64)) = _
  rw [← iterMulX_zext64_le q1 64 (by omega), iterMulX_xor, ← iterMulX_add 64 64,
      show 64 + 64 = 128 from rfl, iterMulX_128_eq_mul_polyMod,
      iterMulX_zext64_le q0 64 (by omega), ← hshl, clmul64x87_eq_gfMul]

/-- Exact model of `mul_u64_neon(a, b)` (`crates/magnetar-fast/src/field.rs:530-551`). -/
def mulU64Neon (a : Gf128) (b : BitVec 64) : Gf128 :=
  let a0 : BitVec 64 := a.setWidth 64
  let a1 : BitVec 64 := (a >>> 64).setWidth 64
  let p_lo : Gf128 := clmul64 a0 b
  let p_hi : Gf128 := clmul64 a1 b
  let red : Gf128 := clmul64x87 ((p_hi >>> 64).setWidth 64)
  p_lo ^^^ (p_hi <<< 64) ^^^ red

theorem mulU64Neon_eq_gfMul (a : Gf128) (b : BitVec 64) :
    mulU64Neon a b = gfMul a (b.setWidth 128) := by
  unfold mulU64Neon
  let a0 : BitVec 64 := a.setWidth 64
  let a1 : BitVec 64 := (a >>> 64).setWidth 64
  rw [BitVec.xor_assoc, ← single_stage_reduce64 (clmul64 a1 b),
      clmul64_eq_gfMul a0 b, clmul64_eq_gfMul a1 b, ← iterMulX_gfMul]
  conv => rhs; rw [gf128_split64 a]
  change _ = gfMul (a0.setWidth 128 ^^^ ((a1.setWidth 128) <<< 64)) (b.setWidth 128)
  rw [← iterMulX_zext64_le a1 64 (by omega), gfMul_xor_left]

/-- Exact model of `mul_neon_vec` (3-`pmull` Karatsuba + 2-`pmull` `reduce_neon_vec`, `field.rs:456-498`). -/
def mulKaratsubaNeon (a b : Gf128) : Gf128 :=
  let a0 : BitVec 64 := a.setWidth 64
  let a1 : BitVec 64 := (a >>> 64).setWidth 64
  let b0 : BitVec 64 := b.setWidth 64
  let b1 : BitVec 64 := (b >>> 64).setWidth 64
  let z0 : Gf128 := clmul64 a0 b0
  let z2 : Gf128 := clmul64 a1 b1
  let z1_raw : Gf128 := clmul64 (a0 ^^^ a1) (b0 ^^^ b1)
  let z1 : Gf128 := z1_raw ^^^ z0 ^^^ z2
  let lo : Gf128 := z0 ^^^ (z1 <<< 64)
  let hi : Gf128 := z2 ^^^ ((z1 >>> 64).setWidth 64).setWidth 128
  reduceNeon lo hi

theorem mulKaratsubaNeon_eq_gfMul (a b : Gf128) :
    mulKaratsubaNeon a b = gfMul a b := by
  unfold mulKaratsubaNeon
  let a0 : BitVec 64 := a.setWidth 64
  let a1 : BitVec 64 := (a >>> 64).setWidth 64
  let b0 : BitVec 64 := b.setWidth 64
  let b1 : BitVec 64 := (b >>> 64).setWidth 64
  let z0 : Gf128 := clmul64 a0 b0
  let z2 : Gf128 := clmul64 a1 b1
  let z1 : Gf128 := clmul64 (a0 ^^^ a1) (b0 ^^^ b1) ^^^ z0 ^^^ z2
  let z1_lo : BitVec 64 := z1.setWidth 64
  let z1_hi : BitVec 64 := (z1 >>> 64).setWidth 64
  have hz1_shl : z1 <<< 64 = (z1_lo.setWidth 128) <<< 64 := by
    apply BitVec.eq_of_getLsbD_eq
    intro i hi
    simp only [z1_lo, BitVec.getLsbD_shiftLeft, BitVec.getLsbD_setWidth,
      decide_eq_true hi, Bool.true_and]
    by_cases h64 : i < 64
    · rw [decide_eq_true h64]; simp
    · rw [decide_eq_false h64]
      rw [decide_eq_true (by omega : i - 64 < 128), decide_eq_true (by omega : i - 64 < 64)]
      simp
  rw [reduceNeon_eq, gfMul_xor_left, hz1_shl, ← iterMulX_zext64_le z1_lo 64 (by omega)]
  -- `iterMulX 64 z1 = iterMulX 64 (z1_lo.setWidth 128) ^^^ gfMul (z1_hi.setWidth 128) polyMod`!
  have hz1_64 : iterMulX 64 z1 =
      iterMulX 64 (z1_lo.setWidth 128) ^^^ gfMul (z1_hi.setWidth 128) polyMod := by
    conv => lhs; rw [gf128_split64 z1]
    change iterMulX 64 (z1_lo.setWidth 128 ^^^ ((z1_hi.setWidth 128) <<< 64)) = _
    rw [← iterMulX_zext64_le z1_hi 64 (by omega), iterMulX_xor, ← iterMulX_add 64 64,
        show 64 + 64 = 128 from rfl, iterMulX_128_eq_mul_polyMod]
  have hrecomb :
      (z0 ^^^ iterMulX 64 (z1_lo.setWidth 128)) ^^^
      (gfMul z2 polyMod ^^^ gfMul (z1_hi.setWidth 128) polyMod) =
      z0 ^^^ iterMulX 64 z1 ^^^ iterMulX 128 z2 := by
    rw [hz1_64, iterMulX_128_eq_mul_polyMod z2]
    apply BitVec.eq_of_getLsbD_eq
    intro i _
    simp only [BitVec.getLsbD_xor]
    cases z0.getLsbD i <;>
      cases (iterMulX 64 (z1_lo.setWidth 128)).getLsbD i <;>
      cases (gfMul z2 polyMod).getLsbD i <;>
      cases (gfMul (z1_hi.setWidth 128) polyMod).getLsbD i <;> rfl
  rw [hrecomb]
  -- Now verify Karatsuba polynomial identity over `GF(2^128)`!
  have h_zext_xor : ∀ u v : BitVec 64, (u ^^^ v).setWidth 128 = u.setWidth 128 ^^^ v.setWidth 128 := by
    intro u v
    apply BitVec.eq_of_getLsbD_eq
    intro i _
    simp only [BitVec.getLsbD_setWidth, BitVec.getLsbD_xor]
    cases decide (i < 128) <;> cases decide (i < 64) <;>
      cases u.getLsbD i <;> cases v.getLsbD i <;> rfl
  have hz1_val : z1 = gfMul (a0.setWidth 128) (b1.setWidth 128) ^^^
                      gfMul (a1.setWidth 128) (b0.setWidth 128) := by
    simp only [z1, z0, z2, clmul64_eq_gfMul, h_zext_xor, gfMul_xor_left, gfMul_xor_right]
    apply BitVec.eq_of_getLsbD_eq
    intro i _
    simp only [BitVec.getLsbD_xor]
    cases (gfMul (a0.setWidth 128) (b0.setWidth 128)).getLsbD i <;>
      cases (gfMul (a0.setWidth 128) (b1.setWidth 128)).getLsbD i <;>
      cases (gfMul (a1.setWidth 128) (b0.setWidth 128)).getLsbD i <;>
      cases (gfMul (a1.setWidth 128) (b1.setWidth 128)).getLsbD i <;> rfl
  conv => rhs; rw [gf128_split64 a, gf128_split64 b]
  change _ = gfMul (a0.setWidth 128 ^^^ ((a1.setWidth 128) <<< 64))
                   (b0.setWidth 128 ^^^ ((b1.setWidth 128) <<< 64))
  rw [← iterMulX_zext64_le a1 64 (by omega), ← iterMulX_zext64_le b1 64 (by omega)]
  rw [gfMul_xor_left, gfMul_xor_right, gfMul_xor_right,
      iterMulX_gfMul, gfMul_iterMulX, iterMulX_gfMul, gfMul_iterMulX, ← iterMulX_add 64 64,
      show 64 + 64 = 128 from rfl]
  simp only [z0, z2, clmul64_eq_gfMul, hz1_val, iterMulX_xor]
  apply BitVec.eq_of_getLsbD_eq
  intro i _
  simp only [BitVec.getLsbD_xor]
  cases (gfMul (a0.setWidth 128) (b0.setWidth 128)).getLsbD i <;>
    cases (iterMulX 64 (gfMul (a0.setWidth 128) (b1.setWidth 128))).getLsbD i <;>
    cases (iterMulX 64 (gfMul (a1.setWidth 128) (b0.setWidth 128))).getLsbD i <;>
    cases (iterMulX 128 (gfMul (a1.setWidth 128) (b1.setWidth 128))).getLsbD i <;> rfl

/-- Unreduced 128×128 -> 256-bit Karatsuba carryless product `(lo, hi)` (`field.rs:clmul_u128_unreduced`). -/
def clmul128Unreduced (a b : Gf128) : Gf128 × Gf128 :=
  let a0 : BitVec 64 := a.setWidth 64
  let a1 : BitVec 64 := (a >>> 64).setWidth 64
  let b0 : BitVec 64 := b.setWidth 64
  let b1 : BitVec 64 := (b >>> 64).setWidth 64
  let z0 : Gf128 := clmul64 a0 b0
  let z2 : Gf128 := clmul64 a1 b1
  let z1 : Gf128 := clmul64 (a0 ^^^ a1) (b0 ^^^ b1) ^^^ z0 ^^^ z2
  (z0 ^^^ (z1 <<< 64), z2 ^^^ ((z1 >>> 64).setWidth 64).setWidth 128)

theorem reduceNeon_clmul128Unreduced (a b : Gf128) :
    reduceNeon (clmul128Unreduced a b).1 (clmul128Unreduced a b).2 = gfMul a b :=
  mulKaratsubaNeon_eq_gfMul a b

theorem reduceNeon_zero : reduceNeon 0#128 0#128 = 0#128 := by
  rw [reduceNeon_eq, gfMul_zero_left, BitVec.xor_zero]

/-- **`F_2`-Linearity of 256 -> 128 Hardware Reduction (`field.rs:reduce_gf128_256`)**:
    Accumulating unreduced 256-bit carryless products via 128-bit XOR before reducing produces the
    exact same result as reducing each product individually! -/
theorem reduceNeon_xor (lo1 hi1 lo2 hi2 : Gf128) :
    reduceNeon (lo1 ^^^ lo2) (hi1 ^^^ hi2) = reduceNeon lo1 hi1 ^^^ reduceNeon lo2 hi2 := by
  rw [reduceNeon_eq, reduceNeon_eq, reduceNeon_eq, gfMul_xor_left]
  apply BitVec.eq_of_getLsbD_eq
  intro i _
  simp only [BitVec.getLsbD_xor]
  cases lo1.getLsbD i <;> cases lo2.getLsbD i <;>
    cases (gfMul hi1 polyMod).getLsbD i <;> cases (gfMul hi2 polyMod).getLsbD i <;> rfl

/-- Unreduced 256-bit accumulator loop used by `dual_r1cs_gruen_range`, `VirtualSpartan`, and
    `Precompile` Dual-R1CS (`field.rs`, `virtual_spartan.rs`, `precompile/mod.rs`). -/
def deferredClmulAcc : List (Gf128 × Gf128) → Gf128 × Gf128
  | [] => (0#128, 0#128)
  | (a, b) :: rest =>
    let u := clmul128Unreduced a b
    let acc := deferredClmulAcc rest
    (u.1 ^^^ acc.1, u.2 ^^^ acc.2)

def deferredClmulSum (pairs : List (Gf128 × Gf128)) : Gf128 :=
  let s := deferredClmulAcc pairs
  reduceNeon s.1 s.2

/-- **Theorem (Deferred 256-Bit Carryless Accumulation Soundness & Completeness)**:
    XOR-accumulating arbitrarily many unreduced 256-bit Karatsuba products `(lo_i, hi_i)` and
    applying `reduceNeon` (`reduce_gf128_256`) ONCE at the end equals `∑_i gfMul a_i b_i` bit-for-bit! -/
theorem deferredClmulSum_eq_gfMulSum :
    ∀ (pairs : List (Gf128 × Gf128)),
      deferredClmulSum pairs = pairs.foldr (fun p acc => gfMul p.1 p.2 ^^^ acc) 0#128
  | [] => reduceNeon_zero
  | (a, b) :: rest => by
    unfold deferredClmulSum
    dsimp only [deferredClmulAcc, List.foldr]
    rw [reduceNeon_xor, reduceNeon_clmul128Unreduced a b]
    rw [← deferredClmulSum_eq_gfMulSum rest]
    rfl

/-- Exact model of `FixedGf128::new` + `mul_fixed_neon_vec` (`field.rs:607-702`). -/
def mulFixedNeon (a b : Gf128) : Gf128 :=
  let b0 : BitVec 64 := b.setWidth 64
  let b1 : BitVec 64 := (b >>> 64).setWidth 64
  let b_sh : Gf128 := single_stage_b_sh b
  let s0 : BitVec 64 := b_sh.setWidth 64
  let s1 : BitVec 64 := (b_sh >>> 64).setWidth 64
  let a0 : BitVec 64 := a.setWidth 64
  let a1 : BitVec 64 := (a >>> 64).setWidth 64
  let l : Gf128 := clmul64 a0 b0 ^^^ clmul64 a1 s0
  let q : Gf128 := clmul64 a0 b1 ^^^ clmul64 a1 s1
  l ^^^ (q <<< 64) ^^^ clmul64x87 ((q >>> 64).setWidth 64)
where
  single_stage_b_sh (b : Gf128) : Gf128 :=
    (b <<< 64) ^^^ clmul64x87 ((b >>> 64).setWidth 64)

theorem mulFixedNeon_eq_gfMul (a b : Gf128) :
    mulFixedNeon a b = gfMul a b := by
  unfold mulFixedNeon mulFixedNeon.single_stage_b_sh
  let a0 : BitVec 64 := a.setWidth 64
  let a1 : BitVec 64 := (a >>> 64).setWidth 64
  let b0 : BitVec 64 := b.setWidth 64
  let b1 : BitVec 64 := (b >>> 64).setWidth 64
  let b_sh : Gf128 := (b <<< 64) ^^^ clmul64x87 b1
  have hb_sh : b_sh = iterMulX 64 b := (single_stage_reduce64 b).symm
  let s0 : BitVec 64 := b_sh.setWidth 64
  let s1 : BitVec 64 := (b_sh >>> 64).setWidth 64
  let l : Gf128 := clmul64 a0 b0 ^^^ clmul64 a1 s0
  let q : Gf128 := clmul64 a0 b1 ^^^ clmul64 a1 s1
  change l ^^^ (q <<< 64) ^^^ clmul64x87 ((q >>> 64).setWidth 64) = gfMul a b
  rw [BitVec.xor_assoc, ← single_stage_reduce64 q]
  simp only [l, q, iterMulX_xor, clmul64_eq_gfMul]
  rw [xor_four_rearrange, ← gfMul_iterMulX 64 (a0.setWidth 128) (b1.setWidth 128),
      ← gfMul_iterMulX 64 (a1.setWidth 128) (s1.setWidth 128),
      ← gfMul_xor_right (a0.setWidth 128), ← gfMul_xor_right (a1.setWidth 128),
      iterMulX_zext64_le b1 64 (by omega), iterMulX_zext64_le s1 64 (by omega)]
  have hb_re : b0.setWidth 128 ^^^ ((b1.setWidth 128) <<< 64) = b := (gf128_split64 b).symm
  have hs_re : s0.setWidth 128 ^^^ ((s1.setWidth 128) <<< 64) = b_sh := (gf128_split64 b_sh).symm
  have ha_re : a0.setWidth 128 ^^^ ((a1.setWidth 128) <<< 64) = a := (gf128_split64 a).symm
  rw [hb_re, hs_re, hb_sh, gfMul_iterMulX, ← iterMulX_gfMul, ← gfMul_xor_left,
      iterMulX_zext64_le a1 64 (by omega)]
  rw [ha_re]

/-! ## 6. Fast Bit-Spread Squaring & Rabin Generator Verification -/

def spread32 (v0 : BitVec 64) : BitVec 64 :=
  let v := v0 &&& 0x00000000FFFFFFFF#64
  let v := (v ^^^ (v <<< 16)) &&& 0x0000FFFF0000FFFF#64
  let v := (v ^^^ (v <<< 8))  &&& 0x00FF00FF00FF00FF#64
  let v := (v ^^^ (v <<< 4))  &&& 0x0F0F0F0F0F0F0F0F#64
  let v := (v ^^^ (v <<< 2))  &&& 0x3333333333333333#64
  (v ^^^ (v <<< 1))           &&& 0x5555555555555555#64

def spread64To128 (x : BitVec 64) : Gf128 :=
  let lo64 := spread32 x
  let hi64 := spread32 (x >>> 32)
  lo64.setWidth 128 ^^^ ((hi64.setWidth 128) <<< 64)

/-- Fast hardware-style squaring: `(a0 + a1 * X^64)^2 = reduceNeon(spread(a0), spread(a1))`. -/
def squareFast (a : Gf128) : Gf128 :=
  let a0 : BitVec 64 := a.setWidth 64
  let a1 : BitVec 64 := (a >>> 64).setWidth 64
  reduceNeon (spread64To128 a0) (spread64To128 a1)

def pow2kFast (a : Gf128) : Nat → Gf128
  | 0 => a
  | k + 1 => squareFast (pow2kFast a k)

private theorem bv64_and_xor (a b m : BitVec 64) :
    ((a ^^^ b) &&& m) = ((a &&& m) ^^^ (b &&& m)) := by
  apply BitVec.eq_of_getLsbD_eq
  intro i _
  simp only [BitVec.getLsbD_and, BitVec.getLsbD_xor]
  cases a.getLsbD i <;> cases b.getLsbD i <;> cases m.getLsbD i <;> rfl

private theorem bv64_shr_xor (a b : BitVec 64) (s : Nat) :
    ((a ^^^ b) >>> s) = ((a >>> s) ^^^ (b >>> s)) := by
  apply BitVec.eq_of_getLsbD_eq
  intro i _
  simp only [BitVec.getLsbD_ushiftRight, BitVec.getLsbD_xor]

private theorem bv64_step_xor (a b m : BitVec 64) (s : Nat) :
    (((a ^^^ b) ^^^ ((a ^^^ b) <<< s)) &&& m) =
    (((a ^^^ (a <<< s)) &&& m) ^^^ ((b ^^^ (b <<< s)) &&& m)) := by
  rw [shiftLeft_xor, xor_four_rearrange, bv64_and_xor]

theorem spread32_xor (u w : BitVec 64) :
    spread32 (u ^^^ w) = spread32 u ^^^ spread32 w := by
  dsimp only [spread32]
  rw [bv64_and_xor u w 0x00000000FFFFFFFF#64]
  rw [bv64_step_xor _ _ 0x0000FFFF0000FFFF#64 16]
  rw [bv64_step_xor _ _ 0x00FF00FF00FF00FF#64 8]
  rw [bv64_step_xor _ _ 0x0F0F0F0F0F0F0F0F#64 4]
  rw [bv64_step_xor _ _ 0x3333333333333333#64 2]
  rw [bv64_step_xor _ _ 0x5555555555555555#64 1]

theorem spread64To128_xor (x y : BitVec 64) :
    spread64To128 (x ^^^ y) = spread64To128 x ^^^ spread64To128 y := by
  dsimp only [spread64To128]
  have hz : ∀ a b : BitVec 64, (a ^^^ b).setWidth 128 = a.setWidth 128 ^^^ b.setWidth 128 := by
    intro a b
    apply BitVec.eq_of_getLsbD_eq
    intro i _
    simp only [BitVec.getLsbD_setWidth, BitVec.getLsbD_xor]
    cases decide (i < 128) <;> cases decide (i < 64) <;>
      cases a.getLsbD i <;> cases b.getLsbD i <;> rfl
  rw [spread32_xor, bv64_shr_xor, spread32_xor, hz, hz, shiftLeft_xor]
  exact xor_four_rearrange _ _ _ _

private theorem spread64_basis (k : Nat) (hk : k < 64) :
    spread64To128 (1#64 <<< k) = 1#128 <<< (2 * k) := by
  match k with
  | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15
  | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 | 24 | 25 | 26 | 27 | 28 | 29 | 30 | 31
  | 32 | 33 | 34 | 35 | 36 | 37 | 38 | 39 | 40 | 41 | 42 | 43 | 44 | 45 | 46 | 47
  | 48 | 49 | 50 | 51 | 52 | 53 | 54 | 55 | 56 | 57 | 58 | 59 | 60 | 61 | 62 | 63 => rfl
  | k + 64 => omega

private def bv64Prefix (x : BitVec 64) : Nat → BitVec 64
  | 0 => 0#64
  | k + 1 => if x.getLsbD k then bv64Prefix x k ^^^ (1#64 <<< k) else bv64Prefix x k

private theorem one64_shiftLeft_getLsbD (k i : Nat) (_hk : k < 64) (hi : i < 64) :
    (1#64 <<< k).getLsbD i = decide (i = k) := by
  rw [BitVec.getLsbD_shiftLeft, decide_eq_true hi]
  by_cases hik : i < k
  · rw [decide_eq_true hik, decide_eq_false (Nat.ne_of_lt hik)]; rfl
  · rw [decide_eq_false hik]
    have hsub : i - k < 64 := Nat.lt_of_le_of_lt (Nat.sub_le i k) hi
    have h1 : (1#64).getLsbD (i - k) = decide (i - k = 0) := by
      rw [BitVec.getLsbD_eq_getElem hsub]
      simp [BitVec.getElem_one]
    rw [h1]
    by_cases heq : i = k
    · subst heq; simp
    · rw [decide_eq_false (by omega : i - k ≠ 0), decide_eq_false heq]; rfl

private theorem bv64Prefix_eq_self (x : BitVec 64) : bv64Prefix x 64 = x := by
  have haux : ∀ n ≤ 64, ∀ i < 64, (bv64Prefix x n).getLsbD i = (decide (i < n) && x.getLsbD i) := by
    intro n hn
    induction n with
    | zero => intro i _; simp [bv64Prefix]
    | succ n ih =>
      intro i hi
      have hn' : n < 64 := Nat.lt_of_succ_le hn
      simp only [bv64Prefix]
      cases hxn : x.getLsbD n
      · dsimp
        rw [ih (Nat.le_of_lt hn') i hi]
        by_cases hin : i = n
        · subst hin; simp [hxn]
        · rw [decide_lt_succ_of_ne i n hin]
      · dsimp
        rw [BitVec.getLsbD_xor, ih (Nat.le_of_lt hn') i hi, one64_shiftLeft_getLsbD n i hn' hi]
        by_cases hin : i = n
        · subst hin
          rw [decide_eq_false (Nat.lt_irrefl i), decide_eq_true (Nat.lt_succ_self i), hxn]
          simp
        · rw [decide_eq_false hin, decide_lt_succ_of_ne i n hin]; simp
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  rw [haux 64 (by omega) i hi, decide_eq_true hi]; simp

theorem spread64To128_eq_gfSquare (x : BitVec 64) :
    spread64To128 x = gfSquare (x.setWidth 128) := by
  have hz : ∀ a b : BitVec 64, (a ^^^ b).setWidth 128 = a.setWidth 128 ^^^ b.setWidth 128 := by
    intro a b
    apply BitVec.eq_of_getLsbD_eq
    intro i _
    simp only [BitVec.getLsbD_setWidth, BitVec.getLsbD_xor]
    cases decide (i < 128) <;> cases decide (i < 64) <;>
      cases a.getLsbD i <;> cases b.getLsbD i <;> rfl
  have h1_shl : ∀ k < 64, (1#64 <<< k).setWidth 128 = 1#128 <<< k := by
    intro k hk
    apply BitVec.eq_of_getLsbD_eq
    intro i hi
    rw [BitVec.getLsbD_setWidth, decide_eq_true hi, one_shiftLeft_getLsbD k i (by omega) hi]
    by_cases hi64 : i < 64
    · simp [one64_shiftLeft_getLsbD k i hk hi64]
    · rw [BitVec.getLsbD_of_ge _ i (by omega), decide_eq_false (by omega : i ≠ k)]
      rfl
  have hbasis_sq : ∀ k < 64, gfSquare (1#128 <<< k) = 1#128 <<< (2 * k) := by
    intro k hk
    unfold gfSquare
    rw [← iterMulX_one_lt_128 k (by omega), iterMulX_gfMul, gfMul_iterMulX,
        gfMul_one, ← iterMulX_add, show k + k = 2 * k by omega,
        iterMulX_one_lt_128 (2 * k) (by omega)]
  have hzero : spread64To128 0#64 = gfSquare ((0#64).setWidth 128) := by
    have h1 : spread64To128 0#64 = 0#128 := rfl
    have h2 : (0#64).setWidth 128 = 0#128 := rfl
    rw [h1, h2, gfSquare_zero]
  have haux : ∀ n ≤ 64, spread64To128 (bv64Prefix x n) = gfSquare ((bv64Prefix x n).setWidth 128) := by
    intro n hn
    induction n with
    | zero => exact hzero
    | succ n ih =>
      have hn' : n < 64 := Nat.lt_of_succ_le hn
      simp only [bv64Prefix]
      cases x.getLsbD n
      · exact ih (Nat.le_of_lt hn')
      · dsimp
        rw [spread64To128_xor, hz, gfSquare_xor, ih (Nat.le_of_lt hn'),
            spread64_basis n hn', h1_shl n hn', hbasis_sq n hn']
  have h64 := haux 64 (by omega)
  rw [bv64Prefix_eq_self x] at h64
  exact h64

/-- **Theorem (`squareFast` = `gfSquare`)**: Hardware bit-spread + 2-`pmull` reduction equals `gfSquare`! -/
theorem squareFast_eq_gfSquare (a : Gf128) : squareFast a = gfSquare a := by
  unfold squareFast
  let a0 : BitVec 64 := a.setWidth 64
  let a1 : BitVec 64 := (a >>> 64).setWidth 64
  rw [reduceNeon_eq, spread64To128_eq_gfSquare a0, spread64To128_eq_gfSquare a1]
  conv => rhs; rw [gf128_split64 a]
  change _ = gfSquare (a0.setWidth 128 ^^^ ((a1.setWidth 128) <<< 64))
  rw [← iterMulX_zext64_le a1 64 (by omega), gfSquare_xor]
  have hhi : gfSquare (iterMulX 64 (a1.setWidth 128)) = gfMul (gfSquare (a1.setWidth 128)) polyMod := by
    unfold gfSquare
    rw [iterMulX_gfMul, gfMul_iterMulX, ← iterMulX_add 64 64,
        show 64 + 64 = 128 from rfl, iterMulX_128_eq_mul_polyMod]
  rw [hhi]

theorem pow2kFast_eq_pow2k (a : Gf128) (k : Nat) : pow2kFast a k = pow2k a k := by
  induction k with
  | zero => rfl
  | succ k ih => simp [pow2kFast, pow2k, ih, squareFast_eq_gfSquare]

/-- Strict `Nat`-unboxed iteration of `squareFast`: `.toNat` forces Lean's C++ GMP kernel
    to collapse each step `0..k` to a single flat `Nat` literal (`O(k)` total work instead of exponential WHNF). -/
def pow2kNat (x : Nat) : Nat → Nat
  | 0 => x
  | k + 1 => (squareFast (BitVec.ofNat 128 (pow2kNat x k))).toNat

theorem ofNat_pow2kNat_eq_pow2kFast (a : Gf128) (k : Nat) :
    BitVec.ofNat 128 (pow2kNat a.toNat k) = pow2kFast a k := by
  induction k with
  | zero =>
    dsimp only [pow2kNat, pow2kFast]
    simp [BitVec.ofNat_toNat]
  | succ k ih =>
    dsimp only [pow2kNat, pow2kFast]
    rw [BitVec.ofNat_toNat, ih]
    simp

set_option maxRecDepth 200000 in
/-- Generator identity `X^(2^128) = X` in `F_2[X] / (X^128 + X^7 + X^2 + X + 1)`. -/
theorem pow2k_genX_128 : pow2k genX 128 = genX := by
  rw [← pow2kFast_eq_pow2k, ← ofNat_pow2kNat_eq_pow2kFast]
  rfl

/-- Every element of `GF(2^128)` satisfies `a^(2^128) = a`! -/
theorem pow2k_128_eq_self (a : Gf128) : pow2k a 128 = a := by
  have haux : ∀ n, pow2k (gfMulAux 1#128 a n) 128 = gfMulAux 1#128 a n := by
    intro n
    induction n with
    | zero => simp [pow2k_zero]
    | succ n ih =>
      rw [gfMulAux_succ]
      cases a.getLsbD n
      · exact ih
      · dsimp
        rw [pow2k_xor, ih, iterMulX_eq_gfPow_genX, gfMul_one,
            pow2k_gfPow, pow2k_genX_128]
  have h128 := haux 128
  rw [show gfMulAux 1#128 a 128 = gfMul 1#128 a from rfl, one_gfMul] at h128
  exact h128

/-- Fast Itoh–Tsujii inverse using `squareFast` and `mulFixedNeon` for instant kernel reduction! -/
def gfInvFast (self : Gf128) : Gf128 :=
  if self == 0#128 then 0#128
  else
    let x1 := self
    let x2 := mulFixedNeon (squareFast x1) x1
    let x3 := mulFixedNeon (squareFast x2) x1
    let x6 := mulFixedNeon (pow2kFast x3 3) x3
    let x7 := mulFixedNeon (squareFast x6) x1
    let x14 := mulFixedNeon (pow2kFast x7 7) x7
    let x15 := mulFixedNeon (squareFast x14) x1
    let x30 := mulFixedNeon (pow2kFast x15 15) x15
    let x31 := mulFixedNeon (squareFast x30) x1
    let x62 := mulFixedNeon (pow2kFast x31 31) x31
    let x63 := mulFixedNeon (squareFast x62) x1
    let x126 := mulFixedNeon (pow2kFast x63 63) x63
    let x127 := mulFixedNeon (squareFast x126) x1
    squareFast x127

theorem gfInvFast_eq_gfInv (a : Gf128) : gfInvFast a = gfInv a := by
  unfold gfInvFast gfInv
  simp only [mulFixedNeon_eq_gfMul, squareFast_eq_gfSquare, pow2kFast_eq_pow2k]

/-- Algebraic identity for `gfInv`: for every `a`, `a * (a * gfInv a) = a`! -/
theorem gfMul_self_gfMul_gfInv (a : Gf128) :
    gfMul a (gfMul a (gfInv a)) = a := by
  by_cases ha : a = 0#128
  · subst ha; simp [gfMul_zero_left]
  · have hbeq : (a == 0#128) = false := beq_false_of_ne ha
    unfold gfInv
    rw [hbeq]
    dsimp
    have step_sq : ∀ x k, gfMul a x = pow2k a k →
        gfMul a (gfMul (gfSquare x) a) = pow2k a (k + 1) := by
      intro x k hx
      calc gfMul a (gfMul (gfSquare x) a)
        _ = gfMul (gfMul a a) (gfSquare x) := by rw [gfMul_comm (gfSquare x) a, ← gfMul_assoc]
        _ = gfSquare (gfMul a x) := (gfSquare_mul a x).symm
        _ = pow2k a (k + 1) := by rw [hx]; rfl
    have step_dbl : ∀ x k, gfMul a x = pow2k a k →
        gfMul a (gfMul (pow2k x k) x) = pow2k a (k + k) := by
      intro x k hx
      calc gfMul a (gfMul (pow2k x k) x)
        _ = gfMul (pow2k x k) (gfMul a x) := by
          rw [← gfMul_assoc, gfMul_comm a (pow2k x k), gfMul_assoc]
        _ = gfMul (pow2k a k) (pow2k x k) := by rw [hx, gfMul_comm]
        _ = pow2k (gfMul a x) k := (pow2k_mul a x k).symm
        _ = pow2k a (k + k) := by rw [hx, ← pow2k_add]
    have s1 : gfMul a a = pow2k a 1 := rfl
    let x2 := gfMul (gfSquare a) a
    have s2 : gfMul a x2 = pow2k a 2 := step_sq a 1 s1
    let x3 := gfMul (gfSquare x2) a
    have s3 : gfMul a x3 = pow2k a 3 := step_sq x2 2 s2
    let x6 := gfMul (pow2k x3 3) x3
    have s6 : gfMul a x6 = pow2k a 6 := step_dbl x3 3 s3
    let x7 := gfMul (gfSquare x6) a
    have s7 : gfMul a x7 = pow2k a 7 := step_sq x6 6 s6
    let x14 := gfMul (pow2k x7 7) x7
    have s14 : gfMul a x14 = pow2k a 14 := step_dbl x7 7 s7
    let x15 := gfMul (gfSquare x14) a
    have s15 : gfMul a x15 = pow2k a 15 := step_sq x14 14 s14
    let x30 := gfMul (pow2k x15 15) x15
    have s30 : gfMul a x30 = pow2k a 30 := step_dbl x15 15 s15
    let x31 := gfMul (gfSquare x30) a
    have s31 : gfMul a x31 = pow2k a 31 := step_sq x30 30 s30
    let x62 := gfMul (pow2k x31 31) x31
    have s62 : gfMul a x62 = pow2k a 62 := step_dbl x31 31 s31
    let x63 := gfMul (gfSquare x62) a
    have s63 : gfMul a x63 = pow2k a 63 := step_sq x62 62 s62
    let x126 := gfMul (pow2k x63 63) x63
    have s126 : gfMul a x126 = pow2k a 126 := step_dbl x63 63 s63
    let x127 := gfMul (gfSquare x126) a
    have s127 : gfMul a x127 = pow2k a 127 := step_sq x126 126 s126
    change gfMul a (gfMul a (gfSquare x127)) = a
    calc gfMul a (gfMul a (gfSquare x127))
      _ = gfMul (gfMul a a) (gfSquare x127) := (gfMul_assoc a a (gfSquare x127)).symm
      _ = gfSquare (gfMul a x127) := (gfSquare_mul a x127).symm
      _ = pow2k a 128 := by rw [s127]; rfl
      _ = a := pow2k_128_eq_self a

/-- Rabin's second irreducibility condition in `Gf128`: `Y_64 = X^(2^64) + X` is a unit in `Gf128`! -/
def rabinY64Val : Gf128 := 0x61651fea6b5832b944e598a795a299f4#128
def rabinU64Val : Gf128 := 0x9e4af928ddbc838a41a8cafd2c95b018#128

set_option maxRecDepth 200000 in
theorem rabinY64_eq : pow2k genX 64 ^^^ genX = rabinY64Val := by
  rw [← pow2kFast_eq_pow2k, ← ofNat_pow2kNat_eq_pow2kFast]
  rfl

theorem rabinY64_mul_u64 : gfMul (pow2k genX 64 ^^^ genX) rabinU64Val = 1#128 := by
  rw [rabinY64_eq, ← mulFixedNeon_eq_gfMul]
  rfl

theorem rabinY64_is_unit : gfMul (pow2k genX 64 ^^^ genX) (gfInv (pow2k genX 64 ^^^ genX)) = 1#128 := by
  let y := pow2k genX 64 ^^^ genX
  have hyu : gfMul rabinU64Val y = 1#128 := by
    rw [gfMul_comm]; exact rabinY64_mul_u64
  calc gfMul y (gfInv y)
    _ = gfMul 1#128 (gfMul y (gfInv y)) := (one_gfMul _).symm
    _ = gfMul (gfMul rabinU64Val y) (gfMul y (gfInv y)) := by rw [hyu]
    _ = gfMul rabinU64Val (gfMul y (gfMul y (gfInv y))) := by rw [gfMul_assoc]
    _ = gfMul rabinU64Val y := by rw [gfMul_self_gfMul_gfInv]
    _ = 1#128 := hyu

end MagnetarFormal.Field
