import MagnetarFormal.Field

/-!
# Layer 1A (Part 2): Irreducibility of `X^128 + X^7 + X^2 + X + 1` & Full Field Axioms for `Gf128`

Proves from first principles (with **zero custom axioms** and **zero external packages**) using
`pow2k_genX_128` and `rabinY64_is_unit` from `MagnetarFormal.Field` that:
1. `P(X) = X^128 + X^7 + X^2 + X + 1` is irreducible over `F_2` (Rabin's irreducibility theorem
   via Euclidean division, Bézout's identity, and Fermat's Little Theorem in `F_2[X]/(Q)`).
2. Every nonzero `a : Gf128` (`a ≠ 0#128`) has an exact multiplicative inverse computed by `gfInv`:
   `gfMul a (gfInv a) = 1#128` and `gfMul (gfInv a) a = 1#128`.
3. `Gf128` is an integral domain / finite field of order `2^128`:
   `gfMul a b = 0#128 ↔ a = 0#128 ∨ b = 0#128`.
-/

namespace MagnetarFormal.FieldIrred

open MagnetarFormal.Field

/-! ## 1. Canonical Polynomial Ring `F_2[X]` over `List Bool` -/

def coeff : List Bool → Nat → Bool
  | [], _ => false
  | b :: _, 0 => b
  | _ :: bs, i + 1 => coeff bs i

@[simp] theorem coeff_nil (i : Nat) : coeff [] i = false := rfl
@[simp] theorem coeff_cons_zero (b : Bool) (bs : List Bool) : coeff (b :: bs) 0 = b := rfl
@[simp] theorem coeff_cons_succ (b : Bool) (bs : List Bool) (i : Nat) :
    coeff (b :: bs) (i + 1) = coeff bs i := rfl

def trim : List Bool → List Bool
  | [] => []
  | b :: bs =>
    match trim bs with
    | [] => if b then [true] else []
    | t :: ts => b :: t :: ts

@[simp] theorem trim_nil : trim [] = [] := rfl
@[simp] theorem trim_singleton_true : trim [true] = [true] := rfl

theorem coeff_trim (p : List Bool) : ∀ i : Nat, coeff (trim p) i = coeff p i := by
  induction p with
  | nil => intro _; rfl
  | cons b bs ih =>
    intro i
    dsimp only [trim]
    split
    next hnil =>
      cases b <;> cases i <;> simp [← ih, hnil]
    next t ts hcons =>
      cases i
      · rfl
      · dsimp only [coeff_cons_succ]
        rw [← hcons, ih]

theorem trim_cons_tail_trimmed {b : Bool} {bs : List Bool}
    (h : trim (b :: bs) = b :: bs) : trim bs = bs := by
  dsimp only [trim] at h
  split at h
  next hnil =>
    cases b
    · cases h
    · injection h with _ hbs; subst hbs; exact hnil
  next t ts hcons =>
    injection h with _ hbs
    exact hcons.trans hbs

theorem trim_idem (p : List Bool) : trim (trim p) = trim p := by
  induction p with
  | nil => rfl
  | cons b bs ih =>
    dsimp only [trim]
    split
    next =>
      cases b <;> rfl
    next t ts hcons =>
      have hts : trim (t :: ts) = t :: ts := by rw [← hcons]; exact ih
      change (match trim (t :: ts) with
        | [] => if b then [true] else []
        | x :: xs => b :: x :: xs) = b :: t :: ts
      rw [hts]

theorem coeff_of_length_le : ∀ (p : List Bool) (i : Nat), p.length ≤ i → coeff p i = false
  | [], _, _ => rfl
  | _ :: _, 0, h => absurd h (by simp)
  | _ :: bs, i + 1, h => coeff_of_length_le bs i (Nat.le_of_succ_le_succ h)

theorem trim_last_true : ∀ (p : List Bool), trim p = p → p ≠ [] → coeff p (p.length - 1) = true
  | [], _, hne => absurd rfl hne
  | b :: bs, htr, _ => by
    have hbs_tr : trim bs = bs := trim_cons_tail_trimmed htr
    cases bs with
    | nil =>
      dsimp only [trim] at htr
      cases b
      · cases htr
      · rfl
    | cons c cs =>
      have hlen : (b :: c :: cs).length - 1 = ((c :: cs).length - 1) + 1 := by simp
      rw [hlen, coeff_cons_succ]
      exact trim_last_true (c :: cs) hbs_tr (by simp)

theorem trimmed_eq_of_coeff_eq :
    ∀ (p q : List Bool), trim p = p → trim q = q → (∀ i, coeff p i = coeff q i) → p = q
  | [], [], _, _, _ => rfl
  | [], c :: cs, _, hq, h => by
    have hlast := trim_last_true (c :: cs) hq (by simp)
    have h0 := h ((c :: cs).length - 1)
    rw [coeff_nil, hlast] at h0
    cases h0
  | b :: bs, [], hp, _, h => by
    have hlast := trim_last_true (b :: bs) hp (by simp)
    have h0 := h ((b :: bs).length - 1)
    rw [coeff_nil, hlast] at h0
    cases h0
  | b :: bs, c :: cs, hp, hq, h => by
    have hbc : b = c := h 0
    have hbs : bs = cs :=
      trimmed_eq_of_coeff_eq bs cs
        (trim_cons_tail_trimmed hp) (trim_cons_tail_trimmed hq)
        (fun i => h (i + 1))
    rw [hbc, hbs]

theorem trim_eq_iff (p q : List Bool) : trim p = trim q ↔ ∀ i, coeff p i = coeff q i := by
  constructor
  · intro h i
    rw [← coeff_trim p i, ← coeff_trim q i, h]
  · intro h
    apply trimmed_eq_of_coeff_eq (trim p) (trim q) (trim_idem p) (trim_idem q)
    intro i
    rw [coeff_trim, coeff_trim, h i]

/-- Bit-size `bsize p = deg(p) + 1` for `p ≠ 0`, and `0` for `p = 0`. -/
def bsize (p : List Bool) : Nat := (trim p).length

@[simp] theorem bsize_nil : bsize [] = 0 := rfl

theorem bsize_trim (p : List Bool) : bsize (trim p) = bsize p := by
  unfold bsize; rw [trim_idem]

theorem bsize_eq_zero_iff (p : List Bool) : bsize p = 0 ↔ trim p = [] :=
  List.length_eq_zero_iff

theorem coeff_eq_false_of_bsize_le (p : List Bool) (i : Nat) (h : bsize p ≤ i) :
    coeff p i = false := by
  rw [← coeff_trim p i]
  exact coeff_of_length_le (trim p) i h

theorem coeff_bsize_pred (p : List Bool) (h : 0 < bsize p) :
    coeff p (bsize p - 1) = true := by
  rw [← coeff_trim p]
  have hne : trim p ≠ [] := by
    intro heq
    rw [bsize, heq] at h
    cases h
  exact trim_last_true (trim p) (trim_idem p) hne

theorem bsize_le_of_coeff_false (p : List Bool) (n : Nat)
    (h : ∀ i, n ≤ i → coeff p i = false) : bsize p ≤ n :=
  Classical.byContradiction fun hlt =>
    have hgt : n < bsize p := Nat.lt_of_not_ge hlt
    have hpos : 0 < bsize p := by omega
    have ht := coeff_bsize_pred p hpos
    have hf := h (bsize p - 1) (by omega)
    by rw [ht] at hf; cases hf

theorem bsize_eq_succ (p : List Bool) (d : Nat)
    (ht : coeff p d = true) (hhi : ∀ i, d < i → coeff p i = false) :
    bsize p = d + 1 := by
  have hle : bsize p ≤ d + 1 := bsize_le_of_coeff_false p (d + 1) (fun i hi => hhi i (by omega))
  have hge : d + 1 ≤ bsize p :=
    Classical.byContradiction fun hlt =>
      have hf := coeff_eq_false_of_bsize_le p d (by omega)
      by rw [ht] at hf; cases hf
  omega

/-! ## 2. Addition, Shift, and Multiplication in `F_2[X]` -/

def pZero : List Bool := []
def pOne  : List Bool := [true]
def pX    : List Bool := [false, true]

@[simp] theorem trim_pOne : trim pOne = pOne := rfl
@[simp] theorem bsize_pOne : bsize pOne = 1 := rfl

def pAddRaw : List Bool → List Bool → List Bool
  | [], q => q
  | p, [] => p
  | a :: as, b :: bs => (a ^^ b) :: pAddRaw as bs

def pAdd (p q : List Bool) : List Bool := trim (pAddRaw p q)

theorem trim_pAdd (p q : List Bool) : trim (pAdd p q) = pAdd p q := trim_idem _

theorem coeff_pAddRaw : ∀ (p q : List Bool) (i : Nat),
    coeff (pAddRaw p q) i = (coeff p i ^^ coeff q i)
  | [], q, i => by simp [pAddRaw]
  | b :: bs, [], i => by cases i <;> simp [pAddRaw]
  | a :: as, b :: bs, 0 => rfl
  | a :: as, b :: bs, i + 1 => coeff_pAddRaw as bs i

@[simp] theorem coeff_pAdd (p q : List Bool) (i : Nat) :
    coeff (pAdd p q) i = (coeff p i ^^ coeff q i) := by
  rw [pAdd, coeff_trim, coeff_pAddRaw]

theorem pAdd_comm (p q : List Bool) : pAdd p q = pAdd q p := by
  apply trimmed_eq_of_coeff_eq _ _ (trim_pAdd _ _) (trim_pAdd _ _)
  intro i; simp [Bool.xor_comm]

theorem pAdd_assoc (p q r : List Bool) : pAdd (pAdd p q) r = pAdd p (pAdd q r) := by
  apply trimmed_eq_of_coeff_eq _ _ (trim_pAdd _ _) (trim_pAdd _ _)
  intro i
  simp only [coeff_pAdd]
  cases coeff p i <;> cases coeff q i <;> cases coeff r i <;> rfl

theorem pAdd_self (p : List Bool) : pAdd p p = [] := by
  apply trimmed_eq_of_coeff_eq _ _ (trim_pAdd _ _) rfl
  intro i; simp

theorem pAdd_zero (p : List Bool) : pAdd p [] = trim p := by
  apply trimmed_eq_of_coeff_eq _ _ (trim_pAdd _ _) (trim_idem _)
  intro i; simp [coeff_trim]

theorem zero_pAdd (p : List Bool) : pAdd [] p = trim p := by
  rw [pAdd_comm, pAdd_zero]

theorem pAdd_trim_left (p q : List Bool) : pAdd (trim p) q = pAdd p q := by
  apply trimmed_eq_of_coeff_eq _ _ (trim_pAdd _ _) (trim_pAdd _ _)
  intro i; simp [coeff_trim]

theorem pAdd_trim_right (p q : List Bool) : pAdd p (trim q) = pAdd p q := by
  rw [pAdd_comm, pAdd_trim_left, pAdd_comm]

theorem bsize_pAdd_le (p q : List Bool) : bsize (pAdd p q) ≤ max (bsize p) (bsize q) := by
  apply bsize_le_of_coeff_false
  intro i hi
  have hp : coeff p i = false := coeff_eq_false_of_bsize_le p i (by omega)
  have hq : coeff q i = false := coeff_eq_false_of_bsize_le q i (by omega)
  simp [hp, hq]

theorem bsize_pAdd_of_lt (p q : List Bool) (h : bsize p < bsize q) :
    bsize (pAdd p q) = bsize q := by
  have hq_pos : 0 < bsize q := by omega
  have heq : bsize q = (bsize q - 1) + 1 := by omega
  rw [heq]
  apply bsize_eq_succ (pAdd p q) (bsize q - 1)
  · have hp : coeff p (bsize q - 1) = false := coeff_eq_false_of_bsize_le p _ (by omega)
    have hq : coeff q (bsize q - 1) = true := coeff_bsize_pred q hq_pos
    simp [hp, hq]
  · intro i hi
    have hp : coeff p i = false := coeff_eq_false_of_bsize_le p i (by omega)
    have hq : coeff q i = false := coeff_eq_false_of_bsize_le q i (by omega)
    simp [hp, hq]

theorem bsize_pAdd_lt_of_eq (p q : List Bool) (hp : 0 < bsize p) (heq : bsize p = bsize q) :
    bsize (pAdd p q) < bsize p := by
  have hle : bsize (pAdd p q) ≤ bsize p - 1 := by
    apply bsize_le_of_coeff_false
    intro i hi
    by_cases hid : i = bsize p - 1
    · subst hid
      have ht1 := coeff_bsize_pred p hp
      have ht2 := coeff_bsize_pred q (by omega)
      rw [← heq] at ht2
      simp [ht1, ht2]
    · have hf1 := coeff_eq_false_of_bsize_le p i (by omega)
      have hf2 := coeff_eq_false_of_bsize_le q i (by omega)
      simp [hf1, hf2]
  omega

def pShift (s : Nat) (p : List Bool) : List Bool :=
  trim (List.replicate s false ++ p)

theorem trim_pShift (s : Nat) (p : List Bool) : trim (pShift s p) = pShift s p := trim_idem _

theorem coeff_replicate_false_append : ∀ (s : Nat) (p : List Bool) (i : Nat),
    coeff (List.replicate s false ++ p) i = if i < s then false else coeff p (i - s)
  | 0, _, _ => by simp
  | _ + 1, _, 0 => by simp [List.replicate_succ]
  | s + 1, p, i + 1 => by
    simp only [List.replicate_succ, List.cons_append, coeff_cons_succ]
    rw [coeff_replicate_false_append s p i]
    by_cases h : i < s
    · have h1 : i + 1 < s + 1 := by omega
      simp [h, h1]
    · have h1 : ¬ (i + 1 < s + 1) := by omega
      have hsub : i + 1 - (s + 1) = i - s := by omega
      simp [h, h1, hsub]

@[simp] theorem coeff_pShift (s : Nat) (p : List Bool) (i : Nat) :
    coeff (pShift s p) i = if i < s then false else coeff p (i - s) := by
  rw [pShift, coeff_trim, coeff_replicate_false_append]

theorem pShift_zero (p : List Bool) : pShift 0 p = trim p := by
  apply trimmed_eq_of_coeff_eq _ _ (trim_pShift _ _) (trim_idem _)
  intro i; simp [coeff_trim]

theorem pShift_trim (s : Nat) (p : List Bool) : pShift s (trim p) = pShift s p := by
  apply trimmed_eq_of_coeff_eq _ _ (trim_pShift _ _) (trim_pShift _ _)
  intro i; simp [coeff_trim]

theorem pShift_nil (s : Nat) : pShift s [] = [] := by
  apply trimmed_eq_of_coeff_eq _ _ (trim_pShift _ _) rfl
  intro i; simp

theorem pShift_add (s t : Nat) (p : List Bool) :
    pShift (s + t) p = pShift s (pShift t p) := by
  apply trimmed_eq_of_coeff_eq _ _ (trim_pShift _ _) (trim_pShift _ _)
  intro i
  simp only [coeff_pShift]
  by_cases hs : i < s
  · have hst : i < s + t := by omega
    simp [hs, hst]
  · by_cases hst : i < s + t
    · have ht : i - s < t := by omega
      simp [hs, hst, ht]
    · have ht : ¬ (i - s < t) := by omega
      have hsub : i - s - t = i - (s + t) := by omega
      simp [hs, hst, ht, hsub]

theorem pShift_pAdd (s : Nat) (p q : List Bool) :
    pShift s (pAdd p q) = pAdd (pShift s p) (pShift s q) := by
  apply trimmed_eq_of_coeff_eq _ _ (trim_pShift _ _) (trim_pAdd _ _)
  intro i
  by_cases hs : i < s <;> simp [hs]

theorem bsize_pShift (s : Nat) (p : List Bool) (hp : 0 < bsize p) :
    bsize (pShift s p) = s + bsize p := by
  have hEq : s + bsize p = (s + (bsize p - 1)) + 1 := by omega
  rw [hEq]
  apply bsize_eq_succ (pShift s p) (s + (bsize p - 1))
  · have hlt : ¬ (s + (bsize p - 1) < s) := by omega
    have hsub : s + (bsize p - 1) - s = bsize p - 1 := by omega
    simp [hlt, hsub, coeff_bsize_pred p hp]
  · intro i hi
    have hlt : ¬ (i < s) := by omega
    have hge : bsize p ≤ i - s := by omega
    simp [hlt, coeff_eq_false_of_bsize_le p (i - s) hge]

def pMulRaw : List Bool → List Bool → List Bool
  | [], _ => []
  | b :: bs, q => pAddRaw (if b then q else []) (false :: pMulRaw bs q)

def pMul (p q : List Bool) : List Bool := trim (pMulRaw p q)

theorem trim_pMul (p q : List Bool) : trim (pMul p q) = pMul p q := trim_idem _

theorem pMul_nil_left (q : List Bool) : pMul [] q = [] := rfl

theorem pMul_cons (b : Bool) (bs q : List Bool) :
    pMul (b :: bs) q = pAdd (if b then q else []) (pShift 1 (pMul bs q)) := by
  apply trimmed_eq_of_coeff_eq _ _ (trim_pMul _ _) (trim_pAdd _ _)
  intro i
  rw [pMul, coeff_trim, pMulRaw, coeff_pAddRaw, coeff_pAdd, coeff_pShift]
  cases i with
  | zero => simp
  | succ j =>
    simp only [Nat.not_lt.mpr (Nat.le_add_left 1 j), ite_false, Nat.add_sub_cancel,
      coeff_cons_succ, pMul, coeff_trim]

theorem pMul_nil_right (p : List Bool) : pMul p [] = [] := by
  induction p with
  | nil => rfl
  | cons b bs ih =>
    rw [pMul_cons, ih, pShift_nil]
    cases b <;> simp [pAdd_zero]

theorem pMul_pAdd_right (p q r : List Bool) :
    pMul p (pAdd q r) = pAdd (pMul p q) (pMul p r) := by
  induction p with
  | nil => simp [pMul_nil_left, pAdd_zero]
  | cons b bs ih =>
    rw [pMul_cons, pMul_cons, pMul_cons, ih, pShift_pAdd]
    apply trimmed_eq_of_coeff_eq _ _ (trim_pAdd _ _) (trim_pAdd _ _)
    intro i
    cases b
    · simp only [Bool.false_eq_true, ite_false, coeff_pAdd, coeff_nil, Bool.false_xor]
    · simp only [ite_true, coeff_pAdd]
      cases coeff q i <;> cases coeff r i <;>
        cases coeff (pShift 1 (pMul bs q)) i <;>
        cases coeff (pShift 1 (pMul bs r)) i <;> rfl

theorem pMul_shift1_right (p q : List Bool) :
    pMul p (pShift 1 q) = pShift 1 (pMul p q) := by
  induction p with
  | nil => simp [pMul_nil_left, pShift_nil]
  | cons b bs ih =>
    rw [pMul_cons, pMul_cons, ih, pShift_pAdd]
    cases b
    · simp only [Bool.false_eq_true, ite_false, pShift_nil, zero_pAdd, trim_pShift]
    · rfl

theorem pMul_trim_right (p q : List Bool) : pMul p (trim q) = pMul p q := by
  induction p with
  | nil => rfl
  | cons b bs ih =>
    rw [pMul_cons, pMul_cons, ih]
    cases b
    · rfl
    · simp [pAdd_trim_left]

theorem pMul_trim_left (p q : List Bool) : pMul (trim p) q = pMul p q := by
  induction p with
  | nil => rfl
  | cons b bs ih =>
    dsimp only [trim]
    split
    next hnil =>
      have hbs0 : pMul bs q = [] := by rw [← ih, hnil, pMul_nil_left]
      cases b
      · change pMul [] q = pMul (false :: bs) q
        rw [pMul_nil_left, pMul_cons, hbs0, pShift_nil]
        simp [pAdd_zero]
      · change pMul [true] q = pMul (true :: bs) q
        rw [pMul_cons, pMul_cons, pMul_nil_left, hbs0, pShift_nil]
    next t ts hcons =>
      change pMul (b :: (t :: ts)) q = pMul (b :: bs) q
      rw [pMul_cons b (t :: ts) q, pMul_cons b bs q, ← hcons, ih]

theorem pMul_one_left (q : List Bool) : pMul pOne q = trim q := by
  rw [pOne, pMul_cons, pMul_nil_left, pShift_nil, pAdd_zero]
  simp

theorem pMul_one_right (p : List Bool) : pMul p pOne = trim p := by
  induction p with
  | nil => rfl
  | cons b bs ih =>
    rw [pMul_cons, ih]
    apply trimmed_eq_of_coeff_eq _ _ (trim_pAdd _ _) (trim_idem _)
    intro i
    cases i with
    | zero => cases b <;> simp [pOne, coeff_trim]
    | succ j =>
      cases b <;> simp [pOne, coeff_trim]

theorem pMul_comm (p q : List Bool) : pMul p q = pMul q p := by
  induction p with
  | nil => rw [pMul_nil_left, pMul_nil_right]
  | cons b bs ih =>
    have hq_cons : pMul q (b :: bs) = pAdd (if b then q else []) (pShift 1 (pMul q bs)) := by
      have hdecomp : trim (b :: bs) = pAdd (if b then pOne else []) (pShift 1 bs) := by
        apply trimmed_eq_of_coeff_eq _ _ (trim_idem _) (trim_pAdd _ _)
        intro i
        cases i <;> cases b <;> simp [pOne, coeff_trim]
      rw [← pMul_trim_right q (b :: bs), hdecomp, pMul_pAdd_right, pMul_shift1_right]
      cases b
      · simp [pMul_nil_right]
      · simp [pMul_one_right, pAdd_trim_left]
    rw [pMul_cons, ih, hq_cons]

theorem pMul_pAdd_left (p q r : List Bool) :
    pMul (pAdd p q) r = pAdd (pMul p r) (pMul q r) := by
  rw [pMul_comm, pMul_pAdd_right, pMul_comm r p, pMul_comm r q]

theorem pMul_shift_left (s : Nat) (p q : List Bool) :
    pMul (pShift s p) q = pShift s (pMul p q) := by
  induction s with
  | zero => rw [pShift_zero, pShift_zero, pMul_trim_left, trim_pMul]
  | succ s ih =>
    have h1 : s + 1 = 1 + s := Nat.add_comm s 1
    rw [h1, pShift_add, pShift_add, pMul_comm, pMul_shift1_right, pMul_comm q, ih]

theorem pMul_assoc (p q r : List Bool) : pMul (pMul p q) r = pMul p (pMul q r) := by
  induction p with
  | nil => simp [pMul_nil_left]
  | cons b bs ih =>
    rw [pMul_cons, pMul_pAdd_left, pMul_shift_left, ih, pMul_cons]
    cases b <;> simp [pMul_nil_left]

private theorem bsize_pMul_trimmed :
    ∀ (p : List Bool), trim p = p → 0 < p.length →
      ∀ (q : List Bool), 0 < bsize q → bsize (pMul p q) = p.length + bsize q - 1
  | [], _, hpos, _, _ => absurd hpos (by simp)
  | [b], htr, _, q, _ => by
    dsimp only [trim] at htr
    cases b
    · cases htr
    · change bsize (pMul pOne q) = 1 + bsize q - 1
      rw [pMul_one_left, bsize_trim]
      omega
  | b :: c :: cs, htr, _, q, hq => by
    have htail_tr : trim (c :: cs) = c :: cs := trim_cons_tail_trimmed htr
    have hcs_pos : 0 < (c :: cs).length := by simp
    have ih := bsize_pMul_trimmed (c :: cs) htail_tr hcs_pos q hq
    rw [pMul_cons]
    have hpos_mul : 0 < bsize (pMul (c :: cs) q) := by omega
    have hsh : bsize (pShift 1 (pMul (c :: cs) q)) = 1 + ((c :: cs).length + bsize q - 1) := by
      rw [bsize_pShift 1 _ hpos_mul, ih]
    have hlt : bsize (if b then q else []) < bsize (pShift 1 (pMul (c :: cs) q)) := by
      cases b
      · simp only [Bool.false_eq_true, ite_false, bsize_nil]; omega
      · simp only [ite_true]; omega
    rw [bsize_pAdd_of_lt _ _ hlt, hsh]
    simp only [List.length_cons]
    omega

theorem bsize_pMul (p q : List Bool) (hp : 0 < bsize p) (hq : 0 < bsize q) :
    bsize (pMul p q) = bsize p + bsize q - 1 := by
  rw [← pMul_trim_left p q]
  exact bsize_pMul_trimmed (trim p) (trim_idem p) hp q hq

theorem pMul_eq_nil_iff (p q : List Bool) :
    pMul p q = [] ↔ trim p = [] ∨ trim q = [] := by
  constructor
  · intro h
    by_cases hp : trim p = []
    · exact Or.inl hp
    · by_cases hq : trim q = []
      · exact Or.inr hq
      · have hp_pos : 0 < bsize p :=
          Nat.pos_of_ne_zero (fun hz => hp ((bsize_eq_zero_iff p).mp hz))
        have hq_pos : 0 < bsize q :=
          Nat.pos_of_ne_zero (fun hz => hq ((bsize_eq_zero_iff q).mp hz))
        have hb := bsize_pMul p q hp_pos hq_pos
        rw [h, bsize_nil] at hb
        omega
  · intro h
    cases h with
    | inl hp => rw [← pMul_trim_left, hp, pMul_nil_left]
    | inr hq => rw [← pMul_trim_right, hq, pMul_nil_right]

/-! ## 3. Euclidean Division & Bézout's Identity in `F_2[X]` -/

def pDivModAux : Nat → List Bool → List Bool → List Bool × List Bool
  | 0, f, _ => ([], trim f)
  | fuel + 1, f, d =>
    if bsize d = 0 ∨ bsize f < bsize d then
      ([], trim f)
    else
      let s := bsize f - bsize d
      let stepQ := pShift s pOne
      let f' := pAdd f (pShift s d)
      let qr := pDivModAux fuel f' d
      (pAdd stepQ qr.1, qr.2)

def pDivMod (f d : List Bool) : List Bool × List Bool :=
  pDivModAux (bsize f + 1) f d

def pDiv (f d : List Bool) : List Bool := (pDivMod f d).1
def pRem (f d : List Bool) : List Bool := (pDivMod f d).2

@[simp] theorem pRem_nil (d : List Bool) : pRem [] d = [] := by
  unfold pRem pDivMod
  dsimp only [bsize_nil, pDivModAux]
  split
  · rfl
  next h =>
    exfalso
    omega

private theorem pDivModAux_spec :
    ∀ (fuel : Nat) (f d : List Bool),
      0 < bsize d → bsize f < fuel →
      let qr := pDivModAux fuel f d
      trim qr.1 = qr.1 ∧ trim qr.2 = qr.2 ∧
      pAdd (pMul qr.1 d) qr.2 = trim f ∧ bsize qr.2 < bsize d
  | 0, _, _, _, hlt => absurd hlt (Nat.not_lt_zero _)
  | fuel + 1, f, d, hd, hfuel => by
    dsimp only [pDivModAux]
    by_cases hcond : bsize d = 0 ∨ bsize f < bsize d
    · rw [if_pos hcond]
      have hlt : bsize f < bsize d := by
        cases hcond with
        | inl hz => omega
        | inr h => exact h
      refine ⟨rfl, trim_idem f, ?_, ?_⟩
      · rw [pMul_nil_left, zero_pAdd, trim_idem]
      · rw [bsize_trim]; exact hlt
    · rw [if_neg hcond]
      have hge : bsize d ≤ bsize f := by omega
      let s := bsize f - bsize d
      let stepQ := pShift s pOne
      let f' := pAdd f (pShift s d)
      have hf_pos : 0 < bsize f := by omega
      have hsh_sz : bsize (pShift s d) = bsize f := by
        rw [bsize_pShift s d hd]; omega
      have hf'_lt : bsize f' < bsize f :=
        bsize_pAdd_lt_of_eq f (pShift s d) hf_pos hsh_sz.symm
      have ih := pDivModAux_spec fuel f' d hd (by omega)
      rcases ih with ⟨_, hr_tr, hqr_eq, hr_lt⟩
      refine ⟨trim_pAdd _ _, hr_tr, ?_, hr_lt⟩
      have hstep_mul : pMul stepQ d = pShift s d := by
        dsimp only [stepQ]
        rw [pMul_shift_left, pMul_one_left, pShift_trim]
      calc pAdd (pMul (pAdd stepQ (pDivModAux fuel f' d).1) d) (pDivModAux fuel f' d).2
        _ = pAdd (pShift s d) (pAdd (pMul (pDivModAux fuel f' d).1 d) (pDivModAux fuel f' d).2) := by
          rw [pMul_pAdd_left, hstep_mul, pAdd_assoc]
        _ = pAdd (pShift s d) (trim f') := by rw [hqr_eq]
        _ = pAdd (pShift s d) (pAdd (pShift s d) f) := by
          rw [pAdd_trim_right]; dsimp only [f']; rw [pAdd_comm f]
        _ = pAdd (pAdd (pShift s d) (pShift s d)) f := (pAdd_assoc _ _ _).symm
        _ = trim f := by rw [pAdd_self, zero_pAdd]

theorem pDivMod_spec (f d : List Bool) (hd : 0 < bsize d) :
    trim (pDiv f d) = pDiv f d ∧
    trim (pRem f d) = pRem f d ∧
    pAdd (pMul (pDiv f d) d) (pRem f d) = trim f ∧
    bsize (pRem f d) < bsize d :=
  pDivModAux_spec (bsize f + 1) f d hd (Nat.lt_succ_self _)

theorem pRem_unique (q1 r1 q2 r2 d : List Bool)
    (hr1_tr : trim r1 = r1) (hr2_tr : trim r2 = r2)
    (hr1 : bsize r1 < bsize d) (hr2 : bsize r2 < bsize d)
    (heq : pAdd (pMul q1 d) r1 = pAdd (pMul q2 d) r2) : r1 = r2 := by
  have hdiff : pMul (pAdd q1 q2) d = pAdd r1 r2 := by
    rw [pMul_pAdd_left]
    apply trimmed_eq_of_coeff_eq _ _ (trim_pAdd _ _) (trim_pAdd _ _)
    intro i
    have hci : coeff (pAdd (pMul q1 d) r1) i = coeff (pAdd (pMul q2 d) r2) i :=
      congrArg (fun p => coeff p i) heq
    simp only [coeff_pAdd] at hci ⊢
    revert hci
    cases coeff (pMul q1 d) i <;> cases coeff r1 i <;>
      cases coeff (pMul q2 d) i <;> cases coeff r2 i <;> decide
  by_cases hq : pAdd q1 q2 = []
  · rw [hq, pMul_nil_left] at hdiff
    have h0 : pAdd r1 r2 = [] := hdiff.symm
    apply trimmed_eq_of_coeff_eq _ _ hr1_tr hr2_tr
    intro i
    have hci : coeff (pAdd r1 r2) i = false := by rw [h0]; rfl
    simp only [coeff_pAdd] at hci
    revert hci
    cases coeff r1 i <;> cases coeff r2 i <;> decide
  · have hq_pos : 0 < bsize (pAdd q1 q2) :=
      Nat.pos_of_ne_zero (fun hz => hq (by rw [← trim_pAdd]; exact (bsize_eq_zero_iff _).mp hz))
    have hd_pos : 0 < bsize d := by omega
    have hmul_sz : bsize (pMul (pAdd q1 q2) d) ≥ bsize d := by
      rw [bsize_pMul _ _ hq_pos hd_pos]; omega
    have hr_sz : bsize (pAdd r1 r2) < bsize d :=
      Nat.lt_of_le_of_lt (bsize_pAdd_le r1 r2) (by omega)
    rw [hdiff] at hmul_sz
    omega

theorem pRem_of_lt (r d : List Bool) (h : bsize r < bsize d) :
    pRem r d = trim r := by
  have hd : 0 < bsize d := by omega
  rcases pDivMod_spec r d hd with ⟨_, hr_tr, heq, hr_lt⟩
  apply pRem_unique (pDiv r d) (pRem r d) [] (trim r) d hr_tr (trim_idem r) hr_lt (by rw [bsize_trim]; exact h)
  rw [heq, pMul_nil_left, zero_pAdd, trim_idem]

theorem pRem_trim (f d : List Bool) : pRem (trim f) d = pRem f d := by
  by_cases hd : bsize d = 0
  · unfold pRem pDivMod
    rw [bsize_trim]
    cases bsize f + 1 with
    | zero => simp [pDivModAux, trim_idem]
    | succ k => simp [pDivModAux, hd, trim_idem]
  · have hd_pos : 0 < bsize d := Nat.pos_of_ne_zero hd
    rcases pDivMod_spec (trim f) d hd_pos with ⟨_, hr1_tr, heq1, hr1_lt⟩
    rcases pDivMod_spec f d hd_pos with ⟨_, hr2_tr, heq2, hr2_lt⟩
    rw [trim_idem] at heq1
    exact pRem_unique _ _ _ _ d hr1_tr hr2_tr hr1_lt hr2_lt (heq1.trans heq2.symm)

theorem pRem_pAdd (f g d : List Bool) (hd : 0 < bsize d) :
    pRem (pAdd f g) d = pAdd (pRem f d) (pRem g d) := by
  rcases pDivMod_spec f d hd with ⟨_, _, hfg1, hr1_lt⟩
  rcases pDivMod_spec g d hd with ⟨_, _, hfg2, hr2_lt⟩
  rcases pDivMod_spec (pAdd f g) d hd with ⟨_, hr_tr, hfg, hr_lt⟩
  apply pRem_unique (pDiv (pAdd f g) d) (pRem (pAdd f g) d)
    (pAdd (pDiv f d) (pDiv g d)) (pAdd (pRem f d) (pRem g d)) d
    hr_tr (trim_pAdd _ _) hr_lt (Nat.lt_of_le_of_lt (bsize_pAdd_le _ _) (by omega))
  rw [hfg, trim_pAdd, pMul_pAdd_left]
  have hfg_sum : pAdd f g = pAdd (trim f) (trim g) := by
    rw [pAdd_trim_left, pAdd_trim_right]
  rw [hfg_sum, ← hfg1, ← hfg2]
  apply trimmed_eq_of_coeff_eq _ _ (trim_pAdd _ _) (trim_pAdd _ _)
  intro i; simp only [coeff_pAdd]
  cases coeff (pMul (pDiv f d) d) i <;> cases coeff (pRem f d) i <;>
    cases coeff (pMul (pDiv g d) d) i <;> cases coeff (pRem g d) i <;> rfl

theorem pRem_pMul_right_mod (f g d : List Bool) (hd : 0 < bsize d) :
    pRem (pMul f (pRem g d)) d = pRem (pMul f g) d := by
  rcases pDivMod_spec g d hd with ⟨_, _, hg_eq, _⟩
  rcases pDivMod_spec (pMul f (pRem g d)) d hd with ⟨_, hr1_tr, heq1, hr1_lt⟩
  rcases pDivMod_spec (pMul f g) d hd with ⟨_, hr2_tr, heq2, hr2_lt⟩
  apply pRem_unique (pAdd (pMul f (pDiv g d)) (pDiv (pMul f (pRem g d)) d))
    (pRem (pMul f (pRem g d)) d) (pDiv (pMul f g) d) (pRem (pMul f g) d) d
    hr1_tr hr2_tr hr1_lt hr2_lt
  rw [heq2, pMul_pAdd_left, pAdd_assoc, heq1, trim_pMul, pMul_assoc f (pDiv g d) d,
      ← pMul_pAdd_right, hg_eq, pMul_trim_right, trim_pMul]

theorem pRem_pMul_left_mod (f g d : List Bool) (hd : 0 < bsize d) :
    pRem (pMul (pRem f d) g) d = pRem (pMul f g) d := by
  rw [pMul_comm, pRem_pMul_right_mod g f d hd, pMul_comm]

theorem pRem_pMul_self (k d : List Bool) (hd : 0 < bsize d) :
    pRem (pMul k d) d = [] := by
  rcases pDivMod_spec (pMul k d) d hd with ⟨_, hr_tr, heq, hr_lt⟩
  apply pRem_unique (pDiv (pMul k d) d) (pRem (pMul k d) d) k [] d
    hr_tr rfl hr_lt hd
  rw [heq, pAdd_zero]

def pDvd (g f : List Bool) : Prop :=
  ∃ k, trim f = pMul k g

theorem pDvd_refl (g : List Bool) : pDvd g g :=
  ⟨pOne, (pMul_one_left g).symm⟩

theorem pDvd_zero (g : List Bool) : pDvd g [] :=
  ⟨[], (pMul_nil_left g).symm⟩

theorem pDvd_trans {a b c : List Bool} (h1 : pDvd a b) (h2 : pDvd b c) : pDvd a c := by
  rcases h1 with ⟨k1, hk1⟩
  rcases h2 with ⟨k2, hk2⟩
  refine ⟨pMul k2 k1, ?_⟩
  rw [hk2, ← pMul_trim_right k2 b, hk1, pMul_assoc]

theorem pDvd_pAdd {g a b : List Bool} (ha : pDvd g a) (hb : pDvd g b) : pDvd g (pAdd a b) := by
  rcases ha with ⟨ka, hka⟩
  rcases hb with ⟨kb, hkb⟩
  refine ⟨pAdd ka kb, ?_⟩
  rw [trim_pAdd, ← pAdd_trim_left, ← pAdd_trim_right, hka, hkb, pMul_pAdd_left]

theorem pDvd_pMul_left (g a k : List Bool) (ha : pDvd g a) : pDvd g (pMul k a) := by
  rcases ha with ⟨q, hq⟩
  refine ⟨pMul k q, ?_⟩
  rw [trim_pMul, ← pMul_trim_right k a, hq, pMul_assoc]

theorem pRem_eq_nil_of_pDvd {d f : List Bool} (hd : 0 < bsize d) (h : pDvd d f) :
    pRem f d = [] := by
  rcases h with ⟨k, hk⟩
  rw [← pRem_trim, hk, pRem_pMul_self k d hd]

/-- Extended Euclidean / Bézout's identity on `F_2[X]`. -/
private theorem bezout_aux :
    ∀ (n : Nat) (a b : List Bool), bsize b ≤ n →
      ∃ g u v, trim g = g ∧ pDvd g a ∧ pDvd g b ∧
        (trim a ≠ [] ∨ trim b ≠ [] → 0 < bsize g) ∧
        g = pAdd (pMul u a) (pMul v b)
  | 0, a, b, hb => by
    have hb0 : trim b = [] := (bsize_eq_zero_iff b).mp (by omega)
    refine ⟨trim a, pOne, [], trim_idem a, ?_, ?_, ?_, ?_⟩
    · exact ⟨pOne, by rw [pMul_one_left, trim_idem]⟩
    · exact ⟨[], by rw [hb0, pMul_nil_left]⟩
    · intro hne
      cases hne with
      | inl ha =>
        rw [bsize_trim]
        exact Nat.pos_of_ne_zero (fun hz => ha ((bsize_eq_zero_iff a).mp hz))
      | inr hbn => exact absurd hb0 hbn
    · rw [pMul_one_left, pMul_nil_left, pAdd_zero, trim_idem]
  | n + 1, a, b, hb => by
    by_cases hb0 : bsize b = 0
    · exact bezout_aux 0 a b (by omega)
    · have hb_pos : 0 < bsize b := Nat.pos_of_ne_zero hb0
      rcases pDivMod_spec a b hb_pos with ⟨_, hr_tr, ha_eq, hr_lt⟩
      rcases bezout_aux n b (pRem a b) (by omega) with ⟨g, u1, v1, hg_tr, hdvd_b, hdvd_r, hg_pos, hbez⟩
      have hr_expr : pRem a b = pAdd a (pMul (pDiv a b) b) := by
        calc pRem a b
          _ = trim (pRem a b) := hr_tr.symm
          _ = pAdd (pMul (pDiv a b) b) (pAdd (pMul (pDiv a b) b) (pRem a b)) := by
            rw [← pAdd_assoc, pAdd_self, zero_pAdd]
          _ = pAdd a (pMul (pDiv a b) b) := by
            rw [ha_eq, pAdd_trim_right, pAdd_comm]
      have hdvd_a : pDvd g a := by
        have h1 : pDvd g (pAdd (pMul (pDiv a b) b) (pRem a b)) :=
          pDvd_pAdd (pDvd_pMul_left g b (pDiv a b) hdvd_b) hdvd_r
        rcases h1 with ⟨k, hk⟩
        rw [ha_eq, trim_idem] at hk
        exact ⟨k, hk⟩
      refine ⟨g, v1, pAdd u1 (pMul v1 (pDiv a b)), hg_tr, hdvd_a, hdvd_b, ?_, ?_⟩
      · intro _
        apply hg_pos
        exact Or.inl (fun hbn => hb0 ((bsize_eq_zero_iff b).mpr hbn))
      · rw [hbez, hr_expr, pMul_pAdd_right, pMul_pAdd_left, pMul_assoc]
        apply trimmed_eq_of_coeff_eq _ _ (trim_pAdd _ _) (trim_pAdd _ _)
        intro i; simp only [coeff_pAdd]
        cases coeff (pMul u1 b) i <;> cases coeff (pMul v1 a) i <;>
          cases coeff (pMul v1 (pMul (pDiv a b) b)) i <;> rfl

theorem bezout_exists (a b : List Bool) :
    ∃ g u v, trim g = g ∧ pDvd g a ∧ pDvd g b ∧
      (trim a ≠ [] ∨ trim b ≠ [] → 0 < bsize g) ∧
      g = pAdd (pMul u a) (pMul v b) :=
  bezout_aux (bsize b) a b (Nat.le_refl _)

/-! ## 4. Irreducible Polynomials & Finite Quotient Field `F_Q = F_2[X]/(Q)` -/

def IsIrred (q : List Bool) : Prop :=
  trim q = q ∧ 2 ≤ bsize q ∧
  ∀ g, trim g = g → pDvd g q → bsize g = 1 ∨ g = q

theorem bsize_eq_one_eq_pOne (g : List Bool) (htr : trim g = g) (h1 : bsize g = 1) :
    g = pOne := by
  have hlen : g.length = 1 := by rw [← htr]; exact h1
  cases g with
  | nil => cases hlen
  | cons b bs =>
    cases bs with
    | nil =>
      have ht := trim_last_true [b] htr (by simp)
      simpa [pOne] using ht
    | cons _ _ => simp at hlen

/-- Every polynomial `f` with `2 ≤ bsize f` has an irreducible factor `q` with `pDvd q f`. -/
private theorem exists_irred_factor_aux :
    ∀ (n : Nat) (f : List Bool), 2 ≤ bsize f → bsize f ≤ n →
      ∃ q, IsIrred q ∧ pDvd q f
  | 0, _, h2, hle => absurd (Nat.le_trans h2 hle) (by omega)
  | n + 1, f, h2, hle => by
    by_cases hirr : IsIrred (trim f)
    · exact ⟨trim f, hirr, ⟨pOne, by rw [pMul_one_left, trim_idem]⟩⟩
    · have hnot : ∃ g, trim g = g ∧ pDvd g (trim f) ∧ bsize g ≠ 1 ∧ g ≠ trim f :=
        Classical.byContradiction fun hall =>
          hirr ⟨trim_idem f, by rw [bsize_trim]; exact h2, fun g hgtr hdvd =>
            Classical.byContradiction fun hbad =>
              hall ⟨g, hgtr, hdvd, fun h1 => hbad (Or.inl h1), fun hq => hbad (Or.inr hq)⟩⟩
      rcases hnot with ⟨g, hgtr, ⟨k, hk⟩, hg_ne1, hg_nef⟩
      rw [trim_idem] at hk
      have hf_ne : trim f ≠ [] := by
        intro hnil; rw [bsize, hnil] at h2; simp at h2
      have hmul_ne : pMul k g ≠ [] := by rw [← hk]; exact hf_ne
      have hk_ne : trim k ≠ [] := fun h0 => hmul_ne ((pMul_eq_nil_iff k g).mpr (Or.inl h0))
      have hg_ne : trim g ≠ [] := fun h0 => hmul_ne ((pMul_eq_nil_iff k g).mpr (Or.inr h0))
      have hk_pos : 0 < bsize k := Nat.pos_of_ne_zero (fun hz => hk_ne ((bsize_eq_zero_iff k).mp hz))
      have hg_pos : 0 < bsize g := Nat.pos_of_ne_zero (fun hz => hg_ne ((bsize_eq_zero_iff g).mp hz))
      have hsz_eq : bsize f = bsize k + bsize g - 1 := by
        rw [← bsize_trim f, hk, bsize_pMul k g hk_pos hg_pos]
      have hk_ne1 : bsize k ≠ 1 := by
        intro hk1
        have hk_one : trim k = pOne := bsize_eq_one_eq_pOne (trim k) (trim_idem k) (by rw [bsize_trim]; exact hk1)
        rw [← pMul_trim_left k g, hk_one, pMul_one_left, hgtr] at hk
        exact hg_nef hk.symm
      have hg2 : 2 ≤ bsize g := by omega
      have hglt : bsize g < bsize f := by omega
      rcases exists_irred_factor_aux n g hg2 (by omega) with ⟨q, hq_irr, hq_g⟩
      refine ⟨q, hq_irr, pDvd_trans hq_g ⟨k, hk⟩⟩

theorem exists_irred_factor (f : List Bool) (h2 : 2 ≤ bsize f) :
    ∃ q, IsIrred q ∧ pDvd q f :=
  exists_irred_factor_aux (bsize f) f h2 (Nat.le_refl _)

/-- In `F_Q = F_2[X]/(Q)` for irreducible `Q`, every `0 < bsize a < bsize Q` has a modular inverse! -/
theorem irred_exists_inv (q a : List Bool) (hq : IsIrred q)
    (ha_pos : 0 < bsize a) (ha_lt : bsize a < bsize q) :
    ∃ u, trim u = u ∧ bsize u < bsize q ∧ pRem (pMul u a) q = pOne := by
  rcases hq with ⟨_, hq_ge2, hq_irr⟩
  have hq_pos : 0 < bsize q := by omega
  rcases bezout_exists a q with ⟨g, u0, v0, hg_tr, hdvd_a, hdvd_q, hg_pos_fn, hbez⟩
  have ha_ne : trim a ≠ [] := fun hz => absurd ((bsize_eq_zero_iff a).mpr hz) (by omega)
  have hg_pos : 0 < bsize g := hg_pos_fn (Or.inl ha_ne)
  have hg_le_a : bsize g ≤ bsize a := by
    rcases hdvd_a with ⟨ka, hka⟩
    have hka_ne : trim ka ≠ [] := fun hz => ha_ne (by rw [hka]; exact (pMul_eq_nil_iff ka g).mpr (Or.inl hz))
    have hka_pos : 0 < bsize ka := Nat.pos_of_ne_zero (fun hz => hka_ne ((bsize_eq_zero_iff ka).mp hz))
    have hsz : bsize a = bsize ka + bsize g - 1 := by
      rw [← bsize_trim a, hka, bsize_pMul ka g hka_pos hg_pos]
    omega
  have hg_ne_q : g ≠ q := by
    intro heq; subst heq; omega
  have hg1 : bsize g = 1 := by
    cases hq_irr g hg_tr hdvd_q with
    | inl h1 => exact h1
    | inr heq => exact absurd heq hg_ne_q
  have hg_one : g = pOne := bsize_eq_one_eq_pOne g hg_tr hg1
  let u := pRem u0 q
  rcases pDivMod_spec u0 q hq_pos with ⟨_, hu_tr, _, hu_lt⟩
  refine ⟨u, hu_tr, hu_lt, ?_⟩
  rw [pRem_pMul_left_mod u0 a q hq_pos]
  have hrem_g : pRem g q = pOne := by
    rw [hg_one, pRem_of_lt pOne q (by simp; omega)]
    rfl
  rw [← hrem_g, hbez, pRem_pAdd _ _ q hq_pos, pRem_pMul_self v0 q hq_pos, pAdd_zero]
  exact ((pDivMod_spec (pMul u0 a) q hq_pos).2.1).symm

/-! ## 5. Finite Permutation Product & Fermat's Little Theorem in `F_Q` -/

def eraseFirst {α : Type} [DecidableEq α] (x : α) : List α → List α
  | [] => []
  | y :: ys => if x = y then ys else y :: eraseFirst x ys

private theorem mem_eraseFirst_of_ne {α : Type} [DecidableEq α] {x z : α} (hne : z ≠ x) :
    ∀ {l : List α}, z ∈ l → z ∈ eraseFirst x l
  | [], h => h
  | y :: ys, h => by
    dsimp only [eraseFirst]
    split
    next hxy =>
      subst hxy
      cases List.mem_cons.mp h with
      | inl hzx => exact absurd hzx hne
      | inr hmem => exact hmem
    next =>
      cases List.mem_cons.mp h with
      | inl hzy => subst hzy; exact List.mem_cons_self
      | inr hmem => exact List.mem_cons_of_mem _ (mem_eraseFirst_of_ne hne hmem)

private theorem mem_of_mem_eraseFirst {α : Type} [DecidableEq α] {x z : α} :
    ∀ {l : List α}, z ∈ eraseFirst x l → z ∈ l
  | [], h => h
  | _ :: _, h => by
    dsimp only [eraseFirst] at h
    split at h
    · exact List.mem_cons_of_mem _ h
    · cases List.mem_cons.mp h with
      | inl h1 => subst h1; exact List.mem_cons_self
      | inr h2 => exact List.mem_cons_of_mem _ (mem_of_mem_eraseFirst h2)

private theorem not_mem_eraseFirst_of_nodup {α : Type} [DecidableEq α] (x : α) :
    ∀ {l : List α}, l.Nodup → x ∉ eraseFirst x l
  | [], _ => by simp [eraseFirst]
  | y :: ys, h => by
    rcases List.nodup_cons.mp h with ⟨hy_not, hys_nd⟩
    dsimp only [eraseFirst]
    split
    next hxy => subst hxy; exact hy_not
    next hxy =>
      intro hm
      cases List.mem_cons.mp hm with
      | inl h1 => exact hxy h1
      | inr h2 => exact not_mem_eraseFirst_of_nodup x hys_nd h2

private theorem nodup_eraseFirst {α : Type} [DecidableEq α] (x : α) :
    ∀ {l : List α}, l.Nodup → (eraseFirst x l).Nodup
  | [], h => h
  | y :: ys, h => by
    rcases List.nodup_cons.mp h with ⟨hy_not_mem, hys_nd⟩
    dsimp only [eraseFirst]
    split
    · exact hys_nd
    · apply List.nodup_cons.mpr
      exact ⟨fun hm => hy_not_mem (mem_of_mem_eraseFirst hm), nodup_eraseFirst x hys_nd⟩

private theorem length_eraseFirst_of_mem {α : Type} [DecidableEq α] (x : α) :
    ∀ {l : List α}, x ∈ l → (eraseFirst x l).length + 1 = l.length
  | [], h => by cases h
  | _ :: _, h => by
    dsimp only [eraseFirst]
    split
    · rfl
    next hxy =>
      cases List.mem_cons.mp h with
      | inl h1 => exact absurd h1 hxy
      | inr h2 =>
        simp only [List.length_cons]
        rw [length_eraseFirst_of_mem x h2]

private theorem foldr_eraseFirst {α : Type} [DecidableEq α]
    (op : α → α → α) (e : α)
    (hcomm : ∀ a b, op a b = op b a)
    (hassoc : ∀ a b c, op a (op b c) = op (op a b) c)
    (x : α) :
    ∀ {l : List α}, x ∈ l → l.foldr op e = op x ((eraseFirst x l).foldr op e)
  | [], h => by cases h
  | y :: ys, h => by
    dsimp only [eraseFirst, List.foldr]
    split
    next hxy =>
      subst hxy; rfl
    next hxy =>
      cases List.mem_cons.mp h with
      | inl h1 => exact absurd h1 hxy
      | inr h2 =>
        dsimp only [List.foldr]
        rw [foldr_eraseFirst op e hcomm hassoc x h2]
        rw [hassoc, hcomm y x, ← hassoc]

theorem nodup_perm_foldr {α : Type} [DecidableEq α]
    (op : α → α → α) (e : α)
    (hcomm : ∀ a b, op a b = op b a)
    (hassoc : ∀ a b c, op a (op b c) = op (op a b) c) :
    ∀ (l1 l2 : List α), l1.Nodup → l2.Nodup → l1.length = l2.length →
      (∀ z ∈ l1, z ∈ l2) → l1.foldr op e = l2.foldr op e
  | [], [], _, _, _, _ => rfl
  | [], _ :: _, _, _, hlen, _ => by simp at hlen
  | x :: xs, l2, hnd1, hnd2, hlen, hsub => by
    rcases List.nodup_cons.mp hnd1 with ⟨hx_not_xs, hxs_nd⟩
    have hx_l2 : x ∈ l2 := hsub x List.mem_cons_self
    rw [foldr_eraseFirst op e hcomm hassoc x hx_l2]
    dsimp only [List.foldr]
    congr 1
    apply nodup_perm_foldr op e hcomm hassoc xs (eraseFirst x l2) hxs_nd (nodup_eraseFirst x hnd2)
    · have hl := length_eraseFirst_of_mem x hx_l2
      simp only [List.length_cons] at hlen
      omega
    · intro z hz
      have hne : z ≠ x := fun heq => hx_not_xs (heq ▸ hz)
      exact mem_eraseFirst_of_ne hne (hsub z (List.mem_cons_of_mem _ hz))

/-- Enumerate all trimmed polynomials of `bsize ≤ d`. -/
def enumPolys : Nat → List (List Bool)
  | 0 => [[]]
  | d + 1 =>
    let prev := enumPolys d
    prev ++ prev.map (fun p => trim (pAdd p (pShift d pOne)))

private theorem enumPolys_props :
    ∀ (d : Nat),
      (enumPolys d).length = 2 ^ d ∧
      (enumPolys d).Nodup ∧
      (∀ p, p ∈ enumPolys d ↔ (trim p = p ∧ bsize p ≤ d))
  | 0 => by
    refine ⟨rfl, by simp [enumPolys], ?_⟩
    intro p
    simp only [enumPolys, List.mem_singleton]
    constructor
    · intro h; subst h; exact ⟨rfl, by simp⟩
    · rintro ⟨htr, hsz⟩
      have h0 : trim p = [] := (bsize_eq_zero_iff p).mp (by omega)
      rw [← htr, h0]
  | d + 1 => by
    rcases enumPolys_props d with ⟨hlen, hnd, hmem⟩
    let prev := enumPolys d
    let top := pShift d pOne
    have htop_sz : bsize top = d + 1 := by
      dsimp only [top]
      rw [bsize_pShift d pOne (by simp)]
      simp
    have hmap_sz : ∀ p ∈ prev, bsize (trim (pAdd p top)) = d + 1 := by
      intro p hp
      rcases (hmem p).mp hp with ⟨_, hpsz⟩
      rw [bsize_trim, bsize_pAdd_of_lt p top (by omega), htop_sz]
    have hdisj : ∀ p ∈ prev, ∀ q ∈ prev, p ≠ trim (pAdd q top) := by
      intro p hp q hq heq
      have h1 : bsize p ≤ d := ((hmem p).mp hp).2
      have h2 : bsize (trim (pAdd q top)) = d + 1 := hmap_sz q hq
      rw [← heq] at h2
      omega
    have hinj : ∀ p ∈ prev, ∀ q ∈ prev, trim (pAdd p top) = trim (pAdd q top) → p = q := by
      intro p hp q hq heq
      rw [trim_pAdd, trim_pAdd] at heq
      have hp_tr := ((hmem p).mp hp).1
      have hq_tr := ((hmem q).mp hq).1
      calc p = trim p := hp_tr.symm
        _ = pAdd (pAdd p top) top := by
          rw [pAdd_assoc, pAdd_self, pAdd_zero]
        _ = pAdd (pAdd q top) top := by rw [heq]
        _ = q := by rw [pAdd_assoc, pAdd_self, pAdd_zero, hq_tr]
    have hmap_nd : (prev.map (fun p => trim (pAdd p top))).Nodup := by
      have : ∀ (l : List (List Bool)), l.Nodup → (∀ x ∈ l, x ∈ prev) →
          (l.map (fun p => trim (pAdd p top))).Nodup := by
        intro l hl hsub
        induction l with
        | nil => simp
        | cons x xs ih =>
          rcases List.nodup_cons.mp hl with ⟨hx_not, hxs_nd⟩
          simp only [List.map_cons, List.nodup_cons, List.mem_map]
          refine ⟨?_, ih hxs_nd (fun z hz => hsub z (List.mem_cons_of_mem _ hz))⟩
          rintro ⟨y, hy_xs, hy_eq⟩
          have hxy := hinj y (hsub y (List.mem_cons_of_mem _ hy_xs)) x (hsub x List.mem_cons_self) hy_eq
          subst hxy
          exact hx_not hy_xs
      exact this prev hnd (fun _ h => h)
    have happ_nd : (prev ++ prev.map (fun p => trim (pAdd p top))).Nodup := by
      refine List.nodup_append.mpr ⟨hnd, hmap_nd, ?_⟩
      intro x hx y hy heq
      rcases List.mem_map.mp hy with ⟨q, hq, hqy⟩
      subst hqy
      exact hdisj x hx q hq heq
    refine ⟨?_, happ_nd, ?_⟩
    · dsimp only [enumPolys]
      rw [List.length_append, List.length_map, hlen, Nat.pow_succ]
      omega
    · intro p
      dsimp only [enumPolys]
      rw [List.mem_append, List.mem_map]
      constructor
      · intro h
        cases h with
        | inl h1 =>
          rcases (hmem p).mp h1 with ⟨htr, hsz⟩
          exact ⟨htr, by omega⟩
        | inr h2 =>
          rcases h2 with ⟨q, hq, hqp⟩
          subst hqp
          exact ⟨trim_idem _, by rw [hmap_sz q hq]; exact Nat.le_refl _⟩
      · rintro ⟨htr, hsz⟩
        by_cases hle : bsize p ≤ d
        · exact Or.inl ((hmem p).mpr ⟨htr, hle⟩)
        · right
          have hpeq : bsize p = d + 1 := by omega
          have hlt_add : bsize (pAdd p top) < bsize p :=
            bsize_pAdd_lt_of_eq p top (by omega) (by rw [hpeq, htop_sz])
          have hq_sz : bsize (pAdd p top) ≤ d := by omega
          refine ⟨pAdd p top, (hmem (pAdd p top)).mpr ⟨trim_pAdd _ _, hq_sz⟩, ?_⟩
          rw [trim_pAdd, pAdd_assoc, pAdd_self, pAdd_zero, htr]

def mulQ (q x y : List Bool) : List Bool := pRem (pMul x y) q

@[simp] theorem mulQ_nil_left (q y : List Bool) : mulQ q [] y = [] := by
  simp [mulQ, pMul_nil_left]

@[simp] theorem mulQ_nil_right (q x : List Bool) : mulQ q x [] = [] := by
  simp [mulQ, pMul_nil_right]

def powQ (q x : List Bool) : Nat → List Bool
  | 0 => pOne
  | n + 1 => mulQ q x (powQ q x n)

def pow2kQ (q x : List Bool) : Nat → List Bool
  | 0 => pRem x q
  | k + 1 =>
    let y := pow2kQ q x k
    mulQ q y y

theorem pow2kQ_nil (q : List Bool) : ∀ k : Nat, pow2kQ q [] k = []
  | 0 => by simp [pow2kQ]
  | k + 1 => by simp [pow2kQ, pow2kQ_nil q k]

theorem mulQ_comm (q x y : List Bool) : mulQ q x y = mulQ q y x := by
  unfold mulQ; rw [pMul_comm]

theorem mulQ_assoc (q x y z : List Bool) (hq : 0 < bsize q) :
    mulQ q x (mulQ q y z) = mulQ q (mulQ q x y) z := by
  unfold mulQ
  rw [pRem_pMul_right_mod x (pMul y z) q hq,
      pRem_pMul_left_mod (pMul x y) z q hq, pMul_assoc]

theorem mulQ_one_right (q x : List Bool) (_hq : 2 ≤ bsize q) (hx_tr : trim x = x) (hx_lt : bsize x < bsize q) :
    mulQ q x pOne = x := by
  unfold mulQ
  rw [pMul_one_right, hx_tr, pRem_of_lt x q hx_lt, hx_tr]

theorem mulQ_one_left (q x : List Bool) (hq : 2 ≤ bsize q) (hx_tr : trim x = x) (hx_lt : bsize x < bsize q) :
    mulQ q pOne x = x := by
  rw [mulQ_comm, mulQ_one_right q x hq hx_tr hx_lt]

theorem mulQ_pAdd_left (q x y z : List Bool) (hq : 0 < bsize q) :
    mulQ q (pAdd x y) z = pAdd (mulQ q x z) (mulQ q y z) := by
  unfold mulQ
  rw [pMul_pAdd_left, pRem_pAdd _ _ q hq]

theorem powQ_add (q x : List Bool) (hq : 2 ≤ bsize q) :
    ∀ (m n : Nat), powQ q x (m + n) = mulQ q (powQ q x m) (powQ q x n)
  | 0, n => by
    simp only [Nat.zero_add, powQ]
    have htr_lt : ∀ k, trim (powQ q x k) = powQ q x k ∧ bsize (powQ q x k) < bsize q := by
      intro k
      induction k with
      | zero => exact ⟨rfl, by simp [powQ]; omega⟩
      | succ k _ =>
        dsimp only [powQ, mulQ]
        rcases pDivMod_spec (pMul x (powQ q x k)) q (by omega) with ⟨_, htr, _, hlt⟩
        exact ⟨htr, hlt⟩
    rcases htr_lt n with ⟨htr, hlt⟩
    exact (mulQ_one_left q (powQ q x n) hq htr hlt).symm
  | m + 1, n => by
    have h1 : m + 1 + n = (m + n) + 1 := Nat.succ_add m n
    rw [h1]
    dsimp only [powQ]
    rw [powQ_add q x hq m n, mulQ_assoc q x (powQ q x m) (powQ q x n) (by omega)]

theorem pow2kQ_eq_powQ (q x : List Bool) (hq : 2 ≤ bsize q)
    (hx_tr : trim x = x) (hx_lt : bsize x < bsize q) :
    ∀ k : Nat, pow2kQ q x k = powQ q x (2 ^ k)
  | 0 => by
    simp only [pow2kQ, Nat.pow_zero, powQ]
    rw [pRem_of_lt x q hx_lt, hx_tr, mulQ_one_right q x hq hx_tr hx_lt]
  | k + 1 => by
    dsimp only [pow2kQ]
    rw [pow2kQ_eq_powQ q x hq hx_tr hx_lt k, Nat.pow_succ]
    have h2 : 2 ^ k * 2 = 2 ^ k + 2 ^ k := by omega
    rw [h2, powQ_add q x hq (2 ^ k) (2 ^ k)]

/-- **Fermat's Little Theorem in `F_Q`**: For irreducible `Q` with `bsize Q = d + 1` (`d ≥ 1`),
    every canonical residue `a` (`trim a = a ∧ bsize a ≤ d`) satisfies `pow2kQ Q a d = a`! -/
theorem fermat_pow2kQ (q a : List Bool) (d : Nat) (hd : 1 ≤ d)
    (hq_irr : IsIrred q) (hq_sz : bsize q = d + 1)
    (ha_tr : trim a = a) (ha_le : bsize a ≤ d) :
    pow2kQ q a d = a := by
  have hq2 : 2 ≤ bsize q := hq_irr.2.1
  have hq_pos : 0 < bsize q := by omega
  by_cases ha0 : a = []
  · subst ha0; exact pow2kQ_nil q d
  · have ha_pos : 0 < bsize a :=
      Nat.pos_of_ne_zero (fun hz => ha0 (by rw [← ha_tr]; exact (bsize_eq_zero_iff a).mp hz))
    have ha_lt : bsize a < bsize q := by omega
    rw [pow2kQ_eq_powQ q a hq2 ha_tr ha_lt d]
    let units := eraseFirst [] (enumPolys d)
    rcases enumPolys_props d with ⟨he_len, he_nd, he_mem⟩
    have h0_mem : ([] : List Bool) ∈ enumPolys d := (he_mem []).mpr ⟨rfl, by simp⟩
    have hunits_nd : units.Nodup := nodup_eraseFirst [] he_nd
    have h2d_pos : 1 ≤ 2 ^ d := Nat.one_le_pow d 2 (by omega)
    have hunits_len : units.length = 2 ^ d - 1 := by
      have hl : units.length + 1 = (enumPolys d).length := length_eraseFirst_of_mem [] h0_mem
      rw [he_len] at hl
      omega
    have hunits_mem : ∀ x, x ∈ units ↔ (trim x = x ∧ 0 < bsize x ∧ bsize x ≤ d) := by
      intro x
      constructor
      · intro hx
        have hnot0 : x ≠ [] := fun hnil => by
          subst hnil
          exact not_mem_eraseFirst_of_nodup [] he_nd hx
        have h_in_e : x ∈ enumPolys d := mem_of_mem_eraseFirst hx
        rcases (he_mem x).mp h_in_e with ⟨htr, hle⟩
        have hpos : 0 < bsize x :=
          Nat.pos_of_ne_zero (fun hz => hnot0 (by rw [← htr]; exact (bsize_eq_zero_iff x).mp hz))
        exact ⟨htr, hpos, hle⟩
      · rintro ⟨htr, hpos, hle⟩
        have hne : x ≠ [] := fun hz => by subst hz; simp at hpos
        exact mem_eraseFirst_of_ne hne ((he_mem x).mpr ⟨htr, hle⟩)
    -- `mulQ q u v` of two units is a unit (no zero-divisors modulo irreducible `q`!)
    have hunit_mul : ∀ u v, u ∈ units → v ∈ units → mulQ q u v ∈ units := by
      intro u v hu hv
      rcases (hunits_mem u).mp hu with ⟨_, hu_pos, hu_le⟩
      rcases (hunits_mem v).mp hv with ⟨hv_tr, hv_pos, hv_le⟩
      rcases pDivMod_spec (pMul u v) q hq_pos with ⟨_, hr_tr, _, hr_lt⟩
      have hmul_le : bsize (mulQ q u v) ≤ d := by change bsize (pRem (pMul u v) q) ≤ d; omega
      have hmul_pos : 0 < bsize (mulQ q u v) :=
        Classical.byContradiction fun hnot => by
          have hz0 : mulQ q u v = [] := by
            unfold mulQ at hnot ⊢
            rw [← hr_tr]; exact (bsize_eq_zero_iff _).mp (by omega)
          rcases irred_exists_inv q u hq_irr hu_pos (by omega) with ⟨ui, _, _, hui_inv⟩
          have hv0 : v = [] := by
            calc v = mulQ q pOne v := (mulQ_one_left q v hq2 hv_tr (by omega)).symm
              _ = mulQ q (mulQ q ui u) v := by rw [← hui_inv]; rfl
              _ = mulQ q ui (mulQ q u v) := (mulQ_assoc q ui u v hq_pos).symm
              _ = mulQ q ui [] := by rw [hz0]
              _ = [] := mulQ_nil_right q ui
          subst hv0; simp at hv_pos
      exact (hunits_mem (mulQ q u v)).mpr ⟨hr_tr, hmul_pos, hmul_le⟩
    have ha_unit : a ∈ units := (hunits_mem a).mpr ⟨ha_tr, ha_pos, ha_le⟩
    rcases irred_exists_inv q a hq_irr ha_pos ha_lt with ⟨ai, _, _, hai_inv⟩
    -- Left multiplication by `a` is injective on `units`
    have hinj_a : ∀ x ∈ units, ∀ y ∈ units, mulQ q a x = mulQ q a y → x = y := by
      intro x hx y hy heq
      rcases (hunits_mem x).mp hx with ⟨hx_tr, _, hx_le⟩
      rcases (hunits_mem y).mp hy with ⟨hy_tr, _, hy_le⟩
      calc x = mulQ q pOne x := (mulQ_one_left q x hq2 hx_tr (by omega)).symm
        _ = mulQ q (mulQ q ai a) x := by rw [← hai_inv]; rfl
        _ = mulQ q ai (mulQ q a x) := (mulQ_assoc q ai a x hq_pos).symm
        _ = mulQ q ai (mulQ q a y) := by rw [heq]
        _ = mulQ q (mulQ q ai a) y := mulQ_assoc q ai a y hq_pos
        _ = y := by rw [show mulQ q ai a = pOne from hai_inv, mulQ_one_left q y hq2 hy_tr (by omega)]
    have hmap_nd : (units.map (mulQ q a)).Nodup := by
      have : ∀ l : List (List Bool), l.Nodup → (∀ z ∈ l, z ∈ units) → (l.map (mulQ q a)).Nodup := by
        intro l hl hsub
        induction l with
        | nil => simp
        | cons x xs ih =>
          rcases List.nodup_cons.mp hl with ⟨hx_not, hxs_nd⟩
          simp only [List.map_cons, List.nodup_cons, List.mem_map]
          refine ⟨?_, ih hxs_nd (fun z hz => hsub z (List.mem_cons_of_mem _ hz))⟩
          rintro ⟨y, hy_xs, hy_eq⟩
          have hxy := hinj_a y (hsub y (List.mem_cons_of_mem _ hy_xs)) x (hsub x List.mem_cons_self) hy_eq
          subst hxy
          exact hx_not hy_xs
      exact this units hunits_nd (fun _ h => h)
    have hperm_eq : (units.map (mulQ q a)).foldr (mulQ q) pOne = units.foldr (mulQ q) pOne := by
      apply nodup_perm_foldr (mulQ q) pOne (mulQ_comm q) (fun x y z => mulQ_assoc q x y z hq_pos)
      · exact hmap_nd
      · exact hunits_nd
      · exact List.length_map _
      · intro z hz
        rcases List.mem_map.mp hz with ⟨x, hx, hxz⟩
        subst hxz
        exact hunit_mul a x ha_unit hx
    have hfold_scale : ∀ l : List (List Bool), (∀ z ∈ l, z ∈ units) →
        (l.map (mulQ q a)).foldr (mulQ q) pOne = mulQ q (powQ q a l.length) (l.foldr (mulQ q) pOne) := by
      intro l hsub
      induction l with
      | nil =>
        simp only [List.map_nil, List.foldr_nil, List.length_nil, powQ]
        exact (mulQ_one_left q pOne hq2 rfl (by simp; omega)).symm
      | cons x xs ih =>
        simp only [List.map_cons, List.foldr_cons, List.length_cons]
        rw [ih (fun z hz => hsub z (List.mem_cons_of_mem _ hz))]
        have hlen_comm : xs.length + 1 = 1 + xs.length := Nat.add_comm _ 1
        rw [hlen_comm, powQ_add q a hq2 1 xs.length]
        have hpow1 : powQ q a 1 = a := by
          dsimp only [powQ]; exact mulQ_one_right q a hq2 ha_tr ha_lt
        rw [hpow1]
        rw [mulQ_assoc q (mulQ q a x) _ _ hq_pos,
            ← mulQ_assoc q a x (powQ q a xs.length) hq_pos,
            mulQ_comm q x (powQ q a xs.length),
            mulQ_assoc q a (powQ q a xs.length) x hq_pos,
            ← mulQ_assoc q (mulQ q a (powQ q a xs.length)) x _ hq_pos]
    have hprod_unit : units.foldr (mulQ q) pOne ∈ units := by
      have : ∀ l : List (List Bool), (∀ z ∈ l, z ∈ units) → l.foldr (mulQ q) pOne ∈ units := by
        intro l hsub
        induction l with
        | nil => exact (hunits_mem pOne).mpr ⟨rfl, by simp, hd⟩
        | cons x xs ih =>
          exact hunit_mul x _ (hsub x List.mem_cons_self) (ih (fun z hz => hsub z (List.mem_cons_of_mem _ hz)))
      exact this units (fun _ h => h)
    let bigP := units.foldr (mulQ q) pOne
    rcases (hunits_mem bigP).mp hprod_unit with ⟨_, hP_pos, hP_le⟩
    rcases irred_exists_inv q bigP hq_irr hP_pos (by omega) with ⟨Pi, _, _, hPi_inv⟩
    have hscale_eq : mulQ q (powQ q a (2 ^ d - 1)) bigP = bigP := by
      rw [← hunits_len, ← hfold_scale units (fun _ h => h), hperm_eq]
    have hpow_pred : powQ q a (2 ^ d - 1) = pOne := by
      have hpow_tr_lt : trim (powQ q a (2 ^ d - 1)) = powQ q a (2 ^ d - 1) ∧
          bsize (powQ q a (2 ^ d - 1)) < bsize q := by
        cases h2d : 2 ^ d - 1 with
        | zero => exact ⟨rfl, by simp [powQ]; omega⟩
        | succ k =>
          dsimp only [powQ, mulQ]
          rcases pDivMod_spec (pMul a (powQ q a k)) q hq_pos with ⟨_, htr, _, hlt⟩
          exact ⟨htr, hlt⟩
      calc powQ q a (2 ^ d - 1)
        _ = mulQ q (powQ q a (2 ^ d - 1)) pOne :=
          (mulQ_one_right q _ hq2 hpow_tr_lt.1 hpow_tr_lt.2).symm
        _ = mulQ q (powQ q a (2 ^ d - 1)) (mulQ q bigP Pi) := by
          rw [mulQ_comm q bigP Pi]; exact congrArg (mulQ q _) hPi_inv.symm
        _ = mulQ q (mulQ q (powQ q a (2 ^ d - 1)) bigP) Pi :=
          mulQ_assoc q _ bigP Pi hq_pos
        _ = mulQ q bigP Pi := by rw [hscale_eq]
        _ = pOne := by rw [mulQ_comm]; exact hPi_inv
    have hsplit : 2 ^ d = 1 + (2 ^ d - 1) := by omega
    rw [hsplit, powQ_add q a hq2 1 (2 ^ d - 1), hpow_pred]
    dsimp only [powQ]
    rw [mulQ_one_right q a hq2 ha_tr ha_lt, mulQ_one_right q a hq2 ha_tr ha_lt]

/-! ## 6. Projection `Gf128 ↔ F_2[X]` and Rabin's Irreducibility Proof for `P(X)` -/

def ofGf128From (a : Gf128) (start : Nat) : Nat → List Bool
  | 0 => []
  | k + 1 => a.getLsbD start :: ofGf128From a (start + 1) k

@[irreducible] def ofGf128 (a : Gf128) : List Bool :=
  trim (ofGf128From a 0 128)

private theorem coeff_ofGf128From (a : Gf128) :
    ∀ (k start i : Nat),
      coeff (ofGf128From a start k) i = if i < k then a.getLsbD (start + i) else false
  | 0, _, _ => by simp [ofGf128From]
  | _ + 1, _, 0 => by simp [ofGf128From]
  | k + 1, start, i + 1 => by
    simp only [ofGf128From, coeff_cons_succ]
    rw [coeff_ofGf128From a k (start + 1) i]
    by_cases h : i < k
    · have h1 : i + 1 < k + 1 := by omega
      have hadd : start + 1 + i = start + (i + 1) := by omega
      simp [h, h1, hadd]
    · have h1 : ¬ (i + 1 < k + 1) := by omega
      simp [h, h1]

@[simp] theorem coeff_ofGf128 (a : Gf128) (i : Nat) :
    coeff (ofGf128 a) i = a.getLsbD i := by
  unfold ofGf128
  rw [coeff_trim, coeff_ofGf128From]
  by_cases hi : i < 128
  · simp [hi]
  · simp [hi, BitVec.getLsbD_of_ge a i (by omega)]

theorem trim_ofGf128 (a : Gf128) : trim (ofGf128 a) = ofGf128 a := by
  unfold ofGf128; exact trim_idem _

theorem bsize_ofGf128_le (a : Gf128) : bsize (ofGf128 a) ≤ 128 := by
  apply bsize_le_of_coeff_false
  intro i hi
  rw [coeff_ofGf128]
  exact BitVec.getLsbD_of_ge a i hi

theorem ofGf128_zero : ofGf128 0#128 = [] := by
  apply trimmed_eq_of_coeff_eq _ _ (trim_ofGf128 _) rfl
  intro i; simp

private theorem getLsbD_one_succ (j : Nat) : (1#128).getLsbD (j + 1) = false := by
  by_cases hj : j + 1 < 128
  · have h1 : (1#128 : Gf128) = 1#128 <<< 0 := rfl
    rw [h1, one_shiftLeft_getLsbD 0 (j + 1) (by omega) hj]; simp
  · exact BitVec.getLsbD_of_ge _ _ (by omega)

theorem ofGf128_one : ofGf128 1#128 = pOne := by
  apply trimmed_eq_of_coeff_eq _ _ (trim_ofGf128 _) rfl
  intro i
  cases i with
  | zero => simp [coeff_ofGf128, pOne]
  | succ j => rw [coeff_ofGf128, getLsbD_one_succ]; simp [pOne]

theorem ofGf128_eq_nil_iff (a : Gf128) : ofGf128 a = [] ↔ a = 0#128 := by
  constructor
  · intro h
    apply BitVec.eq_of_getLsbD_eq
    intro i _
    rw [← coeff_ofGf128, h, coeff_nil, BitVec.getLsbD_zero]
  · intro h; subst h; exact ofGf128_zero

theorem ofGf128_xor (a b : Gf128) : ofGf128 (a ^^^ b) = pAdd (ofGf128 a) (ofGf128 b) := by
  apply trimmed_eq_of_coeff_eq _ _ (trim_ofGf128 _) (trim_pAdd _ _)
  intro i; simp [BitVec.getLsbD_xor]

/-- Evaluation homomorphism `F_2[X] → Gf128`. -/
def evalGf128 : List Bool → Gf128
  | [] => 0#128
  | b :: bs => (if b then 1#128 else 0#128) ^^^ mulX (evalGf128 bs)

theorem evalGf128_pOne : evalGf128 pOne = 1#128 := by
  simp [pOne, evalGf128, mulX_zero]

theorem evalGf128_trim (p : List Bool) : evalGf128 (trim p) = evalGf128 p := by
  induction p with
  | nil => rfl
  | cons b bs ih =>
    dsimp only [trim]
    split
    next hnil =>
      have hbs0 : evalGf128 bs = 0#128 := by rw [← ih, hnil]; rfl
      cases b <;> simp [evalGf128, hbs0, mulX_zero]
    next t ts hcons =>
      change (if b then 1#128 else 0#128) ^^^ mulX (evalGf128 (t :: ts)) = _
      rw [← hcons, ih]
      rfl

theorem evalGf128_pAddRaw : ∀ (p q : List Bool),
    evalGf128 (pAddRaw p q) = evalGf128 p ^^^ evalGf128 q
  | [], q => by simp [pAddRaw, evalGf128]
  | b :: bs, [] => by simp [pAddRaw, evalGf128]
  | a :: as, b :: bs => by
    dsimp only [pAddRaw, evalGf128]
    rw [evalGf128_pAddRaw as bs, mulX_xor]
    have hbit : (if (a ^^ b) then 1#128 else 0#128) =
        (if a then 1#128 else 0#128) ^^^ (if b then 1#128 else 0#128) := by
      cases a <;> cases b <;> rfl
    rw [hbit]
    apply BitVec.eq_of_getLsbD_eq
    intro i _
    simp only [BitVec.getLsbD_xor]
    cases (if a then 1#128 else 0#128 : Gf128).getLsbD i <;>
      cases (if b then 1#128 else 0#128 : Gf128).getLsbD i <;>
      cases (mulX (evalGf128 as)).getLsbD i <;>
      cases (mulX (evalGf128 bs)).getLsbD i <;> rfl

theorem evalGf128_pAdd (p q : List Bool) :
    evalGf128 (pAdd p q) = evalGf128 p ^^^ evalGf128 q := by
  rw [pAdd, evalGf128_trim, evalGf128_pAddRaw]

theorem evalGf128_pShift (s : Nat) (p : List Bool) :
    evalGf128 (pShift s p) = iterMulX s (evalGf128 p) := by
  rw [pShift, evalGf128_trim]
  induction s with
  | zero => rfl
  | succ s ih =>
    simp only [List.replicate_succ, List.cons_append, evalGf128, Bool.false_eq_true,
      ite_false, BitVec.zero_xor, iterMulX_succ, ih]

theorem evalGf128_pMul (p q : List Bool) :
    evalGf128 (pMul p q) = gfMul (evalGf128 p) (evalGf128 q) := by
  induction p with
  | nil => simp [pMul_nil_left, evalGf128, gfMul_zero_left]
  | cons b bs ih =>
    rw [pMul_cons, evalGf128_pAdd, evalGf128_pShift, iterMulX_succ, ih]
    dsimp only [evalGf128, iterMulX]
    rw [gfMul_xor_left, mulX_gfMul]
    cases b <;> simp [evalGf128, gfMul_zero_left, one_gfMul]

private theorem evalGf128_getLsbD_of_trimmed :
    ∀ (p : List Bool), trim p = p → p.length ≤ 128 →
      ∀ i < 128, (evalGf128 p).getLsbD i = coeff p i
  | [], _, _, _, _ => by simp [evalGf128]
  | b :: bs, htr, hlen, i, hi => by
    have hbs_tr : trim bs = bs := trim_cons_tail_trimmed htr
    have hbs_len : bs.length ≤ 127 := by simp at hlen; omega
    have ih := evalGf128_getLsbD_of_trimmed bs hbs_tr (by omega)
    have hmsb : (evalGf128 bs).getLsbD 127 = false := by
      rw [ih 127 (by omega)]
      exact coeff_of_length_le bs 127 hbs_len
    dsimp only [evalGf128]
    unfold mulX
    rw [hmsb]
    simp only [Bool.false_eq_true, ite_false, BitVec.xor_zero, BitVec.getLsbD_xor]
    cases i with
    | zero =>
      rw [BitVec.getLsbD_shiftLeft]
      cases b <;> simp
    | succ j =>
      have hj1 : ¬ (j + 1 < 1) := by omega
      rw [BitVec.getLsbD_shiftLeft, decide_eq_true hi, decide_eq_false hj1]
      simp only [Bool.not_false, Bool.true_and, Nat.add_sub_cancel, coeff_cons_succ]
      rw [ih j (by omega)]
      cases b
      · simp
      · simp only [ite_true]; rw [getLsbD_one_succ]; simp

theorem evalGf128_ofGf128 (a : Gf128) : evalGf128 (ofGf128 a) = a := by
  have hlen : (ofGf128 a).length ≤ 128 := by
    have hb := bsize_ofGf128_le a
    unfold bsize at hb
    rw [trim_ofGf128] at hb
    exact hb
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  rw [evalGf128_getLsbD_of_trimmed (ofGf128 a) (trim_ofGf128 a) hlen i hi,
      coeff_ofGf128]

/-- The MagnetarVM defining modulus `P(X) = X^128 + X^7 + X^2 + X + 1`. -/
@[irreducible] def polyP : List Bool := pAdd (pShift 128 pOne) (ofGf128 polyMod)

theorem trim_polyP : trim polyP = polyP := by
  unfold polyP; exact trim_pAdd _ _

theorem coeff_polyP (i : Nat) :
    coeff polyP i = if i = 128 then true else polyMod.getLsbD i := by
  unfold polyP
  rw [coeff_pAdd, coeff_pShift, coeff_ofGf128]
  by_cases hlt : i < 128
  · have hne : i ≠ 128 := by omega
    simp [hlt, hne]
  · by_cases heq : i = 128
    · subst heq
      rw [BitVec.getLsbD_of_ge polyMod 128 (by omega)]
      simp [pOne]
    · cases hdiff : i - 128 with
      | zero => omega
      | succ m =>
        rw [BitVec.getLsbD_of_ge polyMod i (by omega)]
        simp [hlt, heq, pOne]

theorem bsize_polyP : bsize polyP = 129 := by
  apply bsize_eq_succ polyP 128
  · simp [coeff_polyP]
  · intro i hi
    have hne : i ≠ 128 := by omega
    simp [coeff_polyP, hne, BitVec.getLsbD_of_ge polyMod i (by omega)]

theorem evalGf128_polyP : evalGf128 polyP = 0#128 := by
  unfold polyP
  rw [evalGf128_pAdd, evalGf128_pShift, evalGf128_ofGf128, evalGf128_pOne,
      iterMulX_128_one, BitVec.xor_self]

theorem ofGf128_mulX (a : Gf128) :
    ofGf128 (mulX a) = pAdd (pShift 1 (ofGf128 a)) (if a.getLsbD 127 then polyP else []) := by
  apply trimmed_eq_of_coeff_eq _ _ (trim_ofGf128 _) (trim_pAdd _ _)
  intro i
  rw [coeff_ofGf128, coeff_pAdd, coeff_pShift]
  unfold mulX
  rw [BitVec.getLsbD_xor]
  by_cases hi128 : i < 128
  · cases i with
    | zero =>
      rw [BitVec.getLsbD_shiftLeft]
      cases a.getLsbD 127 <;> simp [coeff_polyP]
    | succ j =>
      have hj : ¬ (j + 1 < 1) := by omega
      have hsub : j + 1 - 1 = j := by omega
      rw [BitVec.getLsbD_shiftLeft, decide_eq_true hi128, decide_eq_false hj]
      simp only [Bool.not_false, Bool.true_and, hsub, coeff_ofGf128]
      have hne : j + 1 ≠ 128 := by omega
      cases a.getLsbD 127 <;> simp [coeff_polyP, hne]
  · rw [BitVec.getLsbD_of_ge _ i (by omega)]
    have hge1 : ¬ (i < 1) := by omega
    simp only [hge1, ite_false, coeff_ofGf128]
    by_cases heq : i = 128
    · subst heq
      cases a.getLsbD 127 <;> simp [coeff_polyP]
    · have hgt : 128 ≤ i - 1 := by omega
      rw [BitVec.getLsbD_of_ge a (i - 1) hgt]
      cases a.getLsbD 127 <;> simp [coeff_polyP, heq, BitVec.getLsbD_of_ge polyMod i (by omega)]

/-- Ring homomorphism `projQ : Gf128 → F_Q` whenever `pDvd q polyP`. -/
def projQ (q : List Bool) (a : Gf128) : List Bool :=
  pRem (ofGf128 a) q

private theorem projQ_xor (q : List Bool) (hq : 0 < bsize q) (a b : Gf128) :
    projQ q (a ^^^ b) = pAdd (projQ q a) (projQ q b) := by
  unfold projQ
  rw [ofGf128_xor, pRem_pAdd _ _ q hq]

private theorem projQ_mulX (q : List Bool) (hq : 0 < bsize q) (hdvd : pDvd q polyP) (a : Gf128) :
    projQ q (mulX a) = mulQ q (projQ q genX) (projQ q a) := by
  unfold projQ
  rw [ofGf128_mulX, pRem_pAdd _ _ q hq]
  have hremP : pRem (if a.getLsbD 127 then polyP else []) q = [] := by
    cases a.getLsbD 127
    · simp
    · simp [pRem_eq_nil_of_pDvd hq hdvd]
  rw [hremP, pAdd_zero]
  rcases pDivMod_spec (pShift 1 (ofGf128 a)) q hq with ⟨_, htr_sh, _, _⟩
  rw [htr_sh]
  have hgenX : ofGf128 genX = pShift 1 pOne := by
    apply trimmed_eq_of_coeff_eq _ _ (trim_ofGf128 _) (trim_pShift _ _)
    intro i
    cases i with
    | zero => simp [genX]
    | succ j =>
      cases j with
      | zero => simp [genX, pOne]
      | succ m =>
        rw [coeff_ofGf128, coeff_pShift]
        by_cases hm : m + 2 < 128
        · have h2 : genX = 1#128 <<< 1 := rfl
          rw [h2, one_shiftLeft_getLsbD 1 (m + 2) (by omega) hm]
          simp [pOne]
        · rw [BitVec.getLsbD_of_ge _ _ (by omega)]
          simp [pOne]
  unfold mulQ
  rw [pRem_pMul_left_mod _ _ q hq, pRem_pMul_right_mod _ _ q hq, hgenX,
      pMul_shift_left, pMul_one_left, pShift_trim]

private theorem projQ_iterMulX (q : List Bool) (hq : 2 ≤ bsize q) (hdvd : pDvd q polyP) :
    ∀ (k : Nat) (a : Gf128),
      projQ q (iterMulX k a) = mulQ q (powQ q (projQ q genX) k) (projQ q a)
  | 0, a => by
    simp only [iterMulX, powQ]
    rcases pDivMod_spec (ofGf128 a) q (by omega) with ⟨_, htr, _, hlt⟩
    exact (mulQ_one_left q (projQ q a) hq htr hlt).symm
  | k + 1, a => by
    rw [iterMulX_succ, projQ_mulX q (by omega) hdvd,
        projQ_iterMulX q hq hdvd k a]
    dsimp only [powQ]
    rw [mulQ_assoc q (projQ q genX) _ (projQ q a) (by omega)]

theorem projQ_gfMul (q : List Bool) (hq : 2 ≤ bsize q) (hdvd : pDvd q polyP) (a b : Gf128) :
    projQ q (gfMul a b) = mulQ q (projQ q a) (projQ q b) := by
  have haux : ∀ n : Nat,
      projQ q (gfMulAux a b n) = mulQ q (projQ q a) (projQ q (gfMulAux 1#128 b n)) := by
    intro n
    induction n with
    | zero =>
      simp only [gfMulAux_zero, projQ, ofGf128_zero, pRem_nil, mulQ_nil_right]
    | succ n ih =>
      rw [gfMulAux_succ, gfMulAux_succ]
      cases b.getLsbD n
      · exact ih
      · simp only [ite_true]
        rw [projQ_xor q (by omega), projQ_xor q (by omega), ih]
        have hdist : mulQ q (projQ q a) (pAdd (projQ q (gfMulAux 1#128 b n)) (projQ q (iterMulX n 1#128))) =
            pAdd (mulQ q (projQ q a) (projQ q (gfMulAux 1#128 b n)))
                 (mulQ q (projQ q a) (projQ q (iterMulX n 1#128))) := by
          rw [mulQ_comm q (projQ q a) (pAdd _ _), mulQ_pAdd_left q _ _ (projQ q a) (by omega),
              mulQ_comm q (projQ q (gfMulAux 1#128 b n)) (projQ q a),
              mulQ_comm q (projQ q (iterMulX n 1#128)) (projQ q a)]
        rw [hdist]
        congr 1
        rw [projQ_iterMulX q hq hdvd n a, projQ_iterMulX q hq hdvd n 1#128]
        have hp1 : projQ q 1#128 = pOne := by
          unfold projQ
          rw [ofGf128_one, pRem_of_lt pOne q (by simp; omega)]
          rfl
        rw [hp1]
        rcases (by
          induction n with
          | zero => exact ⟨rfl, by simp [powQ]; omega⟩
          | succ m _ =>
            dsimp only [powQ, mulQ]
            rcases pDivMod_spec (pMul (projQ q genX) (powQ q (projQ q genX) m)) q (by omega) with ⟨_, htr, _, hlt⟩
            exact ⟨htr, hlt⟩ : trim (powQ q (projQ q genX) n) = powQ q (projQ q genX) n ∧
              bsize (powQ q (projQ q genX) n) < bsize q) with ⟨htr, hlt⟩
        rw [mulQ_one_right q _ hq htr hlt, mulQ_comm]
  have h128 := haux 128
  have h1 : gfMulAux 1#128 b 128 = b := one_gfMul b
  rw [h1] at h128
  exact h128

theorem projQ_pow2k (q : List Bool) (hq : 2 ≤ bsize q) (hdvd : pDvd q polyP) (a : Gf128) :
    ∀ k : Nat, projQ q (pow2k a k) = pow2kQ q (projQ q a) k
  | 0 => by
    simp only [pow2k, pow2kQ, projQ]
    rcases pDivMod_spec (ofGf128 a) q (by omega) with ⟨_, htr, _, hlt⟩
    rw [pRem_of_lt _ q hlt, htr]
  | k + 1 => by
    dsimp only [pow2k, pow2kQ, gfSquare]
    rw [projQ_gfMul q hq hdvd, projQ_pow2k q hq hdvd a k]

/-- Frobenius `pow2kQ` is additive and injective on `F_Q` when `Q` is irreducible. -/
private theorem pow2kQ_pAdd (q u v : List Bool) (hq : 2 ≤ bsize q) :
    ∀ k : Nat, pow2kQ q (pAdd u v) k = pAdd (pow2kQ q u k) (pow2kQ q v k)
  | 0 => by simp only [pow2kQ]; exact pRem_pAdd u v q (by omega)
  | k + 1 => by
    dsimp only [pow2kQ]
    rw [pow2kQ_pAdd q u v hq k]
    let x := pow2kQ q u k
    let y := pow2kQ q v k
    rw [mulQ_pAdd_left q x y (pAdd x y) (by omega),
        mulQ_comm q x (pAdd x y), mulQ_pAdd_left q x y x (by omega),
        mulQ_comm q y (pAdd x y), mulQ_pAdd_left q x y y (by omega),
        mulQ_comm q y x]
    apply trimmed_eq_of_coeff_eq _ _ (trim_pAdd _ _) (trim_pAdd _ _)
    intro i; simp only [coeff_pAdd]
    cases coeff (mulQ q x x) i <;> cases coeff (mulQ q x y) i <;>
      cases coeff (mulQ q y y) i <;> rfl

private theorem pow2kQ_eq_nil_iff (q u : List Bool) (hq_irr : IsIrred q)
    (hu_tr : trim u = u) (hu_lt : bsize u < bsize q) :
    ∀ k : Nat, pow2kQ q u k = [] ↔ u = []
  | 0 => by
    simp only [pow2kQ]
    rw [pRem_of_lt u q hu_lt, hu_tr]
  | k + 1 => by
    dsimp only [pow2kQ]
    let y := pow2kQ q u k
    have hy_tr_lt : trim y = y ∧ bsize y < bsize q := by
      dsimp only [y]
      cases k with
      | zero =>
        dsimp only [pow2kQ]
        rcases pDivMod_spec u q (by have := hq_irr.2.1; omega) with ⟨_, htr, _, hlt⟩
        exact ⟨htr, hlt⟩
      | succ m =>
        dsimp only [pow2kQ, mulQ]
        rcases pDivMod_spec _ q (by have := hq_irr.2.1; omega) with ⟨_, htr, _, hlt⟩
        exact ⟨htr, hlt⟩
    constructor
    · intro hsq
      by_cases hy0 : y = []
      · exact (pow2kQ_eq_nil_iff q u hq_irr hu_tr hu_lt k).mp hy0
      · have hy_pos : 0 < bsize y :=
          Nat.pos_of_ne_zero (fun hz => hy0 (by rw [← hy_tr_lt.1]; exact (bsize_eq_zero_iff y).mp hz))
        rcases irred_exists_inv q y hq_irr hy_pos hy_tr_lt.2 with ⟨yi, _, _, hyi_inv⟩
        have hy_zero : y = [] := by
          calc y = mulQ q pOne y := (mulQ_one_left q y hq_irr.2.1 hy_tr_lt.1 hy_tr_lt.2).symm
            _ = mulQ q (mulQ q yi y) y := by rw [← hyi_inv]; rfl
            _ = mulQ q yi (mulQ q y y) := (mulQ_assoc q yi y y (by have := hq_irr.2.1; omega)).symm
            _ = mulQ q yi [] := by rw [show mulQ q y y = [] from hsq]
            _ = [] := mulQ_nil_right q yi
        exact absurd hy_zero hy0
    · intro hu0
      have hy0 : pow2kQ q u k = [] := (pow2kQ_eq_nil_iff q u hq_irr hu_tr hu_lt k).mpr hu0
      rw [hy0, mulQ_nil_left]

private theorem pow2kQ_add (q z : List Bool) (hq : 2 ≤ bsize q)
    (hz_tr : trim z = z) (hz_lt : bsize z < bsize q) :
    ∀ (a b : Nat), pow2kQ q (pow2kQ q z a) b = pow2kQ q z (a + b)
  | a, 0 => by
    simp only [pow2kQ, Nat.add_zero]
    have htr_lt : trim (pow2kQ q z a) = pow2kQ q z a ∧ bsize (pow2kQ q z a) < bsize q := by
      cases a with
      | zero =>
        dsimp only [pow2kQ]; rw [pRem_of_lt z q hz_lt, hz_tr]; exact ⟨hz_tr, hz_lt⟩
      | succ m =>
        dsimp only [pow2kQ, mulQ]
        rcases pDivMod_spec _ q (by omega) with ⟨_, htr, _, hlt⟩
        exact ⟨htr, hlt⟩
    rw [pRem_of_lt _ q htr_lt.2, htr_lt.1]
  | a, b + 1 => by
    have h1 : a + (b + 1) = (a + b) + 1 := (Nat.add_assoc a b 1).symm
    rw [h1]
    dsimp only [pow2kQ]
    rw [pow2kQ_add q z hq hz_tr hz_lt a b]

private theorem pow2kQ_gcd_aux (q z : List Bool) (hq_irr : IsIrred q)
    (hz_tr : trim z = z) (hz_lt : bsize z < bsize q) :
    ∀ (fuel a b : Nat), a + b ≤ fuel → 0 < a → 0 < b →
      pow2kQ q z a = z → pow2kQ q z b = z →
      ∃ g, 0 < g ∧ g ∣ a ∧ g ∣ b ∧ pow2kQ q z g = z
  | 0, _, _, hle, ha, _, _, _ => absurd hle (by omega)
  | fuel + 1, a, b, hle, ha, hb, hza, hzb => by
    by_cases hab : a = b
    · subst hab
      exact ⟨a, ha, Nat.dvd_refl a, Nat.dvd_refl a, hza⟩
    · by_cases hlt : b < a
      · have hdiff_pos : 0 < a - b := by omega
        have hz_sub : pow2kQ q z (a - b) = z := by
          let w := pow2kQ q z (a - b)
          have hw_tr_lt : trim w = w ∧ bsize w < bsize q := by
            dsimp only [w]
            cases a - b with
            | zero => dsimp only [pow2kQ]; rw [pRem_of_lt z q hz_lt, hz_tr]; exact ⟨hz_tr, hz_lt⟩
            | succ m =>
              dsimp only [pow2kQ, mulQ]
              rcases pDivMod_spec _ q (by have := hq_irr.2.1; omega) with ⟨_, htr, _, hlt'⟩
              exact ⟨htr, hlt'⟩
          have heq_b : pow2kQ q w b = pow2kQ q z b := by
            dsimp only [w]
            rw [pow2kQ_add q z hq_irr.2.1 hz_tr hz_lt (a - b) b,
                show a - b + b = a from by omega, hza, hzb]
          have hadd0 : pow2kQ q (pAdd w z) b = [] := by
            rw [pow2kQ_pAdd q w z hq_irr.2.1 b, heq_b, pAdd_self]
          have hwz0 : pAdd w z = [] :=
            (pow2kQ_eq_nil_iff q (pAdd w z) hq_irr (trim_pAdd w z)
              (Nat.lt_of_le_of_lt (bsize_pAdd_le w z) (by have := hw_tr_lt.2; omega)) b).mp hadd0
          calc w = trim w := hw_tr_lt.1.symm
            _ = pAdd (pAdd w z) z := by rw [pAdd_assoc, pAdd_self, pAdd_zero]
            _ = z := by rw [hwz0, zero_pAdd, hz_tr]
        rcases pow2kQ_gcd_aux q z hq_irr hz_tr hz_lt fuel (a - b) b (by omega) hdiff_pos hb hz_sub hzb
          with ⟨g, hg_pos, hg_sub, hg_b, hzg⟩
        have hg_a : g ∣ a := by
          have hsum : a = (a - b) + b := by omega
          rw [hsum]; exact Nat.dvd_add hg_sub hg_b
        exact ⟨g, hg_pos, hg_a, hg_b, hzg⟩
      · have hgt : a < b := by omega
        rcases pow2kQ_gcd_aux q z hq_irr hz_tr hz_lt (fuel + 1) b a (by omega) hb ha hzb hza
          with ⟨g, hg_pos, hg_b, hg_a, hzg⟩
        exact ⟨g, hg_pos, hg_a, hg_b, hzg⟩

private theorem dvd_128_le_64_dvd_64 (g : Nat) (hpos : 0 < g) (hle : g ≤ 64) (hdvd : g ∣ 128) :
    g ∣ 64 := by
  have hdec : ∀ x : Fin 65, 0 < x.val → x.val ∣ 128 → x.val ∣ 64 := by decide
  exact hdec ⟨g, by omega⟩ hpos hdvd

private theorem pow2kQ_mul_period (q z : List Bool) (hq : 2 ≤ bsize q)
    (hz_tr : trim z = z) (hz_lt : bsize z < bsize q)
    (g : Nat) (hzg : pow2kQ q z g = z) :
    ∀ m : Nat, pow2kQ q z (g * m) = z
  | 0 => by
    simp only [Nat.mul_zero, pow2kQ]
    rw [pRem_of_lt z q hz_lt, hz_tr]
  | m + 1 => by
    have hmul : g * (m + 1) = g * m + g := Nat.mul_succ g m
    rw [hmul, ← pow2kQ_add q z hq hz_tr hz_lt (g * m) g,
        pow2kQ_mul_period q z hq hz_tr hz_lt g hzg m, hzg]

/-- **Rabin's Irreducibility Theorem for `P(X) = X^128 + X^7 + X^2 + X + 1`**:
    `polyP` is irreducible over `F_2`! -/
theorem polyP_isIrred : IsIrred polyP := by
  refine ⟨trim_polyP, by rw [bsize_polyP]; omega, ?_⟩
  intro g hg_tr hdvd
  by_cases hg1 : bsize g = 1
  · exact Or.inl hg1
  · by_cases hgP : g = polyP
    · exact Or.inr hgP
    · exfalso
      rcases hdvd with ⟨k, hk⟩
      rw [trim_polyP] at hk
      have hP_ne : polyP ≠ [] := by
        intro hz; have := bsize_polyP; rw [hz] at this; simp at this
      have hk_ne : trim k ≠ [] := fun hz => hP_ne (by rw [hk]; exact (pMul_eq_nil_iff k g).mpr (Or.inl hz))
      have hg_ne : trim g ≠ [] := fun hz => hP_ne (by rw [hk]; exact (pMul_eq_nil_iff k g).mpr (Or.inr hz))
      have hk_pos : 0 < bsize k := Nat.pos_of_ne_zero (fun hz => hk_ne ((bsize_eq_zero_iff k).mp hz))
      have hg_pos : 0 < bsize g := Nat.pos_of_ne_zero (fun hz => hg_ne ((bsize_eq_zero_iff g).mp hz))
      have hsum : 129 = bsize k + bsize g - 1 := by
        rw [← bsize_polyP, hk, bsize_pMul k g hk_pos hg_pos]
      have hk_ne1 : bsize k ≠ 1 := by
        intro hk1
        have hk_one : trim k = pOne := bsize_eq_one_eq_pOne (trim k) (trim_idem k) (by rw [bsize_trim]; exact hk1)
        rw [← pMul_trim_left k g, hk_one, pMul_one_left, hg_tr] at hk
        exact hgP hk.symm
      have hex_small : ∃ f, 2 ≤ bsize f ∧ bsize f ≤ 65 ∧ pDvd f polyP := by
        by_cases hgle : bsize g ≤ 65
        · exact ⟨g, by omega, hgle, ⟨k, by rw [trim_polyP]; exact hk⟩⟩
        · exact ⟨k, by omega, by omega, ⟨g, by rw [trim_polyP, pMul_comm]; exact hk⟩⟩
      rcases hex_small with ⟨f, hf2, hf65, hf_dvd⟩
      rcases exists_irred_factor f hf2 with ⟨q, hq_irr, hq_dvd_f⟩
      have hq_dvd_P : pDvd q polyP := pDvd_trans hq_dvd_f hf_dvd
      have hq_le_f : bsize q ≤ bsize f := by
        rcases hq_dvd_f with ⟨m, hm⟩
        have hf_ne : trim f ≠ [] := fun hz => by rw [bsize, hz] at hf2; simp at hf2
        have hm_ne : trim m ≠ [] := fun hz => hf_ne (by rw [hm]; exact (pMul_eq_nil_iff m q).mpr (Or.inl hz))
        have hm_pos : 0 < bsize m := Nat.pos_of_ne_zero (fun hz => hm_ne ((bsize_eq_zero_iff m).mp hz))
        have hq_pos : 0 < bsize q := by have := hq_irr.2.1; omega
        have hsz : bsize f = bsize m + bsize q - 1 := by
          rw [← bsize_trim f, hm, bsize_pMul m q hm_pos hq_pos]
        omega
      let d := bsize q - 1
      have hq_sz : bsize q = d + 1 := by have := hq_irr.2.1; omega
      have hd_ge1 : 1 ≤ d := by have := hq_irr.2.1; omega
      have hd_le64 : d ≤ 64 := by omega
      rcases pDivMod_spec (ofGf128 genX) q (by omega) with ⟨_, hz_tr, _, hz_lt⟩
      have hz_le_d : bsize (projQ q genX) ≤ d := by
        change bsize (pRem (ofGf128 genX) q) ≤ d; omega
      -- 1. By Fermat's Little Theorem in `F_Q`, `pow2kQ q z d = z`
      have hzd : pow2kQ q (projQ q genX) d = projQ q genX :=
        fermat_pow2kQ q (projQ q genX) d hd_ge1 hq_irr hq_sz hz_tr hz_le_d
      -- 2. By `pow2k_genX_128` via ring homomorphism `projQ q`, `pow2kQ q z 128 = z`
      have hz128 : pow2kQ q (projQ q genX) 128 = projQ q genX := by
        rw [← projQ_pow2k q hq_irr.2.1 hq_dvd_P genX 128, pow2k_genX_128]
      -- 3. By Frobenius exponent GCD, some `g0` dividing `128` and `d` has `pow2kQ q z g0 = z`
      rcases pow2kQ_gcd_aux q (projQ q genX) hq_irr hz_tr hz_lt (128 + d) 128 d (Nat.le_refl _)
        (by omega) (by omega) hz128 hzd with ⟨g0, hg0_pos, hg0_128, hg0_d, hzg0⟩
      have hg0_le64 : g0 ≤ 64 := Nat.le_trans (Nat.le_of_dvd (by omega) hg0_d) hd_le64
      rcases dvd_128_le_64_dvd_64 g0 hg0_pos hg0_le64 hg0_128 with ⟨m, hm64⟩
      have hz64 : pow2kQ q (projQ q genX) 64 = projQ q genX := by
        rw [hm64]
        exact pow2kQ_mul_period q (projQ q genX) hq_irr.2.1 hz_tr hz_lt g0 hzg0 m
      -- 4. Then `projQ q (pow2k genX 64 ^^^ genX) = []`, contradicting `rabinY64_is_unit`!
      let y64 := pow2k genX 64 ^^^ genX
      have hy64_proj : projQ q y64 = [] := by
        dsimp only [y64]
        rw [projQ_xor q (by omega), projQ_pow2k q hq_irr.2.1 hq_dvd_P genX 64, hz64, pAdd_self]
      have hunit := congrArg (projQ q) rabinY64_is_unit
      rw [projQ_gfMul q hq_irr.2.1 hq_dvd_P, hy64_proj, mulQ_nil_left] at hunit
      have hp1 : projQ q 1#128 = pOne := by
        unfold projQ
        rw [ofGf128_one, pRem_of_lt pOne q (by simp; omega)]
        rfl
      rw [hp1] at hunit
      cases hunit

/-! ## 7. Complete Field Theorems for `Gf128` (`gfInv`, Zero-Divisor Freedom, Cancellation) -/

/-- **Main Field Inverse Theorem**: Every nonzero `a : Gf128` satisfies `gfMul a (gfInv a) = 1#128`! -/
theorem gfMul_gfInv (a : Gf128) (ha : a ≠ 0#128) :
    gfMul a (gfInv a) = 1#128 := by
  have hpoly_ne : ofGf128 a ≠ [] := fun hz => ha ((ofGf128_eq_nil_iff a).mp hz)
  have hpos : 0 < bsize (ofGf128 a) :=
    Nat.pos_of_ne_zero (fun hz => hpoly_ne (by rw [← trim_ofGf128 a]; exact (bsize_eq_zero_iff _).mp hz))
  have hlt : bsize (ofGf128 a) < bsize polyP := by
    rw [bsize_polyP]; have := bsize_ofGf128_le a; omega
  rcases irred_exists_inv polyP (ofGf128 a) polyP_isIrred hpos hlt with ⟨u, _, _, hu_rem⟩
  have hP_pos : 0 < bsize polyP := by rw [bsize_polyP]; omega
  rcases pDivMod_spec (pMul u (ofGf128 a)) polyP hP_pos with ⟨_, _, hdiv_eq, _⟩
  rw [hu_rem] at hdiv_eq
  have heval := congrArg evalGf128 hdiv_eq
  rw [evalGf128_pAdd, evalGf128_pMul, evalGf128_polyP, gfMul_zero_right, BitVec.zero_xor,
      evalGf128_trim, evalGf128_pMul, evalGf128_ofGf128, evalGf128_pOne] at heval
  let invA := evalGf128 u
  have hinvA : gfMul invA a = 1#128 := heval.symm
  calc gfMul a (gfInv a)
    _ = gfMul 1#128 (gfMul a (gfInv a)) := (one_gfMul _).symm
    _ = gfMul (gfMul invA a) (gfMul a (gfInv a)) := by rw [hinvA]
    _ = gfMul invA (gfMul a (gfMul a (gfInv a))) := by rw [gfMul_assoc]
    _ = gfMul invA a := by rw [gfMul_self_gfMul_gfInv]
    _ = 1#128 := hinvA

theorem gfInv_gfMul (a : Gf128) (ha : a ≠ 0#128) :
    gfMul (gfInv a) a = 1#128 := by
  rw [gfMul_comm]; exact gfMul_gfInv a ha

@[simp] theorem gfInv_zero : gfInv 0#128 = 0#128 := rfl

theorem gfInv_ne_zero (a : Gf128) (ha : a ≠ 0#128) : gfInv a ≠ 0#128 := by
  intro h0
  have h1 := gfMul_gfInv a ha
  rw [h0, gfMul_zero_right] at h1
  exact (by decide : (0#128 : Gf128) ≠ 1#128) h1

/-- **`Gf128` Integral Domain / Field Zero-Divisor Freedom**:
    `gfMul a b = 0#128 ↔ a = 0#128 ∨ b = 0#128`. -/
theorem gfMul_eq_zero_iff (a b : Gf128) :
    gfMul a b = 0#128 ↔ a = 0#128 ∨ b = 0#128 := by
  constructor
  · intro hab
    by_cases ha : a = 0#128
    · exact Or.inl ha
    · right
      calc b = gfMul 1#128 b := (one_gfMul b).symm
        _ = gfMul (gfMul (gfInv a) a) b := by rw [gfInv_gfMul a ha]
        _ = gfMul (gfInv a) (gfMul a b) := gfMul_assoc (gfInv a) a b
        _ = gfMul (gfInv a) 0#128 := by rw [hab]
        _ = 0#128 := gfMul_zero_right _
  · intro h
    cases h with
    | inl ha => subst ha; exact gfMul_zero_left b
    | inr hb => subst hb; exact gfMul_zero_right a

theorem gfMul_cancel_left {a b c : Gf128} (ha : a ≠ 0#128) (h : gfMul a b = gfMul a c) :
    b = c := by
  have hxor : gfMul a (b ^^^ c) = 0#128 := by
    rw [gfMul_xor_right, h, BitVec.xor_self]
  cases (gfMul_eq_zero_iff a (b ^^^ c)).mp hxor with
  | inl ha0 => exact absurd ha0 ha
  | inr hbc0 =>
    calc b = b ^^^ 0#128 := BitVec.xor_zero.symm
      _ = b ^^^ (b ^^^ c) := by rw [hbc0]
      _ = c := by rw [← BitVec.xor_assoc, BitVec.xor_self, BitVec.zero_xor]

theorem gfMul_cancel_right {a b c : Gf128} (hc : c ≠ 0#128) (h : gfMul a c = gfMul b c) :
    a = b := by
  apply gfMul_cancel_left hc
  rw [gfMul_comm c a, gfMul_comm c b, h]

end MagnetarFormal.FieldIrred
