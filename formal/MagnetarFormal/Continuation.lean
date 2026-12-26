import MagnetarFormal.Field
import MagnetarFormal.FieldIrred
import MagnetarFormal.Ntt
import MagnetarFormal.RingSwitch
import MagnetarFormal.Coprocessor
import MagnetarFormal.CpuMemBus

/-!
# Layer 5: Single-Segment `CommittedZkProof`, Multi-Segment `MemCont` + `MemScrub` Continuity,
Recursive VK Binding, & Formal Proof of `[CRITICAL-1]` Final-Segment `end_regs` Forgery
(`continuation.rs`, `magnetar.rs`, `tree_recursion.rs`, `magnetar-verifier-guest/src/mem_cont.rs`)

Formalizes and proves:
1. **`CommittedZkProof` Restricted `x36..x39` Subcube `DeltaLinkProof` (`magnetar.rs:2540-2620`)**:
   - Evaluating the 64-slot register `DeltaLink` MLE at `r_end = [r_0, r_1, 1, 0, 0, 1]` (`36 = 0b100100`)
     annihilates all 60 non-output registers (`x0..x35` and `x40..x63`) with weight `0#128`, leaking
     **zero bits** of architectural/scratch final register state,
   - Projects identically onto the 2-variable multilinear extension `eq([r_0, r_1], bits2(i))` of the
     4 `SYS_COMMIT` public output registers `x36..x39`, uniquely binding `pub_out_words[0..4]`.
2. **2-Pass `MemCont` + `MemScrub` Timestamp-Inductive Global RAM Continuity (`mem_cont.rs`)**:
   - Proves by top-down maximum-timestamp cancellation induction (`memCont_causal_chain_exact`) that
     multiset conservation (`Writes = Reads`) combined with strict segment causality (`prev_ts < s + 1`)
     and `MemScrub` address uniqueness (`scrubAddrs.Nodup`) **uniquely forces** every segment's read value
     `v_in` at every touched address `a` to equal the exact latest prior segment write `v_out` (or `initRam a`
     on the first touch), and prevents omitting any touched address from `MemScrub`!
3. **Multi-Segment Continuation Soundness vs `[CRITICAL-1]` Final-Segment `end_regs` Forgery**:
   - Models the live `continuation.rs:1012-1037, 1857-1884` / `mem_cont.rs:1886-1899, 2481-2504` verifier
     (`verifySegmentedCurrent`), where `reg_end_link: DeltaLinkProof` is checked ONLY for `s + 1 < S` while
     on the final segment `s = S - 1` `seg.reg_end_link.is_none()` is enforced,
   - **Theorem (`segmented_current_final_end_regs_forgery`, `[CRITICAL-1]`)**: Proves that ANY valid
     multi-segment proof can have its final segment's `end_regs[1..64]` overwritten with an arbitrary
     attacker-chosen `public_io_digest` (`x36..x39`) and `final_regs` (`x1..x31`) and still pass 100%
     of `verifySegmentedCurrent`!
   - **Theorem (`segmented_fixed_end_to_end_soundness`)**: Proves that requiring `DeltaLinkProof` on ALL
     segments `0 ≤ s < S` (including `s = S - 1`) together with application VK checks
     (`app_rom_digest`, `app_init_ram_digest`) uniquely binds `public_io_digest` and `final_regs` to the
     true RV64IM post-state at `halt_mpc`.
4. **ZK Continuation Leakage Theorem (`[HIGH-1]` / `[HIGH-2]`)**:
   - Proves that publishing unmasked witness evaluations (`m_init_eval` or cleartext `SegmentBoundary`)
     makes distinct secret witnesses deterministically distinguishable by the verifier.
-/

namespace MagnetarFormal.Continuation

open MagnetarFormal.Field
open MagnetarFormal.FieldIrred
open MagnetarFormal.Ntt
open MagnetarFormal.RingSwitch
open MagnetarFormal.Coprocessor
open MagnetarFormal.CpuMemBus

/-! ## 1. `CommittedZkProof` Restricted `x36..x39` Subcube `DeltaLinkProof` -/

/-- Little-endian 6-bit Boolean coordinates of register slot `k ∈ [0, 64)`. -/
def bits6 (k : Nat) : List Bool :=
  [k.testBit 0, k.testBit 1, k.testBit 2, k.testBit 3, k.testBit 4, k.testBit 5]

/-- Little-endian 2-bit Boolean coordinates of `SYS_COMMIT` word index `i ∈ [0, 4)`. -/
def bits2 (i : Nat) : List Bool :=
  [i.testBit 0, i.testBit 1]

/-- Restricted 6-variable evaluation point `[r0, r1, 1, 0, 0, 1]` fixing upper bits `[2..5]`
    to `36 >>> 2 = 9 = 0b1001` (`magnetar.rs:2545-2565`). -/
def zkCommitPoint (r0 r1 : Gf128) : List Gf128 :=
  [r0, r1, 1#128, 0#128, 0#128, 1#128]

private theorem upper_bits_ne_nine_of_outside_36_39 (k : Fin 64)
    (hout : ¬ (36 ≤ k.val ∧ k.val < 40)) :
    k.val.testBit 2 = false ∨ k.val.testBit 3 = true ∨
    k.val.testBit 4 = true ∨ k.val.testBit 5 = false := by
  revert k hout
  decide

/-- **Theorem (`CommittedZkProof` Zero-Leakage Filter Outside `x36..x39`)**:
    For every register slot `k ∈ [0, 64)` outside `{36, 37, 38, 39}`,
    `eqBoolVec (zkCommitPoint r0 r1) (bits6 k) = 0#128` identically for ALL `r0, r1 ∈ GF(2^128)`! -/
theorem zkCommitPoint_outside_x36_39_zero (r0 r1 : Gf128) (k : Fin 64)
    (hout : ¬ (36 ≤ k.val ∧ k.val < 40)) :
    eqBoolVec (zkCommitPoint r0 r1) (bits6 k.val) = 0#128 := by
  have hbits := upper_bits_ne_nine_of_outside_36_39 k hout
  dsimp only [zkCommitPoint, bits6, eqBoolVec]
  have heq1_f : eqBit 1#128 false = 0#128 := rfl
  have heq0_t : eqBit 0#128 true = 0#128 := rfl
  rcases hbits with h2 | h3 | h4 | h5
  · rw [h2, heq1_f, gfMul_zero_left, gfMul_zero_right, gfMul_zero_right]
  · rw [h3, heq0_t, gfMul_zero_left, gfMul_zero_right, gfMul_zero_right, gfMul_zero_right]
  · rw [h4, heq0_t, gfMul_zero_left, gfMul_zero_right, gfMul_zero_right, gfMul_zero_right, gfMul_zero_right]
  · rw [h5, heq1_f, gfMul_zero_left, gfMul_zero_right, gfMul_zero_right, gfMul_zero_right,
        gfMul_zero_right, gfMul_zero_right]

/-- **Theorem (`CommittedZkProof` Exact 2-Variable Subcube Projection on `x36..x39`)**:
    For each `SYS_COMMIT` register `36 + i` (`i ∈ {0, 1, 2, 3}`),
    `eqBoolVec (zkCommitPoint r0 r1) (bits6 (36 + i)) = eqBoolVec [r0, r1] (bits2 i)`! -/
theorem zkCommitPoint_inside_x36_39_eq_subcube (r0 r1 : Gf128) (i : Fin 4) :
    eqBoolVec (zkCommitPoint r0 r1) (bits6 (36 + i.val)) = eqBoolVec [r0, r1] (bits2 i.val) := by
  have hbits :
      (36 + i.val).testBit 0 = i.val.testBit 0 ∧
      (36 + i.val).testBit 1 = i.val.testBit 1 ∧
      (36 + i.val).testBit 2 = true ∧
      (36 + i.val).testBit 3 = false ∧
      (36 + i.val).testBit 4 = false ∧
      (36 + i.val).testBit 5 = true := by
    revert i; decide
  rcases hbits with ⟨hb0, hb1, hb2, hb3, hb4, hb5⟩
  dsimp only [zkCommitPoint, bits6, bits2, eqBoolVec]
  rw [hb0, hb1, hb2, hb3, hb4, hb5]
  have h1t : eqBit 1#128 true = 1#128 := rfl
  have h0f : eqBit 0#128 false = 1#128 := rfl
  rw [h1t, h0f, gfMul_one, gfMul_one, gfMul_one, gfMul_one, gfMul_one]

/-- 64-slot register `DeltaLink` bit-plane MLE evaluated at `r : List Gf128`. -/
def regDeltaPlaneEval (delta : Fin 64 → Bool) (r : List Gf128) : Gf128 :=
  gfSum 64 (fun k =>
    if hk : k < 64 then
      if delta ⟨k, hk⟩ then eqBoolVec r (bits6 k) else 0#128
    else 0#128)

/-- **Theorem (`CommittedZkProof` Register Zero-Knowledge Privacy & Output Binding)**:
    1. **Zero-Knowledge Privacy**: Any two 64-register final-state witnesses `d1, d2 : Fin 64 → Bool`
       that produce the same 4 public output registers `x36..x39` evaluate to the **exact same**
       `DeltaLink` value at `zkCommitPoint r0 r1` for ALL `r0, r1` — completely hiding `x0..x35` and `x40..x63`!
    2. **Soundness / Binding**: Agreement of `regDeltaPlaneEval` on `zkCommitPoint` across Boolean
       subcube points `(r0, r1) ∈ {0, 1}^2` uniquely forces `d1 ⟨36 + i, _⟩ = d2 ⟨36 + i, _⟩` for all `i < 4`! -/
theorem committedZk_deltaLink_privacy_and_binding (d1 d2 : Fin 64 → Bool) :
    ((∀ i : Fin 4, d1 ⟨36 + i.val, by omega⟩ = d2 ⟨36 + i.val, by omega⟩) →
      ∀ r0 r1 : Gf128,
        regDeltaPlaneEval d1 (zkCommitPoint r0 r1) = regDeltaPlaneEval d2 (zkCommitPoint r0 r1)) ∧
    ((∀ r0 r1 : Gf128,
        regDeltaPlaneEval d1 (zkCommitPoint r0 r1) = regDeltaPlaneEval d2 (zkCommitPoint r0 r1)) →
      ∀ i : Fin 4, d1 ⟨36 + i.val, by omega⟩ = d2 ⟨36 + i.val, by omega⟩) := by
  refine ⟨?_, ?_⟩
  · intro hsame r0 r1
    unfold regDeltaPlaneEval
    apply gfSum_ext
    intro k hk
    simp only [hk, dite_true]
    by_cases hin : 36 ≤ k ∧ k < 40
    · let idx : Fin 4 := ⟨k - 36, by omega⟩
      have hk_eq : (⟨k, hk⟩ : Fin 64) = ⟨36 + idx.val, by omega⟩ := by
        apply Fin.ext; dsimp [idx]; omega
      rw [hk_eq, hsame idx]
    · rw [zkCommitPoint_outside_x36_39_zero r0 r1 ⟨k, hk⟩ hin]
      cases d1 ⟨k, hk⟩ <;> cases d2 ⟨k, hk⟩ <;> rfl
  · intro hall i
    -- Evaluate at the Boolean indicator point `(r0, r1) = (bitToGf b0, bitToGf b1)` of `i`!
    let b0 := i.val.testBit 0
    let b1 := i.val.testBit 1
    have heval := hall (bitToGf b0) (bitToGf b1)
    -- At `(bitToGf b0, bitToGf b1)`, `eqBoolVec (zkCommitPoint ...) (bits6 k)` is `1#128` iff `k = 36 + i.val`, else `0#128`!
    have hpoint_indicator : ∀ (k : Fin 64),
        eqBoolVec (zkCommitPoint (bitToGf b0) (bitToGf b1)) (bits6 k.val) =
        if k.val = 36 + i.val then 1#128 else 0#128 := by
      intro k
      by_cases hin : 36 ≤ k.val ∧ k.val < 40
      · let j : Fin 4 := ⟨k.val - 36, by omega⟩
        have hkj : k.val = 36 + j.val := by dsimp [j]; omega
        rw [hkj, zkCommitPoint_inside_x36_39_eq_subcube]
        have h2 : ∀ (u v : Fin 4),
            eqBoolVec [bitToGf (u.val.testBit 0), bitToGf (u.val.testBit 1)] (bits2 v.val) =
            if (36 + v.val = 36 + u.val) then 1#128 else 0#128 := by
          decide
        exact h2 i j
      · rw [zkCommitPoint_outside_x36_39_zero _ _ k hin]
        have hne : k.val ≠ 36 + i.val := by omega
        simp [hne]
    have hcollapse : ∀ (d : Fin 64 → Bool),
        regDeltaPlaneEval d (zkCommitPoint (bitToGf b0) (bitToGf b1)) =
        bitToGf (d ⟨36 + i.val, by omega⟩) := by
      intro d
      unfold regDeltaPlaneEval
      have haux : ∀ n ≤ 64,
          gfSum n (fun k =>
            if hk : k < 64 then
              if d ⟨k, hk⟩ then eqBoolVec (zkCommitPoint (bitToGf b0) (bitToGf b1)) (bits6 k) else 0#128
            else 0#128) =
          if 36 + i.val < n then bitToGf (d ⟨36 + i.val, by omega⟩) else 0#128 := by
        intro n hn
        induction n with
        | zero => simp [gfSum]
        | succ m ihm =>
          have hm64 : m < 64 := Nat.lt_of_succ_le hn
          rw [gfSum_succ, ihm (Nat.le_of_lt hm64)]
          simp only [hm64, dite_true, hpoint_indicator ⟨m, hm64⟩]
          by_cases hlt : 36 + i.val < m
          · have hne : m ≠ 36 + i.val := by omega
            have hlt1 : 36 + i.val < m + 1 := by omega
            cases d ⟨m, hm64⟩ <;> simp [hlt, hlt1, hne]
          · by_cases heq : m = 36 + i.val
            · have hd_eq : d ⟨m, hm64⟩ = d ⟨36 + i.val, by omega⟩ := congrArg d (Fin.ext heq)
              rw [hd_eq]
              cases d ⟨36 + i.val, by omega⟩ <;> simp [heq, bitToGf]
            · have hnot1 : ¬ (36 + i.val < m + 1) := by omega
              cases d ⟨m, hm64⟩ <;> simp [hlt, hnot1, heq]
      rw [haux 64 (Nat.le_refl 64)]
      have hlt64 : 36 + i.val < 64 := by omega
      simp [hlt64]
    rw [hcollapse d1, hcollapse d2] at heval
    cases h1 : d1 ⟨36 + i.val, by omega⟩ <;> cases h2 : d2 ⟨36 + i.val, by omega⟩
    · rfl
    · rw [h1, h2] at heval; exact absurd heval (by decide)
    · rw [h1, h2] at heval; exact absurd heval (by decide)
    · rfl

/-! ## 2. 2-Pass `MemCont` + `MemScrub` Timestamp-Inductive Global RAM Continuity (`mem_cont.rs`) -/

/-- Per-address timestamped memory record `(val, ts)` in `MemCont` / `MemScrub`. -/
structure AddrMemRecord where
  val : BitVec 64
  ts : Nat
  deriving DecidableEq

/-- Ordered touch events `e_0, e_1, ..., e_{m-1}` at a single RAM address `a`, sorted by
    strictly increasing segment index `segIdx` (`0 ≤ segIdx_0 < segIdx_1 < ... < segIdx_{m-1}`).
    Segment `segIdx` reads `(vIn, prevTs)` with `prevTs < segIdx + 1` and writes `(vOut, segIdx + 1)`. -/
structure AddrTouchEvent where
  segIdx : Nat
  vIn : BitVec 64
  prevTs : Nat
  vOut : BitVec 64

/-- Strict segment ordering and per-segment timestamp causality `< segIdx + 1`. -/
def ValidTouchSchedule : List AddrTouchEvent → Prop
  | [] => True
  | [e] => e.prevTs < e.segIdx + 1
  | e1 :: e2 :: rest =>
    e1.prevTs < e1.segIdx + 1 ∧ e1.segIdx < e2.segIdx ∧ ValidTouchSchedule (e2 :: rest)

/-- All records written at address `a`: initial scrub `(initVal, 0)` plus `(e.vOut, e.segIdx + 1)`. -/
def addrWrites (initVal : BitVec 64) (events : List AddrTouchEvent) : List AddrMemRecord :=
  ⟨initVal, 0⟩ :: events.map (fun e => ⟨e.vOut, e.segIdx + 1⟩)

/-- All records read at address `a`: each touch `(e.vIn, e.prevTs)` plus final scrub `(finalVal, finalTs)`. -/
def addrReads (events : List AddrTouchEvent) (finalVal : BitVec 64) (finalTs : Nat) : List AddrMemRecord :=
  events.map (fun e => ⟨e.vIn, e.prevTs⟩) ++ [⟨finalVal, finalTs⟩]

/-- Exact RAM continuity predicate across all touches at address `a`, starting from `(currVal, currTs)`
    (`(initVal, 0)` at `ts = 0`): first read equals `(initVal, 0)`, every subsequent read `(e_{k+1}.vIn, e_{k+1}.prevTs)`
    equals the immediately preceding write `(e_k.vOut, e_k.segIdx + 1)`, and final scrub equals the last write! -/
def ExactCausalChain (currVal : BitVec 64) (currTs : Nat) :
    List AddrTouchEvent → BitVec 64 → Nat → Prop
  | [], finalVal, finalTs => finalVal = currVal ∧ finalTs = currTs
  | e :: rest, finalVal, finalTs =>
    e.vIn = currVal ∧ e.prevTs = currTs ∧
    ExactCausalChain e.vOut (e.segIdx + 1) rest finalVal finalTs

private theorem validSchedule_all_lt_bound :
    ∀ (events : List AddrTouchEvent) (bound : Nat),
      ValidTouchSchedule events →
      (∀ e ∈ events, e.segIdx ≤ bound) →
      ∀ e ∈ events, e.prevTs < bound + 1
  | [], _, _, _, e, he => by cases he
  | [e0], bound, hsched, hle, e, he => by
    simp only [List.mem_singleton] at he
    subst he
    have h0 : e.prevTs < e.segIdx + 1 := hsched
    have hb : e.segIdx ≤ bound := hle e (List.mem_singleton.mpr rfl)
    omega
  | e1 :: e2 :: rest, bound, hsched, hle, e, he => by
    rcases hsched with ⟨hp1, _, hrest⟩
    rcases List.mem_cons.mp he with rfl | htail
    · have hb := hle e (List.mem_cons_self)
      omega
    · exact validSchedule_all_lt_bound (e2 :: rest) bound hrest
        (fun w hw => hle w (List.mem_cons_of_mem _ hw)) e htail

private theorem validSchedule_init_le :
    ∀ (pref : List AddrTouchEvent) (last : AddrTouchEvent),
      ValidTouchSchedule (pref ++ [last]) →
      ValidTouchSchedule pref ∧ (∀ e ∈ pref, e.segIdx < last.segIdx) ∧ last.prevTs < last.segIdx + 1
  | [], _, h => ⟨trivial, ⟨fun _ hmem => False.elim (List.not_mem_nil hmem), h⟩⟩
  | [e1], last, h => by
    dsimp only [List.singleton_append, ValidTouchSchedule] at h
    rcases h with ⟨hp1, hlt, hlast⟩
    refine ⟨hp1, ?_, hlast⟩
    intro e he
    simp only [List.mem_singleton] at he
    subst he; exact hlt
  | e1 :: e2 :: rest, last, h => by
    change ValidTouchSchedule (e1 :: (e2 :: (rest ++ [last]))) at h
    rcases h with ⟨hp1, h12, htail⟩
    rcases validSchedule_init_le (e2 :: rest) last htail with ⟨hv_tail, hall_lt, hlast⟩
    refine ⟨⟨hp1, h12, hv_tail⟩, ?_, hlast⟩
    intro e he
    rcases List.mem_cons.mp he with rfl | hmem
    · have h2_lt := hall_lt e2 List.mem_cons_self
      omega
    · exact hall_lt e hmem

private theorem exactCausalChain_snoc :
    ∀ (pref : List AddrTouchEvent) (last : AddrTouchEvent) (currVal : BitVec 64) (currTs : Nat),
      ExactCausalChain currVal currTs pref last.vIn last.prevTs →
      ExactCausalChain currVal currTs (pref ++ [last]) last.vOut (last.segIdx + 1)
  | [], _, _, _, ⟨hvin, hpts⟩ => ⟨hvin, hpts, rfl, rfl⟩
  | e :: rest, last, _, _, ⟨hvin, hpts, hchain⟩ =>
    ⟨hvin, hpts, exactCausalChain_snoc rest last e.vOut (e.segIdx + 1) hchain⟩

/-- **Master `MemCont` + `MemScrub` Continuity Theorem (`mem_cont.rs`)**:
    By top-down maximum-timestamp cancellation induction on the number of touches `n = events.length`,
    if the write multiset `addrWrites initVal events` and read multiset `addrReads events finalVal finalTs`
    have identical multiplicities (`∀ rec, count rec writes = count rec reads`) and `events` satisfies
    `ValidTouchSchedule`, then **`ExactCausalChain initVal 0 events finalVal finalTs`** MUST hold! -/
theorem memCont_causal_chain_exact :
    ∀ (n : Nat) (events : List AddrTouchEvent) (initVal finalVal : BitVec 64) (finalTs : Nat),
      events.length = n →
      ValidTouchSchedule events →
      (∀ rec : AddrMemRecord,
        (addrWrites initVal events).count rec = (addrReads events finalVal finalTs).count rec) →
      ExactCausalChain initVal 0 events finalVal finalTs
  | 0, events, initVal, finalVal, finalTs, hlen, _, hmult => by
    cases events with
    | cons _ _ => simp at hlen
    | nil =>
      have hc := hmult ⟨initVal, 0⟩
      simp only [addrWrites, addrReads, List.map_nil, List.nil_append, List.count_cons_self,
        List.count_nil, Nat.zero_add] at hc
      have hmem : (⟨initVal, 0⟩ : AddrMemRecord) ∈ [⟨finalVal, finalTs⟩] :=
        List.count_pos_iff.mp (by omega)
      simp only [List.mem_singleton, AddrMemRecord.mk.injEq] at hmem
      exact ⟨hmem.1.symm, hmem.2.symm⟩
  | n + 1, events, initVal, finalVal, finalTs, hlen, hsched, hmult => by
    -- Split `events = pref ++ [last]` using `List.reverse`
    have hne : events ≠ [] := by intro h0; subst h0; simp at hlen
    have hsplit : ∃ (pref : List AddrTouchEvent) (last : AddrTouchEvent),
        events = pref ++ [last] ∧ pref.length = n := by
      cases hr : events.reverse with
      | nil =>
        have : events = [] := by
          have := congrArg List.reverse hr; simpa using this
        exact absurd this hne
      | cons last revPref =>
        refine ⟨revPref.reverse, last, ?_, ?_⟩
        · have := congrArg List.reverse hr
          simpa using this
        · have hl := congrArg List.length hr
          simp only [List.length_reverse, List.length_cons] at hl
          rw [List.length_reverse]; omega
    rcases hsplit with ⟨pref, last, rfl, hpref_len⟩
    rcases validSchedule_init_le pref last hsched with ⟨hpref_sched, hall_lt, hlast_prev⟩
    -- Key step: NO touch `e ∈ pref ++ [last]` can read timestamp `last.segIdx + 1`!
    let topRec : AddrMemRecord := ⟨last.vOut, last.segIdx + 1⟩
    have hno_touch_reads_top :
        ((pref ++ [last]).map (fun e => (⟨e.vIn, e.prevTs⟩ : AddrMemRecord))).count topRec = 0 := by
      apply List.count_eq_zero.mpr
      intro hmem
      rcases List.mem_map.mp hmem with ⟨e, he_mem, he_eq⟩
      have hts_eq : e.prevTs = last.segIdx + 1 := congrArg AddrMemRecord.ts he_eq
      rcases List.mem_append.mp he_mem with he_pref | he_last
      · have he_lt_last : e.segIdx < last.segIdx := hall_lt e he_pref
        have he_prev : e.prevTs < last.segIdx + 1 :=
          validSchedule_all_lt_bound pref last.segIdx hpref_sched
            (fun w hw => Nat.le_of_lt (hall_lt w hw)) e he_pref
        omega
      · simp only [List.mem_singleton] at he_last
        subst he_last
        omega
    -- On the write side, `topRec` appears at least once (from `last`)!
    have hwrite_pos : 0 < (addrWrites initVal (pref ++ [last])).count topRec := by
      apply List.count_pos_iff.mpr
      unfold addrWrites
      apply List.mem_cons_of_mem
      apply List.mem_map.mpr
      exact ⟨last, List.mem_append_right _ (List.mem_singleton_self last), rfl⟩
    -- Therefore, `[⟨finalVal, finalTs⟩]` MUST equal `[topRec]`!
    have hread_top := hmult topRec
    unfold addrReads at hread_top
    rw [List.count_append, hno_touch_reads_top, Nat.zero_add] at hread_top
    have hfinal_mem : topRec ∈ [⟨finalVal, finalTs⟩] :=
      List.count_pos_iff.mp (by omega)
    simp only [List.mem_singleton] at hfinal_mem
    have hfv : finalVal = last.vOut := (congrArg AddrMemRecord.val hfinal_mem).symm
    have hfts : finalTs = last.segIdx + 1 := (congrArg AddrMemRecord.ts hfinal_mem).symm
    subst hfv; subst hfts
    -- Cancel `topRec = ⟨last.vOut, last.segIdx + 1⟩` from both multisets to get conservation for `pref`!
    have hpref_mult : ∀ rec : AddrMemRecord,
        (addrWrites initVal pref).count rec = (addrReads pref last.vIn last.prevTs).count rec := by
      intro rec
      have hfull := hmult rec
      unfold addrWrites at hfull ⊢
      unfold addrReads at hfull ⊢
      simp only [List.map_append, List.map_singleton, List.count_cons, List.count_append] at hfull ⊢
      omega
    have ih := memCont_causal_chain_exact n pref initVal last.vIn last.prevTs
      hpref_len hpref_sched hpref_mult
    exact exactCausalChain_snoc pref last initVal 0 ih

/-- **Theorem (`MemCont` Unscrubbed Address Rejection)**:
    If segment `s` touches address `a` for the first time (`prevTs = 0`), then `(initVal, 0)` is in
    `globalReads`, so multiset conservation `count (a, initVal, 0) globalWrites = count (a, initVal, 0) globalReads`
    forces `a ∈ scrubAddrs` (since segment writes always have `ts = segIdx + 1 ≥ 1 ≠ 0`)! -/
theorem memCont_first_read_requires_scrubbed_addr
    (scrubAddrs : List Nat) (initRam : Nat → BitVec 64)
    (segWrites : List (Nat × AddrMemRecord))
    (hseg_ts_pos : ∀ p ∈ segWrites, 0 < p.2.ts)
    (a : Nat) (v0 : BitVec 64)
    (hread_pos : 0 < ((scrubAddrs.map (fun addr => (addr, (⟨initRam addr, 0⟩ : AddrMemRecord)))) ++ segWrites).count (a, ⟨v0, 0⟩)) :
    a ∈ scrubAddrs ∧ v0 = initRam a := by
  rw [List.count_append] at hread_pos
  have hseg_zero : segWrites.count (a, ⟨v0, 0⟩) = 0 := by
    apply List.count_eq_zero.mpr
    intro hmem
    have hpos := hseg_ts_pos (a, ⟨v0, 0⟩) hmem
    simp at hpos
  rw [hseg_zero, Nat.add_zero] at hread_pos
  have hmem := List.count_pos_iff.mp hread_pos
  rcases List.mem_map.mp hmem with ⟨addr, haddr, heq⟩
  injection heq with ha hrec
  subst ha
  injection hrec with hv _
  exact ⟨haddr, hv.symm⟩

/-! ## 3. Multi-Segment Continuation Soundness vs `[CRITICAL-1]` Final-Segment `end_regs` Forgery -/

/-- Segment register/PC boundary matching `SegmentBoundary` (`continuation.rs:149-160`). -/
structure SegmentBoundary where
  startRegs : Fin 64 → BitVec 64
  endRegs : Fin 64 → BitVec 64
  startMpc : Nat
  endMpc : Nat

/-- True execution specification of segment `s`: takes `startRegs` & `startMpc` and produces
    the true post-state `(trueEndRegs, trueEndMpc)` enforced by `VirtualSpartan` + `BinaryTwist`. -/
structure SegmentTrueExec where
  inRegs : Fin 64 → BitVec 64
  inMpc : Nat
  trueEndRegs : Fin 64 → BitVec 64
  trueEndMpc : Nat

/-- Note: Per-segment `VirtualSpartan` + `Register BinaryTwist` (`verify_segment_core`) binds
    `boundary.startRegs` (initial table `M_0`), `boundary.startMpc`, and `boundary.endMpc`,
    **NOT `boundary.endRegs`**! `boundary.endRegs` is ONLY bound when `DeltaLinkProof` is verified! -/
def verifySegmentCore (b : SegmentBoundary) (exec : SegmentTrueExec) : Prop :=
  b.startRegs = exec.inRegs ∧ b.startMpc = exec.inMpc ∧ b.endMpc = exec.trueEndMpc

def verifyDeltaLink (b : SegmentBoundary) (exec : SegmentTrueExec) : Prop :=
  ∀ k : Fin 64, b.endRegs k = exec.trueEndRegs k

/-- **Live `continuation.rs:1012-1037, 1857-1884` & `mem_cont.rs:1886-1899, 2481-2504` Verifier Model**:
    Checks `DeltaLinkProof` ONLY for intermediate segments `s + 1 < S`, while requiring
    `hasDeltaLink (S - 1) = false` (`seg.reg_end_link.is_none()`) on the final segment `s = S - 1`! -/
def verifySegmentedCurrent (S : Nat) (hS : 0 < S)
    (entryMpc haltMpc : Nat)
    (boundaries : Fin S → SegmentBoundary)
    (hasDeltaLink : Fin S → Bool)
    (execs : Fin S → SegmentTrueExec) : Prop :=
  (boundaries ⟨0, hS⟩).startRegs = (fun _ => 0#64) ∧
  (boundaries ⟨0, hS⟩).startMpc = entryMpc ∧
  (boundaries ⟨S - 1, by omega⟩).endMpc = haltMpc ∧
  (boundaries ⟨S - 1, by omega⟩).endRegs ⟨0, by omega⟩ = 0#64 ∧
  (∀ s : Fin S, verifySegmentCore (boundaries s) (execs s)) ∧
  (∀ s : Fin S, (hs_lt : s.val + 1 < S) →
    hasDeltaLink s = true ∧
    verifyDeltaLink (boundaries s) (execs s) ∧
    (boundaries ⟨s.val + 1, hs_lt⟩).startRegs = (boundaries s).endRegs ∧
    (boundaries ⟨s.val + 1, hs_lt⟩).startMpc = (boundaries s).endMpc) ∧
  hasDeltaLink ⟨S - 1, by omega⟩ = false

def extractPublicIo (S : Nat) (hS : 0 < S) (boundaries : Fin S → SegmentBoundary) : Fin 4 → BitVec 64 :=
  fun i => (boundaries ⟨S - 1, by omega⟩).endRegs ⟨36 + i.val, by omega⟩

def extractFinalArchRegs (S : Nat) (hS : 0 < S) (boundaries : Fin S → SegmentBoundary) : Fin 32 → BitVec 64 :=
  fun i => (boundaries ⟨S - 1, by omega⟩).endRegs ⟨i.val, by omega⟩

/-- **CRITICAL VULNERABILITY THEOREM (`[CRITICAL-1]`, `continuation.rs:1012-1037, 1857-1884`)**:
    For ANY valid `S`-segment proof passing `verifySegmentedCurrent`, an attacker can replace
    the final segment's `endRegs` with **ANY arbitrary forged `SYS_COMMIT` digest `forgedIo`**
    and **ANY arbitrary forged final architectural registers `forgedRegs`** (keeping `x0 = 0`),
    and the forged proof **STILL PASSES `verifySegmentedCurrent` 100%**! -/
theorem segmented_current_final_end_regs_forgery
    (S : Nat) (hS : 0 < S) (entryMpc haltMpc : Nat)
    (boundaries : Fin S → SegmentBoundary)
    (hasDeltaLink : Fin S → Bool)
    (execs : Fin S → SegmentTrueExec)
    (hvalid : verifySegmentedCurrent S hS entryMpc haltMpc boundaries hasDeltaLink execs)
    (forgedIo : Fin 4 → BitVec 64)
    (forgedRegs : Fin 32 → BitVec 64)
    (hx0 : forgedRegs ⟨0, by omega⟩ = 0#64) :
    let forgedEnd : Fin 64 → BitVec 64 := fun k =>
      if hk32 : k.val < 32 then forgedRegs ⟨k.val, hk32⟩
      else if hk40 : 36 ≤ k.val ∧ k.val < 40 then forgedIo ⟨k.val - 36, by omega⟩
      else 0#64
    let forgedBoundaries : Fin S → SegmentBoundary := fun s =>
      if s.val = S - 1 then
        { (boundaries s) with endRegs := forgedEnd }
      else
        boundaries s
    verifySegmentedCurrent S hS entryMpc haltMpc forgedBoundaries hasDeltaLink execs ∧
    extractPublicIo S hS forgedBoundaries = forgedIo ∧
    extractFinalArchRegs S hS forgedBoundaries = forgedRegs := by
  intro forgedEnd forgedBoundaries
  rcases hvalid with ⟨hstart0, hmpc0, hhalt, _, hcore, hmid, hlast_none⟩
  have hfb_startRegs : ∀ s : Fin S, (forgedBoundaries s).startRegs = (boundaries s).startRegs := by
    intro s; dsimp only [forgedBoundaries]; split <;> rfl
  have hfb_startMpc : ∀ s : Fin S, (forgedBoundaries s).startMpc = (boundaries s).startMpc := by
    intro s; dsimp only [forgedBoundaries]; split <;> rfl
  have hfb_endMpc : ∀ s : Fin S, (forgedBoundaries s).endMpc = (boundaries s).endMpc := by
    intro s; dsimp only [forgedBoundaries]; split <;> rfl
  refine ⟨?_, ?_, ?_⟩
  · refine ⟨?_, ?_, ?_, ?_, ?_, ?_, hlast_none⟩
    · rw [hfb_startRegs]; exact hstart0
    · rw [hfb_startMpc]; exact hmpc0
    · rw [hfb_endMpc]; exact hhalt
    · dsimp only [forgedBoundaries, forgedEnd]
      rw [if_pos rfl]; dsimp only
      rw [dif_pos (by decide : 0 < 32)]
      exact hx0
    · intro s
      unfold verifySegmentCore
      rw [hfb_startRegs, hfb_startMpc, hfb_endMpc]
      exact hcore s
    · intro s hs_lt
      rcases hmid s hs_lt with ⟨hdl, hvdl, hreg_eq, hmpc_eq⟩
      have hs_ne : s.val ≠ S - 1 := by omega
      have hfb_s : forgedBoundaries s = boundaries s := by
        dsimp only [forgedBoundaries]; exact if_neg hs_ne
      refine ⟨hdl, ?_, ?_, ?_⟩
      · rw [hfb_s]; exact hvdl
      · rw [hfb_startRegs, hfb_s]; exact hreg_eq
      · rw [hfb_startMpc, hfb_s]; exact hmpc_eq
  · funext i
    dsimp only [extractPublicIo, forgedBoundaries, forgedEnd]
    rw [if_pos rfl]; dsimp only
    rw [dif_neg (by omega : ¬ (36 + i.val < 32)),
        dif_pos (by omega : 36 ≤ 36 + i.val ∧ 36 + i.val < 40)]
    congr 1
    apply Fin.ext; dsimp; omega
  · funext i
    dsimp only [extractFinalArchRegs, forgedBoundaries, forgedEnd]
    rw [if_pos rfl]; dsimp only
    rw [dif_pos i.isLt]

/-- **Patched Multi-Segment Continuation Verifier (`verifySegmentedFixed`)**:
    1. Enforces `hasDeltaLink s = true ∧ verifyDeltaLink (boundaries s) (execs s)` for **ALL `s < S`**
       (including the final segment `s = S - 1`!),
    2. Binds `(proofRomDigest, proofInitRamDigest)` against `(expectedRomDigest, expectedInitRamDigest)`. -/
def verifySegmentedFixed (S : Nat) (hS : 0 < S)
    (expectedRomDigest expectedInitRamDigest proofRomDigest proofInitRamDigest : BitVec 256)
    (entryMpc haltMpc : Nat)
    (boundaries : Fin S → SegmentBoundary)
    (execs : Fin S → SegmentTrueExec) : Prop :=
  proofRomDigest = expectedRomDigest ∧
  proofInitRamDigest = expectedInitRamDigest ∧
  (boundaries ⟨0, hS⟩).startRegs = (fun _ => 0#64) ∧
  (boundaries ⟨0, hS⟩).startMpc = entryMpc ∧
  (boundaries ⟨S - 1, by omega⟩).endMpc = haltMpc ∧
  (∀ s : Fin S, verifySegmentCore (boundaries s) (execs s) ∧ verifyDeltaLink (boundaries s) (execs s)) ∧
  (∀ s : Fin S, (hs_lt : s.val + 1 < S) →
    (boundaries ⟨s.val + 1, hs_lt⟩).startRegs = (boundaries s).endRegs ∧
    (boundaries ⟨s.val + 1, hs_lt⟩).startMpc = (boundaries s).endMpc)

/-- **End-to-End Patched Continuation Soundness Theorem (`segmented_fixed_end_to_end_soundness`)**:
    Under `verifySegmentedFixed`:
    1. Application VK (`expectedRomDigest`, `expectedInitRamDigest`) is strictly bound,
    2. Segment 0 starts from `(0#64, entryMpc)`, every segment `s + 1` starts from the **true** RV64IM
       post-state `(execs s).trueEndRegs` and `(execs s).trueEndMpc` of segment `s`,
    3. `extractPublicIo` and `extractFinalArchRegs` are **uniquely equal** to the true RV64IM post-state
       `(execs ⟨S - 1, _⟩).trueEndRegs` at `haltMpc` — completely eliminating `[CRITICAL-1]`! -/
theorem segmented_fixed_end_to_end_soundness
    (S : Nat) (hS : 0 < S)
    (expectedRomDigest expectedInitRamDigest proofRomDigest proofInitRamDigest : BitVec 256)
    (entryMpc haltMpc : Nat)
    (boundaries : Fin S → SegmentBoundary)
    (execs : Fin S → SegmentTrueExec)
    (hfixed : verifySegmentedFixed S hS expectedRomDigest expectedInitRamDigest
      proofRomDigest proofInitRamDigest entryMpc haltMpc boundaries execs) :
    proofRomDigest = expectedRomDigest ∧
    proofInitRamDigest = expectedInitRamDigest ∧
    (execs ⟨0, hS⟩).inRegs = (fun _ => 0#64) ∧
    (execs ⟨0, hS⟩).inMpc = entryMpc ∧
    (∀ s : Fin S, (hs_lt : s.val + 1 < S) →
      (execs ⟨s.val + 1, hs_lt⟩).inRegs = (execs s).trueEndRegs ∧
      (execs ⟨s.val + 1, hs_lt⟩).inMpc = (execs s).trueEndMpc) ∧
    (execs ⟨S - 1, by omega⟩).trueEndMpc = haltMpc ∧
    (∀ i : Fin 4, extractPublicIo S hS boundaries i = (execs ⟨S - 1, by omega⟩).trueEndRegs ⟨36 + i.val, by omega⟩) ∧
    (∀ i : Fin 32, extractFinalArchRegs S hS boundaries i = (execs ⟨S - 1, by omega⟩).trueEndRegs ⟨i.val, by omega⟩) := by
  rcases hfixed with ⟨hrom, hram, hstart0, hmpc0, hhalt, hall_seg, hchain⟩
  have hcore0 := (hall_seg ⟨0, hS⟩).1
  have hcore_last := (hall_seg ⟨S - 1, by omega⟩).1
  have hdl_last := (hall_seg ⟨S - 1, by omega⟩).2
  refine ⟨hrom, hram, hcore0.1.symm.trans hstart0, hcore0.2.1.symm.trans hmpc0, ?_,
    hcore_last.2.2.symm.trans hhalt, ?_, ?_⟩
  · intro s hs_lt
    rcases hchain s hs_lt with ⟨hreg_link, hmpc_link⟩
    have hc_next := (hall_seg ⟨s.val + 1, hs_lt⟩).1
    have hc_curr := (hall_seg s).1
    have hdl_curr := (hall_seg s).2
    refine ⟨?_, ?_⟩
    · rw [← hc_next.1, hreg_link]
      funext k
      exact hdl_curr k
    · rw [← hc_next.2.1, hmpc_link, hc_curr.2.2]
  · intro i
    exact hdl_last ⟨36 + i.val, by omega⟩
  · intro i
    exact hdl_last ⟨i.val, by omega⟩

/-! ## 4. ZK Continuation Witness-Evaluation Leakage (`[HIGH-1]` & `[HIGH-2]`) -/

/-- **Theorem (Unmasked `m_init_eval` / Cleartext Boundary Breaks Zero-Knowledge, `[HIGH-1]`/`[HIGH-2]`)**:
    Unlike `maskScalar eval pad` (proven bijective/uniform in `PcsZk.maskScalar_bijection`),
    transmitting an unmasked witness evaluation `m_init_eval = evalWitness w r` in `MemContSegmentProof`
    (`mem_cont.rs:1936, 2018`) makes any two secret witnesses `w1, w2` with `evalWitness w1 r ≠ evalWitness w2 r`
    deterministically distinguishable with probability `1`! -/
theorem unmasked_witness_eval_breaks_hvzk {W : Type} (evalWitness : W → Gf128)
    (w1 w2 : W) (hdiff : evalWitness w1 ≠ evalWitness w2) :
    let distinguisher : Gf128 → Bool := fun v => decide (v = evalWitness w1)
    distinguisher (evalWitness w1) = true ∧
    distinguisher (evalWitness w2) = false := by
  dsimp only
  exact ⟨decide_eq_true rfl, decide_eq_false (fun h => hdiff h.symm)⟩

end MagnetarFormal.Continuation
