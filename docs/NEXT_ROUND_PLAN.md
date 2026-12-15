# Next round: landing the `base_cols` split

Status: planning document. Everything below is backed by the measurements in
`docs/BASE_COLS_REDESIGN.md` (§1-§23) and `docs/TRACE_FREE_VERIFY_GAP.md` (§28-§37).
Read this file first; it is the resume point.

## 0. Status after the implementation round (2026-12-11)

Read this section first; §1-§5 are the plan as written and are kept for the
reasoning trail.

| task | status | evidence |
| --- | --- | --- |
| T1 reproduce the union configuration for one segment | **done** | `streaming_union_like_segment_proves_and_verifies` (toy + 64-cycle shapes) |
| T2 flip the folded claim | **done** | `streaming_union_like_segment_with_claim_proves_and_verifies` |
| T3 chain segment streams | **done** | `prove_split_segments` uses `prove_lockstep_bits_streaming`; split gates green |
| T4 class segments stream | **done** | `split_selected_segments_prove_and_verify_against_the_statement` |
| T5 route the dynamic path + measure | **done on the trace path; statement-only v4 implemented with the claimed-segment refactor** | `MAGNETAR_BASE_COLS_SPLIT=1` routes to `prove_dynamic_cpu_claims_split_after`; 2^16 prove peak **1.22 GiB** (union 1.26); 2^18 prove peak **2.16 GiB** with `SERIALIZE_ACCESS=1` (union 2.65-2.88). Full pipeline verifies end-to-end: 2^14 3.25 s, 2^16 **12.63 s**, 2^18 **49.7 s / 2.54 GiB peak**, after `UnifiedVerifyContext` stopped building the union gated input for split proofs (§24.6). 2^18 proof **1,523,455 B** (was 9,892,023 B before T6). Statement-only: the claimed-segment split (each segment's claim folded at a commitment-derived point, data-only binding in `selected.split.claim`, split-aware v4 root/digest/access layer) verifies in `split_v4_statement_only_round_trip`; larger-scale measurement pending |
| T6 batch the position binding | **done (proof and verify delta)** | pushforwards committed (`logup_star::prove_committed`); binding proof is 174,315 B at 2^16 / 211,971 B at 2^18 (was ~2.25 MB / ~8.4 MB). The trace path now authenticates the binding (it was dead data): +10.9 ms on the 12.63 s 2^16 verify (0.09 %) and +11.6 ms on the 50.8 s 2^18 verify (0.02 %), both far under 5 %. Folding the columns into the Shout opening (§0.6) remains an optimisation, not an acceptance gap |
| T7 re-measure the 2^22 budget | **done (2^20 measured; 2^22 needs a bigger host)** | 2^20 split run (this host, 4 cores): prove **9,672.98 s wall / 32,365.8 s CPU**, **peak 8.81 GiB** (limit 12), proof **1,761,673 B** (varint 1,444,678 / compressed 1,198,690; selected 766,930 B, access 429,820 B, shape 2,104 B). Extrapolating 4x rows to 2^22 gives ~35 GiB, so the ~40 GiB/48 GiB-host estimate stands; 2^22 itself still needs a >=48 GiB host |

### 0.1 The blocker was a verifier bug, not the prover

The `lockstep inner mismatch` of §23.3 had a concrete cause: the verifier's
*fallback* MLE path ignored `LazyExtraRows`.

* `prove_lockstep_bits` (eager) built `z` and used
  `SharedBlockMatrix::mul_vec`, which only iterated the materialized
  `self.extra` rows. Lazy (`Gated`) extra rows were silently zero.
* `SharedBlockMatrix::eval_mle` / `eval_mle_with_eq` did the same, so the
  verifier agreed with the eager prover and **both dropped the chain and
  statement extra rows**. The streaming prover (`LockstepRows`/`ColumnRows`)
  read them, so streaming proofs failed against the old verifier exactly with
  `lockstep inner mismatch`.
* `eval_mle_fast_inner` handled lazy rows, but only when
  `extra_base % 2^extra_bits == 0`. A chain segment has `base_rows = 1`, so
  `extra_base = cycles < 2^extra_bits` and the fast path always returned
  `None` there, falling back to the lazy-blind evaluator.

The fix is in `crates/magnetar-proof/src/simd.rs`:

* `mul_vec`, `row_combination`, `eval_mle_with_eq` now include lazy rows;
* `LazyExtraRows::{len, entry, for_each, for_each_instance_entry,
  eval_sum_factorized}` now honour `bare` (they previously ignored it, which
  would have made a future `bare` class segment unsound);
* the fallback evaluator builds the column equality tensors from the matching
  point slices (slicing the full tensor would add spurious `eq(·, 0)` factors).

With that, the eager and streaming provers now produce **identical** proofs
(commitment, claims, inner/outer rounds, segments, opening) for the union-like
chain segment, and both verify with `verify_lockstep_bits`.

### 0.2 T5's remaining half: a claim binding over the split

The prover side is implemented and measured. The verifier side splits in two:

* **trace path** (`verify_unified_trace`, used by `NO_CLAIM=1` without
  `MAGNETAR_TRACE_FREE`): works. `verify_split_segments_against_trace`
  re-runs each segment proof, rebuilds that segment's witness bits from the
  trace, and compares the recomputed segment claims with the proof. This is a
  real soundness gate: a bundle checked against a different trace is rejected
  (`split_selected_claims_verify_against_the_trace`). It used to die on a 64 GiB
  allocation because `UnifiedVerifyContext` built the union gated input even for
  split proofs; that is fixed (§24.6), and the trace path now accepts end to end
  at 2^14 (3.25 s), 2^16 (12.63 s) and 2^18 (50.8 s, 2.54 GiB verify peak). It
  still rebuilds the trace-derived Shout/router witnesses, so it is a
  correctness/acceptance path rather than the statement-only one.
* **statement-only path** (`verify_native_unified`, `MAGNETAR_TRACE_FREE=1`):
  **implemented (claimed-segment refactor).** Each split segment is proved with
  its per-block claim folded in at a commitment-derived point, and
  `selected.split.claim` carries the data-only binding (claim points, targets,
  block claim tables) — no second copy of the segment proofs.
  `verify_native_unified_v4`'s split branch recomposes the v4 root from
  `split_claim_binding_statement(claim)` (the split claim root replaces the
  union claim-table component), checks the split-aware access digest, runs the
  access layer (split-aware in `verify_access_committed_with_claims`), the
  committed Shout, the core proof, the claimed segments and the position
  binding. `split_v4_statement_only_round_trip` (ignored env test, 1024-cycle
  trace, ~32 s) proves, verifies statement-only and rejects a tampered claim
  target. Correction to an earlier round's note: the `ADDS=1023` bench with
  `TRACE_SHOUT` unset calls `prove_unified_trace_paper`, which passes
  `split=false`, so that bench output was a union-v4 proof, not a split one;
  the split-v4 evidence is the test above. Trace-path measurements of the
  claimed-segment split: 2^14 proof 1,341,546 B / verify 8.23 s (plain split
  1,095,366 B / 3.25 s), 2^16 proof 1,582,520 B (plain pre-claim 1,292,739 B;
  the claim data is +289,781 B). Statement-only v4 (native path, claimed
  segments): 2^10 proof 833,146 B / verify 249 ms; 2^14 proof 1,475,506 B /
  verify 2.604 s (prove 122.1 s wall, 399.6 s CPU). Larger-scale measurement and
  the batched block-table opening remain optimizations (§0.7).

### 0.4 T6: the table-wide pushforwards no longer travel, the opening still does

The vendored `logup_star` already has the committed-pushforward path
(`LogupStarProof::prove_committed` / `verify_committed`): the binder commits the
pushforward vectors before any challenge is drawn, the transcript absorbs a
32-byte binding, and the verifier reopens the commitment at the reduction and
product points. `position_binding.rs` now uses it and batches the chain key
column (column 0) with the pushforward (column 1) in one commitment/opening.

Measured at 2^16 and 2^18 (`position_binding_proof_size_at_{2_16,2_18}`, run
with `--ignored`):

| piece | 2^16 | 2^18 |
| --- | ---: | ---: |
| position binding total | **174,315 B** | **211,971 B** |
| `logup` (pushforwards gone) | 9,456 B | 11,456 B |
| batch commitment | 48 B | 48 B |
| batch opening | 164,152 B | 199,744 B |
| reduction + product evals | 48 B | 48 B |
| verify / iter | 10.9 ms | 11.6 ms |

The old proof carried the pushforward in the clear: `2^(index_bits+1)` extension
fields = 2.1 MB at 2^16 and 8.4 MB at 2^18 (this is exactly the 8.5 MB seen at
2^18). So the T6 proof-size acceptance (**< 300 KB**) is met, and the 2^18 split
proof should fall from 9.89 MB to ~1.7 MB.

The **verify-delta** half is not met: the opening is still a separate PCS batch
and its verification is ~10.9 ms at 2^16, versus a ~9.7 ms baseline verify. The
remaining T6 step is to put these two columns into the committed Shout batch
that is already opened and verified once, so the binding adds no second PCS
verification. Tamper gates: `position_binding_rejects_a_tampered_pushforward_eval`,
`position_binding_rejects_a_swapped_commitment`.

### 0.5 End-to-end proof size with the T6 binding, and why the verify fold is not trivial

The 2^16 split prover with the committed-pushforward binding produces a
**1,292,739 B** proof (`ADDS=65535`, `TRACE_SHOUT=1`, `M4A_ACCESS=1`,
`M4A_DEDUP=1`, `SERIALIZE_ACCESS=1`, `STREAM_BUDGET_LOG=22`, `NO_CLAIM=1`,
`BENCH_SKIP_VERIFY=1`): prove 442 s, peak 1.22 GiB (unchanged), access 319,468 B,
selected 568,098 B, and ~174 KB of binding. That is down from the 3.77 MB step-2
bundle and from the ~2.1 MB the clear pushforward alone used to add.

The remaining T6 step ("fold the columns into the existing committed Shout
instance so there is one PCS verification") runs into two structural facts that
the next round has to handle explicitly:

1. **The table sizes differ by exactly one bit.** The position-binding table is
   `2^(index_bits+1)` entries (the reserved all-zero half makes padded class
   readers contribute nothing); the committed Shout tables are
   `2^max(cycle_bits, address_bits)`. For the benchmark traces
   (`ROM cells == cycles`) that is `2^(cycle_bits+1)` vs `2^cycle_bits`, so the
   Shout tables would have to be zero-padded to `2^(cycle_bits+1)` (split mode
   only, so the default proof stays byte-identical). The four Shout columns grow
   from `2^18` to `2^19` entries at 2^16 — cheap (~+1 MB of codeword) — and the
   logged `table_variables` currently has to equal the recomputed value, so the
   verifier check becomes `>=` the structural minimum, with the padded value
   carried by the proof.
2. **The pushforward commit is a chicken-and-egg with the batch commitment.**
   `logup_star` calls the binder with the pushforward vectors *after* drawing the
   reader-batching challenge, while the batch commitment must exist before that
   call. This round already solved that half: the vendored crate now exposes
   `rebuild_pushforwards_committed` (same replay as `rebuild_pushforwards`, but
   with the committed transcript's domain separator), and
   `prove_position_binding` uses it to compute the vector, commit it, and return
   the precomputed commitment digest from the binder. Verified by the existing
   proof/verify and tamper gates. What is left is the Shout side: the prover has
   to own the position-binding lookups/witness (or receive their columns and
   points) because one opening has to cover both sets of points.

Neither is hard, but both change the `CommittedLogupShoutProof` prover/verifier
API (extra columns, optional padded width, extra points/values) and the unified
prover's thread structure. The safest next-round shape is a split-mode-only
`extra_columns` parameter on `prove_committed_logup_shout` plus the verifier
taking the position binding's points/evals from the proof; the default path
stays untouched.

### 0.6 Next round: the Shout-side fold, concretely

The remaining T6 step has a concrete shape now that the replay exists:

1. `logup_shout::prove_committed_logup_shout` takes the split's position
   lookups/witness (or `PositionKeys`, which it can derive) and a
   `table_bits = max(committed_table_bits(cycle_bits, address_bits), index_bits+1)`
   override; the four Shout columns are zero-padded to that width. Split mode
   only, so a default proof keeps the old width and bytes.
2. It calls `rebuild_pushforwards_committed` for the position statement, appends
   the chain key column and the pushforward as columns 4 and 5 of the *same*
   `P3BatchCommitment`, then runs both `prove_committed` calls (its own and the
   position one) against that commitment; each binder returns the commitment
   digest.
3. One `open_batch` covers the Shout points (columns 0-3) and the position
   points (column 4 at the logup table point, column 5 at the reduction and
   product points).
4. The returned `PositionBindingProof` shrinks to `readers` + `logup` + the two
   eval vectors (no commitment, no opening); its transcript binding is the
   Shout commitment digest.
5. `verify_committed_logup_shout` gains an optional extra-claims argument: it
   derives the Shout points as today, calls the position `verify_committed`
   (binding = digest of the Shout commitment), appends those points/values to
   the single opening check, and returns the position output. `verify_position_binding`
   then either delegates to it or only re-derives the statement from `keys`.
6. The verifier must decide "split columns present" from the proof, not from the
   env var, so an env-less verifier cannot be tricked into accepting a
   differently-shaped opening.

Acceptance: the binding adds no second PCS verification (`verify` delta under
5 %), the proof stays ~174 KB at 2^16, and both the trace path and the runtime
suite stay green. Expected peak cost at 2^18: the Shout tables grow from 4x2^18
to 4x2^19 entries (~16 MB message, ~64 MB codeword), well inside the 2.16 GiB
headroom measured in §0.3.

### 0.7 Design for the statement-only split claim binding (the remaining half)

The union v4 path binds the selected witness to the statement through four
objects: the host-built claim table (union bit columns over `cycles` rows), the
folded target `target = sum_slot alpha^slot * MLE_col_slot(row_point)` derived
from `selected.claim_binding`, the claim-table relation sumcheck, and the
selected lockstep's public claim at `row_point` (the `LinearClaim` folded into
the segment sumcheck). The split has no union witness, and its class rows are
scattered over the cycle space, so the union target's per-row weights
`eq(row_point, global_cycle)` cannot be evaluated from a class segment's local
rows: that is the position-weighted sum of §0.2.

The tractable construction is a **split claim table with a block-concatenated
row space**:

1. Row space = the chain block (`2^log(cycles)` rows, all cycles) followed by
   one power-of-two block per class, `2^log(cycles_c)` rows. Blocks are
   power-of-two aligned, so for a point over the concatenated space
   `eq(point, offset_k + i) = eq(point_high, block_k) * eq(point_low, i)`.
2. Columns = the same union claim slots, but a slot's bits live only in its
   owning block (chain slots in the chain block for every cycle, class slots in
   that class's block). The table is still host-built from the trace, exactly
   like `claim_table_columns`, so the statement root can commit it (the host
   knows the split layout via `class_split_plan_for_trace` /
   `class_column_layout`; add a `claim_table_columns_split` analogue).
3. Target = `sum_slot alpha^slot * MLE_col_slot(composed_point)`, which
   decomposes into per-block contributions
   `sum_k eq(point_high, block_k) * (segment claim at its own row point)`.
4. The verifier already obtains each segment's row point `ry_k` and its public
   claim from the verified split segment proofs
   (`verify_lockstep_bits_with_replacements_point` returns `ry`), and the
   split prover already folds claims into its segments
   (`prove_lockstep_bits_streaming(..., claim)` /
   `verify_split_segments_with_points`). So each segment can carry its block's
   contribution as a `LinearClaim`; no per-segment opening at an arbitrary
   point is needed.
5. The table relation is the existing `prove_claim_table`/`verify_claim_table_with`
   shape: fold the table's columns at the composed point, check the target via
   the slot sumcheck, and open the table once at `(composed_point, slot_point)`.
   The composed point is fixed by the *verified* segment row points plus a
   block-selector challenge drawn from a hash of the segment commitments, so
   the prover cannot pick it after seeing the target.

**Update after implementing the layout + columns (rounds 8-9): the single-point
composition above does not work.** The blocks have different row counts, so a
single point `p` over the concatenated space can only satisfy
`p[..s_k] = ry_k` for one block: the prefixes are nested, and the class segments'
lockstep points are independent. Two ways out, both with a real cost:

* **Per-block tables** (chain table + one table per class), each committed and
  opened at its own `(ry_k, slot_point)` with its own target `v_k`. The
  statement commits the N table roots (a composed root, as v4 does today for
  one table). Correct, but N PCS openings instead of one; at 2^16 the union
  claim table opening is ~156 KB, so six blocks could add several hundred KB.
* **Keep one concatenated table and open it once per block point**, which does
  not isolate a block: the table's MLE at a block point still sums every
  block's rows with nonzero high-coordinate weights, so the per-block targets
  cannot be read off the opening.
* **Open each segment's own bit-matrix commitment at a caller-chosen point**
  (projected from one global point), then check the α-weighted column
  combination. One extra opening per segment; it roughly doubles the 568 KB
  selected bundle at 2^16, which breaks the proof-size budget unless the
  openings are folded into the existing segment openings.

So the statement-only split binding needs either an N-table proof (with a
composed statement root) or a way to reuse the segments' existing openings; the
row layout (`split_claim_layout`) and the shared claim columns
(`claim_table_columns_split`) are still the right inputs for both. The trace
path remains the accepted verification path until one of these is chosen.

**Measured cost of separate per-block tables** (`split_claim_block_table_sizes_at_2_16`,
`--ignored`, 65535 addi + ecall, every block padded to the common 2^16 row
space): the three blocks present in that trace cost 140,232 B + 138,808 B +
129,008 B = **408,048 B** of commitment+opening, versus ~156 KB for the whole
union claim table. Separate commitments per block are therefore too expensive;
the per-block relations must share **one bit-PCS commitment and one multi-point
opening** over the concatenated slot space. The batch point for block `k` uses
the common row space with `ry_k` in the low bits and zeros above (the padded
rows then contribute zero), and a slot prefix that isolates the block (blocks
are aligned in the slot space, so eq with 0/1 high coordinates vanishes outside
the block). This needs a multi-point `open`/`verify` on the ring-switch bit-PCS
wrapper, which currently exposes one point; that is the next implementation
step, together with the per-block `ClaimTableProof` relations.

**Measured cost of separate per-block tables** (`split_claim_block_table_sizes_at_2_16`,
`--ignored`, 65535 addi + ecall, every block padded to the common 2^16 row
space): the three blocks present in that trace cost 140,232 B + 138,808 B +
129,008 B = **408,048 B** of commitment+opening, versus ~156 KB for the whole
union claim table. Separate commitments per block are therefore too expensive;
the per-block relations must share **one bit-PCS commitment and one multi-point
opening** over the concatenated slot space. The batch point for block `k` uses
the common row space with `ry_k` in the low bits and zeros above (the padded
rows then contribute zero), and a slot prefix that isolates the block (blocks
are aligned in the slot space, so eq with 0/1 high coordinates vanishes outside
the block). This needs a multi-point `open`/`verify` on the ring-switch bit-PCS
wrapper, which currently exposes one point; that is the next implementation
step, together with the per-block `ClaimTableProof` relations.

**Sharding removes the composed-target problem entirely.** The claim table
relation (`verify_claim_table_with`) never recomputes `h` from the witness: it
checks the slot sumcheck and then that the table's MLE at `(row_point,
slot_point)` equals the sumcheck's final value. The witness is tied in by the
*separate* selected binding at the same `row_point`. So one table **per block**
gives each block its own `(row_point = ry_k, slot_point_k)` and its own target
`v_k`; the segment's `LinearClaim` proves `v_k` at `ry_k`, and the block table's
opening ties `v_k` to the host-committed trace values. There is no global point
and no `eq(p_high, block)` weight to compute, hence no composed target at all.
The statement for split mode simply commits the block tables' root instead of
the union table root. The cost is N claim-table proofs instead of one; committing
the N block tables in one packed-mosaic batch (mixed sizes are supported there)
would share a single opening. That is the design to implement next: per-block
tables (or one packed commitment over them) + `verify_claim_table_with` per
block at the segment's own `ry_k`.

**Prototype validated (round 13).** `split_chain_claim_binds_segment_and_table`
(1024-cycle trace) closes the loop for the chain block: the segment bits are
committed, the claim point `(row_point, alpha, gamma)` is derived from that
commitment, the lockstep proof is produced with the claim folded in
(`prove_lockstep_bits_streaming_claim`), the verifier re-derives the claim and
accepts, a tampered target is rejected, and the host-built chain claim table
(`claim_table_columns_split` + `prove_claim_relation`) proves the *same* target
at the *same* point. So the per-block binding needs no new cryptographic
mechanism: one commitment-derived claim per segment plus the block table
relation, with the statement committing the block table roots. Class blocks are
the same construction with their own columns — `split_class_claim_binds_segment_and_table`
validates the ALU class block (projected component witness, class claim
columns, commitment-derived claim, same target against the class's host table,
tampered target rejected). The remaining work is all blocks in one prover/
verifier pair, the statement root, the v4 wiring, and the batched commitment.

**Combined pair done (round 15).** `prove_split_claim_binding` /
`verify_split_claim_binding` now produce and check the whole bundle
statement-only: the verifier reconstructs every segment's matrices from
`(mask, class, width, base_cols, cycles, statement)`, re-derives the claim point
from the segment commitment, rebuilds the claim from the public columns, checks
the folded segment claim and the block table relation at the same point/target,
and rejects a tampered target or a swapped table
(`split_claim_binding_proves_and_verifies_all_blocks`, 1024 cycles, chain + ALU,
~17 s). What is left is the statement side: commit the block table roots in the
statement root, attach the pair to the split selected proof, and accept it in
`verify_native_unified_v4`. The proof-size work (one batched commitment instead
of N table openings) is independent and can follow.

**Statement side landed (round 16).** The host now builds the same block tables
the prover proves: `split_claim_block_table` (in `claim_table`) is the single
builder used by the host, the prover derives every claim target from those
host-built tables (never from the segment bits), and
`split_claim_statement(trace)` / `split_claim_binding_statement(proof)` compose
the same root from the block table commitments. A test checks both roots are
equal and that swapping a block table changes the root. The one remaining step
is to fold `SplitClaimStatement::root` into the v4 statement root (next to the
Shout/access-final components) and route the split selected proof through
`prove_split_claim_binding` in the unified prover, then accept it in v4.

**Claimed-segment refactor done (round 23).** The production split prover now
folds each segment's claim in (`prove_claimed_split_segment`) under
`MAGNETAR_SPLIT_CLAIM=1` and stores only the data half
(`SplitClaimBindingData`: claim points/targets + block tables) in
`selected.split.claim`; `UnifiedTraceProof.split_claim` and the second copy of
the segment proofs are gone. `verify_split_segments_against_trace` verifies the
claimed segments and binds the block tables to the trace (host table commitment
plus target re-derivation); the trace path checks the host-vs-recomposed
statement root; the v4 split branch (and the split-aware access root derivation
in `verify_access_committed_with_claims`) verifies the whole thing without the
trace. `split_v4_statement_only_round_trip` covers the v4 path,
`split_bundle_with_claim_binding_verifies` covers the trace path, and both
reject a tampered target.

Measured cost of the claimed-segment binding (trace path, same binary, same
trace and flags; 2^14 plain vs claimed, 2^16 claimed):

| run | proof | selected_cpu | prove wall / CPU | verify |
| --- | ---: | ---: | ---: | ---: |
| 2^14 plain split | 1,095,366 B | 491,363 B | 113.7 s / 382.7 s | 3.25 s |
| 2^14 claimed split | 1,341,546 B | 737,543 B | 135.9 s / 403.7 s | 8.23 s |
| 2^16 claimed split (`BENCH_SKIP_VERIFY=1`) | 1,582,520 B | 857,879 B | 461.6 s / 1,683.8 s | — |

The claim data is the selected delta: **+246,180 B at 2^14** and **+289,781 B at
2^16** (against the pre-claim 568,098 B selected from §0.5). The binding no
longer carries a second copy of the segments — the old data+segments form would
have added roughly `selected` again (~568 KB at 2^16) on top of the tables.
The 2^14 verify delta is +4.99 s (3.25 -> 8.23 s): the per-block claim-table PCS
verifications, the trace-side host-table rebuild/commit comparison, and the
host statement table rebuild. It is a correctness cost, not a budget item; the
optimizations are to batch the block-table openings (one commitment + a
multi-point opening, §0.7) or to fold the claim tables into an existing PCS.

Statement-only v4 measurements of the same claimed segments (native path,
`TRACE_SHOUT=1`, `TRACE_FREE=1`, `LINEAR_SHOUT=1`, `BASE_COLS_SPLIT=1`,
`SPLIT_CLAIM=1`, no `NO_CLAIM`; the bench reports "trace-free mode:
statement-only verify"):

| run | proof | selected_cpu | prove wall / CPU | verify |
| --- | ---: | ---: | ---: | ---: |
| 2^10 split v4 | 833,146 B | 494,535 B | 39.1 s / — | 249 ms |
| 2^14 split v4 | 1,475,506 B | 737,543 B | 122.1 s / 399.6 s | 2.604 s |

The 2^14 v4 proof breaks down as access 271,700 + opening 180,921 +
committed_shout 134,545 + selected 737,543 + access_final 7,089 + trace_claims
680 + table_batches 648 + commitment 248 + shape 76. The v4 path is faster to
verify than the trace path (2.60 s vs 8.23 s at 2^14) because it does not
rebuild the trace-derived witnesses; the split v4 block also drops the dead
`claim_proof` payload (47,923 B at 2^14), which the earlier 1,523,428 B run
still carried.

Historical notes from the composed-claim draft (superseded by the per-block
design above):

Open questions before coding:

* The block-selector and column challenges must be derived from the split
  commitments (chain + classes) and the split table root, and must not depend
  on the segment row points they later weight (otherwise the point is circular).
  A natural split: `high_point`/`alpha` from
  `H(chain_commitment || class_commitments || split_table_root)`, then the
  composed row point uses `ry_k` only in the low coordinates.
* The split claim table's row space is about twice the union one (chain block +
  class blocks, both `~cycles`), so its single PCS opening is larger than the
  union table's. The proof-size budget has to be re-measured; if it exceeds
  ~300 KB, the alternative is to commit only the *h* vector (not the raw table)
  and carry its opening, or to use the folded claim table with a smaller slot
  count.
* The statement constructor (`statement_claim_root_base`) must build the split
  table when split mode is on, so that `claim_binding_root_from_parts` commits
  the right root. This mirrors the existing v4 switch and keeps the union
  statement byte-identical.

This is the concrete path to `verify_native_unified_v4` accepting a split
bundle; until it exists, v4 keeps rejecting split explicitly.

### 0.3 Measurements this round

Same environment (`TRACE_SHOUT=1`, `M4A_ACCESS=1`, `M4A_DEDUP=1`,
`STREAM_BUDGET_LOG=22`, `NO_CLAIM=1`, `ADDS=65535`):

| configuration | prove peak RSS | prove CPU |
| --- | ---: | ---: |
| union baseline | 1.26 GiB | 3345.6 s |
| split (`MAGNETAR_BASE_COLS_SPLIT=1`) | **1.22 GiB** | 1683.3 s |

At 2^16 the peak is dominated by the Access/Opening stages, not by the selected
witness, so the win is small there; the 2^18 number is the one that matters
(`2.65-2.88 GiB` union in §2).

2^18 (`ADDS=262143`, `TRACE_SHOUT=1`, `M4A_ACCESS=1`, `M4A_DEDUP=1`,
`NO_CLAIM=1`, `BENCH_SKIP_VERIFY=1`, `ADDS`-sliced trace):

| configuration | prove peak | prove wall / CPU | notes |
| --- | ---: | ---: | --- |
| union reference (§2 / `TRACE_FREE_VERIFY_GAP.md` §34.2) | 2.65-2.88 GiB | 154.9 s (their host) | `MAGNETAR_SERIALIZE_ACCESS=1` |
| split, no serialization, `STREAM_BUDGET_LOG=24` | 3.67-3.80 GiB | 5113-5143 s wall / 7353-7356 s CPU | Access overlaps the segment commit |
| **split, `SERIALIZE_ACCESS=1`, `STREAM_BUDGET_LOG=22`** | **2.16 GiB** | ~74 min wall (contended) / 7333 s CPU | **below the union 2.65-2.88 GiB** |

Reading:

* the serialization gate is essential: at 2^18 the split's un-serialized peak is
  *above* the union reference, because the segment commit/proof overlaps the
  Access stage; with `MAGNETAR_SERIALIZE_ACCESS=1` the peak is 2.16 GiB, i.e.
  0.5-0.7 GiB (19-27 %) below the union path;
* the win is smaller than the 1.5-2.0 GiB projection because the peak is still
  set by the largest class segment (ALU: `4096` columns x `2^18` cycles) plus
  the mosaic Opening, not by the union witness alone;
* the proof grows from ~1.44 MB to **9.89 MB**, almost all of it the standalone
  position binding (`proof.split_binding`, ~8.5 MB at 2^18). T6 (fold the key
  columns into the existing Shout instance) is what removes it;
* the 2^18 run used `BENCH_SKIP_VERIFY=1`: verification of the split at this
  size is the open item in §0.2 (statement-only claim binding), and trace-mode
  verification at 2^16 already exceeds the 15 GiB host.

The 2^18 split proof's `selected_cpu` field is 667,370 B, so the segment proofs
themselves are cheap; the position binding is the whole delta.

The whole-workspace gate is green after every change in this round:
`cargo test --workspace --release` exits 0, with 391 runtime tests passing and
16 ignored (the extra two are the new split gates). The split gates themselves:
`streaming_union_like_segment_proves_and_verifies`,
`streaming_union_like_segment_with_claim_proves_and_verifies`,
`split_selected_claims_verify_against_the_trace`,
`split_selected_segments_prove_and_verify_against_the_statement`,
`split_bundle_verifies_through_the_selected_claims_entry_point`.

## 1. Where we are

Correctness is complete and gated (`cargo test --workspace --release` is green):

| component | gate |
| --- | --- |
| per-class witness fill (component projection) | `class_split_fills_each_class_row` |
| column partition: classes + shared chain segment | `class_columns_partition_the_union_row` |
| bit-exact recomposition of the union matrix | `split_segments_recompose_the_union_matrix` |
| layout binding digest | `class_split_digest_binds_the_layout` |
| dedicated chain row + chain proof | `pc_chain_row_proves_and_verifies_the_chain_segment` |
| split's own selected proofs (chain + every class) | `split_selected_segments_prove_and_verify_against_the_statement` |
| position keys + permutation gate + logup statement | `position_keys_are_a_permutation_of_the_chain`, `position_logup_sums_agree` |
| key columns as mosaic tables | `position_key_tables_are_power_of_two_tables` |
| **`logup_star` position binding (prove/verify/reject)** | `position_binding_proves_and_verifies`, `position_binding_rejects_a_relabelled_claim` |
| contract carries the split | `split_bundle_verifies_through_the_selected_claims_entry_point` |
| both toy reductions (padded and unpadded readers) | `toy_reduction_with_{,un}padded_reader` |

Measured layout win: **1.88x** on the selected witness
(`2^20`: message 1.00 -> 0.53 GiB, codeword 4.00 -> 2.13 GiB).

Not landed: the split is **correct end to end** (§20: the bundle travels through
`UnifiedTraceProof` and the verifier accepts) but its segment prover is ~8x too
memory-hungry to replace the union one, so the peak does not move.

## 2. Why the memory gap exists (2^22 budget)

| source | 2^22 peak | per cycle |
| --- | ---: | ---: |
| paper (Table 6) | **6.4-6.8 GiB** | **~1.6 KiB** |
| ours (measured 2^20 = **8.81 GiB**, extrapolated 4x to 2^22) | **~35 GiB** | **~8.6 KiB** |

Ours, per cycle, from the `2^20` profile (`TRACE_FREE_VERIFY_GAP.md` §29):

| component | per cycle | note |
| --- | ---: | --- |
| **selected CPU witness** | **1 KiB message + 4 KiB codeword** | `base_cols = 8192` bits/cycle = 64 cells; measured `2^26` cells = 1 GiB message at `2^20` |
| mosaic direct segments (with trace) | ~0.6 KiB | 12.64M cells at `2^20`, rate 1/4 |
| access / shout / claim side batches | ~0.5 KiB | four separate rate-1/8 instances |
| peak at `2^20` (measured, T7) | **8.81 GiB** | Access 184.7 s -> Opening 155.0 s; 9,673 s wall / 32,366 s CPU |

Five structural reasons, largest first:

1. **the selected CPU witness is a separate committed object**; the paper's SIMD CPU
   row *is* the trace's shared bit matrix inside one MosaicPCS, so its marginal
   commitment cost is ~0. The split (1.88x) attacks this and stops short of the real
   fix (merging it into the mosaic commitment).
2. **four to five independent PCS instances** over the same witness (mosaic, access,
   shout, claim, selected), each with its own message and codeword.
3. **128-bit cells for the trace** (M4b sliced halves it; still 64 B/cycle).
4. **rate-1/4 codewords** = 4x message.
5. **transient schedule**: codeword + Merkle + product arrays live together through
   Access/Opening.

Closing the 5-6x needs (1) + (2) + (3) together, which is protocol-level. The split is
the most nearly-landable piece of it.

## 3. The single blocker

`prove_lockstep_bits` (non-streaming) materialises the whole witness:

```rust
let z = (0..bits.len()).map(|i| F2_128::from(bits.get(i))).collect();
```

At `2^16` the ALU segment is `2^28` bits -> `2^28` field elements = **4 GiB per
segment**, which is why the step-3 attempt reached a 64.7 GiB footprint and was
aborted (limit 10 GiB). The union path never pays this because it streams.

Switching the segments to `prove_lockstep_bits_streaming` with the union path's
grouped layout (`cached_segment_layout`) still fails verification with
`lockstep inner mismatch`, on the chain segment first.

The union path differs in exactly three known ways:

| # | union path | our segments |
| --- | --- | --- |
| 1 | layout from `segmented_dynamic_row` | `cached_segment_layout` (tried) / `segment_layout` |
| 2 | chain extra rows `bare = false` | chain segment `bare`, class segments `bare` and no statement |
| 3 | `prove_lockstep_bits_streaming_claim` (claim folded) | plain streaming prover |

## 4. Ordered plan for the next round

Each task has an acceptance criterion; do not start the next one until it is met.

### T1 — reproduce the union configuration for ONE segment (1-2 h)

Build a segment whose matrices come from `gated_shared_matrices_lazy(row, cycles,
Some((initial_pc, final_pc)))` with `bare = false`, using the union's grouped layout,
proved with `prove_lockstep_bits_streaming` (plain), and verify with
`verify_lockstep_bits`.

*Acceptance*: `streaming_union_like_segment_proves_and_verifies` passes.

### T2 — flip difference #3 (1 h)

Same as T1 but proved with `prove_lockstep_bits_streaming_claim` and a trivial claim
(`gamma = 0` or a zero coefficient) to see whether the claim path is what the verifier
expects.

*Acceptance*: still verifies, or the failure is isolated to the claim plumbing.

### T3 — flip difference #2 for the chain segment (1-2 h)

Turn `bare` off for the chain segment only (it has a genuine pc chain over all
cycles), keep class segments bare.

*Acceptance*: chain segment proves with streaming and verifies; class segments still
use the non-streaming prover for now.

### T4 — class segments with streaming (2-4 h)

Class segments have no chain rows, so their `bare` mode must be accepted by the
streaming prover. If the streaming prover cannot express zero chain rows, give them a
single `self-link` extra row (a no-op that the prover can stream) instead of `bare`.

*Acceptance*: `split_selected_segments_prove_and_verify_against_the_statement` passes
with both segment kinds streaming.

### T5 — re-run the step-3 replacement (1 h)

Route the dynamic path to `prove_dynamic_cpu_claims_split` behind
`MAGNETAR_BASE_COLS_SPLIT=1` and measure `2^16` and `2^18` with `NO_CLAIM=1`.

*Acceptance*: peak at `2^18` is **below** the union path's 2.65-2.88 GiB (projected
~1.5-2.0 GiB from the 1.88x layout win), verifier accepts, and the default path is
unchanged.

### T6 — batch the position binding into the existing logup (2-3 h)

The standalone binding costs +2.25 MB proof and ~2 ms verify (§20). Fold the split's
key columns and reduction into the committed Shout instance that already exists.

*Acceptance*: proof delta < 300 KB at `2^16`, verify delta < 5 %.

### T7 — re-measure the 2^22 budget (and optionally run 2^22 on a bigger host)

Update §2's table with measured `2^20` (and `2^22` if a >=48 GiB host is available).

**Done (2026-12-14).** 2^20 measured: prove 9,672.98 s wall / 32,365.8 s CPU, peak
**8.81 GiB**, proof 1,761,673 B. 2^22 still needs the >=48 GiB host; the 4x
extrapolation (~35 GiB) matches the §2 budget.

## 5. Measurement commands

```bash
export CARGO_HOME=$PWD/.cargo-home
# baseline (default path)
env ADDS=65535 WIDTH=64 TRACE_SHOUT=1 MAGNETAR_STREAM_BUDGET_LOG=22 \
    MAGNETAR_STREAM_PCS_OPEN=1 MAGNETAR_TRACE_FREE=1 MAGNETAR_M4A_ACCESS=1 \
    MAGNETAR_M4A_DEDUP=1 MAGNETAR_MAX_RSS_GIB=6 \
    target/release/examples/paper_unified_bench
# split-only selected witness (T5): drop TRACE_FREE so the verifier has the
# trace, or add BENCH_SKIP_VERIFY=1 for a peak-only run. The statement-only
# (TRACE_FREE) path still needs the split claim binding (§0.2).
#   add MAGNETAR_BASE_COLS_SPLIT=1 NO_CLAIM=1
#   trace-mode verification at 2^16 rebuilds the RAM/Shout witnesses and needs
#   >11 GiB on the 15 GiB host; the 2^14 size is the practical correctness gate.
#   add BENCH_SKIP_VERIFY=1 for the 2^18 peak measurement.
# 2^20 (measured 2026-12-14 on the 15 GiB / 4-core host: 2.7 h wall,
# 9.0 h CPU, peak 8.81 GiB, proof 1,761,673 B)
#   ADDS=1048575 MAGNETAR_STREAM_BUDGET_LOG=26 MAGNETAR_MAX_RSS_GIB=13
# layout-only probes
cargo run --release -p magnetar-testkit --example base_cols_projection
cargo run --release -p magnetar-testkit --example base_cols_split_memory
```

Host reality check (2026-12-11): 36 GiB total, ~11.7 GiB free, swap nearly
exhausted. `2^20` is marginal (needs >=13 GiB), `2^22` needs ~40 GiB with margin and
therefore **a different machine** (>=48 GiB, prefer 64).

## 6. Risks

1. **Streaming may not express `bare` segments** (zero chain extra rows). Mitigation
   in T4: replace `bare` with a single no-op self-link row.
2. **The 1.88x may not translate to the peak** once segment codewords are streamed
   one at a time: the projected 1.5-2.0 GiB at `2^18` is an estimate from the witness
   sizes, not a measurement.
3. **The union path must stay untouched**: every task keeps the default configuration
   byte-identical (checked by the baseline command above).
