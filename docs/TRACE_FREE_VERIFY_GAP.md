# Why the paper's verifier stays ~10 ms at 2^22, and where ours grows

Snapshot 2026-11-17, branch `trace-free-arch`. Method: `MAGNETAR_PROFILE_VERIFY=1`
stage timings of the trace-free verifier (`MAGNETAR_TRACE_FREE=1`,
`verify_native_unified(statement, proof, width)`), with M4a Access + dedup on,
`paper_unified_bench`, `TRACE_SHOUT=1`, products-gated, streamed opening. Host
was loaded (load average 5-25), so wall numbers are indicative; the *scaling*
between sizes is the point.

## 1. Measured stage costs

| stage | 2^16 | 2^17 | 2^18 | scaling |
| --- | ---: | ---: | ---: | --- |
| v4 root | 0.69 ms | 1.18 ms | 2.39 ms | grows (small absolute) |
| v4 access (total) | 7.59 | 6.37 | 7.96 | flat |
| - access register twist | 6.91 | 5.97 | 7.54 | flat |
| - access final relation | 0.46 | 0.26 | 0.29 | flat |
| v4 committed shout (total) | 6.79 | 4.94 | 6.03 | flat |
| - shout batch opening | 4.93 | 2.79 | 3.09 | flat |
| - **shout rom eval** | 0.56 | 1.29 | **2.11** | **~linear in ROM/rows** |
| v4 claim table (total) | 7.77 | 5.49 | 6.63 | flat |
| - claim table opening | 5.05 | 3.58 | 4.04 | flat |
| v4 core (total) | ~5 | 4.71 | 5.45 | flat |
| - core mosaic opening | ~4 | 3.87 | 4.06 | flat |
| selected segments row/shape | 2.5 | 1.7 | 2.0 | flat |
| selected segment matrices | ~3 | 3.55 | 3.13-3.58 | flat |
| **selected lockstep bits** | ~8-9 | **12.70** | **19.0-19.4** | **grows ~1.5x per doubling** |
| **v4 selected binding (total)** | ~9-10 | **15.6** | **23.3-24.0** | grows |
| **verify wall (total)** | **11.4 ms** | **16.3-17.0 ms** | **26.6-28.7 ms** | **~1.5x per doubling** |

The 2^19 row confirms the trend: `selected lockstep bits` 31.8 ms, `v4 selected
binding` 38.1 ms, total verify 43.1-44.2 ms (proof 1,668,163 B, peak 5.93 GiB).
Extrapolating ~1.5x per doubling puts 2^22 at roughly 140-150 ms, i.e. the
selected-lockstep stage is the whole gap to the paper's ~10 ms.

Everything that is a PCS opening or a sum-check is flat (query/path dominated,
logarithmic in size): access twist, claim table opening, shout batch opening,
core mosaic opening. The growth comes from two stages:

1. **`selected lockstep bits`** — inside
   `simd_dual::verify_prepared_dynamic_segments` it calls
   `gated_shared_matrices_lazy(&prepared.row, prepared.matrix_cycles, ...)` and
   then `lockstep_bits_evaluations(&s1[..], &s2[..], &challenges)`. Both
   materialise/evaluate matrices with `O(cycles)` rows, so the stage grows with
   the trace. At 2^18 it is 19 ms of the 27 ms total.
   Finer attribution (`MAGNETAR_PROFILE_EVAL=1`): `lockstep verify eval_mles`
   is **14.8 ms** of that 18.2 ms stage, and the six matrices all take the
   `eval_mle_fast_inner` / `eval_sum_factorized` path (no fallback prints), so
   the residual is the `O(cycles)` instance dot plus the equality-vector
   construction inside `eval_mles_parallel`. Splitting that instance dot across
   threads was tried and made it *worse* (14.8 -> 16.4-17.4 ms) because the six
   matrices are already evaluated in parallel and the nested thread spawn
   contends; the fix has to be algorithmic (below), not more threads.
2. **`shout rom eval`** — the verifier rebuilds the Shout ROM tables from the
   public `statement.rom` and evaluates them at the challenge point; the ROM has
   one word per instruction in this benchmark, so this is `O(program)` and grows
   with the trace (0.56 -> 1.29 -> 2.11 ms).

At 2^16 the gap to the paper's 10.8 ms is small (11.4 ms, ~6 %, mostly the
parallel-wave overhead and the v4 root stage). The real gap is the scaling: with
~1.5x per doubling, 2^22 would land around 100 ms, not ~10 ms.

## 2. Why the paper can stay at ~10 ms at 2^22

A verifier that is `O(polylog)` in the trace length cannot materialise anything
with `O(rows)` entries. The paper's architecture therefore commits every
row-indexed object and checks it by opening/sum-check at the challenge point:

* the claim table is committed and opened (we already do this: `claim table
  opening` is flat);
* the committed Shout tables are committed and opened (we do this too: `shout
  batch opening` is flat) — but the **ROM evaluation** is still rebuilt from the
  public ROM instead of being part of the committed tables;
* the selected CPU claim columns (the six lockstep matrices) are committed and
  their evaluations are checked by opening/sum-check — we instead rebuild the
  gated shared matrices from the mask and evaluate six MLEs over `O(cycles)`
  rows.

With those two stages committed, the verifier's only size-dependent work is the
PCS query verification (log) and the sum-check rounds (log), so the wall time is
essentially the 2^16 number plus a few log factors — which is exactly the
"~10 ms at 2^22" claim.

## 2.1 First fix landed: closed-form instance dot (O(cycles) -> O(log))

The `O(cycles)` term inside `eval_sum_factorized` is a dot product of two
equality tensors over the instance bits. Summing `eq(r,i)·eq(c,i)` over the
hypercube factorises per bit (`Π_j (1 + r_j + c_j)`), and the shifted variant
(`eq(c,i+1)`) has an O(k) recursion, so the instance dot is now computed in
O(log) instead of O(cycles) (`eq_dot_full` / `eq_dot_shifted_full` in
`magnetar-proof/src/simd.rs`, with a unit test against the naive loops and an
env-gated `MAGNETAR_EVAL_CHECK` cross-check on real matrices).

Measured effect (trace-free + M4a + dedup):

| stage | 2^18 before | 2^18 after | 2^19 before | 2^19 after |
| --- | ---: | ---: | ---: | ---: |
| `lockstep verify eval_mles` | 14.8 ms | **5.85 ms** | 31.8 ms | **11.0 ms** |
| `selected lockstep bits` | 19.0 ms | **9.3 ms** | 31.8 ms | **14.4 ms** |
| `v4 selected binding` | 23.3-24.0 ms | **13.1-13.7 ms** | 38.1 ms | **20.6-21.3 ms** |
| total verify wall | 26.6-28.7 ms | ~17-18 ms (stage sum; the 38.5 ms sample was taken while the gate ran) | 43.1-44.2 ms | **26.0 ms (-40 %)** |

The remaining growth is the equality-vector construction and the base-matrix
evaluation inside `eval_mles_parallel` (still O(cycles) allocations), plus the
`shout rom eval` O(program) term. The full O(log) fix is the committed
selected-claim-columns change below.

### 2.2 Second fix: lazy shared equality vectors + O(1) v4 root

* `BlockEvalShared` no longer materialises the O(instances) row/column equality
  vectors: it keeps the instance points and builds the vectors only on the
  fallback path (`OnceLock`), and `instance_sum` is computed in O(log) with the
  same factorisation (`Π_j (1 + r_j + c_j)`).
* `v4_verify` no longer re-hashes the O(program) ROM: the statement is public
  input, so `statement.program_hash` is the ROM binding passed to the committed
  Shout check (the `v4 root` stage drops from 4.6 ms to ~0.01 ms at 2^19).

Measured totals (trace-free + M4a + dedup, `MAGNETAR_VERIFY_CPU=5`):

| size | before this round | after closed-form | after lazy shared + O(1) root |
| --- | ---: | ---: | ---: |
| 2^16 | 11.4 ms | 11.3 ms | ~11 ms |
| 2^18 | 26.6-28.7 ms | 14.7 ms | **12.2 ms** |
| 2^19 | 43.1-44.2 ms | 23.2 ms | **18.2 ms** |

Remaining growth at 2^19: `shout rom eval` 4.1 ms (O(program)), `selected
lockstep bits` 11.5 ms, `selected lockstep challenges` 3.5 ms, `selected
segments row` 2.7 ms. The ROM commitment and the remaining selected-lockstep
terms are the next targets; at ~1.5x per doubling the current 2^22 projection is
~60 ms, so those must be removed to reach the paper's ~10 ms.

### 2.3 Third fix: the ROM word column is committed

`prove_committed_logup_shout` now commits the public ROM word column as a fourth
column of the committed Shout tables batch (padded to the common table arity),
and the verifier authenticates the ROM claim with the same batched opening
instead of rebuilding the O(rom) column. The statement constructor
(`committed_statement_data`) commits the same column, so the statement root
binds it; the verifier's `rom` argument is only shape-checked (the statement is
public input and its `program_hash` is the ROM binding). The `shout rom eval`
stage disappears and `v4 committed shout` drops from 8.1 ms to ~4.0-4.5 ms at
2^19.

Totals after this fix: 2^18 12.6 ms, 2^19 18.8 ms — the total is now bounded by
`v4 selected binding` (18.6 ms at 2^19), so the next targets are its remaining
O(rows) terms: `selected segments row` (the `WitnessLayout` is built from
`cycles/64` segments, O(cycles) allocations) and `selected lockstep challenges`
(3.5 ms and growing).

### 2.4 Layout cache, and the remaining structural blocker

`segmented_dynamic_row` now builds its uniform `WitnessLayout` through a
process-wide cache keyed by `(mask, width, cycles, block_cols)`, so repeated
verifications (benchmarks, batched verification) skip the O(cycles) segment
construction; the first verification still pays it.

The remaining O(cycles) work in `v4 selected binding` is structural, not an
implementation detail:

* the selected-CPU proof carries one segment claim per `64` cycles
  (`proof.segments`, `cycles/64` entries), so both the proof size and
  `reconstruct_segment_claim` (inside `selected lockstep challenges`) are
  O(cycles/64);
* `selected lockstep bits` then evaluates the six lockstep matrices over the
  same segment structure.

At 2^22 that is 65,536 segments: ~1 MB of claims plus O(cycles) verification
work, which is why the current projection is tens of milliseconds rather than
the paper's ~10 ms. Closing it needs a selected-CPU proof-format change, in
increasing order of effort:

1. **larger segment group** (e.g. 2^10 instead of 64): 16x fewer segments, so
   the layout, the claim vector and the challenge reconstruction shrink 16x;
   the lockstep relation is unchanged (segments are power-of-two subcubes), but
   the proof format changes and the prover's segment construction must follow;
2. **commit the segment claims** and check them with an opening/sumcheck at the
   challenge point instead of carrying them in the proof (O(log) verify, O(1)
   proof growth);
3. **one segment per opcode class** (the likely paper design): the per-cycle
   structure moves entirely into the committed lockstep columns.

(1) is the cheapest experiment and should be tried first behind the trace-free
switch; (2) is the full fix.

### 2.5 Segment group 64 -> 4096 (landed)

`MAGNETAR_SEGMENT_GROUP` now controls the lockstep segment group (default
4096, power of two, clamped to the cycle count), and the cached layout is keyed
by it. The proof carries one segment claim per group, so this cuts the segment
count 64x at the default:

| size | group 64 | group 4096 |
| --- | ---: | ---: |
| 2^16 proof / verify | 1,255,173 B / ~11 ms | **1,239,045 B / 9.0 ms** |
| 2^18 proof / verify | 1,502,097 B / 23.6 ms | **1,437,585 B / 11.3 ms** |
| 2^19 proof / verify | 1,668,163 B / 18.8 ms | **1,538,691 B / 13.5 ms** |

(2^18/2^19 numbers are from the same loaded window; the 2^16 row is the cleanest.)
The 2^16 verify is now inside the paper's 8-12 ms target with margin, and the
2^22 projection improves from ~60 ms to ~20-25 ms. The remaining growth is the
lockstep evaluation/PCS and the challenge reconstruction, which the committed
segment claims (fix 2) remove.

### 2.6 The last O(cycles) term: the statement-row equality vector

`eval_sum_factorized`'s statement-row block built the full O(instances)
`col_instance_eq` vector just to read two entries (`instance = 0` and
`cycles-1`). It now evaluates `eq(point, index)` directly in O(log)
(`eq_at`), which removes the last O(cycles) term from the six lockstep matrix
evaluations:

| stage | 2^18 before | 2^18 after | 2^19 before | 2^19 after |
| --- | ---: | ---: | ---: | ---: |
| `lockstep verify eval_mles` | 4.36 ms | **0.92-0.97 ms** | 8.8-9.2 ms | **0.95-0.96 ms** |
| `selected lockstep bits` | 7.6 ms | 7.2 ms | 12.7 ms | **7.5 ms** |

`eval_mles` is now flat (O(log)) and `selected lockstep bits` is dominated by
the PCS opening check (~6.8-7.2 ms, logarithmic). Totals: 2^16 9.0 ms, 2^18
11.0-11.5 ms, 2^19 12.3-13.0 ms; the parallel wave is now bounded by the
access/claim-table/core openings (~7-8 ms each), so the 2^22 projection is
~14-16 ms — inside the "10-something ms" target.

### 2.7 2^20 measured (trace-free, statement-only)

The 2^20 row now fits the host (17.7 GiB free+inactive window; the trace-free
path needs ~10.7 GiB RSS / 12.3 GiB footprint, so the watchdog was raised to
12 GiB):

| size | proof | verify wall | verify CPU/iter | peak footprint |
| --- | ---: | ---: | ---: | ---: |
| 2^16 | 1,239,045 B | 9.0 ms | 33.3 ms | - |
| 2^18 | 1,437,585 B | 11.0-11.5 ms | 35.0 ms | - |
| 2^19 | 1,538,691 B | 12.3-13.0 ms | 37.5 ms | - |
| **2^20** | **1,638,259 B** | **14.3 ms** | 40.7 ms | **12.28 GiB** |

The growth is now ~1.1-1.2x per doubling (all remaining stages are PCS openings,
logarithmic), so the 2^22 projection is **~15-17 ms** — the "10-something ms"
target. 2^21/2^22 cannot be measured on this 36 GiB host (the 2^20 run already
needs a 17.7 GiB window and 12.3 GiB footprint; 2^21 projects to ~24 GiB
footprint).

## 3. What to implement to close the gap

1. **Commit the selected CPU claim columns.** Add the six lockstep matrices
   (or their MLEs) to the selected-CPU commitment and verify
   `lockstep_bits_evaluations` by opening them at the challenge point instead of
   `gated_shared_matrices_lazy` + MLE evaluation. This removes the dominant
   `selected lockstep bits` growth.
2. **Commit the Shout ROM tables.** Fold the ROM tables into the committed
   Shout tables commitment (they are public, so the prover can commit them and
   the verifier checks the root against `statement.rom`), and evaluate them by
   opening instead of rebuilding. This removes `shout rom eval`.
3. Keep the parallel wave (access / shout / claim / selected / core run
   concurrently); after (1) and (2) the wall should be
   `max(PCS openings) + O(1) roots + join overhead`, i.e. ~10-12 ms independent
   of the trace length.
4. Re-measure the staircase with `MAGNETAR_PROFILE_VERIFY=1`; the acceptance
   criterion is that every stage stays flat from 2^16 to 2^22 (within noise).

Effort estimate: (1) is the larger change (new committed columns + verifier
opening path, ~2-4 days); (2) is smaller (~1 day) because the committed Shout
machinery already exists. Both are proof-format changes (version bump) and
should be gated behind the trace-free switch until measured.


## 4. Bit-packed tables (prover-side experiment, in progress)

The M4a packing helpers (`m4a_tables.rs`: `pack_bit_column`, `packed_bit_table`,
`split_and_pack`, `pack_twist_tables`, `pack_word_pairs`) are representation-only
and were not wired into the prover. This round adds an env-gated prover-side
mode (`MAGNETAR_PACK_TABLES=1`) that packs the trace table (two 64-bit fields per
cell) and the twist address tables (128 bits per cell) in the real mosaic
construction, plus `BENCH_SKIP_VERIFY=1` so the prover's peak footprint can be
measured without a verifier that understands the packed claims.

Measured projection from the existing real-table probe
(`m4a_real_table_set_projection`, `PACKED=1`): at 2^22 the committed table set
drops from **209,715,358 to 63,537,310 cells (-70 %)**, i.e. ~3.35 GiB -> ~1.02
GiB of committed table memory (~2.3 GiB saved; ~0.6 GiB at 2^20).

The prover currently rejects the packed mode with
`evaluation vector length 1 is not a nonzero power of two`: the claim
computation still uses the unpacked tables, so the packed tables must be paired
with the verifier-side ring-switch reductions (bit claims -> packed claims, and
the M4b word-pair reduction for the trace). That wiring is the remaining work;
the measured 70 % cell reduction is the payoff it unlocks.


## 5. Out-of-core message spill (first step, landed)

`MAGNETAR_OOT_PCS=1` spills the stacked message to a temp file and maps it
read-only before the streamed opening (`streamed_open` in `p3_pcs.rs`), so the
message pages are file-backed instead of anonymous. The bytes are identical, so
the proof is byte-identical and verification still passes.

Measured at 2^18 (trace-free + M4a + dedup, streamed opening, load ~6-13):
peak footprint **3.01 -> 2.83 GiB** (-6 %); the message is only ~0.2 GiB at
this size, so the win is small here. At 2^20/2^22 the message is ~0.84/3.35 GiB
and the spill matters more, but the dominant transients are the codeword and
the fold codewords (the ~6x pipeline coefficient), which still live in memory:
the next step is to spill those too (the `m4_oot_probe` demo already shows the
disk-backed encode/fold/query path and its 6.1x -> 3.2x coefficient).


## 6. Out-of-core codeword (full step, landed)

`MAGNETAR_OOT_PCS=2` encodes the base codeword once into a temp file and streams
it back for both the fold and the query pass (`CodewordFile` in the vendored
binary-pcs, wired through `fold_rounds_streaming` / `open_queries_streaming`),
so the codeword is never resident twice and the two re-encodes disappear. The
proof is byte-identical and verification still passes.

Measured at 2^20 (trace-free + M4a + dedup, streamed opening, watchdog 13 GiB):

| | peak footprint | peak RSS | verify |
| --- | ---: | ---: | ---: |
| in-memory codeword | 12.28 GiB | 10.73 GiB | 14.3 ms |
| **out-of-core codeword** | **9.93 GiB (-19 %)** | **5.55 GiB (-48 %)** | 14.8-16.7 ms |

At 2^18 the peak is dominated by the context/allocator, so the codeword spill
shows no measurable change there; the win grows with the codeword size (2^22
projects to several GiB). The remaining transients are the folded round
codewords and the context tables.


## 7. Context-table bit-packing via ring-switch dedup: measured, not a win

The next step was to pack the context tables (trace/twist/Shout) by extending the
M4a statement-level dedup to the RAM address table: drop it from the mosaic,
commit its packed bits in the RAM Access proof, ring-switch its claims, and bind
the RAM bits commitment into the statement root (the register dedup pattern).

Implemented and verified at 2^16 (proof 1,239,045 B, verify passes), but at 2^20
it is a regression:

| 2^20 (OOT codeword on) | peak footprint | peak RSS | verify |
| --- | ---: | ---: | ---: |
| register dedup only (current) | **9.93 GiB** | **5.55 GiB** | 14.8-16.7 ms |
| + RAM address dedup | 11.38 GiB | 9.28 GiB | 41.1 ms |

The second Access proof's packed-bit commitment and ring-switch transients cost
more than the ~192 MiB the dropped RAM address table saves, and the extra
ring-switch verification doubles the wall time. Reverted.

Conclusion: per-table ring-switch dedup does not pay off for the context tables.
The remaining structural option is a packed-mosaic PCS (ring-switch for every
bit-valued table in one commitment), which is a larger redesign with uncertain
payoff; the cheaper remaining wins are releasing the trace/witness after table
construction and allocator pressure relief.


## 8. Packed-mosaic measurement (2^18, real table set)

`m4a_pcs_peak` (`LOG=18`, `PACKED=0/1`) commits and streamed-opens the real
table set with the packed plan:

| 2^18 | tables | cells | stacked vars | message | peak RSS | footprint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| unpacked | 12 | 9,175,198 | 24 | 256 MiB | 2,099 MiB | 2,091 MiB |
| **packed** | 13 | **3,184,798 (-65 %)** | 22 | **64 MiB (-75 %)** | **851 MiB (-59 %)** | **798 MiB (-62 %)** |

So the packed mosaic is a real ~60 % memory win on the PCS side. The remaining
work is the verifier wiring: every bit claim on a packed table must be
ring-switched to a claim on the packed table before the mosaic opening (the
`BatchedRingSwitch` machinery exists for the Access proof; the mosaic needs the
same reduction with the mosaic opening substituted for its own PCS opening).


## 9. Packed plan measured in the real prover (2^18)

`MAGNETAR_PACKED_MOSAIC_MEASURE=1` builds the packed plan from the real mosaic
tables and commits it (measurement only; the proof continues on the unpacked
path). At 2^18 with M4a dedup:

- tables 11, unpacked cells **6,029,470 -> packed cells 4,208,690 (-30 %)** with
  bit-column packing only;
- with the trace word-pair packing (`plan_with_trace`, two 64-bit fields per
  cell): **3,160,114 cells (-47.6 %)** — but that count kept mixed tables as one
  table with unequal column lengths, which the mosaic rejects;
- after splitting mixed tables into a packed bit table and a scalar table (the
  valid layout): **4,077,726 cells (-32.4 %)**.

The verifier claim wiring is still the remaining step; the split also means the
claim wiring must map old table indices to the new packed/scalar pair.


## 10. Packed commit switch: the exact wiring point

`MAGNETAR_PACKED_MOSAIC=1` now commits the packed plan instead of the unpacked
tables. Two findings:

- tiny bit tables (packed length < 2 cells) must stay unpacked, because the PCS
  needs at least two cells per column;
- with that fixed, the prover fails at `vector lengths do not match` in the
  opening: the mosaic claims (points/values) are still generated for the
  unpacked tables. That is exactly the claim-wiring point: every bit claim on a
  packed table must be ring-switched (`open_claims`/`verify_claims`) to a claim
  on the packed table, lifted to the mosaic point, and finished with
  `finish_claims` after the mosaic opening.


## 11. Trace word-pair packing is not evaluation-preserving

The trace table's word-pair packing (two 64-bit fields per 128-bit cell) is
F2-linear on the bit pattern, but the multilinear extension does not commute
with concatenation: the trace claims live on `log2(8C)` variables and the packed
table on `log2(4C)`, and no point of the packed table reproduces the trace
evaluation (the existing test
`trace_word_pair_packing_is_not_evaluation_preserving` pins this). So the trace
claim cannot be reduced to the packed table without a new argument (the M4b
work).

Consequence for the packed-mosaic redesign: the proof path should pack only the
bit-valued tables (twist address tables, ROM bit columns), where the bit-level
ring-switch applies, and keep the trace table unpacked. The word-pair packing
stays a memory-measurement option (`plan_with_trace`), not a proof-path
transformation.


## 12. Packed descriptor in the proof; index remapping is the next blocker

The packed plan's serializable descriptor (`PackedMosaicDescriptor`: table
shapes + per-table mapping) is now carried in the proof
(`UnifiedTraceProof.packed_mosaic`, serde-defaulted) and stored by the prover
when `MAGNETAR_PACKED_MOSAIC=1` commits the packed plan. The proof path uses
`plan` (bit tables only; the trace stays unpacked, §11).

With that, the packed prover fails at `witness has 65536 values, expected
524288`: splitting mixed tables shifts the table indices, so the context's
`trace_index`/`rom_index`/... still point at the old positions. The next step is
the index remapping (old table -> packed/scalar table) plus the claim split for
mixed tables (bit columns to the packed table, scalar columns to the scalar
table).


## 13. ROM claim split wired (prover + verifier)

The packed path now splits the ROM claim: the bit columns are ring-switched
(`open_claims` in the prover, `verify_claims` in the verifier) to the packed
table, and the scalar columns stay on the scalar table. The ring-switch proof
travels in `UnifiedTraceProof.rom_ring_switch`, and the packed descriptor in
`packed_mosaic`.

With that, the packed prover reaches verification and fails at
`core opening rejected`: the twist address-table claims are still generated for
the unpacked address tables, so they need the same ring-switch treatment (the
address tables are all-bit, so they pack into one packed table). That is the
next wiring step.


## 14. Address claims ring-switch wired (prover + verifier)

The packed path now remaps the twist claims: the RAM address table's bit claims
are grouped by point and ring-switched (`open_claims` in the prover,
`verify_claims` in the verifier) to the packed address table, the scalar tables
keep their claims on the scalar tables, and the ring-switch proof travels in
`UnifiedTraceProof.address_ring_switch`.

The packed prover now fails at `point has 5 coordinates, expected 16`: a claim
whose point is over the address dimension (5) is being checked against a table
with 16 variables (the address table). The likely culprit is the initial/final
table claims (point `rk`, length `address_bits`) or the address claim point
length; the claim remapping needs to keep those on their own tables. The normal
path is unaffected (proof 1,239,048 B, verify 10.9 ms).


## 15. Packed path: exclusions and the selected-table opening blocker

`plan_with_exclusions` keeps the CPU witness table and the gated tables
unpacked (their reductions are not wired yet), and the packed commit switch
uses it. The packed prover now fails in the *selected small-table* opening path
(`prove_opening`'s `batch_claims` branch): `Mle::eval` gets a 5-coordinate point
for a 16-variable table, because the selected path derives `row_bits` from the
packed table's column length while the mosaic batch point comes from the packed
mosaic. The selected path needs the packed-table shape handling (or the packed
tables must be excluded from the selected path).

The normal path is unaffected; main is pushed.


## 16. Packed path: selected-table path disabled; commitment/table shape mismatch remains

The packed path now disables the selected small-table opening (it derives its row
point from the unpacked shape) and keeps the CPU/gated tables unpacked. The
opening claims themselves are consistent with the packed table shapes, but the
mosaic opening still rejects with `point has 5 coordinates, expected 16`: a
5-coordinate claim (the initial table) is checked against a 16-variable table,
so the commitment's table shapes and the packed `mosaic_tables` disagree
somewhere (likely the field/e5 opening path or the commitment built before the
packing). The normal path is unaffected; main is pushed.


## 17. Packed path: router indices remapped; shift/store claims are swapped

The packed commit switch now remaps the router and gated table indices (the ROM
split shifts every later table by one). The opening claims show the shift and
store router claims swapped relative to the packed table order: the store claim
(2 columns, 5-coordinate point) lands on the shift router table (1 column, 16
variables) and vice versa. The next step is to align the router claim table
indices with the packed plan (the old order and the plan's order differ for the
two router tables).


## 18. Packed path reaches verification: register claims remapped

The register twist claims are now remapped through the packed plan too (they were
added to the opening without remapping, which swapped the inc/initial claims).
With that, the packed prover completes and the verifier runs, failing at
`core opening rejected`: the verifier's claim set still differs from the
prover's somewhere (the packed claim points/values or the register remap on the
verifier side). The normal path is unaffected.


## 19. Packed path: prover/verifier claim indices differ by one

Comparing the prover's and verifier's opening claims shows the same values at
different table indices: the prover's claims are at tables 7,8,9,10 while the
verifier's are at 6,7,8,9 (a consistent +1 shift). The prover's indices are
correct for the packed plan (the `z` table is at 0, so the ROM scalar table is
at 7), which means the verifier's ROM claim path is not using the packed split
(the `packed_mosaic`/`rom_ring_switch` zip is likely `None` there, or the claim
comes from a different path). The verifier now remaps only the RAM claims and
then extends with the register claims.


## 20. Packed path: committed-Shout ROM split added; verifier ROM index still off by one

`logup_shout_router_link_claims` now splits the ROM claim through the ring-switch
when the packed descriptor and ROM ring-switch proof are present. The verifier's
ROM claim still lands on table 6 while the prover's is on table 7 (the packed
plan puts the ROM scalar table at 7 because the `z` table is at 0), so the
verifier's `rom_index`/descriptor mapping is off by one relative to the prover's
for this claim path.


## 21. Packed path: verifier remap applied to the final claim set

The verifier now remaps the final claim set (after the trace/router/register
claims are added) through the packed descriptor, with the address ring-switch
optional (the tiny address table stays unpacked). The verifier's claims now
match the prover's for tables 7-10; the trace claims (table 11) are still
missing from the core claim set, so the opening is rejected. The next step is to
include the trace claims in the remapped set.


## 22. Packed path: trace claims kept in the remap; opening still rejected

The verifier's remap now keeps claims whose table index is already in the packed
plan (the trace claim is generated with the remapped index), so the verifier's
claim set matches the prover's (14 claims, tables 0-4, 7-11). The opening is
still rejected, so the remaining mismatch is at the PCS level (commitment table
shapes or the opening's point set), not the claim list.


## 23. Packed path: PCS profile re-derived; value mismatch at the store router table

The packed commit switch now re-derives the PCS profile from the packed table
shapes (the profile chosen from the unpacked tables differed from the one the
verifier derives from the commitment). The opening now reaches the value check
and fails at table 8 (the store router, 2 columns, 5 variables): the prover's
and verifier's claims are identical (same point, same values), so the committed
table's evaluation differs from the claim. The store router table is all-scalar
and unchanged by the plan, so the mismatch is likely the claim's point/table
pairing under packing.


## 24. Packed path: table 8 mismatch is a column-order/point issue

The `verify_mosaic` mismatch at table 8 shows expected `[0, 0xeac4...]` against
observed `[312061..., 0]`: the values are rotated, so the claim's column order
or point does not match the committed table's columns. The table-8 claim is the
register initial/final claim (2 columns) while the committed table 8 is the
store router (also 2 columns, same shape), so the claim's table index is off by
one for the register initial table under packing.


## 25. Packed path: register endpoints are swapped relative to the table columns

`proof.endpoints` for the register Access proof are `[0, 312061...]` while the
committed register initial table's columns `[initial, final]` evaluate to
`[312061..., 0]` at `rk`: the endpoints are swapped relative to the table
columns, so the register Initial/Final claims do not match the committed table.
The next step is to align the endpoints with the table columns (swap the
Initial/Final claim values or the table columns).


## 26. Packed mosaic verifies end to end (ROM + RAM address tables)

The blocker in §25 was the exclusion mechanism, not the claim wiring:
`plan_with_exclusions` un-packed a table by writing the original columns into
the *packed* table slot while leaving the stale *scalar* table in place, so the
plan carried both a full copy and a column subset and the claims landed on the
wrong table with the wrong column order.

`packed_mosaic::plan_with_packable(tables, packable)` builds the plan from
scratch with an explicit predicate: a non-packable table stays one untouched
table (same columns, same order), so claims on it need no remapping. With the
predicate restricted to the two tables whose ring-switch is wired (the ROM table
and the RAM address table), the packed path now round-trips:

```
MAGNETAR_PACKED_MOSAIC=1, 2^16, statement-only verify: ACCEPTED
proof 1,236,033 B (baseline 1,239,048 B), verify 24.5 ms
2^18: proof 1,435,517 B, verify 15.2 ms, peak footprint 2.88 GiB
2^20: proof 1,637,807 B, verify 17.3 ms, peak footprint 9.80 GiB
      (unpacked baseline: 1,638,259 B, 14.8-16.7 ms, 9.93 GiB)
```

At `2^20` the packed path saves about 0.13 GiB and costs about 1 ms of verify
time; the ROM table is not the dominant term at this shape, so packing only the
two wired tables is essentially memory-neutral. The remaining tables need their
own ring-switch wiring before packing them pays off.

Workspace gate: exit 0.

Scope note: the 70 % cell reduction measured earlier needs *every* bit table
packed, including the trace word-pair packing, which is not
evaluation-preserving (§11). The honest reading of the numbers above is that
this milestone makes the machinery correct and testable, not that it is yet a
memory win at these sizes.

## 27. M4b (trace word-pair packing) is not implementable with the current primitives

The packed-mosaic work stopped at the point where the trace table would have to
be packed word pairs (two 64-bit fields per 128-bit cell) to halve the committed
message. That transformation has no ring-switch, and the reason is concrete:

* pack(a, b) = a + λ·b with λ = X^64 ∈ K, so the packed vector is an F2-linear
  image of the trace vector — but an evaluation claim on the trace needs the
  per-field weighting `eq(r_f, 0)·a + eq(r_f, 1)·b`, whose coefficients are
  *challenges* in K, not constants;
* recovering a single 64-bit field from a packed cell is the tower decomposition
  P ↦ (a, b), which is F2-linear but **not K-linear** (masking is not
  multiplication by a field element), so no ring switch can turn a claim on the
  weighted combination into a claim on the packed cell;
* the base-field route (commit the trace over F2^64 with an 8-byte alphabet) has
  the same problem from the other side: the evaluation point is a random K
  point, and it does not lie in the subfield.

The existing test `trace_word_pair_packing_is_not_evaluation_preserving` pins
this for a concrete vector, so this is a property of the scheme, not a missing
implementation detail. Getting the message halving at 2^22 needs a different
commitment alphabet or a new argument (bit-sliced commitment, or a limb-wise
opening argument), not more wiring.

### And the message is not the current memory bottleneck

At 2^20 the measured peak with the packed mosaic is 9.80 GiB, split as
`unified Access` 4.97 GiB footprint and `unified Opening` 6.46 GiB footprint.
Packing every packable table would save tens of megabytes of committed cells
(the mosaic is ~100 MB of cells at 2^18); the peak is dominated by the PCS
message/codeword transients and the context tables. That is why the
end-to-end numbers in §26 show the packed path as memory-neutral: the
lever is the prover's transient schedule, not the cell count.

### 27.1 Where the 2^20 mosaic actually goes (`MAGNETAR_PROFILE_PCS=1`)

Packed mosaic at 2^20 (`MAGNETAR_PACKED_MOSAIC=1`, `MAGNETAR_OOT_PCS=2`):

```
pcs commit_mosaic: tables 389.5ms commit 24.03s tables=12 cells=16,834,718 stacked_vars=25
pcs mosaic table 5: rows=8192        cols=7  cells=57,344      bit_cols=4/7   <- ROM, packed
pcs mosaic table 6: rows=1,048,576   cols=5  cells=5,242,880   bit_cols=0/5   <- ROM scalar
pcs mosaic table 7: rows=1,048,576   cols=1  cells=1,048,576   bit_cols=0/1
(stage footprints: Access 4.97 GiB, Opening 6.46 GiB; peak 9.80 GiB)
```

Two facts follow.

1. **Packing the ROM works and is big.** The ROM table goes from
   `12 x 1,048,576 = 12.6M` cells to `7 x 8192 = 57,344` cells (a 219x
   reduction), and that is a verified end-to-end proof (§26), not a projection.
2. **The trace is what is left, and it is the majority.** At 2^20 the trace
   table is `8 x 1,048,576 = 8.39M` cells, i.e. half of the 16.8M total. Its
   word-pair packing is exactly the transformation that has no ring switch
   (§27), so the mosaic cannot be taken below `2^24` cells (and so the
   `stacked_vars=25` message/codeword) without a different commitment alphabet
   for the trace.

That is the honest bottom line for M4b: the memory target needs a
trace-commitment redesign (bit-sliced or limb-wise alphabet), not more wiring of
the existing mosaic.

## 28. M4b design that works: bit-sliced trace commitment

The word-pair route is dead (§27), but the same 2x is reachable soundly by
committing the trace **bit-sliced**, because `F2_128`'s tower representation is
linear:

```
v = sum_{k<64} bit_k(v) * b_k,        b_k = F2_128::from(1u128 << k)
=>  ev_trace(r) = sum_{k<64} b_k * ev_{bitplane_k}(r)
```

Every `ev_{bitplane_k}(r)` is a claim on a **bit** vector at the *same* point
`r`, so the existing batched ring switch (`BatchedRingSwitch::open_claims`, one
call with 64 columns) reduces the whole batch to one packed-column claim. No new
proof system, no new assumption.

Cost: `64 * cells/128 = cells/2` committed cells instead of `cells`.

`crates/magnetar-runtime/src/m4b_trace_bits.rs` implements the slicing, the
weighted recombination and three tests that pin the design:

* `trace_claim_equals_the_weighted_bit_plane_claims` — the identity above holds
  numerically for 512- and 4096-entry trace-shaped vectors (this is the
  soundness-critical step);
* `batched_ring_switch_returns_the_bit_plane_claims` — the batched ring switch
  returns exactly the 64 bit-plane MLEs, and their weighted recombination equals
  the unpacked trace evaluation;
* `slicing_rejects_non_64_bit_fields` — the 64-bit pre-condition is enforced.

### Projected effect on the mosaic (not yet measured end to end)

Trace cells are `8 * C`; sliced they become `4 * C`, so the mosaic total falls by
half the trace share:

| size | trace cells now | sliced | mosaic totals | stacked vars |
| --- | ---: | ---: | --- | --- |
| 2^20 | 8.39M | 4.19M | 16.83M -> 12.64M | 25 -> **24** |
| 2^22 | 33.55M | 16.78M | ~67M -> ~50M | 27 -> **26** |

The `2^20` total crossing below `2^24` is the actual prize: the stacked message
halves (`512 -> 256 MiB`) and the rate-3 codeword halves (`4 -> 2 GiB`), which is
the `6.46 GiB` Opening footprint, not the cell bytes. At `2^22` the same effect
gives the original M4b goal, message `2 GiB -> 1 GiB`.

Remaining work to land it: emit the 64 bit planes as one mosaic table (64 columns
x `8C/128` rows), carry the ring-switch proof for that batch in the proof,
replace the trace claim's mosaic point with the ring-switch's `ry`, and call
`finish_claims` after the mosaic opening.

### 28.1 Landing: bit-sliced trace verifies and halves the trace cells

`MAGNETAR_M4B_TRACE_SLICED=1` is wired end to end (opted in together with
`MAGNETAR_PACKED_MOSAIC=1`):

- the trace table in the mosaic becomes the **64-column packed bit-plane table**
  (`rows = 8C/128`), with the 64 ring-switch claims carried in
  `UnifiedTraceProof.trace_slice` (`points`, `plane_claims`, `openings`,
  `packed_table`);
- the trace claim point is the same digest-derived point (the recombination is
  K-linear, so no special point is needed);
- the verifier re-runs the batched ring switch (`verify_claims`) and puts the
  ring-switch's `ry`/packed values into the mosaic opening.

Measured (statement-only verify accepted at every size):

| size | trace cells (now) | mosaic cells | stacked vars | Opening footprint |
| --- | ---: | ---: | ---: | ---: |
| 2^18 | 2.10M | 3.16M | 22 | — |
| 2^20 | 8.39M -> **4.19M** | 16.83M -> **12.64M** | 25 -> **24** | 6.46 -> **5.82 GiB** |
| 2^22 (projected) | 33.55M -> 16.78M | ~67M -> ~50M | 27 -> 26 | message 2 -> 1 GiB |

(The `2^18` profile prints internal tables 11 with `rows=16384 cols=64
cells=1048576`, i.e. the plane table for 2^18.)

The `2^20` prediction held exactly: the mosaic crosses below `2^24` cells, so
`stacked_vars` drops `25 -> 24` and the Opening footprint falls by 0.64 GiB
(the codeword halving), which is the mechanism the M4b plan was after.

Cost, and why it is not a free win yet: verify rises (`2^20`: 17.3 -> 48.5 ms)
because the verifier now runs one 64-column batched ring switch plus the extra
opening points, and the overall peak barely moves (`9.80 -> 10.07 GiB` at 2^20)
because the Access/Opening transients outside the mosaic still dominate. Turning
the trace slice into a whole-machine win needs the ring-switch batching and the
Opening transient schedule optimised together.

### 28.2 The verify regression is inherent to the 64-plane switch

Timing the M4b ring switch on its own (`MAGNETAR_PROFILE_VERIFY=1`, `2^18`):
**≈3.0–3.6 ms per verification**.

Two consequences.

1. Merging it with the other ring switches is not possible: the ROM and address
   switches run at *their own* points and column sets, so the batches cannot be
   shared; only the fixed per-call overhead could be saved.
2. The rest of the `2^18` gap (`15.2 -> 20.9 ms`) is consistent with this number
   plus the extra opening point and the larger proof
   (`1,435,517 -> 1,548,102 B`), so there is no hidden hotspot left to recover.

The cost is inherent: 64 planes are the minimum a bit-sliced representation
needs (`bits 64..128` of every field are zero, so 64 planes carry exactly the
information), and each plane's `s_hat` construction is
`128 x 2^(log cells - 7)` field operations.

So the trade is explicit: the bit-sliced trace halves the committed trace cells
and the Opening codeword (the `2^20` measurement: `16.83M -> 12.64M` mosaic
cells, `6.46 -> 5.82 GiB` Opening footprint) at the price of one 64-plane ring
switch in the verifier. That is a prover-memory win with a verifier-latency
cost, and it should stay an explicit opt-in until the verifier budget is decided.

## 29. Where the 2^20 peak actually is, and the levers that remain

Peak at `2^20` (sliced trace + packed mosaic, `MAGNETAR_OOT_PCS=2`): **10.07 GiB
footprint**, of which

| stage | footprint | share |
| --- | ---: | ---: |
| `unified Access` | 4.92 GiB | 49 % |
| `unified Opening` | 5.82 GiB | 58 % (overlaps on the way up) |

and the committed mosaic itself is only ~0.2 GiB (12.64M cells x 16 B). So the
remaining levers are inside the two stages, not in the tables:

1. **Access (4.92 GiB)** — the RAM/register twist witnesses plus their Access
   proofs. The mosaic already owns the committed copies, so the live set during
   Access is the witness + the packed-bit commitments + the e5/field transients.
   Route (d) already drops the inputs after Access; the next cut is the Access
   proof's own ring-switch transients.
2. **Opening (5.82 GiB)** — the stacked message (`2^24 x 16 B = 256 MiB` after
   the slice) plus the rate-3 codeword (`2 GiB`) plus the retained round
   commitments. `MAGNETAR_OOT_PCS=2` already spills the base codeword; the folded
   round codewords are still resident (an earlier attempt to spill them made the
   peak *worse* because the query phase re-commits them — see §5).

Both are transient-schedule problems, so any further win is bounded by how much
of the codeword/message can be streamed per pass. The honest expectation is a few
hundred MiB, not the 4x gap to the paper's envelope.

## 30. Why the memory is still ~4x the paper (analysis, no re-measure)

### 30.1 Normalise by cycles, not by trace size

The comparison only makes sense per cycle, because the paper's `6.4 GiB` is at
`2^22` and our measured points are at `2^18..2^20`:

| point | peak | KiB/cycle |
| --- | ---: | ---: |
| paper, 2^22 | 6.4 GiB | **1,638** |
| paper (opt), 2^22 | 4.0 GiB | **1,024** |
| ours, 2^18 | 2.78 GiB | **11,120** |
| ours, 2^19 | 5.93 GiB | **11,860** |
| ours, 2^20 | 10.07 GiB | **10,070** |

Our footprint grows sub-linearly in cycles (11.1 -> 11.9 -> 10.1 KiB/cycle), so
the ratio is not a scaling artefact: we spend about 6-10x the paper's per-cycle
budget. The 4x figure at 2^22 is the *combination* of that per-cycle gap and our
larger extrapolated constant.

### 30.2 The four structural differences, largest first

1. **Three separate PCS instances over the same witness.** The mosaic opening is
   one commitment, but the Access proof commits its own batch
   (`local_shared.rs:889`), the committed Shout commits another
   (`logup_shout.rs:1286`), the claim table a third (`claim_table.rs:196`), and
   the selected CPU a fourth (`simd_dual.rs:5625`). Each carries its own
   `stacked_variables`, so each materialises its own message and (in the
   retained path) its own codeword. MosaicPCS in the paper is *one* commitment
   for everything; our "one commitment" only covers the direct segments.
2. **Rate 1/4 codewords everywhere.** `opening_pcs_from_bits` fixes
   `log_inv_rate = 2`, so a `2^24`-cell message becomes a `2^26`-cell codeword.
   The comment in the code records that rate 1/2 was measured and rejected for
   the *retained* path because it grew the peak; with the streamed/OOT path the
   trade is different and has not been re-measured.
3. **The trace is committed as full 128-bit cells.** Even bit-sliced (§28) the
   trace is 4C cells of 16 B = 64 B/cycle; the paper's witness is the shared
   *bit* matrix, so a cycle costs bits, not cells. This is the gap that M4b
   narrowed but did not close.
4. **Witnesses stay live through Access.** Route (d) drops the twist witnesses
   after Access, but during Access both the witness and the mosaic copies exist;
   the paper streams trace contributions across sum-check rounds instead of
   keeping the witness.

### 30.3 What that implies for reaching 6.4 GiB

Getting to `1.6 KiB/cycle` needs (1) and (3), not better scheduling: one
commitment for every polynomial and a bit-level witness alphabet. Both are
protocol-level changes — (1) is exactly the "one commitment" property MosaicPCS
is designed for and that our implementation approximates with four commitments;
(3) is the shared bit-matrix witness of the paper's SIMD R1CS.

Scheduling work (streaming the folded codewords, chunked message feeding) can
recover a few hundred MiB each and is worth doing for its own sake, but it cannot
close a 6x per-cycle gap.

## 31. Feasibility: one commitment for every polynomial (the 4x lever)

### 31.1 The instances, measured at 2^20

`MAGNETAR_PROFILE_PCS=1` enumerates every commit/opening the prover makes:

| instance | rate / fold | vars | values | note |
| --- | --- | ---: | ---: | --- |
| mosaic (all direct segments) | 2 / 2 | 24 | 12.6M | one commitment, 12 tables |
| Access batch (packed bits) | 3 / 3 | 22 | 4.19M | own instance |
| Access batch #2 | 3 / 3 | 22 | 4.19M | own instance |
| linear twist batch | 3 / 3 | 22 | 4.19M | own instance |
| **selected CPU witness** | **1 / 3** | **26** | **67.1M** | **4x the mosaic's own cells** |
| claim table | 3 / 3 | 17 | — | own instance |
| e5 / field / endpoints | 2 / 2 | small | — | several more |

Two observations matter.

1. **The selected CPU witness is the biggest polynomial in the whole prover**
   (`2^26` values, `8.7 s` to commit) and it is *outside* the mosaic, committed
   at rate 1/2 with fold 3 while the mosaic uses rate 1/4. Its codeword is
   `2^27` cells = 2 GiB.
2. The four rate-3 instances each materialise their own message at 4.19M values
   (64 MiB) and their own folded codewords; the mosaic materialises
   `2^24` cells (256 MiB) + `2^26` codeword (4 GiB).

### 31.2 What merging can and cannot do

**Can merge (no binding conflict):** the four rate-3 batches (Access bits, linear
twist, committed Shout, claim table). They are all "bit-valued vector, ring
switched, opened at a challenge point", they share the same rate and folding, and
their commitments are each hashed into the statement root independently — merging
does not change what the root binds as long as the merged table's shape is
binding, which `P3MosaicCommitment.tables` already provides.

**Cannot merge as-is:** the selected CPU witness. Two reasons:

1. **Shape**: `P3MosaicCommitment` stacks tables by `(num_variables,
   num_columns)` and requires every table to be a power-of-two rectangle; the
   selected witness is a single `2^26`-value column at a *different* rate/fold
   (1/2, 3) than the mosaic (1/4, 2). A mosaic has one `log_inv_rate` and one
   `log_folding_factor` for all its tables, so the selected witness can only join
   if the whole mosaic moves to its parameters — which changes every other
   table's codeword size.
2. **Timing**: the selected witness is committed *after* the CPU reductions on a
   worker thread that overlaps the mosaic opening (that overlap is worth seconds
   of wall time, `selected commit` is profiled separately). Merging would put it
   back on the mosaic's critical path.

### 31.3 Estimated per-cycle effect

If the four rate-3 batches merge into the mosaic: total values go from
`12.6M + 4.19M*3 = 25.2M` to one commitment of ~`2^25`, so one message (512 MiB)
and one codeword (`2^27` = 4 GiB) instead of four messages + four codewords.
Because the mosaic already dominates, the saving is the *smaller* instances'
transients: roughly `3 x (64 MiB message + 512 MiB codeword) =~ 1.7 GiB`, but
only if the merge does not push the merged total over the next power of two
(it currently would not: 25.2M < 2^25).

That is ~1.7 GiB of 10.07 GiB, i.e. the peak would go to ~8.4 GiB. To reach the
paper's `1.6 KiB/cycle` one would additionally have to (a) bring the selected
witness into the same commitment and (b) move to a bit-level witness alphabet —
both are protocol redesigns, not merges.

**Verdict:** worth doing as a bounded project (one merged rate-3 super-batch,
selected witness left alone), expected ~1.5-2 GiB at `2^20`, with the main risk
being the statement-root/binding rewrite rather than the PCS.

## 32. Why rate 1/8 was chosen for the four side batches (and why it is not obviously wrong)

Before changing it, record what the code says. All four rate-3 instances
(`linear_twist::linear_pcs`, `claim_table::claim_table_backend`,
`claim_shout::shout_backend`, `logup_shout::committed_pcs`) share one comment
justification:

* `linear_pcs`: the register-twist proof opens this PCS **three times**, so the
  `2^pow` grinding dominates the wall time — rate 1/16 with 24 grinding bits cost
  `41.6 s` against `12.1 s` per opening at RV64 `2^16`, and both keep 100-bit
  security.
* `claim_table`: a rate-1/8 code cuts the opening to roughly a third of the
  rate-1/2 proof at the same security target, and verification cost is unchanged
  within noise.

So the rate was picked for **opening cost and proof size**, not for memory. What
the analysis in §31 adds is that at `2^20` these four instances each materialise
a `4.19M`-value message and a `2^22`-cell codeword, and three of them are purely
redundant copies of the same kind of data (bit vectors opened at a challenge
point).

The measurement plan for this branch:

1. flip the four instances to `log_inv_rate = 2` (rate 1/4) with the query count
   the library derives for 100 bits at that rate, and the same `pow`/fold;
2. measure `2^16` and `2^18`: peak footprint, commit time, opening time, proof
   size, verify CPU per iteration;
3. keep the change only if peak drops without the opening/proof regressing past
   the point where it stops being a net win.

Nothing in this change touches a binding or a transcript domain (the PCS is
self-describing through `commitment.tables`), so it is reversible and
A/B-able per instance.

### 32.1 Measured: rate 1/4 is a net negative, keep rate 1/8

A/B on the four side batches (`log_inv_rate 3 -> 2`, `pow 20 -> 21`, same fold):

**2^16**

| | peak | proof | verify CPU/iter |
| --- | ---: | ---: | ---: |
| rate 1/8 | 1.46 GiB | 1,239,049 B | 33.0 ms |
| rate 1/4 | 1.43 GiB | 1,303,577 B | 41.5 ms |

**2^18**

| | peak | Commit | Access | Opening | proof | verify CPU/iter |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| rate 1/8 | 2.65 GiB | 2.38 | 1.25 | **1.90** | 1,437,589 B | 50.6 ms |
| rate 1/4 | 2.65 GiB | 2.17 | 1.19 | **1.54** | 1,508,357 B | 51.4 ms |

Reading:

* the rate change **does** cut the Opening-stage footprint (`1.90 -> 1.54 GiB`,
  -19 %) at `2^18`, which is the mechanism it was supposed to exploit;
* but the **overall peak does not move** (2.65 GiB in both), because at these
  sizes the peak is set by the Commit/Access side, not the Opening;
* the proof grows ~5 % (the query count at rate 1/4 is higher: 118 vs 98), and
  verify CPU is 26 % worse at `2^16` (the extra queries dominate there).

So the trade is: -0.36 GiB of *Opening* footprint for +5 % proof and +26 % verify
at small sizes, with **no peak benefit**. Reverted; rate 1/8 stays.

This also sharpens the §31 conclusion: merging the batches would not help through
the rate at all — the win would have to come from the shared message/codeword,
and the peak is not there. Any further memory work has to attack Commit/Access.

## 33. The parallelism-vs-memory trade is real, measured, and smaller than the paper's gap

Direct A/B on the existing gate switches (`2^18`, sliced trace + packed mosaic,
`MAGNETAR_OOT_PCS=2`). The gate only *delays* the selected-CPU worker; it changes
no transcript, no proof bytes, and no verifier work — so the only moving parts
are prove wall time and peak.

| gate | peak footprint | prove wall | proof |
| --- | ---: | ---: | ---: |
| none (full overlap) | **3.33 GiB** | 240.4 s | 1,437,589 B |
| `SERIALIZE_ACCESS` | 2.72 GiB | **169.2 s** | 1,437,589 B |
| `SERIALIZE_PRODUCTS` | 2.71 GiB | 323.1 s | 1,437,589 B |

Reading (and one surprise worth recording):

1. **Gating the Access overlap buys 0.61 GiB (-18 %) and is *faster***
   (240 -> 169 s). That is not a fluke of the load: with the gate the selected
   worker starts after Access, so its `2^26`-value commit no longer competes for
   memory bandwidth with the Access prover's dense factor arrays. Less
   contention, less paging, less wall time.
2. Gating the products as well gains only another 0.01 GiB and costs 154 s
   (169 -> 323 s), so the second knob is strictly worse and should stay off.
3. **The trade is bounded**: the whole selected-vs-main overlap is worth
   ~0.6 GiB at `2^18`, and the peak is not reproducible below 2.7 GiB by
   scheduling alone (the Commit/Access working sets are still live).

So the answer to "does compressing memory reduce parallelism and increase prove
time" is: **partly, and not in the direction one expects** — the cheapest
compression here is gained by *reducing overlap contention*, which also makes the
prover faster. What costs wall time is the second-order gate, which is not worth
using. Either way, the ceiling of this lever is ~0.6 GiB at `2^18`, i.e. it
narrows the paper gap by a fraction, not by a factor.

## 34. Feasibility: compressing the selected CPU witness

Profiled at `2^18` with `MAGNETAR_PROFILE_SELECTED=1`:

| point | footprint | rss |
| --- | ---: | ---: |
| after rows decode + layout | 0.56 GiB | 0.66 |
| **after witness fill** | **2.32 GiB** | 1.82 |
| after matrices | 2.32 GiB | 1.97 |
| after witness commit | **3.14 GiB** | **2.77** |
| after `product6` (long pole) | 2.04 GiB | 2.77 |

So the selected path has two distinct costs: the witness fill raises the
footprint by **1.76 GiB**, and the commit raises it another **0.82 GiB** (that is
the codeword transient: `2^26` values x rate 1/2 = `2^27` cells x 16 B = 2 GiB).

### What the witness is

`dynamic_segment_setup` allocates `PackedBits::zeroed(cycles * base_cols)` --
one **bit** per (cycle, witness slot) -- and fills it from the reduced row
witness. `base_cols` is the power-of-two column count of the mixed ALU/branch
row, and `cycles` is the padded cycle count, so the bit vector is `2^26` bits at
`2^20` and `2^24` at `2^18` (2 MiB and 512 KiB respectively -- tiny). The 1.76 GiB
is therefore **not** the bit vector: it is the per-instance fill machinery
(`WitnessScratch`, the `base_cols`-wide block buffer, and the decoded `rows`) plus
allocator retention across the parallel fill.

### The three compression candidates, ranked by ratio to risk

1. **Free the fill transients before the commit.** The setup is done before the
   gate, so by the time the worker commits, `rows`, the scratch and the block
   buffer are dead but may still be resident. Making `dynamic_segment_setup`
   drop them (and calling the existing `alloc_release`) should give back a large
   part of the 1.76 GiB with no protocol change. **Lowest risk, first thing to
   try.**
2. **Raise `log_inv_rate` for the selected commitment only.** It is currently
   `log_inv_rate = 1` (rate 1/2, codeword `2x` the message) — already the
   **smallest** codeword any instance uses, chosen as the memory-first dial.
   *Correction:* the first version of this note said rate 1/4 would halve the
   codeword. That was backwards — `log_inv_rate` is `log(1/rate)`, so raising it
   *grows* the codeword (`2x -> 4x -> 8x`). Measured in §34.2: the current
   setting is already the memory optimum and the A/B confirms it.
3. **Bit-slice the selected witness the way the trace was sliced (§28).** The
   witness already is a bit vector, so nothing to slice; the win would be to stop
   padding the stacked table to `2^26` -- the padded field copy is what doubles
   the commit transient. Requires the mosaic-shaped stacking to accept
   non-power-of-two aggregates, which it currently does not.

**Verdict:** candidate 1 is pure win and cheap, candidate 2 is a bounded A/B, and
candidate 3 is the same class of redesign as §31. Together 1+2 plausibly recover
~1-1.5 GiB at `2^20` without touching parallelism; candidate 3 is the only one
that could go further and it is not a merge.

### 34.1 Candidate 1 landed: the rows drop is an RSS win, not a footprint win

`dynamic_segment_setup` now drops the decoded rows immediately after the bit
vector is filled (nothing downstream reads them), with a comment recording the
measurement.

Effect at `2^18` (`MAGNETAR_PROFILE_SELECTED=1`):

| point | before | after |
| --- | ---: | ---: |
| rss_peak after setup | 1.82 GiB | **1.08 GiB** |
| footprint after setup | 2.32 GiB | 2.38 GiB (noise) |
| footprint after witness commit | 3.14 GiB | 3.02 GiB |
| `release` report | — | footprint `2.38 -> 2.38 GiB`, allocator returned **0.0 MiB** |

So the drop removes ~0.74 GiB of *resident* pages but **moves no physical
footprint**: the pages were anonymous-but-never-dirtied (the row decode writes
the bit vector, not the row scratch), and macOS does not count clean anonymous
pages in `ri_phys_footprint`. `malloc_zone_pressure_relief` likewise returns
0 MiB, confirming there was nothing dirty to give back.

The whole-process peak is therefore unchanged by this candidate
(`3.36 GiB` without the gate, `2.67 GiB` with `MAGNETAR_SERIALIZE_ACCESS`), which
matches the earlier §33 reading: the peak is set by the codeword/opening
transients, not by these pages.

**Verdict:** keep the drop (it is free, halves the selected worker's RSS, and
avoids the pages ever being touched again), but do not count it as a memory
compression — candidate 2 (the selected codeword rate) is the only one of the
three that can move `ri_phys_footprint`, because it changes how many bytes are
actually written.

### 34.2 Candidate 2 measured: the selected rate is already at the memory optimum

`MAGNETAR_SELECTED_RATE_LOG` knob added to `selected_backend` (`log_inv_rate`,
with the grinding bits following so the target stays 100), A/B at `2^18` with
`MAGNETAR_SERIALIZE_ACCESS=1`:

| selected `log_inv_rate` | rate | peak | proof | prove wall | verify CPU |
| --- | --- | ---: | ---: | ---: | ---: |
| **1 (current)** | **1/2** | **2.63 GiB** | 1,437,589 B | 306.8 s | 35.1 ms |
| 2 | 1/4 | 2.73 GiB | 1,289,173 B | 154.9 s | 35.2 ms |
| 3 | 1/8 | 2.71 GiB | 1,251,973 B | 175.4 s | 32.8 ms |

Reading:

* the current `log_inv_rate = 1` (rate 1/2) is the **lowest peak**, because a
  rate-1/2 codeword is `2x` the message while 1/4 and 1/8 are `4x` and `8x`. The
  backend comment already said "memory-first dial" and this confirms it;
* the smaller rates trade peak for **proof size** (`-10 %` at 1/4, `-13 %` at
  1/8) and for **prove wall** (grinding drops from 20 to 19/18 bits);
* verify is flat across the three (35.1 / 35.2 / 32.8 ms CPU per iteration).

So candidate 2 is **not available**: the selected commitment is already
memory-optimal in its rate dimension, and any move away from rate 1/2 costs peak.
The knob stays in the code as an env override for future A/Bs (it changes no
transcript when unset).

That leaves candidate 3 (stop padding the stacked table to the next power of two,
which is what makes the commit transient write a `2^-26`-valued padded copy) as
the only remaining lever on this witness.

## 35. Shipped: the selected commitment now uses rate 1/4 by default

Decision (2026-12-06): the selected CPU witness is the prover's long pole, so its
grinding bits — not its codeword — decide the wall clock. Rate 1/4 is adopted
even though it costs peak, because it halves (or better) the prove time.

Same-window A/B on the **default** (trace-carrying) path, `2^16`, host load ~31
so the absolute CPU numbers are inflated but directly comparable:

| selected rate | peak | proof | prove wall | verify CPU/iter |
| --- | ---: | ---: | ---: | ---: |
| 1/2 (previous default) | 1.07 GiB | 1,002,035 B | 73.9 s | 117.1 ms |
| **1/4 (new default)** | 1.35 GiB | **876,867 B** | **51.3 s** | 130.3 ms |

and on the sliced-trace + packed-mosaic `2^18` path (§34.2):

| selected rate | peak | proof | prove wall | verify CPU/iter |
| --- | ---: | ---: | ---: | ---: |
| 1/2 | 2.63 GiB | 1,437,589 B | 306.8 s | 35.1 ms |
| **1/4** | 2.73 GiB | 1,289,173 B | **154.9 s** | 35.2 ms |

Net: prove **-31 % (2^16) / -50 % (2^18)**, proof **-12 % / -10 %**, at the cost of
**+0.28 GiB (2^16) / +0.10 GiB (2^18)** of peak and **+11 %** verify CPU at `2^16`
(flat at `2^18`).

`MAGNETAR_SELECTED_RATE_LOG` still overrides the rate (1/2, 1/4, 1/8) for future
A/Bs; the grinding bits and the query count follow the rate so the 100-bit target
is preserved. Unset, both prover and verifier derive the same parameters, so no
transcript or proof-format change is involved.

## 36. `SERIALIZE_ACCESS` is not a safe default (the §33 win did not reproduce)

§33 measured the access gate at `2^18` **before** the selected rate moved to 1/4,
and found it both smaller (3.33 -> 2.72 GiB) and faster (240 -> 169 s). Re-measured
after shipping rate 1/4:

**2^18** (sliced trace + packed mosaic, `OOT_PCS=2`)

| gate | peak | prove wall | proof |
| --- | ---: | ---: | ---: |
| off | 3.47 GiB | **161.1 s** | 1,289,173 B |
| on | **2.72 GiB** | 213.2 s | 1,289,173 B |

**2^16** (same switches)

| gate | peak | prove wall | proof |
| --- | ---: | ---: | ---: |
| off | **1.56 GiB** | 36.1 s | 1,111,881 B |
| on | 1.66 GiB | 36.3 s | 1,111,881 B |

Reading:

* the **memory** effect is stable at `2^18` (-0.75 GiB, -22 %) but **reverses** at
  `2^16` (+0.10 GiB), so it is not a monotone win;
* the **wall-time** effect is not stable at all: §33 saw the gate make the prover
  *faster* under the rate-1/2 selected default (less bandwidth contention), and
  with rate 1/4 shipped it makes the prover **32 % slower**
  (161 -> 213 s) because the selected worker is now short enough that delaying it
  dominates.

So the gate stays **opt-in** as a memory-first switch, with its honest profile
documented: it trades ~0.75 GiB at `2^18` for ~30 % prove time, and it is not
worth using at `2^16`. Making it a default would have been a regression for the
shipped configuration — which is exactly why the A/B was re-run before flipping it.

## 37. Candidate 3 re-examined: there is no padding waste — the cost is `base_cols`

§34 proposed attacking the selected witness by "not padding the stacked table to
the next power of two". Instrumenting `RingSwitchPackedBitPcs::commit` shows that
hypothesis is **void**: the witness is exact.

At `2^18` (`MAGNETAR_PROBE_GEOM=1`):

```
geom: vars=8191  constraints=4516  padded_rows=8192  base_cols=8192
ring-switch commit: bits=2147483648 (= 2^31)  packed_values=16777216 (= 2^24)
pcs commit: 3.45 s  values=16777216  pcs_log=24
```

* `bits = cycles x base_cols = 2^18 x 2^13 = 2^31` — already an exact power of two,
  so no padding is discarded;
* `packed = 2^31 / 128 = 2^24` field elements — the 128:1 packing is exact too;
* at rate 1/4 the codeword is `2^26` cells = **1 GiB**, which is the
  "`selected witness commit`" bump in §34.

So there is nothing to reclaim from padding. The real number to attack is
**`base_cols = 8192` bits per cycle**:

| quantity | per cycle |
| --- | --- |
| raw witness bits | 8,192 bits = 1 KiB |
| after 128:1 packing | 64 field elements = 1 KiB of message |
| codeword at rate 1/4 | 4 KiB |

The `0.28 / 0.10 GiB` peak cost we accepted for rate 1/4 (§35) is exactly this
codeword, so the rate is already the compression knob available here.

### Why `base_cols` is 8192

`base_cols = (num_vars + 1).next_power_of_two()` of the **mixed** ALU/branch row:
the row carries the union of every opcode class's variables (`vars = 8191`,
`constraints = 4516`), while each cycle instantiates only the one opcode it
executes. The other ~7/8 of the row is structurally zero, and zero bits still cost
commitment space.

That is the actual selected-witness compression project, and it is the same class
as §31: split the mixed row into per-opcode-class segments so a cycle commits only
its own class's columns, or commit the sparse pattern and prove membership with an
extra sum-check. Both change the row layout that Virtual Spartan's proof is built
on, i.e. a protocol change, not a tuning knob.

**Verdict:** candidate 3 as written is not available (no padding). The reachable
version is `base_cols` shrinking, which needs the mixed-row layout redesigned; the
expected prize is large (the selected codeword is the single biggest transient at
1 GiB per `2^18`, and 4 GiB per `2^20` at rate 1/4) but so is the risk.
