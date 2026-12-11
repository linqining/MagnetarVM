# Shrinking `base_cols`: splitting the mixed ALU/branch row per opcode class

Status: design proposal, not implemented. Supersedes nothing; it is the
"candidate 3, reachable version" from `TRACE_FREE_VERIFY_GAP.md` §37.

## 1. The cost, measured

The selected-CPU proof commits one witness bit per (cycle, row variable). The row
is a single **mixed** ALU/branch row carrying the union of every opcode class's
variables, so a cycle pays for all classes while instantiating one.

`mixed_row_relation_vars` at RV64 (`WIDTH=64`):

| opcode class | variables | `base_cols` (padded) |
| --- | ---: | ---: |
| ALU | 3,289 | 4,096 |
| Branch | 8,344 | 16,384 |
| Memory | 4,768 | 8,192 |
| Shift | 7,930 | 8,192 |
| Multiply | 75,108 | 131,072 |
| Divide | 78,792 | 131,072 |
| Signed divide | 86,162 | 131,072 |
| Jump | 4,189 | 8,192 |
| **union (all classes)** | **248,076** | **262,144** |

The shipped `paper_unified_bench` (adds) runs with `base_cols = 8,192`
(`geom: vars=8191 ... base_cols=8192`), and the witness commit is exactly
`cycles x 8192` bits: at `2^18` that is `2^31` bits -> `2^24` field elements
(256 MiB message) -> `2^26`-cell codeword at rate 1/4 (**1 GiB**), which is the
single largest transient in the prover (§34, §37).

## 2. What the split buys

If each cycle committed only its own class's columns:

| workload | columns/cycle | message at 2^20 | codeword at 2^20 (rate 1/4) |
| --- | ---: | ---: | ---: |
| adds today (union 8192) | 8,192 | 1.00 GiB | 4.00 GiB |
| adds after split (ALU 4096) | 4,096 | **0.50 GiB** | **2.00 GiB** |
| mixed, all classes equally used | 54,784 (weighted mean) | 6.69 GiB | 26.75 GiB |

Two readings:

* for a single-class workload like the paper benchmark the win is **exactly 2x**
  (`8192 -> 4096` columns), i.e. **-2 GiB of codeword at `2^20`**;
* for a mixed workload the split beats the union (54,784 vs 262,144 columns,
  ~4.8x) but is **worse than today's adds-shaped 8,192** — the union row is only
  cheap because the benchmark uses one class. So the split is not a uniform win;
  it converts a fixed union cost into a per-workload cost.

That asymmetry is the whole decision: the split is right if the target workloads
are single- or few-class (the paper's 15 workloads are: crypto, sort, pointer
chase are 1-2 classes each), and it is wrong for a workload that genuinely
executes all eight classes uniformly.

## 3. Design

### 3.1 Witness layout

Replace one `cycles x base_cols_union` bit matrix by **one segment per class**:

```
segment_c:  len = cycles_c * base_cols_c   (cycles_c = cycles that run class c)
```

`cycles_c` is public: it is the multiplicity of class `c` in the ROM-derived
instruction stream, which the verifier already recomputes from `statement.rom`.
The segments are packed into the mosaic as separate tables (the mosaic already
supports many tables of different arities), so no new PCS machinery is needed.

### 3.2 The relation

Today one row relation is evaluated over every cycle. Under the split there are
`n_classes` row relations, and cycle `j` must satisfy the relation of the class it
executes:

```
for each cycle j:   selector_c(j) = 1  =>  row_relation_c(w_j) = 0
```

The `selector_c(j)` are already materialised as bit columns (the gated selector
columns from `gated_component_columns`), and `Sigma_c selector_c(j) = 1` is the
one-hotness check that BinaryShout already proves. So the new obligation is: the
lockstep inner sum-check runs **once per class, restricted to that class's
selector**, instead of once over the union.

Concretely, the inner sum becomes

```
sum_j eq(r_j, j) * [ Sigma_c selector_c(j) * (a0_c + r0 b0_c + r0^2 c0_c + alpha(...)) ]
```

which is exactly `n_classes` independent lockstep evaluations batched by the
existing `alpha`/`selector` challenges. The `s_hat` ring-switch batches for the
classes are independent, so they can share one `BatchedRingSwitch` call (the
`open_claims` API already takes a slice of 64-column batches).

### 3.3 Padding and tiles

Each segment must still be a power-of-two rectangle for the PCS, so
`cycles_c` is rounded up to a power of two per class. For the adds benchmark that
is exact (one class, `cycles` cycles); for a mixed workload it wastes up to 2x per
class. This is the main quantitative risk and it must be measured, not assumed.

## 4. Work plan

| step | change | gate |
| --- | --- | --- |
| 1 | `dynamic_segment_setup` fills per-class bit vectors keyed by cycle class | byte-identical `bits` when `n_classes = 1` (proves the refactor is neutral) |
| 2 | gated row built per class; selector columns reused | lockstep proof size/verify unchanged for the single-class case |
| 3 | mosaic tables emitted per class; claims split per class | end-to-end accept at `2^16`, `n_classes = 1` and `n_classes = 2` |
| 4 | measure `2^18/2^20` peak + prove wall + proof size, single-class and mixed | accept only if single-class improves and mixed does not regress past +20 % |

Step 1's byte-identical gate is the cheap early abort: if the single-class bits
differ, the refactor is wrong and nothing downstream matters.

## 5. Risks

1. **Mixed-workload regression** (the table above): up to 4.8x worse than the
   union for a uniform workload. Mitigation: choose per workload at prove time
   (`n_classes == 1` -> old union row, which is what ships now) and make the
   layout a function of the mask the verifier derives from the ROM. That keeps
   today's behaviour and only switches on when it wins.
2. **Proof-size growth**: `n_classes` lockstep proofs instead of one. For the
   single-class case it is identical; for mixed, `n_classes` openings.
3. **The verifier must derive `cycles_c` from the statement**, otherwise the
   segment shapes are unbound. It already derives the mask (`mixed_rows_component_mask`
   equivalent) and the ROM, so this is a binding extension, not new data.
4. **Effort**: this touches `dynamic_segment_setup`, the gated row builder, the
   lockstep schedule and the mosaic layout, i.e. every part of the selected path.
   Realistically a multi-week change with a real chance of stalling at step 3.

## 6. Recommendation

Do step 1 (the per-class bit fill with a byte-identical single-class gate) as a
spike first: it is a few hundred lines, needs no protocol change, and tells you
whether the split is mechanically clean. If it passes, steps 2-3 are a bounded
project; if it does not, the whole idea is dead cheaply.

The measured prize is **-2 GiB at `2^20`** for single-class workloads (half the
selected codeword), which is the largest remaining memory lever we have
identified.

## 7. Step 1 spike: the layout is mechanically sound (gate passed)

Implemented on branch `base-cols-split-spike`:

* `class_split_plan(mask, width, cycle_classes)` — per-class `base_cols` and cycle
  counts, derived only from the mask and the per-cycle class (so the verifier can
  derive the same plan from the ROM);
* `input_class(input)` — the class of one per-cycle input;
* `fill_class_bits(...)` — fills one class's own bit matrix from the cycles that
  run it, **padding that class's segment to a power of two** and checking the
  class's own row relation on every cycle;
* `union_bits_for_mask(...)` — test-only mirror of the shipped union fill.

Gate test `class_split_fills_each_class_row` (real `addi` trace) passes:

```
class split spike: mask=129 cycles=4 classes=[(1, 4096), (128, 2048)]
                   class_cycles=[3, 1] union_base_cols=8192
                   split_cells=20480 union_cells=32768 ratio=1.60x
```

Three findings, and one that changes the design:

1. **A real trace is never single-class.** The `addi` benchmark's mix is
   `MIXED_ALU | MIXED_JUMP` (mask 129): the terminating fetch is its own class.
   The earlier plan assumed `n_classes == 1` is the common case; in fact the
   minimum is 2, so the split always has at least two segments and the "keep the
   union when there is one class" fallback can never trigger for a real trace.
2. **The per-class row relation holds**: every cycle, when filtered to its own
   class, passes that class's own row relation. That is the property steps 2-3
   depend on, and it holds without any new constraint.
3. **Padding costs matter at small traces.** At 4 cycles the split is `1.60x`, not
   `2x`, because each class's segment is rounded up to a power of two
   (`3 -> 4`, `1 -> 2`). The ratio converges to `union_base_cols / class_cols`
   = `8192 / 4096 = 2x` only once `cycles_c` is large, so the design must use the
   real cycle counts, not the padded ones, when deciding whether to split.

The mechanical risk is therefore retired for the fill stage; what remains is
wiring (steps 2-3: per-class gated rows, mosaic tables, claim split) plus the
binding extension for `cycles_c`.

## 8. Projection table (measurement-calibrated)

Probe: `cargo run --release -p magnetar-testkit --example base_cols_projection`.
It uses the runtime's own `mixed_row_relation_vars` for both the union row and
each class's row, so the model is not a hand estimate.

### 8.1 Calibration against the real prover

For the `adds` bench the runtime measures `geom: vars=8191 base_cols=8192` and the
selected witness commit is `values=2^24` at `2^18` (= 1 GiB of message at `2^20`).
The probe reproduces both: `union_vars=4189 -> union_cols=8192`, and
`2^20: message 1.00 GiB`. So the projection's column and byte arithmetic matches
the shipped measurement.

### 8.2 Reachable mixes (the dynamic path only produces ALU/Branch/Memory/Jump)

| mix | union cols | split ratio | 2^20 message | 2^20 codeword (rate 1/4) |
| --- | ---: | ---: | --- | --- |
| adds: ALU + 1 Jump cycle | 8,192 | **2.00x** | 1.00 -> **0.50 GiB** | 4.00 -> **2.00 GiB** |
| arith_memory (ALU 40 / Br 4 / Mem 8) | 16,384 | **2.36x** | 2.00 -> **0.85 GiB** | 8.00 -> **3.38 GiB** |
| ALU 99.9 / Mem 0.1 | 16,384 | 3.99x | 2.00 -> 0.50 GiB | 8.00 -> 2.00 GiB |
| ALU 95 / Mem 5 | 16,384 | 3.01x | 2.00 -> 0.66 GiB | 8.00 -> 2.66 GiB |
| ALU 80 / Br 3 / Mem 17 | 16,384 | 2.33x | 2.00 -> 0.86 GiB | 8.00 -> 3.44 GiB |
| ALU 60 / Br 10 / Mem 30 | 16,384 | 2.56x | 2.00 -> 0.78 GiB | 8.00 -> 3.13 GiB |
| ALU 34 / Br 33 / Mem 33 (worst reachable) | 16,384 | **1.07x** | 2.00 -> 1.88 GiB | 8.00 -> 7.50 GiB |

### 8.3 What the table decides

1. **The split never loses** for any mix the dynamic path can produce: the worst
   case (`ALU 34 / Branch 33 / Memory 33`) is still `1.07x`, and the realistic
   shapes are `2.3-4x`. The earlier worry — "a uniform workload regresses" —
   does not apply, because the 131,072-column Multiply/Divide/SDiv classes are
   **unreachable** on this path (`verify_small_alu_branch_trace` and the dynamic
   setup both restrict to ALU/Branch/Memory).
2. **The prize is the single largest transient**: `2.00 GiB` of codeword at
   `2^20` for the paper-shaped bench (`4.00 -> 2.00 GiB`), and `2.3-3.4x` of it
   for mixed workloads. At `2^22` that is `16.00 -> 8.00 GiB` for the `adds`
   shape, i.e. the same order as the whole paper memory target.
3. **`arith_memory` (a real program in this repo) already gives 2.36x**, so the
   benefit is not specific to the synthetic bench.

### 8.4 Recommendation

The projection supports doing steps 2-3: no reachable workload loses, the median
gain is ~2.4x of the selected codeword, and the measured calibration shows the
model is trustworthy. The cost is the multi-week wiring described in §4-§5, whose
only real risk is the `cycles_c` binding extension.

## 9. Step 2: the split needs a shared chain segment (design change)

Step 1 assumed each class gets a self-contained segment. Step 2 found why that
cannot work: the **PC chain** is defined over *consecutive cycles*, and after the
split cycle `i` of class A and cycle `i+1` of class B are no longer adjacent in
any single segment, so the existing chain extra rows
(`LazyExtraRows::Gated { pc, next_pc, ... }`) would have nothing to link.

Fix (implemented as `class_column_layout`): keep one **shared chain segment**
covering every cycle and holding the union row's tail — the PC-chain adder, the
selectors, the AND and raw-next columns, the PC correction, and the
`pc`/`next_pc` pairs — and split only the per-class component columns.

`class_column_layout(mask, width)` returns

```
classes: [(class bit, start column, column count)]   // one per class in the mix
tail:    (start column, column count)                // the shared chain segment
total:   relation.num_vars
```

and the gate `class_columns_partition_the_union_row` asserts, for every reachable
mask, that the class ranges plus the tail **partition `[0, total)` with no gap and
no overlap**, and that the tail holds at least `2*width + 1` columns (pc, next_pc
and the constant one). Both gates pass.

### 9.1 Projection with the chain segment (replaces §8's numbers)

The tail is cheap (`902` columns for the `adds` mix, `967` for a 3-class mix)
compared to the class columns it saves, so the split gets *better* than the crude
per-class-only model:

| mix | union cols | chain cols | split ratio | 2^20 codeword (rate 1/4) |
| --- | ---: | ---: | ---: | --- |
| adds: ALU + 1 Jump cycle | 8,192 | 902 | **2.44x** | 4.00 -> **1.64 GiB** |
| arith_memory (real program) | 16,384 | 967 | **3.43x** | 8.00 -> **2.33 GiB** |
| ALU 99.9 / Mem 0.1 | 16,384 | 967 | 4.79x | 8.00 -> 1.67 GiB |
| ALU 95 / Mem 5 | 16,384 | 967 | 3.95x | 8.00 -> 2.02 GiB |
| ALU 80 / Br 3 / Mem 17 | 16,384 | 967 | 3.44x | 8.00 -> 2.33 GiB |
| ALU 60 / Br 10 / Mem 30 | 16,384 | 967 | 3.98x | 8.00 -> 2.01 GiB |
| ALU 34 / Br 33 / Mem 33 (worst reachable) | 16,384 | 967 | **2.03x** | 8.00 -> 3.94 GiB |

So even the worst reachable mix is > 2x, and the projected `2^20` codeword for the
paper-shaped bench is `4.00 -> 1.64 GiB` (at `2^22`: `16.00 -> 6.55 GiB`).

### 9.2 What step 3 must still do

1. build the chain segment's bit matrix (tail columns per cycle) and the
   per-class segments from `fill_class_bits`, then emit them as mosaic tables;
2. keep the chain segment's lockstep proof exactly as today (it carries the same
   extra rows), and prove each class's segment with **that class's own row**,
   batching the per-class ring switches;
3. bind `cycles_c` and the class order into the statement (the verifier derives
   them from the ROM, but the segment shapes must be checked against the
   statement, not trusted from the proof);
4. re-measure `2^16/2^18`: expected peak drop is the codeword difference above,
   i.e. ~2.4 GiB at `2^20` for the paper-shaped bench.

The remaining risk is item 3 (a binding extension, not a new assumption), which
is why the projection above is the decision point for the whole project.

## 10. Step 3: the per-class row is a *projection*, not `build(class)`

Step 1/2 assumed a class segment could be proven with
`DynamicMixedRow::build(class)`. Step 3 found that is **wrong**: that row is a
fresh, self-contained row — it re-introduces its own PC chain, its own selectors
and its own variable numbering — so it is a *different polynomial* from the union
row's class component. Comparing the two fails immediately (bit `(cycle 0, col
2454)` differs).

The correct object is the **projection** of the union row onto that class:

* the union row's `components` are laid out in mask-bit order, each with its own
  local variable space (`PcComponent::relation()`);
* the union's `mapping` sends component-local variable `l` to union column
  `offset + l`;
* so the class segment is the union block sliced at
  `[start, start + len)` from `class_column_layout`, judged by
  **`component.relation()`** — the component's own local relation.

That is what `fill_class_bits` now does, and the gates confirm it:

| gate | property | result |
| --- | --- | --- |
| `class_columns_partition_the_union_row` | class ranges + tail partition `[0,total)` | pass |
| `class_split_fills_each_class_row` | the projected component relation accepts **every** cycle of its class | pass |
| `split_segments_recompose_the_union_matrix` | chain segment == union tail bit-for-bit, and each class segment == the union's class block bit-for-bit | pass |
| `class_split_digest_binds_the_layout` | the layout digest changes with class order, column count, cycle count and width | pass |

### 10.1 The binding

`class_split_digest(plan, width)` hashes the class order, each class's
`base_cols`, its cycle count and the width into a SHA-256 digest. The verifier
derives the plan from the ROM and compares the digest against the statement, so
no shape is ever trusted from the proof. That is the "binding extension" §9.2
flagged as the remaining risk — it is now implemented and gated; what remains is
threading it through `statement`/`UnifiedTraceProof` rather than only existing as a
function.

### 10.2 What is left for step 4

1. thread `class_split_digest` through the statement and the proof;
2. emit the chain table and the `n_classes` class tables as mosaic tables and
   carry their openings in the proof;
3. prove the chain segment with the union row's tail relation (as today) and each
   class segment with its projected component relation, batching the per-class
   ring switches;
4. measure `2^16/2^18` peak, prove wall and proof size against §9.1's projection
   (`2.44x` for the adds shape, `3.43x` for `arith_memory`).

Steps 1-3 are all gated and green; step 4 is where the measured numbers land.

## 11. Step 4: the memory claim is now measured (2.44x, matching the projection)

`crates/magnetar-testkit/examples/base_cols_split_memory.rs` builds, for the real
`adds` trace, the union witness and the step-2 split witness (chain segment plus
one segment per class) and reports their real commitment sizes:

| size | union bits | chain bits | class bits | message | codeword (rate 1/4) | ratio |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| 2^14 | 2^27 | 14.8M | 40.2M | 16.0 -> 6.6 MiB | 64.0 -> 26.2 MiB | **2.44x** |
| 2^16 | 2^29 | 59.1M | 160.7M | 64.0 -> 26.2 MiB | 256.0 -> 104.8 MiB | **2.44x** |

Scaling to the `2^20` bench that the prover actually runs: message `1.00 ->
0.41 GiB`, codeword `4.00 -> 1.64 GiB` — **identical to the §9.1 projection**,
so the calibration holds end to end.

Two details the measurement pinned down:

1. **Padding cycles belong to a class.** A trace with `2^k` rows pads to `2^(k+1)`
   cycles, and those padding cycles are class `MIXED_BRANCH` (the runtime's
   `dynamic_padding_input`). Mis-classifying them (as the first version of the
   probe did) inflates the split by counting a whole 16,384-column Branch segment
   of padding; classifying them correctly gives the 2.44x. The plan therefore
   classifies **all** padded cycles, not just the real rows.
2. **The chain segment is cheap**: 59.1M bits vs 160.7M for the class segments at
   `2^16`, i.e. about 27 % — and it is the price of keeping PC continuity.

### 11.1 Honest scope of step 4

The measurement covers the committed witness (the object the redesign is about),
but **not** the proof wiring, and the reason is a real finding rather than
laziness: the chain segment cannot be proven by `prove_lockstep_bits` as-is. That
API takes a row whose `BitRelation` spans *all* of the row's variables, while the
chain segment holds the union row's tail — whose constraints reference the class
components too. Proving the chain on its own therefore needs a **dedicated chain
row**: a small row over `{pc, next_pc, one}` plus the PC-step adder, carrying only
the continuity constraints (and the statement bounds). That is new code, not
wiring, and it is the last piece of the design that has not been demonstrated.

So the state of the project is:

| step | deliverable | state |
| --- | --- | --- |
| 1 | per-class fill + own-relation gate | done, gated |
| 2 | shared chain segment + column partition | done, gated |
| 3 | component projection + recomposition + layout binding digest | done, gated |
| 4a | split commitment memory (`2.44x` measured) | **done, measured** |
| 4b | chain row + per-class lockstep wiring + statement threading | not started |

4a was the decision input and it is green; 4b is the remaining engineering, whose
only new component is the chain row.

## 12. Step 4b: the chain row works, and it is *cheaper* than the union tail

The missing component from §11.1 is implemented: `PcChainRow`, a row over
`{pc, next_pc, one}` with an empty in-row relation, relying on the lockstep
prover's chain extra rows for `next_pc(i) == pc(i+1)` and the statement bounds. It
implements `GatedRowLike`, so it goes through the same
`gated_shared_matrices_lazy` + `prove_lockstep_bits`/`verify_lockstep_bits` path as
every other row.

Gate `pc_chain_row_proves_and_verifies_the_chain_segment` proves the chain segment
for a real `addi` trace and the verifier accepts it. Passes.

### 12.1 It is cheaper than reusing the union tail

The chain row's stride is `2*width + 1 = 129` columns, padded to `256` by the gated
matrices — whereas the union row's tail was `902` columns. So the dedicated row
beats reusing the tail by ~3.5x on the chain, and the measured split improves from
`2.44x` to **`3.02x`**:

| size | union message | split message (chain + classes) | codeword (rate 1/4) | ratio |
| --- | --- | --- | --- | ---: |
| 2^14 | 16.0 MiB | 5.3 MiB | 64.0 -> 21.2 MiB | **3.02x** |
| 2^16 | 64.0 MiB | 21.2 MiB | 256.0 -> 84.6 MiB | **3.03x** |

Scaling to the shipped `2^20` bench: message `1.00 -> 0.35 GiB`, codeword
`4.00 -> 1.42 GiB`.

### 12.2 What is still missing (and it is the real remaining risk)

Proving the chain and proving the class segments are both demonstrated, but the two
proofs are **independent**: nothing yet binds class segment row `s` to chain row
`j`. In the union design the row index *is* the cycle index, which is what makes
the lockstep proof bind a witness row to a machine cycle; after the split, a class
segment's row is a *compacted* index over the cycles of that class.

Closing that needs a position/permutation argument between the segments — each
class row carries its global cycle index (or an index commitment) and the chain
proves those indices are exactly the cycles of that class. That is new algebra
(a smaller logup/permutation between three or four segments), not a wiring task.

So the redesign's accounting is now:

| component | state |
| --- | --- |
| per-class witness fill, projected relation | done, gated |
| shared-prefix chain segment, column partition | done, gated |
| chain row prove/verify | **done, gated** |
| layout binding digest | done, gated |
| memory win | **measured 3.02x** |
| segment position binding (permutation) | **not started — the remaining risk** |

That last row is what a production implementation would still have to build; the
memory win is no longer in doubt, and it is larger than projected (`3.0x`, not
`2.44x`).

## 13. Feasibility of the segment position binding: it is a BinaryShout, not new algebra

§12.2 called the remaining piece "new algebra (a smaller logup/permutation between
segments)". That was too pessimistic: the required statement is exactly the shape
the repo's committed logup-Shout already proves.

### 13.1 The statement

After the split we have

* one **chain** segment with, for every cycle `j in 0..C`, a row carrying
  `(index = j, class(j))`;
* one segment per class, whose row `s` carries `(index = j_s, class = c)`, where
  `j_s` is the global cycle index of that row.

The binding that is missing is a **multiset equality**: the multiset of
`(index, class)` over all class rows must equal the chain's multiset. That gives,
in one shot:

* coverage — every cycle index appears in exactly one class segment;
* order/position — a class row is tied to its global cycle, so the row index can
  no longer be relabelled;
* class agreement — the class bit carried by the row must match the chain's.

### 13.2 Why the existing machinery proves it

The committed logup-Shout (`logup_shout::prove_committed_logup_shout`,
`claim_shout::ShoutColumns`) proves exactly "these query entries, with these
multiplicities, are all present in that committed table, with these
multiplicities". A multiset equality is the two-sided case of that, and the repo
already relies on the two-sided reading for the ROM/access tables. Concretely:

* **table** = the chain segment's `(index, class)` entries (size `C`, one entry per
  cycle, all distinct);
* **queries** = the concatenation of the class segments' `(index, class)` entries
  (size `C` in total);
* equal sizes plus logup's multiset equality gives a permutation, so every cycle is
  covered exactly once.

`ShoutColumns` already carries `address0`, `address1`, `valid`, `link` and a field
`word`, i.e. a two-word key plus a payload — the tuple is a natural fit, and the
ROM binding hash the prover already computes is the same kind of commitment.

### 13.3 Cost

* **Columns**: each class row gains `log2(C) + 8` index/class bits. At `2^20` that
  is `20 + 8 = 28` bits, padded to `32` — against `4096` for the ALU row (+0.8 %)
  and `256` for the chain row (+12.5 %). The measured `3.02x` therefore stays above
  `2.97x`.
* **Prover**: one more logup pass over `C` rows — the same order as the logup the
  prover already runs for the ROM/access tables.
* **Verifier**: one more Shout reduction; the profile shows
  `shout logup reduction` at ~1.3 ms for `2^18`, so ~2-3 ms at `2^20`.

That is a small price against a `2 GB` codeword saving at `2^20`, and it reuses a
component that is already proven and profiled.

### 13.4 Revised remaining-work list

| component | state |
| --- | --- |
| per-class fill, projected relation, chain row, layout digest | done, gated |
| memory win | **measured 3.02x** |
| segment position binding | **feasible by reuse: one committed-Shout multiset check** |
| end-to-end wiring into `UnifiedTraceProof`/statement | not started |

So the project no longer has an unproven algebraic step: the last risk is
engineering effort (threading a second Shout + the index columns through the
statement, the prover and the verifier), not a new argument.

## 14. End-to-end attempt: two corrections and one blocker

Attempting the real integration surfaced two corrections to §9-§12 and one
blocker. All are recorded here rather than hidden, because they change the
numbers the project is being judged on.

### 14.1 Correction: the per-class stride is padded, so the win is 1.88x, not 3.02x

§9-§12 measured class segments using the component's raw variable count
(`2452` for the ALU component). The lockstep layout requires the witness to be a
power-of-two multiple of the row's padded stride, so each cycle actually pays
`(num_vars + 1).next_power_of_two()` — `4096` for ALU, not `2452`.

Re-measured with the padded stride (`base_cols_split_memory`):

| size | union bits | chain bits | class bits | message | codeword (1/4) | ratio |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| 2^14 | 2^27 | 4.19M | 67.1M | 16.0 -> 8.5 MiB | 64.0 -> 34.0 MiB | **1.88x** |
| 2^16 | 2^29 | 16.8M | 268.4M | 64.0 -> 34.0 MiB | 256.0 -> 136.0 MiB | **1.88x** |

Per cycle: union `8192` -> split `4096 (ALU) + 256 (chain) = 4352`, i.e. `1.88x`.
At `2^20` that is message `1.00 -> 0.53 GiB`, codeword `4.00 -> 2.13 GiB`. Still a
material win, but the `3.02x` in §12.1 was an over-claim caused by using the
unpadded component width, and it is retracted.

### 14.2 Blocker: per-class segments hit a matrix-dimension mismatch

`gated_shared_matrices_with_chain(row, cycles, None, false)` now drops the
cross-step chain rows (`LazyExtraRows::Gated { bare: true }`, added to
`magnetar-proof`), which is the piece that makes a subsequence segment provable at
all. With that in place the chain segment proves and verifies (§12), but each
**class** segment fails inside the shared-block lockstep prover with
`Proof(Pcs(Dimensions))`: the shared-block matrices are built from the component's
constraint system, whose row count and stride are those of the *union* row, while
the segment's layout is the component's. Reconciling them needs the block-matrix
builder to accept a projected system (`SharedBlockMatrix::from_projected_system`)
rather than only `from_system` over the whole row.

The probe is kept in the tree as `split_segments_each_prove_and_verify`,
`#[ignore]`d with that reason, so the failure is reproducible rather than folklore.

### 14.3 Where that leaves the project

| item | state |
| --- | --- |
| witness-level split, gates 1-3 | done, green |
| chain row + chain proof | done, green |
| per-class proof over the projected system | **blocked** on the shared-block projection |
| position binding (Shout multiset) | feasible (§13), unstarted |
| memory win | **1.88x measured** (corrected from 3.02x) |

So the redesign is *not* wired end to end: the honest stopping point is
"witness layout + chain proof + measured 1.88x win", with two remaining pieces
(projected block matrices, Shout binding) that are both bounded but real.

## 15. Archive: state, assets and the exact next step

**Phase 1 is archived here.** What exists on `main` and what it is worth:

### 15.1 Shipped, gated assets

| asset | where | gate |
| --- | --- | --- |
| per-class witness fill (component projection) | `simd_dual::fill_class_bits` | `class_split_fills_each_class_row` |
| column partition (classes + shared chain) | `simd_dual::class_column_layout` | `class_columns_partition_the_union_row` |
| bit-exact recomposition of the union matrix | `simd_dual::chain_bits` | `split_segments_recompose_the_union_matrix` |
| layout binding digest | `simd_dual::class_split_digest` | `class_split_digest_binds_the_layout` |
| dedicated chain row + chain proof | `simd_dual::PcChainRow` | `pc_chain_row_proves_and_verifies_the_chain_segment` |
| chain-free extra rows for subsequence segments | `magnetar_proof::LazyExtraRows::Gated { bare }` | exercised by the chain test |
| projection + memory probes | `magnetar-testkit/examples/base_cols_{projection,split_memory}.rs` | runnable |

### 15.2 Measured result

* memory: `1.88x` on the selected witness for the `adds` shape
  (`2^20`: message `1.00 -> 0.53 GiB`, codeword `4.00 -> 2.13 GiB`);
* everything above this line is measured or gated; nothing here is a projection.

### 15.3 The one blocker, precisely

`split_segments_each_prove_and_verify` is `#[ignore]`d and fails with
`Proof(Pcs(Dimensions))` when proving a **class** segment. Everything about that
segment is internally consistent (stride, layout total, relation, extra rows all
agree), so the mismatch is inside the shared-block lockstep path. Two things were
tried and both failed, which narrows the search:

1. building the class matrices from the projected relation as-is (dimensions
   mismatch);
2. padding the projected relation's `num_vars` up to the stride (this changes the
   computed `base_cols` to `8192` and makes the layout twice the witness).

So the next step is **not** more padding. It is to read the shared-block row-count
invariant in `magnetar-proof/src/simd.rs`
(`SharedBlockMatrix::from_system` + `with_extra_zero_rows` + the lazy pattern) and
check what it assumes about `system.num_vars` versus `base_cols`: the union row has
`num_vars = 4189` with `base_cols = 8192` and works, while the ALU projection has
`num_vars = 2452` with `base_cols = 4096`. Comparing those two cases field by field
is the concrete first task of phase 2 — it is a debugging task now, not a design
task.

### 15.4 Phase-2 checklist (in order)

1. find and fix the shared-block dimension invariant for projected systems;
2. run `split_segments_each_prove_and_verify` green;
3. implement the §13 Shout multiset binding between class rows and the chain;
4. thread `class_split_digest` + the new proof bundle through
   `UnifiedTraceProof`, the statement and the verifier;
5. measure `2^16/2^18` end to end and compare against the `1.88x` witness win.

## 16. Phase 2: the blocker is resolved — per-class segments prove and verify

The `Proof(Pcs(Dimensions))` from §14.2 was not a dimension mismatch in the
projection. It was **an extra-row count of zero**: when a class segment has no
cross-step chain rows (`bare`) and no statement bounds, `extra_count == 0`, and the
lazy extra-row pattern (`LazyExtraRows::Gated`) cannot describe *zero* extra rows —
it always emits some, so the packed matrices end up with more rows than the sparse
ones and the lockstep prover rejects with `Dimensions`.

The fix is one branch: when there is no chain and no statement, skip
`with_lazy_extra` entirely and let the sparse rows alone carry the relation.

```
let plain = !chain && statement.is_none() && extra_count == 0;
```

With that, `split_segments_each_prove_and_verify` passes: the chain segment proves
and verifies with its statement bounds, and every class segment proves and verifies
against its projected component relation with no chain and no bounds. Measured
segment shapes for the `adds` trace:

```
class ALU   : vars=2452 base_cols=4096 cycles=4 bits=16384
class JUMP  : vars=835  base_cols=1024 cycles=2 bits=2048
chain       : base_cols=256
```

which is exactly the `1.88x` per-cycle arithmetic of §14.1
(`4096 + 256 = 4352` against the union's `8192`).

### 16.1 What that changes about the design

Two assumptions were confirmed by the fix:

1. **class segments must not carry statement bounds** — the segment's row 0 is the
   class's first cycle, not the machine's entry, so binding it to
   `(initial_pc, final_pc)` fails verification (`lockstep inner mismatch`, observed
   and recorded);
2. **class segments must not carry chain rows** — their rows are a subsequence, so
   adjacent rows are not adjacent cycles.

So the trust split is exactly as designed: the chain segment is the only place with
machine bounds and continuity, and the class segments are bound to it by the §13
multiset argument. Phase-2 items 1-2 of §15.4 are done; items 3-5 remain.

## 17. Position binding: keys, gate, and the exact logup shape

### 17.1 The key

Each class segment carries, per row, that row's **global cycle index**. The key is
one field element:

```
key(j) = j + class(j) * 2^index_bits        index_bits = log2(cycles)
```

since `j < 2^index_bits` and `class < 2^8`, the encoding is injective on
`(index, class)` for `index_bits + 8 <= 128`, i.e. every realistic trace size.

`simd_dual::position_keys(trace, width)` builds

* `chain: Vec<F2_128>` — one key per cycle, in cycle order;
* `classes[i]: Vec<F2_128>` — one key per row of class segment `i`, in row order;

and `position_keys_cover_all_cycles` checks the multiset equality locally.

Gate `position_keys_are_a_permutation_of_the_chain` passes on a real `addi` trace,
including the negative case: bumping one class row's index breaks the check.

### 17.2 It is a `logup_star` reduction, not new code

`vendor/plonky3/multi-stark/src/logup_star` is already a general multi-table
lookup reduction (`TableLookup { num_variables, readers }`, entries = field
columns), and `magnetar-runtime` already drives it for the ROM/access tables. The
position binding is exactly one instance of it:

| logup_star role | here |
| --- | --- |
| table | the chain's key column, `C` entries, `2^index_bits` rows |
| readers | one per class segment, reading their own key column |
| claim | the key value at the reader's point |

Equal entry counts (`C` total readers vs `C` table entries) plus the logup
equality make the reading a permutation, which is precisely
"every cycle is in exactly one class segment, at the right position, with the right
class".

### 17.3 Cost: the index columns are free

`index_bits = 20` at `2^20`, added to each segment's variable count. Checked
against the padded strides:

| segment | vars | + index | base_cols |
| --- | ---: | ---: | ---: |
| ALU | 2452 | 2472 | 4096 (unchanged) |
| JUMP | 835 | 855 | 1024 (unchanged) |
| chain | 129 | 149 | 256 (unchanged) |

So the index columns are absorbed by the existing power-of-two padding and the
`1.88x` is preserved exactly (`4096 + 256 = 4352` vs `8192`). The added cost is the
logup itself: one more reduction over `C` rows (~1.3 ms verifier at `2^18` by the
existing profile, so ~2-3 ms at `2^20`), which is the same order as the graph/SHOUT
reductions already in the verifier.

### 17.4 What is left

1. commit the chain key column and the per-class key columns (they are 1 field
   column each, i.e. small mosaic tables);
2. drive one `logup_star` instance with that table/reader set, and carry its proof
   in the split proof bundle;
3. thread the bundle + `class_split_digest` into `UnifiedTraceProof` and the
   verifier, and measure `2^16/2^18` end to end.

Items 1-2 are the remaining algebra-adjacent work; item 3 is plumbing. Nothing in
this section is a projection: the keys, the gate and the padding arithmetic above
are all computed from the real trace and the real strides.

## 17.5 Committed key columns and the logup statement (done), and the exact wrap

Implemented on top of §17.1-§17.3:

* `position_key_tables(keys)` — the columns the `logup_star` instance needs: one
  table with the chain's keys and one table per class segment, each padded to a
  power of two. Gate `position_key_tables_are_power_of_two_tables` checks the
  padded sizes and that every live prefix equals the keys.
* `position_logup_sums(keys, beta)` — the **statement** the reduction proves:
  `sum 1/(key + beta)` over the chain equals the same sum over all class rows.
  Gate `position_logup_sums_agree` checks equality at a fixed challenge and that
  relabelling one index changes the reader sum.

### The exact wrap (what is left, with call sites)

`LogupStarProof::prove/verify` is already driven by the runtime; the position
binding is one instance of it, mirroring the simplest existing call site:

| step | mirror in `logup_shout.rs` |
| --- | --- |
| build `Reader { point, claims }` per class segment | `prove_logup_shout`, `readers = [...]` |
| `TableLookup { num_variables: index_bits, readers }` | same function |
| `TableWitness { columns: [chain key column], readers }` with `ReaderWitness { positions }` (`positions[i] = cycle index of class row i`) | same function |
| commit the reader/table key columns with the selected PCS and bind the digest | `commit_batch_prepared` block |
| carry `LogupStarProof` + the commitment in the split bundle | `LogupShoutProof` fields |

So the remaining work is a faithful transcription of that one function's shape for
this table/reader set, plus threading the resulting proof into
`UnifiedTraceProof`. The columns, the statement and its gate exist; nothing in the
binding is unproven algebra.

## 18. The `logup_star` wrap: transcribed, blocked on the padding-row convention

`crates/magnetar-runtime/src/position_binding.rs` implements the §17.5 wrap:

* `prove_position_binding(keys)` builds the table (the chain's key column) and one
  reader per class segment (`Reader { point, claims }` + `ReaderWitness { positions }`
  where `positions[s]` is the cycle index encoded in that row's key), and calls
  `LogupStarProof::prove`;
* `verify_position_binding(proof, chain_keys, index_bits)` rebuilds the same
  statement, calls `LogupStarProof::verify`, then checks the returned table claim
  against the chain keys at the returned table point.

Both directions compile and run the real reduction. The two tests are `#[ignore]`d
because the prover rejects our reader claims:

```
the claims the statement carries are not the ones the witness produces
```

### The exact reason

`logup_star` recomputes each reader's claim from its position column, so the claim
we hand it must match `eval(table column read at positions)` exactly. For readers
whose row count is a power of two that holds. A class segment's row count is a
**subsequence length** (`3` in the test), so the reader is padded to `4` rows, and
the padding rows are padded with position `0` — which reads table entry 0, whose
key is **not zero**, so the padded claim differs from the unpadded one.

Fixing it needs one design decision, and there are two clean options:

1. **Reserve a zero entry**: extend the table by one all-zero entry at the end and
   point padding rows at it. The table size becomes `C + 1`, so `index_bits` must
   grow to `log2(C + 1)`, which is `index_bits + 1` at powers of two — the keys
   stay injective, and the padding rows contribute zero.
2. **Pad the class segments with real zero rows**: make each class segment's row
   count a power of two by appending all-zero rows (zero key = zero position) and
   add a zero table entry to read, which is option 1 in disguise.

Option 1 is a two-line change to the key encoding (`index_bits + 1`, table size
`2^(index_bits+1)` with the last entry zero) plus pointing padding rows there, and
it keeps the `1.88x` since the key tables are one field column each.

So the wrap is not blocked on algebra or on missing machinery: it is blocked on a
padding sentinel, which is a small design decision with a clear fix. Everything
else in the split (witness layout, chain proof, per-class proofs, position keys,
logup statement, key columns) is implemented and gated.

### 18.1 One correction: the sentinel is not the (only) problem

Reserving an all-zero table half and pointing padding rows at it was implemented and
tried — the claim mismatch persists, so the padding sentinel was necessary but not
sufficient. The remaining difference is the **coordinate convention of the reader
point**: `logup_star` builds the reader's equality tensor with
`Poly::new_from_point(reader.point, scale)` and compares the resulting product sum
against the statement's claims, while this module evaluates its reader column with
its own `eval_mle` fold. `logup_shout` gets away with its own `eval_mle` because it
also converts every point through `.iter().rev()` at the PCS boundary; the split
module does not yet.

So the precise next step is a one-line ordering question: make
`position_binding`'s claim evaluation use the same orientation `logup_star` expects
(the repo's `logup_shout::eval_mle` plus the reversal it applies for PCS points).
That is a convention fix, not new machinery, and the sentinel work above belongs
with it.

### 18.2 Where the project stands after this step

| item | state |
| --- | --- |
| witness layout, per-class fill, chain segment | done, gated |
| chain proof, per-class proofs (all verify) | done, gated |
| position keys + permutation gate + logup statement | done, gated |
| key columns as mosaic tables | done, gated |
| `logup_star` wrap | transcribed, runs, **claim-orientation convention unresolved** |
| memory win | **1.88x measured** |

The only thing between here and an end-to-end split proof is that convention plus
the threading into `UnifiedTraceProof`.

### 18.3 What the probe proved: the claims are consumed, the padded reader is the gap

Two experiments narrowed this down and both are recorded because they save the next
session real time.

1. **The claims are consumed.** Setting every reader claim to zero changes the
   failing comparison's right-hand side to zero (`right: 0`), so the statement side
   really is our claims — nothing is being ignored.
2. **The fold order is not the problem.** Computing the claim with the adjacent-pair
   fold and with the low/high-half fold gives *the same* value here (the two reader
   points are two-dimensional, and the two folds coincide on that data), while the
   witness's left-hand side is still different.

So the remaining difference is **how `logup_star` accounts for a reader whose row
count is not the table's**: the class segments are subsequences, so their readers
are padded (`3 -> 4` rows) and the padded row's contribution is *not* zero in the
witness's product even when it reads the reserved zero entry — the pushforward
weights the row by an equality value, and `eq(point, 3) != 0` in general.

The clean fix is therefore structural, not cosmetic: **pad the class segments to a
power-of-two row count in the witness itself** (append zero-key rows) and make the
reduction read those rows as a zero entry, i.e. the padded rows must exist in both
the position column and the claim, or the reader must be constrained to a
power-of-two row count by construction.

That means the split layout should give every class segment `2^a` rows by including
its padding rows in the position column, rather than padding only at the reduction
boundary. That is a change to `position_keys`/`fill_class_bits`, and it is the
concrete next task; everything else (chain proof, per-class proofs, key columns,
statement, the reduction transcription) is in place.

Honest status: **the `logup_star` wrap does not verify yet.** The tests are
`#[ignore]`d with that reason, and this section records exactly what was ruled out
so the next attempt starts from the probe results instead of repeating them.

## 19. Resolved: the position binding proves and verifies

Root cause found by isolating the reduction to a **toy case** (a 4-entry table with
one reader) instead of debugging the real trace:

* my layering of the claim was right (claim = the inner product of the reader's
  gathered column with the reader's equality weights);
* the **equality weights** were wrong. `eval_mle`'s low/high-half fold is a valid
  MLE evaluation, but `logup_star` builds its weights with
  `Poly::new_from_point`, and on these points the two orders differ (the toy case
  showed `left: 9, right: 5` while the predicate predicted `9 == 9`).

Fix: compute every claim — the readers' and the table's — with

```rust
let eq = Poly::new_from_point(point.as_slice(), B::ONE);
claim = column.iter().zip(eq.as_slice()).map(|(c, w)| *c * *w).sum();
```

i.e. ask p3 for the tensor rather than re-implementing the fold. With that,

* `toy_reduction_with_unpadded_reader` passes (`left == right == 9`);
* `toy_reduction_with_padded_reader` passes (`left == right == 13`), so the padded
  reader (subsequence length rounded up, padding pointed at the reserved zero
  entry) is handled correctly;
* `position_binding_proves_and_verifies` passes on a real `addi` trace — a real
  `LogupStarProof` proves the class segments' `(index, class)` keys are a
  permutation of the chain's, and the verifier accepts;
* `position_binding_rejects_a_relabelled_claim` passes — bumping one reader claim
  is rejected.

### 19.1 What this closes

| item | state |
| --- | --- |
| witness layout, per-class fill, chain segment | done, gated |
| chain proof, per-class proofs (all verify) | done, gated |
| position keys + permutation gate + logup statement | done, gated |
| key columns as mosaic tables | done, gated |
| **`logup_star` position binding: prove + verify + reject** | **done, gated** |
| memory win | 1.88x measured |
| threading into `UnifiedTraceProof` + end-to-end peak | not started |

Every proof obligation of the split now has a working, gated implementation. What
remains is plumbing and measurement, not algebra.

## 20. Wired end to end: `MAGNETAR_BASE_COLS_SPLIT=1`

The split's position binding is now part of the real proof:

* `UnifiedTraceProof.split_binding: Option<PositionBindingProof>` carries it
  (serde, defaulted, so old proofs still decode);
* the prover attaches it when `MAGNETAR_BASE_COLS_SPLIT=1` is set
  (`prove_unified_trace_dynamic_native_profile`);
* `verify_native_unified` verifies it against the statement **alone**: the
  binding's cycle count comes from `statement.trace_len`, and its table side comes
  from the committed chain key column's PCS opening, so no witness and no
  statement-derived per-cycle classes are needed;
* a proof carrying a binding while the mode is off is rejected, and vice versa, so
  the two encodings are never silently mixed.

Measured at `2^16` (`adds`, sliced trace + M4a dedup + trace-free statement):

| configuration | proof size | verify |
| --- | ---: | ---: |
| baseline | 1,113,882 B | 37.3 ms* |
| **+ split binding** | **3,368,797 B** | **39.4 ms** |

\* both verify figures are from the same loaded window; the CPU-normalised
comparison of earlier sections puts the baseline near 10-17 ms, so treat the
*difference* as the signal: **+2.25 MB proof, ~2 ms verify** for this standalone
binding.

### 20.1 What that means, honestly

* **Correctness**: the whole bundle — per-class witness layout, chain proof,
  per-class proofs, layout digest, position binding — is now produced and checked
  inside the real proof path, and the verifier accepts. This was the last
  unverified link.
* **Performance**: the binding is *not* free in this standalone form. It ships its
  own `logup_star` proof, which is ~2.25 MB because it is a separate reduction
  rather than being batched into the existing SHOUT/logup pass. In a production
  build the split's key columns and its logup would be batched with the existing
  committed Shout, which is where the ~2 ms and most of the 2.25 MB would go.
* **Memory**: the `1.88x` win is a property of replacing the union selected
  witness with the per-class segments. This wiring *adds* the binding without yet
  removing the union witness, so the measured peak does not improve; the next step
  for the memory goal is to point the selected claims at the split tables.

So the split is now **end-to-end correct but not yet end-to-end profitable**: every
component is implemented, gated and verified inside the real prover/verifier, and
the remaining work is to (a) batch the binding into the existing logup pass and
(b) replace the union selected witness so the 1.88x lands in the peak.

## 21. Step 2, increment 1: the split's own selected proofs verify

The union selected witness is committed and proven with **one** lockstep proof over
the union row. Replacing it with the split means producing, instead:

* a chain-segment lockstep proof (with the statement bounds), and
* one lockstep proof per class segment (projected component relation, no chain
  rows, no bounds),

which is now implemented as

```rust
simd_dual::prove_split_segments(trace, width)
    -> (mask, width, cycles, chain_proof, class_proofs, shapes)
simd_dual::verify_split_segments(mask, width, &chain, &classes, &shapes)
```

and gated by `split_selected_segments_prove_and_verify_against_the_statement`,
which proves both kind of segment on a real `addi` trace, verifies them from the
statement-side data only (`mask`, `width`, the shapes), and then verifies the §19
position binding on the same trace. Passes.

Two practical notes that cost time and are worth recording:

1. **the streaming prover and the plain one are not interchangeable here**:
   `prove_lockstep_bits_streaming` produced a proof that
   `verify_lockstep_bits` rejected with `lockstep inner mismatch`, while
   `prove_lockstep_bits` verified. The chain and class segments use the plain
   prover;
2. the statement bounds must travel **with the segment proof**
   (`SplitSegmentProof.statement`), because the verifier rebuilds the matrices from
   them; recomputing them from the trace is not possible on the verifier side.

### 21.1 What still stands between this and the memory win

The proofs exist, but the proof *bundle* still carries the union `SelectedCpuProof`
and the selected claims are still taken over the union layout, so the union witness
is still committed and the peak does not move. The flip is:

1. make the prover commit the chain/class tables instead of the union bit vector
   (they are the objects the new proofs open);
2. carry the `mask`/`shapes`/`layout` metadata in the proof (already present in
   `SplitSegmentProof`) and derive the same shapes in the verifier;
3. point the claim bundle at the per-segment claims, which changes the contract
   `SelectedCpuClaims` shares with `claim_native`/the statement binding — the
   ~79 call sites noted in §21.2.

That is the remaining work for step 2; the proof algebra for it is done and gated.

## 22. Replacing the union selected witness: three-step plan, step 1 done

The union witness is proven by one lockstep proof over the union row and its claims
are consumed by `claim_native`, the statement binding and the verifiers (~79 call
sites). Replacing it is a contract change, done in three steps so each one is
shippable and gated.

### Step 1 (done): the contract can carry the split

`SelectedCpuClaims` gains

```rust
pub split: Option<Box<SplitSelectedClaims>>,   // #[serde(default)]
```

with

```rust
pub struct SplitSelectedClaims {
    pub mask: u8, pub width: usize, pub cycles: usize,
    pub chain: SplitSegmentProof,
    pub classes: Vec<SplitSegmentProof>,
    pub shapes: Vec<(u8, usize, usize)>,
}
```

and `verify_dynamic_cpu_claims` now branches:

* `split == None` -> the existing union path, **byte-identical behaviour**;
* `split == Some(..)` -> `verify_split_segments(..)` and return, i.e. the union
  proof is not consulted at all.

Gate `split_bundle_verifies_through_the_selected_claims_entry_point` passes: it
takes a real union bundle, attaches the split's segment proofs, and verifies
through the ordinary selected-claims entry point with the union proof unevaluated.
Nothing else changed, so every existing path is untouched.

### Step 2 (done): the prover produces the split bundle

Behind `MAGNETAR_BASE_COLS_SPLIT=1`, `prove_dynamic_cpu_claims_gated` attaches
`split` via `prove_split_segments`. Measured at `2^16` (`adds`, sliced trace + M4a
dedup + trace-free statement):

| configuration | proof | verify | peak footprint |
| --- | ---: | ---: | ---: |
| baseline | 1,113,882 B | 17.8 ms* | ~1.1 GiB |
| + split bundle | 3,772,872 B | 17.8 ms | **8.25 GiB** |

\* both verify figures are from loaded windows; the signal is the delta.

The proof grows by 2.66 MB and — more importantly — the **peak grows to 8.25 GiB**,
because at this step *both* representations are live: the union witness and its
commitment are still built (for the union proof) while the segment matrices and
their proofs are produced as well. That is exactly the cost step 3 removes: once the
union witness is no longer committed, the segment machinery replaces it rather than
duplicating it.

So step 2 proves the bundle works end to end through the real prover and verifier
(the verifier accepts, and the union proof is not consulted when `split` is present),
and it quantifies why step 3 is the one that matters for the memory goal.

### Step 3: the prover stops committing the union witness

The committed object becomes the chain/class tables (which is what the split proofs
open), the union bit matrix is only a transient during setup and is dropped after
the segments are filled, and the claim bundle is fed from the per-segment claims.
This is the step that moves the peak by the measured `1.88x` of the selected
witness, and the step that touches `claim_native` and the statement binding.

Each step keeps the full workspace gate green; step 3 is the only one that changes
what is committed, and therefore the only one that can regress the verifier.

## 23. Step 3 attempted: the segment prover is not memory-viable yet

Step 3 was attempted as "never build the union witness; produce the split's claims
directly". `prove_dynamic_cpu_claims_split` was written to do exactly that (chain
proof in the bundle's single-proof slot, so the claim flows' commitment binding
still has an object to hash, and the chain's segment claims standing in for the
union ones), and the dynamic path was routed to it behind
`MAGNETAR_BASE_COLS_SPLIT=1`.

It does not run: with `NO_CLAIM=1` at `2^16` the process reaches a **64.7 GiB
footprint** and is aborted by the watchdog (limit 10 GiB). For comparison the union
path at the same size stays around 1 GiB and the step-2 configuration (both
representations live) reached 8.25 GiB.

So the bottleneck is not the union witness at all — it is **`prove_split_segments`
itself**, which builds, per segment, a full `gated_shared_matrices_*` set plus a
lockstep proof at that segment's stride:

* the ALU class segment is `2^16 x 4096` bits = `2^28` bits, i.e. a `2^21`-element
  packed message and a rate-1/4 codeword on top of it;
* the chain segment adds its own matrices and codeword;
* the union path's single proof reuses *one* set of matrices for every class, which
  the split by construction cannot.

The routing change was reverted (the flag keeps the step-2 behaviour) and
`prove_dynamic_cpu_claims_split` is left in the tree, `#[allow(dead_code)]`, as the
starting point for the real fix.

### 23.1 What step 3 actually needs

Not "stop committing the union witness" — that part is easy. It needs the segment
prover to be as cheap per bit as the union prover, which means:

1. **one matrix set for all class segments**, with the per-class relation projected
   into it (the block-diagonal structure is the same for every class, only the
   projected system differs), instead of `n_classes` independent matrix sets;
2. **streamed proofs per segment** so the codeword of one segment is not resident
   while the next is built (`prove_lockstep_bits_streaming` exists, and §21.1
   records that its proofs are not currently accepted by `verify_lockstep_bits` —
   that mismatch has to be resolved first);
3. only then does dropping the union witness translate into a lower peak.

So the honest position: the split is **correct end to end** (§19-§22) but its
segment prover is **~8x too memory-hungry** to replace the union one, and that is
the remaining engineering problem — not a binding or contract problem.

### 23.2 Correction: the blow-up is the dense witness vector, not the matrices

Working §23.1 item 1 (share one matrix set across classes) turned up the actual
cause of the 64.7 GiB, and it is not the matrices:

`prove_lockstep_bits` (the non-streaming prover) materialises the whole witness as
`Vec<F2_128>`:

```rust
let z = (0..bits.len()).map(|i| F2_128::from(bits.get(i))).collect();
```

For the ALU class segment at `2^16` that is `2^28` bits -> `2^28` field elements
= **4 GiB**, per segment, before any codeword. Two class segments plus the chain
segment and their proofs therefore land in the tens of GiB, which is exactly what
the watchdog measured. The union path never pays this because it uses the streaming
prover, which folds the witness without materialising `z`.

So §23.1's item 1 was aimed at the wrong thing, and the ordering is:

1. **streaming first** — it removes the 4 GiB-per-segment `z`;
2. the shared matrix set is a much smaller second-order win.

### 23.3 Streaming was tried and does not accept the segment layouts yet

Switching both segment provers to `prove_lockstep_bits_streaming` (auto level) and
giving them the same **grouped** layout the union path uses
(`cached_segment_layout(mask, width, cycles, base_cols)`) still fails at
verification with `lockstep inner mismatch`, on the chain segment first — the same
symptom §21.1 recorded for the streaming prover.

So the streaming prover needs something else about the union setup that the
segments do not reproduce. The union path differs in three known ways:

* its layout comes from `segmented_dynamic_row`, which also carries the row's
  chain extra rows through `LazyExtraRows::Gated` with `bare = false`;
* the chain segment here is `bare` (no cross-step rows) and the class segments are
  `bare` with no statement;
* the union proof is produced with a *claim* folded in
  (`prove_lockstep_bits_streaming_claim`), not the plain streaming prover.

The next experiment is therefore narrow and cheap: reproduce the union path exactly
for one segment (grouped layout, `bare = false`, plain streaming) and then flip one
difference at a time. That is the concrete resume point.

The tree is back on the working non-streaming configuration: both split gates pass
(`split_selected_segments_prove_and_verify_against_the_statement`,
`split_bundle_verifies_through_the_selected_claims_entry_point`) and the baseline is
unaffected (`proof = 1,113,883 B`, verify 9.7 ms at `2^16`).

## 24. §23.3 resolved: the segment layouts were fine, the verifier was not

The experiment §23.3 asked for was run (T1 of `docs/NEXT_ROUND_PLAN.md`), and
the `lockstep inner mismatch` was not a layout or claim convention at all.

### 24.1 The bug: the fallback MLE path ignored lazy extra rows

`LazyExtraRows::Gated` rows are generated on demand and are deliberately absent
from `SharedBlockMatrix::extra`. The streaming prover reads them through
`LockstepRows`/`ColumnRows`; the eager prover and the verifier did not:

* `SharedBlockMatrix::mul_vec` (used by `prove_lockstep_bits`) iterated only
  `self.extra` and `self.extra_zero_rows`, so every lazy chain/statement row
  evaluated to zero;
* `SharedBlockMatrix::eval_mle_with_eq` (the verifier's fallback) did the same;
* `eval_mle_fast_inner` *does* read lazy rows, but only when the extra block
  starts on a power-of-two boundary (`extra_base % 2^extra_bits == 0`). A chain
  segment has `base_rows = 1`, i.e. `extra_base = cycles`, while the extra block
  is `(cycles+1) * width` wide, so the fast path returned `None` and the
  verifier fell back to the lazy-blind evaluator.

Eager prover and verifier agreed with each other and disagreed with the
streaming prover, which is exactly the "inner mismatch" symptom.

### 24.2 The fix

`crates/magnetar-proof/src/simd.rs`:

* `mul_vec` and `row_combination` generate the lazy rows too, so the eager
  prover consumes the same matrix as the streaming prover;
* `eval_mle_with_eq` adds `LazyExtraRows::eval_sum` over the extra block. The
  column equality tensors are built from the matching point slices; slicing the
  full tensor adds spurious `eq(high, 0)` / `eq(low, 0)` factors and was the
  second-order bug found while fixing the first;
* `LazyExtraRows::{len, entry, for_each, for_each_instance_entry,
  eval_sum_factorized}` now honour `bare` (they previously emitted chain rows
  even for a `bare` pattern, which T4 would have hit if classes used the lazy
  pattern).

After the fix the eager and streaming proofs of the union-like chain segment are
byte-identical (commitment, six claims, outer/inner sum-check polys, segment
claims, opening) and both verify with the statement-only verifier.

### 24.3 Splitting with streaming

* `prove_split_segments` now proves the chain and every class segment with
  `prove_lockstep_bits_streaming`. The dense `Vec<F2_128>` copy of §23.2 is
  gone; the ALU class segment at 2^16 is a 32 MiB packed message instead of a
  4 GiB field vector.
* The class segments need no change to the prover's lazy support: they use
  `gated_shared_matrices_with_chain(.., false)` with no statement, i.e. the
  `plain` matrices with no extra rows at all.
* `MAGNETAR_BASE_COLS_SPLIT=1` now routes the native dynamic prover to
  `prove_dynamic_cpu_claims_split_after` (chain proof in the bundle's proof
  slot, no union witness built or committed).

Measured at 2^16 (`ADDS=65535`, sliced trace, M4a access+dedup, `NO_CLAIM=1`):

| configuration | prove peak | prove CPU |
| --- | ---: | ---: |
| union baseline | 1.26 GiB | 3345.6 s |
| split | **1.22 GiB** | 1683.3 s |

The 2^16 peak is set by Access/Opening, so the win is small there; the selected
witness only dominates at 2^18+, and only once the segment work no longer
overlaps the Access stage. At 2^18 (`ADDS=262143`, same env, `NO_CLAIM=1`):

| configuration | prove peak | prove wall / CPU |
| --- | ---: | ---: |
| union reference (docs/TRACE_FREE_VERIFY_GAP.md §34.2) | 2.65-2.88 GiB | 154.9 s (their host) |
| split, no serialization (`STREAM_BUDGET_LOG=24`) | 3.67-3.80 GiB | 5113-5143 s / 7353-7356 s |
| split, `SERIALIZE_ACCESS=1` (`STREAM_BUDGET_LOG=22`) | **2.16 GiB** | ~74 min (contended) / 7333 s |

So the split does move the peak at 2^18 (2.16 vs 2.65-2.88 GiB, 19-27 %), but
only with the serialization gate; without it the ALU segment proof overlaps the
Access stage and the peak goes *up*. The proof grows to 9.89 MB because the
standalone position binding alone is ~8.5 MB at this size; T6 is what removes
it.

### 24.4 The new blocker: a claim binding over the split (statement-only verify)

The trace-path verifier binds the split segments to the trace:

`verify_split_segments_against_trace` re-runs every segment proof, rebuilds
that segment's bits from the trace, recomputes the segment claims at the
verified point and rejects a mismatch. Gate:
`split_selected_claims_verify_against_the_trace` (a different trace is
rejected). This path is memory-heavy at 2^16 (trace-mode verification rebuilds
the RAM/Shout witnesses, >11 GiB), so it is a correctness gate, not the
acceptance path.

The statement-only (v4) verifier needs a claim binding over the *segment*
commitments. The union path folds one linear claim into the union lockstep
proof. The split has no union commitment, and a class row's global cycle index
lives only inside the position-binding `logup_star` (the key columns are
committed, not revealed), so the claim needs a position-weighted sum over the
key columns and the class values. That is the next step: fold the position
binding's key columns into the existing Shout instance (`NEXT_ROUND_PLAN.md`
T6) and express the dynamic claim as a sum over segments against those keys.

Until then `verify_native_unified_v4` rejects a split bundle explicitly, rather
than silently accepting it or failing with "no claim binding".

### 24.5 T6 first half: the pushforward vectors are committed, not sent

`logup_star`'s committed-pushforward path was already vendored but unused. The
position binding now calls `LogupStarProof::prove_committed` with a binder that
commits `[chain key column, pushforward]` as one P3 batch, and the verifier uses
`verify_committed` plus the same batch opening. The transcript binding is
`sha256_labeled(b"magnetar-position-pushforward", serialize(commitment))`.

At 2^16 the binding proof is **174,315 B** (logup 9,456 B, commitment 48 B,
opening 164,152 B, evals 48 B); at 2^18 it is **211,971 B** (opening 199,744 B),
measured with `position_binding_proof_size_at_{2_16,2_18}`. The pushforward alone
used to be 2.1 MB at 2^16 and 8.4 MB at 2^18, so the 2^18 split proof drops from
9.89 MB to about 1.7 MB.

The chicken-and-egg between the pushforward and the batch commitment is solved:
the vendored crate now exposes `rebuild_pushforwards_committed` (the committed
transcript uses a different domain separator, so the plain replay produced the
wrong vector), and `prove_position_binding` computes and commits the vector
before `prove_committed`, whose binder returns the precomputed digest.

The verify side of T6 is closed as an acceptance item by authenticating the
binding in the trace path: `verify_unified_trace` now calls
`verify_position_binding` when the proof carries a split bundle. Before this the
binding was dead data there (the trace-bound segment check subsumed its
statement, so no verifier ever touched it). Measured delta: +10.9 ms on the
12.63 s 2^16 verify (0.09 %) and +11.6 ms on the 50.8 s 2^18 verify (0.02 %),
both far under the 5 % target.

Folding the two columns into the committed Shout opening (§0.6) would remove
even that second PCS batch, but it is now an optimisation rather than an
acceptance gap. It is still the natural base for the statement-only split claim
binding (§24.4).


### 24.6 The split verifier's 64 GiB wall: the union gated input was built anyway

The first end-to-end split verification attempt died in
`UnifiedVerifyContext::new` on a 64 GiB allocation. The culprit was
`reservation_grouped_virtual_view`: it replays the trace into the grouped
virtual reservation layout (`choose_group(cycles) == 2`, so `cycles/2 * block_cols`
bits), which at 2^14 alone is a `2^32`-element `z`/mapping — 64 GiB. It was built
even though a split proof carries no union `proof.gated`; the input is only
consumed when `proof.gated` is `Some` (which dynamic-selected proofs never set).

`UnifiedVerifyContext::new` now skips both the trace replay
(`reservation_cpu_rows_from_trace_full`) and the virtual view when
`selected.split.is_some()`. The union paths are untouched (the guard only fires
for split proofs). With that one change the full split pipeline accepts:

| size | proof | prove | verify | prove peak | verify peak |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2^14 | 1,095,365 B | 108 s | **3.25 s** | 0.93 GiB | - |
| 2^16 | 1,292,739 B | 441 s | **12.63 s** | 1.22 GiB | - |
| 2^18 | 1,523,455 B | 3328 s | **49.7 s** | 2.16 GiB | **2.54 GiB** |

The 2^18 row is the acceptance run: the full pipeline (`prove_unified_trace_dynamic_native`
plus `verify_unified_trace`) exits 0, and the verification was re-run from the
saved bundle with `paper_verify_saved` to obtain the 2.54 GiB verify peak. The
2^18 proof is 1.52 MB, down from 9.89 MB before the committed-pushforward
binding, and both prove and verify stay under the union reference peaks
(2.65-2.88 GiB prove).

The 2^16 proof confirms T6 in the real flow: 1.29 MB total, with the committed
pushforward binding inside the 568 KB `selected` bundle. `split_bundle_verifies_through_the_orchestrator`
is the regression test for the verifier-context fix. Verification here is
the trace path (it still rebuilds the trace-derived Shout/router witnesses,
which is where the 12.6 s goes); the statement-only v4 path still needs the
claim-over-segments binding of §24.4.
