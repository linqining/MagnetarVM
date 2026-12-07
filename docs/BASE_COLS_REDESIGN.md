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
