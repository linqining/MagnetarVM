# Next round: landing the `base_cols` split

Status: planning document. Everything below is backed by the measurements in
`docs/BASE_COLS_REDESIGN.md` (§1-§23) and `docs/TRACE_FREE_VERIFY_GAP.md` (§28-§37).
Read this file first; it is the resume point.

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
| ours (measured 2^20, extrapolated 1.85x/doubling) | **~34-35 GiB** | **~8.5 KiB** |

Ours, per cycle, from the `2^20` profile (`TRACE_FREE_VERIFY_GAP.md` §29):

| component | per cycle | note |
| --- | ---: | --- |
| **selected CPU witness** | **1 KiB message + 4 KiB codeword** | `base_cols = 8192` bits/cycle = 64 cells; measured `2^26` cells = 1 GiB message at `2^20` |
| mosaic direct segments (with trace) | ~0.6 KiB | 12.64M cells at `2^20`, rate 1/4 |
| access / shout / claim side batches | ~0.5 KiB | four separate rate-1/8 instances |
| peak at `2^20` (measured) | **10.07 GiB** | Access 4.92 GiB, Opening 5.82 GiB |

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

## 5. Measurement commands

```bash
export CARGO_HOME=$PWD/.cargo-home
# baseline (default path)
env ADDS=65535 WIDTH=64 TRACE_SHOUT=1 MAGNETAR_STREAM_BUDGET_LOG=22 \
    MAGNETAR_STREAM_PCS_OPEN=1 MAGNETAR_TRACE_FREE=1 MAGNETAR_M4A_ACCESS=1 \
    MAGNETAR_M4A_DEDUP=1 MAGNETAR_MAX_RSS_GIB=6 \
    target/release/examples/paper_unified_bench
# split bundle (step 2 behaviour: both representations live)
#   add MAGNETAR_BASE_COLS_SPLIT=1 (needs ~10 GiB at 2^16)
# 2^20 (needs >=13 GiB free; ~15-25 min)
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
