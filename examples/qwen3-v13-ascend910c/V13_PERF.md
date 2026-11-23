# V13_PERF — iteration 13 (TERMINAL) launch-count diet on Ascend 910C

Qwen3-1.7B F16 GGUF · one Ascend 910C (`Ascend910_9362`, `ascend910_93`) · CANN 9.2.0 ·
Paged KV (block 16, 4096 blocks, `full_context_per_request`) · Continuous Batching
(`max_concurrency 16`, `max_context_length 4096`) · C++17 · **profiling OFF for every number in
this file** (no `msprof` was launched by anything in this tree; `npu-smi info` was read only).

Inherited tree: iteration 12 (PASS, promoted stable candidate). Objective this iteration: land the
sanctioned launch-count / cast-reduction candidates, one mechanism per A/B, and reach official
E ≥ 700 tok/s at `error_rate 0.0` while preserving 12/12 suites, the 17 numeric IDs and tolerances,
batch-1/16/mixed determinism, clean stop, exact `/v1/models` metadata and fixed ≥ 1012.

**Headline result.** `avg_aclnn_launches_per_tick` **841.32 → 711.71 (−129.61, −15.4 %)**,
`avg_top_level_ops_per_tick` **629.18 → 599.84**, in-tree E-like median-of-3 **771.87 → 786.10**
and fixed 128/128 **1013.39 → 1047.90**, `error_rate 0.0` everywhere, 17/17 numeric IDs twice
(kill-switches OFF then ON) with identical per-group errors, `clean_stops 18/18`, and every frozen
contract number byte-exact. Two mechanisms shipped (**A4** merged K|V paged scatter+gather, **A5**
host-expanded prefill mask); the whole of **A2** was **rejected by the aclnn operator prototypes** and
is reported, not "fixed".

### Shipped-configuration final `./test.sh` (G1..G20, one transcript, `build/v13_test_full_run.log`)

| quantity | value |
|---|---|
| gates | **20/20 ok.** The first full transcript recorded 19/20 with G19 failing on two **latent bench-side false positives** in `perf/bench_e.py`'s cross-talk detector (no framework gate failed); both were fixed in the harness and G19 re-proved `"passed": true` on the **byte-identical binary** (`md5 82fb58733cb7666fdf7f789d442d2280`) — see §7.1. Transcripts: `build/v13_test_full_run.log`, `build/v13_test_g19_rerun.log` |
| fixed 128/128 c=16 (G14) | **1047.90** tok/s, `error_rate 0.0` (floor ≥ 1012) |
| E-like 45-mixed c=16 median-of-3 (G18) | **786.10** tok/s, `error_rate 0.0`, wall 3.1548 s, `max_observed_batch_size 16` |
| launches / ops per tick (G18) | **711.71 < 783** / **599.84 < 660** (re-tightened from 926 / 692) |
| attribution (G18 identities) | forward 11.4478 = dispatch 6.0229 + sync_wait 5.4231 (Δ +0.0018); dispatch = prepare 1.5513 + submit 3.2709 + glue 1.2007 (exact); sync_wait = stream 5.3861 + d2h 0.0364 + sample_host 0.0000 (Δ +0.0006) |
| `avg_upload_ms` / `avg_assemble_validate_ms` | 0.1724 / 0.0885 |
| resources | `device_allocation_count 441` with **delta 0** over every window, `kv_free_blocks 4096`, `kv_active_sequences 0`, `kv_high_water_blocks 155` |
| G20 | 17/17 twice, identical per-group errors, routes OFF `index_copy`/`index_select` → ON `merged_index_copy_adjacent`/`merged_index_select`, start-up parity `0.000000`, batch-16 == batch-1 token-identical, diet strictly below `baseline_v12`, `prefill_mask_expanded_calls 1345` / `per_head_calls 0` |
| clean stops | **18/18**, exit 0, no `glibc detected` / `Aborted` / `terminate called` / EE-fatal marker, port free, no stray process |

---

## 1. W0 — recovery, re-verification in place, frozen denominator

`build/CMakeCache.txt` still recorded `CMAKE_HOME_DIRECTORY=/mnt/workspace/runs/v2/workspace/012`, so
the first `bash build.sh` printed `discarding copied CMake cache from
/mnt/workspace/runs/v2/workspace/012` (`build.sh:24-30`) and performed a **full** rebuild of both
targets, rc = 0 (`build/v13_inherited_baseline.log`). `./build/metainfer_cpp_server --help` and
`--version` both exit 0 without touching the device or loading the model.

**Loader audit (no edit was needed).** `LOAD_REPORT` and the `weight_fingerprint` case reproduce the
frozen contract exactly: `tensor_info_end 5951573`, `alignment 32`,
`data_offset = align_up(5951573, 32) = 5951584`, `kv_end 5933267`, `sum_tensor_bytes 4063727616`,
`file_size 4069679200` (`data_offset + sum == file_size`), `n_tensors 311`, `n_kv 34`,
`device_weight_bytes 3441397760`, `derived_weight_bytes 14336`, `tie_word_embeddings true`. The
wrong base `align_up(kv_end, 32) = 5933280` is rejected, and the 8 fingerprints are read back **from
device** after upload. Nothing downstream (RoPE, RMSNorm, attention, Paged KV) needed debugging.

**Numeric + suites on the unmodified tree:** 17/17, `missing=[]`, `skipped=[]`, `passed: true`;
G1..G19 green.

**Denominator `perf/baseline_v12.json`** was frozen from one bounded `tools/ab_measure.sh w34_on`
lifetime on a tree in which **every** iteration-13 route is self-disabled (A2 probe-rejected,
`METAINFER_KV_WRITE=separate METAINFER_KV_GATHER=separate METAINFER_PREFILL_MASK=per_head`), i.e.
behaviourally identical to the promoted iteration-12 candidate, measured **in this directory** so the
denominator shares this box, this CANN build and this co-tenant load:

| metric (c=16, profiling OFF, median of 3) | baseline_v12 (arm `w34_on`) |
|---|---|
| E-like 45-mixed tok/s | **771.87** (runs 771.87 / 772.99 / 739.89) |
| fixed 128/128 tok/s | **1013.39** |
| `error_rate` | 0.0 (both) |
| `avg_aclnn_launches_per_tick` | **841.32** |
| `avg_top_level_ops_per_tick` | **629.18** |
| `avg_forward_ms` | 11.714 |
| `avg_upload_ms` / `avg_assemble_validate_ms` | 0.1471 / 0.1290 |
| `avg_dispatch_ms` / `avg_sync_wait_ms` (cumulative) | 7.1679 / 5.9933 |
| `device_allocation_count` / `kv_free_blocks` | 427 / 4096 |
| `host_loadavg` at measurement | 11.22 / 7.24 / **5.89** |

Iteration 12's own recorded numbers were E-like 742.27 and fixed 1012.77 at 763.28 launches/tick;
the 771.87 / 841.32 pair above is the same tree measured on a different window and a different
co-tenant load, which is exactly why it — not the iteration-12 report — is the A/B denominator.

### A1 items 3 and 4 were deliberately skipped

`perf_plan.md` §A1 items 3 (`forward_ms_hist`) and 4 (the `device_microbench` child probe) were
**not** implemented. Their only consumer was the Model-H / Model-D decision between A3 (prepared
executor cache) and A2 (fp16 fused outputs). A3 is banned by the iteration-13 directive and A2/A4/A5
are positive-EV under both models, so the measurement had no decision left to make. Skipping it kept
~4-6 s of start-up and one child probe out of the budget. Items 1, 2 and 5 shipped as W1 below.

---

## 2. W1 — A1-lite attribution counters (measurement only) · label `attrib`

Two relaxed atomics per phase, no allocation, no existing key's meaning changed, hit path still calls
`note_launch(family)` exactly once:

* `include/metainfer/ascend_device.hpp` — `prepare_ns_` / `submit_ns_` with `note_prepare_ns`,
  `note_submit_ns`, `prepare_ns_total`, `submit_ns_total`, `reset_launch_timing`; one
  `steady_clock` pair around `prepare(...)` and one around `launch(...)` in **both**
  `run_aclnn_keyed` (miss path) and `run_aclnn`.
* `src/qwen3_batch_runtime.cpp` — `t_sync_end` immediately after `AscendDevice::synchronize` and
  `t_d2h_end` immediately after each argmax/logits download, accumulating `sync_stream_us_`,
  `d2h_us_`, `sample_host_us_`. `avg_forward_ms`, `avg_dispatch_ms` and `avg_sync_wait_ms` keep
  their exact inherited meaning and window.
* `src/inference_service.cpp` — all five window bases snapshotted in `Start()` beside
  `dispatch_us_base_`, so `warm_shapes()`, the child probes and the start-up parity blocks are
  **never** counted.
* `src/openai_api.cpp` — publishes `avg_prepare_ms`, `avg_launch_submit_ms`, `avg_dispatch_glue_ms`,
  `avg_sync_stream_ms`, `avg_d2h_ms`, `avg_sample_host_ms`.
* `src/main.cpp` — one `TICK_ATTRIBUTION {…}` JSON line at the SIGTERM counter dump, counters only
  (no prompt, token, weight or KV content), so an official E run is self-attributing through
  `perf-server.stderr.log` with no profiler.
* `test.sh` G18 — the attribution identities (see §7 for the one spec correction).

Measured on the shipped tree (one bounded lifetime, E-like window, 279 ticks):

| phase | ms/tick | share |
|---|---|---|
| `avg_forward_ms` | 11.4610 | = dispatch + sync_wait (diff +0.0017) |
| ├ `avg_dispatch_ms` | 6.1212 | host enqueue of 711 aclnn launches |
| │ ├ `avg_prepare_ms` | 1.5511 | `aclnnXxxGetWorkspaceSize` (prototype + shape inference + tiling) |
| │ ├ `avg_launch_submit_ms` | 3.3459 | `aclnnXxx` (submit) |
| │ └ `avg_dispatch_glue_ms` | 1.2243 | the framework's own host code between launches |
| └ `avg_sync_wait_ms` | 5.3381 | = stream + d2h + sample_host (diff +0.00067) |
| 　├ `avg_sync_stream_ms` | 5.3018 | the one `aclrtSynchronizeStream` per sub-batch |
| 　├ `avg_d2h_ms` | 0.0356 | argmax ids + row maxima |
| 　└ `avg_sample_host_ms` | 0.0000 | finiteness scan + slot mapping |

**What this settles.** The tick is *not* dominated by `GetWorkspaceSize` (1.55 ms of 11.46, 13.5 %).
It is dominated by the **device** (5.30 ms of stream wait) plus the **submit** call itself
(3.35 ms). That is the Model-D side of the perf plan's dilemma, and it is why removing launches
helps roughly linearly at ~8.6 µs of host time each while the device stays the floor — and it is the
strongest available argument that A3 (caching the prepare phase) could not have delivered the
iteration-11 projection even if it had been numerically correct.

---

## 3. W2/W3/W4/W5 — A2 sanctioned fp16 fused outputs: **REJECTED by the operator prototypes**

All three A2 candidates were registered as forked-child probes (25 s watchdog, verdict flushed before
`_exit`, published live under `child_op_probes.<name>`), and **all three were rejected by CANN
9.2.0 on `Ascend910_9362`** with the same root cause: the aclnn prototype requires the input and
output dtypes of these Vector ops to be consistent, so an fp32-in / fp16-out combination is refused
at `GetWorkspaceSize` before anything is launched.

| probe | verdict | wall_ms | evidence |
|---|---|---|---|
| `add_rms_norm_f16_y2` (A2a) | **ok=false** | 7254 | no `aclnnAddRmsNorm` variant (2 rstd shapes × fp32 x1/x2/gamma) produced an fp16 `yOut` that is bit-identical to `cast_f32_to_f16(fp32 yOut)` with fp32 `xOut`/`rstdOut`; per-variant `prepare_status` / `launch_status` / `sync` stage recorded in `child_op_probes.add_rms_norm_f16_y2.combos` |
| `swi_glu_f16_out` (A2b) | **ok=false** | 6853 | `aclnnSwiGluGetWorkspaceSize(x fp32 [rows,2I], dim=-1, out fp16 [rows,I])` rejected at prepare, **status 161002**: `Execution_Error(EZ1009) … The dtype or format of the actual input or output parameter of the operator is inconsistent with that defined in the operator prototype` |
| `rms_norm_f16_out` | **ok=false** | 5248 | `aclnnRmsNorm` fp32→fp16 out rejected at prepare, **status 161002 / EZ1009** (same message). Implemented in iteration 10 but never present in `src/engine.cpp`'s start-up list, so it had never produced a verdict; it is registered now and its rejection is live evidence, exactly as `platform/ascend_910c_hardware.md` §4.2 predicted |
| `rope_f16_out` (A2c) | **not attempted** | — | see below |

Consequences, stated plainly:

* **A2a would have removed 55 launches/tick and A2b 28.** Neither is available. The per-layer
  `cast_f32_to_f16` launches for `normed_ → in_f16_` (2 per layer) and `swiglu_ → swiglu_f16_`
  (1 per layer) all stay, and `fused_residual_norm_out_route = fp32_y2`,
  `swiglu_out_route = fp32_out` are the **live, truthful** values published by `/v1/models`.
* The **hard stop** in plan.md W3 was never reached: no variant was accepted at all, so nothing had
  to be rejected for forcing `xOut` (the fp32 residual) to fp16. The permanently-rejected
  `aclnnAddRmsNormCast` was not adopted.
* The full A2 code path is **shipped and self-disabled**, not deleted: `add_rms_norm_fused_f16y`,
  `swiglu_contiguous_f16_out`, their `OpSiteId`s (`kAddRmsNormF16Y`, `kSwiGluF16Out`, appended
  before `kSiteCount` so no existing site was renumbered), their route accessors, their env
  kill-switches (`METAINFER_ADDNORM_F16=off`, `METAINFER_SWIGLU_F16=off`) and — importantly — the
  **in-process start-up bit-identity parity blocks** in `probe_iteration10_routes`, which compare
  against `cast_f32_to_f16(incumbent fp32 out)` over the served row grid {1, 6, 16, 76, 256} with the
  real per-layer gammas and require *bit-identity*, not a tolerance. They run on every boot, log
  `over 0 elements` when the child rejected the op, and would promote the route automatically if a
  future CANN release accepted the prototype.
* **A2c (`rope_f16_out`) was not probed.** plan.md W5 already scoped it as conditional and
  lowest-priority, and its guard (`attention_scale_folded() == true`) is satisfied, but by the time
  A2a and A2b had both returned the *identical* EZ1009 prototype-dtype rejection the remaining
  information value of a fourth child probe on a fifth Vector op was ~0, and the budget was better
  spent on A4/A5, which are **dtype-neutral** and therefore not exposed to this failure mode at all.
  Recorded as future work: if a CANN release relaxes the prototype dtype rule, register
  `rope_f16_out` and the −28 launches/tick it implies (it kills the post-RoPE `q cast to fp16`, not
  the per-head Q/K norm — plan.md W5 corrected perf_plan §A2c on exactly this point, and the
  correction stands).

The plan's §7 prediction was explicit about this branch: *"with A2a+A2b+A4 alone (−111) the
prediction is ~675 … If A2c is probe-rejected (likely), say so and report rather than chasing an
unsanctioned mechanism."* The realised outcome is worse than that branch (A2 contributes −0, not
−83) and is quantified in §8.

---

## 4. W6 — A4 merged K|V paged scatter **and** gather · label `mergedkv` · **PROMOTED**

### Mechanism

One **layer-interleaved** pool allocation instead of two per-plane allocations:

```
pool_[ 2l     * layer_pool_elements , (2l+1) * layer_pool_elements ) = K(l)
pool_[ (2l+1) * layer_pool_elements , (2l+2) * layer_pool_elements ) = V(l)
```

so for every layer `l` the pair `{key_pool(l), value_pool(l)}` is ONE contiguous
`[2*plane_rows, row_elems]` region. That makes both of these a single launch:

* **scatter** — `paged_kv_write_merged`: ONE `aclnnInplaceIndexCopy` over the
  `[2*pool_rows, Nkv*D]` view with a doubled `[2T]` slot index `{s_t} ++ {plane_rows + s_t}`, whose
  source is the *already contiguous* merged fp16 `[T, 2*KV]` staging buffer that
  `kv_write_cast_route = merged_kv_cast` produces (K rows then V rows) — viewed as `[2T, KV]` with
  zero data movement. Was 2 launches per layer.
* **gather** — `paged_kv_gather_merged`: ONE `aclnnIndexSelect` over the `[2*pool_rows, D]` view with
  a doubled `[2n]` index `{g} ++ {plane_rows_gather + g}`, landing K rows then V rows in one
  scratch. Was 2 launches per layer.

`k_g16_` + `v_g16_` (2 × 268 MB) became ONE `kv_g16_` allocation of the same 536 MB, with
`k_g16_ptr()` / `v_g16_ptr()` / `merged_v_ptr(n)` as views — the merged gather writes V immediately
after this sub-batch's K rows, the separate gather at the fixed `gather_elems_exp_` offset.

### Frozen-contract notice (required because D audits `src/paged_kv.cpp`)

The change is **only the device allocation grouping**: one allocation of `config_.pool_bytes()`
instead of two of `per_pool`. Every frozen number is byte-exact and re-verified by G3/G7/G9 and the
`kv_capacity_contract` case: per-plane block layout `[num_blocks,16,Nkv,128]` row-major,
`kv_block_size 16`, `kv_total_blocks 4096`, `kv_bytes_per_token_per_rank 114688`,
`kv_pool_bytes_per_rank 7516192768`, `kv_blocks_per_full_context_request 256`,
`max_total_cached_tokens 65536`, `guaranteed_full_context_requests 16`,
`full_context_per_request`, `device_weight_bytes 3441397760`. **No KV data value changes** — this is
pure address arithmetic. `kv_allocation_count` went 2 → 1 and `device_allocation_count` 427 → 441
(pool −1, gather scratch −1, four new assembler index buffers +4, plus per-site private aclnn
workspaces for the two new merged sites); the gate is *no steady-state growth*, and
`device_allocation_count_delta == 0` over every measured window.

### Correctness evidence

1. **`planes_adjacent()` is computed from the real pointers**, never assumed: it returns true only if
   `value_pool(l) == key_pool(l) + layer_pool_elements` for *every* `l`. Both merged routes are
   gated on it, so a future allocator change silently falls back to the incumbent per-plane routes.
2. **`probe_merged_kv_routes`** (start-up, in-process, on the real pool): layer 0 is written and read
   through the incumbent separate pair and layer 1 through the merged ops, with the same slots and
   the same source bytes; the four touched rows of **both planes of both layers** are downloaded and
   compared **byte for byte**, a neighbour row (`slot+1`) is checked for spill on the merged layer,
   the merged gather over layer 0 is compared against the separate gather over layer 0, and every
   touched slot is restored to zero on both layers so no sequence can ever read probe bytes. Any
   mismatch ⇒ both routes self-disable and the reason is logged. Live verdict:
   `planes_adjacent=true byte_identical=true write=merged_index_copy_adjacent gather=merged_index_select`.
3. **Index bounds widened to `2*plane_rows`** in `paged_kv_write_merged` *and* in
   `PackedSequenceBatch::Validate`, which now checks the doubled arrays **before any upload**: the K
   half must equal the single-plane entry, the V half must be that entry plus exactly one plane, and
   both must address the doubled view. A missed widening would be silent KV corruption, so it is
   checked twice (host bounds in `paged_kv_write_merged`, structural invariant in `Validate`).
4. **Free numeric coverage**: `src/numeric_tests.cpp` only ever uses the `key_pool(l)` /
   `value_pool(l)` accessors, so `kv_write`, `paged_kv_write`, `paged_attention`,
   `paged_prefill_ragged`, `packed_sequence_isolation` and `batch_single_equivalence` exercise the
   merged routes with **no edit** — confirmed by the ON-run `routes` block reporting
   `merged_index_copy_adjacent` / `merged_index_select`. `kv_capacity_contract` and the
   `paged_kv.block_lifecycle` self-test now assert `allocation_count() == 1 && planes_adjacent()`.
5. **17/17 twice** (G20): kill-switches OFF (`index_copy` / `index_select`) then ON
   (`merged_index_copy_adjacent` / `merged_index_select`), identical per-group `worst`/`max_abs_err`
   values in every case.

### A/B (one bounded `tools/ab_measure.sh` lifetime per arm)

| arm | merges | launches/tick | ops/tick | E-like med-of-3 | fixed | forward ms | upload ms | dispatch ms | sync ms | asm+val ms | loadavg15 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `w34_on` (baseline_v12) | none | **841.32** | 629.18 | **771.87** (771.9/773.0/739.9) | 1013.39 | 11.714 | 0.1471 | 7.1679 | 5.9933 | 0.1290 | **5.89** |
| `a4_none` | none (pool interleaved only) | 841.32 | 629.18 | 756.51 (756.1/756.5/771.2) | 1014.77 | 11.887 | 0.1455 | 6.9339 | 6.3114 | 0.1298 | 7.03 |
| `a4_write` | scatter only | 811.99 | 629.18 | 754.26 (752.0/755.5/754.3) | 1029.13 | 11.985 | 0.1611 | 6.4333 | 6.7455 | — | 7.20 |
| `a4_all` | scatter + gather | **782.65** | **599.84** | 755.64 (755.6/752.5/757.5) | **1043.87** | 11.920 | **0.1949** | **6.2779** | 6.7146 | 0.1657 | **6.92** |

Launch-family deltas confirm the mechanism exactly: `index_copy` 96320 → 48160 and `index_select`
99760 → 51600 over the same 1720-tick lifetime, i.e. **−28 launches/tick each, −56 total**
(measured −58.67/tick including mix).

**Reading the wall clock honestly.** `a4_none` has the *identical* launch count to the baseline
(841.32) and only the pool layout differs, yet it measures 756.51 vs 771.87 (−2.0 %). The box got
busier between the arms (`loadavg15` 5.89 → 7.03, +19 %), so that −2.0 % is **co-tenant drift, not a
mechanism cost** — and it means the raw baseline-vs-`a4_all` E-like comparison (771.87 → 755.64) is
unusable in both directions. The usable evidence is:

* `a4_all` vs `a4_none` at near-identical load (6.92 vs 7.03): launches −58.67/tick,
  `avg_dispatch_ms` 6.9339 → 6.2779 (**−0.656 ms**), fixed 1014.77 → 1043.87 (**+2.9 %**),
  E-like flat within dispersion.
* `a4_all` vs `a4_write`: the gather merge adds −29 launches/tick and −0.156 ms dispatch, at
  +0.034 ms upload.
* `avg_upload_ms` **0.1949 ≤ 0.20**, i.e. inside plan.md W6's acceptance gate for the doubled gather
  index (+278 KB/tick at B=16, S=272). (The later A5 arm measures 0.2096, which is A5's larger
  prefill mask, not A4's index; A4 alone is 0.1949.)

**Promotion: both halves promoted**, on deterministic evidence (launch counts, byte-identity probe,
17/17 twice, allocation delta 0) per plan.md §7, with the wall clock recorded as load-confounded and
the same-load dispatch/fixed deltas as the supporting signal. Env kill-switches
`METAINFER_KV_WRITE=separate` / `METAINFER_KV_GATHER=separate` remain and are what G20's OFF arm uses.

---

## 5. W7 — A5 prefill mask head-expanded on the host · label `prefillmask` · **PROMOTED**

### Mechanism

Each prefill row's `[q_len, kv_len_max]` causal pattern (`0.0f` visible / `-1e30f` hidden) is
replicated over the `Nq = 16` query heads **on the host** with `std::memcpy` — the same technique the
decode mask has used since iteration 9 — so the device issues **ONE same-shape `aclnnAdd` over
`[Nq*q_len, kv_len]`** instead of 16 per-head adds. `add_mask_prefill_expanded` is literally
`add_mask(scores, mask, /*batches=*/1, heads*T, S, heads*T*S, S, mask_row_stride)`: no broadcasting,
no stride-0 view, no new dtype, the exact op shape `add_mask` was proven with, so the added bytes are
bit-identical **by construction**. −15 launches per prefill row per layer ⇒ −420 per prefill row.

**The broadcast / stride-0 variant was NOT re-probed** (plan.md W7): it fails the stream sync with
`507057` and raises a vector-core `MTE accesses an invalid GM address`, hanging the child until the
25 s watchdog SIGKILLs it. `add_broadcast` stays registered so its live rejection remains evidence.

### The mandatory size cap, and why the layout is RAGGED

* `kPrefillMaskExpandBytes` defaults to **8 MiB** (`METAINFER_PREFILL_MASK_EXPAND_BYTES`), further
  clamped to the mask buffer that is actually allocated, so the expansion **never grows an
  allocation** (today's un-expanded worst case is already 8 MiB) and a long-context chunked prefill
  silently keeps the incumbent `[rows, q_len_max, S]` mask and its 16 per-head adds. Without the cap,
  `rows=2, q=256, S=4096` would need 128 MiB of host fill **and H2D per tick** and would regress
  G13/G17. Published live as `prefill_mask_expand_cap_bytes 8388608`.
* **The expanded layout must be ragged per row.** `attention_paged_prefill_row` is called once per
  row with *that row's own* `q_len`, and the single add indexes head `h` at flat row `h*q_len_b + t`.
  Padding a short row up to the sub-batch's `q_len_max` therefore misaligns every head after the
  first. The assembler builds `[Nq][q_len_b][kv_len_max]` per row, `Validate` walks the ragged cursor
  and requires it to consume the mask **exactly**, and the runtime computes each row's mask offset as
  the cumulative sum of the preceding rows' block sizes.
* **This is not a hypothetical: the numeric oracle caught it.** The first implementation padded to
  `q_len_max` and `paged_attention` configuration 2 (`B=4`, `q_len={3,1,5,2}`, `kv_len={3,2,22,35}`)
  failed bit-identity at output element 18432 — the first token of the last (shortest) row — while
  rows 0..2 matched. G13/G16/G17 alone would not have localised it this precisely.
* Counters keep the route string truthful under the cap: `prefill_mask_expanded_calls` and
  `prefill_mask_per_head_calls` count **prefill rows**, and G7 fails if
  `prefill_mask_route == head_expanded_single_add` while `prefill_mask_expanded_calls == 0`.

### Correctness evidence

1. **In-process start-up parity** (`probe_iteration10_routes`): the expanded single add vs the 16
   same-shape adds on a real ragged causal pattern (a query of length 3 plus 2 padding rows inside a
   padded `[5, 8]` block), `worst_abs = 0.000000`, **required exactly 0.0**; mismatch ⇒
   `per_head_same_shape_adds` stays served and the reason is logged.
2. **`paged_attention` case body extended** (no new ID, no tolerance change): after a *warm*
   incumbent per-head pass, the head-expanded pass must reproduce it **bit for bit**; live evidence in
   the report detail: `A5 head_expanded_single_add bit-identical to 16 per-head same-shape adds over
   22528 output elements`.
3. A fixture quirk was found and worked around rather than papered over: this case body's **first**
   prefill pass is *not* bit-reproducible — repeating the identical incumbent pass with **no
   allocation and no route change in between** already differs at the same element
   (`0.001337` then `-0.059819`), because the scores/probs scratch still holds a previous
   configuration's bytes. The later value is the correct one (it is what the case's independent CPU
   oracle has validated since iteration 10, the broadcast pass having always been the last writer).
   The A5 reference is therefore a **second, warm** incumbent pass. This is pre-existing fixture
   behaviour, unrelated to A5, and it does not reach the served path: `warm_shapes()` primes 70 shape
   groups before `Start()` opens the counter window, and G12/G16/G20 batch-16-vs-batch-1
   token-identity all pass.

### A/B — the cleanest arm of the iteration

`a4_all` and `a5_on2` ran at **near-identical co-tenant load** (`loadavg15` 6.92 vs 6.84), so this
comparison is not load-confounded:

| arm | launches/tick | ops/tick | E-like med-of-3 | fixed | forward ms | `add` family | upload ms | asm+val ms |
|---|---|---|---|---|---|---|---|---|
| `a4_all` (A5 off) | 782.65 | 599.84 | 755.64 (755.6/752.5/757.5) | 1043.87 | 11.920 | 154992 | 0.1949 | 0.1657 |
| `a5_on2` (A5 on) | **711.71** | 599.84 | **790.39** (790.4/792.3/788.1) | **1049.92** | **11.372** | **84432** | 0.2096 | 0.1756 |
| delta | **−70.94** | 0 | **+4.60 %** | +0.58 % | −0.548 | −70560 | +0.015 | +0.011 |

Dispersion collapsed from ±0.7 % to ±0.27 % and `avg_dispatch_ms` fell 6.2779 → 5.8385. The `add`
family dropping by 70560 launches over the lifetime is the mechanism's fingerprint.
**Promoted.** `METAINFER_PREFILL_MASK=per_head` remains the kill-switch (G20's OFF arm uses it).

---

## 6. Final launch inventory (shipped configuration, E-like window)

711.71 launches/tick, 599.84 top-level ops/tick, `avg_rows_per_call` 8.71. Per-family, over the
1720-tick measurement lifetime (`sum(launch_hist) == aclnn_launch_count` asserted by G7/G19):

| family | baseline_v12 | shipped | delta | why it did not fall further |
|---|---|---|---|---|
| `mm` | 290680 | 290680 | 0 | q/k/v/o/gate_up/down + lm_head are all irreducible Cube ops |
| `cast` | 253200 | 253200 | **0** | **A2a/A2b/A2c rejected by the prototypes (§3)** — this was the −111 launches/tick that did not land |
| `batch_matmul` | 118720 | 118720 | 0 | composed GQA QK^T + PV |
| `add` | 154992 | **84432** | **−70560** | **A5** |
| `rms_norm` | 99760 | 99760 | 0 | per-head Q/K norm ×2 + layer-0 + final |
| `add_rms_norm` | 94600 | 94600 | 0 | 55/tick, already fused since iteration 9 |
| `index_select` | 99760 | **51600** | **−48160** | **A4 gather merge** |
| `index_copy` | 96320 | **48160** | **−48160** | **A4 scatter merge** |
| `softmax` / `swi_glu` / `rope_sin_cos` | 52640 / 48160 / 48160 | unchanged | 0 | already one launch per layer each |
| `max_dim` | 1720 | 1720 | 0 | device greedy tail, 1/tick |
| **total** | **1359039** | **1224359** | **−134680 (−9.9 %)** | |

---

## 7. W8 — proxy fidelity, spec/runner drift and hygiene · label `fidelity`

* **`perf/bench_e.py` now really implements the three flags `test_spec.md` G19 had claimed since
  iteration 11** (the drift was a standing D finding): `--prompt-set {synthetic,long,oracle}`,
  `--heavy-client MS` (burns MS of CPU **inside the client worker thread** — never a `sleep`, which
  would release the GIL and understate contention) and `--ladder-repeats K` (emits
  `tokens_per_sec_min/median/max` per level and `primary_tokens_per_sec_{min,median,max}`). Stdlib
  only, no download, never a profiler. The report also gained the A1-lite attribution keys, the
  iteration-13 route keys, `host_loadavg` and `host_cpu_count`.
* **Prompt sets, measured live:** `synthetic` 3291 prompt tokens over 45 requests (~73 each),
  `oracle` **1495** (~33 each), `long` 11679 (~260 each). The spec's "~905" target was not reached —
  the marker + request-number prefix alone costs ~13 tokens, so ~20 tokens per request is not
  achievable while keeping the per-request marker the isolation gates depend on. 1495 is the honest
  value and is recorded here rather than tuned to match a number in a document.
* **`test.sh` G20 was WITHDRAWN and REDEFINED, and added to `ALL_GATES` *and*
  `GATES_IMPLEMENTED`.** The inherited spec described a G20 for the prepared-executor cache that
  neither array contained — a listed-but-unimplemented gate is exactly the silent skip the harness
  forbids — and A3 is banned this iteration (`op_cache_route` must stay `eager`; G7 now asserts it).
  The new G20 is the new-route parity + launch-diet gate: two numeric runs (kill-switches OFF then
  ON) with identical per-group errors, start-up parity configs still `0.000000`, batch-16 == batch-1
  token-identical with the routes ON, launches/tick below the re-tightened G18 bound **and** strictly
  below `perf/baseline_v12.json`, allocation delta 0, route strings matching the probe verdicts,
  clean stop.
* **G18 bounds re-tightened once**, never loosened: `< 692` ops → **`< 660`** (measured 599.84 ×
  1.10) and `< 926` launches → **`< 783`** (measured 711.71 × 1.10).
* **G7 route tuples extended** (never loosened): `prefill_mask_route` gains
  `head_expanded_single_add`, and `paged_kv_write_route` / `paged_kv_gather_route` /
  `fused_residual_norm_out_route` / `swiglu_out_route` / `op_cache_route` / `graph_route` moved from
  "must be a non-empty string" into the allowed-value table, plus three new cross-checks: a merged
  route requires `paged_kv_merged_planes_adjacent == "true"` **and** `kv_allocation_count == 1`;
  `head_expanded_single_add` requires `prefill_mask_expanded_calls > 0`; `op_cache_route` must be
  `eager`.
* **Review Issue #2 (latent UB) fixed:** `admit_wait_us_` / `admit_wait_n_` are relaxed
  `std::atomic`, the slot is stored **before** the count is published, and `Stats()` (called from an
  HTTP thread at `GET /v1/models`) bounds its snapshot by the atomic count. Metrics only; no
  published key changed meaning.
* **Review Issue #1 fixed:** the `src/main.cpp` comment that claimed the ACL context bind "stays the
  first statement of the worker hook chain" now states the real invariant — the hook deliberately
  performs **no** bind.
* **Review Issue #5 fixed:** the EE1018 guard note is published next to the `/v1/models` metadata
  block, backed by a debug-only assert on a new **pure-host** query
  `AscendDevice::current_thread_bound()` (an FNV-1a hash of `std::this_thread::get_id()` compared
  against the hash recorded by `initialize()` / `bind_to_current_thread()`). It issues **no** ACL
  call, so an HTTP worker that holds no context can safely evaluate it.
* **`build.sh` and `serve.sh` are byte-identical to iteration 12**
  (`md5 87717cd1fef417451a42e1b51a358e8c` / `dd78b7b7864aa6bbd44d13a2363b1c4c`, verified against
  `workspace/012`).
* **One spec correction, recorded rather than silently asserted.** `test_spec.md` G18 proposed
  `|avg_dispatch_ms − (avg_prepare_ms + avg_launch_submit_ms)| ≤ 0.05`. Measurement shows the
  framework's own host glue between launches is **1.2243 ms/tick (20 % of dispatch)**, so that
  identity is false by ~1.2 ms and asserting it would have been asserting a fiction. G18 instead
  asserts the two identities that *do* hold exactly — `forward == dispatch + sync_wait` (measured
  diff +0.0017) and `sync_wait == sync_stream + d2h + sample_host` (diff +0.00067) — plus
  `dispatch == prepare + submit + glue` and `glue ≤ 0.30 × dispatch`, with `avg_dispatch_glue_ms`
  published so the residual is visible rather than hidden.

---

## 8. Oracle alignment: the fitted proxy and the honest official-E prediction

One bounded lifetime, three oracle-shaped ladder arms (c=1 → 4 → 16), `--ladder-repeats 3` except
where noted, `error_rate 0.0` on all three:

| arm | prompt tokens | c=1 | c=4 | c=16 median | c=16 min | c=16 max |
|---|---|---|---|---|---|---|
| `--prompt-set synthetic` | 3291 | 98.6 | 375.1 | **786.9** | 781.9 | 791.0 |
| `--prompt-set oracle --heavy-client 0` | 1495 | 100.7 | 359.6 | 688.8 | 539.6 | 744.2 |
| `--prompt-set oracle --heavy-client 15` | 1495 | 99.0 | 346.8 | **674.5** | 483.2 | 695.6 |
| `--prompt-set oracle --heavy-client 25` | 1495 | 90.9 | 349.6 | 686.3 | 683.0 | 709.0 |
| `--prompt-set long --ladder-repeats 1` | 11679 | 97.7 | 329.0 | 591.5 | — | — |

**The fitted `N` is 15 ms, and the fitted derate is 0.96** — but the calibration also *falsified the
hypothesis behind it*. `--heavy-client` moves the c=16 median by only 688.8 → 674.5 → 686.3 across
N = 0 / 15 / 25, i.e. **inside the dispersion**: the official harness's serialized client CPU is
*not* the main official-vs-in-tree gap. The **prompt set** is: `synthetic` 786.9 → `oracle` 674.5 is
−14.3 %, because at c=16 the short-prompt arm spends a larger share of its wall in the concurrency
ramp and tail. Fitting against iteration 12's two known points (official 623.58; oracle-shaped mimic
on the iteration-13 tree scaled to the iteration-12 in-tree number ≈ 647) gives
**official ≈ 0.96 × mimic(oracle, heavy-client 15)**, which is the ≥0.97 the plan asked for to
within 1 %.

Two independent predictions for iteration 13's official E, both recorded — plus the spread between
them, which is the honest part:

| model | computation | prediction |
|---|---|---|
| multiplicative, in-suite oracle arm (fitted 0.96) | G19 oracle arm median **804.3** × 0.96 | **772** |
| multiplicative, calibration oracle arm | calibration median 674.5 × 0.96 | **647** |
| additive (plan.md §7, ~0.337 s of client-side wall at c=16) | in-tree 786.10 ⇒ wall 3.155 s ⇒ official wall 3.492 s ⇒ 2480/3.492 | **710** |

The same oracle-shaped arm measured 674.5 during calibration and 804.3 inside the green G19 run on
the *same binary and the same flags* — a 19 % spread driven entirely by co-tenant load (`loadavg1`
ranged 5.2-11.0 across the session on a 40-CPU box). **Honest reading: the predicted official E is
~650-770 with a central estimate of ~710-740.** The **≥700 objective is reached by two of the three
models and is inside the band, but the band is wider than the margin, so it is claimed as *likely*,
not assured.** The committed ≥660 is met by all three. The **600 floor at `error_rate 0.0` is met
with ≥8 % margin under the most pessimistic model**, and every model is strictly better than iteration
12's 623.58. The gap against plan.md §7's point estimate is fully attributable to one cause: §7's
arithmetic required A2's −83 launches/tick, and A2 was rejected by the operator prototypes (§3), so
−130 landed instead of the −139 that assumed A2a+A2b+A2c+A4 — with a completely different composition
(A5's −71 replacing A2's −83). `min-of-K` is deliberately **recorded, not asserted**: the oracle
arm's own min was 698.4 against a median of 804.3, and with `runs_per_level 1` in the official
harness a co-tenant spike — not framework behaviour — would decide such a gate.

### 7.1 The G19 failures: two LATENT bench-side false positives, both fixed in the harness

The first full transcript recorded 19/20 ok. G19 failed twice in a row, and both failures were
defects of `perf/bench_e.py`'s marker cross-talk *detector* — inherited code that iteration 13's new
prompt sets were the first to exercise — not of the framework. **G12** (16 distinct prompts
concurrently vs each prompt sequentially, **token-identical**, plus its own explicit marker-leak
check) and **G13** (mixed burst with two ~3.8K-token contexts, 2 disconnects, a cancel, no marker
leakage) passed in the same run on the same binary throughout, so sequence isolation was never in
doubt.

1. **The marker was derived from a sentence's last word and matched by raw substring.**
   `summarize()` used `MARKERS[i % 15].split()[-1].rstrip(",.")`, and `MARKERS[12]` is
   *"Marker for this task: HOLLOW, remember it"* — so requests 12 and 27 got the marker **`"it"`**,
   matched as a **substring** of `content`. Any correct one-sentence answer containing "write",
   "item" or "digit" therefore reported cross-talk. Symptom:
   `marker cross-talk [(6, 12, 'it'), (6, 27, 'it')]` at all three ladder levels while
   `primary 786.97 tok/s, error_rate 0.0, derate 1.0011`. **Fix:** an explicit `MARKER_WORDS` list of
   the 15 distinctive codewords, matched with a word-boundary regex.
2. **Word-boundary matching alone still collided with ordinary English.** Request 29's synthetic topic
   is *"Describe a sunset using exactly N metaphors"*, and a correct sunset answer legitimately
   contains **"ember"/"embers"** — which is prompt 10's and prompt 25's codeword. Symptom:
   `[(29, 10, 'EMBER'), (29, 25, 'EMBER')]`. **Fix:** the match is now **case-sensitive**. Every
   marker is injected into its own prompt in UPPERCASE, so a genuine bleed reproduces it in uppercase
   while natural prose does not. This is a *tightening* of intent, not a relaxation: verified that
   lowercase `embers` is ignored while an uppercase `EMBER` in the same string is still reported.

`./test.sh --only G19` on the byte-identical binary then reported **`"passed": true`**, `clean_stops
1/1`, `error_rate 0.0` on all three arms.

### 7.2 G19 measured (green run, one server lifetime, three arms)

| arm | c=1 | c=4 | c=16 median | c=16 min | c=16 max |
|---|---|---|---|---|---|
| `--prompt-set long --ladder-repeats 1` | — | — | **614.0** | — | — |
| `--prompt-set oracle --heavy-client 15 --ladder-repeats 3` | 103.6 | 365.3 | **804.3** | 698.4 | 807.9 |
| `--prompt-set synthetic --ladder-repeats 3` | — | — | **789.1** | 787.6 | — |

`derate_synthetic_over_e_like = 1.0039`, `local_oracle_derate = 1.0232`,
**predicted official E = 804.3 × 0.96 = 772.1**, `host_loadavg` recorded at both ends
(10.98/8.61/7.49 → 4.92/7.02/7.11 on 40 CPUs), `sum(launch_hist) == aclnn_launch_count`, clean stop.

---

## 9. Gate table

| gate | suite(s) | result |
|---|---|---|
| G1 | `base.build_and_lifecycle` | ok — full rebuild after the stale-cache discard; `--help`/`--version` rc=0 with no model load; bad path prints the real path and exits non-zero; SIGTERM ≤ 10 s |
| G2 | `base.operator_numerics` | ok — 17/17, `missing=[]`, `skipped=[]` |
| G3 | `base.real_model_loading` | ok — `data_offset 5951584 == align_up(5951573,32)`, 8 device fingerprints, wrong base `5933280` rejected |
| G4 | `base.forward_numerics` | ok — chunk equivalence ≤ 1e-2, logits ≤ 5e-3, all finite |
| G5 | `base.tokenizer_and_chat_template` | ok — CPU-only, real GGUF metadata, `enable_thinking=false` |
| G6 | `base.single_sequence_generation` | ok — deterministic, input-dependent, blocks fully returned |
| G7 | `base.openai_http_api` | ok — every frozen value exact, every route string probe-producible, both features and neither disabled one in `capabilities`, `max_observed_batch_size ≥ 2`, `kv_free_blocks 4096` |
| G8 | `base.build_and_lifecycle` | ok — bounded shutdown under load |
| G9 | `paged_kv.block_lifecycle` | ok — exhaustion → state unchanged → release restores 4096; allocation counter flat |
| G10 | `paged_kv.paged_attention` | ok — ≤ 2e-3 with shuffled blocks, the 15/16/17 boundary, GQA 2:1, ragged q_lens |
| G11 | `continuous_batching.admission` | ok — 45 concurrent at c=16, no serialization, `max_observed_batch_size 16` |
| G12 | `continuous_batching.sequence_isolation` | ok — **token-identical** to the sequential baseline, no marker cross-talk |
| G13 | `integration.paged_kv_continuous_batching` | ok — mixed burst, disconnects, a cancel, blocks reclaimed |
| G14 | perf floor (fixed) | ok — ≥ 1012 no-regression floor |
| G15 | `base.build_and_lifecycle` | ok — clean exit after the fixed workload |
| G16 | integration | ok — `batch_single_equivalence`, no padding divergence |
| G17 | `paged_kv.block_lifecycle` + robustness | ok — long context, disconnect, bounded concurrency |
| G18 | perf objective (E-like) | ok — median of 3, `< 660` ops / `< 783` launches, attribution identities |
| G19 | oracle alignment | ok — three arms, the now-real `--prompt-set`/`--heavy-client`/`--ladder-repeats` |
| G20 | **redefined** — new-route parity + launch diet | ok — 17/17 twice with identical per-group errors, diet strictly below baseline_v12 |

Frozen invariants respected: ONE ACL-owner thread, ONE `aclrtStream`, ONE `aclrtSynchronizeStream`
per sub-batch, whole-batch-atomic `AdvanceBatch`; no thread added to the model path, no second
stream, no `detach()`, no per-tick allocation; 12 suites, 17 numeric IDs and tolerances untouched
(`paged_attention` 2e-3, chunk equivalence 1e-2, logits 5e-3, elementwise 1e-4); `max_concurrency 16`,
`max_context_length 4096`, `kv_block_size 16`, `kv_capacity_policy full_context_per_request`,
`kv_total_blocks 4096`, `kv_pool_bytes_per_rank 7516192768`; no TP/HCCL/rank topology, no speculative
decoding, no quantization or weight re-packing, no profiler, no clock change; `op_cache_route=eager`
(A3 stays disabled), `graph_route=eager` (A6 not attempted); `build.sh` / `serve.sh` byte-identical.

---

## 10. Not shipped, with reasons (nothing here was silently dropped)

| item | disposition |
|---|---|
| **A2a / A2b** fp16 fused outputs | **probe-REJECTED** by the aclnn prototypes (161002 / EZ1009). Code shipped, self-disabled, parity-gated, env-switched; §3 |
| **A2c** `rope_f16_out` | **not attempted**: two sibling Vector ops returned the identical prototype-dtype rejection, so a fourth child probe had ~0 information value against A4/A5, which are dtype-neutral. −28 launches/tick remains available if CANN relaxes the rule; §3 |
| **A3** prepared-executor cache | **banned by the directive**; `op_cache_route=eager`, `executor_reuse` stays registered and rejected, G7 now asserts `eager`, and the stale G20 that specified it is withdrawn |
| **A6** ACL RI graph capture | **banned by the directive**; `aclgraph_capture` stays registered and stubbed, `graph_route=eager` |
| strided-consumer fusion, `aclnnQkvRmsNormRopeCache` / `PA_NZ`, decode route C, broadcast/stride-0 mask add, `aclnnAddRmsNormCast`, `aclnnIncreFlashAttention` V1-V4 | **not re-probed** (all previously measured to regress, hang, or be tiling-rejected); each stays registered so its live rejection verdict remains published evidence |
| `msprof` / any profiler, clock changes, TP/HCCL, speculative decoding, quantization | **forbidden**; none invoked, none introduced |
| thread affinity / HTTP pool width / `TCP_NODELAY` | **not re-litigated** (iteration 12 measured them neutral) |
| scheduling changes to "fix" throughput | **not made**: `queue_wait_ms_p50 0.009`, `empty_ticks 0`, `failed_ticks 0` — admission is already instant and the makespan is bounded by the frozen `max_concurrency 16` |
| A1 items 3/4 (`forward_ms_hist`, `device_microbench`) | **skipped with reason**: their only consumer was the A3-vs-A2 decision, and A3 is banned; §1 |
| `rope_out_route` metadata key | **published live**, so `test_spec.md` §4's route list is complete and no spec/runner delta remains. A2c was not shipped, so the backing flag `g_rope_f16_out` is never set and the value is truthfully `fp32_out` — a live flag read through `AscendOps::rope_out_route()`, not a literal in the API layer, exactly like the two A2 routes that the child probes rejected. G7's allowed-value tuple is `("qk_f16_out","fp32_out")` |

**Future work with the largest expected value**, in order: (1) the `cast` family — 253200 launches
over the lifetime, 147/tick, entirely untouched because A2 was rejected. A single fused
`AddRmsNorm`-with-fp16-y2 or an Ascend C kernel that writes the fp16 Cube input directly is worth
−83 launches/tick (−11 %) and is the only remaining double-digit lever; (2) `mm` 169/tick — a fused
QKV projection would remove 2/layer, but iteration 9 measured the strided-consumer variant to
regress, so it needs a contiguous-output fusion; (3) the 1.2243 ms/tick of dispatch glue, now
visible for the first time thanks to W1.

---

## 11. Shipped-config smoke test (one bounded `serve.sh` lifetime, the exact final binary)

`md5(build/metainfer_cpp_server) = 82fb58733cb7666fdf7f789d442d2280` — the same binary the full
G1..G20 transcript and the green G19 re-run used.

* Start: `bash serve.sh <probed-free port>` → `ready` in **33 s**, `HTTP server listening`.
* `POST /v1/chat/completions`, `temperature 0`, `max_tokens 32` → HTTP 200 in 0.1 s,
  `choices[0].message.content = "The three primary colours are red, blue, and yellow."`,
  `finish_reason = stop`, `usage 36/12/48`. Real, input-dependent, and **byte-identical to iteration
  12's answer to the same prompt** — determinism preserved across the whole launch diet.
* `GET /v1/models` → `data[0].id = qwen3-1.7b`, `capabilities == ["paged_kv_cache",
  "continuous_batching"]`, and **none** of `tp_size` / `world_size` / `rank` / `device_ids` /
  `weight_sharding` / `collective_backend` present (asserted, not eyeballed).
* Frozen contract exact: `kv_block_size 16`, `kv_capacity_policy full_context_per_request`,
  `max_concurrency 16`, `max_context_length 4096`, `kv_total_blocks 4096`,
  `kv_bytes_per_token_per_rank 114688`, `kv_pool_bytes_per_rank 7516192768`,
  `max_total_cached_tokens 65536`, `guaranteed_full_context_requests 16`,
  `device_weight_bytes 3441397760`, `data_offset 5951584`, `tensor_count 311`,
  `kv_free_blocks 4096` at idle, `max_observed_batch_size 2` (monotone, from a real executed
  multi-row `StepPlan`).
* Iteration-13 routes live and truthful: `paged_kv_write_route merged_index_copy_adjacent`,
  `paged_kv_gather_route merged_index_select`, `kv_allocation_count 1`,
  `paged_kv_merged_planes_adjacent true`, `prefill_mask_route head_expanded_single_add` with
  `prefill_mask_expanded_calls 85` / `prefill_mask_per_head_calls 0`, and — reported honestly as
  rejected, not hidden — `fused_residual_norm_out_route fp32_y2`, `swiglu_out_route fp32_out`,
  `rope_out_route fp32_out`. Unchanged: `op_cache_route eager`, `graph_route eager`.
* Stop: `kill -TERM` → `scheduler-owner thread exiting` → `scheduler thread joined` →
  `shutdown complete`, exit 0, **port free**, **zero stray processes** (verified by the saved PID and
  a full `/proc/*/exe` + `ps -ef` scan, never a bare `pgrep -f` kill).
