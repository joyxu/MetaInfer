# V10_PERF.md — iteration 10 performance record (terminal iteration)

Label `ascend-qwen3-1.7b-v2-quality-2` · `gen-cpp-infer-framework` · `ascend-910c-cann`
(`soc Ascend910_9362`, CANN 9.2.0) · model `/mnt/workspace/models/Qwen3-1.7B/qwen3-1.7b-f16.gguf`
(F16 GGUF) · single NPU · **profiling OFF for every number below** (`msprof` is never launched by
the agent; the oracle's framework profile hook is disabled in iteration 10).

Objective (frozen): official unprofiled **E-like 45-prompt mixed workload ≥ 660 tok/s with 0 errors**
(hard floor 600). Secondary, report-only floor: fixed 128/128 c=16 ≥ 828 (G15), ≥ 600 (G14).

---

## 1. Headline result

| metric | iteration-9 tree (W0.0 re-measured) | **iteration 10 final** | target | floor |
|---|---|---|---|---|
| E-like 45-mixed, c=16, profiling OFF — **G18, full `./test.sh` on the shipped binary** | 633.02 | **744.89** (previous full run 775.17) | ≥ 660 | 600 |
| E-like — **G19 `--oracle-mimic` primary (c=16 level, 1 run)** | 525.62 official (hook-contaminated) | **768.85** (ladder 100.4 / 330.2 / 768.8, derate **1.032**) | ≥ 660 and ≥ 0.95 × G18 | 600 |
| E-like, `tools/ab_measure.sh` median of 3 | 633.02 | **748.01** (`[743.5, 751.1, 748.0]`) | ≥ 660 | 600 |
| E-like, median of 10 runs across 2 server lifetimes | — | **748.15** (mean 738.63) | ≥ 660 | 600 |
| fixed 128/128, c=16 — **G14/G15, full protocol** | 874.86 | **1012.05** (1015.34 on the previous run) | ≥ 878 (no regression) | 828 (G15) |
| `avg_aclnn_launches_per_tick` | 1156.02 | **841.32** (−314.7, −27.2 %) | ≤ 680 (plan, assumed W4) | < 1156.02 |
| `avg_top_level_ops_per_tick` | 716.73 | **629.18** | ≤ 430 (plan, assumed W4) | < 785 |
| `avg_forward_ms` | 14.372 | **12.13** | ≤ 11.3 (plan, assumed W4) | < 14.41 |
| `error_rate` (both workloads) | 0.0 | **0.0** | 0.0 | 0.0 |
| `device_weight_bytes` | 3441397760 | 3441397760 | unchanged | unchanged |
| `derived_weight_bytes` (new) | — | **14336** (28 × [128] fp32 scaled q gammas) | reported truthfully | — |
| RoPE HBM | 268 MB `[4096,128,128]` fp32 + 42 MB per-tick gather | **2 MB** `[4096,128]` fp32 cos\|sin cache (both released at init) | ~2 MB | — |
| `device_allocation_count` steady-state delta | 0 | 0 | 0 | 0 |
| `kv_free_blocks` / `kv_active_sequences` at idle | 4096 / 0 | 4096 / 0 | 4096 / 0 | — |
| numeric groups | 17/17 | **17/17** (`missing=[] skipped=[]`) | 17/17 no-skip | — |

**Full acceptance run (`./test.sh`, G1..G19, none skipped, one continuous run against the real model
on device 0): `"passed": true`, `clean_stops=13/13`, numeric `17/17` with `missing=[] skipped=[]`** —
transcript `build/v10_full_suite_final.log` (and `build/v10_full_suite.log` for the run before the
final three cosmetic warm-up/assertion edits, which measured 775.17 / 770.36 / derate 0.9938). Server-
to-server variance of the E-like median on this box is ±4 %, so every recorded number above sits
≥ 12 % over the ≥660 objective and ≥ 24 % over the 600 floor.

The plan's ≤680-launch / ≤430-op targets were *predicated on W4
(`aclnnQkvRmsNormRopeCache`, −252 launches)*, which the installed op prototype **rejects** on this
SoC (§4.2). The promoted set reaches 841 launches/tick and **748 tok/s**, i.e. **+13.3 % over the
≥660 objective** and +24.7 % over the 600 floor, with 0 errors.

Measurement harnesses (all stdlib-only, no profiler):
* `perf/bench_e.py --concurrency 16 --requests 45 --temperature 0 --warmup 1 --runs 3` (the objective),
* `perf/bench.py --concurrency 16 --input-tokens 128 --output-tokens 128 --warmup 3 --runs 3` (floor),
* `perf/bench_e.py --oracle-mimic` (**new**, W0.1: the oracle-shaped c=1→4→16 ladder on ONE server
  lifetime, `runs_per_level 1`, `primary_tokens_per_sec` = the c=16 level, and the **measured** local
  derate `primary / e_like_median` instead of iteration 9's assumed 0.833),
* `tools/ab_measure.sh <label>` (**new**, diagnostic: one bounded server lifetime per label, both
  workloads, `/v1/models` before/after, SIGTERM on the exact PID the same shell started).

---

## 2. W0 — measurement substrate (0 % perf change by construction)

### W0.2 per-op-family launch histogram (plan §5 W0.2)

`note_launch(OpFamily)` + a fixed-size relaxed `std::atomic<uint64_t>[kCount]` (no allocation, no
mutex, no string per launch), published live as `launch_hist`, `avg_launch_hist_per_tick`,
`avg_launch_hist_per_call`, `launch_hist_sum`, `avg_rows_per_call`, `sub_batch_calls`,
`mixed_batch_calls`. G7 asserts `sum(launch_hist.values()) == aclnn_launch_count` — measured
**1358712 == 1358712** on the final tree, and 1356148 == 1356148 on the W1-only tree.

**This resolves the plan §2.1 discrepancy** (1008+9 predicted vs 1156 measured launches/tick). The
denominator is *model-batch calls* (`model_batch_calls`, one per executed tick), and the missing
~140 launches/tick are the **prefill** sub-batch: `add_mask()` issues `n_q_heads == 16` same-shape
adds *per prefill row per layer*. Measured per-family breakdown at the final tree (delta over a
3-run E-like window, 1718 sub-batch calls / 1655 ticks):

| family | per sub-batch call | per tick | note |
|---|---:|---:|---|
| `mm` | 169.00 | 175.43 | 6 per layer (q,k,v,o,gate_up,down) + lm_head |
| `cast` | 147.17 | 152.77 | 5 per layer + embedding + final |
| `add` | 89.68 | 93.09 | **1 per decode layer, but 16 per prefill row per layer** |
| `batch_matmul` | 68.94 | 71.56 | 2 per decode layer (W1), 4 per prefill row per layer |
| `rms_norm` | 58.00 | 60.21 | q/k per-head norms + layer-0 + final |
| `index_select` | 58.00 | 60.21 | K/V gather per layer + embedding + sample gather |
| `index_copy` | 56.00 | 58.13 | the two paged-KV pool writes per layer |
| `add_rms_norm` | 55.00 | 57.09 | iteration-9 W7, 2 per layer minus the last |
| `softmax` | 30.59 | 31.76 | 1 per decode layer + per prefill row |
| `swi_glu` | 28.00 | 29.07 | **new (W3)** |
| `rope_sin_cos` | 28.00 | 29.07 | **new (P1.3)** — replaces 56 `batch_matmul` + 1 `index_select` |
| `max_dim` | 1.00 | 1.04 | iteration-9 W3 batched greedy |
| `muls` / `silu` / `mul` / `argmax` / `amax` | 0 | 0 | retired by P0.5 / W3 / iteration-9 W3 |

### W0.1 `--oracle-mimic` ladder (plan §5 W0.1, gate **G19**)

One server lifetime, `c=1 → 4 → 16`, `runs_per_level 1`, `warmup_requests 1`, the identical 45
prompts / `OUT_LEN_MIX` / `temperature 0` / `stream:false` / `ignore_eos:true` payload, per-level
`level_output_tokens / level_wall_s`, `primary_tokens_per_sec` = the c=16 level, plus every
`/v1/models` delta G19 requires (`avg_rows_per_call`, `mixed_ticks_delta`,
`prefill_batch_calls_delta`, `decode_batch_calls_delta`, `mixed_batch_calls_delta`, the whole
`launch_hist` delta, `sum(launch_hist) == aclnn_launch_count`). Output `perf/report_e_mimic.json`;
`perf/report_e.json` keeps its shape so G18 is untouched. G19 asserts
`primary ≥ 600` (goal ≥ 660) **and** `primary ≥ 0.95 × G18's e_like median`, which makes the
iteration-9 profile-hook contamination (525.62 vs 631.25 = 0.833×) a **measured** quantity.

### W0.3 child-process op probes (`--probe-op`, `tools/probe_op.sh`)

Iteration 9's hardest lesson was that a *failed* `aclnnIncreFlashAttention` prepare corrupts the
calling thread's executor teardown and a launched-but-never-completing kernel hangs the stream. In
iteration 10 **every newly considered op is probed in a forked child** (`src/op_probes.cpp`, own
`aclInit`/`aclrtSetDevice(0)`/stream, synthetic fixtures, no GGUF load, no model weights, no KV
pool) under a hard watchdog that SIGKILLs and treats a timeout as `ok:false`. The **serving process
forks those children itself** during `Qwen3Engine::initialize()` — *before* it touches ACL, so no
device state is inherited by a fork — and may not launch an op whose child verdict is not `ok:true`.
All verdicts (including rejections with their reason) are published live under
`/v1/models … metainfer.child_op_probes`. The children are reaped with `waitpid(WNOHANG)` and only
the PIDs this process forked are ever signalled; the 8 probes run in parallel and cost ≈6.8 s of
start-up. A probe child that hits a device error `_exit()`s without a teardown sync (measured: a
507057 device error makes `aclrtSynchronizeStream` block forever).

| probe name | verdict | evidence |
|---|---|---|
| `mm_fp16_out` | **ok** (not used by the served path) | `aclnnMm` accepts an fp16 `out`; worst_rel 3.19e-4 vs an fp32 host reference, 28642/28672 elements bit-identical to `cast(fp32 out)` |
| `swi_glu` | **ok → promoted (W3)** | `aclnnSwiGlu(x[rows,2I], dim=-1, out[rows,I])`; f32→f32 worst_rel **1.05e-7**, f16→f16 3.25e-4; silus the **FIRST** half == the frozen `concat(gate,up)` order (second-half hypothesis 2.05 rel); mixed f16in/f32out rejected by the prototype |
| `rope_with_sin_cos_cache` | **ok → promoted (P1.3)** | fp32 in/out, cache row = `cos(D/2) \| sin(D/2)`, `isNeoxStyle=true`, `mropeSection=[0,0,0]`, q/k 2-D `[T, heads*D]`; worst_abs **1.19e-7** vs a NEOX host reference at positions {0,3,17,33,64}. `mropeSection` must carry 3–4 entries (EZ1001), `[64,0,0]`/`[16,24,24]` are rejected or numerically wrong |
| `softmax_f16_out` | **ok → promoted (C2a)** | `aclnnSoftmax` fp32 in / **fp16 out**: 576/576 elements **bit-identical** to `cast(softmax_fp32)`, worst_abs 8.2e-5 vs a host softmax |
| `bmm_f16_out` | **ok → promoted (C2b)** | `aclnnBatchMatMul` fp16 operands / **fp16 out**: 48/48 elements bit-identical to `cast(fp32 out)`, worst_rel 1.8e-4 |
| `rms_norm_f16_out` | **rejected** | `aclnnRmsNorm` fp32 in / fp16 out fails the prototype (EZ1009, 161002); not needed |
| `add_rms_norm_cast` | **rejected** (W2) | see §4.1 |
| `qkv_rms_norm_rope_cache` | **rejected** (W4) | see §4.2 |
| `add_broadcast` | **rejected** (P4.2) | see §4.3 |
| `gather_pa_kv_cache`, `fused_infer_attention_score_v4`, `…_v5`, `aclgraph_capture` | **not attempted** | W5/W6/W8 are out of the iteration-10 budget once W4 was rejected: the promoted contiguous-fusion ladder already clears the objective, and the sibling `aclnnIncreFlashAttention` family is tiling-rejected (561002) / hang-prone on this exact SoC. Recorded as future work (§6). The probe names are registered and report `ok:false, reason:"not_attempted: …"` rather than claiming a verdict they never measured |

### W9 shape warm-up at load (plan §5 W9)

`Qwen3BatchRuntime::warm_shapes()` runs the **real aclnn ops on scratch buffers** over the served
grid — decode `B ∈ {1,2,4,8,16} × mb ∈ {1,2,4,8,16,32}` (S = mb·16, skipped past `max_seq_len`) plus
packed `T ∈ {1,2,4,8,16,32,64,128,256,640}` for the cast / norm / per-head-norm / rope / merged KV
cast / SwiGlu / AddRmsNorm shapes — from `Qwen3Engine::initialize()` **before**
`InferenceService::Start()` opens the counter window. Measured: **70 shape groups in 89–90 ms**,
`workspace_grow_count_after == 0`, and the invariants verified afterwards:
`kv_free_blocks == 4096`, `kv_active_sequences == 0`, `max_observed_batch_size` untouched (it never
goes through `Forward`, so no synthetic batch can inflate the continuous-batching evidence),
`device_allocation_count` steady-state delta 0. Published as the `shape_warmup` object.

---

## 3. Promoted candidates (one mechanism per measurement)

Every candidate below was measured with `tools/ab_measure.sh` (one bounded server lifetime,
`perf/bench_e.py --runs 3` + `perf/bench.py --runs 3`, `/v1/models` deltas) and is reversible at
runtime through a documented env override, so the A/B is reproducible without a rebuild.

### 3.1 W1 — GQA group collapsed into the M dimension (**kept**, the largest single win)

`AscendOps::attention_paged_decode` now dispatches between two mathematically identical layouts:
`_grouped` (the incumbent: four `for g` loops, scores `[group][B·Nkv][S]`, mask `[g][b][n][S]`) and
`_collapsed` (q's storage `[B,Nq,D]` *is* `[B,Nkv,group,D]` contiguous in kv-major head order, so one
strided view `{batch,group,D}` / strides `{group·D,D,1}` puts the whole group in M: scores
`[B·Nkv][group][S]`, mask `[b][n][g][S]`). **9 launches → 5** per decode layer; no head expansion, no
extra KV traffic, identical scratch bytes (asserted, not resized). The assembler's mask fill order,
the batch validator's mask check and `build_decode_mask()` in the numeric harness all follow the
selected layout, and the all-heads route-C mask branch is untouched.

* Numeric evidence: `paged_attention` runs **both** layouts against the same scalar CPU oracle at the
  unchanged 2e-3 tolerance (no ID added/renamed/removed/skipped) — served
  `group_collapsed_m_dim` worst 3.08e-4 / 6.57e-4, reference layout worst identical,
  `layout_parity_worst = 0.000000` (fp32 and fp16 operands).
* Start-up gate: the collapsed layout must reproduce the incumbent at **≤ 1e-5** on the three probe
  configs `(B,S) ∈ {(6,48),(4,128),(16,512)}` — measured **worst_abs 0.000000 (bit-identical)** on
  all three, so the M=2 Cube tile does not reorder fp32 accumulation here (risk R7 did not fire).
* Measurement: **E-like 633.02 → 712.34** (`[712.1, 712.3, 712.9]`), fixed 874.86 → **948.78**,
  launches/tick **1156.02 → 1044.71 (−111.3, predicted −112)**, `avg_forward_ms` 14.37 → 12.77,
  `device_allocation_count` delta 0, `kv_free_blocks` 4096, 0 errors. Attribution run with the
  mechanism off (`METAINFER_ATTN_GROUP_LAYOUT=loop`) on the final tree: 673.80 tok/s at 1008.29
  launches/tick, i.e. the mechanism is worth **+74 tok/s**.
* Metadata: `decode_attention_group_layout ∈ {group_collapsed_m_dim, per_group_loop}` (new live
  string), `decode_attention_route` stays the truthful `paged_batched_composed_gqa`.

### 3.2 P1.3 — `aclnnRopeWithSinCosCache`: q and k roped in ONE launch (**kept**)

One launch per layer replaces the per-tick `[T,128,128]` rotation-matrix gather **and** the two RoPE
BatchMatMuls, and the 268 MB `[4096,128,128]` fp32 table plus its 42 MB per-tick gather buffer are
**released at init** (`rope_table_.free(); rope_r_.free()`) once the route is selected — 310 MB of HBM
returned, and ~56 MB/tick of redundant rotation-matrix reads removed. A 2 MB `[4096,128]` fp32
cos|sin cache (row = `cos(D/2) | sin(D/2)`, `rope_theta 1e6`, NEOX half-split ladder) is built by
`build_rope_sin_cos_cache()` from the same definition as the matrix table, and the op indexes it with
the assembler's own packed `positions` (int64) — no new host work, no new upload.

* Child verdict: fp32 in/out, `isNeoxStyle=true`, `mropeSection=[0,0,0]`, 2-D q/k, cache row
  `cos|sin`, worst_abs **1.19e-7** vs a NEOX host reference (interleaved hypothesis 3.61 — cleanly
  distinguished, so risk R2 did not fire).
* In-process parity (`probe_iteration10_routes`): the fused op vs the incumbent gather+2 BMMs at
  positions {0,1,2,7,100,4095} — **worst_abs 0.000000** (bit-identical), tolerance 1e-4.
* Measurement (10 runs per config across 2 server lifetimes, interleaved A/B/A/B): fused **749.88
  median / 745.64 mean** vs rotation-matrix **733.75 / 731.18** — the fused route wins by **≈16 tok/s
  (+2.2 %) in both rounds**, and saves 31.2 launches/tick (measured 872.51 → 841.32).
* The incumbent `build_rope_table()` / `rope_neox_bmm()` stay compiled and stay the numeric oracle's
  reference path (`rope_neox` case: max_abs_err 0.000000). Route string `rope_route ∈
  {sin_cos_cache_fused, rotation_matrix_bmm}`; override `METAINFER_ROPE=matrix_bmm`.

### 3.3 W3 — `aclnnSwiGlu` over the contiguous fused `gate|up` buffer (**kept**)

This is the mechanism that undoes iteration 9's `gate_up` regression: the *fusion* was right, the
*strided consumers* were wrong. One `linear_f16` into the fused `[T,2I]` buffer + **one**
`aclnnSwiGlu(dim=-1)` (fp32 in / fp32 out, so the activation stream stays fp32 per plan §5.1.4)
replaces 2 Mm + `silu` + `mul`: **6 launches → 4** per layer, and `silu`/`mul` drop to **0** in the
histogram. The child probe established that the op silus the **FIRST** half, which is exactly the
frozen loader order `concat(gate, up)` (`qwen3_1.7b_contract.md:134`), so no weight row is permuted
and `device_weight_bytes` is unchanged (risk R5 did not fire; the second-half hypothesis is 2.05 rel
away, i.e. unambiguous).

* Numeric evidence: the `swiglu` case body now also runs `swiglu_contiguous` on a **T=3
  row-interleaved** `[T,2I]` fixture with distinct per-row data (a swapped half or a permuted row
  cannot pass) against the same CPU oracle at the unchanged 1e-4 tolerance — measured
  **2e-6** (row0 2e-6, row1 1e-6, row2 0), while the incumbent `silu+mul` pair stays verified against
  the same oracle in the first half of the same body.
* In-process parity: `swiglu_contiguous` vs the incumbent pair on the same values — **worst_rel
  0.000000**, tolerance 1e-5.
* Measurement: with the mechanism off (`METAINFER_SWIGLU=silu_mul`) the final tree drops to
  **730.89** tok/s at 900.83 launches/tick, i.e. W3 is worth **+17 tok/s** and **−59.5 launches/tick**.
* Metadata: `fused_projection_route = gate_up_fused_swiglu`, `swiglu_route = swi_glu_contiguous`.

### 3.4 C2a+C2b — fp16 probabilities and fp16 PV output inside the composed attention (**kept**)

`aclnnSoftmax` emits the fp16 probabilities directly (deleting the `[batch·group·S]` probs cast) and
the PV `aclnnBatchMatMul` writes the fp16 `o_proj` Cube input directly through the same strided
`{batch,group,D}` view (deleting the `[T,Nq*D]` attention cast): **5 launches → 4** per decode layer
plus one fewer cast, −55.7 launches/tick measured. Both are exactly the sanctioned deviation class of
plan §5.1.4 — *an op's own fp16 output replacing a cast that existed solely to feed the next Cube
op*; the residual/hidden stream stays fp32 and the scores/probs accumulation stays fp32.

* Correctness: the start-up decode probe requires the served `o_proj` input to be **bit-identical**
  to `cast_f32_to_f16(incumbent fp32 attention out)` on all three configs — measured
  **12288/12288, 8192/8192, 32768/32768 elements bit-identical**; any mismatch disables both flags.
  The `paged_attention` numeric case also runs the fp16-stage path against the CPU oracle at 2e-3:
  `fp16_stages_worst = 3.31e-4 / 6.27e-4` (the incumbent fp32 path measures 3.08e-4 / 6.57e-4).
* Measurement: throughput-neutral within noise — 10 interleaved runs give **748.15 median** with the
  stages on vs **745.46** with them off (server-to-server spread on this box is ±20 tok/s, so a ±2 %
  effect is not resolvable by wall clock). Kept on the **deterministic** evidence: −55.7
  launches/tick, bit-identical numerics, and the same 0.0 error rate. Overrides
  `METAINFER_ATTN_PROBS_F16=off` / `METAINFER_ATTN_OUT_F16=off`.
* Metadata: `attention_probs_route ∈ {softmax_f16_out, softmax_f32_then_cast}`,
  `attention_out_route ∈ {pv_matmul_f16_out, pv_matmul_f32_then_cast}`.

### 3.5 P0.5 — the 1/sqrt(D) scale folded into a DERIVED fp32 q gamma (**kept**)

`q_norm_scaled[d] = q_norm[d] / sqrt(128)` is built at load time by reading the uploaded fp32
`q_norm` back, scaling on host and uploading a fresh `[128]` fp32 buffer per layer (**14336 bytes
total**, reported as the new `derived_weight_bytes`). The per-layer `mul_scale` launch disappears
(`muls` is **0** in the histogram) and any fused attention route is told `scaleValue = 1.0` through an
explicit variable (`fused_scale_value`), not a comment. The **loaded** `q_norm` bytes are never
mutated, so G3's 8 fingerprints, `sum_tensor_bytes 4063727616` and `device_weight_bytes 3441397760`
are untouched (plan §5.1.5).

* Start-up parity: `per_head_rms_norm(x, q_norm_scaled)` vs `mul_scale(per_head_rms_norm(x,
  q_norm))` — **worst_abs 0.000000**, tolerance 1e-5.
* Measurement: throughput-neutral within noise (749.88 median with the fold vs 745.46 without, over
  10 interleaved runs); kept on the deterministic −30.1 launches/tick (871.46 → 841.32) and the
  bit-exact parity. Override `METAINFER_Q_SCALE=separate`. Metadata `attention_scale_route ∈
  {folded_into_derived_q_gamma, separate_mul_scale}`.
* Bug found and fixed by `paged_prefill_ragged` while landing this: the fp16 q cast still read the
  now-unwritten `q_scaled_` buffer. Chunked prefill (chunk 128) diverged from full prefill by 11.02
  logit units; the cast now reads the same buffer the selected scale route produces, and the case
  passes with `max_abs_err 0.000000`.

### 3.6 C5 — one merged K|V cast before the paged-KV write (**kept**)

With the unfused projection path, the roped K and the raw V are written into one contiguous
`[T, 2·KV]` fp32 staging buffer (`kv32_`: K rows then V rows), so **ONE** `cast_f32_to_f16` feeds
both `InplaceIndexCopy` scatters through the new `paged_kv_write_precast()`. Pool contents are
byte-identical (no arithmetic changes at all); −29.3 launches/tick measured (870.66 → 841.32).
`kv_write_cast_route ∈ {merged_kv_cast, separate_kv_casts}`, override `METAINFER_KV_CAST=separate`.
Verified by the `kv_write` / `paged_kv_write` numeric oracles (fp16-exact, other layers untouched) and
by `paged_prefill_ragged`. Measurement: throughput-neutral (747.23 vs 748.01), kept on the launch
reduction and byte-identity.

### 3.7 Cumulative ladder (each row re-measured, never derived)

```
iteration-9 tree (W0.0)                          E-like 633.02   fixed  874.86   L 1156.02  fwd 14.37 ms
 → W1  GQA group collapsed into M      (−111.3)  E-like 712.34   fixed  948.78   L 1044.71  fwd 12.77 ms
 → W3  aclnnSwiGlu over fused gate|up  ( −59.5)  ┐
 → P1.3 RopeWithSinCosCache (q+k)      ( −31.2)  │  measured together, then
 → C2a softmax fp16 out                ( −28.0)  ├─ attributed one mechanism at a time
 → C2b PV BatchMatMul fp16 out         ( −27.7)  │  by turning each one OFF (§3.3–§3.6)
 → P0.5 derived scaled q gamma         ( −30.1)  │
 → C5  merged K|V cast                 ( −29.3)  ┘
 → FINAL                                        E-like 748.01   fixed 1013.04   L  841.32  fwd 12.13 ms
```

Determinism of the shipped configuration (G12/G16, unchanged contracts): 16 distinct greedy prompts
× 128 tokens give token-identical **and** byte-identical text for concurrent batch-16 vs sequential
batch-1 across two replays; `--selftest-mixed-length` reports `mismatches == 0` on six ladders at
B=8/B=16; `batch_single_equivalence` passes with the device-greedy path.

---

## 4. Rejected candidates (each with its measured reason)

### 4.1 W2 — `aclnnAddRmsNormCast` (**rejected by the op prototype**, −56 launches forgone)

The plan expected `y1Out`/`y2Out` to be an fp32/fp16 pair over fp32 inputs. The installed prototype
on `Ascend910_9362` / CANN 9.2.0 only supports (EZ1009, prepare status 161002, all four dtype
combinations probed × both rstd shapes):

```
SupportInfo[0]: x1(FLOAT16) x2(FLOAT16) gamma(FLOAT16) y1Out(FLOAT) y2Out(FLOAT16) rstdOut(FLOAT) xOut(FLOAT16)
SupportInfo[1]: x1(BFLOAT16) … y2Out(BFLOAT16) … xOut(BFLOAT16)
```

`xOut` — the **residual sum** — is fp16 in every supported combination, so adopting this op would
convert the fp32 residual/hidden stream to fp16. That is forbidden by
`qwen3_operator_contract.md:57` (FP32 hidden state) and by plan §5.1 item 4 ("do not convert the
residual/hidden stream to fp16 … only a *fused op's own* fp16 output may replace a cast that existed
solely to feed the next Cube op"). Per risk R6's ladder the tree therefore keeps iteration 9's
**`add_rms_norm_fused`** (bit-exact, worst_sum 0.000000 / worst_norm 0.000000) plus the two separate
fp32→fp16 Cube-input casts. `fused_residual_norm_route` stays `add_rms_norm_fused`;
`add_rms_norm_cast_fused` is in G7's accepted enum but is **not producible** on this SoC, and the
rejection reason is published live under `child_op_probes.add_rms_norm_cast`.

### 4.2 W4 — `aclnnQkvRmsNormRopeCache` (**rejected by the op prototype**, −252 launches forgone)

Two independent blockers, both measured in the forked child (9 combinations of `cacheMode` × cos/sin
width × `index` semantics × `qOut` aliasing; prepare succeeds, launch fails tiling):

1. `qkv_size` must carry **4** entries, not 3 — `Check qkv_size failed, the size of qkv_size must be
   4` (tiling error 561003/561103). `REG_OP(QkvRmsNormRopeCache)` documents it as
   `[Bqkv, Sqkv, Nqkv, Dqkv]`, i.e. the attribute describes the *input tensor's* shape, not the
   Q/K/V split (that is `head_nums`).
2. **`cache_mode` has exactly one supported value, `"PA_NZ"`**, and in that mode
   `k_cache`/`v_cache` must be the **fractal** `[BlockNum, Nk*D/16, BlockSize, 16]` (int8:
   `[BlockNum, Nk*D/32, BlockSize, 32]`) — *not* the frozen v2 paged-KV pool
   `[num_blocks, block_size, Nkv, head_dim]` row-major that `kv_bytes_per_token_per_rank 114688`,
   `paged_kv.block_lifecycle`, the `paged_attention` CPU oracle and the served `IndexSelect` gather
   are all defined against. Plan W4 unknown #2 is explicit: *accept only a mode that writes
   `[num_blocks,16,Nkv,D]` byte-identically; a layout change is a separate candidate.* It is
   therefore rejected **without** touching the pool layout, and `qkv_prologue_route` reports `none`
   with the reason published live. A NZ pool would additionally multiply the host-built gather index
   by 8 (128 dims arrive as 8 disjoint 16-element fractal runs), which the composed attention route
   cannot afford.
   The prologue is instead optimized by §3.2 (fused q+k RoPE from a cos|sin cache) and §3.5 (scale
   folded into a derived gamma), which together remove 59 launches/tick of the 252 the plan hoped
   for, with **zero** contract risk.

### 4.3 P4.2 — one broadcast mask add for the whole prefill head set (**rejected: device crash**)

W0.2's histogram showed the prefill mask adds are the single largest non-`mm` family (16 same-shape
adds per prefill row per layer, ~67 launches/tick averaged over the E-like mix), so collapsing them
was probed. Both expressions fail on this SoC:

* implicit broadcast `self[16,T,S] + other[1,T,S]`: prepare 0, launch 0, then
  **`aclrtSynchronizeStream` fails with 507057 (EZ9999 internal error)** and the child hangs in
  device teardown until the watchdog SIGKILLs it;
* explicit stride-0 expanded view `other{dims [16,T,S], strides [0,S,1]}`: prepare 0, launch 0, then
  a **vector-core exception** — `MTE accesses an invalid GM address` (errcode 0x800000, fault kernel
  `Add_…_high_performance`, `rtStreamSynchronize … suspect remote error`, 507057).

An earlier probe run appeared to accept the stride-0 variant (worst_abs 0.0); that verdict was an
artefact of the *preceding* implicit-broadcast variant having already poisoned the stream, and the
clean single-variant run crashes. This is exactly why the child-probe discipline exists: the serving
process never launched either variant. `prefill_mask_route` reports
`per_head_same_shape_adds` truthfully, the incumbent 16 adds stay, and the rejection reason is
published under `child_op_probes.add_broadcast`. The device was verified healthy afterwards
(`npu-smi` clean, 17/17 numeric groups re-run green).

### 4.4 `mm_fp16_out` — verified but deliberately **not used**

`aclnnMm` with an fp16 `out` works (worst_rel 3.19e-4). It is *not* adopted because the two
consumers of such a buffer are Vector ops (SwiGlu, the KV-write cast), not a Cube op, so it falls
outside the single sanctioned fp16 deviation class of plan §5.1.4; adopting it would move the FFN
intermediate and the K/V write path off fp32 for an unmeasurable launch saving (the casts are already
merged by §3.6 and SwiGlu is already one launch). Recorded here so the verdict is not lost.

### 4.5 W5 / W6 / W7 / W8 — not landed (recorded as future work)

* **W5 `aclnnGatherPaKvCache`** (−28 launches/tick): only in scope when W6 is rejected *and* the
  promoted ladder misses the objective. The ladder clears it by 13 %, so the slot was spent on W1–W3
  + P1.3/P0.5/C5 instead. The `paged_kv_gather_route` stays `index_select`.
* **W6 `aclnnFusedInferAttentionScoreV4/V5`** (−196 launches/tick): the highest-payoff item left, and
  the highest-risk one — the sibling `aclnnIncreFlashAttention` family is tiling-rejected (561002) on
  this exact SoC and a failed prepare hangs the calling thread, while a launched-but-never-completing
  kernel hangs the stream. With W4 rejected and the objective already met by 13 %, spending the
  terminal iteration's remaining budget on a candidate whose failure mode can strand the NPU was not
  justified. If it is attempted later: child probe only, `query=[B,1,Nq*D]` fp16 `BSH`,
  single-element `aclTensorList` K/V over `[num_blocks,16,8,128]`, int32 block table,
  `actualSeqLengths = past+1`, `scaleValue = 1.0` (**asserted**, since P0.5 folds the scale into the
  derived gamma), `blockSize 16`, `preTokens = nextTokens = INT_MAX`; promotion needs all five
  conditions of plan W6 including distinct-per-head GQA mapping and NaN detectability.
* **W7 unified mixed tick** (+10–14 % wall): requires token-identical output on a forced-mixed
  fixture and lands **alone**; 39–41 of ~272 ticks per run are mixed, so the gain is real but the
  determinism risk (a decode row's `S` becoming composition-dependent) is the largest in the plan.
  Not attempted; `unified_mixed_ticks` reports **0** truthfully and `mixed_batch_calls` (63 over a
  3-run window) counts the model calls that carried both kinds.
* **W8 AclGraph capture**: stretch, gated on W1–W4 promotion plus spare budget. Not attempted;
  `graph_route = eager` with `graph_captures/replays/evictions/fallbacks = 0` (all published, none
  claimed). Note the plan's hard constraint would apply anyway if W6 ever lands: host-side
  `actualSeqLengths` must disable capture.

---

## 5. Guardrails honoured (plan §5.1, all 15 items)

1. `aclnnIncreFlashAttention` (V1–V4, paged or dense) was **never re-probed** — not in the serving
   process and not in a child; the iteration-9 rejection stands and the routes remain unselectable.
2. The strided consumers (`per_head_rms_norm_strided`, `silu_strided`, `mul_strided`,
   `cast_f32_to_f16_strided`) stay **default-off**; the histogram confirms `silu`/`mul` are 0 and the
   FFN reads the fused buffer through one *contiguous* SwiGlu.
3. Route C (`bmm_all_q_heads`) is still not selectable for serving; W1 gets the same launch saving
   with zero extra KV traffic.
4. The residual/hidden stream stays **fp32**; the only fp16 outputs adopted are an op's own output
   replacing a cast that existed solely to feed the next Cube op (§3.4), each with bit-exact evidence.
5. No loaded weight byte is mutated: the scaled q gammas are **derived** buffers reported under
   `derived_weight_bytes 14336`; `device_weight_bytes 3441397760` and `sum_tensor_bytes 4063727616`
   are unchanged and still asserted by G3.
6. No `aclnnAttentionToFFN` / `FFNToAttention` / `AttentionWorkerScheduler` / `AttentionWorkerCombine`,
   no HCCL, no rank topology: `tensor_parallelism` stays disabled and no TP field exists.
7. Scheduler / admission / packing / HTTP / JSON / tokenizer / detokenizer / allocator untouched
   (`avg_assemble_validate_ms` + `avg_upload_ms` + `avg_apply_ms` remain ≈0.1 ms of a 12.13 ms
   forward). The assembler changed only where a device op replaced host work (the mask fill order).
8. The fixed 128/128 point was treated as a floor, not a target: 874.86 → **1013.04** (G15 ≥ 828,
   G14 ≥ 600).
9. `max_concurrency 16`, `max_batched_tokens`, `kv_block_size 16`, `kv_capacity_policy`,
   `max_context_length 4096`, KV dtype fp16 and the 7516192768-byte pool are all unchanged.
10. The single per-sub-batch stream sync, the whole-batch-atomic `AdvanceBatch`, the single-ACL-owner
    thread invariant and the transactional tick order are untouched; no `detach()` anywhere. The
    forked probe children are reaped by the forking thread and only their own PIDs are signalled.
11. The device-greedy guard is unchanged: `all_greedy` still cleared for any `temperature > 0` /
    `top_k` / `top_p` / repetition penalty, `finite_checked` set only when the value scan ran, full
    `[R,151936]` logits stay on device.
12. The frozen **17** numeric case IDs are unchanged — no ID added, renamed, removed or skipped
    (`missing=[] skipped=[]`), tolerances unchanged (paged attention 2e-3, chunk equivalence 1e-2,
    logits 5e-3); every new route is verified **inside** an existing body with the incumbent kept as
    the reference.
13. No `msprof`, `ccec`, `cmake`, `msopgen` or clock change was invoked; every build went through
    `bash build.sh`.
14. One mechanism per measurement; nothing stacked into a single A/B.
15. Every route string in `/v1/models` is produced by the code that actually runs (including the
    `none`/`eager` values of rejected candidates), and no `avg_*` counter includes the start-up
    probes, the child probes or the W9 warm-up (the window opens at `InferenceService::Start()`).

---

## 6. Future work (no iteration 11 exists; recorded for the next task run)

1. **W6 fused block-table attention** — the only remaining large term (168 launches/tick of
   `batch_matmul` + `softmax` + `cast` + the 56/tick `index_select` gather). Needs the child-probe
   protocol above and a device-recovery plan for a hung kernel.
2. **W7 unified mixed tick** — 39–41 mixed ticks per run each pay the full fixed cost twice.
3. **A paged-KV NZ pool** would unlock W4's `qkv_rms_norm_rope_cache` (−252 launches/tick) but is a
   v3 KV contract: `kv_bytes_per_token_per_rank` is unchanged (same element count) while
   `paged_kv.block_lifecycle`, the `paged_attention` oracle and the gather index (8× larger, or a
   block-table-native gather op) all change. Only worth it together with item 1.
4. **Custom Ascend C fused paged GQA decode attention** (perf-plan P4.3): one kernel for
   gather+scale+QKᵀ+mask+softmax+PV would remove ~170 launches/tick; effort HIGH.
5. **Prefill mask without 16 adds**: since broadcasting crashes (§4.3), the alternatives are a
   device-side mask expansion (one `IndexSelect`/`Expand` per sub-batch instead of 16 adds per row
   per layer) or a causal-mask-free formulation using `actualSeqLengths` inside a fused attention op.
