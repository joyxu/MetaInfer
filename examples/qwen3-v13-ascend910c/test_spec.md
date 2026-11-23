# TEST SPEC — iteration 13 · `test.sh` (Qwen3-1.7B / Ascend 910C / CANN 9.2.0)

This supersedes the iteration-11 `test_spec.md` **only** where iteration-13 mechanisms add or
redefine gates/fields; every inherited assertion stays. `test.sh` is agent-owned, lives in the
iteration root, is executable, and is the **only** thing the implementer runs to prove the iteration.
`build.sh` and `serve.sh` are system-owned / frozen and must not be edited (assert them byte-identical
to iteration 12).

---

## 1. Inputs

| input | value / source |
|---|---|
| working directory | `/mnt/workspace/runs/v2/workspace/013` |
| model | `MODEL_DIR=/mnt/workspace/models/Qwen3-1.7B/qwen3-1.7b-f16.gguf` (F16 GGUF, 311 tensors, `data_offset 5951584`, `tensor_info_end 5951573`, `sum_tensor_bytes 4063727616`, `device_weight_bytes 3441397760`, `derived_weight_bytes 14336`, tied `lm_head`) |
| device | one Ascend 910C, `soc_version Ascend910_9362`, `target_arch ascend910_93`, CANN root `/home/developer/Ascend/ascend-toolkit/latest` |
| build | `bash build.sh` (system-owned; `cmake` + `cmake --build --parallel 4`) → `build/metainfer_cpp_server` and `build/qwen3_numeric_tests`. The first build in this directory **discards the copied CMake cache** (`build.sh:24-30`, because `build/CMakeCache.txt` records `CMAKE_HOME_DIRECTORY=/mnt/workspace/runs/v2/workspace/012`) and is therefore a full rebuild |
| server start | `MODEL_DIR=<model> bash serve.sh <free-port>` — foreground `exec`, no daemon, no mock fallback |
| server stop | `kill -TERM <saved-pid>` then `wait`; escalate to `SIGKILL` only after a 10 s grace |
| CLI | `./test.sh` (all gates) · `./test.sh --only G7,G18,G19,G20` · `./test.sh --from G9` · env `GATES="G1 G2"` |
| profiling | **OFF**. The script must never invoke `msprof`, `ccec`, `cmake`, `msopgen`, a profiler, or a clock change. `npu-smi info` is read-only telemetry and is allowed |
| python | `python3` stdlib only (`urllib`, `http.client`, `json`, `socket`, `threading`, `statistics`, `time`). The existing `perf/bench.py` and `perf/bench_e.py`. No third-party package, no download |
| A/B helpers | `tools/freeze_baseline.sh <label>` (W0 denominator), `tools/ab_measure.sh <label>` (per-mechanism arm). Both are diagnostic, never gates |

Frozen configuration the script must **assert, never re-derive**: `max_context_length 4096`,
`max_concurrency 16`, `max_active_requests 16`, `kv_block_size 16`,
`kv_capacity_policy full_context_per_request`, `kv_total_blocks 4096`,
`kv_blocks_per_full_context_request 256`, `kv_bytes_per_token_per_rank 114688`,
`kv_pool_bytes_per_rank 7516192768`, `max_total_cached_tokens 65536`,
`guaranteed_full_context_requests 16`, `kv_dtype fp16`, `num_layers 28`, `hidden_size 2048`,
`intermediate_size 6144`, `num_attention_heads 16`, `num_key_value_heads 8`, `head_dim 128`,
`vocab_size 151936`, `tie_word_embeddings true`, `weight_format f16_gguf`, `cann_version 9.2.0`,
`data_offset 5951584`, `tensor_count 311`, `device_weight_bytes 3441397760`,
`derived_weight_bytes 14336`.

Frozen numeric case IDs (**17, harness-owned, no ID added / renamed / removed / skipped**) and their
untouched tolerances:
`cast_fp32_to_fp16 rms_norm per_head_rms_norm rope_neox kv_write prefill_gqa swiglu greedy f16_linear
prefill_decode_equivalence weight_fingerprint paged_kv_write paged_attention paged_prefill_ragged
kv_capacity_contract packed_sequence_isolation batch_single_equivalence`
(`paged_attention` atol/rtol `2e-3`, chunk equivalence `1e-2`, logits `5e-3`, elementwise `1e-4`).

---

## 2. Structure

```
ALL_GATES=(G1 ... G20)          # G20 is REDEFINED in iteration 13 (see §3)
GATES_IMPLEMENTED=(G1 ... G20)  # a gate in ALL_GATES that is not implemented is a HARD failure, never a skip
```

* One server lifetime per gate group where possible (`start_server` / `stop_server` reuse a single
  process across adjacent gates, as today).
* `assert_clean_stop <gate> <label>` runs after **every** workload: exit status 0, no
  `glibc detected` / `Aborted` / `terminate called` / EE-fatal marker in the server stderr, port free,
  no stray process (checked with the saved PID and `/proc/<pid>/exe`, **never** a bare
  `pgrep -f metainfer_cpp_server`), and `CLEAN_STOPS_OK/CLEAN_STOPS_TOTAL` counted.
* `gate_ok` / `gate_fail` record status + a one-line human detail; the first failing gate is named in
  `notes`.
* Nothing is skipped: a missing artifact (`build/numeric_report.json`, `perf/report_e.json`,
  `perf/report_e_mimic.json`, `perf/baseline_v12.json`) fails the gate that needs it.
* Every expected value lives in `test.sh`, never read back from the binary's own report.

---

## 3. Gates, suites and expected results

| gate | frozen suite(s) evidenced | command / input | expected output ("correct") |
|---|---|---|---|
| **G1** | `base.build_and_lifecycle` | `bash build.sh`; `--help`, `--version`; `serve.sh` with a bad model path; SIGTERM after idle | both binaries exist; `--help`/`--version` exit 0 **without loading the model**; bad path prints the real path and exits non-zero (no mock); server binds, answers `/v1/models`, exits 0 ≤ 10 s after SIGTERM |
| **G2** | `base.operator_numerics` | `./build/qwen3_numeric_tests --model "$MODEL_GGUF" --json --report build/numeric_report.json` | all 17 harness-owned IDs present with `status=pass`, `missing=[]`, `skipped=[]`; **run twice in G20** (kill-switches OFF then ON) with identical per-group `worst_abs`/`worst_rel` |
| **G3** | `base.real_model_loading` | `LOAD_REPORT` on stdout + `weight_fingerprint` detail | `data_offset 5951584 == align_up(tensor_info_end 5951573, alignment 32)`; `sum_tensor_bytes 4063727616`; `n_tensors 311`; `device_weight_bytes 3441397760`; `tie_word_embeddings true`; the 8 device-read fingerprints match; the **wrong base `5933280` is rejected** |
| **G4** | `base.forward_numerics` | from the G2 report | `prefill_decode_equivalence` ≤ 1e-2; logits ≤ 5e-3; all values finite |
| **G5** | `base.tokenizer_and_chat_template` | CPU-only tokenizer/template checks | vocab 151936, eos 151645, chat template from the real file, `enable_thinking=false` default, round-trip encode/decode stable |
| **G6** | `base.single_sequence_generation` | in-process generation | deterministic greedy tokens; identical across repeats; not empty, not fixed, not an echo |
| **G7** | `base.openai_http_api` + capability metadata | `GET /v1/models`, `POST /v1/chat/completions` (`model=probe` and `model=default`), error paths | see §4 for the full metadata table; `choices[0].message.content` a non-empty JSON-escaped string; `finish_reason` `stop`/`length`; 400 on `stream:true` and on bad input; 404/405/413 as specified; `max_observed_batch_size >= 2` after concurrent distinct prompts |
| **G8** | `base.build_and_lifecycle` | bounded shutdown under load | exit 0, port free, no glibc/abort marker |
| **G9** | `paged_kv.block_lifecycle` | exhaustion → release → reuse | a request whose `prompt + max_new_tokens` can never fit is rejected immediately with state unchanged; a failed `ReserveBatch` leaves `kv_free_blocks` untouched; after release `kv_free_blocks == 4096`, `kv_active_sequences == 0`; `device_allocation_count` flat within the lifetime |
| **G10** | `paged_kv.paged_attention` | from the G2 report | `paged_attention` ≤ 2e-3 with shuffled non-contiguous blocks, block boundary 15→16→17, GQA 2:1; `paged_prefill_ragged` `0.000000` |
| **G11** | `continuous_batching.admission` | 45 concurrent requests at c=16 | bounded queue behaviour, no serialization behind one global mutex, `queue_wait_ms_p50` small, `empty_ticks`/`failed_ticks` 0, `max_observed_batch_size == 16` |
| **G12** | `continuous_batching.sequence_isolation` | 16 distinct prompts concurrently vs each prompt sequentially | **token-identical** outputs; no cross-talk (each response contains only its own marker); batch-16 == batch-1 |
| **G13** | `integration.paged_kv_continuous_batching` | mixed burst with ~3800-token contexts + 14 short requests, disconnects, one cancel | all complete; ≥ 237 physical blocks crossed per long request; other sequences' block tables unchanged by a cancel; `kv_free_blocks` back to 4096 |
| **G14** | perf floor (fixed point) | `perf/bench.py --concurrency 16 --input-tokens 128 --output-tokens 128 --temperature 0 --warmup 3 --runs 3 --assert-gate` | `tokens_per_sec >= 600` and `>= 0.5 × vLLM reference`; **`>= 1012` (iteration-12 no-regression floor)**; `error_rate 0.0`; `max_observed_batch_size >= 2`; `finish_reason == length` per request |
| **G15** | `base.build_and_lifecycle` | c=16 128/128 load then SIGTERM | exit 0, no glibc/abort marker, port free |
| **G16** | `integration.paged_kv_continuous_batching` | mixed-length padding / batch-vs-single | `batch_single_equivalence` holds; no padding-induced divergence |
| **G17** | `paged_kv.block_lifecycle` + robustness | long context, disconnect, bounded concurrency | bounded return on every failure path; blocks fully reclaimed; clean stop |
| **G18** | perf objective (E-like) | `perf/bench_e.py --concurrency 16 --requests 45 --temperature 0 --warmup 1 --runs 3 --json perf/report_e.json --assert-gate` | 45 mixed prompts (`OUT_LEN_MIX = [24]*25+[60]*10+[100]*6+[180]*3+[140]*1`, 2480 output tokens), c=16, profiling OFF, **median of 3**: `e_like_tokens_per_sec >= 600` (objective `>= 700`, committed `>= 660`); `error_rate 0.0`; `avg_top_level_ops_per_tick` and `avg_aclnn_launches_per_tick` below the bounds (inherited `< 692` / `< 926`, **re-tightened once at the end of the iteration to `measured × 1.10`, never loosened**; expected measured ≈ 480 / ≈ 624 after A2+A4); `kv_free_blocks 4096`; `device_allocation_count_delta == 0`; **attribution identities**: `abs(avg_forward_ms − (avg_dispatch_ms + avg_sync_wait_ms)) <= 0.05`, and **new in iteration 13** `abs(avg_dispatch_ms − (avg_prepare_ms + avg_launch_submit_ms)) <= 0.05` and `abs(avg_sync_wait_ms − (avg_sync_stream_ms + avg_d2h_ms + avg_sample_host_ms)) <= 0.05`; the ≥ 0.90 tick-coverage sum; clean stop |
| **G19** | oracle alignment | ONE server lifetime, two arms: (a) `perf/bench_e.py --oracle-mimic --prompt-set long --ladder-repeats 1 --json-mimic perf/report_e_mimic.json`; (b) `perf/bench_e.py --oracle-mimic --prompt-set oracle --heavy-client <fitted N> --ladder-repeats 3 --json-mimic perf/report_e_mimic_oracle.json` | ladder c=1→4→16 with `runs_per_level 1`, `primary_tokens_per_sec` = the c=16 level; (a) `primary >= 0.95 × G18 e_like median`; (b) `primary_tokens_per_sec_min >= 900` **and** `primary_tokens_per_sec_min × 0.84 >= 660`; `error_rate 0.0` on both; `sum(launch_hist) == aclnn_launch_count`; `host_loadavg_start/end` and `host_cpu_count` recorded; the fitted `--heavy-client N` and derate written to `V13_PERF.md`; clean stop. **The `--prompt-set`, `--heavy-client` and `--ladder-repeats` flags must actually exist in `perf/bench_e.py` in this iteration** (they were specified but never implemented — spec/runner drift is a hard failure) |
| **G20** (redefined) | `base.operator_numerics`, `base.forward_numerics`, `paged_kv.paged_attention`, `continuous_batching.sequence_isolation` | two numeric runs — (i) every iteration-13 kill-switch OFF (`METAINFER_ADDNORM_F16=off METAINFER_SWIGLU_F16=off METAINFER_ROPE_F16=off METAINFER_KV_WRITE=separate METAINFER_KV_GATHER=separate METAINFER_PREFILL_MASK=per_head`), (ii) default/ON — plus one server lifetime running the E-like window with the new routes ON | 17/17 in **both** runs with identical per-group `worst_abs`/`worst_rel`; the three start-up decode-attention parity configs (B,S) = (6,48), (4,128), (16,512) and `paged_prefill_ragged` still `0.000000 (<= 1e-5)`; batch-1 vs batch-16 **token-identical** with the new routes ON; `avg_aclnn_launches_per_tick` ≤ the re-tightened G18 bound and strictly below the A/B baseline in `perf/baseline_v12.json`; `device_allocation_count` delta 0; every published route string matches the probe verdicts; clean stop. **The iteration-11 G20 (prepared-executor cache) is WITHDRAWN** — A3 is banned this iteration, `op_cache_route` must stay `eager`, and a gate may not specify an unshipped mechanism |

---

## 4. `GET /v1/models` evidence (required because Paged KV + Continuous Batching are selected)

`200 application/json`, `object == "list"`, `data[0] == {id:"qwen3-1.7b", object:"model",
owned_by:"metainfer", created:<int>}`, and `data[0].metainfer` containing:

* **Capabilities:** `capabilities == ["paged_kv_cache","continuous_batching"]` and **must not**
  contain `tensor_parallelism` or `speculative_decoding`. No `tp_size`/`world_size`/`rank`/
  `device_ids`/`weight_sharding`/`collective_backend` key may appear (both are disabled capabilities).
* **Paged KV:** `kv_block_size == 16` (from `PagedKvConfig.block_size_tokens`, `src/paged_kv.cpp`),
  `kv_capacity_policy == "full_context_per_request"` (from `PagedKvConfig.capacity_policy`).
* **Continuous Batching:** `max_concurrency == 16` (from the `ContinuousScheduler` config,
  `src/scheduler.cpp`) and `max_observed_batch_size` — a live monotone counter updated **only** in
  `Qwen3BatchRuntime::Forward` on an executed multi-row `StepPlan` (never from socket count, queue
  depth or the configured maximum).
* **Either feature:** `max_context_length == 4096` (from `EngineOptions::max_model_len` →
  `BatchLimits::max_kv_len`).
* **Advisory capacity diagnostics** (exposed because the implementation tracks them reliably; **not**
  acceptance gates, never fabricated): `max_total_cached_tokens 65536`,
  `guaranteed_full_context_requests 16`, `kv_bytes_per_token_per_rank 114688`,
  `kv_pool_bytes_per_rank 7516192768`, `kv_total_blocks 4096`, `kv_free_blocks`,
  `kv_high_water_blocks`, `kv_active_sequences`, `device_allocation_count`.
* **Model/loader:** the frozen list in §1, all traceable to `Qwen3GgufModel::load_report_json()`.
* **Route strings** — each must be a value the code can actually emit (G7 checks the tuple), and after
  iteration 13 the newly live ones are: `fused_residual_norm_out_route ∈ {fp16_y2, fp32_y2}`,
  `swiglu_out_route ∈ {fp16_out, fp32_out}`, `rope_out_route ∈ {qk_f16_out, fp32_out}`,
  `paged_kv_write_route ∈ {merged_index_copy_adjacent, index_copy, memcpy_rows, unresolved}`,
  `paged_kv_gather_route ∈ {merged_index_select, index_select, unused_paged_blocktable_fused_attention}`,
  `prefill_mask_route ∈ {head_expanded_single_add, per_head_same_shape_adds, broadcast_stride0_add}`
  plus `prefill_mask_expanded_calls` / `prefill_mask_per_head_calls` counters. Unchanged and still
  asserted: `decode_attention_route`, `decode_attention_group_layout`, `decode_greedy_route`,
  `fused_projection_route`, `fused_residual_norm_route`, `rope_route`, `swiglu_route`,
  `attention_scale_route`, `attention_probs_route`, `attention_out_route`, `kv_write_cast_route`,
  `prefill_attention_route`, `op_cache_route == "eager"`, `graph_route == "eager"`,
  `http_keepalive_route == "close_per_request"`, `affinity_route`, `owner_cpuset`, `http_cpuset`,
  `soc_version`, `kv_attn_dtype`.
* **Attribution counters (new in W1):** `avg_prepare_ms`, `avg_launch_submit_ms`,
  `avg_sync_stream_ms`, `avg_d2h_ms`, `avg_sample_host_ms` — alongside the unchanged
  `avg_forward_ms`, `avg_dispatch_ms`, `avg_sync_wait_ms`, `avg_build_next_ms`,
  `avg_assemble_validate_ms`, `avg_upload_ms`, `avg_apply_ms`, `avg_publish_ms`,
  `avg_aclnn_launches_per_tick`, `avg_top_level_ops_per_tick`, `avg_rows_per_call`, `launch_hist`,
  `launch_hist_sum`, `batch_rows_hist`, `engine_idle_ms`, `queue_wait_ms_p50/p99`,
  `host_cpu_count`, `host_loadavg`, `child_op_probes.<name>.{ok,reason,wall_ms}` (including the newly
  registered `rms_norm_f16_out`, `add_rms_norm_f16_y2`, `swi_glu_f16_out`, `rope_f16_out`, whose
  `ok=false` verdicts must be published with their real reasons, not hidden).
* No prompt text, token content, weight bytes or KV bytes anywhere in the response.

---

## 5. Required stdout JSON

The **last** line of stdout on success is exactly one JSON object:

```json
{
  "passed": true,
  "perf": {
    "tokens_per_sec": 717.4,
    "ms_per_request": 0.0,
    "error_rate": 0.0,
    "num_requests": 45,
    "total_output_tokens": 2480,
    "wall_s": 3.46,
    "e_like_tokens_per_sec": 917.4,
    "e_like_error_rate": 0.0,
    "e_like_num_requests": 45,
    "e_like_total_output_tokens": 2480,
    "e_like_wall_s": 2.9,
    "e_like_max_observed_batch_size": 16,
    "e_like_mixed_ticks_delta": 13,
    "e_like_device_allocation_count_delta": 0,
    "e_like_launch_hist_sum_delta": 198443,
    "avg_top_level_ops_per_tick": 478.2,
    "avg_aclnn_launches_per_tick": 621.5,
    "avg_rows_per_call": 9.21,
    "avg_forward_ms": 9.71,
    "avg_dispatch_ms": 5.12,
    "avg_sync_wait_ms": 4.59,
    "avg_prepare_ms": 2.4,
    "avg_launch_submit_ms": 2.72,
    "avg_sync_stream_ms": 3.9,
    "avg_d2h_ms": 0.42,
    "avg_sample_host_ms": 0.27,
    "avg_build_next_ms": 0.05,
    "avg_assemble_validate_ms": 0.13,
    "avg_upload_ms": 0.17,
    "avg_apply_ms": 0.03,
    "avg_publish_ms": 0.02,
    "e_like_oracle_mimic_tokens_per_sec": 830.1,
    "e_like_oracle_mimic_tokens_per_sec_min": 812.6,
    "e_like_oracle_mimic_derate": 0.86,
    "e_like_oracle_mimic_error_rate": 0.0,
    "e_like_oracle_mimic_ladder": {"c=1": 101.2, "c=4": 340.5, "c=16": 830.1},
    "ttft_p50_ms": 180.4,
    "ttft_p99_ms": 640.2,
    "itl_p50_ms": 6.1,
    "decode_slope_ms_per_token": 6.0,
    "max_observed_batch_size": 16,
    "single_stream_tokens_per_sec": 101.2,
    "kv_high_water_blocks": 1024,
    "device_allocation_count": 426,
    "model_batch_calls": 5067,
    "input_tokens": 128,
    "output_tokens": 128
  },
  "notes": "numeric cases 17/17 (twice, kill-switches off/on identical); gates run: G1 ... G20; clean_stops=16/16; numeric routes: merged_index_copy_adjacent merged_index_select paged_per_row_composed_gqa; decode_attention_route=paged_batched_composed_gqa fused_residual_norm_route=add_rms_norm_fused fused_residual_norm_out_route=fp16_y2 swiglu_route=swi_glu_contiguous swiglu_out_route=fp16_out rope_route=sin_cos_cache_fused rope_out_route=qk_f16_out prefill_mask_route=head_expanded_single_add paged_kv_write_route=merged_index_copy_adjacent paged_kv_gather_route=merged_index_select op_cache_route=eager graph_route=eager affinity_route=owner_pinned http_keepalive_route=close_per_request; launches/tick 763.28 -> 621.5"
}
```

Rules:

1. `passed` is `true` only if **every selected gate** recorded `ok`. A missing or unimplemented gate
   is a failure, never a skip.
2. `perf.tokens_per_sec` is the **E-like 45-mixed c=16 median** from `perf/report_e.json` (the frozen
   objective). Precedence, unchanged from iteration 10-12: seed from `perf/report.json` (fixed
   128/128, G14) → override with the E-like keys → override with the oracle-mimic keys. If no perf
   data exists, `perf` must still contain `"tokens_per_sec": 0.0`.
3. Every numeric value is a JSON number (never a string); `null` values from an unrun stage are
   dropped rather than emitted.
4. `notes` states: the numeric case count `N/17` (and that G20 ran it twice), the gates actually run,
   the clean-stop ratio, the numeric routes, **every** live route string (including the iteration-13
   additions `fused_residual_norm_out_route`, `swiglu_out_route`, `rope_out_route` and the merged
   `paged_kv_write_route` / `paged_kv_gather_route` / `prefill_mask_route` values), and the
   before→after `avg_aclnn_launches_per_tick`. On failure, `notes` is replaced by
   `first failed gate <Gn>: <detail>`.
5. No secrets, prompt text, token content, weights or KV bytes in any output.

---

## 6. Success criteria for the iteration (all must hold)

* `passed == true` with `G1..G20` all `ok`.
* 12/12 frozen correctness suites evidenced (mapping in §3); 17/17 numeric case IDs with untouched IDs
  and tolerances, run twice (routes OFF and ON) with identical per-group errors.
* Deterministic: batch-1, batch-16 and mixed workloads produce token-identical output to their
  sequential baselines (G12/G16/G20).
* Clean stop after every workload; no residual process, no residual device memory
  (`kv_free_blocks 4096`, `device_allocation_count` delta 0).
* Exact `/v1/models` metadata traceable to live runtime state, `max_concurrency 16`,
  `capabilities == ["paged_kv_cache","continuous_batching"]`.
* Perf: E-like `>= 600` hard floor at `error_rate 0.0` (objective `>= 700`, committed `>= 660`,
  predicted by `e_like_oracle_mimic_tokens_per_sec_min × 0.84 >= 660`); fixed 128/128 `>= 1012`
  (no regression); `avg_aclnn_launches_per_tick` strictly below the `perf/baseline_v12.json` value.
* No disabled capability introduced (no TP/HCCL/rank topology, no speculative decoding), no mock /
  fixed-answer / echo / CPU-LM-head fallback, no profiler invocation, `build.sh` and `serve.sh`
  byte-identical to iteration 12.
* `V13_PERF.md` records the W0 denominator, the A1-lite attribution table (with the skipped A1.3/A1.4
  and why), one section per mechanism (child-probe verdict, launch delta, bit-identity evidence, A/B
  median **and** dispersion, loadavg, promote/revert decision), and the fitted `--heavy-client N`.
