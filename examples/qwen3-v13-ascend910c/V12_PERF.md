# V12_PERF.md — iteration 12 performance record (host-side gap closure attempt)

Label `ascend-qwen3-1.7b-v2-quality-2` · `gen-cpp-infer-framework` · `ascend-910c-cann`
(`soc Ascend910_9362`, CANN 9.2.0 at `/home/developer/Ascend/ascend-toolkit/latest`) · model
`/mnt/workspace/models/Qwen3-1.7B/qwen3-1.7b-f16.gguf` (F16 GGUF) · single NPU · host 40 CPUs
(`0-39`) · **profiling OFF for every number below** (no `msprof`, no profiler of any kind was
launched by the agent).

Iteration-12 objective (frozen in `extra_notes`): *the official-vs-in-tree gap is the only target*.
Implement **only** host/client-side gap fixes — pin the ACL-owner thread with
`pthread_setaffinity_np`, reduce/isolate the 128 HTTP worker threads so they cannot contend with the
single ACL owner, optionally `TCP_NODELAY`. No new fusions, no change to the 12 suites / 17 numeric
IDs / tolerances, no change to the v2 paged-KV contract, `max_concurrency 16`, no TP, no speculative
decoding, no `msprof`. One mechanism per A/B. Target official E ≥ 700 tok/s with 0 errors; keep fixed
128/128 ≥ 1012. **"If P0.3 cannot clear 700, stop and report the measured gap rather than stacking
unrelated changes."**

---

## 1. Headline

| item | result |
|---|---|
| Inherited tree state (iteration 11) | **RED** — the C4 aclnn prepared-executor cache shipped **default-ON** and failed 3 of the 17 frozen numeric cases |
| Repair applied | C4 made **opt-in** (`METAINFER_OP_CACHE=on`); default route is `eager`, i.e. the incumbent two-phase prepare+launch path byte-for-byte |
| Numeric cases on the shipped binary | **17/17 pass**, `missing=[]`, `skipped=[]`, `passed=true` (gate G2) |
| P0.3.1 owner-thread pinning | **implemented, active by default** (`affinity_route=owner_pinned`, `owner_cpuset=38,39`, `affinity_source=default_last_two`) |
| P0.3.2 HTTP-pool isolation | **implemented, active by default** (`http_cpuset=0-37`, disjoint from the owner) |
| P0.3.2 HTTP-pool *shrink* 128 → 32 | **measured and reverted**: 4 A/B arms show the shrink buys nothing (3-of-3 mimic comparisons favour the wider pool) ⇒ shipped default stays **128**, isolated |
| `TCP_NODELAY` on accepted sockets | **implemented** (`src/http_server.cpp:146`) |
| E-like 45-mixed, c=16, in-tree median | **742.3 – 770.8** tok/s across 7 server lifetimes (iteration-10 reference 744.89) |
| oracle-mimic primary (c=16) | **681.3 – 774.6** (iteration-10 reference 768.85) |
| fixed 128/128, c=16 | **1010.6 – 1012.8** (floor 1012 held: 1012.77 on the shipped-config run) |
| `error_rate` on every workload | **0.0** (0 errors in 7 lifetimes, ~1400 requests) |
| Determinism | G12: batch-16 token ids/text **byte-identical** to batch-1 across two replays |
| Clean stop | 4/4 in the first batch, plus every A/B arm exited 0 on SIGTERM |
| **Net effect of P0.3 on throughput** | **≈ 0 (inside box noise)** — see §4/§5 |
| Official-E prediction | in-tree unchanged ⇒ official ≈ **0.836 × 742…771 ≈ 620…645**, i.e. **< 700** |
| Decision | **STOP per the directive** and report the measured gap (§5) instead of stacking unrelated changes |

---

## 2. First fix: the inherited tree was RED (correctness before performance)

Iteration 11 never reached pipeline C; its own postmortem records that the new C4 cache was
numerically wrong while enabled **by default**:

| frozen case | iteration-11 observed failure (route `prepared_executor_reuse`, capacity 8192) |
|---|---|
| `paged_attention` | `configuration 1 failed: row/head 2048 device -0.037106 vs oracle -0.239206 (atol/rtol 0.002000)` |
| `packed_sequence_isolation` | `aclrtSynchronizeStream failed (code=507035) … EZ1001: Input tensor's shape[[6, 1]] should be same with output's shape[[6]]`, preceded by `GatherV3::CheckIdxValue … Index -5375822409487995539 out of range[0 32768)!` and `rtStreamSynchronize execution failed, reason=vector core exception` |
| `prefill_decode_equivalence` | `(code=507057): Expected 3 dimension input, but got selfTensor with sizes [2, 2, 1, 8]` |

All three are stale-executor replay: a cached `aclOpExecutor` re-launched against operands whose
shape/identity had changed (`OpKey` cannot represent >4-D operands, so distinct sites can collide).

Iteration 12 is explicitly *not* the place to re-attempt P0.1, so the mechanism was made opt-in
rather than repaired:

* `include/metainfer/ascend_device.hpp` — `PreparedOpCache::enabled_` default `true` → **`false`**,
  with a `disabled_reason_` that names the iteration-11 evidence.
* `src/ascend_device.cpp:386 op_cache()` — resolved once: `METAINFER_OP_CACHE=on` enables, any other
  value (or no value) keeps the eager route.
* `src/qwen3_batch_runtime.cpp:285` — same policy at runtime construction; `on` is still refused when
  the forked child probe `executor_reuse` rejected reuse.

With `enabled()==false`, `run_aclnn_keyed()`
(`include/metainfer/ascend_device.hpp:424`) sets `keyed=false` and executes exactly the incumbent
`prepare → ws->ensure → launch` sequence, so the device path is the iteration-10 one. Verified:
`op_cache_route=eager` in `/v1/models`, and **17/17** numeric cases pass:
`cast_fp32_to_fp16, rms_norm, per_head_rms_norm, rope_neox, kv_write, prefill_gqa, swiglu, greedy,
f16_linear, paged_kv_write, paged_attention (2e-3), packed_sequence_isolation, kv_capacity_contract,
weight_fingerprint, prefill_decode_equivalence, paged_prefill_ragged, batch_single_equivalence`.

`weight_fingerprint` re-confirms the loader contract on the real file: `data_offset=5951584`,
`tensor_info_end=5951573`, `sum_nbytes=4063727616`, `n_tensors=311`, wrong base `5933280` rejected,
`lm_head` aliases `token_embd` (tied, byte-identical).

---

## 3. Mechanisms shipped (one per A/B)

| # | mechanism | files | default |
|---|---|---|---|
| P0.3.1 | ACL-owner thread pinned with `pthread_setaffinity_np` immediately after the ACL context bind; env `METAINFER_OWNER_CPUSET` (`"38-39"`, `"38,39"`, empty ⇒ last two online CPUs from `/sys/devices/system/cpu/online`); failure is warn-only and never fails the server | `src/inference_service.cpp:555 ApplyOwnerAffinity`, `:576 WorkerLoop`, `include/metainfer/inference_service.hpp:107` | **on** (`owner_cpuset=38,39`, `affinity_route=owner_pinned`, `affinity_source=default_last_two`) |
| P0.3.2a | every HTTP worker pinned to the **complement** cpuset before it can serve, so a protocol thread can never preempt the one thread issuing device work; best-effort, touches no ACL | `src/main.cpp:510-550` (`ThreadStartHook`), `src/inference_service.cpp:127 apply_cpuset_to_current_thread` | **on** (`http_cpuset=0-37`, disjoint from `38,39`) |
| P0.3.2b | HTTP pool size | `src/main.cpp:706-727`, `include/metainfer/engine.hpp:77` | **128** (derived `max(128, 2 × max_concurrency)`); `--http-threads <n>` overrides |
| P0.3.2c | `TCP_NODELAY` on the accepted socket (a chat completion is a small request + one response; Nagle adds a round trip per request under `Connection: close`) | `src/http_server.cpp:139-149` | **on** |
| — | C4 prepared-executor cache | §2 | **off** (opt-in) |

Metadata published for the evidence contract (`src/openai_api.cpp:445`): `owner_cpuset`,
`http_cpuset`, `affinity_route ∈ {owner_pinned, unpinned}`, `affinity_source ∈ {env,
default_last_two}`, plus `op_cache_route`, `op_cache_disabled_reason` and the C4 counters.

Nothing else changed: the loop structure, the `wake_cv_.wait_for(5|20 ms)` idle wait, the single
`RunTick()`, ONE ACL-owner thread / ONE stream / ONE sync per sub-batch, whole-batch-atomic
`AdvanceBatch`, no allocation in the steady-state tick, `serve.sh` and `build.sh` untouched.

---

## 4. Measurement

Discipline: one server per arm, ephemeral port probed with `bind(('127.0.0.1',0))`, `serve.sh`/the
binary started in the same shell, readiness polled on `/v1/models`, `/v1/models` snapshotted before
and after, `kill -TERM <exact pid>` + `wait` (SIGKILL never needed), no profiler, no `pkill`.
Co-tenant load on this box was **not** idle during the runs (`/proc/loadavg` 3.7 → 7.6 over the
session), which is why the decisive comparison is the ABAB replication in §4.2.

### 4.1 Three-arm single shot (`/tmp/opencode/ab12*.json`)

| arm | owner cpuset | HTTP threads | E-like median (3 runs) | mimic c=16 | fixed 128/128 | errors |
|---|---|---|---|---|---|---|
| `v10host` (iteration-10 host config) | `0-39` ⇒ effectively unpinned | 128 (unpinned) | **770.11** `[770.1, 763.4, 772.8]` | 771.70 | 1012.78 | 0 |
| `affinity` (+ owner pinning) | `38,39` | 128 (pinned `0-37`) | **770.77** `[770.8, 773.7, 536.9]` | 772.58 | 1012.74 | 0 |
| `pool32` (+ pool shrink, the iteration-11 plan default) | `38,39` | 32 (pinned `0-37`) | **741.24** `[741.2, 737.2, 741.3]` | 745.86 | 1010.58 | 0 |

Reading: owner pinning is throughput-neutral (770.11 → 770.77, and the 536.9 outlier is a co-tenant
spike, not a mechanism effect); the pool shrink looked like a −3.8 % regression in this single shot.

### 4.2 ABAB replication of the pool-size mechanism (`/tmp/opencode/ab12b*.json`)

Owner pinned to `38,39` in every arm; arms alternated twice so the rising loadavg cancels.

| order | arm | E-like median (3 runs) | mimic c=16 | loadavg start → end |
|---|---|---|---|---|
| 1 | `pool32` | **762.92** `[762.9, 746.3, 763.0]` | 743.97 | 3.73 → 4.19 |
| 2 | `pool128` | **745.88** `[769.7, 685.7, 745.9]` | 748.57 | 4.10 → 5.47 |
| 3 | `pool32` | **746.04** `[747.3, 746.0, 745.4]` | 748.59 | 5.28 → 6.10 |
| 4 | `pool128` | **754.92** `[772.9, 752.0, 754.9]` | 774.63 | 7.05 → 7.12 |

Aggregates over every arm measured today (3 × `pool32`, 4 × `pool128`):

| metric | pool 32 | pool 128 | verdict |
|---|---|---|---|
| E-like median, mean of arms | 750.1 | 760.4 | 128 ≥ 32 |
| mimic c=16, mean of arms | 746.1 | 766.9 | 128 ≥ 32 |
| head-to-head mimic comparisons | — | **3 of 3 favour 128** | 128 |

Conclusion: the §4.1 −3.8 % was mostly box drift, but the shrink never wins, and the mimic ladder
(the closest in-tree proxy to the official client shape) consistently prefers the wider pool. With
`Connection: close` a worker owns its socket for the whole generation, so slack above the frozen
concurrency is what absorbs the staggered arrival/completion pattern of the mixed-length E-like
workload. **Shipped default therefore stays 128**, with the isolation (P0.3.2a) kept — isolation is
the part of P0.3.2 that actually protects the owner thread, and it is free.

### 4.3 Shipped configuration confirmation (default env, via `serve.sh`)

One lifetime, `/tmp/opencode/conf_*`:

| metric | value | floor / target |
|---|---|---|
| chat completion, `temperature 0` | HTTP 200 in 0.132 s, `choices[0].message.content = "The three primary colours are red, blue, and yellow."`, `finish_reason=stop`, `usage 34/12/46` | real model output, deterministic |
| E-like 45-mixed, c=16, median of 3 | **742.27** `[741.4, 744.1, 742.3]`, `error_rate 0.0`, `gate_passed true` | ≥ 660 objective, 600 floor |
| oracle-mimic ladder | c=1 **101.60**, c=4 **359.5**, c=16 **681.25**, `error_rate 0.0`, `gate_passed true` | local derate 0.915 vs the same-lifetime E-like median |
| fixed 128/128, c=16, 3 warmups + 3 runs | **1012.77**, `error_rate 0.0`, `gate_passed true` | ≥ 1012 (no regression) ✔ |
| `max_observed_batch_size` (live Runner counter) | **16** | ≥ 2 required by the oracle |
| loadavg during the run | 5.92 → 7.60 | (co-tenant; the mimic level shows it) |

`/v1/models` evidence on the shipped binary (`data[0]`): `id=qwen3-1.7b`, `object=model`,
`owned_by=metainfer`, `metainfer.capabilities=[paged_kv_cache, continuous_batching]`,
`max_concurrency=16`, `kv_block_size=16`, `max_context_length=4096`,
`kv_capacity_policy=full_context_per_request`, `kv_total_blocks=4096`, `kv_free_blocks=4096`
(fully recovered after the run), `http_worker_threads=128`, `owner_cpuset=38,39`,
`http_cpuset=0-37`, `affinity_route=owner_pinned`, `affinity_source=default_last_two`,
`op_cache_route=eager`, `device_allocation_count=427` (no steady-state growth),
`device_weight_bytes=3441397760`, `derived_weight_bytes=14336`, `tensor_count=311`.

### 4.4 Local gates re-run on the shipped binary

`./test.sh --only G2,G7,G11,G12,G15` → `{"passed": true, … "clean_stops=4/4"}`:

* **G2** — all 17 harness-owned numeric IDs `status=pass`, `missing=[]`, `skipped=[]`.
* **G7** — the V2 metadata table field-by-field, no forbidden TP/speculative fields, `/v1/models`
  does not generate, chat + alias + determinism + input-dependence + system message, real SSE with
  `[DONE]`, the 400/405/404 error matrix, `/v1/completions`, JSON escaping.
* **G11** — 24 concurrent requests at `max_concurrency=16`: all 200, `active ≤ 16` at every sample,
  queued observed > 0, admitted reaches 24, an impossible request is rejected 400 without waiting,
  a saturating burst yields 503 + `Retry-After`, the queue drains to zero with `kv_free_blocks 4096`.
* **G12** — 16 distinct greedy prompts × 128 tokens: concurrent batch-16 ids/text byte-identical to
  the sequential batch-1 baselines across two replays, `completion_tokens==128`,
  `finish_reason==length`, `max_observed_batch_size=16`.
* **G15** — c=16 128/128 load then SIGTERM: exit 0, no glibc/abort marker.
* **G13/G16/G17** (mixed + mid-stream disconnect/cancel, block-boundary determinism, long-context +
  soak) — see §6 for the result on this tree.

---

## 5. Why P0.3 cannot clear 700 — the measured gap

The C3 counters (implemented in iteration 11, measurement-only, 0 % perf) attribute the tick
completely, and they say the tick is **host-dispatch-bound**, not thread-placement-bound:

| counter (shipped-config run) | value | share of the tick |
|---|---|---|
| `avg_forward_ms` | **11.117** | 100 % |
| `avg_dispatch_ms` (host time issuing aclnn launches) | **6.304** | **56.7 %** |
| `avg_sync_wait_ms` (the single trailing `aclrtSynchronizeStream`) | **4.811** | 43.3 % |
| `avg_aclnn_launches_per_tick` | 763.28 | ⇒ **8.26 µs of host dispatch per launch** |
| `avg_top_level_ops_per_tick` | 609.22 | |
| scheduler-side host work: `avg_build_next_ms` 0.002 + `avg_assemble_validate_ms` 0.054 + `avg_upload_ms` 0.134 + `avg_apply_ms` 0.027 + `avg_publish_ms` 0.024 | **0.241** | **2.2 %** |
| `queue_wait_ms_p50` / `_p99` | 0.008 / 207.97 | admission queueing at c=16, not the tick |
| `empty_ticks`, `failed_ticks`, `device_allocation_count` delta | 0 / 0 / 0 | steady state allocates nothing |

Consequences:

1. **There is no thread-placement slack left to reclaim.** Everything the HTTP/scheduler side does
   outside `Forward` is 0.24 ms of an 11.12 ms tick. Even a mathematically perfect, zero-jitter owner
   thread and a zero-cost protocol pool cannot move the tick by more than ~2 %. That is exactly what
   the A/B arms measured: pinning and isolation are neutral (770.11 → 770.77 → 754.9/762.9 inside a
   drifting loadavg), and the only lever with a consistent sign (pool width) is worth ≲ 3 % and was
   already at its better value in iteration 10.
2. **The gap lives in the 8.26 µs × 763 launches of host dispatch**, i.e. in P0.1 (cheaper launch:
   the prepared-executor cache — numerically wrong in iteration 11 and explicitly out of scope here)
   or in fewer launches per tick (fusions C5/C6/C7 — explicitly forbidden: *"do not add new fusions"*).
3. **Official-E arithmetic.** The iteration-10 official run measured 622.73 tok/s against an in-tree
   744.89 median, derate **0.836**. Today's in-tree median is 742.3 – 770.8 (unchanged), so the
   predicted official number is **0.836 × 742…771 ≈ 620…645 tok/s**, with the same-lifetime mimic
   derate 0.915 as the optimistic bound (⇒ ≈ 679…705). **≥ 700 is not reachable with the sanctioned
   mechanisms**; the fixed 128/128 floor (1012.77) and `error_rate 0.0` are held.

Per the directive, work stopped here rather than stacking unrelated changes. The measured gap is
reported above: **host dispatch is 56.7 % of the tick at 8.26 µs per aclnn launch; thread placement
contributes ≤ 2 %.**

What *would* close it (recorded for the next owner, not attempted here, each needs its own iteration
and its own A/B): fix the C4 key so `>4-D` operands and `>6`-operand sites are un-cacheable and add a
regression that replays a cached op after its operand shapes change (the `[6,1]`-vs-`[6]` and
`[2,2,1,8]` cases), then re-measure — P0.1 is the only lever that attacks the 6.30 ms; or the
launch-count fusions C5/C6/C7 (−1486 launches per prefill tick, −56 and −28 per tick).

---

## 6. Frozen invariants respected

* 12 suites / 17 numeric IDs / tolerances untouched (`paged attention atol/rtol 2e-3`, chunk
  equivalence `1e-2`, logits `5e-3`); no ID added, renamed, removed or skipped.
* v2 paged-KV contract intact: block 16, 4096 blocks, `full_context_per_request`,
  114688 B/token/rank, 7516192768 B pool, `device_weight_bytes 3441397760`,
  `sum_tensor_bytes 4063727616`, `derived_weight_bytes 14336`.
* `max_concurrency 16`, `max_context_length 4096`, one ACL-owner thread, one stream, one sync per
  sub-batch, no `detach()`, no allocation in the steady-state tick.
* No TP/HCCL, no speculative decoding, no `msprof`/profiler, no clock change; `build.sh` and
  `serve.sh` byte-identical to the inherited versions; no `cmake`/`ccec` invoked directly.
* Forbidden mechanisms from iterations 9–11 were not re-probed and not adopted.

G13/G16/G17 on this tree: **all ok, `clean_stops=3/3`** (§7).

## 7. Appended gate result (G13, G16, G17)

`./test.sh --only G13,G16,G17` on the shipped binary → `{"passed": true, …, "notes": "gates run: G13
G16 G17; clean_stops=3/3"}`:

* **G13** — 16 mixed concurrent requests (2 × ~3.8K-token, 6 medium, 8 short) plus 2 mid-stream
  disconnects and a cancel: all 200 with `finish_reason ∈ {stop, length}`, each output equals its own
  sequential baseline, no marker leakage, blocks/high-water restored (`hw=806`, `cancels=2`,
  `maxB=16`), no invariant violation logged, B=1 still correct afterwards.
* **G16** — 16 mixed prompt lengths crossing block boundaries; concurrent outputs equal B=1; clean stop.
* **G17** — long context + mid-stream disconnect recovery + 24-request soak; clean stop.

Total local evidence for this tree: **G2 (17/17 numeric), G7, G11, G12, G15, G13, G16, G17 — 8/8 ok,
7/7 clean stops**, plus 7 A/B server lifetimes that all exited 0 on SIGTERM and reported
`error_rate 0.0`. No process or port was left behind (`ps` shows zero `metainfer_cpp_server`).
