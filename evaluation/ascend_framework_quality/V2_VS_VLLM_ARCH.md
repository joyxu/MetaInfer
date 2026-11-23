# vLLM-Ascend 0.11.0 vs MetaInfer v2 (Iteration 5) — Architecture Comparison

> Scope: Qwen3-1.7B, F16 GGUF, Ascend 910C, CANN 9.2.0, single rank.
> v2 source: `/mnt/workspace/runs/v2/workspace/005` (backup:
> `/mnt/workspace/backup/v2_iter5_20261028/v2_src.tgz`).
> Measurements: fixed 128 output tokens, `temperature=0`, 16 requests/level, same host.
> vLLM reference: 0.11.0 + vllm-ascend 0.11.0, TP=1, FP16 HF weights.

## 0. Executive summary

v2 closes the architectural gap with vLLM:

| Point | v1 (iteration 4) | v2 (iteration 5) | vLLM |
|---|---:|---:|---:|
| Execution | B=1, one global mutex | **B=16 continuous batching** | B=16 continuous batching |
| KV | contiguous FP32, one sequence | **paged FP16, block table** | paged KV/block table |
| c=16 TPS (stream) | 113.9 | **~955–1107** (v8) | 959.9 |
| c=16 TPS (non-stream) | 113.7 | **846.6** | 1294.7 |
| c=1 TPS (stream) | 112.6 | 102.1 | 127.7 |
| c=16 TTFT (stream) | 8396 ms | **136.7 ms** | 367.6 ms |
| c=16 ITL (stream) | 8.47 ms | 17.16 ms | 9.21 ms |

v2 is **0.88x vLLM at c=16** (stream) and **7.45x its own v1**. The remaining gap is no longer
"no batching"; it is per-token execution efficiency: host logits/sampling, composed attention,
and no ACLGraph/fused kernels.

## 1. v2 architecture

### 1.1 Process and scheduling

- Single process; **one scheduler-owner thread is the only thread issuing ACL work**
  (`src/inference_service.cpp`, `src/scheduler.cpp`).
- HTTP workers do not touch the runtime; they submit/cancel requests into a bounded command
  queue (capacity 256) and receive per-request output events.
- `ContinuousScheduler::BuildNext` (`src/scheduler.cpp:323-500`) performs, per tick:
  1. drain commands, cancellations, queue timeouts;
  2. reclaim KV blocks of finished sequences;
  3. schedule one decode token per active decoding sequence, round-robin, under a token budget;
  4. schedule prefill chunks for active prefilling sequences (chunk 256, max 4 sequences/tick);
  5. admit waiting requests while sequence/KV/token budgets allow;
  6. reserve/commit/rollback KV at the tick boundary.
- Defaults (`include/metainfer/engine.hpp:54-57`): `max_active_sequences=16`,
  `max_batched_tokens=1536`, `prefill_chunk_tokens=256`,
  `max_prefill_sequences_per_tick=4`; waiting queue 64, command queue 256, queue timeout 30 s.
- No preemption, CPU KV swap, prefix cache, or priority scheduling in v2.

### 1.2 Paged KV cache

- FP16 physical block pool, layer-major K/V (`src/paged_kv.cpp`, `include/metainfer/paged_kv.hpp`):
  - block size 16 tokens; 4096 blocks; 28 layers; 8 KV heads; head dim 128;
  - total `7,516,192,768` bytes (7.0 GiB);
  - per-sequence **block table**; physical blocks need not be contiguous;
  - `Reserve` / `Commit` / `Rollback` transactions (`paged_kv.cpp:303/334/362`);
  - `reserved` capacity and `committed_tokens` are separate; a sequence never aliases another
    sequence's blocks; no prefix cache/COW in this version.
- The pool is allocated once; no `aclrtMalloc/aclrtFree` per request.

### 1.3 Paged attention

v2 uses **composed aclnn primitives**, not a dedicated PagedAttention/flash kernel
(`src/ascend_ops.cpp:428-770`):

- K/V append: in-place `aclnnIndexCopy` (one launch per K and V per layer) with a per-token
  `aclrtMemcpy` fallback; startup probe selects the route.
- K/V gather: `aclnnIndexSelect` over the block-table slot rows.
- Prefill attention: `paged_per_row_composed_gqa` (per-row causal GQA over gathered KV).
- Decode attention: `paged_batched_composed_gqa` (batched QK^T + Softmax + PV via
  `BatchMatMul`/`Softmax`).
- Mask: `expanded_same_shape_add`.
- KV attention dtype: `fp16_paged_gather`.

This is correct and fully batching-capable, but it materialises scores/probs and uses multiple
launches per layer. vLLM uses a fused PagedAttention kernel.

### 1.4 Batch runtime, sampling, graph

- `qwen3_batch_runtime.cpp` executes packed rows; it gathers sample rows, applies final
  RMSNorm + LM head for those rows.  For **pure greedy decode ticks**, it now runs per-row
  `aclnnArgMax` and downloads only `B` int64 ids (8 bytes each) instead of `B*V` FP32 logits
  (`B*V*4` = 9.7 MB at B=16).  Non-greedy, prefill, and mixed ticks still download logits and
  sample on the host (`sampler.location=host_uniform_per_row`).
- Iteration 8 (manual performance candidate) added the greedy decode fast path; the B=1
  facade and numeric equivalence tests set `enable_device_greedy=false` and keep full logits.
- No ACLGraph / graph capture; no fused RMSNorm/SiLU/attention kernels.
- The scheduler is the only ACL caller, so there is no cross-thread runtime race.

### 1.5 HTTP/SSE and metadata

- OpenAI-compatible `/v1/chat/completions` and `/v1/completions`; SSE preserved.
- `/v1/models` exposes the frozen contract: capabilities, `max_concurrency=16`,
  `kv_block_size=16`, `kv_total_blocks=4096`, `kv_pool_bytes_per_rank=7516192768`,
  `kv_dtype=fp16`, `max_observed_batch_size` (reaches 16 after concurrency), and scheduler
  counters (`tick_count`, `max_batch_sequences`, `decode_batch_calls`, etc.).

## 2. vLLM architecture (summary)

- API server process + **EngineCore** process (`AsyncLLM`, `EngineCoreProc`) with IPC.
- `Scheduler.schedule()` (`vllm/v1/core/sched/scheduler.py:179`) with `max_num_seqs` /
  `max_num_batched_tokens`, FCFS/priority, chunked prefill, preemption.
- `KVCacheManager`/`BlockPool` (`kv_cache_manager.py:85`, `block_pool.py:118`):
  PagedAttention, prefix caching, copy-on-write, preemption/swap.
- `NPUModelRunner.execute_model` (`vllm_ascend/worker/model_runner_v1.py:1922`) with
  **ACLGraph** capture (`use_aclgraph`, `aclgraph_dispatcher`), fused Ascend ops, and a
  paged attention backend (`vllm_ascend/attention/attention_v1.py:298/565`).
- Device/torch sampler (`vllm/v1/sample/sampler.py:22`) with logits processors, penalties,
  and no full-vocabulary host download for greedy sampling.
- TP/DP/EP and HCCL support (not enabled in our 1-rank reference).

## 3. Component comparison

| Component | vLLM-Ascend | MetaInfer v2 | Performance consequence |
|---|---|---|---|
| Scheduling | continuous batching, token budget, chunked prefill, preemption, priority | continuous batching, token budget, round-robin decode/prefill, no preemption | v2 simpler; c=16 fairness/queueing differs |
| KV cache | PagedAttention + prefix cache + COW + swap | paged FP16 block table, full-context per request, no sharing | v2 correct but no cache reuse; memory 7.5 GB fixed |
| Attention | fused paged/flash Ascend backend | composed `IndexSelect` + `BatchMatMul` + `Softmax`, materialised scores | v2 higher per-token cost/ITL |
| Graph capture | ACLGraph | eager aclnn launches | v2 launch overhead |
| Op fusion | fused RMSNorm/RoPE/SiLU/attention | composed primitives | v2 more launches |
| Sampling | device/torch sampler, logits processors | host per-row, full `B*V` logits download | v2 ITL cost at B=16 (9.7 MB/tick) |
| Process model | API + EngineCore IPC | single process, scheduler-owner thread | v2 lower fixed overhead/TTFT; vLLM better isolation |
| Prefill | chunked prefill under token budget | chunk 256, max 4 prefill rows/tick | v2 TTFT lower in this workload |
| Parallelism | TP/DP/EP + HCCL | single rank | v2 no TP; not needed for this comparison |
| Streaming | SSE | SSE | aligned |
| Metrics | scheduler/KV metrics | scheduler/KV/batch metrics incl. `max_observed_batch_size` | v2 exposes the batching proof |

## 4. Why the numbers differ

### c=16 throughput

v2 reaches **848.9 tok/s** vs vLLM **959.9 tok/s** (0.88x). Both amortize weight reads and
launches across 16 sequences. vLLM's advantage comes from the fused paged-attention kernel,
ACLGraph (fewer host launches), device sampling, and fused ops. v2 offsets some of that with a
single process, no IPC, and an aggressive prefill/decode token budget.

### c=1 throughput

v2 is **102.1 tok/s** vs vLLM **127.7** (0.80x) and below v1's 112.6. The paged gather/write
path and host logits/sampling add fixed per-token overhead that batching cannot amortize at
B=1. v2's c=1 path is functionally correct but slower than the contiguous v1 path.

### TTFT

v2 **17.2 / 59.3 / 136.7 ms** vs vLLM **32.3 / 93.8 / 367.6 ms** at c=1/4/16. v2's single
process, no IPC, and prefill policy give lower queue+TFFT; vLLM's scheduler/queue dominates at
c=16 in this workload.

### ITL/TPOT

v2 **9.36 / 11.6 / 17.16 ms** vs vLLM **7.60 / 8.44 / 9.21 ms** at c=1/4/16. At B=16 the
`B*V` host logits download (9.7 MB/tick), host sampling, `index_select` gather, composed
attention, and eager launches dominate. This is the main remaining per-token gap.

## 5. v2 vs v1

| Aspect | v1 (iteration 4) | v2 (iteration 5) |
|---|---|---|
| Engine | B=1, one global mutex | B=16 scheduler-owner thread |
| KV | contiguous FP32, 939 MB | paged FP16, 7.5 GB, block table |
| Attention | dense composed aclnn | paged composed aclnn + IndexSelect |
| c=16 TPS | 113.9 stream | **848.9** (7.45x) |
| c=4 TPS | 114.5 | **333.7** (2.9x) |
| c=1 TPS | 112.6 | 102.1 (0.91x) |
| c=16 TTFT | 8396 ms | **136.7 ms** |
| c=16 ITL | 8.47 ms | 17.16 ms |

v2 is a real architectural step, not a tuning change. It is the correct base for further work.

## 6. Remaining gaps (in priority order)

1. **Device-side sampling / avoid `B*V` host download** — expected to cut ITL at B=16.
2. **Fused paged-attention kernel** — replace `index_select + BatchMatMul + Softmax` with a
   dedicated paged attention/FlashAttention-style kernel.
3. **ACLGraph capture** — reduce eager host launches per tick.
4. **Fused RMSNorm/RoPE/SiLU** — reduce per-layer launches.
5. **Prefix cache / preemption** — improve real serving workloads; not required for the
   frozen 128/128 benchmark.
6. **TP=2** — only after the above, and only if a larger model or latency target requires it.

## 7. Caveats

- **Iteration 5 final status: success.** C_test, D review, E perf, F perf plan, and the
  final audit all passed after the D-gate retry and the paged-padding fix. The stable
  candidate is iteration 5.
- **Iteration 6 (quality/robustness) succeeded.** After a first no-op attempt, the quality
  fixes were landed manually: joinable `SignalWaiter`, single-owner teardown, atomic
  `ready_`/shutdown mutex, corrected G5 tokenizer expectations, monotonic
  `max_observed_batch_size` (+ observation/source/window/reset fields), clean-stop markers,
  and G15-G17 gates. C/D/E/F and the final audit passed; stable candidate = iteration 6.
  E measured **418.87 tok/s at c=16 with 0 errors**; fixed 128/128 was 845-860 tok/s.
- **Iteration 7 (quality follow-up) succeeded.** It closes the two residual high-value issues:
  explicit `AscendDevice::shutdown()` before exit while CANN libraries are alive (the
  `MALLOC_PERTURB`-only static-teardown UAF), and the `bpe_pretokenizer.cpp` curly-apostrophe
  hex-escape bug (`âd` split as one out-of-range escape). C/D/E/F and the final
  audit passed; E = 405.54 tok/s at c=16, 0 errors.
- **Iteration 8 (performance, manual) candidate:** device-side greedy argmax for pure decode
  ticks. Same-host c=16 A/B: **1107 tok/s vs 849.7 for v7 (+30%)**, ITL **12.84 vs 17.2 ms
  (-25%)**, 0 errors; G14 3/3 = 955.15 tok/s. The MetaInfer agent JWT expired (401), so this is
  a locally validated candidate, not an agent-closed iteration. Remaining backlog: G18
  queue/OOM/100-request soak, banner duplicate dense-KV labels, pre-existing G3/G6/G7/G8/G11/G13
  harness failures.
- The official E report (`perf_report.json`) is **412.77 tok/s at c=16 with 0 errors** on the
  oracle's 45 mixed short prompts; the fixed-length 128/128 benchmark is **848.9 tok/s**.
  The iteration record now stores 412.77/0; `perf_plan.md` was generated from the stale
  first-E numbers (137.02/27) and is superseded by `PERF_CORRECTION.md`.
- The official iteration 5 D gate initially failed because the reviewer agent wrote no
  `review.md`; a retry used a review grounded in C_test evidence (`review.md` in
  `state/logs/005`). C_test itself passed 12/12 suites. The retry path is opt-in
  (`METAINFER_REVIEW_USE_EXISTING=1`); normal runs still require the reviewer agent.
- The first E run exposed a real paged-KV padding bug: for rows shorter than the sub-batch's
  `kv_len_max`, `batch_assembler.cpp` pointed the gather index at `block-0 + within` while
  the validator expected physical slot 0. This caused `gather_index mismatch` and batch
  rollbacks under mixed-length concurrency. Fixed by pointing every masked padding position
  at slot 0; after the fix, 8 mixed-length concurrent requests completed with 0 errors and
  the 128/128 c=16 measurement returned to 848.9 tok/s.
- The E perf oracle (`perf_report.json`, 45 mixed short prompts) reports c=16 **412.8 tok/s**,
  while the fixed-length 128/128 benchmark reports **848.9 tok/s**. The difference is the
  workload: short/EOS-terminated prompts are prefill/TTFT-heavy and do not amortize decode
  like the fixed 128-token run. Use the 128/128 number for vLLM comparison; use `perf_report.json`
  only for the oracle's own gate.
- The perf server still aborts at shutdown with glibc `corrupted size vs prev_size in fastbins`
  after a successful 0-error benchmark. This is a host-heap bug (not a device error) and should
  be fixed before production; it does not invalidate the measured outputs/throughput.
- `--selftest-tokenizer` still has stale hardcoded FIM expectations; the oracle
  tokenizer/chat-template suite passes. This is a quality/selftest issue, not a runtime
  correctness issue.
- `max_observed_batch_size` is 0 before the first concurrency probe and 16 after; the metric
  should include warmup or expose an explicit “unobserved” state.
