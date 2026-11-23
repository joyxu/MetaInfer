# MetaInfer on Ascend 910C — Full Experiment Report

## Qwen3-1.7B C++ inference framework, iterations 1–14, and v13 vs vLLM architecture

Status: final report for the current run. Prepared 2026-11-03 09:00.
Audience: computer-science graduates who know LLMs and GPUs in general, but have not
deployed a model to accelerator hardware before.

Primary artifacts:

- current best: `/mnt/workspace/runs/v2/workspace/013`
- official run state and logs: `/mnt/workspace/runs/v2/state/logs/013`
- fair v13/vLLM benchmark data: `/mnt/workspace/runs/v2/fair/`
- v10 backup: `/mnt/workspace/runs/v2/backup/v2_iter10_success_20261101`
- v12 backup: `/mnt/workspace/runs/v2/backup/v2_iter12_success_20261101`
- v13 backup: `/mnt/workspace/runs/v2/backup/v2_iter13_success_20261103`
- earlier 4-iteration report: `MetaInfer/evaluation/ascend_framework_quality/PRELIM_EXPERIMENT_REPORT.md`
- 910C knowledge added to MetaInfer: `MetaInfer/metainfer/tasks/gen_cpp_infer_framework/notebooks/platform/ascend_910c_hardware.md`

---

## 1. Executive summary

MetaInfer generated a C++17 inference server for Qwen3-1.7B on one Ascend 910C chip using
CANN 9.2 / aclnn, an OpenAI-compatible HTTP API, paged KV cache, and continuous batching.
The work ran as a sequence of ABCDEF iterations: plan, implement, test, review, performance
test, and performance planning.

The important result is not that one iteration produced a fast server in isolation. It is
that the system moved through four distinct bottlenecks:

1. **Correctness and lifecycle** (iterations 1–4): build, load the GGUF, run the model,
   expose HTTP, and fix ACL thread-context and shutdown defects.
2. **Concurrency architecture** (iteration 5): paged KV cache plus continuous batching.
3. **Robustness and quality** (iterations 6–7): teardown, device reset, tokenizer edge cases,
   and evidence gates.
4. **Launch-count and layout optimization** (iterations 8–10): device greedy, contiguous
   fusion, GQA group collapse, fused gate/up + SwiGlu, fused RoPE, fp16 softmax/PV, and
   merged K|V work.
5. **Host/measurement analysis** (iterations 11–12): the remaining gap between the official
   E harness and the in-tree benchmark is client/host-side; thread affinity and HTTP-worker
   isolation did not move it.

Current best v13, measured with the same client as vLLM and no profiler:

| Workload, c=16 | v13 | vLLM-Ascend | v13 / vLLM |
|---|---:|---:|---:|
| fixed 128/128, streaming | **1053.5** | 937.5–952.4 | **1.11×** |
| fixed 128/128, non-stream | **1051.6** | 966.7 | **1.09×** |
| E-like 45-mixed, streaming | **769.5** | 423.1 (range 226–511) | **1.82×** |
| E-like 45-mixed, non-stream | **770.7** | 525.9 | **1.47×** |

The official MetaInfer E number for v13 is **668.87 tok/s**, not 769.5. The difference is the
official client and lifecycle, not device math; this report explains it in detail.

The current v13 architecture is **not** a set of faster low-level kernels than vLLM. v13
mostly calls CANN library ops, plus the iteration-13 merged K|V and host-expanded mask
changes. Its advantage comes from a specialized scheduler, fine KV blocks, a decode-tail fast
path, and contiguous operator fusion that removes host launches and intermediate HBM traffic.
vLLM remains the more general engine, with ACL Graph and a more mature fused-kernel stack.

---

## 2. Background for new graduates

### 2.1 What happens when an LLM serves one request

A decoder-only LLM such as Qwen3 has two phases:

- **Prefill**: process all prompt tokens at once, compute the first output token, and fill
  the KV cache for every layer.
- **Decode**: generate one token at a time. Each new token attends to the cached K/V of all
  previous tokens. The KV cache grows by one position per layer per token.

For a 28-layer Qwen3-1.7B model with 8 KV heads, head dimension 128, and FP16 KV:

```text
KV bytes per token = 2 (K and V) × 28 layers × 8 heads × 128 × 2 bytes
                   = 114,688 bytes/token
```

That number is fixed by the model and dtype. A 4096-token context for one request needs
about 448 MiB of KV; 16 such requests need about 7 GiB. This is why KV capacity and KV
layout dominate serving design.

Important metrics:

- **TTFT**: time to first token; dominated by queueing and prefill.
- **ITL / TPOT**: inter-token latency / time per output token; dominated by decode.
- **TPS**: output tokens per second; aggregate over a batch.
- **p50/p99 latency**: typical and tail request latency.

A good serving engine must optimize all of them, but different workloads weight them
differently. A uniform 128/128 workload is not the same as a mixed short/long workload.

### 2.2 Host and device

- **Host**: CPU + system DRAM. Runs the OS, HTTP server, JSON, tokenizer, scheduler, and
  C++/Python control code. It builds device calls and issues copies.
- **Device**: the accelerator (Ascend NPU or NVIDIA GPU) and its HBM. Runs the kernels.

The host cannot directly read a device pointer. Data moves through H2D and D2H copies over
PCIe/HCCS. The host submits work asynchronously to a stream and synchronizes when it needs
the result. On this workload, host-side dispatch can be the bottleneck even when the NPU is
not saturated.

### 2.3 Kernel, operator, launch, and graph

These terms are often confused:

- **Kernel**: the device code that performs the math, e.g. a matrix multiply or softmax.
- **Operator**: a library-level function with descriptors and workspace, e.g. an aclnn
  operator. One operator may contain one or more kernels.
- **Launch**: the host action that submits an operator/kernel to a stream.
- **Graph**: a captured sequence of device work that can be replayed with one host launch.

A framework can be slow even with fast kernels if it launches too many operators, copies too
many intermediates, or leaves the device idle between launches.

### 2.4 Batching, continuous batching, and paged KV

**Request-level batching** runs a fixed group of requests together. It wastes work when
requests finish at different times.

**Continuous batching** schedules at iteration/token granularity: when one sequence finishes,
its slot is released and a waiting request can enter the next batch. It is essential for
serving mixed-length traffic.

**Paged KV cache** stores each sequence's KV in fixed-size physical blocks and keeps a
per-sequence block table. This avoids requiring one contiguous allocation per request and
allows memory reuse. The block size is a trade-off:

- small blocks: less internal fragmentation, finer allocation, more block-table entries;
- large blocks: fewer entries and better long/contiguous access, more waste on short requests.

**Chunked prefill** splits a long prompt into chunks so decode work can interleave with
prefill. **Prefix caching** reuses KV for a shared prefix. vLLM supports both; v12 does not
use prefix caching and has only a simple chunked-prefill policy.

### 2.5 Why “fusion” matters

A naive transformer forward is a long sequence of small operations:

```text
matmul -> add -> norm -> matmul -> rope -> KV write -> attention -> ...
```

Each intermediate is written to HBM and read back. Each operation is a host launch. On a
device with fast compute but relatively expensive host dispatch, this can leave the device
waiting.

Fusion combines operations:

- **weight fusion**: pack several weight matrices once at load time;
- **operator fusion**: one library op performs several logical steps;
- **launch/graph fusion**: one host call or graph replay performs many device steps.

The critical layout distinction is **contiguous vs strided**. A fused op can usually consume
a packed `[rows, columns]` tensor; it may reject or copy a strided view such as
`qkv[:, 2048:3072]`. This is discussed in detail in §7.

### 2.6 A worked decode tick

Here is the simplest mental model of one decode step for a 28-layer model:

```text
host: scheduler picks 16 running sequences
host: assemble token IDs, positions, block tables, masks
host: H2D copy of the small control tensors
device: embedding
for each of 28 layers:
    RMSNorm
    Q/K/V projections
    RoPE
    write K/V to paged KV
    attention for the new token
    output projection
    residual + RMSNorm
    gate/up projection + SwiGlu
    down projection
    residual
device: final norm
device: LM head for the 16 sampling rows
device: argmax (if all greedy)
host: D2H copy of 16 token IDs
host: detokenize and stream/return
```

The model math is only part of the story. Each `host:` line is a potential stall; each
`device:` line may be several kernels. A serving engine’s job is to keep the device busy
while handling many requests, and to avoid copying large intermediates between host and
device.

v12 and vLLM make different choices at almost every line:

- v12: one C++ owner thread, manual aclnn calls, fused contiguous ops, paged KV block 16,
  simple scheduler.
- vLLM: Python scheduler, PagedAttention, continuous batching, chunked prefill, ACL Graph,
  general sampler.

Neither is universally better; the workload decides which overhead dominates.

---

## 3. Experimental methodology

### 3.1 Task and iteration loop

The MetaInfer task is `gen-cpp-infer-framework`. The generated server must:

- build with CMake and CANN;
- load a real Qwen3-1.7B F16 GGUF;
- implement tokenizer, chat template, model forward, KV cache, OpenAI HTTP API;
- support paged KV cache and continuous batching;
- pass frozen correctness gates and a performance test.

The ABCDEF loop is:

| Phase | Purpose |
|---|---|
| A_plan | Read the task, prior review/performance plans, and write a file-level plan |
| B_implement | Implement the plan on top of the previous iteration's code |
| C_test | System-owned build + numeric + capability oracle |
| D_review | Independent code/review gate; PASS or NEEDS_FIX |
| E_perf_test | Official performance oracle |
| F_perf_plan | Analyze the measurement and plan the next iteration |

The orchestrator opens a fresh numbered directory per iteration, copying the previous
iteration forward. A failed C can route back to B or replan; a failed B can consume an
iteration. A final audit checks the frozen suites and required capabilities.

### 3.2 Correctness gates

The frozen correctness set has:

- **12 capability suites**: build/lifecycle, real model loading, operator numerics, forward
  numerics, tokenizer/chat template, single-sequence generation, OpenAI HTTP API,
  paged-KV block lifecycle, paged attention, continuous-batching admission, sequence
  isolation, and paged-KV + continuous-batching integration.
- **17 numeric groups**: cast, RMSNorm, per-head RMSNorm, RoPE, KV write, prefill GQA,
  SwiGlu, greedy, F16 linear, paged KV write, paged attention, packed sequence isolation,
  KV capacity contract, weight fingerprint, prefill/decode equivalence, paged prefill
  ragged, batch/single equivalence.

The generated server is also checked for metadata truthfulness, deterministic batch-1 vs
batch-16 outputs, clean SIGTERM shutdown, and no forbidden TP/speculative fields when those
capabilities are disabled.

### 3.3 Performance measurements

There are three different numbers in this report, and they must not be confused:

1. **Official E**: `orchestrator/oracles/perf.py`.
   - exact 45-prompt `perf_prompts.yaml`;
   - c=1, c=4, c=16 ladder in one server lifetime;
   - one warmup, one run per level;
   - non-streaming HTTP;
   - client-side token counting with tiktoken;
   - profiling off in the final patched version.
2. **In-tree G18/G19**: the generated framework's own `perf/bench_e.py`.
   - 45 mixed requests, c=16, median of three, streaming;
   - `--oracle-mimic` reproduces the official client shape;
   - no profiler.
3. **Fair client**: `/tmp/fair_bench.py` used for the vLLM comparison.
   - synthetic 45-request mixed shape (output lengths 24–180, 2480 total output tokens);
   - c=16;
   - 3 warmups + 3 timed runs, median;
   - streaming and non-streaming;
   - server `usage.completion_tokens`;
   - no profiler.

The official E number is the MetaInfer gate. The fair client is the only valid way to compare
v12 and vLLM, because both use the same client and timing protocol.

### 3.4 Environment

| Item | Value |
|---|---|
| NPU | 1 card, 2 chips Ascend910 (A3), SoC `Ascend910_9362`, compute `ascend910_93` |
| Driver | 25.5.5 |
| CANN | 9.2.0 |
| Host | 40 CPUs in the experiment pod, 72 GiB cgroup |
| Model | Qwen3-1.7B, F16 GGUF (HF weights for vLLM) |
| vLLM | 0.11.0 + vllm-ascend 0.11.0 |
| torch / torch_npu | 2.7.1+cpu / 2.7.1.post4 |
| Agent | opencode 1.19.3, cannbot Qwen3.8-Max |

Operational constraints: the pod auto-stops after 30 minutes idle, so a keepalive runs on
chip 1; the cannbot JWT has a 24-hour TTL; `remote_tool.sh exec --no-sync` is required
because the default sync uses `rsync --delete` and can wipe pod-only artifacts.

### 3.5 How to read this report

- §4 is the iteration history.
- §5–§6 describe v12 and vLLM as systems.
- §7 is the detailed architectural comparison.
- §8 explains official E vs fair E.
- §9 lists the 910C knowledge added to MetaInfer.
- §10–§11 give lessons and next steps.

---

## 4. Iteration history, 1–13

### 4.1 Summary table

| Iter | Main goal | Key change | Correctness | Official E (c16) | Fair/fixed note |
|---:|---|---|---|---:|---|
| 1–3 | Build a working single-sequence server | Fresh C++ implementation, GGUF loader, HTTP, tokenizer | Iterations failed C; iteration 3 had 8/9 hard errors | — | — |
| 4 | Fix correctness/lifecycle | ACL context bound on the serving thread; build/model/HTTP/single-sequence pass | PASS, 8/8 hard, 7/7 suites | 78.71 | Single-stream; c=1 only |
| 5 | Architecture: paged KV + continuous batching | Paged KV pool, scheduler, batch assembler, 16 concurrent slots | PASS | 412.77 | Fixed 128/128 848.9 |
| 6 | Quality follow-up | Shutdown UAF, G5, max batch telemetry, G15–G17 | PASS | 418.87 | Fixed ~845–860 |
| 7 | Quality follow-up | Explicit device shutdown, curly-apostrophe BPE | PASS | 405.54 | Fixed ~845–850 |
| 8 | Performance: device greedy decode | Device argmax on all-greedy decode, only IDs returned | PASS C/D, manual E/F | 424.83 profiled | Fair E ~608; fixed fair 824; G14 955; A/B 1107 |
| 9 | Contiguous fusion | AddRmsNorm, GQA group collapse, SwiGlu, RoPE, fp16 softmax/PV | PASS | 525.62 (profile hook) | In-tree 631.25; fixed 858; launches 1156 |
| 10 | Full contiguous-fusion ladder | GQA collapse, SwiGlu, RoPE cache, fp16 softmax/PV, K|V cast, warm-up | PASS | 622.73 | In-tree 744.89; fixed 1012; launches 841 |
| 11 | Official-vs-in-tree gap | Thread affinity/worker isolation plan | B killed (infra) | — | No usable code |
| 12 | Official-vs-in-tree gap | Owner pinning, HTTP isolation, TCP_NODELAY | PASS | 623.58 | Fair E 723.6/726.6; fixed 1012.3 |
| 13 | Merge K|V and prefill mask | A4 merged paged scatter/gather, A5 host-expanded mask, A2 rejected | PASS | **668.87** | Fair E 769.5/770.7; fixed 1053.5; launches 711.7 |
| 14 | Custom Ascend C cast kernels | B1 skeleton, B2/B3 custom cast fusions | PASS | 656.21 | Regressed; v13 retained |

The exact first-four-iteration protocol, timings, review findings, and token usage are in
`PRELIM_EXPERIMENT_REPORT.md`. This report extends that record rather than replacing its
methodology.

### 4.2 Iterations 1–4: correctness first

The first iterations were not performance work. They established the minimum viable
single-sequence server:

- GGUF metadata/tensor validation;
- device weight loading and fingerprint checks;
- tokenizer and chat template;
- Qwen3 forward with composed aclnn calls;
- OpenAI-compatible HTTP;
- clean build and model loading.

The critical failure was **EE1018: no valid ACL context is bound to the current thread**.
ACL contexts are thread-local. The HTTP worker thread that served a request did not have the
context that the main thread had initialized. The fix was to bind the context on the serving
thread. Iteration 4 passed 8/8 hard cases and 7/7 suites, and established the c=1 baseline:
107.4 tok/s with a non-streaming server, versus vLLM at 121.9 tok/s.

Iteration 4 was still single-stream. Its scheduler held an exclusive mutex for the whole
generation, so c=4/c=16 queued requests and aggregate throughput stayed flat. The frozen
performance requirement at c=16 was therefore arithmetically impossible until batching was
added. This was the motivation for iteration 5.

### 4.3 Iteration 5: paged KV + continuous batching

Iteration 5 added the architecture that makes serving possible:

- a physical KV pool of 4096 blocks × 16 tokens;
- per-sequence block tables;
- a scheduler that admits up to 16 sequences;
- a batch assembler that packs decode rows;
- a single transactional path:
  `Reserve -> Commit -> Assemble -> Upload -> Forward -> AdvanceBatch -> Apply -> Release`.

This moved the c=16 official E from 78.7 to 412.77 tok/s, and fixed 128/128 to 848.9. The
important point is that batching improved throughput by roughly 4×, not by making a single
kernel faster. It changed how many rows are in flight.

### 4.4 Iterations 6–7: quality and teardown

These iterations closed correctness/lifecycle defects:

- joinable waiter and single-owner teardown (no detached thread);
- explicit `AscendDevice::shutdown()` before exit while CANN libraries are alive;
- atomic ready/shutdown protocol;
- monotonic `max_observed_batch_size`;
- tokenizer fix for curly apostrophes (BPE hex escape);
- additional numeric coverage for greedy, GQA, and capacity.

Their E numbers (418.87, 405.54) are essentially flat. That is expected: they were quality
iterations, not performance iterations. They reduced crash/flake risk and made the evidence
trustworthy.

### 4.5 Iteration 8: device greedy decode

The previous path materialized full `[R, vocab]` logits on device, copied them to the host,
and ran host argmax. At B=16, that is about 9.7 MB of D2H per decode tick and a scan over
2.43 million floats.

Iteration 8 added a fast path:

- only when every active row is decode and temperature is 0;
- run `aclnnArgMax` on the device;
- copy back only B int64 token IDs;
- keep full logits for prefill, mixed ticks, non-greedy sampling, and numeric tests.

This reduced ITL from about 17.2 to 12.8 ms. The manual A/B measured 1107 tok/s on fixed
128/128, but the formal G14 was 955 and the same-client fair result was 824. The difference
is important: v8’s A/B and G14 used different harnesses/host windows. The later fair
comparison is the reliable one.

Iteration 8 also exposed an official-vs-fair measurement gap that would reappear later:
the official E was profiled and run differently from the in-tree benchmark.

### 4.6 Iteration 9: first contiguous-fusion attempt

Iteration 9 tried several fusion mechanisms and learned which ones work on this SoC:

- `aclnnAddRmsNorm` (contiguous residual + norm): paid;
- GQA group collapse: paid, 9→5 launches/layer;
- `aclnnSwiGlu` over fused gate/up: paid;
- `aclnnRopeWithSinCosCache`: paid;
- fp16 softmax/PV: paid;
- strided-consumer fusion: regressed (E 609→593, fixed 837→824), rejected;
- `AddRmsNormCast`: rejected because it required an all-fp16 residual stream;
- `QkvRmsNormRopeCache`/`PA_NZ`: rejected by cache-layout contract;
- broadcast mask add: rejected by device error;
- route C `bmm_all_q_heads`: regressed fixed.

The result was official E 525.62, but that number was contaminated by the framework’s
internal profile hook even though external msprof had been removed. The in-tree unprofiled
number was 631.25. This is a measurement bug, not a model regression.

### 4.7 Iteration 10: the contiguous-fusion ladder

Iteration 10 turned the successful iteration-9 experiments into the main architecture:

- GQA group collapsed into M dimension: **9 → 5 attention launches/layer**;
- fused `gate|up` + one `aclnnSwiGlu`: **6 → 4** launches/layer;
- RoPE with a 2 MB sin/cos cache: removes the 268 MB rotation matrix and ~42 MB/tick gather;
- fp16 softmax and fp16 PV output: removes casts;
- merged K|V cast;
- derived q gamma;
- shape warm-up over the served grid (70 shapes, no steady-state workspace growth);
- forked child probes for every candidate op (a rejected prepare can poison the process);
- `max_dim_2d` device argmax.

Measured:

- launches/tick: **1156 → 841**;
- in-tree E-like: **631 → 744.89**;
- oracle-mimic: **768.85**;
- fixed 128/128: **1012.05**;
- official E: **622.73** (unprofiled after the profile hook was removed);
- 12/12 suites, 17/17 numeric, 0 errors.

### 4.8 Iterations 11–12: the remaining gap is host/client-side

Iteration 11’s B phase was killed by an infrastructure failure; it produced no usable code.
Iteration 12 targeted the gap between official E (622.73) and in-tree E (744.89):

- pin the ACL-owner thread to CPUs 38–39;
- pin HTTP workers to CPUs 0–37;
- keep 128 HTTP workers (32 was measured worse);
- set `TCP_NODELAY`;
- leave the C4 prepared-executor cache disabled because iteration 11 proved it numerically
  wrong.

Iteration 12 passed all gates but moved official E only from 622.73 to 623.58. The gap is
not thread placement. The official client itself is slower and has a different workload
lifecycle. The fair client gives 723.6/726.6; the official client gives 623.58. This is
explained in §8.

### 4.9 Iteration 13: merged K|V and host-expanded mask

Iteration 13 attacked the remaining launch-count axis:

- **A2 (rejected):** aclnn fp16-output variants for `AddRmsNorm`, `SwiGlu`, and `RmsNorm`
  failed prepare with `161002/EZ1009`; the code path is shipped but self-disabled.
- **A4 (promoted):** merged K|V paged scatter and gather over a layer-interleaved pool.
  `index_copy` 96,320 → 48,160 and `index_select` 99,760 → 51,600; −58.7 launches/tick.
- **A5 (promoted):** prefill mask head-expanded on the host, one same-shape add instead of
  16 per-head adds; bit-identical over 22,528 output elements; −70.9 launches/tick.
- The numeric oracle caught a real ragged-prefill layout bug during A5; the final layout is
  per-row ragged, and `Validate` requires exact cursor consumption.

Result:

- launches/tick **841.32 → 711.71** (−15.4%);
- in-tree E **786.10**;
- fixed 128/128 **1047.9**;
- official E **668.87** (unprofiled, 0 errors);
- fair E **769.5 / 770.7**;
- fair fixed **1053.5 / 1051.6**;
- 12/12 suites, 17/17 numeric, clean stops.

This is the current best. The merged K|V change is architecture-neutral (same paged-KV
contract, one physical layer-interleaved pool); the mask change is a host-side layout change.
Both are described in the 910C knowledge file as measured-good on this pod.

---

### 4.10 Iteration 14: custom Ascend C cast kernels

Iteration 14 attempted the remaining cast-family axis with a custom Ascend C skeleton and
cast-fusion kernels (B1/B2/B3). It passed correctness gates but the official E dropped to
**656.21** from v13's **668.87**. The custom path did not improve the gate; v13 remains the
current best. The negative result is useful: on this CANN release, a hand-written cast kernel
must beat both the aclnn launch cost and the existing fused path, and it did not.

---

## 5. v13 architecture in detail (v12 base)

### 5.1 Layered view

```text
+-------------------------------------------------------------+
| HTTP / OpenAI API                                           |
|  - POSIX sockets, JSON, /v1/models, /v1/chat/completions    |
|  - SSE support; request validation; metadata                |
+-------------------------------------------------------------+
| InferenceService                                            |
|  - bounded MPSC request queue                               |
|  - one scheduler-owner thread                               |
|  - per-request output channels                              |
+-------------------------------------------------------------+
| Scheduler + Paged KV + Batch Assembler                      |
|  - admission, 16 active slots, fairness                     |
|  - Reserve / Commit / Advance / Release                     |
|  - per-sequence block tables                                |
|  - packed decode rows; ragged prefill chunks                |
+-------------------------------------------------------------+
| Qwen3BatchRuntime                                           |
|  - embedding, 28 layers, LM head                            |
|  - one packed forward for prefill and decode                |
|  - contiguous fused ops; one stream sync per sub-batch      |
+-------------------------------------------------------------+
| AscendOps / aclnn / ACL                                     |
|  - BatchMatMul, ArgMax, SwiGlu, RMSNorm, RoPE, IndexCopy    |
|  - one ACL owner thread; child op probes                    |
+-------------------------------------------------------------+
| GGUF loader / device buffers                                |
|  - F16 weights, tied lm_head, fused gate/up weights         |
+-------------------------------------------------------------+
```

### 5.2 One tick

1. HTTP worker parses a request and enqueues it.
2. The scheduler-owner thread builds a `StepPlan`:
   - reclaim terminal sequences;
   - admit waiting requests up to 16;
   - choose decode rows and prefill chunks;
   - reserve KV blocks for the batch.
3. The batch assembler packs tokens, positions, past lengths, block tables, mask/gather
   indices, and sample rows; it uploads them to device.
4. `Qwen3BatchRuntime::Forward` runs the packed forward:
   - embedding and RoPE;
   - 28 decoder layers;
   - attention reads/writes the paged KV;
   - final norm and LM head only for sampling rows.
5. For an all-greedy decode tick, the device computes argmax and returns only token IDs;
   otherwise full logits are used.
6. One stream sync per sub-batch.
7. `AdvanceBatch` commits logical lengths; `Apply` publishes tokens; finished sequences
   release KV blocks.
8. HTTP worker detokenizes and writes JSON/SSE.

### 5.3 Paged KV and scheduling

- 4096 blocks per rank, 16 tokens/block, 8 KV heads, head-dim 128, FP16.
- 7,516,192,768-byte pool; 16 full 4096-token contexts.
- `kv_bytes_per_token_per_rank = 114,688`.
- Reserve/Commit is all-or-nothing; failed batches roll back.
- Up to 16 active sequences; no preemption/swap and no prefix cache.
- This is a deliberately narrow scheduler: enough for the frozen contract, with low
  per-request overhead.

### 5.4 Forward and fusion

The current forward uses these measured-good mechanisms:

| Mechanism | What it fuses | Why it helps |
|---|---|---|
| GQA group collapse | q-head group into the BMM M dimension | 9→5 attention launches/layer, no extra KV gather |
| `aclnnSwiGlu` (CANN) | gate/up matmul output + SiLU + multiply | 6→4 launches/layer, removes intermediate HBM traffic |
| `aclnnAddRmsNorm` | residual add + RMSNorm | removes a pass and a launch |
| `aclnnRopeWithSinCosCache` | q+k RoPE | one launch, removes 268 MB matrix and gather |
| fp16 softmax/PV | softmax output and PV result | removes casts |
| merged K|V cast | K and V conversion | fewer launches |
| device argmax | greedy decode tail | avoids 9.7 MB D2H at B=16 |
| shape warm-up | 70 shape groups | avoids first-request workspace growth |

The design keeps the **composed path** as the numeric reference. Every fused route is
probe-gated and can be disabled; numeric cases compare against CPU oracles at the frozen
tolerances.

### 5.5 What v13 does not do

- No ACL Graph capture/replay (planned, not shipped).
- No prefix caching.
- No preemption/swap.
- No tensor parallelism or speculative decoding (frozen-disabled).
- No fused PagedAttention kernel; attention is still composed from aclnn calls.
- No custom GEMM/softmax kernel; it uses CANN library ops.
- Max concurrency 16.

### 5.6 Memory and synchronization

v12 allocates its major buffers once, at engine initialization:

- F16 model weights and the fused gate/up weights;
- activation buffers for the packed forward;
- paged KV pool;
- the sin/cos RoPE cache;
- paged-attention scratch buffers;
- argmax indices and small host staging buffers.

The steady-state tick should allocate nothing. `device_allocation_count` is published in
`/v1/models`; it returning to 427 after a run is part of the evidence that the server is not
leaking device memory.

Synchronization is deliberately simple: all operations of a sub-batch are issued to one
stream, and the owner thread performs **one stream sync** at the commit boundary. There is no
per-op sync. This is easy to reason about and avoids host-device round trips, but it also
means the host waits for the whole sub-batch before sampling/publishing. vLLM can pipeline
more host work across steps and uses graph replay to reduce launch cost.

---

## 6. vLLM architecture in detail

vLLM is a general LLM serving engine. On Ascend it runs through `vllm-ascend` and the CANN
libraries, but its architecture is still recognizably the vLLM design.

### 6.1 Layers

```text
+-------------------------------------------------------------+
| Python OpenAI frontend / API server                         |
+-------------------------------------------------------------+
| EngineCore / Scheduler                                      |
|  - request states, waiting/running queues                   |
|  - chunked prefill, prefix cache, preemption                |
+-------------------------------------------------------------+
| BlockManager / PagedAttention                               |
|  - logical blocks -> physical KV blocks                     |
|  - copy-on-write/prefix sharing when enabled                |
+-------------------------------------------------------------+
| Worker / ModelRunner                                        |
|  - model forward, attention backend, sampler                |
|  - graph capture/replay for stable shapes                   |
+-------------------------------------------------------------+
| Kernels: PagedAttention, GEMM, RMSNorm, SiLU, sampling      |
+-------------------------------------------------------------+
```

### 6.2 What vLLM optimizes

- **PagedAttention**: attention reads K/V through block tables, like v12’s paged KV, but
  vLLM’s attention kernel is a mature fused implementation.
- **Continuous batching**: iteration-level scheduling with dynamic batch size.
- **Chunked prefill**: long prompts are split; decode can interleave.
- **Prefix caching**: shared prefixes reuse KV blocks.
- **ACL Graph / CUDA Graph**: capture a stable execution sequence once, replay with one host
  launch per step.
- **General sampler**: greedy, top-k, top-p, repetition penalty, logprobs, structured output.
- **Distributed support**: TP/PP/EP and collectives.

### 6.3 A request through vLLM

A single request goes through roughly this path:

1. **HTTP frontend** parses the OpenAI request and validates sampling parameters.
2. **Tokenizer** converts the prompt to token IDs and applies the chat template.
3. **EngineCore** puts the request into the waiting queue. The scheduler decides when it can
   run based on KV capacity, `max_num_seqs`, and the current batch.
4. **Prefix cache lookup** (if enabled) finds reusable KV blocks for a shared prefix.
5. **Prefill**: the model runner processes the prompt, writes K/V into paged KV blocks, and
   produces the first token. With chunked prefill, a long prompt may be split across steps.
6. **Decode**: each step adds one token per running sequence. The scheduler may admit new
   requests and evict finished ones. PagedAttention reads each sequence's block table.
7. **Sampler** runs on device: greedy, top-k, top-p, penalties, or logprobs.
8. **Detokenizer** turns token IDs into text; the frontend streams or returns the response.
9. **Finished sequences** release KV blocks; waiting sequences can take their slots.

The key architectural point is that vLLM treats the model as a **scheduler + block manager +
worker**, with many policies (prefix cache, chunked prefill, preemption, dynamic batch size).
That generality is why it scales to large models and diverse traffic, and also why it carries
more per-request machinery than v12.

### 6.4 Fair configuration in this experiment

The vLLM comparison used:

```text
vllm 0.11.0 + vllm-ascend 0.11.0
torch 2.7.1+cpu / torch_npu 2.7.1.post4
TP=1, dtype=float16, max_model_len=4096
--no-enable-prefix-caching
--generation-config vllm
```

Prefix caching was disabled because v12 has no prefix cache; the comparison is about the
core serving path, not prefix reuse. Both servers used the same fair client, same prompts,
same 3 warmups + 3 runs, no profiler.

---

## 7. Detailed architectural comparison

### 7.1 Side-by-side

| Dimension | v12 | vLLM-Ascend |
|---|---|---|
| Language/runtime | C++17 end-to-end | Python frontend + C++/NPU kernels |
| HTTP | hand-written POSIX | Python/FastAPI-style frontend |
| Scheduler | single owner thread, fixed 16 slots | dynamic scheduler, chunked prefill, preemption |
| KV block | 16 tokens | 128 tokens |
| Prefix cache | no | yes, disabled in fair test |
| Attention | composed paged GQA, group collapsed | fused PagedAttention/flash-style |
| Launch strategy | manual aclnn, reduced to 841/tick | graph replay + fused kernels |
| Sampling | batched device argmax, all-greedy decode | general device sampler |
| RoPE | fused q+k, sin/cos cache | optimized rotary kernels |
| Projections | contiguous gate/up + SwiGlu | fused/optimized linear layers |
| Graph capture | no | ACL Graph |
| Max concurrency | 16 | much higher |
| Weight format | F16 GGUF | HF safetensors |
| Main strength | mixed short/long serving, low overhead | uniform large batch, long context, general serving |

### 7.2 Fixed 128/128: uniform batch

v13: **1053.5 stream / 1051.6 non-stream**.
vLLM: **937.5–952.4 stream / 966.7 non-stream**.

Why v13 is slightly ahead:

- v12’s contiguous fusion removed enough launches and intermediate traffic that vLLM’s ACL
  Graph advantage no longer dominates for this small model.
- v13’s weight packing and fused gate/up reduce per-layer work.
- v13’s C++ service path has low per-request overhead.

Why vLLM is still close/stronger in general:

- vLLM’s graph replay and fused kernels are more mature.
- vLLM supports higher concurrency, long context, prefix reuse, and general sampling.
- The fixed workload is not where v13’s fine-grained block size matters most.

### 7.3 E-like 45-mixed: mixed short/long

v13: **769.5 stream / 770.7 non-stream**.
vLLM: **423.1 stream / 525.9 non-stream**.

Why v13 wins this workload:

1. **16-token KV blocks** reduce internal fragmentation for short requests. A 20-token
   request uses 2 blocks in v13 vs 1 block of 128 tokens in vLLM; vLLM wastes more capacity
   and has coarser allocation.
2. **Simple scheduler with 16 slots** keeps per-request overhead low. E has 45 mixed
   requests and multiple waves; vLLM’s chunked prefill/per-request machinery is not fully
   amortized.
3. **Decode tail optimization**: device greedy avoids full logits D2H when the batch shrinks.
4. **Contiguous fusion** removes launches and memory passes; v13 is still host-bound, but
   less so than v8.
5. **vLLM’s graph advantage is shape-sensitive**: E’s variable completion times and tails
   make graph replay less effective than on a uniform 128/128 batch.
6. **vLLM streaming variance** is high on this workload (226–511 tok/s); its non-stream
   result is more stable but still below v13.

This does **not** prove v13’s kernels are faster. It shows that v13’s end-to-end design is
better matched to this workload.

### 7.4 Device greedy: what is actually different from vLLM?

vLLM’s sampler is already device-side for normal greedy/top-k/top-p sampling; it does not
copy full logits to the CPU just to do argmax. v13’s device greedy is a **narrow fast path**:

- only pure decode ticks;
- only when all rows are greedy (temperature 0);
- `aclnnArgMax`/`MaxDim` on device;
- only token IDs come back;
- prefill/mixed/non-greedy keep full logits.

v8 needed this because its previous path did full logits D2H + host argmax. v12’s remaining
advantage is not “vLLM lacks device argmax”; it is the specialization and the tail behavior.

### 7.5 Continuous batching: both have it

vLLM is the canonical continuous-batching engine. v13 implements a narrower version:

- fixed 16 slots;
- no prefix cache;
- simple admission/refill;
- transactional KV reserve/commit;
- one owner thread.

Both refill slots when a sequence finishes. v13’s advantage is lower per-request overhead
and finer KV blocks, not the presence of continuous batching.

### 7.6 Launch count vs ACL Graph

v13:

- 711.7 aclnn launches/tick;
- no graph capture;
- one stream sync per sub-batch;
- fusion reduces launches but does not eliminate them.

vLLM:

- captures/replays ACL Graph for stable shapes;
- one graph launch can replace many host launches;
- graph capture requires stable shapes/addresses; dynamic shapes need multiple graphs or
  fallback;
- vLLM’s graph advantage is largest on uniform batches and smallest on highly dynamic
  mixed workloads.

This is the core trade-off: **v12 optimizes the op graph by fusion/layout; vLLM optimizes
the launch path by graph capture**. They overlap, but neither is a superset of the other.

### 7.7 Why the official E and fair E differ

Official E uses:

- exact 45 `perf_prompts.yaml` prompts;
- one warmup, one run per c1/c4/c16 level;
- one server lifetime for the whole ladder;
- non-streaming HTTP;
- client-side tiktoken counting.

Fair E uses:

- synthetic 45 prompts with the same output-length shape;
- 3 warmups, 3 timed runs, median;
- c16 only;
- streaming and non-streaming;
- server-reported usage.

The official client is about **16% slower** on the same tree. The gap is host/client-side:
CPU contention from the Python client, different prompt tokens, and the fact that c16 runs
after c1/c4 in one server lifetime. This is why v12’s official E is 623.58 but its fair E is
723.6 and its in-tree E is 744.9.

Do not use the official profiled number for architecture comparisons, and do not use the
fair number as the MetaInfer gate.

### 7.8 How graph capture and fusion interact

Fusion and graph capture both reduce host cost, but they attack different layers:

- **Fusion** reduces the number of logical operations and intermediate tensors. It changes
  what the graph contains.
- **Graph capture** reduces the cost of submitting a fixed sequence of operations. It does
  not necessarily reduce the number of device kernels; it reduces host launches per replay.

A graph of unfused ops is still a graph with many kernels. A fused graph has fewer kernels
and fewer intermediate buffers. The best design usually uses both, but the order matters:

1. Fuse first, because it removes work and memory traffic.
2. Then capture the remaining stable shape, because graph replay is most valuable when the
   op sequence is stable.
3. Keep the eager path as the reference and fallback.

On E-like traffic, shape changes make graph capture less effective; on fixed 128/128, graph
capture is highly effective. That is exactly why vLLM (graph-heavy) wins uniform batches and
v12 (fusion-heavy, simple scheduling) wins the mixed workload in these experiments.

### 7.9 A concrete request timeline

For a 45-request mixed workload at c=16:

**v13**

1. The first 16 requests enter; 16 decode slots are active.
2. Requests with 24-token outputs finish after a few ticks; their KV blocks are released and
   waiting requests enter.
3. The batch size changes several times. Each tick still runs the same packed forward; the
   scheduler refills slots.
4. When all rows are decode/greedy, device argmax returns only IDs.
5. The long-output requests (140, 180 tokens) determine the tail. v13 keeps their rows in the
   batch with little per-request overhead.

**vLLM**

1. The scheduler admits requests subject to `max_num_seqs`/KV capacity; chunked prefill can
   split prompts.
2. PagedAttention reads block tables; prefix caching is off in the fair test.
3. Finished requests release blocks, and waiting requests are admitted.
4. The batch shape changes; ACL Graph may replay for some shapes and fall back for others.
5. The Python client/frontend and general sampler add per-request machinery.

Both systems do continuous batching. The measured difference comes from the interaction of
block size, scheduler overhead, graph behavior, and the tail path—not from one missing
feature.

---

### 7.10 Attribution experiment: which difference contributes most?

A controlled ablation was run after v13 was frozen. It used the fair client, 3 server
lifetimes per v13 arm, and is documented in full at
`/mnt/workspace/runs/v2/ab/AB_V13_VLLM_ATTRIBUTION.md`.

v13 feature ablations (median of 3 lifetimes):

| v13 arm | fixed | Δ fixed | gate | Δ gate |
|---|---:|---:|---:|---:|
| **v13 full** | **1051.1** | — | **769.4** | — |
| no device greedy | 828.6 | **−21.2%** | 638.3 | **−17.0%** |
| no GQA group collapse | 948.9 | **−9.7%** | 704.9 | **−8.4%** |
| no SwiGlu | 1023.3 | −2.6% | 751.1 | −2.4% |
| no AddRmsNorm | 1024.3 | −2.6% | 766.8 | −0.3% |
| no RoPE cache | 1033.0 | −1.7% | 749.2 | −2.6% |
| no host mask expansion | 1049.3 | −0.2% | 745.7 | −3.1% |
| no fp16 attention out | 1037.4 | −1.3% | 756.2 | −1.7% |
| no q-scale folding | 1035.0 | −1.5% | 752.4 | −2.2% |
| no merged K|V cast | 1023.9 | −2.6% | 769.2 | 0.0% |
| no merged K|V write | 1036.4 | −1.4% | 777.2 | +1.0% |
| no merged K|V gather | 1032.6 | −1.8% | 755.8 | −1.8% |
| no greedy + no GQA | 767.6 | −27.0% | 583.7 | −24.1% |

vLLM feature ablations:

| vLLM arm | fixed | Δ fixed | gate | Δ gate |
|---|---:|---:|---:|---:|
| **vLLM graph on** | **946.0** | — | **517.4** | — |
| `--enforce-eager` (graph off) | 482.7 | **−49.0%** | 286.9 | **−44.5%** |
| max_num_seqs=16 | 931.3 | −1.6% | 527.0 | +1.9% |
| no chunked prefill | 919.3 | −2.8% | 532.5 | +2.9% |
| prefix cache on | 947.4 | +0.1% | 511.5 | −1.1% |
| block 16 / 32 | 942.4 / 942.1 | −0.4% | 520.5 / 538.3 | +0.6 / +4.0% |

Matched:

| comparison | fixed | gate |
|---|---:|---:|
| v13 full / vLLM graph-on | **1.11×** | **1.49×** |
| v13 no-greedy / vLLM graph-on | **0.88×** | **1.23×** |
| v13 no-GQA / vLLM graph-on | **1.00×** | **1.36×** |
| v13 no-greedy+no-GQA / vLLM | **0.81×** | **1.13×** |

Second round (v13-core = all v13-specific optimizations disabled):

| arm | fixed | gate |
|---|---:|---:|
| v13 full | 1051.1 | 769.4 |
| v13-core | **692.4** | **521.8** |
| vLLM graph-on | 946.0 | 517.4 |
| vLLM eager | 482.7 | 286.9 |
| v13-core / vLLM graph-on | **0.73×** | **1.01×** |

This resolves the “missing residual” question: once device greedy, GQA collapse, and the
contiguous fusions are removed, v13 and vLLM graph-on are essentially tied on the gate
workload, and vLLM is faster on fixed 128/128. The v13 advantage is therefore not an
unmeasured scheduler/C++/KV miracle; it is the concrete v13 optimizations. Block size has a
small effect (32 ≈ 16, 64/128 ~3% worse); max-active 1 collapses throughput to ~106 tok/s,
but continuous batching is shared by both engines.

Conclusion:

- **vLLM’s ACL Graph is the largest single feature in the cross-stack gap** (≈49% fixed /
  45% gate when removed). It is essential to vLLM.
- **v13’s device greedy is the largest v13-specific contributor** (21% fixed / 17% gate).
- **GQA group collapse is second** (10% / 8%).
- Contiguous fusions, the 16-token KV blocks, and the simpler scheduler contribute the rest.
- On fixed 128/128, v13’s win **depends on device greedy**: without it, vLLM graph-on is
  faster (946 vs 829). On E-like traffic, v13 still beats vLLM graph-on without device greedy
  (638 vs 517), so the KV/scheduler/fusion path also matters.

This is the answer to “which difference contributes most”: **vLLM’s graph contributes most
in absolute terms, but v13’s device greedy and GQA collapse are the biggest reasons v13 still
wins despite having no graph.**

---

## 8. What we learned about 910C

The new knowledge file is
`MetaInfer/metainfer/tasks/gen_cpp_infer_framework/notebooks/platform/ascend_910c_hardware.md`.
It records only measured/verified facts:

- SoC `Ascend910_9362`, `ascend910_93`, CANN 9.2.0, driver 25.5.5, 65,536 MiB HBM/chip.
- 16-token paged KV: 4096 blocks, 7,516,192,768 bytes, 114,688 bytes/token.
- 711.7 launches/tick on v13; v8 had ~950–960; msprof adds ~8.25 µs/launch (1.438×).
- Contiguous `AddRmsNorm`, GQA group collapse, `SwiGlu`, `RopeWithSinCosCache`, fp16
  softmax/PV are verified-good.
- Strided-consumer fusion regresses; `AddRmsNormCast` is incompatible with the FP32 residual;
  `QkvRmsNormRopeCache`/`PA_NZ` violates the KV contract; broadcast mask add fails; route C
  doubles KV gather.
- Probe new aclnn ops in a forked child; a rejected prepare can poison the process.
- Official-vs-in-tree gap is client-side; thread pinning is neutral.

The file is routed into the 910C planner/implementer/reviewer/performance roles and is the
source notebook for the 910C hardware profile. This should reduce repeated rediscovery in
future iterations.

---

## 9. Lessons for new engineers

1. **Correctness before performance.** A faster server that produces wrong logits is
   worthless. Keep a composed reference path and test every fused route against it.
2. **Measure the right workload.** A uniform 128/128 benchmark can prefer a different
   architecture than a 45-prompt mixed workload.
3. **Host dispatch is real.** On this 910C, a decode tick can be host-bound even when the NPU
   is not saturated. Count launches, not just FLOPs.
4. **Fusion is not free.** A fused op helps only if its layout matches the consumer and its
   kernel is efficient. Strided consumers can erase the gain.
5. **KV block size is a trade-off.** Small blocks reduce short-request waste; large blocks
   reduce metadata and improve long/contiguous access.
6. **Batching is not a single feature.** Continuous batching, chunked prefill, prefix cache,
   and scheduling policy are separate design choices.
7. **Profiling changes the result.** msprof is for attribution, not final numbers.
8. **Graph capture is shape-sensitive.** It is powerful for stable batches and weaker for
   highly dynamic ones.
9. **The service layer matters.** HTTP, JSON, tokenization, and synchronization can be a
   measurable fraction of a short-request workload.
10. **Keep the evidence.** Official E, fair E, and fixed G14 answer different questions.
    Record which one you are quoting.

---

## 10. Current status and recommendations

### 10.1 Current status

- Current best: **v13**.
- Official E: **668.87 tok/s**, 0 errors.
- Fair E: **769.5 / 770.7 tok/s**.
- Fixed 128/128: **1053.5 / 1051.6 tok/s**.
- vLLM fair: fixed 937.5–952.4 / 966.7; E 423.1 / 525.9.
- v13 passes 12/12 suites, 17/17 numeric, D review, and final audit.
- Iteration 14 attempted custom Ascend C cast kernels and passed gates, but official E fell to 656.21; v13 remains current best.

### 10.2 Recommended next work

1. Close the official-vs-fair gap by making the official client and fair client share the
   same prompt set, pacing, warmup/run count, and CPU load; or calibrate a heavy-client proxy.
2. Implement A2 (sanctioned fp16 outputs feeding Cube ops), A4 (merged K|V scatter/gather),
   and A5 (prefill mask head expansion), one at a time.
3. Fix A3 prepared-executor caching only after A1 attribution proves host-bound; iteration 11
   showed the naive cache is numerically wrong.
4. Only after A2/A4/A5, attempt ACL Graph capture for the decode tick.
5. Re-run vLLM with the same fair client and, separately, with the official client, so the
   comparison is not confounded by workload.
6. Test prefix-heavy traffic, long contexts, and higher concurrency before claiming v13 is
   generally faster than vLLM. The current result is workload-specific.

### 10.3 Threats to validity

- Single host, single chip, one model; absolute numbers are not portable.
- vLLM prefix caching disabled; vLLM with prefix caching may be much stronger on shared-prefix
  traffic.
- vLLM E streaming variance is large; its non-stream number is the stable reference.
- Official E is one run per level; its stdev is 0 by construction, not evidence of stability.
- The 45-prompt fair client uses synthetic prompts, not the exact official prompt set.
- v13’s C++ scheduler is specialized; it has not been tested at high concurrency or long
  context.

---

## Appendix A — Iteration metrics

| Iter | Official E | In-tree/fair E | Fixed 128/128 | Launches/tick | Notes |
|---:|---:|---:|---:|---:|---|
| 4 | 78.71 | 107.4 (single-stream harness) | — | ~821 | First correct single-sequence server |
| 5 | 412.77 | — | 848.9 | — | Paged KV + continuous batching |
| 6 | 418.87 | — | ~845–860 | — | Quality/teardown |
| 7 | 405.54 | — | ~845–850 | — | Explicit shutdown/BPE |
| 8 | 424.83 (profiled) | ~608 fair | 824 fair / 955 G14 | ~950–960 | Device greedy |
| 9 | 525.62 (profile hook) | 631.25 in-tree | 858 | 1156 | First contiguous fusion |
| 10 | 622.73 | 744.89 in-tree | 1012.05 | 841 | Full fusion ladder |
| 11 | — | — | — | — | B killed (infra) |
| 12 | 623.58 | 723.6 / 726.6 fair | 1012.3 / 1014.6 fair | 841 | Host isolation; no gain |
| 13 | 668.87 | 769.5 / 770.7 fair | 1053.5 / 1051.6 fair | 711.7 | Merged K|V + host mask; current best |

## Appendix B — Glossary

- **ACL**: Ascend Computing Language, the runtime API.
- **aclnn**: Ascend operator library.
- **ACL Graph**: captured/replayed device graph.
- **HBM**: high-bandwidth memory on the device.
- **H2D/D2H**: host-to-device / device-to-host copy.
- **KV cache**: cached keys/values for previously processed tokens.
- **Prefill**: process prompt tokens.
- **Decode**: generate one token at a time.
- **TTFT**: time to first token.
- **ITL/TPOT**: inter-token latency / time per output token.
- **Continuous batching**: refill batch slots at token/iteration granularity.
- **Paged KV**: block-based KV allocation with per-sequence block tables.
- **Chunked prefill**: split long prompts into chunks.
- **Prefix caching**: reuse KV for shared prefixes.
- **Kernel**: device math implementation.
- **Operator**: library-level operation that may contain kernels.
- **Launch**: host submission of device work.
- **Contiguous fusion**: fusion whose operands/outputs have packed layout.
- **Strided consumer**: a consumer that reads a tensor with non-contiguous strides.

## Appendix C — Reproducibility

- Build: `bash build.sh` in the iteration directory.
- Serve: `bash serve.sh <port>`.
- Official E: `orchestrator/oracles/perf.py` via the MetaInfer pipeline.
- In-tree E: `perf/bench_e.py --oracle-mimic`.
- Fixed: `perf/bench.py --concurrency 16 --input-tokens 128 --output-tokens 128`.
- Fair vLLM comparison: `/tmp/fair_bench.py` with the same client for both servers.
- Keep the pod alive with `npu_keepalive.py`; use `remote_tool.sh exec --no-sync`.
- JWT is valid for 24 hours; preserve artifacts before expiry.
