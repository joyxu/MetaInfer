# Preliminary Experiment Report — MetaInfer on Ascend 910C (Qwen3-1.7B)

> **Status: complete.** Run window 2026-10-27 11:00–17:30 CST (≈6.5 h wall, including a 13-min
> auth outage). Iteration 4 passed correctness and was measured; the vLLM-Ascend baseline was
> captured. Report finalized 2026-10-27 18:40 CST. The NPU pod was shut down at ≈17:57 CST; all
> artifacts are on the CPU node (`/mnt/workspace/backup/`, see §10).
> **Post-hoc correction (2026-10-28):** the original like-for-like table divided (537 − 13) ms by
> 127 tokens, but that request had hit EOS at ~59 tokens. The corrected fixed-length measurement
> (all requests generate 128 tokens) is in §8.1: the TTFT advantage is **real**, but the per-token
> latency is **~14 % worse**, not better. The old TPOT 4.13 ms figure is superseded.
> A Chinese translation accompanies this file (`PRELIM_EXPERIMENT_REPORT.zh.md`).

## 1. Objective

Evaluate whether MetaInfer can generate a purpose-built C++ inference framework that runs
**Qwen3-1.7B** on **Ascend 910C (CANN)**, and measure its **TTFT / TPOT / TPS** against a
**vLLM-Ascend** baseline serving the same model on the same box, under a like-for-like protocol.

## 2. Environment

| Item | Value |
|---|---|
| NPU | 1 card, **2 chips** Ascend910 (A3), SoC `Ascend910_9362` (compute unit `ascend910_93`) |
| Driver | 25.5.5 |
| CANN | **9.2.0** (build `9.2.0-20260903`); toolkit `/home/developer/Ascend/ascend-toolkit/latest` |
| Image | `py3.12-a3-arm-20261012-npu` (CANNLab Dev Space) |
| CPU / RAM | 28 vCPU / **72 GiB** cgroup limit (OOM risk) |
| Python | 3.12.9 |
| torch / torch_npu | 2.7.1+cpu / 2.7.1.post4 |
| transformers | 4.57.1 |
| vLLM / vllm-ascend | 0.11.0 / 0.11.0 |
| NNAL/ATB | 9.2.0, installed manually from `ascend-cann-nnal-9.2.0-0.conda` (required by vllm-ascend) |
| Agent backend | opencode 1.19.3, **cannbot** provider, model **Qwen3.8-Max**, effort `medium` |
| Repo | `/mnt/workspace/MetaInfer` (task `gen-cpp-infer-framework`) |

Operational notes:

- **NNAL/ATB install recipe.** The image lacks NNAL/ATB. Download
  `https://repo.huaweicloud.com/ascend/repos/conda/linux-aarch64/ascend-cann-nnal-9.2.0-0.conda`,
  unpack (`unzip` → `zstd -dc pkg-*.tar.zst | tar -xf -`), then
  `Ascend-cann-nnal_9.2.0_linux-aarch64.run --install --install-path=/home/developer/Ascend --whitelist=atb --quiet`
  (do **not** use `--torch_atb`; Python 3.12 is unsupported). Then source
  `/home/developer/Ascend/nnal/atb/set_env.sh` so `libatb.so` loads. Wrapped in `tools/install_nnal.sh`.
- **vLLM-Ascend cannot load GGUF on NPU** → the baseline uses HF safetensors; MetaInfer uses F16 GGUF.
  Both are 16-bit unquantized and derive from the same checkpoint.
- `/mnt/workspace` is **per-pod** (not shared with the CPU dev node). The `remote_tool.sh` sync path uses
  `rsync --delete` **without honouring `.rsyncignore`** and previously wiped pod-only artifacts; all
  operations used `remote_tool.sh exec --no-sync` only.
- Pods can be rescheduled or OOM-killed; artifacts were backed up to the CPU node under
  `/mnt/workspace/backup/`.
- The pod auto-shuts down after **30 min idle**; a keepalive (`npu_keepalive.py`) pinned chip 1 while
  generation used chip 0 (`ASCEND_RT_VISIBLE_DEVICES=0`).
- Cannbot JWT TTL is **24 h**; expiry produces `401 Virtual Key is required` (see §6.6).

## 3. Methodology

### 3.1 Model

Qwen3-1.7B, dense, non-quantized 16-bit: H=2048, I=6144, **L=28**, Nq=16, Nkv=8, D=128,
V=151936, `tie_word_embeddings=true`. The GGUF reports 311 tensors (= 28×11 + 3).

### 3.2 Task and starting point

- **Task**: `gen-cpp-infer-framework` — generate a C++ server using CANN (ACL / aclnn / Ascend C)
  with an OpenAI-compatible HTTP API, via the ABCDEF iteration loop with the **cannbot** agent.
- **Starting point (verified)**: there is **no external baseline**. Iteration 1 is a *fresh full
  implementation* in an empty directory, guided only by MetaInfer's internal reference templates and
  blueprint (`notebooks/reference/*.hpp`, `tokenizer.cpp`, `implementation_blueprint.md`);
  **vLLM source is explicitly forbidden**. Iterations ≥2 start from the **previous iteration's code
  directory** (incremental refinement). The generated `tokenizer.cpp` differs from the KB reference
  (adapted, not copied).
- **Stage 1 (smoke)**: `features=[]` (single sequence), one chip, context 4096. This de-risks
  build/CANN correctness before paged KV / continuous batching / TP.

### 3.3 Correctness protocol

- Oracle runs 9 chat cases: **8 hard** + 1 soft, plus 7 frozen capability suites
  (`base.build_and_lifecycle`, `base.real_model_loading`, `base.operator_numerics`,
  `base.forward_numerics`, `base.tokenizer_and_chat_template`, `base.single_sequence_generation`,
  `base.openai_http_api`).
- Structured stages C0 (artifacts) → C1 (build) → C2 (numeric, 8.0 s) → C3 (repair, skipped) →
  C4 (full acceptance, 17.7 s).
- Judge mode is **heuristic** in practice (see §6.4).

### 3.4 Performance protocol and definitions

- **Throughput sweep**: concurrency **1 / 4 / 16**, 16 requests per level, **128 output tokens**,
  `temperature=0`, thinking disabled.
- **TTFT**: median latency of **6 one-token completions** (proxy; the framework has no SSE).
- **TPOT**: `(p50_latency − TTFT_proxy) / (completion_tokens − 1)`.
- **TPS**: total `usage.completion_tokens` / wall time for the level.
- `p50/p99` are per-request end-to-end latencies.
- Framework numbers in §8.1 come from `/tmp/opencode/sync_bench_cfg.py`; the like-for-like values are
  archived in `like_for_like_result.json` (transcribed from console — the raw stdout was not kept).
- Orchestrator's internal `E_perf_test` is a **different operating point** (c=1, 45 short requests,
  msprof on); it is reported separately in §6.3/§8.5 and is **not** the headline number.

### 3.5 Fairness controls

- Both sides **FP16**, unquantized.
- Both **thinking disabled**: vLLM via `chat_template_kwargs={"enable_thinking": false}`; the
  generated server defaults to `enable_thinking=false` and rejects unsupported fields (HTTP 400).
- Primary comparison at **concurrency 1** (single-stream, apples-to-apples). vLLM batches at c=4/16
  (continuous batching); the smoke framework is single-stream — reported with that caveat.
- Same host, same chip, `max_model_len`/`seq_len = 4096`, `temperature=0`, `max_tokens=128`.

### 3.6 Serving configurations

| | vLLM-Ascend baseline | MetaInfer iteration 4 |
|---|---|---|
| Weights | HF safetensors FP16 | F16 GGUF (`qwen3-1.7b-f16.gguf`, 4,069,679,200 B) |
| Model name | `qwen3` | `qwen3-1.7b` (strict; unknown → 400) |
| Parallelism | TP=1 | single chip (`ASCEND_RT_VISIBLE_DEVICES=0`) |
| Max length | 4096 | 4096 (`seq_len`), prefill chunk 256 |
| Streaming | yes (canonical run) / disabled (like-for-like) | **no SSE** pre-extension (`stream=true` → 400); SSE added 2026-10-28 |
| Launch | `vllm serve … --dtype float16 --tensor-parallel-size 1 --max-model-len 4096` | `serve.sh <port> [model]` → `build/metainfer_cpp_server` |

## 4. Inputs and launch parameters

MetaInfer requirements (`requirements.ascend.qwen3-1.7b.smoke.json`):

- `target_hardware="Ascend 910C"`, `weight_format="F16 GGUF"`, `max_context_length=4096`,
  `cpp_standard="C++17"`, `features=[]`.
- `perf_target=Throughput`, `perf_reference=vLLM`, `perf_min_ratio=0.5`, `perf_concurrency=16`,
  128 input / 128 output tokens.
- `max_iterations=4` (string, read via `req_field_int`).
- Build constraints: CMake, no network downloads, system CANN libraries only, single NPU, build through
  the system-owned `build.sh`.
- Runtime tuning: `plan_timeout=5400 s`, `impl_timeout=32400 s`; retries resume the agent session.
- Eval prompts: `prompts.json` (6 prompts, `temperature=0`, `max_tokens=256`).
- Harness fixes: `evaluate_framework.py` `NpuMonitor._stop` → `_stop_evt`; `chat_template_kwargs` is
  env-gated (`EVAL_NO_THINKING=1`) so it is not sent to the generated server.
- Hardware profile `Ascend 910C` (`ascend-910c-cann`): CANN root
  `/home/developer/Ascend/ascend-toolkit/latest`, `target_arch=ascend910_93`,
  `soc_version=Ascend910_9362`, `collectives=hccl`; wired into `hardware_profiles.yaml`, `form.yaml`
  and `routing.yaml`.
- Model contract `notebooks/model/qwen3/qwen3_1.7b_contract.md` added and routed; it fixes L=28,
  KV dtype FP32, tied embeddings and the G1 GGUF-offset rule.

## 5. vLLM-Ascend baseline

### 5.1 Streaming (canonical vLLM numbers)

Model Qwen3-1.7B (FP16), TP=1, max-len 4096, thinking disabled, correctness **6/6**.
Raw: `/mnt/workspace/backup/vllm_result2.json`.

| Concurrency | Aggregate TPS | TTFT p50 (ms) | TTFT p90 (ms) | TPOT p50 (ms) |
|---|---|---|---|---|
| 1 | **126.4** | **45.3** | 52.1 | **7.54** |
| 4 | 437.7 | 104.9 | 142.3 | 8.13 |
| 16 | **1347.8** | 361.3 | 363.2 | 9.05 |

Summary: TTFT p50 **54.5 ms**, decode mean **107.2 tok/s**, peak **1347.8 tok/s**, NPU used
(max AICore 61 %), 0 errors.

### 5.2 Non-streaming (original protocol; superseded by §8.1)

> The table below used the EOS-truncated "ocean paragraph" prompt. It is retained for provenance;
> the corrected fixed-length comparison is §8.1.

Same box, `stream=false`, 128 output tokens, thinking off. This is the table used in §8.1.

| Concurrency | Aggregate TPS | p50 (ms) | p99 (ms) |
|---|---|---|---|
| 1 | 121.87 | 640.6 | 727.3 |
| 4 | 394.81 | 769.5 | — |
| 16 | 1138.13 | 1093.1 | — |

TTFT proxy (1-token completion): **30.9 ms**. 0 errors. Endpoint `127.0.0.1:8003`, model `qwen3`.

### 5.3 Superseded run (thinking ON — truncation artifact)

TTFT p50 31.9 ms, decode 135 tok/s, peak 1376 tok/s, correctness **5/6**. The miss (`en_math`,
expected `144`) was a `<think>` block truncated at `max_tokens=64` before the answer; the other 5
"passed" only because the expected token appeared inside the reasoning text. Superseded by §5.1.

## 6. MetaInfer generation results

### 6.1 Iterations

All recorded iterations belong to the final (current) attempt. Two short auth-failed attempts in the
middle of the run (iteration-3 first try and a void iteration 4) are listed separately.

| Iter | Outcome | Duration | Phase split | Result |
|---|---|---|---|---|
| 1 | `logic_fail` | 78.8 min | A 32.0 (2 attempts) + B 46.8 | No `CMakeLists.txt` / `serve.sh` / `src` / `include` |
| 2 | `logic_fail` | 66.4 min | A 42.6 (2 attempts) + B 23.7 | No `serve.sh`, `src/main.cpp`, `src/engine.cpp`; 12 sources |
| 3a (void) | auth fail | 22.1 min | A 22.1 + B → 401 | JWT expired; discarded |
| 4a (void) | auth fail | 0.9 min | A ×3 | JWT expired; discarded |
| 3 (valid) | `logic_fail` | 69.1 min | B 48.8 + C 10.7 + D 9.6 | Built; **8/9 hard cases returned HTTP 500** (only 1/9 passed) |
| 4 | **`success`** | **104.6 min** | B 20.0 + C 31.3 + D 17.8 + E 3.3 + F 32.1 | **8/8 hard pass**; E_perf 78.71 tok/s; final audit passed |

Observations:

- Iterations 1–2 failed on **artifact completeness**, not numeric correctness: the agent researched the
  CANN API extensively and ran out of budget before writing the full tree. No performance data exists
  for them (they never reached C/E).
- Iteration 3 compiled and served, but the inference path failed with HTTP 500 on 8/9 hard cases; the
  C-stage repair route was skipped (no repaired route).
- Iteration 4 found the root cause: **`EE1018` — "no valid context is bound to the current thread"**
  (zero `aclrtSetCurrentContext` calls in the tree). The fix binds the ACL context on every worker
  thread and never destroys it; C_test then passed 8/8 hard.
- Iteration 4's first D review was parsed as "D review gate is missing; expected explicit PASS" even
  though the reviewer wrote `## Verdict: PASS` (confidence 4/5). This was a **gate/format-parsing
  quirk**. The acceptance regex was patched to accept an optional Markdown heading
  (`orchestrator/acceptance.py:810`), iteration 4 was resumed **in place at C_test**, C/D were re-run,
  the re-review emitted a bare `Verdict: PASS`, and the final audit passed at 17:30:38 with
  `failures: []`.

### 6.2 Iteration-4 phase timings

| Phase | Duration | Notes |
|---|---|---|
| A_plan | ~0 (inherited) | re-planned artifacts reused after resume |
| B_implement | 20.0 min | ACL context-binding fix |
| C_test | 31.3 min | 8/8 hard, 1 soft (judge false negative) |
| D_review | 17.8 min | re-review PASS, confidence 4/5 |
| E_perf_test | 3.3 min | 78.71 tok/s at c=1, msprof on |
| F_perf_plan | 32.1 min | 355-line `perf_plan.md` with live re-measurements |

### 6.3 Correctness (iteration 4)

- Harness result: **8/8 hard pass**; the single soft case (`arith-basic`) was marked failed with
  `"response too short (heuristic)"` although the answer **`56` is correct**. The LLM judge never ran
  (all three attempts were malformed `opencode run --help` invocations), yet `oracle-report.json`
  labels `judge_mode: "llm"`; every reason is `heuristic: …`. **Semantically the model is 9/9.**
  Do not add verbosity to please the length heuristic.
- All **7/7 frozen suites** present and `passed: true`; `failed/missing/deferred_suites` all `[]`.
- Average HTTP latency on the oracle cases: **235.7 ms**; 0 errors.
- Review verdict **PASS**, confidence **4/5**; **plagiarism scan clean** (zero hits for
  vllm/sglang/tensorrt/llama.cpp/torch/hip/cuda/nccl/etc.), **7,509 lines** of original C++17.

### 6.4 Token usage (from `opencode.db`)

MetaInfer does not write `token_budget.json`; cannbot cost is recorded as 0 (internal). The opencode
session DB is authoritative; **every** session used `Qwen3.8-Max`. The ≈ CNY column is an *equivalent
commercial price* at Qwen-Max-class list prices: cache-miss input **¥6 / 1M**, cache-hit input
**¥1.2 / 1M**, output+reasoning **¥24 / 1M** (estimate only; cannbot itself is free/internal).

| Iter | Sessions | Input (new) | Output | Reasoning | Cache-read | ≈ CNY |
|---|---|---|---|---|---|---|
| 1 | 26 | 3,561,568 | 688,960 | 629,391 | 140.35 M | 221.43 |
| 2 | 12 | 2,063,593 | 498,192 | 351,622 | 73.45 M | 120.92 |
| 3 | 13 | 1,753,109 | 317,797 | 228,248 | 53.83 M | 88.22 |
| 4 | 14 | 1,796,440 | 244,440 | 224,261 | 69.50 M | 105.43 |
| **Total (all sessions)** | **62** | **9,181,602** | **1,749,412** | **1,433,694** | **337.16 M** | **≈ 536** |

Session counts include a few `cannbot-error` sessions (0 tokens) from JWT-expiry windows. Cache-read
dominates (~95 % of processed tokens). The all-time total also includes the earlier lost run within
the same ~24 h window.

### 6.5 Timeline and auth outage

| Time (CST) | Event |
|---|---|
| 11:00:47 | Iteration 1 starts |
| 12:27:16 | Iteration 2 starts |
| 13:51:13 | Iteration 3 starts (A_plan) |
| ≈14:09 | **Cannbot JWT expires** (24 h TTL) |
| 14:13 | Iteration-3 B fails with 401; void iteration 4 also fails (56.7 s) |
| 14:22:07 | Re-login; run resumes from iteration-2 state, iteration 3 restarts at `B_implement` |
| 15:46:03 | Iteration 4 starts |
| 16:29:53 | Iteration 4 first pass marked failed (D-gate parse) |
| 16:36:57 | In-place resume at `C_test` (script `/tmp/opencode/resume_iter4_c.py`) |
| 16:55:14 | Re-review PASS |
| 17:30:38 | Final audit passes; iteration 4 = `success` |
| ≈17:48–17:55 | Artifacts backed up to `/mnt/workspace/backup/` |
| ≈17:57 | NPU pod shutdown initiated (`PHASE=STOPPING`) |

## 7. Generated framework (iteration 4)

### 7.1 Implementation facts

- C++17, CMake, **39+ source/header files**, **7,509 lines** of original code. Binary:
  `build/metainfer_cpp_server`.
- Links only `ascendcl opapi nnopbase runtime pthread dl`; no CUDA/HIP/torch/vLLM code.
- HTTP and JSON are hand-rolled POSIX (`src/http_server.cpp`, `src/json.cpp`).
- Endpoints: `/v1/models`, `/v1/chat/completions`; OpenAI-compatible request/response.
- `serve.sh <port> [model-path]`: foreground, no daemonize, no mock fallback; defaults to
  `/mnt/workspace/models/Qwen3-1.7B/qwen3-1.7b-f16.gguf`.
- **No SSE in the iteration-4 binary**: `stream=true` → `400 {"error":"stream=true is not supported; send stream=false"}`. The 2026-10-28 extension adds SSE (overnight addendum).
- Strict served model name `qwen3-1.7b`; unsupported fields / unknown model names → HTTP 400.

### 7.2 Capability envelope (as reported by `/v1/models`)

| Field | Value |
|---|---|
| `metainfer.capabilities` | `[]` |
| `max_active_requests` | 1 |
| `max_context_length` | 4096 |
| `num_layers` | 28 |
| `weight_format` | `f16_gguf` |
| `kv_dtype` | `fp32` |
| `attention_route` | `composed_aclnn_batch_matmul_softmax` |
| Paged KV / continuous batching / TP / speculative | **disabled** |

`RequestScheduler` is a plain exclusive mutex over the whole generation
(`src/scheduler.cpp:30-42`) — correct for the frozen contract, not a workaround.

### 7.3 Model loading and memory

- Model load **1.924 s**; tokenizer vocab 151,936, EOS 151,645.
- GGUF: 4,069,679,200 bytes; 311 tensors; `tensor_info_end=5,951,573`; `data_offset=5,951,584`
  (align_up to 32); wrong base `5,933,280` explicitly rejected (gate G1).
- Device weights **3,441,397,760 B**; FP32 KV **229,376 B/token × 4096 = 939,524,096 B**.
- HBM after init: **60.19 GB free / 65.79 GB total**.
- `tie_word_embeddings` honored: `output.weight` byte-identical to `token_embd.weight`; `lm_head` aliases it.
- Contract/blueprint said 36 layers (wrong); the implementation uses **28**, confirmed by the GGUF
  (`311 = 28×11 + 3`) and the KV budget stays under the contract cap.

### 7.4 Review findings (all non-blocking; full text in `state/logs/004/review.md`)

| ID | Severity | Finding |
|---|---|---|
| I1 | HIGH | `--selftest-tokenizer` is red (exit 1): stale chat-template expectation at `main.cpp:212-213` (expects `assistant\n\n\n\n` but the template emits `<think>` tags when thinking is off) + 4 special-token assertions. No pipeline stage runs it, so the red gate went unnoticed. |
| I2 | HIGH | `test.sh` and `perf/` do not exist; the perf phase started with no measurement harness (second consecutive iteration). |
| I3 | HIGH | Full-vocabulary `std::sort` (151,936 elements) per token whenever `temperature > 0` inside the engine lock. It did **not** fire (default `temperature=0.0`), but measured cost is **+12.6 ms/token**; with 16 clients it would exceed the 60 s socket timeout. |
| I4 | MEDIUM | 608 KB of logits downloaded per token; `AscendOps::argmax_device` exists and is numerically validated but is unwired (only `numeric_tests.cpp:422`). |
| I5 | MEDIUM | Dense 128×128 RoPE matrix rebuilt and re-uploaded every token (64 KB H2D, 2 BatchMatMul/layer). |
| I6 | MEDIUM | Decode is launch-bound at ~24–25 % of the weight-bandwidth roofline; ~821 host device calls/token; no QKV / gate-up fusion. |
| I7 | MEDIUM | Shared aclnn workspace can be reallocated while kernels are in flight (grow path) — latent device use-after-free. |
| I8 | MEDIUM | SIGTERM never reaches the graceful shutdown path (signal mask installed after worker threads); exit status 143, zero shutdown logs. |
| I9 | LOW/MED | Attention is dense, not flash: FP32 `scores/probs` 67 MB each at C=256,S=4096; 448 extra launches per prefill. Math verified correct (`max_abs_err=0.000000`). |
| I10 | LOW | `max_prefill_tokens=256` couples workspace to chunk size (O(C·S)); do not raise speculatively. |
| I11 | LOW | `worker_threads=4` vs concurrency 16; 12 fds wait in `pending_`. c=16 worst case 19.7 s (< 60 s), so not a timeout today. |
| I12 | LOW | Stale `plan_manifest.json` (`iteration: 2`) and stray dev artifacts (`num.err`, `num.json`, `smoke.*.log`). |
| — | — | Soft-case judge false negative (`56` correct, "too short"); LLM judge never ran. Do not "fix" the model. |

Confirmed-correct decisions (do not regress): `num_layers=28`, FP32 KV under budget, tied embeddings,
G1 offset arithmetic, and the terse-answer behavior.

## 8. Results — MetaInfer framework vs vLLM-Ascend

### 8.1 Like-for-like (fixed-length, corrected 2026-10-28)

Both sides received the same prompt (a long enumeration request) and `max_tokens=128`; all 16
requests at every level returned `finish_reason="length"`, so every comparison uses exactly 128
completion tokens (no EOS truncation).

| Metric | vLLM-Ascend | MetaInfer iter-4 | Ratio (MI/vLLM) |
|---|---|---|---|
| Correctness | 6/6 | 8/8 hard (9/9 semantic) | — |
| **TPS @ c=1, non-stream** | 131.4 | 113.7 | **0.86×** |
| **TPS @ c=1, stream** | 127.7 | 112.6 | **0.88×** |
| **TTFT @ c=1, stream** | 32.3 ms | **14.6 ms** | 0.45× (MI faster) |
| TTFT proxy @ c=1 (1-token) | 29.6 ms | **12.1 ms** | 0.41× (MI faster) |
| **TPOT / ITL @ c=1, stream** | 7.60 ms | 8.64 ms | **1.14× (MI slower)** |
| Decode slope (16→256 tok) | 7.4–8.1 ms/tok | 8.6–9.1 ms/tok | 1.14× |
| p50 @ c=1, non-stream | 956.3 ms | 1119.9 ms | 1.17× |
| p99 @ c=1, non-stream | 1086.1 ms | 1201.5 ms | 1.11× |
| TPS @ c=4, non-stream | 410.9 | 115.2 | 0.28× |
| **TPS @ c=16, non-stream** | 1294.7 | 113.7 | **0.088×** |
| TPS @ c=16, stream | 959.9 | 113.9 | 0.12× |
| p50 @ c=16, non-stream | 1559 ms | 9723 ms | 6.2× slower |
| Errors | 0 | 0 | — |

**Measurement correction.** The 2026-10-27 version reported framework p50 537 ms and TPOT 4.13 ms on the
"ocean paragraph" prompt. That response stopped at ~59 tokens (EOS), so the aggregate TPS was
computed over fewer tokens while TPOT divided (537 − 13) ms by 127 — producing a false "faster than vLLM"
TPOT. The fixed-length runs above remove both errors. The TTFT advantage is genuine (fixed serving
overhead); the TPOT advantage is not. Fairness note: the framework tokenizes the same prompt to
66 tokens vs vLLM's 43 because `chat_template.cpp` uses FIM placeholders instead of
`<|im_start|>`/`<|im_end|>`; this adds ~2 ms of prefill and makes the framework TTFT advantage, if
anything, understated. Fix the template before treating fine-grained TTFT differences as exact.

### 8.2 Interpretation

- **Single-stream (c=1) the framework has lower latency-to-first-token but slightly lower
  throughput**: 0.86–0.88× TPS, **TTFT 14.6 ms vs 32.3 ms (0.45×)**, but **per-token latency
  8.64 ms vs 7.60 ms (1.14× worse)** and p50 1120 ms vs 956 ms. The old "MI faster TPOT" claim was
  an EOS-token-count artifact (§8.1 correction).
- **At c≥4 vLLM pulls far ahead** (410.9 / 1294.7 vs 115.2 / 113.7 tok/s) because it does
  **continuous batching**; the smoke framework is single-stream and queues requests.
- The generated framework now supports **SSE streaming**, so the TTFT/ITL above are true streamed
  values (this was added after iteration 4; see the overnight addendum). The canonical vLLM
  streaming run (§5.1) remains the reference for the original protocol.
- The internal `E_perf_test` (78.7 tok/s, p50 265 ms, p99 3139 ms, 0 errors) is a **different
  operating point** (c=1, short outputs, profiler on) and should not be compared directly (§8.5).

### 8.3 Why concurrency diverges (arithmetic, not a per-op defect)

`RequestScheduler` holds one exclusive mutex for the whole generation. At c=16 with 128/128, one
request takes ≈1.22 s (≈4 ms prefill + 128 × 9.5 ms decode), so 16 requests run back-to-back:
≈19.5 s wall and ≈104 tok/s aggregate — measured 95 → 104.1 → 104.0 tok/s at c=1/4/16, perfectly
flat. The 16th client waits ≈19.7 s, still inside the 60 s socket timeout. **`perf_min_ratio=0.5` at
c=16 is arithmetically unsatisfiable while batching is disabled** (feature mismatch, expected).
This was escalated to the orchestrator level rather than coded around.

### 8.4 Internal performance analysis (live re-measurement, `perf_plan.md`)

- The pipeline's own E phase **never exercised the frozen point** (c=16, 128/128); `perf_plan.md`
  states this explicitly.
- Clean single-stream decode: **9.5 ms/token ≈ 105 tok/s** (not 78.71 — see §8.5).
- **Host CPU is the bottleneck**: 8.135 ms of 9.478 ms per decode step = **85.8 % of one core**;
  **821 host device calls/token** (≈760 two-phase aclnn `GetWorkspaceSize` + launch) at
  **≈9.9 µs/call**.
- Decode slope is flat in context: 8.97 ms/token at S≈95 → 10.39 ms at S≈1064 (+16 % for 11× KV),
  so it is **not** bandwidth- or attention-bound at this scale. The fixed-length harness measures
  8.6–9.1 ms/token; vLLM measures 7.4–8.1 ms/token.
- Device roofline: 3.44 GB weights re-read per token / ~1.6 TB/s ≈ **2.15 ms/token ≈ 465 tok/s**;
  measured device-busy ≈ 5.7 ms → effective ~600 GB/s, **~24–25 % of roofline**. Realistic
  iteration-5 ceiling with launch/fusion work: **4.0–5.0 ms/token (200–250 tok/s, 1.9–2.4×)**.
- Prefill marginal cost **0.097 ms/token** (114 tok in 17.2 ms); decode is 99.6 % of a 128/128 request.
- Cold start: **first request 1,136 ms vs 40 ms steady** (lazy aclnn tiling + first-touch workspace),
  which explains the p99 = 3,139 ms outlier. Warmup must cover real prompt shapes.
- Sampling: `temperature 0.0 → 0.7` costs **12.3 → 24.9 ms/token** (+12.6 ms); `top_k=40` does not
  add a cliff (13.0 ms).
- c=16 worst-case latency **19.68 s**; HBM free 60.19 GB / 65.79 GB.

### 8.5 Why E_perf (78.71) differs from the harness (113.7)

`perf_report.json` was recorded at **c=1**, 45 heterogeneous short requests (avg ≈20 in / 55 out),
with **msprof aicore sampling on**; aggregate TPS divides total output by total wall, so prefill/HTTP
cost dominates short requests. The clean harness uses fixed 128/128 and no profiler and measures
**113.7 tok/s** (single replica) — not 78.71. The profiler also produced no exported op summary
(640 MB of raw slices only), so it bought nothing and perturbed the number. **Use 9.5 ms/token
(105 tok/s) as the baseline for the next iteration.**

## 9. Caveats and threats to validity

- **Streaming/proxy**: the corrected §8.1 uses true SSE TTFT/ITL for the framework (the extension
  added after iteration 4). The 2026-10-27 version's non-streaming TPOT 4.13 ms is superseded; it divided
  a 537 ms p50 by 127 tokens although the answer had stopped at ~59 tokens.
- **Weight format**: baseline HF FP16 vs MetaInfer F16 GGUF — both 16-bit unquantized from the same
  checkpoint; minor numeric differences possible.
- **Feature-set mismatch at c>1**: vLLM continuous batching vs single-stream smoke.
- **Absolute numbers are host-specific**; only same-host ratios are meaningful.
- **Judge**: the LLM judge never ran; all judge verdicts are heuristic. The soft failure is a false
  negative.
- **Run metadata inconsistency (cosmetic)**: `run.json` still carries stale `notes` from the
  pre-resume final audit (`"iteration status is 'failed'"`, `"D_review outcome is 'logic_fail'"`),
  while `finished=true`, `final_status=success`, and the final audit event at 17:30:38 passed with
  `failures: []`.
- **Provenance gap**: the like-for-like numbers were transcribed from console into
  `like_for_like_result.json`; the raw stdout was not archived (the vLLM streaming run is fully
  archived in `vllm_result2.json`).
- **Environment instability**: 72 GiB cgroup OOM risk, pod reschedules, 30-min idle shutdown, 24 h
  JWT — mitigated by keepalive, `--no-sync`, and CPU backups.
- **Only one chip exercised**; TP=2 was configured (`requirements…tp2.json`) but never run.

## 10. Status, artifacts, and how to resume

**Status**: iteration 4 succeeded (8/8 hard, 7/7 suites, review PASS); baseline captured; report
finalized; **NPU pod shut down**. Card-hours stop at `Stopped`. On 2026-10-28 the framework was
extended in place (SSE + multi-replica serving) and re-measured; see the overnight addendum.

Artifacts (CPU safe store, `/mnt/workspace/backup/`):

| Item | Path | Size / notes |
|---|---|---|
| Generated framework (iter 4) | `final_iter4_framework/004/` | 2.8 GB; source, `CMakeLists.txt`, `serve.sh`, `perf_plan.md`, `build/metainfer_cpp_server` |
| Run state + logs | `final_smoke_state/` | 19 MB; `iterations/001..004.json`, plans/reviews/oracle logs, `run.json` |
| GGUF model | `final_models/Qwen3-1.7B/` | 4,069,679,200 B (3.79 GiB) |
| HF model | `final_models/Qwen3-1.7B-hf/` | 3.8 GB |
| Report | `PRELIM_EXPERIMENT_REPORT.md` (+ `.zh.md`) | also in the repo |
| Like-for-like benchmark | `like_for_like_result.json` | transcribed values, protocol |
| vLLM raw results | `vllm_result2.json` (streaming, no-think), `vllm_result.json` (superseded) | full harness JSON |
| Artifact index | `ARTIFACTS.md` | paths + resume steps |
| Older snapshots | `iter4_final_1736/`, `iter4_framework_1618/`, `smoke_run_1420/`, `smoke_workspace_1400/` | historical |

Resume steps:

1. Power on the paired NPU pod; verify with `remote_tool.sh exec --no-sync --command 'npu-smi info'`.
   **Always use `--no-sync`**; the default `rsync --delete` can wipe pod-only files.
2. On a new pod, reinstall NNAL/ATB: `bash tools/install_nnal.sh`.
3. Restore the framework and models if the pod was recreated (copy from `backup/`).
4. Serve: `bash final_iter4_framework/004/serve.sh <port>` (model defaults to the GGUF path);
   vLLM: see `tools/serve_vllm.sh` (PORT, HF model, `--dtype float16 --tensor-parallel-size 1`).
5. Reproduce the like-for-like sweep: `SYNC_BASE=... SYNC_MODEL=qwen3-1.7b python3 sync_bench_cfg.py`.

## 11. Next steps

- ✅ Iteration 4 succeeded; ✅ vLLM baseline captured; ✅ post-hoc **SSE + 4-replica proxy**
  (≈293 tok/s at c=16, `npu_used=True`; see `OVERNIGHT_REPORT_2026-10-28.zh.md`).

1. **Enable continuous batching + paged KV** (real B>1) for a fair high-concurrency comparison.
   Note this is a **contract change**: batching/paged KV/TP are currently disabled capabilities;
   `perf_min_ratio=0.5 @ c=16` cannot be met while they stay disabled. Escalate the ratio or the
   capability set in writing before the next run.
2. **Add an ACLGraph-equivalent decode capture and op fusion** to close the per-token gap.
3. **Fix the highest-value defects** (review order): I3 sampler early-out, I4 device argmax, I6
   QKV/gate-up fusion, I5 RoPE tables, I2 `test.sh`/`perf/bench.py`, I8 SIGTERM mask, I7 workspace
   sync, I1 tokenizer selftest. Expected single-stream gain 1.9–2.4× before the roofline.
4. **Re-measure the frozen point correctly**: c=16, 128/128, ≥3 runs/level and ≥3 warmups; report
   decode slope separately from aggregate TPS (EOS-terminated requests pollute the aggregate).
5. **Raise `max_iterations`** for further refinement — no rebuild required.

### Extending iterations without rebuilding

`pipeline.run()` clears the terminal `finished` flag when the orchestrator is re-invoked on a finished
run and **preserves** existing `iterations/`, workspaces and timeline; `max_iterations` is re-read
from `requirements.json` (`_resolve_max_iterations`). So:

1. Raise `max_iterations` in `requirements.json` (e.g. 4 → 8).
2. Re-invoke the orchestrator on the same `--run-dir`. It clears `finished`, keeps history, and starts
   iteration N+1 with prior plans, retrospectives and agent-session context.

No rebuild from scratch is required. The earlier state loss was the `rsync --delete` sync bug, not the
orchestrator.
