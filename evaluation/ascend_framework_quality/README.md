# Ascend Framework Quality — A/B evaluation

This directory is the **end-to-end test case** for measuring whether the Ascend
notebooks actually make MetaInfer generate a *better* inference framework on
Ascend NPU hardware.

It compares two MetaInfer builds:

| Build | What it contains | Where |
| --- | --- | --- |
| **baseline** | opencode agent backend + Ascend/CANN device-layer code, **no Ascend notebooks** | git worktree at commit `f12c6bd` (see below) |
| **ascend-kb** | the same code **plus** the Ascend 910B / CANN notebooks and routing | this repo at `HEAD` |

Both builds can generate a Qwen3 inference framework (`gen-cpp-infer-framework` /
`gen-infer-framework-cpp`). The only intended difference is the knowledge base
the agents can read.

---

## Files

| File | Purpose |
| --- | --- |
| `evaluate_framework.py` | Score one framework: boot, api, NPU usage, correctness, performance. `--self-test` validates the harness. |
| `capture_golden.py` | Capture golden greedy continuations from a trusted reference (endpoint or HuggingFace). |
| `prompts.json` | Fixed prompt suite (each with `expect_any` sanity checks). |
| `golden.json` | Golden reference holder (template; fill with `capture_golden.py`). |
| `framework_eval.example.json` | Example single-file config for `--config`. |
| `compare_results.py` | Compare two `result.json` files side by side. |
| `run_ab.py` | One-shot A/B: evaluate both frameworks and compare. |
| `generate_with_metainfer.py` | Drive MetaInfer to generate the framework (end-to-end step 1). |
| `requirements.ascend.gen-cpp.json` | Fixed requirements (task/model/hardware) for the E2E. |
| `remote/` | Connect to the Ascend A3 / CANNLab host and run the E2E there (`remote.ps1`, `remote_env_check.sh`). |

---

## Fixed parameters (this E2E)

Everything is pinned so the two builds differ **only** in the knowledge base:

| Dimension | Fixed value |
| --- | --- |
| MetaInfer task | `gen-cpp-infer-framework` |
| Agent backend | `opencode` (`METAINFER_AGENT_BACKEND=opencode`) |
| Model | **Qwen3-8B dense**, non-quantized **F16 GGUF** (do NOT use Q8_0 / INT8) |
| Hardware | **Huawei Ascend 910B**, single NPU |
| Accelerator backend | **CANN** (ACL / aclnn / Ascend C) |
| Features | **Paged KV cache + Continuous batching** (single NPU); TP deferred |
| Context | 4096 tokens |
| Iterations | 20 |
| Perf protocol | `perf_target=Throughput`, `perf_reference=vLLM`, `perf_min_ratio=0.5`, `perf_concurrency=16`, 128 in / 128 out tokens |
| Software | CANN toolkit + ops (record the exact version), opencode CLI, Python 3.11 |

Exact requirements: [`requirements.ascend.gen-cpp.json`](requirements.ascend.gen-cpp.json).
`"Ascend 910B"` is a registered `target_hardware` option in
`metainfer/tasks/gen_cpp_infer_framework/form.yaml` (and
`gen_infer_framework_cpp/form.yaml`); its executable profile lives in
`.../orchestrator/hardware_profiles.yaml` (id `ascend-910b-cann`).

---

## Optional features (what exists, what we picked)

`gen-cpp-infer-framework` declares these capabilities in
`orchestrator/capabilities.yaml`:

| Feature | Maturity | Notes |
| --- | --- | --- |
| Paged KV cache | supported | block-based KV; `kv_block_size`, capacity policy |
| Continuous batching | supported | `max_concurrency`; in-flight scheduling |
| Tensor parallelism | supported | `tp_size` **exactly 2** and **F16 GGUF only** (Q8_0 TP unavailable) |
| Speculative decoding | **unavailable** | no contract/acceptance suite; rejected |

Baseline (always on): native C++ build, GGUF loading, model forward, tokenizer,
single-sequence KV cache, OpenAI-compatible HTTP API (streams SSE → TTFT/TPOT).
`paged_kv_cache + continuous_batching` activates the supported combination
contract `paged_kv_with_continuous_batching`.

**Picked: Paged KV cache + Continuous batching; TP deferred.**

- **Why paged + continuous**: vLLM's headline metrics (aggregate throughput, TTFT
  under load) only exist under **concurrency**. Without continuous batching the
  framework serves one request at a time, so "throughput" is just single-stream
  decode rate — not comparable to a batched reference. Paged KV is what makes
  concurrency memory-safe and matches vLLM's default.
- **Why not TP**: it needs **≥2 NPUs** and F16 GGUF; this E2E fixes a single NPU.
  Add it as a later stage on a 2-card host (our F16 choice already satisfies the
  F16-only rule).
- **Why not speculative decoding**: **unavailable** — cannot be generated.

A features=`[]` run is still useful as a quick correctness smoke before the
perf-oriented run.

---

## 0. The two builds

The baseline is a detached worktree of the code-only commit:

```bash
# from the MetaInfer repo root
git worktree add ../MetaInfer-baseline f12c6bd
```

`f12c6bd` = `feat(accelerator): support Ascend NPU as an accelerator backend`
(after the opencode commit `d3f25b1`). It has the opencode backend and the
NPU/CANN code layer, but **no** `notebooks/**/ascend*` docs and no
`WORKFLOW_ASCEND.md`. The `ascend-kb` build is this repo at `HEAD`.

---

## 1. Generate a framework with each build

Use the driver (recommended) — it pins the task, model, hardware and agent
backend, and runs the orchestrator non-interactively:

```bash
python generate_with_metainfer.py \
    --metainfer-root ../MetaInfer-baseline \
    --requirements requirements.ascend.gen-cpp.json \
    --model-path /models/Qwen3-8B/qwen3-8b-f16.gguf \
    --run-dir runs/baseline

python generate_with_metainfer.py \
    --metainfer-root .. \
    --requirements requirements.ascend.gen-cpp.json \
    --model-path /models/Qwen3-8B/qwen3-8b-f16.gguf \
    --run-dir runs/ascend-kb
```

(Add `--dry-run` to preview the resolved command without generating.) Each run
prints the generated `serve.sh` path(s):

```
runs/baseline/workspace/.../serve.sh     # produced by the baseline build
runs/ascend-kb/workspace/.../serve.sh    # produced by the ascend-kb build
```

Alternatively use the WebUI (`METAINFER_AGENT_BACKEND=opencode ./serve.py` in each
checkout) and fill the form with the **fixed parameters** above — the two
submissions must be identical except for the checkout.

Each build produces a generated framework directory containing `serve.sh` and an
OpenAI-compatible HTTP server. Record the two output directories:

```
<baseline-fw>/serve.sh     # produced by the baseline build
<ascend-fw>/serve.sh       # produced by the ascend-kb build
```

---

## 2. Score each framework

Run the evaluator **on the Ascend host** (this is a CLI — there is no GUI button,
but the defaults make it effectively one command).

### One command (all defaults bundled)

```bash
python evaluate_framework.py --launch "bash <fw>/serve.sh"
```

Defaults: endpoint `http://127.0.0.1:8000`, model `qwen3`, bundled `prompts.json`,
boot timeout 900 s (NPU weight loading is slow), correctness threshold 0.8,
output `result.json`. If your framework serves on a different port, add
`--endpoint http://127.0.0.1:<port>`.

### Or drive it entirely from one config file

```bash
cp framework_eval.example.json my_eval.json   # edit launch/endpoint/model/out
python evaluate_framework.py --config my_eval.json
```

`--config` accepts a JSON object with any of the options; **CLI flags override
config values**. This is the "single button" path: keep one config per framework
and run them with no flags.

### A/B run (both frameworks, one command)

```bash
python evaluate_framework.py --launch "bash <baseline-fw>/serve.sh" \
    --framework-name baseline --out baseline_result.json
python evaluate_framework.py --launch "bash <ascend-fw>/serve.sh" \
    --framework-name ascend-kb --out ascend_kb_result.json
```

## 2b. What the harness reports

| Field (in `result.json`) | Meaning |
| --- | --- |
| `boot.ok`, `boot.seconds`, `boot.health_path` | did the framework come up, how fast, on which probe |
| `npu.used_npu`, `npu.max_aicore_pct` | was the NPU actually busy (catches silent CPU fallback) |
| `summary.correct_rate` | fraction of prompts passing sanity + `expect_any` (+ golden) |
| `summary.golden_matched / golden_prompts` | golden agreement (only when `--golden`) |
| `summary.ttft_ms_p50`, `summary.decode_tok_s_mean` | performance |
| `verdict.pass`, `verdict.reasons` | overall pass/fail + explanations |

The verdict fails if boot fails, no prompts ran, or `correct_rate` is below the
threshold. A zero-NPU-utilisation reading is reported as a **warning** in
`verdict.reasons` (the framework likely did not run on the NPU).

## 2c. Config reference

Any of these keys may appear in the `--config` JSON (snake_case or kebab-case):
`launch`, `endpoint`, `model`, `framework_name`, `prompts`, `golden`, `out`,
`workdir`, `boot_timeout`, `request_timeout`, `correct_rate_threshold`.

The harness measures:

| Dimension | How |
| --- | --- |
| **boot** | starts the framework and probes `/health` (or `/v1/models`) |
| **api** | `POST /v1/chat/completions` (stream) returns a well-formed OpenAI response |
| **npu** | samples `npu-smi` AICore% during the run — catches silent **CPU fallback** |
| **correctness** | greedy (temperature=0) output is non-empty/sane and hits a required substring per prompt (`prompts.json`) |
| **performance** | TTFT (ms, p50) and decode throughput (tok/s) |

---

## 3. Compare (A/B) and against vLLM

Each `evaluate_framework.py` run produces TTFT + decode tok/s (on the
correctness prompts) **and** a saturated-concurrency throughput sweep
(`--concurrency`, default `1,4,16`) reporting aggregate tok/s and TTFT/TPOT
percentiles — the same shape as MetaInfer's own perf oracle.

Run the evaluator against the two frameworks **and** a vLLM-Ascend reference
serving the same model:

```bash
python evaluate_framework.py --launch "bash <baseline-fw>/serve.sh" --framework-name baseline    --out baseline_result.json
python evaluate_framework.py --launch "bash <ascend-fw>/serve.sh"   --framework-name ascend-kb   --out ascend_kb_result.json
python evaluate_framework.py --launch "bash <vllm-ascend>/serve.sh" --framework-name vllm-ascend --out vllm_result.json
```

Compare (with the vLLM reference ratios):

```bash
python compare_results.py baseline_result.json ascend_kb_result.json \
    --reference vllm_result.json --min-ratio 0.5 --out comparison.json
```

or in one shot:

```bash
python run_ab.py \
    --baseline-launch  "bash <baseline-fw>/serve.sh" \
    --candidate-launch "bash <ascend-fw>/serve.sh" \
    --reference-launch "bash <vllm-ascend>/serve.sh" \
    --out-dir ab_results
```

The report shows, side by side: boot, `npu_used`, correctness rate, TTFT p50,
decode tok/s, **throughput_tok_s_peak**, per-prompt agreement, and a
**vs-reference** section giving each side's throughput and TTFT ratio vs vLLM
plus whether it meets `--min-ratio` (default 0.5, matching MetaInfer's
`perf_min_ratio`).

The reference is **vLLM-Ascend** (`vllm-ascend`) serving the same Qwen3-8B; its
`serve.sh`/launch command is host-specific — provide it via `--reference-launch`
or `--reference-endpoint`.

### Success criteria (what "the notebooks helped" looks like)

The Ascend notebooks are worth keeping if **the `ascend-kb` framework is at least
as correct and materially better on at least one of**:

1. **Boots and runs on the NPU** (baseline may fall back to CPU or fail to build);
2. **Correctness** ≥ baseline (higher `correct_rate`, no garbage outputs);
3. **Performance** — lower TTFT and/or higher decode tok/s on the same shapes;
4. **Output agreement with a reference** — see below.

A framework that fails boot/NPU on the ascend-kb side is a *worse* outcome and
must be investigated before any perf comparison.

---

## 4. Golden references (objective correctness)

`expect_any` only checks that an answer is *sane*; golden checks that the greedy
continuation **matches the target model**. Golden is **captured, never
hand-written** — using a different model's output as golden would be a false
oracle.

```bash
# 1) capture from a trusted reference for the SAME model + weights.
#    (a) a known-good framework / vLLM-Ascend endpoint:
python capture_golden.py --endpoint http://127.0.0.1:8000 --model qwen3 --out golden.json
#    (b) or local HuggingFace weights (NPU used automatically if torch_npu present):
python capture_golden.py --hf /models/Qwen3-8B --out golden.json

# 2) evaluate with golden (add "golden": "golden.json" to your config, or:)
python evaluate_framework.py --launch "bash <fw>/serve.sh" --golden golden.json
```

Golden matching is normalized (whitespace/case) exact **or** substring, so
trailing differences do not fail a correct framework. The shipped `golden.json`
is an empty template, so it is a **no-op** until you capture.

`capture_golden.py --self-test` validates the capture logic without a model.

---

## 5. Validate the harness without hardware

```bash
python evaluate_framework.py --self-test   # mock OpenAI server; no NPU needed
python capture_golden.py  --self-test      # golden capture logic
python run_ab.py          --self-test      # full A/B pipeline on two mock servers
```

These assert the harness's boot probe, SSE streaming, TTFT/decode timing, judging
and comparison logic are all working.

---

## 6. Notes / limitations

- This evaluates the **generated framework**, not MetaInfer internals. It is
  framework-agnostic: any OpenAI-compatible server works.
- Scoring an LLM framework is fuzzy; the built-in `expect_any` checks are a
  *sanity* gate, not a full correctness proof. Add `golden` continuations or a
  reference endpoint for stronger evidence.
- Absolute times are machine/run specific; only the **A/B ratio** on the same
  host and shapes is meaningful.
- Run each framework on the same NPU set (`ASCEND_RT_VISIBLE_DEVICES`) and, if
  possible, the same warm-up protocol for a fair comparison.
