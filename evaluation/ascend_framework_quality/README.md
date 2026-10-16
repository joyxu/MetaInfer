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

Run each build's WebUI (or orchestrator CLI) and submit the same task, changing
only the checkout:

```bash
# baseline build
cd ../MetaInfer-baseline
METAINFER_AGENT_BACKEND=opencode ./serve.py      # open http://127.0.0.1:8765

# ascend-kb build
cd /path/to/MetaInfer
METAINFER_AGENT_BACKEND=opencode ./serve.py
```

Task settings (must be identical for both):

- Task type: `gen-cpp-infer-framework` (or `gen-infer-framework-cpp`)
- `target_hardware`: `Ascend 910B`
- `accelerator_backend`: `CANN`
- Model: Qwen3-8B (dense)
- Keep the model, features, iteration budget and other fields the same.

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

## 3. Compare (A/B)

```bash
python compare_results.py baseline_result.json ascend_kb_result.json --out comparison.json
```

or, in one shot:

```bash
python run_ab.py \
    --baseline-launch  "bash <baseline-fw>/serve.sh"  --baseline-name  baseline \
    --candidate-launch "bash <ascend-fw>/serve.sh"    --candidate-name ascend-kb \
    --out-dir ab_results
```

The comparison reports, side by side: boot, `npu_used`, correctness rate, TTFT,
decode tok/s, and per-prompt output agreement between the two frameworks.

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
