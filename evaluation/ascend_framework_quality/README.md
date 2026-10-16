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

Run the evaluator **on the Ascend host**, once per framework:

```bash
python evaluate_framework.py \
    --launch "bash <baseline-fw>/serve.sh" \
    --model qwen3 --framework-name baseline \
    --out baseline_result.json

python evaluate_framework.py \
    --launch "bash <ascend-fw>/serve.sh" \
    --model qwen3 --framework-name ascend-kb \
    --out ascend_kb_result.json
```

(The framework is expected to serve at `http://127.0.0.1:8000`; override with
`--endpoint`. Boot timeout defaults to 900 s because NPU weight loading is slow.)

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

## 4. Optional: correctness against a reference

For a stronger correctness signal, add a `golden` field per prompt in
`prompts.json` (the expected greedy continuation), or point both frameworks at a
reference endpoint (e.g. a HuggingFace/`torch_npu` reference) and compare the
`output_agreement_rate`. Greedy decoding should be near-identical across correct
frameworks on the same model and weights.

---

## 5. Validate the harness without hardware

```bash
python evaluate_framework.py --self-test   # mock OpenAI server; no NPU needed
python run_ab.py --self-test               # full A/B pipeline on two mock servers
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
