# HANDOFF — MetaInfer Ascend/NPU adaptation + E2E evaluation

Self-contained brief so **any** session (especially a fresh CANNWork session inside
the NPU dev-space window) can continue without re-deriving context.

## 1. Goal

Adapt the MetaInfer repo to generate a purpose-built LLM inference framework for
**Ascend NPU (CANN)**, and **measure whether the Ascend notebooks improve** the
generated framework (baseline vs knowledge build), including **TTFT/throughput vs
vLLM-Ascend**.

## 2. Repo state (local checkout)

- Repo: `C:\Users\yih11\MetaInfer` (git, `master`). A **baseline worktree** exists
  at `C:\Users\yih11\MetaInfer-baseline` pinned to commit `f12c6bd`.
- Commits added (not yet pushed):
  | commit | content |
  | --- | --- |
  | `d3f25b1` | opencode agent backend |
  | `f12c6bd` | Ascend NPU device-layer code (**baseline** = this) |
  | `eabd6c1` | `gen_cpp_infer_framework` Ascend notebooks |
  | `5c216c6` | `gen_infer_framework_cpp` + `opt_GEMM_kernel` Ascend notebooks |
  | `e4377d9` | `gen_infer_framework` + `opt_kernel` Ascend knowledge |
  | `6af2dfe` | `port_model` + `dcu_kernel_auto_opt` Ascend guidance |
  | `b0590bc` | E2E evaluation harness (`evaluation/ascend_framework_quality/`) |
  | `618f779`,`41a380a` | golden capture, config, throughput + vLLM reference |
  | `c504f04`,`9e08457`,`55ef5cc` | pinned E2E params, generation driver, remote helpers |

- Build the same layout on the NPU host:
  ```bash
  git clone <atomgit-remote> MetaInfer && cd MetaInfer
  git worktree add ../MetaInfer-baseline f12c6bd
  ```

## 3. What was built (code)

- **opencode backend** (`metainfer/orchestrator/subagent_manager.py`): `opencode run
  --format json`, opencode events summed per step; `METAINFER_AGENT_BACKEND=opencode`.
- **Ascend device layer**: npu-smi in `cluster/topology.py`, `orchestrator/gpu_preflight.py`,
  `gen_infer_framework_cpp/orchestrator/{gpu_preflight,hardware_discovery,oracles/gpu}.py`,
  `ASCEND_RT_VISIBLE_DEVICES`, `/dev/davinci*` checks, `ccec/bisheng` toolchain probe.
- **Ascend hardware profile**: `gen_cpp_infer_framework/orchestrator/hardware_profiles.yaml`
  (`ascend-910b-cann`) + CANN build-script rendering (`hardware.py`); form options
  `Ascend 910B` / `CANN / Ascend` added.
- **Ascend notebooks**: platform + operator contracts for the C++ tasks, plus
  GEMM/profiling notes for `opt_GEMM_kernel`.

## 4. E2E evaluation (`evaluation/ascend_framework_quality/`)

Pinned parameters (identical for base vs knowledge build; only the checkout differs):

| Dimension | Value |
| --- | --- |
| Task | `gen-cpp-infer-framework` |
| Agent backend | `opencode` |
| Model | Qwen3-8B dense, **F16 GGUF** (not Q8_0) |
| Hardware | Ascend 910B, single NPU, `CANN` |
| Features | Paged KV cache + Continuous batching (TP deferred) |
| Perf protocol | `perf_target=Throughput`, `perf_reference=vLLM`, `perf_min_ratio=0.5`, `perf_concurrency=16`, 128/128 tokens |

Pipeline:
```bash
python generate_with_metainfer.py --metainfer-root <base|kb> \
    --requirements requirements.ascend.gen-cpp.json \
    --model-path /models/Qwen3-8B/qwen3-8b-f16.gguf --run-dir runs/<name>
python capture_golden.py --hf /models/Qwen3-8B --out golden.json
python evaluate_framework.py --launch "bash <fw>/serve.sh" --framework-name <name> \
    --golden golden.json --out <name>_result.json
python compare_results.py <base>.json <kb>.json --reference <vllm>.json --min-ratio 0.5
```

## 5. NPU host — prerequisites to verify (`remote/remote_env_check.sh`)

- `npu-smi` present (driver loaded) + `/dev/davinci*` accessible
- CANN 9.x sourced (`ASCEND_HOME_PATH`), `ccec`/`bisheng`/`msprof`
- **`opencode` on PATH** with a provider configured (MetaInfer generation needs it)
- Qwen3-8B F16 GGUF model file, and **vLLM-Ascend** for the reference

## 6. Environment findings so far

- The **AtomGit Dev Space `…_cpu…`** connects over SSH (local tunnel 20022, user
  `developer`) but is **CPU-only**: HAS CANN 9.2.0 + `ccec`/`msprof`, but **no
  NPU** (no `npu-smi`, no `/dev/davinci*`, no driver). Do not run NPU tests there.
- A separate **NPU** environment is needed (AtomGit Dev Space "CPU/NPU group" mode;
  NPU members are not directly SSH-connectable by design).

## 7. Known gaps / unverified

- Nothing has been run on real NPU hardware yet.
- Ascend notebooks are `initial-validation`; no fabricated micro-architecture numbers.
- The two C++ task names (`gen-cpp-infer-framework` vs `gen-infer-framework-cpp`)
  both exist; the E2E pins `gen-cpp-infer-framework` (has the system-owned profile).
