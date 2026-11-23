# Qwen3-1.7B v13 Reference Engine (Ascend 910C)

This directory is the **reference artifact** produced by MetaInfer's
`gen-cpp-infer-framework` task. It is a model-specific C++17 inference engine,
not a general-purpose runtime.

Use it to see what the RSI loop generates and as the artifact side of the
monitor's evidence chain.

## What it is

- Model: Qwen3-1.7B, F16 GGUF, tied word embeddings
- Hardware: Ascend 910C, CANN 9.2.0, `aclnn`/ACL runtime
- Architecture: H=2048, I=6144, 28 layers, 16 Q heads, 8 KV heads, head_dim=128,
  vocab=151936
- Serving: paged KV cache, continuous batching, OpenAI-compatible HTTP API
- Runtime dependencies: C++17, CMake, CANN libraries, one NPU
- No PyTorch at serving time

The engine loads the GGUF file directly. The architecture is a frozen C++
contract validated against GGUF metadata; a mismatched checkpoint is rejected.
It does not read a PyTorch/ONNX graph and does not train or modify the checkpoint.

## Prerequisites

- Ascend 910C host with the NPU driver and CANN toolkit installed
- `cmake` and a C++17 compiler
- `ccec` on `PATH` (the generated `build.sh` checks it before invoking CMake)
- A Qwen3-1.7B F16 GGUF file

The CMake cache variable `ASCEND_CANN_PACKAGE_PATH` defaults to
`/home/developer/Ascend/ascend-toolkit/latest`. Override it for your host:

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DASCEND_CANN_PACKAGE_PATH=/path/to/Ascend/ascend-toolkit/latest
```

## Build

```bash
cd examples/qwen3-v13-ascend910c
bash build.sh
```

Artifact: `build/metainfer_cpp_server`.

The build links `ascendcl`, `opapi`, `nnopbase`, and `runtime`; it does not link
`libtorch`.

## Run

```bash
bash serve.sh 8000 /path/to/qwen3-1.7b-f16.gguf
```

`serve.sh` starts one foreground process on `127.0.0.1:8000`. The model argument
may be omitted if `MODEL_DIR` is set; a directory must contain exactly one
`.gguf` file.

Minimal checks:

```bash
curl -s http://127.0.0.1:8000/v1/models | python3 -m json.tool

curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3-1.7b",
    "messages": [{"role": "user", "content": "Say hello in one sentence."}],
    "temperature": 0,
    "max_tokens": 32
  }' | python3 -m json.tool
```

Endpoints: `GET /v1/models`, `POST /v1/chat/completions`,
`POST /v1/completions`.

## Where to read the implementation

| Path | What it defines |
|---|---|
| `include/metainfer/qwen3_config.hpp` | Frozen architecture constants and validation |
| `src/model_loader.cpp` | GGUF metadata/tensor validation, weight upload, fused weight packing |
| `src/qwen3_batch_runtime.cpp` | The explicit forward graph and per-layer loop |
| `src/ascend_ops.cpp` | `aclnn` operator wrappers, fused ops, paged KV routes |
| `src/paged_kv.cpp` | Paged KV pool and block tables |
| `src/scheduler.cpp` | Continuous batching and admission |
| `src/openai_api.cpp` | OpenAI-compatible request/response surface |
| `src/main.cpp` | CLI, engine startup, HTTP accept loop |

Important execution facts:

- QKV projection is still three GEMMs at runtime even though the loader packs the
  QKV rows; the fused QKV route is default-off.
- The FFN uses one packed gate/up GEMM plus `aclnnSwiGlu`.
- Attention is a composed paged GQA path, not a single fused flash-attention
  kernel.
- Residual add and RMSNorm use `aclnnAddRmsNorm`; Q/K RoPE uses
  `aclnnRopeWithSinCosCache`.
- v13 added merged K|V paged scatter/gather (`aclnnInplaceIndexCopy` /
  `aclnnIndexSelect`), which is a layout/launch fusion, not arithmetic fusion.

## Tests and performance evidence

The gate harness is `test.sh`. It expects a model path; override the default
when needed:

```bash
MODEL_GGUF=/path/to/qwen3-1.7b-f16.gguf bash test.sh --only G1,G3
```

Reports:

- `V13_PERF.md` - v13 final launch/throughput/attribution report;
- `V10_PERF.md` - earlier fusion and launch-diet measurements;
- `V12_PERF.md` - inherited configuration;
- `V9_PERF.md` - paged KV and continuous-batching baseline;
- `perf/report_e.json`, `perf/report.json`, `perf/report_g20.json` - recorded
  evidence snapshots.

Treat all performance numbers as workload-specific. The exact workload, run
count, warmup, and counter windows are in the corresponding report.

## RSI use

This engine is the artifact under test. To reason about it:

1. Start a real MetaInfer run whose workspace contains this engine.
2. Run the read-only monitor from the repository root:

   ```bash
   PYTHONPATH="$PWD" python3 -m metainfer.overseer.cli \
     --state-dir <run>/state \
     --workspace-dir <run>/workspace \
     --out <run>/monitor
   ```

3. Apply the gate: artifact failure goes back to the inner loop; a repeated
   generator/knowledge failure goes to the meta loop; contract changes stop at
   a human.

Do not treat this reference engine as a supported product or as a template to
copy blindly. It is deliberately specialized to one model and one hardware
profile.
