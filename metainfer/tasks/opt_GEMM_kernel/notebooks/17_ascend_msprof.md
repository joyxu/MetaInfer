# Ascend 910B fixed profiling route (msprof)

The Ascend hardware selection resolves one system-owned build and profile.
Agents do not select tools, construct commands, or provide timing results.

## Frozen build

```text
cmake -S system_build -B ITER_BUILD -G Ninja \
  -DMETAINFER_SUBMISSION_FILE=ITER_BUILD/submission.cmake
cmake --build ITER_BUILD --target \
  metainfer_gemm_candidate metainfer_gemm_harness
```

The generated build freezes the resolved CANN `ccec`/`bisheng`, Release `-O3`,
C++ 17, and the SoC target (`ascend910b`). Resolved paths, versions, flags and
SoC version are recorded in the build manifest.

## Profiling

```bash
msprof --output=./prof --application="<candidate or harness>"
```

Artifacts land under `./prof` (MindStudio Profiler output, per-kernel timing,
AI Core metrics). Keep each run's artifact directory separate.

## What to read

- Cube utilization and top kernels (is the GEMM Cube-bound?);
- Vector utilization (are dequant/epilogue paths dominant?);
- DataCopy / move time (is the shape move-bound?);
- host launch gaps (launch overhead for small-M decode GEMMs).

Always join each target shape with its summed operator time and a correctness
check. A single startup or weight-load trace does not describe steady-state
decode.

## Limits

- Profiling perturbs timing; use it to locate bottlenecks, not as the final
  performance number.
- Absolute microsecond values are machine/run-specific, not portable targets.
- Missing artifacts are an observability gap, not evidence of kernel behavior.
