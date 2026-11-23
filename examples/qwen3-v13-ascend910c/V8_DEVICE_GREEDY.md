# Iteration 8 performance change: device-side greedy argmax

Status: manual implementation and local validation complete. This iteration is being
closed through the official C_test -> D_review -> E_perf_test -> F_perf_plan pipeline.

## Change

For pure decode ticks where every active row is greedy, the framework now runs
`aclnnArgMax` on the device and copies back only `B` int64 token ids instead of
copying back `B * vocab` FP32 logits and reducing on the host. Prefill steps,
mixed batches, non-greedy sampling, and the single-sequence facade keep the
original full-logit path (`enable_device_greedy=false` where required).

## Evidence

- Fixed 128/128 same-host A/B, c=16 streaming: v7 846.36/849.57/849.66 tok/s;
  v8 867.79/1107.36/1107.65 tok/s. Median +30.3% TPS; ITL 17.23 -> 12.84 ms.
- c=4: 323 -> 365 tok/s; c=1: ~100 -> ~98 tok/s; TTFT ~126 ms unchanged.
- `perf/report.json`: G14 3/3 955.15 tok/s, 0 errors, finish_reason=length.
- Numeric 17/17; evaluate_framework 6/6; G2/G4/G5/G9/G10/G12/G14-G17 pass.
- Pre-existing full-test failures G3/G6/G7/G8/G11/G13 reproduce identically on v7.

## Constraints

Do not change the v2 paged-KV/continuous-batching contract, metadata, or supported
capabilities. The device path must not be used for prefill or mixed batches.
