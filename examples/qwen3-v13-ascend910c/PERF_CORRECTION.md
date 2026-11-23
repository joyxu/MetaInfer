# Perf record correction (iteration 5)

The first E run failed with 27 errors / 137 tok/s due to the paged-KV padding bug.
After fixing `batch_assembler.cpp` (masked padding gather index -> physical slot 0),
C/D/E were re-run. The successful E report is:

- `perf_report.json`: **412.77 tok/s at c=16**, **0 errors**
- c=1 68.15, c=4 211.62, c=16 412.77 (45 mixed short prompts)
- Fixed-length 128/128 manual benchmark: c=1/4/16 = 102.1 / 333.7 / **848.9** tok/s

`perf_plan.md` was generated from the stale first-E numbers (137/27); treat its 137/27
baseline as superseded. The iteration record was corrected to 412.77/0.

---

# Perf record (iteration 9)

Iteration 9 optimizes the **E-like 45-prompt mixed workload with profiling OFF** (the frozen
objective), not the fixed 128/128 G14 point. Both are reported. Full per-candidate A/B in
`V9_PERF.md`; baseline reference in `perf/baseline_v8.json`.

Measured medians on this box (Ascend910_9362 / CANN 9.2.0), profiling OFF, error_rate 0.0 on both:

- **E-like 45-mixed, c=16, unprofiled** (`perf/bench_e.py --runs 3`): baseline 607–611 →
  **630.8 tok/s** (hard floor 600 ✓, +5.1% margin; goal ≥750 NOT reached — see below).
- **Fixed 128/128, c=16** (`perf/bench.py --runs 3`, quick warmup-3): **878.1 tok/s** (G15 floor
  828 ✓, G14 floor 600 ✓). v8's official full-protocol number was 955.15.
- `avg_top_level_ops_per_tick` 781.8 → **718.3** (< 785 ✓). `avg_aclnn_launches_per_tick`
  1221 → **1157.9** (< baseline ✓, robust −63 margin). `avg_forward_ms` 15.30 → **14.41**.
  `device_weight_bytes` unchanged (3441397760); `device_allocation_count` steady-state delta 0.

Why the ≤560 top-level / ≤620 launch / ≥750 E-like targets were not reached: the two big levers the
perf plan relied on are **blocked or counterproductive on this SoC**:

- **P0 fused GQA decode attention (W1)** — route A `aclnnIncreFlashAttentionV4` paged is
  tiling-rejected (`561002`) and a *failed* incre-flash prepare then hangs the calling thread's
  teardown; route B dense incre-flash (V2/V4, null blocktable) launches but the **device kernel never
  completes** (hangs the stream). Route C (all-heads composed) is numerically verified but doubles
  the per-layer KV gather and **regresses fixed 837→762** (below the G15 floor). Serving therefore
  keeps the composed route D (`decode_attention_route=paged_batched_composed_gqa`).
- **P1 fused QKV/gate|up (W2)** — implemented, load-time fused weight buffers (alias views,
  `device_weight_bytes` unchanged), strided consumers probe-verified after fixing the view `storage`
  shape (`561103` NULLPTR was a gappy-view storage bug, not a strided-op rejection). Fusion cuts
  top-level 777→694 as predicted, **but regresses E-like 609→593** (strided-consumer device time
  outweighs the host launch savings) and drops fixed below the G15 floor. It is retained but
  **default-off** (`fused_projection_route=none`; `METAINFER_FUSED_PROJ=both` to opt in for A/B).

The mechanisms that both work and help here are **W3** (one batched `aclnnMaxDim` device argmax,
route `max_dim_2d`, restoring the non-finite guard), **W4** (device greedy on mixed ticks, removing
the `R×V` logits download + host argmax) and **W7** (`aclnnAddRmsNorm` fusing both per-layer
residual+norm pairs — probe-verified **bit-exact** against the incumbent pair, −56 launches/tick,
`fused_residual_norm_route=add_rms_norm_fused`). Together: E-like 609→**630.8** (+3.6%),
fixed 837→**878.1** (+4.9%), top-level 781.8→**718.3**, launches 1221→**1157.9** — all 12 suites,
17 numeric groups, determinism, exact `/v1/models` metadata and clean SIGTERM shutdown green. The
perf-plan host-dispatch model (fewer launches ⇒ faster) held for the *contiguous* W7 fusion but not
for the W2 strided-consumer fusion or the (blocked) fused attention: those traded host launches for
device-side scattered reads or a hung/numerically-wrong kernel.

---

# Perf record (iteration 10 — terminal)

Iteration 10 keeps the frozen objective — the **E-like 45-prompt mixed workload with profiling OFF** —
and adds the measurement substrate that iteration 9 lacked. Full per-candidate A/B, every rejection
with its error code, and the launch-histogram attribution are in **`V10_PERF.md`**; the A/B
denominator is `perf/baseline_v9.json` (the inherited iteration-9 tree, rebuilt unmodified and
re-verified 17/17 before any `src/` edit).

Measured medians on this box (Ascend910_9362 / CANN 9.2.0), profiling OFF, `error_rate 0.0` on both
workloads:

- **E-like 45-mixed, c=16, unprofiled**: 633.02 (iteration-9 tree, re-measured) → **748.01 tok/s**
  (`[743.5, 751.1, 748.0]`; 748.15 median over 10 runs across 2 server lifetimes). Objective ≥660 ✓
  (+13.3 %), hard floor 600 ✓ (+24.7 %).
- **Fixed 128/128, c=16** (report-only floor): 874.86 → **1013.04 tok/s** (G15 floor 828 ✓,
  G14 floor 600 ✓).
- `avg_aclnn_launches_per_tick` 1156.02 → **841.32** (−27.2 %), `avg_top_level_ops_per_tick`
  716.73 → **629.18**, `avg_forward_ms` 14.372 → **12.13**. G18's bounds are tightened to the
  measured values minus 10 % (566 ops / 757 launches) so the diet cannot silently regress.
- `device_weight_bytes` unchanged (3441397760); new `derived_weight_bytes` **14336** (the scaled q
  gammas); `device_allocation_count` steady-state delta 0; `kv_free_blocks` 4096 at idle; RoPE HBM
  268 MB + 42 MB → **2 MB** (both buffers released at init).

**The iteration-9 gap is now a measured quantity, not an assumption.** Iteration 9 reported 525.62
official vs 631.25 in-tree (0.833×) purely because the oracle's framework profile hook instrumented
every tick. That hook is disabled, so `perf/bench_e.py --oracle-mimic` (new, gate **G19**) reproduces
the oracle's own shape — ONE server lifetime, ladder `c=1 → 4 → 16`, `runs_per_level 1`,
`primary_tokens_per_sec` = the c=16 level — and asserts
`primary ≥ 0.95 × G18's E-like median`, publishing the local derate in `perf/report_e_mimic.json`.

Promoted mechanisms (one per measurement, each reversible through a documented env override):
**W1** GQA group collapsed into the M dimension (9→5 launches per decode layer, **bit-identical** to
the incumbent at all three probe configs, +74 tok/s attributed) · **W3** `aclnnSwiGlu` over the
contiguous fused `gate|up` buffer (fp32 in/out, silus the FIRST half == the frozen loader order,
+17 tok/s attributed) · **P1.3** `aclnnRopeWithSinCosCache` (q **and** k in one launch from a 2 MB
cos|sin cache, parity worst_abs 0.000000 vs the rotation-matrix BMMs, +16 tok/s attributed) ·
**C2a/C2b** fp16 softmax output + fp16 PV output (the served `o_proj` input is **bit-identical** to
`cast(incumbent fp32 out)` on 12288/8192/32768 elements; throughput-neutral within the ±1.5 %
server-to-server noise, kept on −55.7 launches/tick) · **P0.5** the 1/sqrt(D) scale folded into a
*derived* fp32 q gamma (parity 0.000000, −30.1 launches/tick) · **C5** one merged K|V cast before
the paged write (byte-identical pools, −29.3 launches/tick).

Rejected with measured reasons (never silently dropped; each is still **reported** live):
**W2 `aclnnAddRmsNormCast`** — the prototype supports only all-fp16 (or all-bf16) `x1/x2/gamma/xOut`
with `y1Out` fp32 + `y2Out` fp16 (EZ1009), i.e. it would convert the fp32 residual stream to fp16,
which `qwen3_operator_contract.md:57` and plan §5.1.4 forbid; iteration 9's bit-exact
`add_rms_norm_fused` stays. **W4 `aclnnQkvRmsNormRopeCache`** — `qkv_size` must be the 4-element
`[Bqkv,Sqkv,Nqkv,Dqkv]` and the only supported `cache_mode` is `"PA_NZ"`, whose `k_cache/v_cache`
layout is the fractal `[BlockNum, Nk*D/16, BlockSize, 16]`, not the frozen BSH pool that
`kv_bytes_per_token_per_rank`, `paged_kv.block_lifecycle` and the `paged_attention` oracle are
defined against; plan W4 unknown #2 therefore rejects it without a pool-layout change.
**P4.2 broadcast prefill mask add** — `aclnnAdd` with an implicit `[1,T,S]` broadcast fails the
stream sync with 507057 and hangs the child in teardown, and the explicit stride-0 expanded view
raises a vector-core `MTE accesses an invalid GM address` exception; both were caught by the forked
child probe and never reached the serving process. **W5/W6/W7/W8** — not attempted inside the
terminal-iteration budget once W4 was rejected and the ladder cleared the objective by 13 %;
`qkv_prologue_route=none`, `paged_kv_gather_route=index_select`, `unified_mixed_ticks=0`,
`graph_route=eager` with all four graph counters 0 are published truthfully.

New discipline that made this possible: **every newly considered op is probed in a forked child**
(`--probe-op=<name>`, `tools/probe_op.sh`, hard watchdog, SIGKILL ⇒ `ok:false`) before the serving
process may launch it, and the serving process forks those children itself before it touches ACL.
All verdicts — including the rejections and their reasons — are published under
`/v1/models … metainfer.child_op_probes`, together with the W0.2 per-op-family `launch_hist`
(`sum(launch_hist) == aclnn_launch_count`, asserted by G7) that turned every "−N launches" claim from
arithmetic into a measurement.
