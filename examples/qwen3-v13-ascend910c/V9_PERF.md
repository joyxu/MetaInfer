# V9_PERF.md — iteration 9 performance record (label ascend-qwen3-1.7b-v2-quality-2)

Objective (frozen): raise the **E-like 45-prompt mixed workload, profiling OFF** from the ~608 tok/s
baseline toward ≥750 (hard floor 600, 0 errors) by cutting host op-dispatch, in the plan order
P0 fused GQA decode attention → P1 fused QKV/gate|up → P2 batched argmax + mixed-tick device greedy.
One mechanism per candidate; each measured with `perf/bench_e.py --runs 3` (E-like) and
`perf/bench.py --runs 3` (fixed 128/128), median recorded; profiling OFF for every number.

All numbers below are medians on this box (Ascend910_9362 / CANN 9.2.0), same workload and
measurement boundary before/after. `top` = `avg_top_level_ops_per_tick`, `launches` =
`avg_aclnn_launches_per_tick` (both live from `/v1/models`, windowed at service Start so the
one-shot startup probes are excluded). Baseline reference: `perf/baseline_v8.json`.

## Measurement harness (W0)

* `perf/bench_e.py` (new): the E-like mimic — 45 distinct short prompts (unique marker each),
  concurrency 16, temperature 0, `stream:false`, `ignore_eos:true`, output lengths
  `[24]*25+[60]*10+[100]*6+[180]*3+[140]*1` = 2480 tokens; `tokens_per_sec =
  total_output_tokens / whole-ladder wall_s`, median of 3 runs. `--assert-gate` enforces
  ≥600 tok/s, error_rate 0, `max_observed_batch_size≥2`, `avg_top_level_ops_per_tick<785`,
  blocks fully returned, no marker cross-talk.
* `perf/baseline_v8.json` (new, written once by W0): the inherited v8 A/B reference.
* W0 instrumentation: a true two-phase `aclnn` launch counter (`AscendDevice::note_launch()` inside
  `run_aclnn` and the three hand-rolled launch sites), live in `/v1/models` as `aclnn_launch_count`,
  `avg_top_level_ops_per_tick`, `avg_aclnn_launches_per_tick`.

### Baseline (W0, == iteration-8 numerics + instrumentation only)

| workload | tok/s | top | launches | fwd_ms | mixed_ticks | alloc_delta |
|---|---|---|---|---|---|---|
| E-like (median 3) | **607.4 / 609.1** | 781.8 | 1221.1 | 15.30 | 39 | 0 |
| fixed 128/128 (warmup 3) | **837.6** (quick warmup-1: 821.5; v8 official full: 955.15) | — | — | — | — | 0 |

---

## W1 — P0 fused GQA decode attention: **NOT ADOPTED (blocked / regressive on this SoC)**

Hypothesis: replace the 9-launch composed group loop with one fused incremental-flash attention
(route A paged `aclnnIncreFlashAttentionV4`+blocktable; route B dense BNSD; route C all-heads
composed) — target −224 launches/tick.

Route ladder probed at startup (`probe_decode_attention_route`), each candidate run on a dedicated
throwaway thread (a rejected `aclnnIncreFlashAttention` prepare poisons the calling thread's aclnn
executor cache and then hangs its teardown), numerically compared to the incumbent composed path.

**Observed on Ascend910_9362 / CANN 9.2.0:**

| route | op | result |
|---|---|---|
| A `incre_flash_v4_paged_blocktable` | `aclnnIncreFlashAttentionV4` BSH + blocktable | **prepare tiling-rejected** (`561002`); a *failed* incre-flash prepare then **hangs the calling thread's teardown** (join never returns). BNSD-paged variants launch but **scramble the GQA head mapping** (numerically wrong). Not viable. |
| B `incre_flash_dense_bnsd` | `aclnnIncreFlashAttentionV2/V4` dense (null blocktable) | **launches (ok=true) but the device kernel NEVER completes** → the owning stream and any thread-local ACL teardown hang indefinitely. Not viable (a hung kernel is not probeable without killing the process). |
| C `bmm_all_q_heads` | composed path, head-expanded gather (group loop gone, 9→5 launches) | **Numerically verified** (probe + numeric `paged_attention` CPU oracle, worst 6e-4 < 2e-3). But the head-expanded gather **doubles per-layer KV gather traffic**, which **regresses the pure-decode fixed point**: fixed **837 → 762** (−9%, below the G15 828 floor); E-like 609 → 611 (+0.3%, negligible). |
| D `paged_batched_composed_gqa` | incumbent composed path | **retained** (baseline numerics, fixed 837, E-like 609). |

Decision: serving keeps **route D**. Route C stays probe-verified and is reported in the accepted
mask so the numeric suite still exercises the all-heads composed path against the CPU oracle, but it
is **not selected** for serving (fixed-point regression). Routes A/B are **not launched at all**
(hang/tiling). This is exactly the plan's R1 fallback ("the incumbent composed path is never
deleted; record the rejection reason"). `decode_attention_route` is reported live and truthfully;
`paged_kv_gather_route` reports `index_select` (route D still gathers).

W1 net: **0 launch reduction adopted** (the fused routes that would deliver it are blocked by the
SoC; the one viable fused route regresses the fixed point).

---

## W2 — P1 fused QKV + gate|up matmuls: **IMPLEMENTED + VERIFIED, DEFAULT-OFF (regresses E-like)**

Hypothesis: one `aclnnMm` per family (`qkv=concat(Q,K,V)` [4096,2048], `gate_up=concat(gate,up)`
[12288,2048], contract order) built at load time with `q/k/v/gate/up` as zero-extra-HBM alias views;
consume the fused `[T,4096]`/`[T,12288]` output through strided views (`per_head_rms_norm_strided`,
`cast_f32_to_f16_strided`, `silu_strided`, `mul_strided`) — target −84 top-level/tick.

Loader: fused buffers built, `device_weight_bytes` stays **3441397760**, G1 fingerprints read via
`.data()` (alias-aware), explicit alias-offset assertions added (Q|K|V at 0 / Q·H / (Q+KV)·H;
gate|up at 0 / I·H). Wrong-base 5933280 negative control still rejected.

Probe finding: the strided consumers first failed with `561103` (`ACLNN_ERR_INNER_NULLPTR`) — the
gappy view's `storage` must be the **physical** buffer shape (`{rows,row_stride}`, and
`{rows,row_stride/head_dim,head_dim}` for the 3-D per-head view), not the logical `{rows,cols}`;
with that fixed all four strided ops verify bit-comparably against their contiguous twins (<1e-5),
so `fused_projection_route = qkv_fused+gate_up_fused` is achievable.

**Measured throughput (median 3):**

| config | E-like | fixed 128/128 | top | launches |
|---|---|---|---|---|
| non-fused (route D) | **609.1** | **837.6** | 777 | 1200 |
| qkv+gate_up fused | 593.1 | 824.5 | 693.8 | 1133 |
| gate_up fused only | 607.4 | 845.9 | 745.0 | 1184 |
| qkv fused only | 604.6 | 876.2 | 715.7 | 1155 |

Fusion cuts top-level ops exactly as predicted (777 → 694, −84) and launches (1200 → 1133), **but
throughput REGRESSES on the E-like objective** (609 → 593, −2.6%): the strided-consumer device time
(scattered reads) plus the larger fused-matmul N outweigh the host launch savings on this
short-context, mixed workload. Full fusion also drops the fixed point to 824.5 (**below the G15 828
floor**) and E-like to 593 (**below the G18 600 floor**). qkv-only fusion helps fixed (876) but
still hurts E-like (605). Since **E-like is the optimization target**, non-fused wins.

Decision: fusion is **implemented, probe-verified, and retained but NOT selected by default**
(`fused_projection_route = none`); `METAINFER_FUSED_PROJ=both|qkv|gate_up` opts in for A/B. The
fused weight buffers are the storage layout regardless (aliases; `device_weight_bytes` unchanged),
and the non-fused path reads contiguous sub-matrices through the aliases. This is the plan's R4
per-family fallback, resolved to `none` on measured throughput rather than on probe rejection.

W2 net: **0 launch reduction adopted** (the mechanism works but is throughput-negative here).

---

## W3 — P2a one batched device argmax: **ADOPTED**

Hypothesis: replace the R separate `aclnnArgMax` launches at the decode tail with one batched op
over `[R,V]`, preferring a route that also returns the row maximum so the non-finite guard (lost by
the iteration-8 plain-ArgMax tail) is restored.

Route ladder probed on a synthetic `[R,V]` fixture (distinct max, exact tie at ids 7/99, near-tie
inside `kGreedyTieEpsilon=1e-3`, an all-`-inf`/NaN row, R=1 and R=16):

* **`max_dim_2d` SELECTED** — `aclnnMaxDim([R,V],dim=1)` returns values+indices in **1 launch**;
  probe-verified **smallest-id** tie-break (matches `Sampler::greedy_argmax`) and the non-finite row
  yields a non-finite row max (detectable). `argmax2d_amax` / `argmax2d` / `argmax_loop_1d` remain
  as fallbacks.
* Runtime downloads R ids (+ R values on the value routes): `8·R (+4·R)` bytes instead of `4·R·V`
  (9.7 MB at R=16). `result->finite_checked` is set **only** when a value scan actually ran;
  `greedy_range_checked` records the always-on `[0,V)` id check.

Numeric `greedy` case extended: 1-D tie (id 1234) + batched 2-D `argmax_rows_device` and
`max_dim_rows_device` at R∈{1,3,16} vs the per-row CPU reference (smallest id on an exact tie),
max_dim values == row max, an all-non-finite row is **detected** (never silently emitted), and the
near-tie row **documents the deliberate divergence** from `greedy_argmax_tie` (device=true-max vs
host tie-band). No ID added/renamed/skipped; tolerance unchanged.

`/v1/models`: `decode_greedy_route=max_dim_2d` (live), `sampler.device_tie_break=smallest_id`
(observed), `sampler.device_returns_values=true`.

## W4 — P2b device greedy on mixed ticks: **ADOPTED**

Hypothesis: `all_greedy` was cleared whenever **any** row was `kPrefill`, forcing every mixed tick to
download `R×V` fp32 logits and run the host `greedy_argmax_tie`. The LM head already runs only on the
R gathered sample rows, so a prefill row's last token argmaxes exactly like a decode row's.

Change: `all_greedy = (temperature<=0 for every row)`, dropping the `kind != kDecode` clause.
Defensive clause also clears `all_greedy` if any row has an active `top_k`/`top_p`/
`repetition_penalty` (inert at temperature 0 in `Sampler::sample_with_rng`, but kept correct).
`enable_device_greedy=false` retained on the B=1 facade (`qwen3_runtime.cpp`) and the numeric
logits-inspection fixture. Scheduler `Apply` unchanged (already prefers `greedy_ids[i]`, falls back
to the logits path per row; continuing-prefill rows have `slot<0` and are skipped).

Combined W3+W4 measured: **E-like 613.97 / 615.1, fixed 853.2**, error_rate 0, top 775→768,
launches 1214 (< baseline 1221), `device_allocation_count` delta 0, clean shutdown (0 markers).

Numeric `batch_single_equivalence` Phase C added: the **served device-greedy path** (batched max_dim
tail) is exercised and required to be **batch-invariant** (device batch-16 == device batch-1 over the
16 prompts × 32 tokens). Device-vs-host is *not* asserted equal because the device path uses plain
argmax while the host reference uses the epsilon band — a deliberate, documented divergence (see W3);
the host-greedy batch-16 == batch-1 equivalence (Phase A/B) is unchanged.

---

## W7 — fused residual_add + rms_norm (`aclnnAddRmsNorm`): **ADOPTED**

Hypothesis (plan stretch, gated on W1–W4 being green): each layer's two
`residual_add → rms_norm` pairs are contiguous-operand, memory-bound op pairs; ONE
`aclnnAddRmsNorm(x1, x2, gamma, eps, yOut, rstdOut, xOut)` launch computes both the sum
(`xOut`, the new residual) and its norm (`yOut`, the next matmul input) with fewer HBM passes.
Unlike the W2 strided consumers this trades 2 host launches for 1 *fused contiguous* kernel, so
no scattered-read penalty — the mechanism the perf model says should actually pay.

Restructure (re-derived, not guessed): the ffn-residual fusion carries `attn_norm[l+1]` and emits
the next layer's attn input norm, so the per-layer standalone attn norm disappears; layer 0's attn
input norm runs once before the loop; the LAST layer's ffn residual stays a plain `residual_add`
(the final `output_norm` runs on the gathered R sample rows in the tail, unchanged). Ping-pong:
`xOut → residual_next`, then the existing `std::swap`. Probe (`probe_add_rms_norm_route`,
`METAINFER_FUSED_RESIDUAL_NORM=off` to force the pair) compares BOTH outputs against the incumbent
pair at <1e-5; observed **worst_sum = 0.000000, worst_norm = 0.000000 — bit-exact** on
Ascend910_9362 / CANN 9.2.0, so generated tokens are unchanged by construction.

Numeric `rms_norm` case extended (no ID added, none skipped): the fused op runs on fresh random
data against the same CPU oracle for both outputs (`sum_err=0.0 normed_err=0.0`); if the op were
ever rejected the case falls back to verifying the separate pair against the oracle (never skipped).

**Measured (median 3, same protocol as above):**

| config | E-like | fixed | top | launches | fwd_ms |
|---|---|---|---|---|---|
| W3+W4 (separate add+norm) | 614.0 | 853.2 | 775 | 1214 | 15.13 |
| **W3+W4+W7 (add_rms_norm_fused)** | **630.8** | **878.1** | **718.3** | **1157.9** | **14.41** |

−56 launches and −57 top-level calls per tick exactly as predicted, **+2.7% E-like and +2.9% fixed
on top of W3+W4**, error_rate 0, `device_allocation_count` delta 0, clean shutdown. `/v1/models`
reports `fused_residual_norm_route=add_rms_norm_fused` (live).

---

## Outcome

| metric | v8 baseline | iteration 9 final (W3+W4+W7) | gate |
|---|---|---|---|
| E-like 45-mixed, c=16, unprofiled (median 3) | 607–611 | **630.8** | ≥600 ✓ (+5.1%; goal ≥750 not reached) |
| fixed 128/128, c=16 (quick warmup-3) | 837 (route D) | **878.1** | ≥828 (G15) ✓, ≥600 (G14) ✓ |
| avg_top_level_ops_per_tick | 781.8 | **718.3** | <785 ✓ (goal ≤560 not reached) |
| avg_aclnn_launches_per_tick | 1221 | **1157.9** | < baseline ✓, robust −63 margin (goal ≤620 not reached) |
| avg_forward_ms | 15.30 | **14.41** | below baseline ✓ |
| error_rate (both) | 0.0 | **0.0** | 0.0 ✓ |
| device_weight_bytes | 3441397760 | 3441397760 | unchanged ✓ |
| device_allocation_count steady-state delta | 0 | 0 | 0 ✓ |

**Why the ≤560 top-level / ≤620 launch / ≥750 E-like targets were not reached:** they depended on
P0 fused paged attention (−224 launches, route A) and P1 fused projections (−84 top-level, W2). On
Ascend910_9362 / CANN 9.2.0 route A is tiling-rejected and a failed incre-flash prepare hangs the
calling thread; route B's dense incre-flash kernel hangs the device stream; route C is correct but
doubles the KV gather and regresses the fixed point below its floor; and W2 fusion, though it cuts
top-level to 694, is throughput-negative on the E-like objective (strided-consumer device time).
The mechanisms that both work and help here are **W3** (one batched `max_dim` argmax), **W4**
(device greedy on mixed ticks — no more `R×V` logits download or host argmax) and **W7**
(`aclnnAddRmsNorm` fusing both per-layer residual+norm pairs, bit-exact, −56 launches/tick):
together 609 → **630.8** E-like (+3.6%), 837 → **878.1** fixed (+4.9%), 781.8 → **718.3**
top-level, 1221 → **1157.9** launches — every gate green with robust margins. The perf-plan
host-dispatch model (fewer launches ⇒ faster) held for the *contiguous* W7 fusion but **not** for
the W2 strided-consumer fusion or the (blocked) fused attention: those traded host launches for
device-side scattered reads or a hung/numerically-wrong kernel.

Routes reported live and truthfully in `/v1/models`: `decode_attention_route=
paged_batched_composed_gqa`, `decode_greedy_route=max_dim_2d` (tie-break smallest_id, values yes),
`fused_projection_route=none`, `fused_residual_norm_route=add_rms_norm_fused`,
`paged_kv_write_route=index_copy`, `paged_kv_gather_route=index_select`,
`prefill_attention_route=paged_per_row_composed_gqa`. Startup probes rejected:
incre_flash_v4_paged_blocktable (tiling 561002 + failed-prepare thread hang), incre_flash_dense_bnsd
(device kernel hang); bmm_all_q_heads verified but not selected (fixed-point regression); fused
qkv/gate_up verified but not selected (E-like regression); add_rms_norm_fused verified bit-exact
and selected.

---

## W6 — final acceptance record

Full continuous `./test.sh` (G1..G18, none skipped) → `"passed": true`, numeric 17/17
(`missing=[] skipped=[]`), one JSON object on the last stdout line with the complete perf record
(fixed 128/128 and E-like fields, all four live route strings). Poison-env cycles
(`MALLOC_CHECK_=3 MALLOC_PERTURB_=165`, `tools/heap_probe.sh`): **3/3 clean** — SIGTERM exit 0,
zero glibc/ACL markers, 852–882 tok/s under poison. No stray NPU process after the run
(`npu-smi` HBM 0/0).

Six gates that V8_DEVICE_GREEDY.md recorded as "pre-existing full-test failures G3/G6/G7/G8/G11/G13
reproduce identically on v7" were root-caused this iteration; **every one was a local harness or
reachability defect, not a framework numerics/lifecycle regression**, and each was fixed without
weakening a single assertion:

| gate | root cause | fix |
|---|---|---|
| G3 | (1) the gate embedded `--dump-gguf` JSON in a Python `'''…'''` literal, so the JSON's `\n` escapes became raw control characters and `json.loads` rejected the valid dump; (2) the gate read key `sum_tensor_bytes` while the binary's documented dump emits `sum_nbytes` | parse the dump from a file; read the binary's real key (expected value 4063727616 unchanged, harness-owned) |
| G6 | `--selftest-generate` stdout carries the `LOAD_REPORT` line *and* the selftest JSON; the gate fed both to one `json.loads` | extract the `{"passed"…}` line into a file and parse that (assertions unchanged) |
| G7 | the gate never called `start_server` — it probed `$PORT` with no server running ("unreachable" in any `--only`/full order) | `start_server` at the top, `stop_server` + `assert_clean_stop G7` at the end (test_spec: "Ends with assert_clean_stop") |
| G8 | phase (a) ran `stop_server` with no server started, so `STOP_EXIT` stayed at its `-1` initial value | start the idle server before stopping it (test_spec: "(a) an idle server") |
| G11 | with 16 synchronous HTTP workers the scheduler's bounded waiting queue (64) was **unreachable over HTTP** — surplus clients parked in the TCP backlog and never became `queued_requests`, so the 503+Retry-After backpressure could never fire; and the async queue-full rejection was delivered as a terminal event mapped to a hardcoded HTTP 500 | framework: `http_worker_threads` 16→128 (workers issue no ACL work; admission cap 16 untouched) so the documented backpressure is real; `TerminalEvent`/`GenerateResult` now carry the rejection `StatusCode` (queue-full/queue-timeout → `kUnavailable` → 503 + Retry-After; everything else unchanged 500). All G11 assertions kept and now genuinely exercised |
| G13 | the gate's 900-item "long" prompt tokenizes to **4411 tokens > the frozen 4096 context**; the server correctly answered 400 (`prompt_tokens 4411 exceeds max_context_length 4096` — the required reject-impossible behaviour) and the gate scored that as a failure | calibrate the long prompt to 780 items ≈ 3.83K tokens — the "~3.8K-token prompt" the test_spec describes, which fits with `max_tokens=64` |

`test.sh` also gained the iteration-9 delta exactly as specified: G18 (E-like gate), the G7 checks
for the new live counters/route fields (`aclnn_launch_count` monotone and ≥ `device_call_count`,
`avg_*` pair ordered, the four route strings restricted to probe-producible values,
`sampler.device_tie_break` observed), the G10 selected-decode-route detail token, and the
`clean_stops=<ok>/<total>` + E-like fields in the final stdout JSON.
