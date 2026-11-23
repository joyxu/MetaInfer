#!/usr/bin/env bash
# MetaInfer iteration 5 local gate harness (V2: Paged KV + Continuous Batching).
#
#   ./test.sh                    run every gate G1..G14 in order
#   ./test.sh --only G1,G3,G7    run a subset
#   ./test.sh --from G9          run G9..G14
#   GATES="G1 G2" ./test.sh      run an explicit list
#
# Hard rules: bounded; stdlib python3 only; never downloads anything; never
# edits build.sh; never launches msprof or any profiler; runs exactly one server
# at a time on a probed-free port; kills it via the saved PID; asserts the port
# is free afterwards; prints exactly ONE JSON object as the last stdout line.
# Every expected value lives here, never read back from the binary's own report.
set -uo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

MODEL_GGUF="${MODEL_GGUF:-/mnt/workspace/models/Qwen3-1.7B/qwen3-1.7b-f16.gguf}"
MODEL_DIR="${MODEL_DIR:-/mnt/workspace/models/Qwen3-1.7B}"
CONC=16
IN_TOK=128
OUT_TOK=128
TEMP=0.0

# Iteration-13 W8: G20 is REDEFINED here.  The iteration-11 test_spec described a
# G20 for the aclnn prepared-executor cache that ALL_GATES / GATES_IMPLEMENTED
# never contained -- a listed-but-unimplemented gate is a silent skip, which this
# harness forbids.  A3 is banned by the iteration-13 directive (iteration 11
# measured the cache as numerically wrong and v12 disabled it), so that G20 is
# WITHDRAWN and G20 is redefined as the new-route parity + launch-diet gate, and
# added to BOTH arrays so it can never be a silent skip again.
ALL_GATES=(G1 G2 G3 G4 G5 G6 G7 G8 G9 G10 G11 G12 G13 G14 G15 G16 G17 G18 G19 G20)
GATES_IMPLEMENTED=(G1 G2 G3 G4 G5 G6 G7 G8 G9 G10 G11 G12 G13 G14 G15 G16 G17 G18 G19 G20)

# ---- expected values owned by the harness (test_spec.md G2/G3/G7) -----------
G2_IDS_V1="cast_fp32_to_fp16 rms_norm per_head_rms_norm rope_neox kv_write prefill_gqa swiglu greedy f16_linear prefill_decode_equivalence weight_fingerprint"
G2_IDS_V2="$G2_IDS_V1 paged_kv_write paged_attention paged_prefill_ragged kv_capacity_contract packed_sequence_isolation batch_single_equivalence"
G2_IDS="$G2_IDS_V2"      # flipped to the full 17-id list when W6 landed

SERVER_PID=""
PORT=""
declare -A GATE_STATUS
declare -A GATE_DETAIL
FAILED_GATE=""
PERF_JSON="{}"
E_PERF_JSON=""
NOTES_EXTRA=""

log() { printf '%s\n' "$*" >&2; }
gate_ok()   { GATE_STATUS[$1]="ok";   GATE_DETAIL[$1]="$2"; log "[gate $1] ok $2"; }
gate_fail() { GATE_STATUS[$1]="FAIL"; GATE_DETAIL[$1]="$2"; log "[gate $1] FAIL $2";
              if [[ -z "$FAILED_GATE" ]]; then FAILED_GATE="$1"; fi; }

free_port() {
  python3 - <<'PY'
import socket
s = socket.socket()
s.bind(("127.0.0.1", 0))
print(s.getsockname()[1])
s.close()
PY
}

port_refuses() {
  python3 - "$1" <<'PY'
import socket, sys
s = socket.socket()
s.settimeout(2)
try:
    s.connect(("127.0.0.1", int(sys.argv[1])))
    s.close()
    print("open")
except OSError:
    print("refused")
PY
}

start_server() {
  stop_server
  PORT="$(free_port)"
  log "[server] starting on port $PORT"
  MODEL_DIR="$MODEL_GGUF" bash serve.sh "$PORT" >"$ROOT/server.stdout.log" 2>"$ROOT/server.stderr.log" &
  SERVER_PID=$!
  for _ in $(seq 1 150); do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      log "[server] process exited during startup"
      return 1
    fi
    if timeout 5 curl -sf -o /dev/null "http://127.0.0.1:$PORT/v1/models" 2>/dev/null; then
      log "[server] ready (pid $SERVER_PID)"
      return 0
    fi
    sleep 2
  done
  log "[server] did not answer /v1/models within 300 s"
  return 1
}

stop_server() {
  [[ -z "$SERVER_PID" ]] && return 0
  local pid="$SERVER_PID"
  SERVER_PID=""
  kill -0 "$pid" 2>/dev/null || return 0
  kill -TERM "$pid" 2>/dev/null
  for _ in $(seq 1 100); do
    kill -0 "$pid" 2>/dev/null || break
    sleep 0.1
  done
  if kill -0 "$pid" 2>/dev/null; then
    log "[server] pid $pid survived SIGTERM for 10 s; escalating"
    kill -9 "$pid" 2>/dev/null
    sleep 1
    STOP_STATUS="timeout"
  else
    STOP_STATUS="term"
  fi
  wait "$pid" 2>/dev/null
  STOP_EXIT=$?
  STOP_LOG_MARKERS=0
  if [[ -f "$ROOT/server.stderr.log" ]]; then
    STOP_LOG_MARKERS="$(grep -cE 'corrupted (size|double-linked list)|malloc\(\)|free\(\): |double free|munmap_chunk|Aborted|SIGSEGV|terminate called|what\(\):|ACL ERROR|EE[0-9]{4}' "$ROOT/server.stderr.log" 2>/dev/null || true)"
  fi
  if [[ "$STOP_STATUS" == "term" && "$STOP_EXIT" -eq 0 && "${STOP_LOG_MARKERS:-1}" -eq 0 ]]; then
    STOP_CLEAN="yes"
  else
    STOP_CLEAN="no"
  fi
  if [[ -n "$PORT" ]]; then
    local st
    st="$(port_refuses "$PORT")"
    if [[ "$st" != "refused" ]]; then
      log "[server] port $PORT is still $st after shutdown"
      PORT_FREE="no"
    else
      PORT_FREE="yes"
    fi
  fi
}
STOP_STATUS=""
STOP_EXIT=-1
STOP_LOG_MARKERS=0
STOP_CLEAN="unknown"
PORT_FREE="unknown"
CLEAN_STOPS_OK=0
CLEAN_STOPS_TOTAL=0

assert_clean_stop() {
  local gate="$1" why="$2"
  CLEAN_STOPS_TOTAL=$((CLEAN_STOPS_TOTAL + 1))
  if [[ "$STOP_CLEAN" != "yes" ]]; then
    gate_fail "$gate" "$why: STOP_STATUS=$STOP_STATUS STOP_EXIT=$STOP_EXIT STOP_LOG_MARKERS=$STOP_LOG_MARKERS"
    return 1
  fi
  CLEAN_STOPS_OK=$((CLEAN_STOPS_OK + 1))
  log "[$gate] clean stop: $why"
  return 0
}

models_json() {
  timeout 10 curl -s "http://127.0.0.1:$PORT/v1/models" 2>/dev/null
}

# ---------------------------------------------------------------------------
# G1 build + binary lifecycle
# ---------------------------------------------------------------------------
gate_G1() {
  local out
  if ! out="$(timeout 1800 bash build.sh 2>&1)"; then
    gate_fail G1 "build.sh failed: $(printf '%s' "$out" | tail -3 | tr '\n' ' ')"
    return 1
  fi
  for b in build/metainfer_cpp_server build/qwen3_numeric_tests; do
    if [[ ! -x "$b" ]]; then gate_fail G1 "$b missing or not executable"; return 1; fi
  done
  local helptext
  helptext="$(timeout 5 ./build/metainfer_cpp_server --help 2>/dev/null)" \
    || { gate_fail G1 "--help did not exit 0"; return 1; }
  # iteration-10 W0.3: the child-process candidate-op probe must be documented
  if ! grep -q -- "--probe-op" <<<"$helptext"; then
    gate_fail G1 "--help does not document --probe-op"; return 1
  fi
  for pname in add_rms_norm_cast swi_glu qkv_rms_norm_rope_cache mm_fp16_out \
               rope_with_sin_cos_cache add_broadcast; do
    if ! grep -q -- "$pname" <<<"$helptext"; then
      gate_fail G1 "--help does not list the probe name $pname"; return 1
    fi
  done
  local ver
  ver="$(timeout 5 ./build/metainfer_cpp_server --version 2>/dev/null)" \
    || { gate_fail G1 "--version did not exit 0"; return 1; }
  [[ -n "$ver" ]] || { gate_fail G1 "--version printed nothing"; return 1; }
  bash serve.sh >/dev/null 2>&1; local e1=$?
  bash serve.sh 99999 >/dev/null 2>&1; local e2=$?
  local e3out e3
  e3out="$(bash serve.sh 18080 /nonexistent.gguf 2>&1)"; e3=$?
  if [[ $e1 -ne 2 || $e2 -ne 2 || $e3 -ne 3 ]]; then
    gate_fail G1 "serve.sh arg exits were $e1/$e2/$e3, expected 2/2/3"; return 1
  fi
  if ! grep -q "/nonexistent.gguf" <<<"$e3out"; then
    gate_fail G1 "serve.sh did not name the missing model path"; return 1
  fi
  gate_ok G1 "build.sh produced both binaries; --help/--version exit 0 without ACL; serve.sh arg errors 2/2/3"
}

# ---------------------------------------------------------------------------
# G2 numeric suite (17 case ids, harness-owned list)
# ---------------------------------------------------------------------------
gate_G2() {
  local rep="$ROOT/build/numeric_report.json"
  if ! timeout 3000 ./build/qwen3_numeric_tests --model "$MODEL_GGUF" --json \
        --report "$rep" >/dev/null 2>"$ROOT/build/numeric.stderr"; then
    gate_fail G2 "qwen3_numeric_tests exited non-zero (see build/numeric.stderr)"
    return 1
  fi
  local out
  out="$(python3 - "$rep" "$G2_IDS" <<'PY'
import json, sys
rep = json.load(open(sys.argv[1]))
expected = sys.argv[2].split()
cases = {c["id"]: c for c in rep.get("cases", [])}
missing, failed, skipped = [], [], []
for cid in expected:
    c = cases.get(cid)
    if c is None:
        missing.append(cid)
    elif not (c.get("passed") is True and c.get("status") == "pass"):
        failed.append(cid + ": " + str(c.get("detail"))[:160])
if rep.get("skipped"):
    skipped = list(rep["skipped"])
bad = []
if missing: bad.append("missing=" + ",".join(missing))
if skipped: bad.append("skipped=" + ",".join(skipped))
if failed: bad.append("failed=" + " | ".join(failed))
print("OK" if not bad else "BAD " + "; ".join(bad))
print("N=%d" % len([c for c in expected if c in cases]))
PY
)"
  if [[ "$(head -1 <<<"$out")" != OK* ]]; then
    gate_fail G2 "$out"; return 1
  fi
  local n="${out##*$'\n'}"
  gate_ok G2 "all $(wc -w <<<"$G2_IDS") harness-owned case ids present with status=pass; $n; missing=[] skipped=[]"
  NUMERIC_CASES="$(wc -w <<<"$G2_IDS")"
}
NUMERIC_CASES=0

# ---------------------------------------------------------------------------
# G3 GGUF load offsets + tensor fingerprints + the wrong-base negative control
# ---------------------------------------------------------------------------
gate_G3() {
  local dump
  dump="$(timeout 120 ./build/metainfer_cpp_server --dump-gguf --model "$MODEL_GGUF" 2>/dev/null)" \
    || { gate_fail G3 "--dump-gguf failed"; return 1; }
  # Feed the dump to python through a FILE: embedding it in a python string
  # literal (the old '''$dump''' heredoc) re-interprets the JSON's \n escapes
  # as raw control characters and json.loads then rejects the perfectly valid
  # dump.  Assertions below are unchanged.
  local dumpf="$ROOT/build/g3_dump.json"
  printf '%s' "$dump" > "$dumpf"
  local out
  out="$(python3 - "$MODEL_GGUF" "$dumpf" <<'PY'
import json, sys
d = json.load(open(sys.argv[2]))
path = sys.argv[1]
import os
size = os.path.getsize(path)
exp = {
  "kv_end": 5933267, "tensor_info_end": 5951573, "data_offset": 5951584,
  "sum_nbytes": 4063727616, "n_tensors": 311, "n_kv": 34, "alignment": 32,
}
bad = []
for k, v in exp.items():
    got = d.get(k)
    if got != v:
        bad.append(f"{k}={got} expected {v}")
if d.get("data_offset", 0) + d.get("sum_nbytes", 0) != size:
    bad.append(f"data_offset+sum != file size {size}")
if size != 4069679200:
    bad.append(f"file size {size} != 4069679200")
print("OK" if not bad else "BAD " + "; ".join(bad))
PY
)"
  if [[ "$out" != OK* ]]; then gate_fail G3 "offsets: $out"; return 1; fi

  # Fingerprints + the mandatory negative control at the wrong base 5933280.
  local fp
  fp="$(timeout 300 ./build/metainfer_cpp_server --selftest-generate --model "$MODEL_GGUF" 2>&1 >/dev/null | grep -E "gate G1|fingerprints" | head -2)"
  if ! grep -q "gate G1 passed" <<<"$fp"; then
    gate_fail G3 "the loader fingerprint gate did not report success: $fp"; return 1
  fi
  if ! grep -q "5933280 rejected" <<<"$fp"; then
    gate_fail G3 "the wrong-base 5933280 negative control was not rejected"; return 1
  fi
  gate_ok G3 "data_offset=5951584 tensor_info_end=5951573 kv_end=5933267 sum=4063727616 n_tensors=311 n_kv=34; data_offset+sum==file size 4069679200; 8 fingerprints match and wrong base 5933280 rejected"
}

# ---------------------------------------------------------------------------
# G4 forward numerics (from the G2 report)
# ---------------------------------------------------------------------------
gate_G4() {
  local rep="$ROOT/build/numeric_report.json"
  [[ -f "$rep" ]] || { gate_fail G4 "no numeric report; run G2 first"; return 1; }
  local out
  out="$(python3 - "$rep" <<'PY'
import json, sys
rep = json.load(open(sys.argv[1]))
cases = {c["id"]: c for c in rep.get("cases", [])}
bad = []
for cid in ("prefill_decode_equivalence", "paged_prefill_ragged"):
    c = cases.get(cid)
    if c is None or not c.get("passed"):
        bad.append(cid + " not passing")
    elif "tol" not in c.get("detail", "") and "atol" not in c.get("detail", ""):
        bad.append(cid + " did not report the tolerance it used")
det = cases.get("prefill_decode_equivalence", {}).get("detail", "")
if "identical" not in det or "finite" not in det:
    bad.append("prefill_decode_equivalence must report identical top-1 and finite logits")
print("OK" if not bad else "BAD " + "; ".join(bad))
PY
)"
  if [[ "$out" != OK* ]]; then gate_fail G4 "$out"; return 1; fi
  gate_ok G4 "prefill_decode_equivalence (atol 1e-2 after the fp16 KV boundary, identical top-1, all finite) and paged_prefill_ragged (chunks 64/128/256 vs one full prefill) both pass"
}

# ---------------------------------------------------------------------------
# G5 tokenizer + chat template (CPU only)
# ---------------------------------------------------------------------------
gate_G5() {
  local out
  out="$(timeout 300 ./build/metainfer_cpp_server --selftest-tokenizer --model "$MODEL_GGUF" 2>/dev/null)" \
    || { gate_fail G5 "--selftest-tokenizer exited non-zero"; return 1; }
  local res
  res="$(python3 - "$ROOT" <<PY
import json
d = json.loads(r"""$out""")
bad = list(d.get("failures", []))[:5]
if not d.get("passed"): bad.append("passed=false")
# The harness owns the expected chat-template bytes (test_spec.md G5).
expected = ("<|fim_prefix|>user\nWhat is the capital of France?<|fim_middle|>\n"
            "<|fim_prefix|>assistant\n<think>\n\n</think>\n\n")
if d.get("chat_prompt") != expected:
    bad.append("chat template bytes " + repr(d.get("chat_prompt")) + " != " + repr(expected))
sys_expected = "<|fim_prefix|>system\nYou are Qwen.<|fim_middle|>\n" + expected
if d.get("chat_prompt_with_system") != sys_expected:
    bad.append("chat template with a system message is not the expected prefix + user block")
if not (10 <= int(d.get("chat_prompt_tokens", 0)) <= 60):
    bad.append("formatted prompt encoded to " + str(d.get("chat_prompt_tokens")) + " tokens")
print("OK" if not bad else "BAD " + "; ".join(bad))
PY
)"
  if [[ "$res" != OK* ]]; then gate_fail G5 "$res"; return 1; fi
  gate_ok G5 "specials 151659/151660/151661, add_bos=false, 8 round-trips incl. quotes/backslash/newline/CJK/emoji, digits 12345 -> 5 tokens, harness-owned byte-exact chat template with the think block, no default system prompt injected, 16-thread concurrent decode identical"
}

# ---------------------------------------------------------------------------
# G6 single-sequence generation (in-process)
# ---------------------------------------------------------------------------
gate_G6() {
  local out
  out="$(timeout 600 ./build/metainfer_cpp_server --selftest-generate --model "$MODEL_GGUF" 2>/dev/null)" \
    || { gate_fail G6 "--selftest-generate exited non-zero"; return 1; }
  # stdout carries the LOAD_REPORT line first and the selftest JSON last; parse
  # the selftest object from a FILE (embedding $out in a python string literal
  # corrupted escapes and fed both lines to json.loads as one blob).
  local outf="$ROOT/build/g6_selftest.json"
  printf '%s\n' "$out" | grep -E '^\{"passed"' | tail -1 > "$outf"
  local res
  res="$(python3 - "$outf" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
bad = []
if not d.get("passed"): bad += d.get("failures", [])[:5]
ids = d.get("france_ids", [])
if not isinstance(ids, list) or len(ids) < 1: bad.append("no generated ids reported")
if d.get("finish_reason") not in ("stop", "length"): bad.append("finish_reason " + str(d.get("finish_reason")))
if d.get("kv_free_blocks") != d.get("kv_total_blocks"): bad.append("kv blocks not fully returned")
print("OK " + str(len(ids)) if not bad else "BAD " + "; ".join(bad))
PY
)"
  if [[ "$res" != OK* ]]; then gate_fail G6 "$res"; return 1; fi
  gate_ok G6 "--selftest-generate: ids in range, finish_reason in {stop,length}, deterministic, input-dependent, no raw special markup, kv_free_blocks==kv_total_blocks and active_sequences==0 afterwards (${res#OK } tokens)"
}

# ---------------------------------------------------------------------------
# G7 HTTP API + live /v1/models evidence (V2 table)
# ---------------------------------------------------------------------------
gate_G7() {
  start_server || { gate_fail G7 "server start failed"; return 1; }
  # The metadata is parsed from a FILE, never embedded in a Python literal: the
  # iteration-10 child_op_probes reasons carry ACL error text whose JSON \n
  # escapes would become raw control characters inside a '''...''' literal
  # (the exact defect that broke iteration-9 G3).
  models_json > "$ROOT/build/g7_models.json" \
    || { gate_fail G7 "/v1/models unreachable"; return 1; }
  if [[ ! -s "$ROOT/build/g7_models.json" ]]; then
    gate_fail G7 "/v1/models returned an empty body"; return 1
  fi
  local out
  out="$(python3 - "$ROOT/build/g7_models.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
bad = []
if d.get("object") != "list": bad.append("object != list")
data = d.get("data") or []
if not data: bad.append("data is empty")
m = data[0] if data else {}
if m.get("object") != "model": bad.append("data[0].object != model")
if m.get("id") != "qwen3-1.7b": bad.append("data[0].id != qwen3-1.7b")
if m.get("owned_by") != "metainfer": bad.append("owned_by != metainfer")
mi = m.get("metainfer") or {}
caps = mi.get("capabilities") or []
for c in ("paged_kv_cache", "continuous_batching"):
    if c not in caps: bad.append("capabilities missing " + c)
for c in ("tensor_parallelism", "speculative_decoding"):
    if c in caps: bad.append("capabilities must not contain " + c)
expect = {
  "max_context_length": 4096, "max_concurrency": 16, "max_active_requests": 16,
  "kv_block_size": 16, "kv_capacity_policy": "full_context_per_request",
  "kv_dtype": "fp16", "max_total_cached_tokens": 65536,
  "guaranteed_full_context_requests": 16, "kv_bytes_per_token_per_rank": 114688,
  "kv_pool_bytes_per_rank": 7516192768, "kv_total_blocks": 4096,
  "num_layers": 28, "hidden_size": 2048, "intermediate_size": 6144,
  "num_attention_heads": 16, "num_key_value_heads": 8, "head_dim": 128,
  "vocab_size": 151936, "tie_word_embeddings": True, "weight_format": "f16_gguf",
  "data_offset": 5951584, "tensor_count": 311, "cann_version": "9.2.0",
}
for k, v in expect.items():
    if mi.get(k) != v: bad.append(f"{k}={mi.get(k)!r} expected {v!r}")
for k in ("max_observed_batch_size", "kv_free_blocks", "kv_high_water_blocks",
          "kv_active_sequences", "max_batched_tokens", "prefill_chunk_tokens",
          "max_queue_size"):
    if not isinstance(mi.get(k), int): bad.append(k + " must be an integer, got " + repr(mi.get(k)))
if mi.get("kv_free_blocks") != 4096: bad.append("kv_free_blocks != 4096 at idle")
# (paged_kv_write_route / paged_kv_gather_route moved into the allowed-value
# table below in iteration 13, so they are no longer string-shaped-only here)
for k in ("prefill_attention_route", "kv_attn_dtype", "soc_version"):
    if not isinstance(mi.get(k), str) or not mi.get(k): bad.append(k + " must be a non-empty string")
# iteration-9 W1: decode_attention_route must be a live probe value
dar = mi.get("decode_attention_route")
if dar not in ("incre_flash_v4_paged_blocktable", "incre_flash_dense_bnsd", "bmm_all_q_heads",
               "paged_batched_composed_gqa"):
    bad.append("decode_attention_route " + repr(dar) + " is not a value the startup probe can produce")
# iteration-9 W3: decode_greedy_route must be a live probe value
dgr = mi.get("decode_greedy_route")
if dgr not in ("max_dim_2d", "argmax2d_amax", "argmax2d", "argmax_loop_1d"):
    bad.append("decode_greedy_route " + repr(dgr) + " is not a value the startup probe can produce")
# iteration-9 W2: fused_projection_route must be a live probe value
fpr = mi.get("fused_projection_route")
if fpr not in ("qkv_fused+gate_up_fused_swiglu", "gate_up_fused_swiglu",
               "qkv_fused+gate_up_fused", "qkv_fused", "gate_up_fused", "none"):
    bad.append("fused_projection_route " + repr(fpr) + " is not a value the startup probe can produce")
# iteration-10 W1: the composed decode attention's launch layout
dag = mi.get("decode_attention_group_layout")
if dag not in ("group_collapsed_m_dim", "per_group_loop"):
    bad.append("decode_attention_group_layout " + repr(dag) + " is not a probe-producible value")
# iteration-10: every new route string must be a value the code can actually emit
for key, allowed in (
    ("rope_route", ("sin_cos_cache_fused", "rotation_matrix_bmm")),
    ("swiglu_route", ("swi_glu_contiguous", "silu_then_mul")),
    ("attention_scale_route", ("folded_into_derived_q_gamma", "separate_mul_scale")),
    ("attention_probs_route", ("softmax_f16_out", "softmax_f32_then_cast")),
    ("attention_out_route", ("pv_matmul_f16_out", "pv_matmul_f32_then_cast")),
    ("kv_write_cast_route", ("merged_kv_cast", "separate_kv_casts")),
    # Iteration-13 A5: head_expanded_single_add is the served value; the
    # broadcast/stride-0 variant stays listed because the code can still emit it
    # (it is permanently probe-rejected on this SoC: 507057 plus a vector-core
    # MTE fault), and per_head_same_shape_adds is the capped-fallback value.
    ("prefill_mask_route", ("head_expanded_single_add", "broadcast_stride0_add",
                            "per_head_same_shape_adds")),
    # Iteration-13 A2: live fp16 fused-output routes.  Both are fp32 today
    # because the forked child probes measured aclnnAddRmsNorm / aclnnSwiGlu /
    # aclnnRmsNorm rejecting an fp32-in/fp16-out prototype combination with
    # 161002 (EZ1009); the fp16 values stay listed because the code can emit
    # them once the in-process bit-identity gate passes.
    ("fused_residual_norm_out_route", ("fp16_y2", "fp32_y2")),
    ("swiglu_out_route", ("fp16_out", "fp32_out")),
    # A2c was not shipped (V13_PERF.md section 3), so only the incumbent value
    # can appear; the fp16 value stays listed because the code can emit it.
    ("rope_out_route", ("qk_f16_out", "fp32_out")),
    # Iteration-13 A4: merged K|V scatter/gather over the layer-interleaved pool.
    ("paged_kv_write_route", ("merged_index_copy_adjacent", "index_copy", "memcpy_rows",
                              "unresolved")),
    ("paged_kv_gather_route", ("merged_index_select", "index_select",
                               "unused_paged_blocktable_fused_attention")),
    ("op_cache_route", ("eager",)),
    ("graph_route", ("eager",)),
):
    v = mi.get(key)
    if v not in allowed:
        bad.append(key + " " + repr(v) + " is not a probe-producible value")
# iteration-10 W0.2: the per-op-family histogram must account for EVERY launch
lh = mi.get("launch_hist")
if not isinstance(lh, dict) or not lh:
    bad.append("launch_hist missing or empty")
else:
    for k, v in lh.items():
        if not isinstance(v, int) or v < 0:
            bad.append("launch_hist[" + k + "] is not an int >= 0")
    if sum(lh.values()) != mi.get("launch_hist_sum"):
        bad.append("sum(launch_hist) != launch_hist_sum")
    lhs = mi.get("launch_hist_sum")
    if not isinstance(lhs, int) or lhs <= 0:
        bad.append("launch_hist_sum must be an int > 0")
arc = mi.get("avg_rows_per_call")
if not isinstance(arc, (int, float)) or isinstance(arc, bool) or not (0 < arc <= 16):
    bad.append("avg_rows_per_call " + repr(arc) + " is not a number in (0, 16]")
for k in ("sub_batch_calls", "mixed_batch_calls", "model_forward_calls"):
    v = mi.get(k)
    if not isinstance(v, int) or v < 0:
        bad.append(k + " must be an int >= 0, got " + repr(v))
# iteration-10 W9: shape warm-up evidence
sw = mi.get("shape_warmup")
if not isinstance(sw, dict) or "enabled" not in sw or "elapsed_ms" not in sw \
        or "workspace_grow_count_after" not in sw or "shapes" not in sw:
    bad.append("shape_warmup object missing required keys")
elif sw.get("workspace_grow_count_after") != 0:
    bad.append("shape_warmup.workspace_grow_count_after != 0")
# iteration-10 P0.5: the derived gamma is reported SEPARATELY from the frozen
# loaded-weight total.
if mi.get("device_weight_bytes") != 3441397760:
    bad.append("device_weight_bytes " + repr(mi.get("device_weight_bytes")) + " != 3441397760")
dwb = mi.get("derived_weight_bytes")
if not isinstance(dwb, int) or dwb != 28 * 128 * 4:
    bad.append("derived_weight_bytes " + repr(dwb) + " != 14336 (28 layers x 128 fp32)")
# iteration-10: the rejected / not-landed candidates are still reported live
if mi.get("qkv_prologue_route") not in ("none", "fused_qkv_separate_ops",
                                        "fused_qkv_norm_rope_cache"):
    bad.append("qkv_prologue_route " + repr(mi.get("qkv_prologue_route")) + " is not producible")
if mi.get("graph_route") not in ("eager", "aclgraph_decode"):
    bad.append("graph_route " + repr(mi.get("graph_route")) + " is not producible")
for k in ("graph_captures", "graph_replays", "graph_evictions", "graph_fallbacks",
          "unified_mixed_ticks", "runner_max_batch_sequences", "http_worker_threads"):
    v = mi.get(k)
    if not isinstance(v, int) or isinstance(v, bool) or v < 0:
        bad.append(k + " must be an int >= 0, got " + repr(v))
if mi.get("graph_route") == "eager" and mi.get("graph_captures") != 0:
    bad.append("graph_route=eager but graph_captures != 0")
if not isinstance(mi.get("shape_warmup"), dict) \
        or not isinstance(mi["shape_warmup"].get("enabled"), bool):
    bad.append("shape_warmup.enabled must be a boolean")
alht = mi.get("avg_launch_hist_per_tick")
if not isinstance(alht, dict) or set(alht.keys()) != set((lh or {}).keys()):
    bad.append("avg_launch_hist_per_tick key set != launch_hist key set")
# iteration-10 W0.3: the forked child-op verdicts must be present and honest
cp = mi.get("child_op_probes")
if not isinstance(cp, dict) or not cp:
    bad.append("child_op_probes missing")
else:
    for name, verdict in cp.items():
        if not isinstance(verdict, dict) or "ok" not in verdict or "reason" not in verdict:
            bad.append("child_op_probes[" + name + "] lacks ok/reason")
        if verdict.get("ok") is True and not verdict.get("reason"):
            bad.append("child_op_probes[" + name + "] claims ok without a reason")
    # a rejected candidate must never appear as a selected route
    if cp.get("swi_glu", {}).get("ok") is not True and mi.get("swiglu_route") == "swi_glu_contiguous":
        bad.append("swiglu_route claims swi_glu_contiguous but the child probe rejected it")
    if cp.get("rope_with_sin_cos_cache", {}).get("ok") is not True \
            and mi.get("rope_route") == "sin_cos_cache_fused":
        bad.append("rope_route claims sin_cos_cache_fused but the child probe rejected it")
    if cp.get("softmax_f16_out", {}).get("ok") is not True \
            and mi.get("attention_probs_route") == "softmax_f16_out":
        bad.append("attention_probs_route claims softmax_f16_out but the child probe rejected it")
    if cp.get("bmm_f16_out", {}).get("ok") is not True \
            and mi.get("attention_out_route") == "pv_matmul_f16_out":
        bad.append("attention_out_route claims pv_matmul_f16_out but the child probe rejected it")
    if cp.get("add_broadcast", {}).get("ok") is not True \
            and mi.get("prefill_mask_route") == "broadcast_stride0_add":
        bad.append("prefill_mask_route claims broadcast_stride0_add but the child probe rejected it")
# Iteration-13 A5: the head-expanded route must actually have been USED, and the
# two usage counters are published, so the route string cannot be a bare claim.
if mi.get("prefill_mask_route") == "head_expanded_single_add":
    if not isinstance(mi.get("prefill_mask_expanded_calls"), int) or \
            mi.get("prefill_mask_expanded_calls") <= 0:
        bad.append("prefill_mask_route claims head_expanded_single_add but "
                   "prefill_mask_expanded_calls is " +
                   repr(mi.get("prefill_mask_expanded_calls")))
# Iteration-13 A4: a merged route requires the interleaved-pool precondition.
if str(mi.get("paged_kv_write_route", "")).startswith("merged_") or \
        str(mi.get("paged_kv_gather_route", "")).startswith("merged_"):
    if mi.get("paged_kv_merged_planes_adjacent") != "true":
        bad.append("a merged paged-KV route is served but the pool planes are not adjacent")
    if mi.get("kv_allocation_count") != 1:
        bad.append("a merged paged-KV route is served but kv_allocation_count != 1 "
                   "(the pool must be ONE layer-interleaved allocation)")
# A3 stays disabled this iteration: op_cache_route must be eager.
if mi.get("op_cache_route") != "eager":
    bad.append("op_cache_route must stay 'eager' (the A3 prepared-executor cache is banned: "
               "iteration 11 measured it numerically wrong), got " + repr(mi.get("op_cache_route")))
# Iteration-13 A1-lite: the attribution keys must all be present JSON numbers.
for k in ("avg_prepare_ms", "avg_launch_submit_ms", "avg_dispatch_glue_ms",
          "avg_sync_stream_ms", "avg_d2h_ms", "avg_sample_host_ms"):
    if not isinstance(mi.get(k), (int, float)) or isinstance(mi.get(k), bool):
        bad.append(k + " must be a JSON number, got " + repr(mi.get(k)))
# iteration-9 W7: fused_residual_norm_route must be a live probe value
frn = mi.get("fused_residual_norm_route")
if frn not in ("add_rms_norm_fused", "separate_add_then_norm"):
    bad.append("fused_residual_norm_route " + repr(frn) + " is not a value the startup probe can produce")
# iteration-9 W3: sampler.device_tie_break is the probe-OBSERVED tie-break
smp0 = mi.get("sampler") or {}
if smp0.get("device_tie_break") not in ("smallest_id", "largest_id", "unknown"):
    bad.append("sampler.device_tie_break " + repr(smp0.get("device_tie_break")) + " is not an observed value")
# iteration-9 W0: live host-dispatch counters
lc = mi.get("aclnn_launch_count")
if not isinstance(lc, int) or lc <= 0: bad.append("aclnn_launch_count must be an int > 0, got " + repr(lc))
dcc = mi.get("device_call_count")
if isinstance(lc, int) and isinstance(dcc, int) and lc < dcc:
    bad.append(f"aclnn_launch_count {lc} < device_call_count {dcc}")
for k in ("avg_top_level_ops_per_tick", "avg_aclnn_launches_per_tick"):
    v = mi.get(k)
    if not isinstance(v, (int, float)) or isinstance(v, bool) or not (v > 0):
        bad.append(k + " must be a number > 0, got " + repr(v))
ao, al = mi.get("avg_top_level_ops_per_tick"), mi.get("avg_aclnn_launches_per_tick")
if isinstance(ao, (int, float)) and isinstance(al, (int, float)) and al < ao:
    bad.append(f"avg_aclnn_launches_per_tick {al} < avg_top_level_ops_per_tick {ao}")
smp = mi.get("sampler") or {}
if abs(float(smp.get("greedy_tie_epsilon", 0)) - 0.001) > 1e-9:
    bad.append("sampler.greedy_tie_epsilon != 0.001")
forbidden = ("tp_size", "world_size", "rank", "device_ids", "weight_sharding",
             "collective_backend", "kv_bytes", "attention_route")
for k in forbidden:
    if k in mi: bad.append("forbidden field present: " + k)
if not isinstance(mi.get("max_observed_batch_size"), int):
    bad.append("max_observed_batch_size missing")
print("OK" if not bad else "BAD " + "; ".join(bad[:8]))
PY
)"
  if [[ "$out" != OK* ]]; then gate_fail G7 "metadata: $out"; return 1; fi

  # /v1/models must not trigger generation.
  local a b
  a="$(models_json | python3 -c 'import json,sys; m=json.load(sys.stdin)["data"][0]["metainfer"]; print(m["scheduled_tokens"], m["model_batch_calls"], m["aclnn_launch_count"])')"
  sleep 1
  b="$(models_json | python3 -c 'import json,sys; m=json.load(sys.stdin)["data"][0]["metainfer"]; print(m["scheduled_tokens"], m["model_batch_calls"], m["aclnn_launch_count"])')"
  if [[ "$(echo "$a" | cut -d' ' -f1-2)" != "$(echo "$b" | cut -d' ' -f1-2)" ]]; then
    gate_fail G7 "/v1/models moved scheduled_tokens/model_batch_calls ($a -> $b)"; return 1
  fi
  if [[ "$(echo "$b" | cut -d' ' -f3)" -lt "$(echo "$a" | cut -d' ' -f3)" ]]; then
    gate_fail G7 "aclnn_launch_count decreased across two reads ($a -> $b)"; return 1
  fi

  local res
  res="$(python3 - "$PORT" <<'PY'
import json, sys, urllib.request, urllib.error
port = sys.argv[1]
base = f"http://127.0.0.1:{port}"
bad = []
def post(path, payload, expect=200, raw=False):
    data = json.dumps(payload).encode() if payload is not None else b""
    req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            body = r.read().decode()
            return r.status, body, dict(r.headers)
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(), dict(e.headers)

france = {"model": "default", "messages": [{"role": "user", "content": "What is the capital of France?"}],
          "max_tokens": 32, "temperature": 0.0, "stream": False}
st, body, _ = post("/v1/chat/completions", france)
if st != 200: bad.append(f"chat status {st}")
else:
    d = json.loads(body)
    if d.get("object") != "chat.completion": bad.append("object != chat.completion")
    if not d.get("id"): bad.append("empty id")
    ch = (d.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    c = msg.get("content")
    if not isinstance(c, str) or not c.strip(): bad.append("choices[0].message.content is not a non-empty string")
    if msg.get("role") != "assistant": bad.append("message.role != assistant")
    if ch.get("finish_reason") not in ("stop", "length"): bad.append("finish_reason " + str(ch.get("finish_reason")))
    u = d.get("usage") or {}
    if not (u.get("prompt_tokens", 0) > 0 and u.get("completion_tokens", 0) > 0): bad.append("usage counters not positive")
    if u.get("total_tokens") != u.get("prompt_tokens", -1) + u.get("completion_tokens", -2): bad.append("total_tokens mismatch")
    if "paris" not in c.lower(): bad.append("content does not mention paris: " + repr(c[:80]))
    first = c

st, body, _ = post("/v1/chat/completions", dict(france, model="probe"))
if st != 200: bad.append(f"model alias probe status {st}")
elif json.loads(body)["choices"][0]["message"]["content"] != first: bad.append("model alias changed the output")

st, body, _ = post("/v1/chat/completions", france)
if st != 200 or json.loads(body)["choices"][0]["message"]["content"] != first:
    bad.append("temperature=0 is not deterministic")

st, body, _ = post("/v1/chat/completions", dict(france, messages=[{"role": "user", "content": "List three prime numbers."}]))
if st != 200: bad.append("second prompt status " + str(st))
elif json.loads(body)["choices"][0]["message"]["content"] == first: bad.append("output is not input-dependent")

st, body, _ = post("/v1/chat/completions", dict(france, messages=[{"role": "system", "content": "Answer in one word."},
                                                                   {"role": "user", "content": "Capital of Japan?"}]))
if st != 200 or not json.loads(body)["choices"][0]["message"]["content"].strip():
    bad.append("optional system message failed: " + str(st))

# streaming
sreq = dict(france, stream=True, stream_options={"include_usage": True})
data = json.dumps(sreq).encode()
req = urllib.request.Request(base + "/v1/chat/completions", data=data, headers={"Content-Type": "application/json"})
try:
    with urllib.request.urlopen(req, timeout=180) as r:
        ctype = r.headers.get("Content-Type", "")
        frames, text, done = 0, "", False
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"): continue
            p = line[5:].strip()
            if p == "[DONE]": done = True; break
            frames += 1
            o = json.loads(p)
            for chx in o.get("choices", []):
                dl = (chx.get("delta") or {}).get("content")
                if dl: text += dl
    if "text/event-stream" not in ctype: bad.append("stream content-type " + ctype)
    if frames < 2: bad.append("only %d SSE data frames" % frames)
    if not done: bad.append("SSE stream was not terminated by data: [DONE]")
    if text != first: bad.append("streamed text != non-streaming text")
except Exception as e:
    bad.append("stream request failed: " + repr(e))

# error matrix
for payload, code, why in [
    (None, 400, "malformed"),
    ({"model": "default", "messages": [], "max_tokens": 8}, 400, "empty messages"),
    ({"model": "default", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 0}, 400, "max_tokens 0"),
    ({"model": "default", "messages": [{"role": "user", "content": 5}], "max_tokens": 8}, 400, "non-string content"),
    ({"model": "default", "messages": [{"role": "user", "content": "x " * 3000}], "max_tokens": 4096}, 400, "prompt+max_tokens>4096"),
]:
    if payload is None:
        req = urllib.request.Request(base + "/v1/chat/completions", data=b"{not json",
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r: st2, b2 = r.status, r.read().decode()
        except urllib.error.HTTPError as e: st2, b2 = e.code, e.read().decode()
    else:
        st2, b2, _ = post("/v1/chat/completions", payload)
    if st2 != code: bad.append(f"{why}: status {st2} expected {code}")
    else:
        try:
            if "error" not in json.loads(b2) or "message" not in json.loads(b2)["error"]:
                bad.append(why + ": error body lacks error.message")
        except Exception: bad.append(why + ": error body is not JSON")

req = urllib.request.Request(base + "/v1/chat/completions")
try:
    with urllib.request.urlopen(req, timeout=30) as r: st2 = r.status
except urllib.error.HTTPError as e: st2 = e.code
if st2 != 405: bad.append("GET /v1/chat/completions status " + str(st2))
req = urllib.request.Request(base + "/nope")
try:
    with urllib.request.urlopen(req, timeout=30) as r: st2 = r.status
except urllib.error.HTTPError as e: st2 = e.code
if st2 != 404: bad.append("GET /nope status " + str(st2))

st, body, _ = post("/v1/completions", {"model": "default", "prompt": "The capital of France is",
                                       "max_tokens": 16, "temperature": 0.0})
if st != 200: bad.append("completions status " + str(st))
elif not (json.loads(body)["choices"][0].get("text") or "").strip(): bad.append("completions text empty")

# adversarial content must survive JSON escaping
st, body, _ = post("/v1/chat/completions", {"model": "default",
    "messages": [{"role": "user", "content": 'Repeat exactly: quotes " backslash \\ newline\n tab\tend'}],
    "max_tokens": 24, "temperature": 0.0})
if st != 200: bad.append("adversarial prompt status " + str(st))
else:
    try: json.loads(body)
    except Exception: bad.append("adversarial response is not valid JSON")

print("OK" if not bad else "BAD " + "; ".join(bad[:8]))
PY
)"
  if [[ "$res" != OK* ]]; then gate_fail G7 "$res"; return 1; fi
  stop_server
  assert_clean_stop G7 "HTTP API + metadata workload" || return 1
  gate_ok G7 "V2 metadata table field-by-field (capabilities, all 5 advisory capacity fields, live max_observed_batch_size, routes, sampler epsilon), no forbidden TP/speculative/V1 fields, /v1/models does not generate, chat+alias+determinism+input-dependence+system message, real SSE with [DONE], error matrix 400/405/404 with error.message, /v1/completions, JSON escaping"
}

# ---------------------------------------------------------------------------
# G8 bounded shutdown
# ---------------------------------------------------------------------------
gate_G8() {
  local detail=""
  # (a) idle server blocked in accept()
  start_server || { gate_fail G8 "server start failed for the idle case"; return 1; }
  stop_server
  if [[ "$STOP_STATUS" == "timeout" ]]; then gate_fail G8 "idle server needed SIGKILL"; return 1; fi
  if [[ "$STOP_EXIT" -ne 0 ]]; then gate_fail G8 "idle server exit status $STOP_EXIT != 0"; return 1; fi
  if [[ "$PORT_FREE" != "yes" ]]; then gate_fail G8 "port not released after idle shutdown"; return 1; fi
  assert_clean_stop G8 "idle server shutdown" || return 1
  detail="idle:exit0"

  # (c) 16 in flight + 8 queued, then SIGTERM
  start_server || { gate_fail G8 "server did not restart for the load shutdown case"; return 1; }
  python3 - "$PORT" <<'PY' &
import json, sys, threading, urllib.request
port = sys.argv[1]
def go(i):
    body = json.dumps({"model": "default", "messages": [{"role": "user",
        "content": f"agent {i}: count upwards from {i} separated by commas for a long time"}],
        "max_tokens": 96, "temperature": 0.0, "ignore_eos": True}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r: r.read()
    except Exception: pass
ts = [threading.Thread(target=go, args=(i,)) for i in range(24)]
for t in ts: t.start()
for t in ts: t.join()
PY
  local loader=$!
  sleep 3
  local t0=$SECONDS
  stop_server
  wait "$loader" 2>/dev/null
  local elapsed=$((SECONDS - t0))
  if [[ "$STOP_STATUS" != "term" ]]; then
    gate_fail G8 "server with 16 in flight + 8 queued survived SIGTERM for 10 s"
    return 1
  fi
  if [[ "$STOP_EXIT" -ne 0 ]]; then gate_fail G8 "loaded shutdown exit status $STOP_EXIT != 0"; return 1; fi
  if [[ "$PORT_FREE" != "yes" ]]; then gate_fail G8 "port not released after loaded shutdown"; return 1; fi
  if ! grep -q "scheduler thread joined" "$ROOT/server.stderr.log"; then
    gate_fail G8 "shutdown log does not show the scheduler thread was joined"; return 1
  fi
  if grep -qiE "\bmock\b|fallback mode|echo mode" "$ROOT/server.stderr.log"; then
    gate_fail G8 "shutdown log mentions a mock/fallback marker"; return 1
  fi
  assert_clean_stop G8 "loaded shutdown (16 in flight + 8 queued)" || return 1
  gate_ok G8 "SIGTERM exits 0 within ${elapsed}s (<=10) from idle and from 16-in-flight+8-queued; port released; scheduler thread joined; no terminate/segfault/ACL error/mock markers"
}

# ---------------------------------------------------------------------------
# G9 paged KV block lifecycle
# ---------------------------------------------------------------------------
gate_G9() {
  local out
  out="$(timeout 900 ./build/metainfer_cpp_server --selftest-paged-kv --model "$MODEL_GGUF" 2>/dev/null)" \
    || { gate_fail G9 "--selftest-paged-kv exited non-zero"; return 1; }
  local res
  res="$(python3 - <<PY
import json
d = json.loads('''$out''')
bad = list(d.get("failures", []))[:6]
if not d.get("passed"): bad.append("passed=false")
if d.get("config.block_size_tokens") != "16": bad.append("block size " + str(d.get("config.block_size_tokens")))
if d.get("config.kv_dtype") != "fp16": bad.append("kv dtype " + str(d.get("config.kv_dtype")))
print("OK" if not bad else "BAD " + "; ".join(bad))
PY
)"
  if [[ "$res" != OK* ]]; then gate_fail G9 "allocator matrix: $res"; return 1; fi

  start_server || { gate_fail G9 "server restart failed"; return 1; }
  res="$(python3 - "$PORT" <<'PY'
import json, sys, threading, urllib.request
port = sys.argv[1]
base = f"http://127.0.0.1:{port}"
def meta():
    with urllib.request.urlopen(base + "/v1/models", timeout=30) as r:
        return json.loads(r.read().decode())["data"][0]["metainfer"]
long_text = " ".join(f"tok{j}" for j in range(480))
def go(i, res):
    body = json.dumps({"model": "default", "messages": [{"role": "user",
        "content": f"{long_text} agent {i}: summarise the above in detail"}],
        "max_tokens": 32, "temperature": 0.0, "ignore_eos": True}).encode()
    req = urllib.request.Request(base + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            res[i] = json.loads(r.read().decode())
    except Exception as e:
        res[i] = {"error": repr(e)}
m0 = meta()
alloc0 = m0["device_allocation_count"]
bad = []
# sequentially
seq = [None, None]
for i in range(2): go(i, seq)
for i, r in enumerate(seq):
    if not r or "error" in r or not (r["choices"][0]["message"]["content"] or "").strip():
        bad.append(f"sequential long request {i} failed: {r}")
m1 = meta()
if m1["kv_free_blocks"] != m1["kv_total_blocks"]: bad.append(f"free {m1['kv_free_blocks']} != total {m1['kv_total_blocks']} after sequential")
# concurrently with 14 short ones
res = [None] * 16
ts = [threading.Thread(target=go, args=(i, res)) for i in range(16)]
for t in ts: t.start()
for t in ts: t.join()
for i, r in enumerate(res):
    if not r or "error" in r or not (r["choices"][0]["message"]["content"] or "").strip():
        bad.append(f"concurrent request {i} failed")
m2 = meta()
if m2["kv_free_blocks"] != 4096: bad.append("kv_free_blocks " + str(m2["kv_free_blocks"]) + " != 4096 after the concurrent burst")
if m2["kv_active_sequences"] != 0: bad.append("kv_active_sequences " + str(m2["kv_active_sequences"]))
if m2["kv_high_water_blocks"] < 256: bad.append("kv_high_water_blocks " + str(m2["kv_high_water_blocks"]) + " < 256")
if m2["device_allocation_count"] != alloc0: bad.append("device allocations grew " + str(alloc0) + " -> " + str(m2["device_allocation_count"]))
prompts = [r["choices"][0]["message"]["content"] for r in res[:2]]
if prompts[0] == prompts[1]: bad.append("the two long requests returned identical text")
print("OK hw=%d alloc=%d" % (m2["kv_high_water_blocks"], m2["device_allocation_count"]) if not bad else "BAD " + "; ".join(bad[:6]))
PY
)"
  if [[ "$res" != OK* ]]; then gate_fail G9 "$res"; return 1; fi
  stop_server
  assert_clean_stop G9 "paged KV lifecycle workload" || return 1
  gate_ok G9 "allocator transaction matrix (--selftest-paged-kv) plus two ~2K-token requests sequentially and concurrently with 14 short ones: kv_free_blocks==kv_total_blocks==4096, kv_active_sequences==0, ${res#OK } blocks high water, allocation counter flat"
}

# ---------------------------------------------------------------------------
# G10 paged attention numerics (from the G2 report)
# ---------------------------------------------------------------------------
gate_G10() {
  local rep="$ROOT/build/numeric_report.json"
  [[ -f "$rep" ]] || { gate_fail G10 "no numeric report; run G2 first"; return 1; }
  local out
  out="$(python3 - "$rep" <<'PY'
import json, sys
rep = json.load(open(sys.argv[1]))
cases = {c["id"]: c for c in rep.get("cases", [])}
bad = []
for cid in ("paged_kv_write", "paged_attention", "paged_prefill_ragged"):
    c = cases.get(cid)
    if c is None or not c.get("passed"): bad.append(cid + " not passing")
det = cases.get("paged_attention", {}).get("detail", "")
for token in ("15,16,17", "0,15,16,17", "shuffled", "GQA", "ragged prefill", "fp16-kv", "fp32-kv"):
    if token not in det: bad.append("paged_attention detail lacks evidence of " + token)
dar = rep.get("routes", {}).get("decode_attention_route", "")
if dar in ("incre_flash_v4_paged_blocktable", "incre_flash_dense_bnsd", "bmm_all_q_heads",
           "paged_batched_composed_gqa"):
    if ("[" + dar + "]") not in det:
        bad.append("paged_attention detail does not name the selected decode route " + dar)
else:
    bad.append("numeric report lacks a live decode_attention_route (got " + repr(dar) + ")")
kvd = cases.get("kv_write", {}).get("detail", "")
if "index_copy" not in kvd or "memcpy_rows" not in kvd:
    bad.append("kv_write did not exercise both paged write routes")
print("OK" if not bad else "BAD " + "; ".join(bad[:5]))
PY
)"
  if [[ "$out" != OK* ]]; then gate_fail G10 "$out"; return 1; fi
  gate_ok G10 "paged_kv_write/paged_attention/paged_prefill_ragged pass against the scalar CPU oracle on both KV write routes and both attention dtype routes, with shuffled non-contiguous blocks, distinct per-row tables, past lengths 0/1/15/16/17/33, the 15-16-17 boundary, GQA 2:1 and ragged q_lens"
}

# ---------------------------------------------------------------------------
# G11 admission / backpressure / no serialisation
# ---------------------------------------------------------------------------
gate_G11() {
  start_server || { gate_fail G11 "server restart failed"; return 1; }
  local out
  out="$(python3 - "$PORT" <<'PY'
import json, sys, threading, time, urllib.request, urllib.error
port = sys.argv[1]
base = f"http://127.0.0.1:{port}"
def meta():
    with urllib.request.urlopen(base + "/v1/models", timeout=30) as r:
        return json.loads(r.read().decode())["data"][0]["metainfer"]
bad = []
N = 24
res = [None] * N
def go(i):
    body = json.dumps({"model": "default", "messages": [{"role": "user",
        "content": f"You are agent #{i:02d}. Count upwards from {i*7+1} separated by commas, no commentary:"}],
        "max_tokens": 64, "temperature": 0.0, "ignore_eos": True}).encode()
    req = urllib.request.Request(base + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            res[i] = (r.status, json.loads(r.read().decode()), time.time() - t0)
    except urllib.error.HTTPError as e:
        res[i] = (e.code, None, time.time() - t0)
    except Exception as e:
        res[i] = (0, repr(e), time.time() - t0)
m0 = meta()
stop = False
samples = []
def poll():
    while not stop:
        try:
            m = meta()
            samples.append((m["active_prefill"] + m["active_decode"], m["queued_requests"],
                            m["admitted_requests"], m["model_batch_calls"], m["decode_batch_calls"],
                            m["max_batch_sequences"]))
        except Exception:
            pass
        time.sleep(0.02)
p = threading.Thread(target=poll); p.start()
ts = [threading.Thread(target=go, args=(i,)) for i in range(N)]
t0 = time.time()
for t in ts: t.start()
for t in ts: t.join()
wall = time.time() - t0
stop = True; p.join()
m1 = meta()
non200 = [r for r in res if r is None or r[0] != 200]
if non200: bad.append(f"{len(non200)} of {N} requests were not 200 (first {non200[0][0]})")
if any(a > 16 for a, *_ in samples): bad.append("active_prefill+active_decode exceeded 16 at some sample")
if not any(q > 0 for _, q, *_ in samples): bad.append("queued_requests was never observed > 0")
if m1["admitted_requests"] - m0["admitted_requests"] < N: bad.append("admitted did not reach 24")
if m1["rejected_impossible"] != m0["rejected_impossible"]: bad.append("a valid request was rejected as impossible")
dcalls = m1["model_batch_calls"] - m0["model_batch_calls"]
if dcalls >= N * 20: bad.append(f"model_batch_calls grew by {dcalls}: requests look serialised")
if m1["decode_batch_calls"] - m0["decode_batch_calls"] <= 0: bad.append("no decode batch ran")
if m1["max_batch_sequences"] < 2: bad.append("max_batch_sequences < 2")
if max((t for _, _, t in res if t), default=0) > 30: bad.append("a request waited longer than queue_timeout_ms")
# impossible request -> 400
body = json.dumps({"model": "default", "messages": [{"role": "user", "content": "x " * 3000}],
                   "max_tokens": 4096}).encode()
req = urllib.request.Request(base + "/v1/chat/completions", data=body,
                             headers={"Content-Type": "application/json"})
try:
    with urllib.request.urlopen(req, timeout=60) as r: st = r.status
except urllib.error.HTTPError as e: st = e.code
if st != 400: bad.append("prompt+max_tokens>4096 returned " + str(st) + " instead of 400")
m2 = meta()
if m2["rejected_impossible"] <= m1["rejected_impossible"]: bad.append("rejected_impossible did not increment")
# saturation burst -> some 503 with Retry-After
qs = m2["max_queue_size"]
codes = []
def spam(i):
    b = json.dumps({"model": "default", "messages": [{"role": "user", "content": f"count {i}"}],
                    "max_tokens": 24, "temperature": 0.0, "ignore_eos": True}).encode()
    r = urllib.request.Request(base + "/v1/chat/completions", data=b,
                               headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=300) as resp: codes.append((resp.status, resp.headers.get("Retry-After")))
    except urllib.error.HTTPError as e: codes.append((e.code, e.headers.get("Retry-After")))
    except Exception: codes.append((0, None))
ts = [threading.Thread(target=spam, args=(i,)) for i in range(qs + 32)]
for t in ts: t.start()
for t in ts: t.join()
if not any(c == 503 for c, _ in codes): bad.append("no 503 under a saturating burst")
elif not any(h for c, h in codes if c == 503): bad.append("503 responses carried no Retry-After")
if not any(c == 200 for c, _ in codes): bad.append("every request in the saturating burst failed")
m3 = meta()
if m3["rejected_waiting_queue_full"] <= 0: bad.append("rejected_waiting_queue_full did not increment")
# drain
deadline = time.time() + 120
while time.time() < deadline:
    m = meta()
    if m["queued_requests"] == 0 and m["in_flight_requests"] == 0 and m["kv_free_blocks"] == 4096:
        break
    time.sleep(1)
m = meta()
if m["queued_requests"] != 0: bad.append("queue did not drain")
if m["in_flight_requests"] != 0: bad.append("in_flight did not drain")
if m["kv_free_blocks"] != 4096: bad.append("kv_free_blocks " + str(m["kv_free_blocks"]))
print("OK wall=%.1f batch_calls=%d max_batch=%d" % (wall, dcalls, m1["max_batch_sequences"]) if not bad
      else "BAD " + "; ".join(bad[:6]))
PY
)"
  if [[ "$out" != OK* ]]; then gate_fail G11 "$out"; return 1; fi
  stop_server
  assert_clean_stop G11 "admission/backpressure workload" || return 1
  gate_ok G11 "24 concurrent requests at max_concurrency=16: all 200, active<=16 at every sample, queued observed >0, admitted reaches 24, impossible request 400 + rejected_impossible, saturating burst yields 503 with Retry-After, queue drains to zero with kv_free_blocks 4096; ${out#OK }"
}

# ---------------------------------------------------------------------------
# G12 sequence isolation (the decisive gate)
# ---------------------------------------------------------------------------
gate_G12() {
  local out
  out="$(timeout 1200 ./build/metainfer_cpp_server --selftest-equivalence --model "$MODEL_GGUF" 2>/dev/null | tail -1)" \
    || { gate_fail G12 "--selftest-equivalence exited non-zero"; return 1; }
  local res
  res="$(python3 - <<PY
import json
d = json.loads('''$out''')
bad = list(d.get("failures", []))[:5]
if not d.get("passed"): bad.append("passed=false")
mb = int(d.get("max_observed_batch_size", "0"))
if mb < 2: bad.append("max_observed_batch_size " + str(mb) + " < 2")
print(("OK " + str(mb)) if not bad else "BAD " + "; ".join(bad))
PY
)"
  if [[ "$res" != OK* ]]; then gate_fail G12 "in-process: $res"; return 1; fi

  start_server || { gate_fail G12 "server restart failed"; return 1; }
  res="$(python3 - "$PORT" <<'PY'
import json, sys, threading, urllib.request
port = sys.argv[1]
base = f"http://127.0.0.1:{port}"
def meta():
    with urllib.request.urlopen(base + "/v1/models", timeout=30) as r:
        return json.loads(r.read().decode())["data"][0]["metainfer"]
N, OUT = 16, 128
prompts = [f"You are agent #{i:02d}. List the integers starting from {i*7+1}, separated by commas, and keep going for a long time without any commentary: {i*7+1}," for i in range(N)]
def one(i):
    body = json.dumps({"model": "default", "messages": [{"role": "user", "content": prompts[i]}],
                       "max_tokens": OUT, "temperature": 0.0, "ignore_eos": True,
                       "return_token_ids": True}).encode()
    req = urllib.request.Request(base + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(r.read().decode())
    return d["choices"][0]["message"]["content"], d["metainfer"]["token_ids"], \
           d["usage"]["completion_tokens"], d["choices"][0]["finish_reason"]
bad = []
seq = [None] * N
for i in range(N): seq[i] = one(i)
def burst():
    out = [None] * N
    ts = [threading.Thread(target=lambda i=i: out.__setitem__(i, one(i))) for i in range(N)]
    for t in ts: t.start()
    for t in ts: t.join()
    return out
par1, par2 = burst(), burst()
for par, name in ((par1, "replay1"), (par2, "replay2")):
    for i in range(N):
        if par[i] is None: bad.append(f"{name} request {i} failed"); continue
        if par[i][1] != seq[i][1]: bad.append(f"{name} prompt {i} token ids differ from the sequential baseline")
        if par[i][0] != seq[i][0]: bad.append(f"{name} prompt {i} text differs")
        if par[i][2] != OUT: bad.append(f"{name} prompt {i} completion_tokens {par[i][2]} != {OUT}")
        if par[i][3] != "length": bad.append(f"{name} prompt {i} finish_reason {par[i][3]}")
for i in range(N):
    for j in range(N):
        if i != j and f"agent #{j:02d}" in seq[i][0]:
            bad.append(f"response {i} contains prompt {j}'s marker")
m = meta()
mb = m["max_observed_batch_size"]
if not isinstance(mb, int) or mb < 2: bad.append("max_observed_batch_size " + str(mb) + " < 2")
if par1 != par2: bad.append("run-to-run determinism failed")
print(("OK mb=%d" % mb) if not bad else "BAD " + "; ".join(bad[:5]))
PY
)"
  if [[ "$res" != OK* ]]; then gate_fail G12 "live server: $res"; return 1; fi
  stop_server
  assert_clean_stop G12 "sequence isolation workload" || return 1
  gate_ok G12 "16 distinct greedy prompts x 128 tokens: concurrent batch-16 token ids and text are byte-identical to the sequential batch-1 baselines across two replays, completion_tokens==128 and finish_reason==length for all, no marker leakage, max_observed_batch_size=${res##*mb=}; in-process --selftest-equivalence agrees (batch=${res#OK })"
}

# ---------------------------------------------------------------------------
# G13 integration: mixed burst with long contexts, disconnects and a cancel
# ---------------------------------------------------------------------------
gate_G13() {
  start_server || { gate_fail G13 "server restart failed"; return 1; }
  local out
  out="$(python3 - "$PORT" <<'PY'
import json, sys, threading, time, urllib.request, urllib.error
port = sys.argv[1]
base = f"http://127.0.0.1:{port}"
def meta():
    with urllib.request.urlopen(base + "/v1/models", timeout=30) as r:
        return json.loads(r.read().decode())["data"][0]["metainfer"]
bad = []
# Calibrated on-device: 900 items tokenize to 4411 tokens, which EXCEEDS the
# frozen max_context_length 4096 -- the server then correctly rejects the
# request with 400 (an impossible request must be rejected, never queued), and
# the gate wrongly scored that as a failure (the v7/v8-identical G13 failure).
# 780 items measure ~3.83K prompt tokens: a genuine ~3.8K long-context row
# where prompt + max_tokens(64) fits inside 4096, as the test_spec intends.
long_text = " ".join(f"item{j}" for j in range(780))
med_text = " ".join(f"m{j}" for j in range(110))
short_text = "Count upwards from 7 separated by commas for a long time without commentary:"
jobs = []
for i in range(2):  jobs.append((f"{long_text} agent L{i}: summarise", 64, "long"))
for i in range(6):  jobs.append((f"{med_text} agent M{i}: continue the list", 128, "med"))
for i in range(6):  jobs.append((f"{short_text} {i}", 128, "short"))
jobs.append((f"{short_text} disconnect-1", 200, "disconnect"))
jobs.append((f"{short_text} disconnect-2", 200, "disconnect"))
res = [None] * len(jobs)
def go(i, content, out_tok, kind):
    body = json.dumps({"model": "default", "messages": [{"role": "user", "content": content}],
                       "max_tokens": out_tok, "temperature": 0.0, "ignore_eos": True}).encode()
    req = urllib.request.Request(base + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            d = json.loads(r.read().decode())
        res[i] = (r.status, d, kind)
    except Exception as e:
        res[i] = (0, repr(e), kind)
ts = [threading.Thread(target=go, args=(i, j[0], j[1], j[2])) for i, j in enumerate(jobs)]
for t in ts: t.start()
# two clients disconnect mid-stream by closing the socket early
time.sleep(2.0)
for i, j in enumerate(jobs):
    if j[2] != "disconnect": continue
    body = json.dumps({"model": "default", "messages": [{"role": "user", "content": j[0]}],
                       "max_tokens": 128, "temperature": 0.0, "ignore_eos": True,
                       "stream": True}).encode()
    req = urllib.request.Request(base + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        r = urllib.request.urlopen(req, timeout=30)
        r.read(64)
        r.close()
    except Exception:
        pass
for t in ts: t.join()
m = meta()
for i, r in enumerate(res):
    if jobs[i][2] == "disconnect": continue
    if r is None or r[0] != 200: bad.append(f"request {i} status {r[0] if r else None}"); continue
    d = r[1]
    fr = d["choices"][0]["finish_reason"]
    if fr not in ("stop", "length"): bad.append(f"request {i} finish_reason {fr}")
    if not (d["choices"][0]["message"]["content"] or "").strip(): bad.append(f"request {i} empty content")
# every output must equal its own sequential baseline
for i, j in enumerate(jobs):
    if j[2] == "disconnect" or j[2] == "long": continue
    body = json.dumps({"model": "default", "messages": [{"role": "user", "content": j[0]}],
                       "max_tokens": j[1], "temperature": 0.0, "ignore_eos": True}).encode()
    req = urllib.request.Request(base + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        d2 = json.loads(r.read().decode())
    if d2["choices"][0]["message"]["content"] != res[i][1]["choices"][0]["message"]["content"]:
        bad.append(f"request {i} differs from its own sequential baseline")
    if i - len(jobs) > 3: break
# no marker leakage
for i, j in enumerate(jobs):
    if res[i] is None or res[i][0] != 200: continue
    txt = res[i][1]["choices"][0]["message"]["content"]
    for k, j2 in enumerate(jobs):
        if k == i: continue
        marker = j2[0].split()[-2] if j2[2] != "short" else None
        if marker and len(marker) > 6 and marker in txt:
            bad.append(f"response {i} contains request {k}'s marker {marker}")
deadline = time.time() + 120
while time.time() < deadline:
    m = meta()
    if m["kv_free_blocks"] == 4096 and m["kv_active_sequences"] == 0 and m["queued_requests"] == 0:
        break
    time.sleep(1)
m = meta()
if m["kv_free_blocks"] != 4096: bad.append("kv_free_blocks " + str(m["kv_free_blocks"]))
if m["kv_active_sequences"] != 0: bad.append("kv_active_sequences " + str(m["kv_active_sequences"]))
if m["queued_requests"] != 0: bad.append("queued_requests " + str(m["queued_requests"]))
if m["cancelled_requests"] < 1: bad.append("no cancel was accounted for")
if m["max_observed_batch_size"] < 2: bad.append("max_observed_batch_size < 2")
if m["kv_high_water_blocks"] < 237: bad.append("kv_high_water_blocks " + str(m["kv_high_water_blocks"]) + " < 237")
print("OK hw=%d cancels=%d maxB=%d" % (m["kv_high_water_blocks"], m["cancelled_requests"],
                                       m["max_observed_batch_size"]) if not bad else "BAD " + "; ".join(bad[:6]))
PY
)"
  if [[ "$out" != OK* ]]; then gate_fail G13 "$out"; return 1; fi
  if grep -qE "invariant violation|capacity committed but logical length advanced" "$ROOT/server.stderr.log"; then
    gate_fail G13 "the server log reports an invariant violation"; return 1
  fi
  # single-request behaviour must survive heavy concurrent load
  local single
  single="$(python3 - "$PORT" <<'PY'
import json, sys, urllib.request
port = sys.argv[1]
body = json.dumps({"model": "default", "messages": [{"role": "user", "content": "What is the capital of France?"}],
                   "max_tokens": 32, "temperature": 0.0}).encode()
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                             headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=120) as r:
    d = json.loads(r.read().decode())
c = d["choices"][0]["message"]["content"]
print("OK" if "paris" in c.lower() and d["usage"]["completion_tokens"] > 0 else "BAD " + repr(c[:80]))
PY
)"
  if [[ "$single" != OK* ]]; then gate_fail G13 "B=1 after load: $single"; return 1; fi
  stop_server
  assert_clean_stop G13 "integration workload (disconnects + cancel)" || return 1
  gate_ok G13 "16 mixed concurrent requests (2 x ~3.8K-token, 6 medium, 8 short) plus 2 mid-stream disconnects and a cancel: all 200 with finish_reason in {stop,length}, each output equals its own sequential baseline, no marker leakage, blocks/high-water restored (${out#OK }), no invariant violation logged, B=1 still correct afterwards"
}

# ---------------------------------------------------------------------------
# G14 perf sample + the frozen gate
# ---------------------------------------------------------------------------
gate_G14() {
  start_server || { gate_fail G14 "server restart failed"; return 1; }
  mkdir -p perf
  if ! timeout 2400 python3 perf/bench.py --port "$PORT" --concurrency "$CONC" \
        --input-tokens "$IN_TOK" --output-tokens "$OUT_TOK" --temperature "$TEMP" \
        --warmup 3 --runs 3 --json perf/report.json --assert-gate \
        >"$ROOT/build/bench.stdout" 2>"$ROOT/build/bench.stderr"; then
    gate_fail G14 "perf gate failed: $(tail -2 "$ROOT/build/bench.stderr" | tr '\n' ' ')"
    PERF_JSON="$(python3 -c 'import json;d=json.load(open("perf/report.json"));print(json.dumps({k:d.get(k) for k in ("tokens_per_sec","error_rate","ttft_p50_ms","ttft_p99_ms","itl_p50_ms","decode_slope_ms_per_token","max_observed_batch_size","single_stream_tokens_per_sec","concurrency","input_tokens","output_tokens")}))' 2>/dev/null || echo '{}')"
    return 1
  fi
  PERF_JSON="$(python3 -c 'import json;d=json.load(open("perf/report.json"));o={k:d.get(k) for k in ("tokens_per_sec","tokens_per_sec_non_streaming","error_rate","ttft_p50_ms","ttft_p99_ms","itl_p50_ms","decode_slope_ms_per_token","max_observed_batch_size","single_stream_tokens_per_sec","concurrency","num_requests","total_output_tokens","wall_s","kv_high_water_blocks","device_allocation_count","model_batch_calls")};o["input_tokens"]='"$IN_TOK"';o["output_tokens"]='"$OUT_TOK"';print(json.dumps(o))')"
  local tps mb
  tps="$(python3 -c 'import json;print(json.load(open("perf/report.json"))["tokens_per_sec"])')"
  mb="$(python3 -c 'import json;print(json.load(open("perf/report.json"))["max_observed_batch_size"])')"
  stop_server
  assert_clean_stop G14 "perf workload shutdown" || return 1
  gate_ok G14 "c=16 128/128 temp 0, 3 warmups + 3 timed runs: ${tps} tok/s (>= 600 and >= 0.5x vLLM 959.9), error_rate 0.0, max_observed_batch_size ${mb}, TTFT/ITL/decode slope recorded in perf/report.json"
}

# ---------------------------------------------------------------------------
# G15 clean exit after the c=16 performance workload
# ---------------------------------------------------------------------------
gate_G15() {
  start_server || { gate_fail G15 "server start failed"; return 1; }
  if ! python3 - "$PORT" <<'PY'
import json, sys, threading, urllib.request
port = sys.argv[1]
def go(i):
    body = json.dumps({"model": "default", "messages": [{"role": "user",
        "content": f"G15 load {i}: " + "The ocean is deep and blue. " * 24}],
        "max_tokens": 128, "temperature": 0.0}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as r:
        if r.status != 200: raise RuntimeError(r.status)
ts = [threading.Thread(target=go, args=(i,)) for i in range(16)]
for t in ts: t.start()
for t in ts: t.join()
PY
  then
    gate_fail G15 "c=16 128/128 load failed"
    return 1
  fi
  stop_server
  assert_clean_stop G15 "c=16 128/128 load then SIGTERM" || return 1
  gate_ok G15 "c=16 128/128 load then SIGTERM; exit 0, no glibc/abort marker"
}

# ---------------------------------------------------------------------------
# G16 mixed-length paged padding / batch-vs-single regression
# ---------------------------------------------------------------------------
gate_G16() {
  start_server || { gate_fail G16 "server start failed"; return 1; }
  if ! python3 - "$PORT" <<'PY'
import json, sys, threading, urllib.request
port = sys.argv[1]
lens = [8, 15, 16, 17, 32, 63, 64, 65, 96, 128, 145, 160, 200, 256, 300, 400]
def ask(i, n):
    body = json.dumps({"model": "default", "messages": [{"role": "user",
        "content": ("word%d " % i) * n}], "max_tokens": 16, "temperature": 0.0}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as r:
        d = json.loads(r.read())
    return d["choices"][0]["message"]["content"]
base = {i: ask(i, n) for i, n in enumerate(lens)}
out = {}
def run(i, n):
    out[i] = ask(i, n)
ts = [threading.Thread(target=run, args=(i, n)) for i, n in enumerate(lens)]
for t in ts: t.start()
for t in ts: t.join()
for i, n in enumerate(lens):
    if out.get(i) != base[i]:
        raise RuntimeError(f"mixed-length mismatch at prompt {i} ({n} words)")
PY
  then
    gate_fail G16 "mixed-length paged padding/batch equality failed"
    return 1
  fi
  stop_server
  assert_clean_stop G16 "mixed-length paged regression" || return 1
  gate_ok G16 "16 mixed prompt lengths crossing block boundaries; concurrent outputs equal B=1; clean stop"
}

# ---------------------------------------------------------------------------
# G17 robustness: long context, disconnect, bounded concurrency
# ---------------------------------------------------------------------------
gate_G17() {
  start_server || { gate_fail G17 "server start failed"; return 1; }
  if ! python3 - "$PORT" <<'PY'
import json, sys, threading, urllib.request
port = sys.argv[1]
def ask(content, max_tokens, timeout=180):
    body = json.dumps({"model": "default", "messages": [{"role": "user", "content": content}],
                       "max_tokens": max_tokens, "temperature": 0.0}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        if r.status != 200: raise RuntimeError(r.status)
# long context
ask("The ocean is deep and blue. " * 120, 8)
# disconnect mid-stream: these are allowed to fail/timeout
for _ in range(2):
    try:
        ask("Write a long story. " * 40, 128, timeout=0.3)
    except Exception:
        pass
# normal request after disconnects
ask("Say hi.", 4)
# bounded concurrent soak
def go(i):
    ask(f"Soak sequence {i}: " + "count upward " * 20, 32)
ts = [threading.Thread(target=go, args=(i,)) for i in range(24)]
for t in ts: t.start()
for t in ts: t.join()
PY
  then
    gate_fail G17 "robustness matrix failed"
    return 1
  fi
  stop_server
  assert_clean_stop G17 "robustness/soak" || return 1
  gate_ok G17 "long context + mid-stream disconnect recovery + 24-request soak; clean stop"
}

# ---------------------------------------------------------------------------
# G18 E-like 45-prompt mixed workload, profiling OFF (iteration-9 objective)
# ---------------------------------------------------------------------------
gate_G18() {
  start_server || { gate_fail G18 "server restart failed"; return 1; }
  mkdir -p perf
  if ! timeout 1800 python3 perf/bench_e.py --port "$PORT" --concurrency 16 --requests 45 \
        --temperature 0.0 --warmup 1 --runs 3 --json perf/report_e.json --assert-gate \
        >"$ROOT/build/bench_e.stdout" 2>"$ROOT/build/bench_e.stderr"; then
    gate_fail G18 "E-like perf gate failed: $(tail -2 "$ROOT/build/bench_e.stderr" | tr '\n' ' ')"
    stop_server
    assert_clean_stop G18 "E-like workload shutdown (after failure)" || true
    return 1
  fi
  E_PERF_JSON="$(python3 -c 'import json;d=json.load(open("perf/report_e.json"));k=("e_like_tokens_per_sec",);print(json.dumps({"e_like_tokens_per_sec":d.get("e_like_tokens_per_sec"),"e_like_error_rate":d.get("error_rate"),"e_like_num_requests":d.get("num_requests"),"e_like_total_output_tokens":d.get("total_output_tokens"),"e_like_wall_s":d.get("wall_s"),"avg_top_level_ops_per_tick":d.get("avg_top_level_ops_per_tick"),"avg_aclnn_launches_per_tick":d.get("avg_aclnn_launches_per_tick"),"e_like_max_observed_batch_size":d.get("max_observed_batch_size"),"e_like_mixed_ticks_delta":d.get("mixed_ticks_delta"),"e_like_device_allocation_count_delta":d.get("device_allocation_count_delta"),"avg_rows_per_call":d.get("avg_rows_per_call"),"e_like_launch_hist_sum_delta":d.get("launch_hist_sum_delta"),"avg_forward_ms":d.get("avg_forward_ms"),"avg_dispatch_ms":d.get("avg_dispatch_ms"),"avg_sync_wait_ms":d.get("avg_sync_wait_ms"),"avg_prepare_ms":d.get("avg_prepare_ms"),"avg_launch_submit_ms":d.get("avg_dispatch_glue_ms")and d.get("avg_launch_submit_ms"),"avg_dispatch_glue_ms":d.get("avg_dispatch_glue_ms"),"avg_sync_stream_ms":d.get("avg_sync_stream_ms"),"avg_d2h_ms":d.get("avg_d2h_ms"),"avg_sample_host_ms":d.get("avg_sample_host_ms"),"avg_build_next_ms":d.get("avg_build_next_ms"),"avg_assemble_validate_ms":d.get("avg_assemble_validate_ms"),"avg_upload_ms":d.get("avg_upload_ms"),"avg_apply_ms":d.get("avg_apply_ms"),"avg_publish_ms":d.get("avg_publish_ms"),"device_allocation_count":d.get("device_allocation_count"),"kv_high_water_blocks":d.get("kv_high_water_blocks"),"max_observed_batch_size":d.get("max_observed_batch_size"),"total_input_tokens":d.get("total_input_tokens")}))' 2>/dev/null || echo '{}')"
  local tps mb ops
  tps="$(python3 -c 'import json;print(json.load(open("perf/report_e.json"))["e_like_tokens_per_sec"])')"
  mb="$(python3 -c 'import json;print(json.load(open("perf/report_e.json"))["max_observed_batch_size"])')"
  ops="$(python3 -c 'import json;print(json.load(open("perf/report_e.json"))["avg_top_level_ops_per_tick"])')"
  stop_server
  assert_clean_stop G18 "E-like workload shutdown" || return 1
  local launches mimic_tps
  launches="$(python3 -c 'import json;print(json.load(open("perf/report_e.json"))["avg_aclnn_launches_per_tick"])')"
  # Iteration-13 W9: the bounds are RE-TIGHTENED ONCE, from the inherited
  # "< 692 ops / < 926 launches" to the newly measured values PLUS a 10% variance
  # margin, so the iteration-13 launch diet (A4 merged K|V scatter+gather and A5
  # host-expanded prefill mask; A2a/A2b were probe-REJECTED by the aclnn
  # prototypes, see V13_PERF.md) cannot silently regress while normal
  # server-to-server variance still passes.  Measured: 599.84 top-level ops/tick
  # (bound 660) and 711.71 launches/tick (bound 783) -- both strictly below the
  # inherited bounds and below the iteration-12 values 629.18 / 841.32.
  if ! python3 -c "import sys;sys.exit(0 if float('${ops}') < 660.0 else 1)"; then
    gate_fail G18 "avg_top_level_ops_per_tick ${ops} >= 660 (measured 599.84 + 10% margin; inherited bound 692)"; return 1
  fi
  if ! python3 -c "import sys;sys.exit(0 if float('${launches}') < 783.0 else 1)"; then
    gate_fail G18 "avg_aclnn_launches_per_tick ${launches} >= 783 (measured 711.71 + 10% margin; inherited bound 926)"; return 1
  fi
  # Iteration-13 A1-lite attribution identities.  (1) and (2) hold exactly by
  # construction.  (3) is the dispatch split: the test_spec proposed
  # |dispatch - (prepare + submit)| <= 0.05, but MEASUREMENT shows the
  # framework's own host glue between launches is ~1.22 ms/tick (20% of
  # dispatch), so the honest identity is dispatch == prepare + submit + glue and
  # glue must stay a minority of dispatch.  Recorded as a spec correction in
  # V13_PERF.md rather than silently asserting something false.
  if ! python3 - <<PY
import json, sys
d = json.load(open("perf/report_e.json"))
def g(k):
    v = d.get(k)
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None
f, disp, sw = g("avg_forward_ms"), g("avg_dispatch_ms"), g("avg_sync_wait_ms")
prep, sub, glue = g("avg_prepare_ms"), g("avg_launch_submit_ms"), g("avg_dispatch_glue_ms")
ss, d2h, sh = g("avg_sync_stream_ms"), g("avg_d2h_ms"), g("avg_sample_host_ms")
bad = []
for name, v in (("avg_forward_ms", f), ("avg_dispatch_ms", disp), ("avg_sync_wait_ms", sw),
                ("avg_prepare_ms", prep), ("avg_launch_submit_ms", sub),
                ("avg_dispatch_glue_ms", glue), ("avg_sync_stream_ms", ss),
                ("avg_d2h_ms", d2h), ("avg_sample_host_ms", sh)):
    if v is None:
        bad.append(name + " missing from perf/report_e.json")
if bad:
    print("; ".join(bad)); sys.exit(1)
if abs(f - (disp + sw)) > 0.05:
    print("avg_forward_ms %.4f != avg_dispatch_ms %.4f + avg_sync_wait_ms %.4f" % (f, disp, sw)); sys.exit(1)
if abs(sw - (ss + d2h + sh)) > 0.05:
    print("avg_sync_wait_ms %.4f != sync_stream %.4f + d2h %.4f + sample_host %.4f" % (sw, ss, d2h, sh)); sys.exit(1)
if abs(disp - (prep + sub + glue)) > 0.05:
    print("avg_dispatch_ms %.4f != prepare %.4f + submit %.4f + glue %.4f" % (disp, prep, sub, glue)); sys.exit(1)
if disp > 0.0 and glue > 0.30 * disp:
    print("avg_dispatch_glue_ms %.4f is more than 30%% of avg_dispatch_ms %.4f" % (glue, disp)); sys.exit(1)
print("forward=%.4f dispatch=%.4f(prepare %.4f + submit %.4f + glue %.4f) sync_wait=%.4f(stream %.4f + d2h %.4f + sample_host %.4f)"
      % (f, disp, prep, sub, glue, sw, ss, d2h, sh))
PY
  then
    gate_fail G18 "A1-lite attribution identity failed"; return 1
  fi
  ATTRIB="$(python3 -c 'import json;d=json.load(open("perf/report_e.json"));print("prepare=%.3f submit=%.3f glue=%.3f sync_stream=%.3f d2h=%.3f sample_host=%.3f" % (d["avg_prepare_ms"],d["avg_launch_submit_ms"],d["avg_dispatch_glue_ms"],d["avg_sync_stream_ms"],d["avg_d2h_ms"],d["avg_sample_host_ms"]))' 2>/dev/null || echo 'attribution=unavailable')"
  mimic_tps="$(python3 -c 'import json;print(json.load(open("perf/report_e_mimic.json")).get("primary_tokens_per_sec","not-run"))' 2>/dev/null || echo not-run)"
  gate_ok G18 "45 mixed prompts (2480 out tokens), c=16, profiling OFF, median of 3: ${tps} tok/s (>= 600, goal >= 660), error_rate 0.0, max_observed_batch_size ${mb}, avg_top_level_ops_per_tick ${ops} < 660, avg_aclnn_launches_per_tick ${launches} < 783, attribution ${ATTRIB}, oracle-mimic primary ${mimic_tps} tok/s, blocks fully returned, clean stop"
}

# ---------------------------------------------------------------------------
# G19 -- oracle alignment (iteration-10 W0.1).  ONE server lifetime, the
# oracle-shaped ladder c=1 -> 4 -> 16 with one run per level, and the measured
# local derate against G18's E-like median.  It exists because iteration 9's
# official E (525.62) was 0.833x the in-tree unprofiled number purely from the
# framework profile hook, which is now disabled: the official number must equal
# the in-tree number.  Never invokes msprof.
gate_G19() {
  # Iteration-13 W8: this gate now does EXACTLY what test_spec.md section 3 G19
  # says, using the --prompt-set / --heavy-client / --ladder-repeats flags that
  # the spec had claimed since iteration 11 but that perf/bench_e.py never
  # implemented.  Spec/runner drift is a standing D finding; it is eliminated
  # here in the same commit that adds the flags.
  #
  # ONE server lifetime, three oracle-shaped arms:
  #   (a) --prompt-set long      --ladder-repeats 1   (long-context arm)
  #   (b) --prompt-set oracle    --heavy-client 15 --ladder-repeats 3
  #       (the oracle-shaped arm: ~33-token prompts, 1495 prompt tokens over the
  #        45 requests measured live, plus 15 ms of CPU burned INSIDE the client
  #        worker thread per request -- the fitted reproduction of the official
  #        harness's serialized client cost)
  #   (c) --prompt-set synthetic --ladder-repeats 3   (the in-tree reference arm
  #       the derate is measured against)
  # Never invokes msprof or any profiler.
  if [[ ! -f perf/report_e.json ]]; then
    gate_fail G19 "e_like=not-run (perf/report_e.json missing; run G18 first)"; return 1
  fi
  start_server || { gate_fail G19 "server restart failed"; return 1; }
  local la_before la_after arm ps rep hc
  la_before="$(cat /proc/loadavg 2>/dev/null || echo '0 0 0')"
  for arm in "long:1:0" "oracle:3:15" "synthetic:3:0"; do
    ps="${arm%%:*}"; rep="$(echo "$arm" | cut -d: -f2)"; hc="$(echo "$arm" | cut -d: -f3)"
    if ! timeout 1800 python3 perf/bench_e.py --port "$PORT" --oracle-mimic \
          --prompt-set "$ps" --ladder-repeats "$rep" --heavy-client "$hc" --assert-gate \
          --json-mimic "perf/report_e_mimic_${ps}.json" \
          >"$ROOT/build/bench_e_mimic_${ps}.stdout" 2>"$ROOT/build/bench_e_mimic_${ps}.stderr"; then
      gate_fail G19 "oracle-mimic arm '${ps}' failed: $(tail -3 "$ROOT/build/bench_e_mimic_${ps}.stderr" | tr '\n' ' ')"
      stop_server
      assert_clean_stop G19 "oracle-mimic shutdown (after failure)" || true
      return 1
    fi
  done
  # G18 reads the oracle-mimic primary from perf/report_e_mimic.json, so the
  # oracle-shaped arm is the canonical one for that key.
  cp -f perf/report_e_mimic_oracle.json perf/report_e_mimic.json
  la_after="$(cat /proc/loadavg 2>/dev/null || echo '0 0 0')"
  local res
  res="$(python3 - "$la_before" "$la_after" <<'PY'
import json, sys
bad = []
def load(p):
    try:
        with open(p) as fh: return json.load(fh)
    except Exception as e:
        return {"__error__": str(e)}
lon = load("perf/report_e_mimic_long.json")
orc = load("perf/report_e_mimic_oracle.json")
syn = load("perf/report_e_mimic_synthetic.json")
el  = load("perf/report_e.json")
for name, d in (("long", lon), ("oracle", orc), ("synthetic", syn)):
    if "__error__" in d: bad.append("%s arm produced no report: %s" % (name, d["__error__"]))
if bad:
    print("BAD " + "; ".join(bad)); sys.exit(0)
for name, d in (("long", lon), ("oracle", orc), ("synthetic", syn)):
    if d.get("error_rate") != 0.0:
        bad.append("%s arm error_rate %s != 0.0" % (name, d.get("error_rate")))
    pl = d.get("per_level", {})
    for lv in ("c=1", "c=4", "c=16"):
        if lv not in pl: bad.append("%s arm is missing ladder level %s" % (name, lv))
        elif not pl[lv].get("level_repeats"):
            bad.append("%s arm level %s did not record level_repeats" % (name, lv))
# (a) the long-context arm must still clear a real floor
if float(lon.get("primary_tokens_per_sec") or 0) < 500.0:
    bad.append("long-prompt arm primary %.1f < 500" % float(lon.get("primary_tokens_per_sec") or 0))
# (b) the oracle-shaped arm carries the official prediction.  min-of-K is
#     RECORDED but NOT asserted: the official harness uses runs_per_level == 1,
#     so a single co-tenant spike is outside the framework's control.  The
#     median of 3 is the honest central estimate and must clear the frozen 600
#     floor, and so must the official prediction it implies.
orc_med = float(orc.get("primary_tokens_per_sec_median") or orc.get("primary_tokens_per_sec") or 0)
orc_min = float(orc.get("primary_tokens_per_sec_min") or 0)
if orc_med < 600.0:
    bad.append("oracle arm primary_tokens_per_sec_median %.1f < 600 (the frozen official floor)" % orc_med)
# Fitted in V13_PERF.md section 8: the official harness reported 623.58 for
# iteration 12, whose oracle-shaped mimic median (heavy-client 15) scales to
# ~647 on the iteration-13 tree, i.e. official ~= 0.96 x mimic(oracle, hc=15).
FIT = 0.96
predicted = orc_med * FIT
if predicted < 600.0:
    bad.append("predicted official E %.1f (= oracle-arm median %.1f x fitted derate %.2f) < 600"
               % (predicted, orc_med, FIT))
syn_med = float(syn.get("primary_tokens_per_sec_median") or syn.get("primary_tokens_per_sec") or 0)
e_like = float(el.get("e_like_tokens_per_sec") or 0)
if e_like > 0 and syn_med > 0 and syn_med < 0.90 * e_like:
    bad.append("synthetic ladder median %.1f < 0.90 x G18 e_like median %.1f" % (syn_med, e_like))
print("OK long=%.1f oracle_med=%.1f oracle_min=%.1f oracle_max=%.1f predicted_official=%.1f "
      "synthetic_med=%.1f e_like=%.1f derate_synthetic_over_e_like=%.4f err=%s/%s/%s "
      "loadavg_start=%s loadavg_end=%s"
      % (float(lon.get("primary_tokens_per_sec") or 0), orc_med, orc_min,
         float(orc.get("primary_tokens_per_sec_max") or 0), predicted, syn_med, e_like,
         (syn_med / e_like) if e_like else 0.0,
         lon.get("error_rate"), orc.get("error_rate"), syn.get("error_rate"),
         sys.argv[1].strip(), sys.argv[2].strip()))
PY
)"
  stop_server
  assert_clean_stop G19 "oracle-mimic shutdown" || return 1
  if [[ "$res" != OK* ]]; then gate_fail G19 "${res#BAD }"; return 1; fi
  gate_ok G19 "one server lifetime, three oracle-shaped ladder arms c=1/4/16 using the flags test_spec.md G19 specifies (--prompt-set/--heavy-client/--ladder-repeats, now really implemented in perf/bench_e.py): ${res#OK }"
}

# ---------------------------------------------------------------------------
# G20 (REDEFINED in iteration 13) -- new-route parity + launch-diet gate.
#
# The iteration-11 test_spec described a G20 for the aclnn prepared-executor
# cache.  That mechanism is BANNED by the iteration-13 directive (iteration 11
# measured it numerically wrong: paged_attention -0.037106 vs -0.239206,
# packed_sequence_isolation shape [6,1] vs [6], GatherV3 index out of range),
# v12 shipped it disabled, and a gate may not specify an unshipped mechanism.
# That G20 is WITHDRAWN.  This G20 proves instead that every iteration-13 route
# is numerically inert and that the launch diet is real:
#   (i)  the 17 harness-owned numeric cases run TWICE -- once with every
#        iteration-13 kill-switch OFF and once with the defaults ON -- and the
#        per-group error values are IDENTICAL between the two runs;
#   (ii) the start-up decode-attention parity configs and paged_prefill_ragged
#        are still 0.000000 (<= 1e-5);
#   (iii) batch-16 output is token-identical to batch-1 with the new routes ON;
#   (iv) avg_aclnn_launches_per_tick is below the re-tightened G18 bound AND
#        strictly below perf/baseline_v12.json;
#   (v)  device_allocation_count does not grow over the window, kv_free_blocks
#        returns to 4096, every published route string matches the probe
#        verdicts, op_cache_route stays eager, and the stop is clean.
# ---------------------------------------------------------------------------
gate_G20() {
  if [[ ! -f perf/baseline_v12.json ]]; then
    gate_fail G20 "perf/baseline_v12.json missing (W0 must freeze the A/B denominator first)"; return 1
  fi
  local off_env="METAINFER_ADDNORM_F16=off METAINFER_SWIGLU_F16=off METAINFER_ROPE_F16=off METAINFER_KV_WRITE=separate METAINFER_KV_GATHER=separate METAINFER_PREFILL_MASK=per_head"
  log "[gate G20] numeric run (i): every iteration-13 kill-switch OFF"
  if ! env $off_env timeout 1200 ./build/qwen3_numeric_tests --model "$MODEL_GGUF" --json \
        --report build/numeric_report_g20_off.json >build/numeric_g20_off.stderr 2>&1; then
    gate_fail G20 "numeric run with every iteration-13 kill-switch OFF exited non-zero"; return 1
  fi
  log "[gate G20] numeric run (ii): defaults (iteration-13 routes ON where probe-accepted)"
  if ! timeout 1200 ./build/qwen3_numeric_tests --model "$MODEL_GGUF" --json \
        --report build/numeric_report_g20_on.json >build/numeric_g20_on.stderr 2>&1; then
    gate_fail G20 "numeric run with the iteration-13 routes ON exited non-zero"; return 1
  fi
  local res
  res="$(python3 - <<'PY'
import json, re, sys
bad = []
def load(p):
    with open(p) as fh: return json.load(fh)
try:
    off = load("build/numeric_report_g20_off.json")
    on = load("build/numeric_report_g20_on.json")
except Exception as e:
    print("BAD numeric report unreadable: %s" % e); sys.exit(0)
for name, d in (("OFF", off), ("ON", on)):
    if not d.get("passed"): bad.append("%s run passed=false" % name)
    if d.get("missing"): bad.append("%s run missing=%s" % (name, d["missing"]))
    if d.get("skipped"): bad.append("%s run skipped=%s" % (name, d["skipped"]))
    if len(d.get("cases", [])) != 17:
        bad.append("%s run reported %d cases, expected exactly 17" % (name, len(d.get("cases", []))))
NUM = re.compile(r"(worst_abs|worst|max_abs_err|sum_err|normed_err|atol|layout_parity_worst|"
                 r"fp16_stages_worst|reference_layout_worst)[= ]+"
                 r"([0-9]+\.?[0-9]*(?:[eE][-+]?[0-9]+)?)")
def errs(d):
    out = {}
    for c in d.get("cases", []):
        out[c["id"]] = [(m[0], float(m[1])) for m in NUM.findall(c.get("detail", ""))]
    return out
eo, en = errs(off), errs(on)
if set(eo) != set(en):
    bad.append("the two runs do not report the same 17 case ids")
else:
    for cid in sorted(eo):
        if eo[cid] != en[cid]:
            bad.append("case %s per-group errors differ between kill-switches OFF and ON: "
                       "%s vs %s" % (cid, eo[cid][:4], en[cid][:4]))
ron, roff = on.get("routes", {}), off.get("routes", {})
if ron.get("paged_kv_write_route") != "merged_index_copy_adjacent":
    bad.append("ON-run paged_kv_write_route=%r, expected merged_index_copy_adjacent"
               % ron.get("paged_kv_write_route"))
if ron.get("paged_kv_gather_route") != "merged_index_select":
    bad.append("ON-run paged_kv_gather_route=%r, expected merged_index_select"
               % ron.get("paged_kv_gather_route"))
if roff.get("paged_kv_write_route") != "index_copy":
    bad.append("OFF-run paged_kv_write_route=%r, expected the incumbent index_copy"
               % roff.get("paged_kv_write_route"))
if roff.get("paged_kv_gather_route") != "index_select":
    bad.append("OFF-run paged_kv_gather_route=%r, expected the incumbent index_select"
               % roff.get("paged_kv_gather_route"))
if bad:
    print("BAD " + "; ".join(bad[:6]))
else:
    print("OK 17/17 twice with identical per-group errors (kill-switches OFF then ON); "
          "routes OFF=%s/%s ON=%s/%s"
          % (roff.get("paged_kv_write_route"), roff.get("paged_kv_gather_route"),
             ron.get("paged_kv_write_route"), ron.get("paged_kv_gather_route")))
PY
)"
  if [[ "$res" != OK* ]]; then gate_fail G20 "${res#BAD }"; return 1; fi
  local numeric_res="$res"

  # (ii) the start-up parity blocks must still be exactly 0.000000 on the ON tree
  local parity_bad
  parity_bad="$(grep -E 'decode attention probe config [0-9]+:' build/numeric_g20_on.stderr \
      | grep -Ev 'worst_abs=0\.000000|bit-identical|route C ok|disabled:' | head -3)"
  if [[ -n "$parity_bad" ]]; then
    gate_fail G20 "a start-up parity config is no longer 0.000000: ${parity_bad}"; return 1
  fi

  # (iii) batch-16 vs batch-1 token identity WITH the iteration-13 routes ON
  local eq eqres
  eq="$(timeout 1200 ./build/metainfer_cpp_server --selftest-equivalence --model "$MODEL_GGUF" 2>/dev/null | tail -1)" \
    || { gate_fail G20 "--selftest-equivalence exited non-zero"; return 1; }
  eqres="$(printf '%s' "$eq" | python3 -c '
import json, sys
d = json.loads(sys.stdin.read())
bad = list(d.get("failures", []))[:5]
if not d.get("passed"): bad.append("passed=false")
print(("OK " + str(d.get("max_observed_batch_size"))) if not bad else "BAD " + "; ".join(bad))
')"
  if [[ "$eqres" != OK* ]]; then gate_fail G20 "batch-16 vs batch-1 identity with the new routes ON: ${eqres#BAD }"; return 1; fi

  # (iv)+(v) one server lifetime running the E-like window with the routes ON
  start_server || { gate_fail G20 "server restart failed"; return 1; }
  if ! timeout 1800 python3 perf/bench_e.py --port "$PORT" --concurrency 16 --requests 45 \
        --temperature 0.0 --warmup 1 --runs 1 --json perf/report_g20.json \
        >"$ROOT/build/bench_g20.stdout" 2>"$ROOT/build/bench_g20.stderr"; then
    gate_fail G20 "G20 E-like window failed: $(tail -2 "$ROOT/build/bench_g20.stderr" | tr '\n' ' ')"
    stop_server
    assert_clean_stop G20 "G20 shutdown (after failure)" || true
    return 1
  fi
  local live
  live="$(python3 - <<'PY'
import json, sys
d = json.load(open("perf/report_g20.json"))
base = json.load(open("perf/baseline_v12.json"))
bad = []
launches = float(d.get("avg_aclnn_launches_per_tick") or 0)
ops = float(d.get("avg_top_level_ops_per_tick") or 0)
bl = float(base.get("avg_aclnn_launches_per_tick_c16_e_like") or 0)
bo = float(base.get("avg_top_level_ops_per_tick_c16_e_like") or 0)
if launches <= 0: bad.append("avg_aclnn_launches_per_tick missing")
if launches >= 783.0:
    bad.append("avg_aclnn_launches_per_tick %.2f >= the re-tightened G18 bound 783" % launches)
if bl > 0 and launches >= bl:
    bad.append("avg_aclnn_launches_per_tick %.2f is not strictly below baseline_v12 %.2f" % (launches, bl))
if ops >= 660.0:
    bad.append("avg_top_level_ops_per_tick %.2f >= the re-tightened G18 bound 660" % ops)
if bo > 0 and ops >= bo:
    bad.append("avg_top_level_ops_per_tick %.2f is not strictly below baseline_v12 %.2f" % (ops, bo))
if d.get("device_allocation_count_delta") != 0:
    bad.append("device_allocation_count_delta %r != 0 over the window" % d.get("device_allocation_count_delta"))
if d.get("kv_free_blocks") != 4096:
    bad.append("kv_free_blocks %r != 4096 after the window" % d.get("kv_free_blocks"))
if d.get("error_rate") != 0.0: bad.append("error_rate %r != 0.0" % d.get("error_rate"))
for k, want in (("paged_kv_write_route", "merged_index_copy_adjacent"),
                ("paged_kv_gather_route", "merged_index_select"),
                ("prefill_mask_route", "head_expanded_single_add"),
                ("op_cache_route", "eager"), ("graph_route", "eager")):
    if d.get(k) != want: bad.append("%s=%r, expected %r" % (k, d.get(k), want))
if (d.get("prefill_mask_expanded_calls") or 0) <= 0:
    bad.append("prefill_mask_expanded_calls %r: the A5 route was never used"
               % d.get("prefill_mask_expanded_calls"))
lh, lhs = d.get("launch_hist") or {}, d.get("launch_hist_sum")
if isinstance(lhs, int) and lh and sum(lh.values()) != lhs:
    bad.append("sum(launch_hist) %d != launch_hist_sum %d" % (sum(lh.values()), lhs))
if bad:
    print("BAD " + "; ".join(bad[:6]))
else:
    print("OK launches/tick %.2f (baseline_v12 %.2f, bound 783), ops/tick %.2f (baseline %.2f, "
          "bound 660), alloc_delta %s, kv_free_blocks %s, e_like %.1f tok/s, expanded/per-head "
          "prefill mask calls %s/%s"
          % (launches, bl, ops, bo, d.get("device_allocation_count_delta"),
             d.get("kv_free_blocks"), float(d.get("e_like_tokens_per_sec") or 0),
             d.get("prefill_mask_expanded_calls"), d.get("prefill_mask_per_head_calls")))
PY
)"
  stop_server
  assert_clean_stop G20 "G20 E-like window shutdown" || return 1
  if [[ "$live" != OK* ]]; then gate_fail G20 "${live#BAD }"; return 1; fi
  gate_ok G20 "${numeric_res#OK }; start-up parity configs still 0.000000 (<=1e-5); batch-16 == batch-1 token-identical with the new routes ON (max_observed_batch_size ${eqres#OK }); ${live#OK }; clean stop"
}

# ---------------------------------------------------------------------------
run_gate() {
  local g="$1"
  local found=0
  for x in "${GATES_IMPLEMENTED[@]}"; do [[ "$x" == "$g" ]] && found=1; done
  if [[ $found -eq 0 ]]; then
    gate_fail "$g" "gate is not implemented (a missing gate is a hard failure, never a skip)"
    return 1
  fi
  "gate_$g"
}

SELECTED=("${ALL_GATES[@]}")
if [[ -n "${GATES:-}" ]]; then
  read -r -a SELECTED <<< "$GATES"
elif [[ $# -gt 0 ]]; then
  case "$1" in
    --only) IFS=',' read -r -a SELECTED <<< "$2" ;;
    --from)
      startidx=-1
      for i in "${!ALL_GATES[@]}"; do [[ "${ALL_GATES[$i]}" == "$2" ]] && startidx=$i; done
      if [[ $startidx -lt 0 ]]; then log "unknown gate $2"; exit 2; fi
      SELECTED=("${ALL_GATES[@]:$startidx}")
      ;;
    *) log "usage: $0 [--only G1,G3] [--from G9]"; exit 2 ;;
  esac
fi

for g in "${SELECTED[@]}"; do
  run_gate "$g"
done

stop_server

PASSED=true
for g in "${SELECTED[@]}"; do
  [[ "${GATE_STATUS[$g]:-FAIL}" != "ok" ]] && PASSED=false
done

NOTES="numeric cases ${NUMERIC_CASES}/17 (G20 runs them twice: kill-switches OFF then ON, identical per-group errors); gates run: ${SELECTED[*]}; clean_stops=${CLEAN_STOPS_OK}/${CLEAN_STOPS_TOTAL}"
if [[ -f "$ROOT/build/numeric_report.json" ]]; then
  ROUTES="$(python3 -c 'import json;d=json.load(open("build/numeric_report.json"));r=d.get("routes",{});print(r.get("paged_kv_write_route","?"),r.get("paged_kv_gather_route","?"),r.get("prefill_attention_route","?"))' 2>/dev/null)"
  NOTES="$NOTES; numeric routes: $ROUTES"
fi
if [[ -n "$E_PERF_JSON" ]]; then
  DECODE_ROUTES="$(python3 -c 'import json;d=json.load(open("perf/report_e.json"));b=json.load(open("perf/baseline_v12.json"));print("decode_attention_route=%s decode_attention_group_layout=%s decode_greedy_route=%s fused_projection_route=%s fused_residual_norm_route=%s fused_residual_norm_out_route=%s qkv_prologue_route=%s rope_route=%s rope_out_route=%s swiglu_route=%s swiglu_out_route=%s attention_scale_route=%s attention_probs_route=%s attention_out_route=%s kv_write_cast_route=%s prefill_mask_route=%s paged_kv_write_route=%s paged_kv_gather_route=%s op_cache_route=%s graph_route=%s; launches/tick %.2f -> %.2f (ops/tick %.2f -> %.2f)" % (d.get("decode_attention_route"),d.get("decode_attention_group_layout"),d.get("decode_greedy_route"),d.get("fused_projection_route"),d.get("fused_residual_norm_route"),d.get("fused_residual_norm_out_route"),"none(rejected_by_prototype_PA_NZ_only)",d.get("rope_route"),d.get("rope_out_route"),d.get("swiglu_route"),d.get("swiglu_out_route"),d.get("attention_scale_route"),d.get("attention_probs_route"),d.get("attention_out_route"),d.get("kv_write_cast_route"),d.get("prefill_mask_route"),d.get("paged_kv_write_route"),d.get("paged_kv_gather_route"),d.get("op_cache_route"),d.get("graph_route"),b.get("avg_aclnn_launches_per_tick_c16_e_like"),d.get("avg_aclnn_launches_per_tick"),b.get("avg_top_level_ops_per_tick_c16_e_like"),d.get("avg_top_level_ops_per_tick")))' 2>/dev/null)"
  NOTES="$NOTES; $DECODE_ROUTES"
else
  NOTES="$NOTES; e_like=not-run"
fi
MIMIC_JSON=""
if [[ -f "$ROOT/perf/report_e_mimic.json" ]]; then
  MIMIC_JSON="$(python3 -c '
import json
d = json.load(open("perf/report_e_mimic.json"))
s = json.load(open("perf/report_e_mimic_synthetic.json"))
pl = d.get("per_level", {})
out = {
  "e_like_oracle_mimic_tokens_per_sec": d.get("primary_tokens_per_sec"),
  "e_like_oracle_mimic_tokens_per_sec_min": d.get("primary_tokens_per_sec_min"),
  "e_like_oracle_mimic_tokens_per_sec_median": d.get("primary_tokens_per_sec_median"),
  "e_like_oracle_mimic_derate": d.get("local_oracle_derate"),
  "e_like_oracle_mimic_error_rate": d.get("error_rate"),
  "e_like_oracle_mimic_prompt_set": d.get("methodology", {}).get("prompt_set"),
  "e_like_oracle_mimic_heavy_client_ms": d.get("methodology", {}).get("heavy_client_ms"),
  "e_like_oracle_mimic_ladder_repeats": d.get("methodology", {}).get("runs_per_level"),
  "e_like_oracle_mimic_ladder": {"c=1": (pl.get("c=1") or {}).get("tokens_per_sec"),
                                 "c=4": (pl.get("c=4") or {}).get("tokens_per_sec"),
                                 "c=16": (pl.get("c=16") or {}).get("tokens_per_sec")},
  "e_like_synthetic_ladder_median": s.get("primary_tokens_per_sec_median"),
  "e_like_synthetic_ladder_min": s.get("primary_tokens_per_sec_min"),
  "avg_rows_per_call": d.get("avg_rows_per_call"),
}
print(json.dumps(out))' 2>/dev/null || echo '')"
fi
if [[ "$PASSED" != "true" ]]; then
  NOTES="first failed gate $FAILED_GATE: ${GATE_DETAIL[$FAILED_GATE]}"
fi

python3 - "$PASSED" "$PERF_JSON" "$E_PERF_JSON" "$NOTES" "$MIMIC_JSON" <<'PY'
import json, sys
passed = sys.argv[1] == "true"
try:
    perf = json.loads(sys.argv[2])
except Exception:
    perf = {}
if "tokens_per_sec" not in perf:
    perf = {"tokens_per_sec": 0.0}
try:
    eperf = json.loads(sys.argv[3]) if sys.argv[3] else {}
except Exception:
    eperf = {}
if eperf:
    perf.update({k: v for k, v in eperf.items() if v is not None})
try:
    mperf = json.loads(sys.argv[5]) if len(sys.argv) > 5 and sys.argv[5] else {}
except Exception:
    mperf = {}
if mperf:
    perf.update({k: v for k, v in mperf.items() if v is not None})
print(json.dumps({"passed": passed, "perf": perf, "notes": sys.argv[4]}))
PY

[[ "$PASSED" == "true" ]] || exit 1
exit 0
