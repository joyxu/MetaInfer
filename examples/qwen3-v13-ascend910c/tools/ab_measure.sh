#!/usr/bin/env bash
# Iteration-10 A/B measurement helper (diagnostic, not a gate).
# Usage: tools/ab_measure.sh <label> [--skip-fixed]
# Starts ONE server on a probed-free ephemeral port in THIS shell, runs the
# E-like objective (3 runs) and the fixed 128/128 floor (3 runs), snapshots
# /v1/models before and after, then SIGTERMs the exact PID it started and waits.
set -uo pipefail

LABEL="${1:-candidate}"
SKIP_FIXED="${2:-}"
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${ROOT}/perf/ab_${LABEL}"

free_port() {
  python3 -c "import socket;s=socket.socket();s.bind(('127.0.0.1',0));print(s.getsockname()[1]);s.close()"
}

PORT="$(free_port)"
SERVER_BIN="${ROOT}/build/metainfer_cpp_server"
if [[ ! -x "${SERVER_BIN}" ]]; then
  echo "missing binary; run bash build.sh first" >&2
  exit 2
fi

rm -f "${OUT}_server.stderr" "${OUT}_e.json" "${OUT}_fixed.json" "${OUT}_models_before.json" \
      "${OUT}_models_after.json"

bash "${ROOT}/serve.sh" "${PORT}" >"${OUT}_server.stdout" 2>"${OUT}_server.stderr" &
SERVER_PID=$!
cleanup() {
  if ps -p "${SERVER_PID}" >/dev/null 2>&1; then
    kill -TERM "${SERVER_PID}" 2>/dev/null || true
    for _ in $(seq 1 20); do
      ps -p "${SERVER_PID}" >/dev/null 2>&1 || break
      sleep 0.5
    done
    if ps -p "${SERVER_PID}" >/dev/null 2>&1; then
      kill -9 "${SERVER_PID}" 2>/dev/null || true
      wait "${SERVER_PID}" 2>/dev/null || true
      echo "AB: server needed SIGKILL" >&2
    else
      wait "${SERVER_PID}" 2>/dev/null
      echo "AB: server exit=$?"
    fi
  fi
}
trap cleanup EXIT INT TERM

READY=0
for _ in $(seq 1 240); do
  if ! ps -p "${SERVER_PID}" >/dev/null 2>&1; then
    echo "AB: server died during startup; tail of stderr:" >&2
    tail -30 "${OUT}_server.stderr" >&2
    exit 3
  fi
  if curl -sf "http://127.0.0.1:${PORT}/v1/models" -o "${OUT}_models_before.json" 2>/dev/null; then
    READY=1
    break
  fi
  sleep 0.5
done
if [[ "${READY}" != "1" ]]; then
  echo "AB: server not ready in 120 s" >&2
  tail -30 "${OUT}_server.stderr" >&2
  exit 4
fi

python3 "${ROOT}/perf/bench_e.py" --port "${PORT}" --concurrency 16 --requests 45 \
  --temperature 0 --warmup 1 --runs "${AB_RUNS:-3}" --json "${OUT}_e.json" >"${OUT}_e.stdout" 2>"${OUT}_e.stderr"
E_RC=$?
echo "AB: bench_e rc=${E_RC}"

if [[ "${SKIP_FIXED}" != "--skip-fixed" ]]; then
  python3 "${ROOT}/perf/bench.py" --port "${PORT}" --concurrency 16 --input-tokens 128 \
    --output-tokens 128 --temperature 0 --warmup 3 --runs "${AB_RUNS:-3}" --skip-slope \
    --skip-single-stream \
    --json "${OUT}_fixed.json" >"${OUT}_fixed.stdout" 2>"${OUT}_fixed.stderr"
  F_RC=$?
  echo "AB: bench rc=${F_RC}"
fi

curl -sf "http://127.0.0.1:${PORT}/v1/models" -o "${OUT}_models_after.json" || true

python3 - "$LABEL" "${OUT}" "${E_RC}" <<'PY'
import json, sys, os
label, out, e_rc = sys.argv[1], sys.argv[2], sys.argv[3]
def load(p):
    try:
        with open(p) as f: return json.load(f)
    except Exception: return {}
e = load(out + "_e.json"); f = load(out + "_fixed.json")
after = load(out + "_models_after.json")
md = {}
try: md = after["data"][0].get("metainfer", {})
except Exception: md = {}
print("=== AB %-22s ===" % label)
print("e_like_tok_s      %.2f  err=%.4f  runs=%s" % (
    e.get("e_like_tokens_per_sec", 0.0), e.get("error_rate", -1),
    [round(r.get("tokens_per_sec",0),1) for r in e.get("runs", [])]))
print("fixed_tok_s       %.2f  err=%.4f" % (
    f.get("tokens_per_sec", 0.0), f.get("error_rate", -1)))
for k in ("avg_top_level_ops_per_tick","avg_aclnn_launches_per_tick","avg_forward_ms",
          "avg_rows_per_call","mixed_ticks_delta","model_batch_calls_delta",
          "prefill_batch_calls_delta","decode_batch_calls_delta","mixed_batch_calls_delta",
          "device_allocation_count_delta","kv_free_blocks"):
    if k in e: print("%-18s %s" % (k, e[k]))
for k in ("decode_attention_route","decode_attention_group_layout","fused_projection_route",
          "fused_residual_norm_route","qkv_prologue_route","rope_route","swiglu_route",
          "paged_kv_write_route","paged_kv_gather_route","graph_route","shape_warmup"):
    if k in md: print("%-18s %s" % (k, md[k]))
if "launch_hist" in md: print("launch_hist         %s" % json.dumps(md["launch_hist"]))
print("bench_e rc=%s" % e_rc)
PY
