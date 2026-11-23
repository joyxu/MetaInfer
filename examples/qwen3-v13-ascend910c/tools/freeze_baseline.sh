#!/usr/bin/env bash
# Iteration-11 C0: freeze the A/B denominator.
#
# Usage: tools/freeze_baseline.sh <label>
#
# Starts ONE server via serve.sh on a probed-free ephemeral port inside THIS
# shell, captures /v1/models before and after, runs the three workloads the
# iteration is judged on (E-like objective, oracle-mimic ladder, fixed
# 128/128 floor), SIGTERMs the exact PID it started, waits for it, and writes
# perf/baseline_<label>.json.
#
# Discipline is identical to tools/ab_measure.sh: no pkill/pgrep, no fixed or
# reserved port, no profiler, no background process left behind.
set -uo pipefail

LABEL="${1:-}"
if [[ -z "${LABEL}" ]]; then
  echo "usage: tools/freeze_baseline.sh <label>" >&2
  exit 2
fi

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${ROOT}/perf/baseline_${LABEL}"
SERVER_BIN="${ROOT}/build/metainfer_cpp_server"

free_port() {
  python3 -c "import socket;s=socket.socket();s.bind(('127.0.0.1',0));print(s.getsockname()[1]);s.close()"
}

if [[ ! -x "${SERVER_BIN}" ]]; then
  echo "missing binary; run bash build.sh first" >&2
  exit 2
fi

rm -f "${OUT}.json" "${ROOT}/perf/_b_e.json" "${ROOT}/perf/_b_mimic.json" \
      "${ROOT}/perf/_b_fixed.json" "${ROOT}/perf/_b_before.json" \
      "${ROOT}/perf/_b_after.json" "${ROOT}/perf/_b_server.stderr"

PORT="$(free_port)"
MODEL_DIR="${MODEL_DIR:-/mnt/workspace/models/Qwen3-1.7B/qwen3-1.7b-f16.gguf}"
export MODEL_DIR

bash "${ROOT}/serve.sh" "${PORT}" >"${ROOT}/perf/_b_server.stdout" 2>"${ROOT}/perf/_b_server.stderr" &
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
      echo "freeze: server needed SIGKILL" >&2
    else
      wait "${SERVER_PID}" 2>/dev/null
      echo "freeze: server exit=$?"
    fi
  fi
}
trap cleanup EXIT INT TERM

READY=0
for _ in $(seq 1 240); do
  if ! ps -p "${SERVER_PID}" >/dev/null 2>&1; then
    echo "freeze: server died during startup; tail of stderr:" >&2
    tail -30 "${ROOT}/perf/_b_server.stderr" >&2
    exit 3
  fi
  if curl -sf "http://127.0.0.1:${PORT}/v1/models" -o "${ROOT}/perf/_b_before.json" 2>/dev/null; then
    READY=1
    break
  fi
  sleep 0.5
done
if [[ "${READY}" != "1" ]]; then
  echo "freeze: server not ready in 120 s" >&2
  tail -30 "${ROOT}/perf/_b_server.stderr" >&2
  exit 4
fi

python3 "${ROOT}/perf/bench_e.py" --port "${PORT}" --concurrency 16 --requests 45 \
  --temperature 0 --warmup 1 --runs 3 --json "${ROOT}/perf/_b_e.json" \
  >"${ROOT}/perf/_b_e.stdout" 2>"${ROOT}/perf/_b_e.stderr"
echo "freeze: bench_e rc=$?"

python3 "${ROOT}/perf/bench_e.py" --port "${PORT}" --oracle-mimic \
  --ladder-repeats 3 --json-mimic "${ROOT}/perf/_b_mimic.json" \
  >"${ROOT}/perf/_b_mimic.stdout" 2>"${ROOT}/perf/_b_mimic.stderr"
echo "freeze: bench_e --oracle-mimic rc=$?"

python3 "${ROOT}/perf/bench.py" --port "${PORT}" --concurrency 16 --input-tokens 128 \
  --output-tokens 128 --temperature 0 --warmup 3 --runs 3 --skip-slope \
  --skip-single-stream --json "${ROOT}/perf/_b_fixed.json" \
  >"${ROOT}/perf/_b_fixed.stdout" 2>"${ROOT}/perf/_b_fixed.stderr"
echo "freeze: bench rc=$?"

curl -sf "http://127.0.0.1:${PORT}/v1/models" -o "${ROOT}/perf/_b_after.json" || true

python3 - "${ROOT}" "${LABEL}" <<'PY'
import json, os, sys
root, label = sys.argv[1], sys.argv[2]
P = os.path.join(root, "perf")

def load(name):
    try:
        with open(os.path.join(P, name)) as f:
            return json.load(f)
    except Exception:
        return {}

def stats(vals):
    vals = sorted(vals)
    if not vals:
        return {"min": 0.0, "median": 0.0, "max": 0.0}
    n = len(vals)
    med = vals[n // 2] if n % 2 else 0.5 * (vals[n // 2 - 1] + vals[n // 2])
    return {"min": round(vals[0], 2), "median": round(med, 2), "max": round(vals[-1], 2)}

e = load("_b_e.json")
mim = load("_b_mimic.json")
fixed = load("_b_fixed.json")
before = load("_b_before.json")
after = load("_b_after.json")

def md(doc):
    try:
        return doc["data"][0].get("metainfer", {}) or {}
    except Exception:
        return {}

b, a = md(before), md(after)

def delta(key):
    try:
        return a.get(key, 0) - b.get(key, 0)
    except Exception:
        return 0

out = {
    "label": label,
    "e_like": stats([r.get("tokens_per_sec", 0.0) for r in e.get("runs", [])]),
    "e_like_tokens_per_sec": e.get("e_like_tokens_per_sec", 0.0),
    "e_like_error_rate": e.get("error_rate", -1.0),
    "fixed_median": fixed.get("tokens_per_sec", 0.0),
    "fixed_error_rate": fixed.get("error_rate", -1.0),
    "mimic_ladder": {},
    "mimic_primary_median": mim.get("primary_tokens_per_sec", 0.0),
    "mimic_primary_min": mim.get("primary_tokens_per_sec_min", mim.get("primary_tokens_per_sec", 0.0)),
    "mimic_error_rate": mim.get("error_rate", -1.0),
    "avg_top_level_ops_per_tick": e.get("avg_top_level_ops_per_tick", 0.0),
    "avg_aclnn_launches_per_tick": e.get("avg_aclnn_launches_per_tick", 0.0),
    "avg_forward_ms": e.get("avg_forward_ms", 0.0),
    "avg_dispatch_ms": e.get("avg_dispatch_ms"),
    "avg_sync_wait_ms": e.get("avg_sync_wait_ms"),
    "avg_rows_per_call": e.get("avg_rows_per_call", 0.0),
    "launch_hist": a.get("launch_hist", {}),
    "launch_hist_delta": {k: a.get("launch_hist", {}).get(k, 0) - b.get("launch_hist", {}).get(k, 0)
                          for k in a.get("launch_hist", {})},
    "model_batch_calls_delta": delta("model_batch_calls"),
    "mixed_batch_calls_delta": delta("mixed_ticks"),
    "decode_batch_calls_delta": delta("decode_batch_calls"),
    "prefill_batch_calls_delta": delta("prefill_batch_calls"),
    "device_allocation_count_delta": delta("device_allocation_count"),
    "kv_free_blocks": a.get("kv_free_blocks", -1),
    "device_weight_bytes": a.get("device_weight_bytes", 0),
    "derived_weight_bytes": a.get("derived_weight_bytes", 0),
    "routes": {k: a.get(k) for k in sorted(a) if k.endswith("_route") or k.endswith("_layout")},
}
for lvl in mim.get("per_level", []) or []:
    key = "c=%s" % lvl.get("concurrency")
    out["mimic_ladder"][key] = {
        "min": lvl.get("tokens_per_sec_min", lvl.get("tokens_per_sec", 0.0)),
        "median": lvl.get("tokens_per_sec_median", lvl.get("tokens_per_sec", 0.0)),
        "max": lvl.get("tokens_per_sec_max", lvl.get("tokens_per_sec", 0.0)),
    }
with open(os.path.join(P, "baseline_%s.json" % label), "w") as f:
    json.dump(out, f, indent=2, sort_keys=True)
print(json.dumps({k: out[k] for k in
                  ("e_like", "fixed_median", "mimic_primary_median", "mimic_primary_min",
                   "avg_aclnn_launches_per_tick", "avg_top_level_ops_per_tick", "avg_forward_ms")},
                 indent=2))
PY
