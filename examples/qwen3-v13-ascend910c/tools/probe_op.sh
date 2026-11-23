#!/usr/bin/env bash
# Iteration-10 W0.3: run ONE candidate-op probe in a forked child under a hard
# watchdog.  A timeout, a signal kill or a non-zero exit are ALL treated as
# "ok:false" -- the serving process may never launch an op this wrapper did not
# verify.  Diagnostic tool, not a gate: it never launches msprof and never
# touches another process (it kills only the PID it started).
#
# Usage: tools/probe_op.sh <name> [timeout_seconds]
#        tools/probe_op.sh --all
set -uo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${ROOT}/build/metainfer_cpp_server"
OUTDIR="${ROOT}/build/probes"
mkdir -p "${OUTDIR}"

if [[ ! -x "${BIN}" ]]; then
  echo "missing ${BIN}; run bash build.sh first" >&2
  exit 2
fi

run_one() {
  local name="$1"
  local tmo="${2:-10}"
  local json="${OUTDIR}/${name}.json"
  rm -f "${json}"
  local t0 t1 rc
  t0=$(date +%s.%N)
  timeout -s KILL "${tmo}" "${BIN}" --probe-op="${name}" --probe-json="${json}" \
      >"${OUTDIR}/${name}.stdout" 2>"${OUTDIR}/${name}.stderr"
  rc=$?
  t1=$(date +%s.%N)
  local wall
  wall=$(python3 -c "print('%.3f' % (${t1} - ${t0}))" 2>/dev/null || echo "?")
  if [[ ${rc} -eq 137 || ${rc} -eq 124 ]]; then
    # Watchdog kill / timeout: no verdict may be trusted, and none is claimed.
    python3 - "$json" "$name" "$wall" <<'PY'
import json, sys
path, name, wall = sys.argv[1], sys.argv[2], sys.argv[3]
try:
    with open(path) as f: partial = json.load(f)
except Exception:
    partial = {}
partial["op"] = name
partial["ok"] = False
partial["reason"] = ("watchdog: the child was SIGKILLed after %s s (a hang is a rejection; "
                     "partial verdicts below are evidence only)" % wall)
partial.setdefault("extra", {})["watchdog_kill"] = True
partial["extra"]["wall_s"] = wall
with open(path, "w") as f: json.dump(partial, f, indent=2)
print(json.dumps(partial, indent=2))
PY
    echo "PROBE ${name}: TIMEOUT/KILL after ${wall}s -> ok:false" >&2
    return 1
  fi
  if [[ ! -s "${json}" ]]; then
    echo "{\"op\": \"${name}\", \"ok\": false, \"reason\": \"child produced no verdict (rc=${rc})\"}" \
      > "${json}"
  fi
  if [[ ${rc} -ne 0 ]]; then
    echo "PROBE ${name}: rc=${rc} wall=${wall}s -> ok:false" >&2
    cat "${json}"
    return 1
  fi
  echo "PROBE ${name}: rc=0 wall=${wall}s -> ok:true" >&2
  cat "${json}"
  return 0
}

if [[ "${1:-}" == "--all" ]]; then
  FAIL=0
  for n in mm_fp16_out add_rms_norm_cast swi_glu rope_with_sin_cos_cache bmm_f16_out softmax_f16_out \
           rms_norm_f16_out qkv_rms_norm_rope_cache gather_pa_kv_cache \
           fused_infer_attention_score_v4 fused_infer_attention_score_v5 aclgraph_capture; do
    run_one "$n" 10 || FAIL=$((FAIL + 1))
    echo
  done
  echo "probes failing/not-usable: ${FAIL}" >&2
  exit 0
fi

if [[ $# -lt 1 ]]; then
  echo "usage: $0 <name>|--all [timeout_seconds]" >&2
  exit 2
fi
run_one "$1" "${2:-10}"
