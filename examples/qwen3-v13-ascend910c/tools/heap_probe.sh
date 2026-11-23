#!/usr/bin/env bash
# W0 baseline reproduction: iterate-5 binary, repeated boot/perf/SIGTERM cycles
# under MALLOC_CHECK_=3 MALLOC_PERTURB_=165 to expose the shutdown heap race.
# Bounded: every subprocess has a timeout; the server PID is captured in THIS
# shell, killed by that exact PID, and waited for.
set -uo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
MODEL_GGUF="${MODEL_GGUF:-/mnt/workspace/models/Qwen3-1.7B/qwen3-1.7b-f16.gguf}"
CYCLES="${CYCLES:-4}"
OUT="${OUT:-build/w0_heap_cycles.log}"
MARKERS='corrupted (size|double-linked list)|malloc\(\)|free\(\): |double free|munmap_chunk|Aborted|SIGSEGV|terminate called|what\(\):|ACL ERROR|EE[0-9]{4}'
: >"$OUT"
bad=0
for c in $(seq 1 "$CYCLES"); do
  PORT=$(python3 -c "import socket;s=socket.socket();s.bind(('127.0.0.1',0));print(s.getsockname()[1]);s.close()")
  MALLOC_CHECK_=3 MALLOC_PERTURB_=165 MODEL_DIR="$MODEL_GGUF" \
    timeout 900 bash serve.sh "$PORT" >"build/cyc.$c.stdout" 2>"build/cyc.$c.stderr" &
  pid=$!
  ready=no
  for _ in $(seq 1 90); do
    if timeout 3 curl -sf -o /dev/null "http://127.0.0.1:$PORT/v1/models" 2>/dev/null; then ready=yes; break; fi
    kill -0 "$pid" 2>/dev/null || break
    sleep 1
  done
  if [[ "$ready" != "yes" ]]; then echo "cycle $c: server never became ready" | tee -a "$OUT"; bad=$((bad+1)); fi
  timeout 600 python3 perf/bench.py --port "$PORT" --concurrency 16 --input-tokens 128 \
    --output-tokens 128 --temperature 0 --warmup 2 --runs 2 --skip-slope --skip-single-stream \
    --json "build/cyc.$c.perf.json" >"build/cyc.$c.bench" 2>&1
  bench_rc=$?
  tps=$(python3 -c "import json;print(round(json.load(open('build/cyc.$c.perf.json'))['tokens_per_sec'],1))" 2>/dev/null || echo NA)
  errs=$(python3 -c "import json;print(json.load(open('build/cyc.$c.perf.json')).get('errors_total'))" 2>/dev/null || echo NA)
  kill -TERM "$pid" 2>/dev/null
  status=term
  for _ in $(seq 1 100); do kill -0 "$pid" 2>/dev/null || break; sleep 0.1; done
  if kill -0 "$pid" 2>/dev/null; then status=timeout; kill -9 "$pid" 2>/dev/null; fi
  wait "$pid" 2>/dev/null; rc=$?
  n=$(grep -cE "$MARKERS" "build/cyc.$c.stderr" 2>/dev/null || true)
  sigwait=$(grep -c "stop signal received" "build/cyc.$c.stderr" 2>/dev/null || true)
  echo "cycle $c: bench_rc=$bench_rc tps=$tps errors=$errs stop=$status exit=$rc markers=$n sigwait_path=$sigwait" | tee -a "$OUT"
  if [[ "$n" != "0" || "$status" != "term" || "$rc" != "0" ]]; then
    bad=$((bad+1))
    echo "--- first marker lines (cycle $c) ---" >>"$OUT"
    grep -nE "$MARKERS" "build/cyc.$c.stderr" | head -5 >>"$OUT" 2>/dev/null || true
    tail -6 "build/cyc.$c.stderr" >>"$OUT"
  fi
done
echo "cycles_with_defects=$bad / $CYCLES" | tee -a "$OUT"
[[ "$bad" -eq 0 ]]
