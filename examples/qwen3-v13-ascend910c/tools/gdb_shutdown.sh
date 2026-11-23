#!/usr/bin/env bash
# Diagnostic: capture a gdb backtrace of the shutdown crash.
# Bounded; only touches PIDs started inside THIS script.
set -uo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
MODEL_GGUF="${MODEL_GGUF:-/mnt/workspace/models/Qwen3-1.7B/qwen3-1.7b-f16.gguf}"
OUT="${OUT:-build/gdb_shutdown.txt}"
ulimit -c unlimited
PORT=$(python3 -c "import socket;s=socket.socket();s.bind(('127.0.0.1',0));print(s.getsockname()[1]);s.close()")
MALLOC_CHECK_=3 MALLOC_PERTURB_=165 MODEL_DIR="$MODEL_GGUF" \
  timeout 900 bash serve.sh "$PORT" >build/gdb.stdout 2>build/gdb.stderr &
pid=$!
srv=""
for _ in $(seq 1 90); do
  srv=$(pgrep -P "$pid" -f metainfer_cpp_server | head -1 || true)
  [[ -n "$srv" ]] && break
  sleep 1
done
echo "wrapper=$pid server=$srv port=$PORT"
for _ in $(seq 1 90); do
  timeout 3 curl -sf -o /dev/null "http://127.0.0.1:$PORT/v1/models" && break
  sleep 1
done
timeout 600 python3 perf/bench.py --port "$PORT" --concurrency 16 --input-tokens 128 \
  --output-tokens 128 --temperature 0 --warmup 2 --runs 2 --skip-slope --skip-single-stream \
  --json build/gdb.perf.json >build/gdb.bench 2>&1
echo "bench_rc=$?"
timeout 300 gdb -batch -p "$srv" \
  -ex 'handle SIGTERM nostop noprint pass' \
  -ex 'continue' \
  -ex 'echo \n=== CRASH BACKTRACE ===\n' \
  -ex 'bt' \
  -ex 'echo \n=== ALL THREADS ===\n' \
  -ex 'thread apply all bt' >"$OUT" 2>&1 &
gdbpid=$!
sleep 12
kill -TERM "$srv" 2>/dev/null
wait "$gdbpid" 2>/dev/null
echo "gdb done"
for _ in $(seq 1 100); do kill -0 "$pid" 2>/dev/null || break; sleep 0.1; done
kill -9 "$pid" 2>/dev/null
wait "$pid" 2>/dev/null
echo "server exit=$?"
sed -n '1,200p' "$OUT"
