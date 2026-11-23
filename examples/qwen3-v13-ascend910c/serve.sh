#!/usr/bin/env bash
# MetaInfer Qwen3-1.7B Ascend server launcher.
# Usage: serve.sh <port> [model-path]
# Model path priority: $2 -> $MODEL_DIR -> frozen default.
# Foreground exec; no daemonize; no mock fallback.
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PORT="${1:-}"
DEFAULT_MODEL_PATH="/mnt/workspace/models/Qwen3-1.7B/qwen3-1.7b-f16.gguf"
MODEL_PATH="${2:-${MODEL_DIR:-${DEFAULT_MODEL_PATH}}}"

if [[ -z "${PORT}" || ! "${PORT}" =~ ^[0-9]+$ ]] ||
   (( PORT < 1 || PORT > 65535 )); then
    echo "usage: $0 <port> [model-path]" >&2
    exit 2
fi

if [[ -d "${MODEL_PATH}" ]]; then
    mapfile -t CAND < <(find "${MODEL_PATH}" -maxdepth 1 -name '*.gguf' | sort)
    if (( ${#CAND[@]} != 1 )); then
        echo "expected exactly one .gguf in ${MODEL_PATH}, found ${#CAND[@]}" >&2
        exit 3
    fi
    MODEL_PATH="${CAND[0]}"
fi

if [[ ! -e "${MODEL_PATH}" ]]; then
    echo "model path does not exist: ${MODEL_PATH}" >&2
    exit 3
fi

if [[ -z "${ASCEND_HOME_PATH:-}" && -f /home/developer/Ascend/ascend-toolkit/latest/set_env.sh ]]; then
    # shellcheck disable=SC1091
    source /home/developer/Ascend/ascend-toolkit/latest/set_env.sh
fi

SERVER="${ROOT_DIR}/build/metainfer_cpp_server"
if [[ ! -x "${SERVER}" ]]; then
    bash "${ROOT_DIR}/build.sh"
fi

exec "${SERVER}" \
    --host 127.0.0.1 \
    --port "${PORT}" \
    --model "${MODEL_PATH}"
