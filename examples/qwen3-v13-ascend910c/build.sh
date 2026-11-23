#!/usr/bin/env bash
# SYSTEM-OWNED FILE. Generated from hardware_profiles.yaml for 'Ascend 910C'.
# Do not edit: the orchestrator regenerates this file before C/E execution.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CC_BIN="${METAINFER_ACCELERATOR_CC:-ccec}"
if ! command -v "$CC_BIN" >/dev/null 2>&1; then
  echo "required Ascend C compiler not found: $CC_BIN" >&2
  exit 127
fi
if ! command -v cmake >/dev/null 2>&1; then
  echo "required build tool not found: cmake" >&2
  exit 127
fi
if [[ ! -f "$ROOT/CMakeLists.txt" ]]; then
  echo "missing CMakeLists.txt in $ROOT" >&2
  exit 2
fi

# CANN toolkit location; the project CMakeLists is expected to consume it.
export ASCEND_HOME_PATH="${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}"
if [[ -f "$ROOT/build/CMakeCache.txt" ]]; then
  CACHE_HOME="$(sed -n 's/^CMAKE_HOME_DIRECTORY:INTERNAL=//p' "$ROOT/build/CMakeCache.txt" | head -n 1)"
  if [[ -n "$CACHE_HOME" && "$CACHE_HOME" != "$ROOT" ]]; then
    echo "discarding copied CMake cache from $CACHE_HOME" >&2
    rm -rf -- "$ROOT/build"
  fi
fi
cmake -S "$ROOT" -B "$ROOT/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD=17 -DASCEND_CANN_PACKAGE_PATH=/home/developer/Ascend/ascend-toolkit/latest
cmake --build "$ROOT/build" --parallel "${METAINFER_BUILD_JOBS:-4}"
