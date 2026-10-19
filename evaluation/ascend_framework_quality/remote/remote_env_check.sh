#!/usr/bin/env bash
# Ascend A3 / CANNLab environment check — run ON the remote host.
#   bash remote_env_check.sh
# Read-only: it queries devices, env vars and tools; it changes nothing.
set -u
hr() { printf '\n== %s ==\n' "$1"; }

hr "host"
hostname 2>/dev/null; uname -a 2>/dev/null

hr "NPU devices"
if command -v npu-smi >/dev/null 2>&1; then
    npu-smi info 2>&1 | head -40
else
    echo "npu-smi NOT found on PATH (driver/CANN not sourced?)"
fi

hr "device nodes"
ls -l /dev/davinci* /dev/davinci_manager /dev/hisi_hdc 2>/dev/null | head -20 || echo "(none found)"

hr "CANN environment"
echo "ASCEND_HOME_PATH=${ASCEND_HOME_PATH:-<unset>}"
echo "ASCEND_OPP_PATH=${ASCEND_OPP_PATH:-<unset>}"
for d in /usr/local/Ascend/ascend-toolkit/latest \
         /usr/local/Ascend/latest; do
    if [ -e "$d" ]; then echo "toolkit: $d -> $(readlink -f "$d" 2>/dev/null)"; fi
done
if [ -f /usr/local/Ascend/ascend-toolkit/latest/version.cfg ]; then
    echo "--- version.cfg ---"; head -5 /usr/local/Ascend/ascend-toolkit/latest/version.cfg
fi
if [ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]; then
    echo "set_env.sh present: /usr/local/Ascend/ascend-toolkit/set_env.sh"
else
    echo "set_env.sh NOT found at the default path"
fi

hr "toolchain"
for t in ccec bisheng msprof atc op_build cmake ninja git python3 pip3 node npm opencode; do
    if command -v "$t" >/dev/null 2>&1; then
        printf '%-10s %s\n' "$t" "$(command -v "$t")"
    else
        printf '%-10s (missing)\n' "$t"
    fi
done

hr "python / NPU stack"
python3 - <<'PY' 2>&1 || echo "python probe failed"
import sys
print("python", sys.version.split()[0])
for mod in ("torch", "torch_npu", "transformers", "vllm"):
    try:
        m = __import__(mod)
        print(f"{mod} {getattr(m, '__version__', '?')}")
    except Exception as exc:  # noqa: BLE001
        print(f"no {mod} ({type(exc).__name__})")
try:
    import torch, torch_npu  # noqa: F401
    print("npu available:", torch.npu.is_available())
except Exception as exc:  # noqa: BLE001
    print("npu available: unknown", exc)
PY

hr "resources"
nproc 2>/dev/null; free -g 2>/dev/null | head -2
df -h "$HOME" /tmp 2>/dev/null | head -4

hr "agent CLI (MetaInfer backend)"
if command -v opencode >/dev/null 2>&1; then
    opencode --version 2>&1 | head -1
    echo "auth/models: run 'opencode models' to confirm a provider is configured"
else
    echo "opencode NOT found (required: METAINFER_AGENT_BACKEND=opencode)"
fi
