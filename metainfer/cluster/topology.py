"""GPU topology detection for worker registration.

Reports per-GPU identity (uuid, name, memory, pci bus) at worker startup so the
scoreboard can address GPU slots by logical index. The index used by
``CUDA_VISIBLE_DEVICES`` matches the index reported here.

Three backends:
- NVIDIA: ``nvidia-smi --query-gpu=index,uuid,name,memory.total,pci.bus_id``
- AMD ROCm: ``rocm-smi --showproductname`` + parse (less structured; best-effort)
- Huawei Ascend: ``npu-smi info`` + parse (box-drawn table; best-effort)

If none of the tools is on PATH, returns an empty dict — the worker can still
run CPU-only jobs.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from typing import Dict


def detect_gpu_topology() -> Dict[int, Dict[str, object]]:
    """Return ``{gpu_index: {uuid, name, total_memory_mib, pci_id}}``.

    Indexes are integers (0-based) matching ``nvidia-smi``'s reported index.
    On ROCm, where the concept of "index" is less canonical, we use the
    rendering-card index from the ordered list returned by ``rocm-smi``.
    On Ascend, we use the NPU id from ``npu-smi info``'s first column.

    Empty dict means no accelerator detected. The caller (worker registration)
    still records the worker — it just won't be selectable for accelerator-slot
    acquires.
    """
    nvidia = shutil.which("nvidia-smi")
    if nvidia:
        return _detect_nvidia(nvidia)
    rocm = shutil.which("rocm-smi") or _find_rocm_smi_fallback()
    if rocm:
        return _detect_rocm(rocm)
    npu = shutil.which("npu-smi") or _find_npu_smi_fallback()
    if npu:
        return _detect_npu(npu)
    return {}


def _find_npu_smi_fallback() -> str | None:
    """Ascend ``npu-smi`` fallback paths (mirrors the ROCm pattern)."""
    import os
    for cand in ("/usr/local/sbin/npu-smi", "/usr/local/bin/npu-smi",
                 "/usr/sbin/npu-smi", "/usr/bin/npu-smi"):
        if os.path.exists(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def _find_rocm_smi_fallback() -> str | None:
    """Mirror metainfer.orchestrator.gpu_preflight._find_rocm_smi without importing it.

    We avoid the import to keep ``metainfer.cluster`` free of dependencies on
    ``metainfer.orchestrator`` (orchestrator is a higher layer).
    """
    import os
    for cand in ("/opt/dtk/bin/rocm-smi", "/usr/bin/rocm-smi"):
        if os.path.exists(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def _detect_nvidia(nvidia_smi: str) -> Dict[int, Dict[str, object]]:
    try:
        proc = subprocess.run(
            [nvidia_smi,
             "--query-gpu=index,uuid,name,memory.total,pci.bus_id",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
    except (subprocess.SubprocessError, OSError):
        return {}

    topo: Dict[int, Dict[str, object]] = {}
    for line in proc.stdout.splitlines():
        parts = [c.strip() for c in line.split(",")]
        if len(parts) < 5:
            continue
        try:
            idx = int(parts[0])
        except ValueError:
            continue
        # memory.total comes back as "24576" (Mib) with nounits
        try:
            mem_mib = int(parts[3])
        except ValueError:
            mem_mib = 0
        topo[idx] = {
            "uuid": parts[1],
            "name": parts[2],
            "total_memory_mib": mem_mib,
            "pci_id": parts[4],
        }
    return topo


def _detect_rocm(rocm_smi: str) -> Dict[int, Dict[str, object]]:
    """Best-effort ROCm topology via rocm-smi.

    Format varies across versions. We try ``--showproductname --json`` first
    (newer builds), fall back to plain text parsing.
    """
    # Try JSON output (modern rocm-smi).
    try:
        proc = subprocess.run(
            [rocm_smi, "--showproductname", "--json"],
            capture_output=True, text=True, timeout=10,
        )
        if proc.returncode == 0 and proc.stdout.strip().startswith("{"):
            import json
            data = json.loads(proc.stdout)
            topo: Dict[int, Dict[str, object]] = {}
            for card_key, card_data in data.items():
                # card_key like "card0"
                num = "".join(c for c in card_key if c.isdigit())
                if not num:
                    continue
                idx = int(num)
                topo[idx] = {
                    "uuid": str(card_data.get("GUID", card_key)),
                    "name": str(card_data.get("Card series", card_data.get("Card model", "unknown"))),
                    "total_memory_mib": _parse_rocm_mem(card_data.get("Memory total (RAM)")),
                    "pci_id": str(card_data.get("PCI Bus", "")),
                }
            return topo
    except (subprocess.SubprocessError, OSError, ValueError):
        pass
    return {}


def _parse_rocm_mem(s: object) -> int:
    """Parse strings like "16384MB" or "16 GiB" → MiB integer."""
    if not isinstance(s, str):
        return 0
    s = s.strip()
    # Strip common unit suffixes; result is interpreted as MiB.
    for suffix in ("MiB", "MB", "GiB", "GB"):
        if s.endswith(suffix):
            try:
                v = float(s[:-len(suffix)].strip())
            except ValueError:
                return 0
            if suffix in ("GiB", "GB"):
                v *= 1024
            return int(v)
    try:
        return int(float(s))
    except ValueError:
        return 0


def _detect_npu(npu_smi: str) -> Dict[int, Dict[str, object]]:
    """Best-effort Ascend NPU topology via ``npu-smi info``.

    ``npu-smi`` has no CSV/JSON output, so we parse the box-drawn table. Each
    NPU contributes two row shapes:

        | <npu_id> <name>   | <health> | <power> <temp> ... |     (name row)
        | <npu_id> <chip>   | <bus-id> | <aicore> <mem> ... |     (chip row)

    Name and memory are best-effort; the index comes from the first column.
    """
    try:
        proc = subprocess.run(
            [npu_smi, "info"], capture_output=True, text=True, timeout=10,
        )
    except (subprocess.SubprocessError, OSError):
        return {}
    return parse_npu_smi_info(proc.stdout)


def parse_npu_smi_info(output: str) -> Dict[int, Dict[str, object]]:
    """Parse ``npu-smi info`` text → ``{npu_id: {uuid, name, ...}}``.

    Pure function so it is unit-testable without a real NPU. The first cell
    packs ``"<npu_id>  <descriptor>"``; a non-numeric descriptor is the
    product name (e.g. ``910B``), a numeric one is the chip id. The largest
    ``used / total`` pair on a row is taken as total device memory.
    """
    topo: Dict[int, Dict[str, object]] = {}
    for line in output.splitlines():
        if "|" not in line:
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if not cells:
            continue
        head = cells[0].split()
        if not head or not head[0].isdigit():
            continue
        idx = int(head[0])
        entry = topo.setdefault(
            idx,
            {"uuid": f"npu-{idx}", "name": None,
             "total_memory_mib": 0, "pci_id": ""},
        )
        descriptor = head[1] if len(head) > 1 else ""
        if descriptor and not descriptor.isdigit():
            entry["name"] = descriptor
        bus = re.search(
            r"\b([0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-9a-fA-F])\b",
            line,
        )
        if bus and not entry["pci_id"]:
            entry["pci_id"] = bus.group(1)
        for _used, total in re.findall(r"(\d+)\s*/\s*(\d+)", line):
            total_i = int(total)
            if total_i > int(entry["total_memory_mib"] or 0):
                entry["total_memory_mib"] = total_i
    return topo
