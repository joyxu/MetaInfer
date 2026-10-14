"""Tests for accelerator topology detection (NVIDIA / ROCm / Ascend)."""

from __future__ import annotations

import metainfer.cluster.topology as topology
from metainfer.cluster.topology import detect_gpu_topology, parse_npu_smi_info


NPU_SMI_SAMPLE = """\
+------------------------------------------------------------------------------------------------+
| npu-smi 23.0.3                   Version: 23.0.3                                               |
+-------------------+-----------------+--------------------------------------------------------+
| NPU     Name      | Health          | Power(W)     Temp(C)           Hugepages-Usage(page)   |
| Chip    Device    | Bus-Id          | AICore(%)    Memory-Usage(MB)   HBM-Usage(MB)           |
+===================+=================+========================================================+
| 0       910B      | OK              | 88.5         45                 0 / 0                   |
| 0       0         | 0000:82:00.0    | 0            0 / 0              1234 / 65536            |
+===================+=================+========================================================+
| 1       910B      | OK              | 91.0         47                 0 / 0                   |
| 1       0         | 0000:83:00.0    | 12           0 / 0              4096 / 65536            |
+===================+=================+========================================================+
"""


def test_parse_npu_smi_info_extracts_devices():
    topo = parse_npu_smi_info(NPU_SMI_SAMPLE)
    assert set(topo) == {0, 1}
    assert topo[0]["name"] == "910B"
    assert topo[0]["pci_id"] == "0000:82:00.0"
    assert topo[0]["total_memory_mib"] == 65536
    assert topo[0]["uuid"] == "npu-0"
    assert topo[1]["name"] == "910B"
    assert topo[1]["pci_id"] == "0000:83:00.0"


def test_detect_gpu_topology_falls_back_to_npu(monkeypatch):
    monkeypatch.setattr(
        topology.shutil, "which",
        lambda name: "npu-smi" if name == "npu-smi" else None,
    )
    monkeypatch.setattr(topology, "_find_rocm_smi_fallback", lambda: None)
    monkeypatch.setattr(topology, "_find_npu_smi_fallback", lambda: "/usr/bin/npu-smi")
    monkeypatch.setattr(topology, "_detect_npu", lambda _tool: {0: {"name": "910B"}})
    assert detect_gpu_topology() == {0: {"name": "910B"}}


def test_detect_gpu_topology_prefers_nvidia(monkeypatch):
    monkeypatch.setattr(
        topology.shutil, "which",
        lambda name: "nvidia-smi" if name == "nvidia-smi" else None,
    )
    monkeypatch.setattr(topology, "_detect_nvidia", lambda _tool: {0: {"name": "H100"}})
    monkeypatch.setattr(topology, "_detect_npu", lambda _tool: {0: {"name": "910B"}})
    assert detect_gpu_topology() == {0: {"name": "H100"}}
