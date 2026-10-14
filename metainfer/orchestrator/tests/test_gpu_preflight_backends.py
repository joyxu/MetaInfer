"""Backend-selection tests for the shared GPU preflight.

The preflight must pick the tool that matches the host: nvidia-smi, rocm-smi,
or (Ascend) npu-smi. We stub the detectors so no real device is required.
"""

from __future__ import annotations

from metainfer.orchestrator import gpu_preflight as gp


def _only(monkeypatch, tool):
    monkeypatch.setattr(gp, "_find_nvidia_smi", lambda: tool if tool == "nvidia-smi" else None)
    monkeypatch.setattr(gp, "_find_rocm_smi", lambda: tool if tool == "rocm-smi" else None)
    monkeypatch.setattr(gp, "_find_npu_smi", lambda: tool if tool == "npu-smi" else None)


def test_preflight_prefers_nvidia(monkeypatch):
    _only(monkeypatch, "nvidia-smi")
    seen = {}

    def fake(tool):
        seen["tool"] = tool
        return []

    monkeypatch.setattr(gp, "_list_nvidia_occupants", fake)
    monkeypatch.setattr(gp, "_list_rocm_occupants", lambda _t: [])
    monkeypatch.setattr(gp, "_list_npu_occupants", lambda _t: [])
    result = gp.preflight_gpu(label="test")
    assert result.tool == "nvidia-smi"
    assert seen["tool"] == "nvidia-smi"


def test_preflight_uses_npu_when_only_npu_present(monkeypatch):
    _only(monkeypatch, "npu-smi")
    seen = {}

    def fake(tool):
        seen["tool"] = tool
        return []

    monkeypatch.setattr(gp, "_list_nvidia_occupants", lambda _t: [])
    monkeypatch.setattr(gp, "_list_rocm_occupants", lambda _t: [])
    monkeypatch.setattr(gp, "_list_npu_occupants", fake)
    result = gp.preflight_gpu(label="test")
    assert result.tool == "npu-smi"
    assert seen["tool"] == "npu-smi"
    assert result.occupants == []


def test_find_npu_smi_respects_path(monkeypatch):
    monkeypatch.setattr(gp.shutil, "which", lambda name: "/opt/bin/npu-smi" if name == "npu-smi" else None)
    assert gp._find_npu_smi() == "/opt/bin/npu-smi"
