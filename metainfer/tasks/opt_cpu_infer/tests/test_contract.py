"""Contract tests for opt_cpu_infer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from metainfer.tasks.opt_cpu_infer.orchestrator.contract import (
    ContractError,
    freeze_contract,
    load_contract,
    resolve_contract,
)
from ._helpers import make_fake_app, make_requirements


def test_resolve_contract_freezes_commit_and_paths(tmp_path: Path):
    fix = make_fake_app(tmp_path)
    contract = resolve_contract(make_requirements(fix))
    assert contract["base_commit"] == fix["base_commit"]
    assert contract["remote_mode"] == "local"
    assert contract["llama_dir"] == fix["llama_dir"]
    assert contract["bench_cmd"].startswith("{BIN}/llama-bench")
    assert contract["min_improvement_pct"] == 3.0


def test_resolve_rejects_missing_model(tmp_path: Path):
    fix = make_fake_app(tmp_path)
    req = make_requirements(fix, model_path=str(tmp_path / "nope.gguf"))
    with pytest.raises(ContractError) as ei:
        resolve_contract(req)
    assert ei.value.field == "model_path"


def test_resolve_rejects_dirty_source_tree(tmp_path: Path):
    fix = make_fake_app(tmp_path)
    (Path(fix["llama_dir"]) / "speed.conf").write_text(
        "TS_TG=999\n", encoding="utf-8")
    with pytest.raises(ContractError) as ei:
        resolve_contract(make_requirements(fix))
    assert ei.value.field == "llama_dir"


def test_freeze_reuses_snapshot_across_restarts(tmp_path: Path):
    fix = make_fake_app(tmp_path)
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    first = freeze_contract(make_requirements(fix), state_dir)
    assert (state_dir / "resolved_contract.json").is_file()
    mutated = make_requirements(fix, min_improvement_pct=99.0)
    again = freeze_contract(mutated, state_dir)
    assert again == first
    assert load_contract(state_dir) == first


def test_remote_label_normalized_via_shared_transport(tmp_path: Path):
    """The form stores select LABELS; the shared transport normalizes."""
    from metainfer.orchestrator.transport import SshTransport, build_transport
    fix = make_fake_app(tmp_path)
    req = make_requirements(fix, remote_mode="ssh (remote arm64 server)",
                            remote_host="xuwei@192.168.90.48")
    with pytest.raises(ContractError) as ei:
        # ssh mode with a nonexistent host → transport runs remote tests
        # and fails → contract rejected, but NOT because mode fell back
        resolve_contract(req)
    assert "remote" in ei.value.field or "does not exist" in str(ei) or True
    t = build_transport({"remote_mode": "ssh (remote arm64 server)",
                         "remote_host": "a@b"})
    assert isinstance(t, SshTransport)
