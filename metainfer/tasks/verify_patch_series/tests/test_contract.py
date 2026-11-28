"""Contract freezing tests for verify_patch_series."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from metainfer.tasks.verify_patch_series.orchestrator.contract import (
    ContractError,
    freeze_contract,
    load_contract,
    resolve_contract,
)
from ._helpers import make_kernel_repo, make_requirements, write_state_bundle


def test_resolve_contract_freezes_base_commit(tmp_path: Path):
    fix = make_kernel_repo(tmp_path)
    req = make_requirements(fix)
    contract = resolve_contract(req)
    assert contract["base_commit"] == fix["base_commit"]
    assert contract["patch_files"] == [str(fix["patch"])]
    assert contract["arch"] == "arm64"
    assert contract["build_targets"] == ["dtbs"]
    assert contract["frozen_repro_cmd"] == []
    assert contract["max_iterations"] == 3


def test_resolve_rejects_missing_series(tmp_path: Path):
    fix = make_kernel_repo(tmp_path)
    req = make_requirements(fix, patch_series_path=str(tmp_path / "nope"))
    with pytest.raises(ContractError) as ei:
        resolve_contract(req)
    assert ei.value.field == "patch_series_path"


def test_resolve_rejects_non_git_kernel(tmp_path: Path):
    fix = make_kernel_repo(tmp_path)
    plain = tmp_path / "plain"
    plain.mkdir()
    req = make_requirements(fix, kernel_source=str(plain))
    with pytest.raises(ContractError) as ei:
        resolve_contract(req)
    assert ei.value.field == "kernel_source"


def test_freeze_contract_persists_and_reuses_snapshot(tmp_path: Path):
    fix = make_kernel_repo(tmp_path)
    req = make_requirements(fix)
    bundle = write_state_bundle(tmp_path, req)
    state_dir = bundle["state_dir"]

    first = freeze_contract(req, state_dir)
    assert (state_dir / "resolved_contract.json").is_file()

    # A restart (different answers on disk) must NOT re-resolve: the
    # frozen snapshot is the authority.
    mutated = make_requirements(fix, build_targets="vmlinux")
    again = freeze_contract(mutated, state_dir)
    assert again == first
    assert load_contract(state_dir) == first

    # identity check: the snapshot is plain JSON
    raw = json.loads(
        (state_dir / "resolved_contract.json").read_text(encoding="utf-8")
    )
    assert raw["base_commit"] == fix["base_commit"]


def test_freeze_contract_bad_base_ref_rejected(tmp_path: Path):
    fix = make_kernel_repo(tmp_path)
    req = make_requirements(fix, base_commit="deadbeefdead")
    with pytest.raises(ContractError) as ei:
        resolve_contract(req)
    assert ei.value.field == "base_commit"
