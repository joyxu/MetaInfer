"""Machine-gate validation tests (plan / repro / review / attribution)."""

from __future__ import annotations

import json
from pathlib import Path

from metainfer.tasks.verify_patch_series.orchestrator import validation
from ._helpers import CLAIMED_PROBLEM, make_kernel_repo, make_requirements


def _contract(tmp_path: Path):
    fix = make_kernel_repo(tmp_path)
    from metainfer.tasks.verify_patch_series.orchestrator.contract import (
        resolve_contract,
    )
    return fix, resolve_contract(make_requirements(fix))


def _write_plan(iter_dir: Path, patches=None):
    manifest = {
        "patches": patches if patches is not None else [{
            "file": "0001-add-board-b.patch",
            "subject": "arm64: dts: add board-b",
            "claimed_problem": CLAIMED_PROBLEM,
            "affected_files": ["arch/arm64/boot/dts/Makefile"],
            "checks": ["dtbs build"],
        }],
    }
    (iter_dir / "plan.md").write_text("# Plan\n\n## Matrix\n", encoding="utf-8")
    (iter_dir / "plan_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8",
    )


def test_plan_gate_passes_on_complete_manifest(tmp_path: Path):
    fix, contract = _contract(tmp_path)
    iter_dir = tmp_path / "001"
    iter_dir.mkdir()
    _write_plan(iter_dir)
    check = validation.validate_plan_artifacts(iter_dir, contract)
    assert check["passed"] is True, check["failures"]


def test_plan_gate_rejects_missing_patch_coverage(tmp_path: Path):
    fix, contract = _contract(tmp_path)
    iter_dir = tmp_path / "001"
    iter_dir.mkdir()
    # a manifest that covers a DIFFERENT file than the frozen series
    _write_plan(iter_dir, patches=[{
        "file": "9999-some-other.patch",
        "claimed_problem": CLAIMED_PROBLEM,
        "checks": ["something"],
    }])
    check = validation.validate_plan_artifacts(iter_dir, contract)
    assert check["passed"] is False
    assert any("does not cover patch file" in f for f in check["failures"])


def test_plan_gate_rejects_claimless_entries(tmp_path: Path):
    fix, contract = _contract(tmp_path)
    iter_dir = tmp_path / "001"
    iter_dir.mkdir()
    _write_plan(iter_dir, patches=[{
        "file": "0001-add-board-b.patch",
        "claimed_problem": "",
        "checks": [],
    }])
    check = validation.validate_plan_artifacts(iter_dir, contract)
    assert check["passed"] is False
    assert any("claimed_problem" in f for f in check["failures"])
    assert any("no checks planned" in f for f in check["failures"])


def test_repro_gate_contract_recipe_needs_claim_matrix(tmp_path: Path):
    fix = make_kernel_repo(tmp_path)
    from metainfer.tasks.verify_patch_series.orchestrator.contract import (
        resolve_contract,
    )
    req = make_requirements(fix, repro_cmd="test -f arch/.../board-b.dts")
    contract = resolve_contract(req)
    iter_dir = tmp_path / "001"
    iter_dir.mkdir()
    # no claim-matrix.md → gate fails even though recipe is frozen
    check = validation.validate_repro_artifact(iter_dir, contract)
    assert check["passed"] is False
    (iter_dir / "claim-matrix.md").write_text("# m\n", encoding="utf-8")
    check = validation.validate_repro_artifact(iter_dir, contract)
    assert check["passed"] is True
    assert check["repro_source"] == "contract"


def test_repro_gate_rejects_hardcoded_tree(tmp_path: Path):
    fix, contract = _contract(tmp_path)
    iter_dir = tmp_path / "001"
    repro = iter_dir / "repro"
    repro.mkdir(parents=True)
    (repro / "run.sh").write_text(
        f"#!/bin/bash\ntest -f {fix['kernel']}/arch/arm64/boot/dts/board-b.dts\n",
        encoding="utf-8",
    )
    check = validation.validate_repro_artifact(iter_dir, contract)
    assert check["passed"] is False
    assert any("hard-codes" in f for f in check["failures"])


def test_repro_gate_accepts_relative_path_script(tmp_path: Path):
    fix, contract = _contract(tmp_path)
    iter_dir = tmp_path / "001"
    repro = iter_dir / "repro"
    repro.mkdir(parents=True)
    (repro / "run.sh").write_text(
        '#!/bin/bash\n[ -f "$PWD/arch/arm64/boot/dts/board-b.dts" ] || exit 1\n',
        encoding="utf-8",
    )
    check = validation.validate_repro_artifact(iter_dir, contract)
    assert check["passed"] is True


def test_review_verdict_last_line_wins(tmp_path: Path):
    review = tmp_path / "review.md"
    review.write_text(
        "## Review\n\nVerdict: NEEDS_FIX\n\n...analysis...\n\nVerdict: PASS\n",
        encoding="utf-8",
    )
    parsed = validation.parse_review_verdict(review)
    assert parsed["verdict"] == "PASS"

    truncated = review.with_name("review2.md")
    truncated.write_text("## Review\n\nVerdict: NEEDS_FIX\n",
                         encoding="utf-8")
    assert validation.parse_review_verdict(truncated)["verdict"] == "NEEDS_FIX"

    missing = review.with_name("review3.md")
    missing.write_text("looks fine to me", encoding="utf-8")
    assert validation.parse_review_verdict(missing)["verdict"] is None

    heading = review.with_name("review4.md")
    heading.write_text("## Verdict: PASS\n", encoding="utf-8")
    assert validation.parse_review_verdict(heading)["verdict"] == "PASS"


def test_attribution_gate_requires_evidence(tmp_path: Path):
    fix, contract = _contract(tmp_path)
    attr = tmp_path / "attribution.md"
    roots = [tmp_path, fix["kernel"]]

    attr.write_text(
        "## Problem origin\nSomething happened. commit abc1234 (short).\n",
        encoding="utf-8",
    )
    check = validation.validate_attribution(attr, roots)
    assert check["passed"] is False  # no Evidence section with real path

    attr.write_text(
        "## Problem origin\n"
        f"Introduced in `{fix['base_commit']}`.\n\n"
        "## Evidence\n"
        f"- `{fix['kernel']}/arch/arm64/boot/dts/Makefile` — touched by the series\n"
        f"- commit {fix['base_commit']} — the base\n",
        encoding="utf-8",
    )
    check = validation.validate_attribution(attr, roots)
    assert check["passed"] is True, check["failures"]
    assert check["existing_paths"]

    fabricated = attr.with_name("attr2.md")
    fabricated.write_text(
        "## Problem origin\n\n## Evidence\n- `/nonexistent/path/x.json`\n"
        "commit 0123456789ab\n",
        encoding="utf-8",
    )
    check = validation.validate_attribution(fabricated, roots)
    assert check["passed"] is False
    assert any("exist" in f for f in check["failures"])
