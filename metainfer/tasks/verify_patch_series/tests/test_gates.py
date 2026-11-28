"""Gate-ladder tests against a real (tiny) kernel repo.

These exercise the oracle exactly as production would: real git
worktrees, real make, real bash — just with a tree of four files.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from metainfer.tasks.verify_patch_series.orchestrator.contract import (
    resolve_contract,
)
from metainfer.tasks.verify_patch_series.orchestrator.oracles.gates import (
    GateInfraError,
    GateRunner,
    compute_verdict,
)
from ._helpers import make_kernel_repo, make_requirements


def _runner(tmp_path: Path, *, repro_script=None, contract_req=None):
    fix = make_kernel_repo(tmp_path)
    req = contract_req or make_requirements(fix)
    contract = resolve_contract(req)
    logs_dir = tmp_path / "logs" / "001"
    wt_root = tmp_path / "wt" / "001"
    runner = GateRunner(
        contract, logs_dir=logs_dir, worktree_root=wt_root,
        repro_script=repro_script,
    )
    return fix, contract, runner, logs_dir


def _stage(report, sid):
    by_id = {s["id"]: s for s in report["stages"]}
    return by_id[sid]


def test_full_ladder_good_series_passes(tmp_path: Path):
    script = tmp_path / "repro.sh"
    script.write_text(
        "#!/bin/bash\n[ -f \"$PWD/arch/arm64/boot/dts/board-b.dts\" ] "
        "|| exit 1\nexit 0\n",
        encoding="utf-8",
    )
    fix, contract, runner, logs_dir = _runner(tmp_path, repro_script=script)
    report = runner.run()

    assert report["full_oracle_completed"] is True
    assert _stage(report, "C1_apply")["passed"] is True
    assert _stage(report, "C1_apply")["changed_files"] == [
        "arch/arm64/boot/dts/Makefile",
        "arch/arm64/boot/dts/board-b.dts",
    ]
    assert _stage(report, "C2_build")["passed"] is True
    # schema gate disabled by contract → advisory skip counts as pass
    assert _stage(report, "C3_schema")["skipped"] is True
    # no frozen post commands → skip
    assert _stage(report, "C4_extra")["skipped"] is True
    # board-a.dtb + vendor/board-c.dtb identical, board-b.dtb expected
    reg = _stage(report, "C5_regression")
    assert reg["passed"] is True
    assert reg["identical_count"] == 2
    assert reg["expected_changes"] == ["arch/arm64/boot/dts/board-b.dtb"]
    # claim: base FAILS, patched PASSES
    claim = _stage(report, "C6_claim")
    assert claim["base_rc"] != 0
    assert claim["patched_rc"] == 0
    assert claim["passed"] is True
    assert report["passed"] is True

    # evidence files exist for every stage that ran
    for name in ("gate-apply-status.log", "gate-build-base.log",
                 "gate-build-patched.log", "repro-base.log",
                 "repro-patched.log", "oracle-report.json",
                 "oracle-stages.json"):
        assert (logs_dir / name).is_file(), f"missing evidence: {name}"


def test_series_not_applying_fails_apply_gate(tmp_path: Path):
    fix, contract, runner, logs_dir = _runner(tmp_path)
    # Poison the series: a patch that cannot apply.
    contract = dict(contract)
    contract["patch_files"] = [str(tmp_path / "bad.patch")]
    (tmp_path / "bad.patch").write_text(
        "--- a/nonexistent\n+++ b/nonexistent\n@@ -1 +1 @@\n-x\n+y\n",
        encoding="utf-8",
    )
    runner = GateRunner(contract, logs_dir=logs_dir,
                        worktree_root=tmp_path / "wt2")
    report = runner.run()
    apply = _stage(report, "C1_apply")
    assert apply["passed"] is False
    assert report["passed"] is False
    # downstream gates still ran and recorded their verdicts
    assert report["full_oracle_completed"] is True


def test_regression_gate_flags_unrelated_dtb_change(tmp_path: Path):
    """A dtb that changes with NO touched input near it is a finding."""
    fix, contract, runner, logs_dir = _runner(tmp_path)

    original_inv = GateRunner._dtb_inventory

    def fake_inv(self, wt):
        inv = original_inv(self, wt)
        # pretend vendor/board-c.dtb drifted although the series touches
        # nothing outside arch/arm64/boot/dts/{Makefile,board-b.dts} and
        # nothing at all inside vendor/ → must surface as unexpected
        key = "arch/arm64/boot/dts/vendor/board-c.dtb"
        if str(wt).endswith("patched") and key in inv:
            inv[key] = "0" * 64
        return inv

    GateRunner._dtb_inventory = fake_inv
    try:
        report = runner.run()
    finally:
        GateRunner._dtb_inventory = original_inv

    reg = _stage(report, "C5_regression")
    assert reg["passed"] is False
    assert any("vendor/board-c.dtb" in u for u in reg["unexpected_changes"])
    # board-b.dtb: source in series → still expected
    assert "arch/arm64/boot/dts/board-b.dtb" in reg["expected_changes"]
    assert compute_verdict(report, "PASS")["overall"] == "rejected"


def test_claim_gate_fails_when_repro_passes_on_base(tmp_path: Path):
    """Repro that does NOT manifest on base = claim not reproduced."""
    script = tmp_path / "repro.sh"
    script.write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
    fix, contract, runner, logs_dir = _runner(tmp_path, repro_script=script)
    report = runner.run()
    claim = _stage(report, "C6_claim")
    assert claim["passed"] is False
    assert "NOT reproduced" in claim["summary"]


def test_claim_gate_fails_when_repro_fails_on_patched(tmp_path: Path):
    """Repro that still fails on patched = claim not solved."""
    script = tmp_path / "repro.sh"
    script.write_text(
        "#!/bin/bash\n# never satisfied\ntest -f \"$PWD/no-such-file\" || exit 1\n"
        "exit 0\n",
        encoding="utf-8",
    )
    fix, contract, runner, logs_dir = _runner(tmp_path, repro_script=script)
    report = runner.run()
    claim = _stage(report, "C6_claim")
    assert claim["passed"] is False
    assert "NOT solved" in claim["summary"]


def test_frozen_repro_recipe_used_over_script(tmp_path: Path):
    fix = make_kernel_repo(tmp_path)
    req = make_requirements(
        fix,
        repro_cmd="test -f arch/arm64/boot/dts/board-b.dts",
    )
    contract = resolve_contract(req)
    logs_dir = tmp_path / "logs3"
    runner = GateRunner(contract, logs_dir=logs_dir,
                        worktree_root=tmp_path / "wt3")
    report = runner.run()
    claim = _stage(report, "C6_claim")
    assert claim["repro_origin"] == "contract"
    assert claim["passed"] is True


def test_broken_base_tree_raises_infra(tmp_path: Path):
    fix = make_kernel_repo(tmp_path)
    # Corrupt the base: remove the root Makefile and commit the damage.
    # HEAD now points at a tree that cannot build.
    (fix["kernel"] / "Makefile").unlink()
    import subprocess
    subprocess.run(["git", "-C", str(fix["kernel"]), "add", "-A"], check=True)
    subprocess.run(
        ["git", "-C", str(fix["kernel"]), "commit", "-q", "-m", "broken"],
        check=True,
    )
    # base_commit="" resolves to HEAD → the broken commit
    req = make_requirements(fix, base_commit="")
    contract = resolve_contract(req)
    (fix["kernel"] / "Makefile").unlink(missing_ok=True)
    runner = GateRunner(contract, logs_dir=tmp_path / "logs4",
                        worktree_root=tmp_path / "wt4")
    with pytest.raises(GateInfraError):
        runner.run()


def test_worktrees_recreated_between_runs(tmp_path: Path):
    """Tampering with worktree state cannot persist into the evidence:
    each run rebuilds both worktrees from the frozen base."""
    script = tmp_path / "repro.sh"
    script.write_text(
        "#!/bin/bash\n[ -f \"$PWD/arch/arm64/boot/dts/board-b.dts\" ] "
        "|| exit 1\nexit 0\n",
        encoding="utf-8",
    )
    fix, contract, runner, logs_dir = _runner(tmp_path, repro_script=script)
    runner.run()
    patched = Path(runner.wt_patched)
    (patched / "arch" / "arm64" / "boot" / "dts" / "board-a.dts").write_text(
        "tampered", encoding="utf-8",
    )
    report = runner.run()
    reg = _stage(report, "C5_regression")
    assert reg["identical_count"] == 2  # board-a restored, vendor intact
    assert reg["unexpected_changes"] == []
    assert (patched / "arch" / "arm64" / "boot" / "dts" / "board-a.dts"
            ).read_text(encoding="utf-8") != "tampered"
    assert report["passed"] is True


def test_compute_verdict_deterministic(tmp_path: Path):
    report = {
        "stages": [
            {"id": "C1_apply", "passed": True},
            {"id": "C2_build", "passed": True},
            {"id": "C3_schema", "skipped": True},
            {"id": "C4_extra", "skipped": True},
            {"id": "C5_regression", "passed": True},
            {"id": "C6_claim", "passed": False},
        ]
    }
    v = compute_verdict(report, "PASS")
    assert v["axes"]["claim"] == "fail"
    assert v["gates_pass"] is False
    assert v["evidence_chain_ok"] is True
    assert v["overall"] == "rejected"
    v2 = compute_verdict(report, "PASS")
    assert v2 == v  # deterministic given identical inputs

    v3 = compute_verdict(report, None)
    assert v3["overall"] == "inconclusive"

    report_all_pass = {
        "stages": [
            {"id": sid, "passed": True}
            for sid in ("C1_apply", "C2_build", "C3_schema", "C4_extra",
                        "C5_regression", "C6_claim")
        ]
    }
    assert compute_verdict(report_all_pass, "PASS")["overall"] == "verified"
