"""Machine-gate validation tests for opt_cpu_infer."""

from __future__ import annotations

import json
from pathlib import Path

from metainfer.tasks.opt_cpu_infer.orchestrator import validation


def test_plan_gate_requires_mechanism_and_gain(tmp_path: Path):
    d = tmp_path / "001"
    d.mkdir()
    (d / "plan.md").write_text("# p\n", encoding="utf-8")
    (d / "hypothesis.json").write_text(json.dumps({
        "mechanism": "compute: SVE kernels",
        "expected_gain_pct": 15.0, "risk": "low",
    }), encoding="utf-8")
    check = validation.validate_plan_artifacts(d)
    assert check["passed"] is True

    (d / "hypothesis.json").write_text(json.dumps({
        "mechanism": "vibes", "expected_gain_pct": "a lot",
    }), encoding="utf-8")
    check = validation.validate_plan_artifacts(d)
    assert check["passed"] is False
    assert any("mechanism must start" in f for f in check["failures"])
    assert any("expected_gain_pct" in f for f in check["failures"])


def test_change_gate_kinds_and_patch_boundaries(tmp_path: Path):
    d = tmp_path / "001"
    d.mkdir()
    # flags only
    change = d / "change"
    change.mkdir()
    (change / "cmake-flags.txt").write_text("-DGGML_NATIVE=ON\n",
                                            encoding="utf-8")
    check = validation.validate_change_artifacts(d)
    assert check["passed"] is True and check["kinds"] == ["cmake-flags"]
    # patch escaping the tree is rejected
    (change / "change.patch").write_text(
        "--- a/../../etc/passwd\n+++ b/../../etc/passwd\n@@ -1 +1 @@\n",
        encoding="utf-8")
    (change / "cmake-flags.txt").unlink()
    check = validation.validate_change_artifacts(d)
    assert check["passed"] is False
    assert any("outside the source tree" in f for f in check["failures"])
    # nothing at all
    (change / "change.patch").unlink()
    check = validation.validate_change_artifacts(d)
    assert check["passed"] is False
    assert any("no change artifact" in f for f in check["failures"])


def test_review_verdict_last_line_wins(tmp_path: Path):
    r = tmp_path / "review.md"
    r.write_text("Verdict: NEEDS_FIX\n\nanalysis\n\nVerdict: PASS\n",
                 encoding="utf-8")
    assert validation.parse_review_verdict(r)["verdict"] == "PASS"
    r.write_text("Verdict: NEEDS_FIX\n", encoding="utf-8")
    assert validation.parse_review_verdict(r)["verdict"] == "NEEDS_FIX"
    r.write_text("looks fine", encoding="utf-8")
    assert validation.parse_review_verdict(r)["verdict"] is None


def test_analysis_gate_requires_existing_evidence(tmp_path: Path):
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "cand-1-bench.log").write_text("x", encoding="utf-8")
    a = tmp_path / "perf-analysis.md"
    a.write_text("no evidence section\n", encoding="utf-8")
    check = validation.validate_analysis(tmp_path, logs)
    assert check["passed"] is False
    a.write_text(
        "## Evidence\n- `cand-1-bench.log` — the measurement\n",
        encoding="utf-8")
    check = validation.validate_analysis(tmp_path, logs)
    assert check["passed"] is True
    a.write_text("## Evidence\n- `missing.log` — nothing\n",
                 encoding="utf-8")
    check = validation.validate_analysis(tmp_path, logs)
    assert check["passed"] is False
