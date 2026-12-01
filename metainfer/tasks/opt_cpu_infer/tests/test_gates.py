"""Oracle gate tests against the buildable fake app (real git+cmake)."""

from __future__ import annotations

import json
from pathlib import Path

from metainfer.tasks.opt_cpu_infer.orchestrator.contract import resolve_contract
from metainfer.tasks.opt_cpu_infer.orchestrator.oracles.gates import (
    GateInfraError,
    OptGateRunner,
)
from ._helpers import make_change_dir, make_fake_app, make_requirements, speed_conf_patch


    # PATH mutation is process-local; no cleanup needed


def _runner(fix, tmp, subdir="logs"):
    contract = resolve_contract(make_requirements(fix))
    state_dir = tmp / "state"
    state_dir.mkdir(exist_ok=True)
    logs = tmp / subdir
    logs.mkdir(exist_ok=True)
    return fix, contract, OptGateRunner(contract, logs_dir=logs,
                                        state_dir=state_dir)


def test_baseline_measures_ppl_and_ts(tmp_path: Path):
    fix, contract, runner = _runner(make_fake_app(tmp_path), tmp_path)
    base = runner.baseline()
    assert base["ppl"] == 6.25
    assert base["primary_ts"] == 100.0
    assert base["secondary_ts"] == 400.0
    assert (tmp_path / "state" / "oracle-baseline.json").is_file()
    # cached: second call must not re-measure (identity of the dict)
    again = runner.baseline()
    assert again["ppl"] == base["ppl"]
    assert again["measured_at"] == base["measured_at"]


def test_accepted_candidate_via_patch(tmp_path: Path):
    fix, contract, runner = _runner(make_fake_app(tmp_path), tmp_path)
    base = runner.baseline()
    change = make_change_dir(
        tmp_path, patch=speed_conf_patch(fix, [("TS_TG=100.00", "TS_TG=130.00")]))
    report = runner.prepare(1, change)
    assert any(s["id"] == "C1_worktree" and s["passed"] for s in report["stages"])
    assert any(s["id"] == "C2_build" and s["passed"] for s in report["stages"])
    report = runner.correctness(1, change)
    c3 = [s for s in report["stages"] if s["id"] == "C3_correctness"][0]
    assert c3["passed"] is True
    assert c3["ppl"] == 6.25
    report = runner.bench(1, change)
    e = [s for s in report["stages"] if s["id"] == "E_perf"][0]
    assert e["passed"] is True
    assert e["primary_ts"] == 130.0
    assert e["gain_pct"] == 30.0
    assert report["accepted"] is True
    # evidence chain landed locally
    for name in ("cand-1-correctness.log", "cand-1-bench.log",
                 "oracle-report.json"):
        assert (tmp_path / "logs" / name).is_file()


def test_candidate_below_threshold_rejected(tmp_path: Path):
    fix, contract, runner = _runner(make_fake_app(tmp_path), tmp_path)
    runner.baseline()
    change = make_change_dir(
        tmp_path, patch=speed_conf_patch(fix, [("TS_TG=100.00", "TS_TG=101.00")]))
    runner.prepare(1, change)
    runner.correctness(1, change)
    report = runner.bench(1, change)
    e = [s for s in report["stages"] if s["id"] == "E_perf"][0]
    assert e["passed"] is False     # +1% < 3%
    assert report["accepted"] is False


def test_fast_but_wrong_candidate_rejected_by_correctness(tmp_path: Path):
    fix, contract, runner = _runner(make_fake_app(tmp_path), tmp_path)
    runner.baseline()
    # 2x faster but ppl drifts 6.25 -> 9.00 (44% >> 1% tolerance)
    change = make_change_dir(tmp_path, patch=speed_conf_patch(
        fix, [("TS_TG=100.00", "TS_TG=200.00"),
              ("PPL=6.25", "PPL=9.00")]))
    runner.prepare(1, change)
    report = runner.correctness(1, change)
    c3 = [s for s in report["stages"] if s["id"] == "C3_correctness"][0]
    assert c3["passed"] is False
    report = runner.bench(1, change)
    e = [s for s in report["stages"] if s["id"] == "E_perf"][0]
    assert e["passed"] is True     # fast, but...
    assert report["accepted"] is False   # ...not accepted: correctness fails


def test_candidate_env_override(tmp_path: Path):
    fix, contract, runner = _runner(make_fake_app(tmp_path), tmp_path)
    runner.baseline()
    change = make_change_dir(
        tmp_path, env="export TG_ENV_OVERRIDE=111.00\nexport PP_ENV_OVERRIDE=400.00\n")
    runner.prepare(1, change)
    runner.correctness(1, change)
    report = runner.bench(1, change)
    e = [s for s in report["stages"] if s["id"] == "E_perf"][0]
    assert e["primary_ts"] == 111.0
    assert report["accepted"] is True


def test_bad_patch_fails_prepare_as_finding(tmp_path: Path):
    fix, contract, runner = _runner(make_fake_app(tmp_path), tmp_path)
    runner.baseline()
    change = make_change_dir(
        tmp_path, patch="--- a/nope\n+++ b/nope\n@@ -1 +1 @@\n-x\n+y\n")
    report = runner.prepare(1, change)
    c2 = [s for s in report["stages"] if s["id"] == "C2_build"][0]
    assert c2["passed"] is False
    assert "does not apply" in c2["summary"]


def test_cmake_flags_candidate(tmp_path: Path):
    fix, contract, runner = _runner(make_fake_app(tmp_path), tmp_path)
    runner.baseline()
    change = make_change_dir(tmp_path, flags="-DCMAKE_BUILD_TYPE=Release")
    report = runner.prepare(1, change)
    c2 = [s for s in report["stages"] if s["id"] == "C2_build"][0]
    assert c2["passed"] is True
    runner.correctness(1, change)
    report = runner.bench(1, change)
    # same numbers as baseline → not accepted
    assert report["accepted"] is False


def test_bench_parse_survives_poisoned_env_comment(tmp_path: Path):
    """Regression: an env.sh comment quoting a previous result must not
    shadow the real bench table.  The composed-script echo used to put
    env.sh content ahead of the table in the parseable stream."""
    fix, contract, runner = _runner(make_fake_app(tmp_path), tmp_path)
    runner.baseline()
    poison = (
        "# note to self: last run was tg128 -9.01% (178.73±15.12 vs "
        "floor 196.42±3.06), pp512\n"
        "export FOO=bar\n"
    )
    change = make_change_dir(tmp_path, env=poison)
    runner.prepare(1, change)
    runner.correctness(1, change)
    report = runner.bench(1, change)
    e = [s for s in report["stages"] if s["id"] == "E_perf"][0]
    # the REAL table value (100.00 baseline numbers, env does nothing),
    # NOT the poisoned 178.73 from the comment
    assert e["primary_ts"] == 100.0
    assert e["secondary_ts"] == 400.0
