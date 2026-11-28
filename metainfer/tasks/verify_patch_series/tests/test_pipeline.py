"""End-to-end pipeline tests with mocked agents.

The MockAgentManager stands in for the coding agent; the response_fn
writes each role's artifacts into the agent's workdir exactly like a
real agent would, so the pipeline exercises the full A→B→C→D→E→F loop
with the real (tiny) gate ladder underneath.
"""

from __future__ import annotations

import json
from pathlib import Path

from metainfer.orchestrator.state import StateStore
from metainfer.testing import MockAgentManager

from metainfer.tasks.verify_patch_series.orchestrator.contract import (
    freeze_contract,
)
from metainfer.tasks.verify_patch_series.orchestrator.pipeline import (
    OrchestratorConfig,
    Pipeline,
)
from ._helpers import (
    agent_artifact_writer,
    make_kernel_repo,
    make_requirements,
)


def _build_pipeline(tmp: Path, fix: dict, respond, *, max_iterations: int = 3):
    req = make_requirements(fix, task_id="vps-1",
                             max_iterations=max_iterations)
    state_dir = tmp / "state"
    workspace_dir = tmp / "workspace"
    state_dir.mkdir(parents=True, exist_ok=True)
    workspace_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / "requirements.json").write_text(
        json.dumps(req, indent=2), encoding="utf-8",
    )
    store = StateStore(state_dir)
    store.init_or_resume("vps-1")
    contract = freeze_contract(req, state_dir)
    runtime_req = dict(req)
    runtime_req["contract"] = contract

    cfg = OrchestratorConfig(
        workdir=state_dir,
        repo_root=Path(__file__).resolve().parents[3],
        notebooks_dir=Path(__file__).resolve().parents[1] / "notebooks",
        iterations_root=workspace_dir,
        logs_root=state_dir / "logs",
        state_dir=state_dir,
        max_iterations=max_iterations,
    )
    manager = MockAgentManager(response_fn=respond)
    pipeline = Pipeline(runtime_req, store, cfg, manager)
    return store, pipeline, workspace_dir, state_dir


def test_full_round_reaches_verified_verdict(tmp_path: Path):
    fix = make_kernel_repo(tmp_path / "fix")
    store, pipeline, workspace_dir, state_dir = _build_pipeline(
        tmp_path / "run", fix, agent_artifact_writer(fix),
    )
    pipeline.run()

    run = store.load_run()
    assert run.finished is True
    assert run.final_status == "success"
    assert run.current_phase == "finished"

    iterations = store.load_all_iterations()
    assert len(iterations) == 1
    rec = iterations[0]
    assert rec["status"] == "success"
    assert rec["verdict"]["overall"] == "verified"
    assert rec["verdict"]["axes"]["claim"] == "pass"
    assert rec["phases"]["C_verify"]["passed"] is True
    assert rec["phases"]["D_review"]["verdict"] == "PASS"

    verdict_file = workspace_dir / "001" / "verdict.json"
    assert verdict_file.is_file()
    assert json.loads(verdict_file.read_text(encoding="utf-8"))["overall"] == "verified"

    # Promotion analog: stable verdict snapshot in state dir, anchored
    stable = json.loads(
        (state_dir / "stable_verdict.json").read_text(encoding="utf-8")
    )
    assert stable["iteration"] == 1
    assert stable["verdict"]["overall"] == "verified"
    assert stable["verdict_sha256"]

    # Evidence chain present for the review gate
    logs = state_dir / "logs" / "001"
    assert (logs / "oracle-report.json").is_file()
    assert (logs / "repro-base.log").is_file()
    assert (workspace_dir / "001" / "attribution.md").is_file()


def test_review_needs_fix_drives_second_round(tmp_path: Path):
    fix = make_kernel_repo(tmp_path / "fix")
    good = agent_artifact_writer(fix)

    def respond(spec) -> str:
        if spec.name == "iter1-reviewer":
            # first round: reviewer never issues the real PASS line
            from pathlib import Path as P
            (P(spec.workdir) / "review.md").write_text(
                "## Review\n\nVerdict: NEEDS_FIX\n\nrepro unconvincing\n",
                encoding="utf-8",
            )
            return "needs fix"
        return good(spec)

    store, pipeline, workspace_dir, state_dir = _build_pipeline(
        tmp_path / "run", fix, respond,
    )
    pipeline.run()

    run = store.load_run()
    assert run.final_status == "success"
    iterations = store.load_all_iterations()
    assert len(iterations) == 2
    assert iterations[0]["status"] == "failed"
    assert "NEEDS_FIX" in iterations[0]["failure_reason"]
    assert iterations[1]["status"] == "success"
    assert iterations[1]["verdict"]["overall"] == "verified"

    # the second planner received the first round's failure + feedback
    timeline_types = [
        ev["type"] for ev in store.load_timeline()
    ]
    assert "iteration_failed" in timeline_types
    assert timeline_types.count("iteration_started") == 2


def test_cap_yields_stopped_and_inconclusive(tmp_path: Path):
    fix = make_kernel_repo(tmp_path / "fix")

    def always_reject(spec) -> str:
        from pathlib import Path as P
        if spec.role == "reviewer":
            (P(spec.workdir) / "review.md").write_text(
                "## Review\n\nVerdict: NEEDS_FIX\n",
                encoding="utf-8",
            )
            return "still unconvinced"
        return agent_artifact_writer(fix)(spec)

    store, pipeline, workspace_dir, state_dir = _build_pipeline(
        tmp_path / "run", fix, always_reject, max_iterations=2,
    )
    pipeline.run()

    run = store.load_run()
    assert run.final_status == "stopped"
    assert any("cap" in n for n in run.notes)
    # no stable verdict promoted — chain was never accepted
    assert not (state_dir / "stable_verdict.json").exists()
    # no iteration produced a verdict
    for rec in store.load_all_iterations():
        assert rec["status"] == "failed"
        assert rec.get("verdict") is None


def test_planner_failure_consumes_iteration_then_recovers(tmp_path: Path):
    fix = make_kernel_repo(tmp_path / "fix")
    good = agent_artifact_writer(fix)

    def respond(spec) -> str:
        if spec.name == "iter1-planner":
            return ""  # agent "succeeds" but writes nothing
        return good(spec)

    store, pipeline, workspace_dir, state_dir = _build_pipeline(
        tmp_path / "run", fix, respond,
    )
    pipeline.run()

    iterations = store.load_all_iterations()
    assert len(iterations) == 2
    assert iterations[0]["status"] == "failed"
    assert "A_plan machine gate" in iterations[0]["failure_reason"]
    assert iterations[1]["status"] == "success"

