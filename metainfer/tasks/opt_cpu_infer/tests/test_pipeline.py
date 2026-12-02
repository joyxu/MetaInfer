"""End-to-end pipeline tests with mocked agents over the real local oracle."""

from __future__ import annotations

import json
import os
from pathlib import Path


from metainfer.orchestrator.state import StateStore
from metainfer.testing import MockAgentManager

from metainfer.tasks.opt_cpu_infer.orchestrator.contract import freeze_contract
from metainfer.tasks.opt_cpu_infer.orchestrator.pipeline import (
    OrchestratorConfig,
    Pipeline,
)
from ._helpers import agent_writer, make_fake_app, make_requirements




def _build_pipeline(tmp: Path, fix: dict, respond):
    req = make_requirements(fix, task_id="oci-1")
    state_dir = tmp / "state"
    workspace_dir = tmp / "workspace"
    state_dir.mkdir(parents=True, exist_ok=True)
    workspace_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / "requirements.json").write_text(
        json.dumps(req, indent=2), encoding="utf-8")
    store = StateStore(state_dir)
    store.init_or_resume("oci-1")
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
        max_iterations=2,
    )
    manager = MockAgentManager(response_fn=respond)
    return (store, Pipeline(runtime_req, store, cfg, manager),
            workspace_dir, state_dir)


def test_two_iterations_ratchet_to_best(tmp_path: Path):
    fix = make_fake_app(tmp_path / "fix")
    # iter1: +10% (accepted, 3% threshold); iter2: +30% (accepted, better)
    gains = {1: 110.0, 2: 130.0}
    store, pipeline, workspace_dir, state_dir = _build_pipeline(
        tmp_path / "run", fix, agent_writer(fix, gains))
    pipeline.run()

    run = store.load_run()
    assert run.finished is True
    assert run.final_status == "success"
    iters = store.load_all_iterations()
    assert len(iters) == 2
    assert all(i["status"] == "success" for i in iters)
    assert iters[0]["accepted"] is True and iters[0]["gain_pct"] == 10.0
    assert iters[1]["accepted"] is True and iters[1]["gain_pct"] == 30.0

    best = json.loads(
        (state_dir / "best_candidate.json").read_text(encoding="utf-8"))
    assert best["iteration"] == 2          # ratchet keeps the better one
    assert best["primary_ts"] == 130.0
    assert best["gain_pct"] == 30.0
    assert (workspace_dir / "002" / "optimization-report.md").is_file()
    assert any("iter 2" in n for n in run.notes)


def test_rejected_candidate_recorded_not_promoted(tmp_path: Path):
    fix = make_fake_app(tmp_path / "fix")
    # both iterations propose +1% — below the 3% acceptance threshold
    gains = {1: 101.0, 2: 101.0}
    store, pipeline, workspace_dir, state_dir = _build_pipeline(
        tmp_path / "run", fix, agent_writer(fix, gains))
    pipeline.run()

    run = store.load_run()
    assert run.final_status == "success"
    iters = store.load_all_iterations()
    assert all(i["accepted"] is False for i in iters)
    # negative results are findings, not failures
    assert all(i["status"] == "success" for i in iters)
    assert not (state_dir / "best_candidate.json").exists()
    assert any("no candidate accepted" in n for n in run.notes)


def test_bad_hypothesis_consumes_iteration(tmp_path: Path):
    """A missing hypothesis.json fails the A gate; the loop moves on."""
    fix = make_fake_app(tmp_path / "fix")


    def respond(spec) -> str:
        wd = Path(spec.workdir)
        if spec.role == "planner" and "iter1-" in spec.name:
            (wd / "plan.md").write_text("# plan without manifest\n",
                                        encoding="utf-8")
            return "no hypothesis"
        return agent_writer(fix, {1: 130.0, 2: 130.0})(spec)

    store, pipeline, workspace_dir, state_dir = _build_pipeline(
        tmp_path / "run", fix, respond)
    pipeline.run()

    iters = store.load_all_iterations()
    assert len(iters) == 2
    assert iters[0]["status"] == "failed"
    assert "hypothesis.json" in iters[0]["failure_reason"]
    assert iters[1]["status"] == "success"
    best = json.loads(
        (state_dir / "best_candidate.json").read_text(encoding="utf-8"))
    assert best["iteration"] == 2


def test_review_rejection_after_real_gates_records_iteration(tmp_path: Path):
    """Regression: a D NEEDS_FIX rejection after the oracle ran gates used
    to raise TypeError in _record (missing oracle_report_stage_summary
    kwarg) — silently killing the pre-restart orchestrator run."""
    import json as _json
    fix = make_fake_app(tmp_path / "fix")

    def respond(spec) -> str:
        wd = Path(spec.workdir)
        if spec.role == "reviewer":
            (wd / "review.md").write_text(
                "## Review\n\nVerdict: NEEDS_FIX\n\nchain rejected\n",
                encoding="utf-8")
            return "rejected"
        return agent_writer(fix, {1: 130.0, 2: 130.0})(spec)

    store, pipeline, workspace_dir, state_dir = _build_pipeline(
        tmp_path / "run", fix, respond)
    pipeline.run()

    run = store.load_run()
    assert run.final_status == "success"
    iters = store.load_all_iterations()
    assert len(iters) == 2
    for rec in iters:
        assert rec["status"] == "failed"
        assert "NEEDS_FIX" in rec["failure_reason"]
        # the stage summary the close path attaches must actually persist
        assert rec.get("oracle_report_stage_summary")
    # rejected chains must not promote
    assert not (state_dir / "best_candidate.json").exists()
