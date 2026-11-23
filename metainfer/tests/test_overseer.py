import json
from pathlib import Path

from metainfer.overseer.monitor import collect, diagnose, observe, run_monitor


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def _make_task(
    root: Path,
    *,
    run=None,
    agents=None,
    iterations=None,
) -> tuple[Path, Path]:
    state = root / "state"
    workspace = root / "workspace"
    (state / "iterations").mkdir(parents=True)
    (workspace / "001").mkdir(parents=True)
    _write(state / "run.json", run or {
        "task_id": "task-1",
        "current_iteration": 1,
        "current_phase": "B_implement",
        "last_update": 1000.0,
        "finished": False,
        "final_status": None,
    })
    _write(state / "requirements.json", {
        "task_type": "gen-cpp-infer-framework",
        "label": "test",
    })
    _write(state / "agents.json", {"agents": agents or []})
    for record in iterations or []:
        _write(state / "iterations" / f"{int(record['iteration']):03d}.json", record)
    return state, workspace


def _diag(state: Path, workspace: Path, now: float = 1000.0):
    evidence = collect(state, workspace, now=now, stale_after_s=900)
    observation = observe(evidence)
    return evidence, observation, diagnose(evidence, observation)


def test_healthy_run_continues(tmp_path: Path):
    state, workspace = _make_task(tmp_path)
    _, observation, diagnosis = _diag(state, workspace)
    assert observation["health"] == "healthy"
    assert diagnosis["class"] == "healthy"
    assert diagnosis["gate"]["decision"] == "continue"


def test_artifact_failure_returns_to_inner_loop(tmp_path: Path):
    state, workspace = _make_task(
        tmp_path,
        agents=[{
            "name": "iter1-implementer",
            "role": "implementer",
            "phase": "failed",
            "success": False,
            "error": "build failed: undefined reference to aclnn",
        }],
        iterations=[{
            "iteration": 1,
            "status": "failed",
            "failure_reason": "server smoke test failed",
        }],
    )
    _, observation, diagnosis = _diag(state, workspace)
    assert "agent_failed" in {s["code"] for s in observation["signals"]}
    assert diagnosis["class"] == "artifact"
    assert diagnosis["gate"]["decision"] == "inner_retry"
    assert diagnosis["human_required"] is False


def test_repeated_failure_routes_to_meta_intervention(tmp_path: Path):
    state, workspace = _make_task(
        tmp_path,
        agents=[
            {
                "name": "iter1-planner",
                "role": "planner",
                "phase": "failed",
                "success": False,
                "error": "planner produced no plan.md",
            },
            {
                "name": "iter2-planner",
                "role": "planner",
                "phase": "failed",
                "success": False,
                "error": "planner produced no plan.md",
            },
        ],
    )
    _, _, diagnosis = _diag(state, workspace)
    assert diagnosis["class"] == "generator"
    assert diagnosis["gate"]["decision"] == "meta_intervene"
    assert diagnosis["repeated_signatures"]


def test_contract_failure_requires_human(tmp_path: Path):
    state, workspace = _make_task(
        tmp_path,
        iterations=[{
            "iteration": 1,
            "status": "failed",
            "failure_reason": "oracle mismatch after tolerance threshold change",
        }],
    )
    _, _, diagnosis = _diag(state, workspace)
    assert diagnosis["class"] == "contract"
    assert diagnosis["gate"]["decision"] == "human_gate"
    assert diagnosis["human_required"] is True


def test_environment_failure_is_not_meta(tmp_path: Path):
    state, workspace = _make_task(
        tmp_path,
        agents=[{
            "name": "iter1-planner",
            "role": "planner",
            "phase": "failed",
            "success": False,
            "error": "opencode: command not found",
        }],
    )
    _, _, diagnosis = _diag(state, workspace)
    assert diagnosis["class"] == "environment"
    assert diagnosis["gate"]["decision"] == "retry_or_halt"
    assert diagnosis["intervention"]["scope"] == "environment"


def test_stalled_task_requires_human(tmp_path: Path):
    state, workspace = _make_task(
        tmp_path,
        run={
            "task_id": "task-1",
            "current_iteration": 1,
            "current_phase": "A_plan",
            "last_update": 1000.0,
            "finished": False,
            "final_status": None,
        },
    )
    _, observation, diagnosis = _diag(state, workspace, now=2000.0)
    assert observation["health"] == "stalled"
    assert diagnosis["class"] == "stalled"
    assert diagnosis["gate"]["decision"] == "human_gate"


def test_completed_task_does_not_intervene(tmp_path: Path):
    state, workspace = _make_task(
        tmp_path,
        run={
            "task_id": "task-1",
            "current_iteration": 1,
            "current_phase": "done",
            "last_update": 1000.0,
            "finished": True,
            "final_status": "done",
        },
    )
    _, observation, diagnosis = _diag(state, workspace)
    assert observation["health"] == "completed"
    assert diagnosis["class"] == "completed"
    assert diagnosis["gate"]["decision"] == "continue"


def test_writes_monitor_decision_and_markdown(tmp_path: Path):
    state, workspace = _make_task(tmp_path)
    out = tmp_path / "monitor"
    report = run_monitor(state, workspace, out, now=1000.0)
    assert Path(report["outputs"]["monitor"]).is_file()
    assert Path(report["outputs"]["decision"]).is_file()
    assert Path(report["outputs"]["diagnosis"]).is_file()
    assert json.loads((out / "monitor.json").read_text(encoding="utf-8"))["read_only"] is True
    assert "Overseer snapshot" in (out / "diagnosis.md").read_text(encoding="utf-8")


def test_missing_state_is_not_healthy(tmp_path: Path):
    state = tmp_path / "empty-state"
    workspace = tmp_path / "workspace"
    state.mkdir()
    workspace.mkdir()
    evidence = collect(state, workspace, now=1000.0)
    observation = observe(evidence)
    diagnosis = diagnose(evidence, observation)
    assert observation["health"] == "unknown"
    assert diagnosis["class"] == "input_error"
    assert diagnosis["gate"]["decision"] == "human_gate"


def test_finished_failure_is_not_completed(tmp_path: Path):
    state, workspace = _make_task(
        tmp_path,
        run={
            "task_id": "task-1",
            "current_iteration": 1,
            "current_phase": "failed",
            "last_update": 1000.0,
            "finished": True,
            "final_status": "failed",
        },
    )
    _, observation, diagnosis = _diag(state, workspace)
    assert observation["health"] == "failed"
    assert diagnosis["class"] in {"unknown", "stalled"}
    assert diagnosis["gate"]["decision"] == "human_gate"
