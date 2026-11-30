"""Bootstrap + entry point for the verify-patch-series orchestrator.

Standard per-task lifecycle (mirrors every orchestrator package):

1. Read requirements.json; freeze the contract (:mod:`.contract`).
2. Stamp the PID file; install signal handlers.
3. Build StateStore + TokenBudget + SubAgentManager via the shared
   bootstrap helpers.
4. Hand control to :class:`.pipeline.Pipeline`.

State layout (state_dir = ``.metainfer/tasks/<task_id>/``)::

    requirements.json          frozen form answers (identity)
    resolved_contract.json     frozen gate contract (authority)
    orchestrator.{pid,log}
    run.json / timeline.jsonl / agents.json
    iterations/<NNN>.json      per-iteration records (task schema)
    logs/<NNN>/                prompts, gate evidence, agent transcripts
    wt/<NNN>/{base,patched}    oracle worktrees (re-created per gate run)

Workspace layout (workspace_dir = ``workspaces/<task_id>/``)::

    001/                       iteration artifacts (plan.md, repro/,
                               attribution.md, verify-report.md, verdict.json)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from metainfer.orchestrator._bootstrap import (
    clear_pid_file,
    install_subagent_shutdown_handlers,
    make_subagent_manager,
    set_process_name,
    write_pid_file,
)
from metainfer.orchestrator.paths import repo_root as _repo_root
from metainfer.orchestrator.state import StateStore
from metainfer.orchestrator.token_budget import TokenBudget, resolve_budget_limits

from .contract import ContractError, freeze_contract
from .pipeline import OrchestratorConfig, Pipeline

_NOTEBOOKS_DIR = Path(__file__).resolve().parent.parent / "notebooks"


def run_with_requirements(
    requirements_path: Path,
    *,
    state_dir: Optional[Path] = None,
    workspace_dir: Optional[Path] = None,
    claude_bin: str = "ccb",
    model: Optional[str] = None,
    max_iterations: Optional[int] = None,
) -> int:
    if not requirements_path.exists():
        raise FileNotFoundError(f"requirements file not found: {requirements_path}")

    req: Dict[str, Any] = json.loads(
        requirements_path.read_text(encoding="utf-8")
    )
    task_id = req.get("task_id", "task")

    set_process_name("metainfer-orch")

    if state_dir is None or workspace_dir is None:
        from metainfer.server import paths as _server_paths
        if state_dir is None:
            state_dir = _server_paths.task_dir(task_id)
        if workspace_dir is None:
            workspace_dir = _server_paths.workspace_dir(task_id)

    state_dir = Path(state_dir)
    workspace_dir = Path(workspace_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    workspace_dir.mkdir(parents=True, exist_ok=True)
    logs_root = state_dir / "logs"
    logs_root.mkdir(parents=True, exist_ok=True)

    target_req = state_dir / "requirements.json"
    if requirements_path.resolve() != target_req.resolve():
        target_req.write_text(
            requirements_path.read_text(encoding="utf-8"), encoding="utf-8"
        )

    store = StateStore(state_dir)
    # run.json must exist before the pipeline's first update_run() —
    # init_or_resume is idempotent and also tells us whether this is a
    # crash-recovery restart (the pipeline then discards the incomplete
    # top iteration and continues after the last complete one).
    _run_status, is_resume = store.init_or_resume(task_id)

    # ---- Contract first: refuse to start on an unusable contract. ----
    try:
        contract = freeze_contract(req, state_dir)
    except ContractError as exc:
        run_status, _is_resume = store.init_or_resume(task_id)
        note = f"contract rejected ({exc.field}): {exc}"
        store.update_run(
            current_phase="finished", finished=True, final_status="stopped",
            notes=[*run_status.notes, note],
        )
        store.append_timeline("contract_rejected",
                              {"field": exc.field, "reason": str(exc)})
        print(f"[metainfer] {note}")
        return 2
    if max_iterations is not None:
        contract = {**contract, "max_iterations": max_iterations}
    runtime_req = dict(req)
    runtime_req["contract"] = contract

    pid_file = state_dir / "orchestrator.pid"
    write_pid_file(pid_file, task_id)

    budget = _build_budget(state_dir, req)
    if budget is not None:
        store_for_cb = store
        budget._on_recorded = lambda rec, snap: store_for_cb.append_timeline(
            "token_usage",
            {
                "agent": rec.agent,
                "source": rec.source,
                "phase": rec.phase,
                "input_tokens": rec.input_tokens,
                "output_tokens": rec.output_tokens,
                "cost_usd": rec.total_cost_usd,
                "running_total_cost_usd": snap.total_cost_usd,
                "exhausted": snap.exhausted,
            },
        )

    kernel_source = Path(contract["kernel_source"])
    manager = make_subagent_manager(
        claude_bin=claude_bin,
        model=model,
        permission_mode="bypassPermissions",
        effort="max",
        # Read paths outside the iteration dir: the kernel tree (read-only
        # archaeology for attribution), the starter notebooks, and the
        # oracle evidence dirs.
        extra_add_dirs=[
            _NOTEBOOKS_DIR, _repo_root(), workspace_dir, logs_root,
            state_dir, kernel_source,
        ],
        snapshot_file=state_dir / "agents.json",
        budget=budget,
        state_dir=state_dir,
    )
    if budget is not None and budget.max_cost_usd_hard is not None:
        budget._on_hard = lambda: manager.shutdown()

    cfg = OrchestratorConfig(
        workdir=state_dir,
        repo_root=_repo_root(),
        notebooks_dir=_NOTEBOOKS_DIR,
        iterations_root=workspace_dir,
        logs_root=logs_root,
        state_dir=state_dir,
        max_iterations=int(contract.get("max_iterations", 5) or 5),
    )
    pipeline = Pipeline(
        runtime_req, store, cfg, manager, budget=budget,
    )

    print(f"[metainfer] task_id        = {task_id}")
    print(f"[metainfer] state dir      = {state_dir}")
    print(f"[metainfer] workspace dir  = {workspace_dir}")
    print(f"[metainfer] series         = {contract['patch_series_path']}")
    print(f"[metainfer] base commit    = {contract['base_commit']}")

    restore_signals = install_subagent_shutdown_handlers(
        manager, pid_file=pid_file,
    )
    try:
        pipeline.run(is_resume=is_resume)
    finally:
        restore_signals()
        clear_pid_file(pid_file)
    return 0


def _build_budget(state_dir: Path, req: Dict[str, Any]) -> Optional[TokenBudget]:
    soft, hard = resolve_budget_limits(state_dir, req)
    if soft is None and hard is None:
        return None
    return TokenBudget(state_dir, max_cost_usd=soft, max_cost_usd_hard=hard)
