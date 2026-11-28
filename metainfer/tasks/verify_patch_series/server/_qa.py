"""QAConfig — resolve analyst targets for verify-patch-series.

Two payload shapes are supported:

* frontend-driven: ``{"events_file": ..., "target_workdir": ...}`` —
  propagated verbatim (same as the example plugin).
* tuple-lookup: ``{"iteration": <n>, "agent": <name>}`` — resolved to the
  agent's events file under ``logs/<NNN>/``; the workdir is that
  iteration's directory.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List


class VerifyPatchSeriesQAConfig:

    def resolve_target(
        self, state_dir: Path, payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        events_file = payload.get("events_file")
        if events_file:
            workdir = payload.get("target_workdir")
            return {
                "events_file": Path(events_file),
                "target_workdir": Path(workdir) if workdir else None,
                "target_label": payload.get("target_label", "events_file"),
            }

        iteration = payload.get("iteration")
        agent = payload.get("agent")
        if iteration is None or not agent:
            raise ValueError(
                "payload needs either 'events_file' or "
                "('iteration', 'agent')"
            )
        logs_dir = state_dir / "logs" / f"{int(iteration):03d}"
        candidates: List[Path] = sorted(
            logs_dir.glob(f"{agent}*.events.jsonl")
        )
        if not candidates:
            raise FileNotFoundError(
                f"no events file for agent {agent!r} in {logs_dir}"
            )
        events = candidates[-1]
        workspace = state_dir.parent / "workspace"
        if not workspace.is_dir():
            workspace = state_dir  # best-effort fallback
        return {
            "events_file": events,
            "target_workdir": workspace,
            "target_label": f"iter{iteration}:{agent}",
        }


CONFIG = VerifyPatchSeriesQAConfig()

