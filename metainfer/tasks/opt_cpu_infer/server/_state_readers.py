"""Task-specific state readers for opt-cpu-infer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


def read_iterations(state_dir: Path) -> List[Dict[str, Any]]:
    iters_dir = state_dir / "iterations"
    if not iters_dir.exists():
        return []
    records: List[Dict[str, Any]] = []
    for p in sorted(iters_dir.glob("*.json")):
        try:
            records.append(json.loads(p.read_text(encoding="utf-8")))
        except (ValueError, OSError):
            continue
    return records


def _load(path: Path) -> Dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def read_baseline(state_dir: Path) -> Dict[str, Any] | None:
    return _load(state_dir / "oracle-baseline.json")


def read_best_candidate(state_dir: Path) -> Dict[str, Any] | None:
    return _load(state_dir / "best_candidate.json")


def read_state_graph(state_dir: Path) -> Dict[str, Any]:
    from metainfer.server.state_reader import read_run
    from metainfer.tasks.opt_cpu_infer.orchestrator import phases

    run = read_run(state_dir)
    return phases.graph_payload(
        run.get("current_phase", "idle"),
        run.get("last_outcome"),
        run.get("last_transition_label"),
    )
