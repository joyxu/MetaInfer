"""Task-specific state readers for verify-patch-series."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional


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


def read_state_graph(state_dir: Path) -> Dict[str, Any]:
    from metainfer.server.state_reader import read_run
    from metainfer.tasks.verify_patch_series.orchestrator import phases

    run = read_run(state_dir)
    return phases.graph_payload(
        run.get("current_phase", "idle"),
        run.get("last_outcome"),
        run.get("last_transition_label"),
    )


def _load_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def read_verdict(state_dir: Path) -> Dict[str, Any]:
    """Latest verdict: the promoted stable snapshot wins (authority)."""
    stable = _load_json(state_dir / "stable_verdict.json")
    if stable:
        return {"source": "stable_verdict", **stable}
    iterations = read_iterations(state_dir)
    for rec in reversed(iterations):
        verdict = rec.get("verdict")
        if isinstance(verdict, dict):
            return {
                "source": f"iteration {rec.get('n')}",
                "iteration": rec.get("n"),
                "verdict": verdict,
            }
    return {"source": None, "verdict": None}


def read_gate_report(state_dir: Path) -> Dict[str, Any]:
    """The most recent iteration's oracle report + diagnosis artifacts."""
    latest: Dict[str, Any] = {"iteration": None,
                              "oracle_report": None,
                              "stages": None}
    for rec in read_iterations(state_dir):
        n = rec.get("n")
        if n is None:
            continue
        report = _load_json(state_dir / "logs" / f"{n:03d}" / "oracle-report.json")
        if report is not None:
            latest = {"iteration": n, "oracle_report": report,
                      "stages": report.get("stages")}
    return latest
