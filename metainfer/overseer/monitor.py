"""Deterministic evidence collector and gate for the MetaInfer overseer.

The overseer is deliberately not an autonomous patcher.  It reads one task's
state and workspace, produces an evidence bundle, classifies the failure, and
emits a gate decision.  The coding agent (or a human) remains responsible for
the actual intervention.

The six chart roles map to functions here:

* Evidence input -> :func:`collect`
* Observe        -> :func:`observe`
* Diagnose       -> :func:`diagnose`
* Meta gate      -> the ``gate`` section of the diagnosis
* Intervene      -> the ``intervention`` section (recommendation only)
* Learn          -> the ``learning`` section (candidate lesson only)

The harness is read-only; :func:`write_report` only writes under ``--out``.
"""

from __future__ import annotations

import json
import os
import re
import time
from collections import Counter, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


SCHEMA_VERSION = 1
FAILURE_STATES = {
    "failed", "failure", "error", "killed", "timeout", "timed_out",
    "aborted", "cancelled", "canceled", "stuck", "blocked",
}
ACTIVE_AGENT_STATES = {"running", "started", "launching", "working"}
SUCCESS_STATES = {
    "done", "success", "succeeded", "completed", "complete", "promoted",
    "ok", "passed", "healthy",
}

ARTIFACT_NAMES = (
    "plan.md",
    "test_spec.md",
    "plan_manifest.json",
    "oracle-report.json",
    "server.stderr",
    "retrospective.md",
    "perf.json",
    "perf_plan.md",
    "review.md",
    "status.json",
    "events.jsonl",
    "failure.md",
)

ARTIFACT_TERMS = (
    "build", "compile", "linker", "undefined reference", "cmake",
    "test", "numeric", "correctness", "assert", "segfault", "server",
    "performance", "perf", "regression", "benchmark", "shape mismatch",
)
ENVIRONMENT_TERMS = (
    "command not found", "not installed", "permission denied",
    "connection refused", "no such file or directory", "no space left",
    "cannot allocate", "npu not found", "device not found",
    "backend unavailable", "toolchain missing", "missing binary",
)
CONTRACT_TERMS = (
    "contract", "tolerance", "threshold", "frozen suite", "frozen contract",
    "acceptance gate", "gate changed", "oracle mismatch", "golden mismatch",
)
KNOWLEDGE_TERMS = (
    "knowledge", "notebook", "doc conflict", "documentation conflict",
    "expired note", "stale note", "wrong doc", "missing doc",
)


def _load_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _load_jsonl(path: Path, limit: int = 200) -> List[Dict[str, Any]]:
    rows: deque = deque(maxlen=limit)
    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    value = json.loads(line)
                except ValueError:
                    continue
                if isinstance(value, dict):
                    rows.append(value)
    except OSError:
        return []
    return list(rows)


def _tail(path: Path, max_bytes: int = 8192, max_lines: int = 40) -> str:
    try:
        data = path.read_bytes()[-max_bytes:]
    except OSError:
        return ""
    lines = data.decode("utf-8", errors="replace").splitlines()
    return "\n".join(lines[-max_lines:]).strip()


def _pid_alive(pid: Any) -> bool:
    try:
        number = int(pid)
    except (TypeError, ValueError):
        return False
    if number <= 0:
        return False
    try:
        os.kill(number, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _latest_mtime_age(path: Path, now: float) -> Optional[float]:
    latest: Optional[float] = None
    try:
        for entry in path.rglob("*"):
            if not entry.is_file():
                continue
            try:
                mtime = entry.stat().st_mtime
            except OSError:
                continue
            if latest is None or mtime > latest:
                latest = mtime
    except OSError:
        return None
    if latest is None:
        return None
    return max(0.0, round(now - latest, 1))


def _as_float(value: Any) -> Optional[float]:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if result == result else None


def _iso(ts: Optional[float]) -> Optional[str]:
    if ts is None:
        return None
    try:
        return datetime.fromtimestamp(ts, timezone.utc).isoformat()
    except (OverflowError, OSError, ValueError):
        return None


def _short(value: Any, limit: int = 220) -> str:
    text = " ".join(str(value or "").split())
    return text[:limit]


def _normalize_failure(text: str) -> str:
    folded = text.casefold()
    folded = re.sub(r"/[\w.@+,:=~-]+(?:/[\w.@+,:=~-]+)+", "<path>", folded)
    folded = re.sub(r"\b[0-9a-f]{8}-[0-9a-f-]{20,}\b", "<id>", folded)
    folded = re.sub(r"\b0x[0-9a-f]+\b", "<hex>", folded)
    folded = re.sub(r"\b\d+(?:\.\d+)?\b", "<n>", folded)
    return " ".join(folded.split())[:280]


def _value_status(value: Any) -> str:
    if isinstance(value, dict):
        return str(value.get("status") or value.get("phase") or value.get("outcome") or "")
    return str(value or "")


def _phase_failures(record: Dict[str, Any]) -> List[Dict[str, Any]]:
    failures: List[Dict[str, Any]] = []
    phases = record.get("phases")
    if not isinstance(phases, dict):
        return failures
    for name, value in phases.items():
        status = _value_status(value).casefold()
        error = value.get("error") if isinstance(value, dict) else None
        if status in FAILURE_STATES or error:
            failures.append({
                "iteration": record.get("iteration"),
                "phase": name,
                "status": status or "error",
                "error": _short(error),
            })
    return failures


def _iteration_failures(records: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    failed: List[Dict[str, Any]] = []
    phases: List[Dict[str, Any]] = []
    for record in records:
        status = str(record.get("status") or "").casefold()
        reason = record.get("failure_reason") or record.get("outcome")
        if status in FAILURE_STATES or reason:
            failed.append({
                "iteration": record.get("iteration"),
                "status": status or "failed",
                "failure_reason": _short(reason),
                "outcome": _short(record.get("outcome")),
            })
        phases.extend(_phase_failures(record))
    return failed, phases


def _agent_failures(agents: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    failed: List[Dict[str, Any]] = []
    for agent in agents:
        if not isinstance(agent, dict):
            continue
        status = str(agent.get("phase") or agent.get("status") or "").casefold()
        success = agent.get("success")
        if (
            status in FAILURE_STATES
            or success is False
            or bool(agent.get("killed"))
            or bool(agent.get("error"))
        ):
            failed.append({
                "name": agent.get("name"),
                "role": agent.get("role"),
                "phase": agent.get("phase"),
                "attempt": agent.get("attempt"),
                "killed": bool(agent.get("killed")),
                "success": success,
                "error": _short(agent.get("error")),
                "log_file": agent.get("log_file"),
            })
    return failed


def _log_failures(state_dir: Path) -> List[Dict[str, Any]]:
    failures: List[Dict[str, Any]] = []
    for path in sorted((state_dir / "logs").glob("*/*.status.json")):
        data = _load_json(path, {})
        if not isinstance(data, dict):
            continue
        status = str(data.get("status") or data.get("phase") or "").casefold()
        if status in FAILURE_STATES or data.get("error") or data.get("timed_out"):
            failures.append({
                "path": str(path),
                "status": status or "error",
                "error": _short(data.get("error") or data.get("message")),
                "timed_out": bool(data.get("timed_out")),
            })
    return failures


def _timeline_errors(events: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    errors: List[Dict[str, Any]] = []
    for event in events:
        event_type = str(event.get("type") or "").casefold()
        payload = event.get("payload")
        payload_text = json.dumps(payload, ensure_ascii=False, default=str) if payload else ""
        if (
            any(term in event_type for term in ("fail", "error", "timeout", "abort", "crash"))
            or any(term in payload_text.casefold() for term in ("error", "exception", "timed_out"))
        ):
            errors.append({
                "ts": event.get("ts"),
                "type": event.get("type"),
                "payload": _short(payload_text),
            })
    return errors[-12:]


def _latest_record(records: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not records:
        return None

    def key(record: Dict[str, Any]) -> Tuple[int, float]:
        try:
            iteration = int(record.get("iteration") or 0)
        except (TypeError, ValueError):
            iteration = 0
        return iteration, _as_float(record.get("started_at")) or 0.0

    return max(records, key=key)


def _iteration_dir(workspace_dir: Optional[Path], iteration: Any) -> Optional[Path]:
    if workspace_dir is None or iteration is None:
        return None
    candidates = []
    try:
        number = int(iteration)
    except (TypeError, ValueError):
        return None
    candidates.extend([
        workspace_dir / f"{number:03d}",
        workspace_dir / str(number),
    ])
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return None


def _artifacts(iter_dir: Optional[Path]) -> List[Dict[str, Any]]:
    if iter_dir is None:
        return []
    found: List[Dict[str, Any]] = []
    for name in ARTIFACT_NAMES:
        path = iter_dir / name
        if path.is_file():
            try:
                size = path.stat().st_size
            except OSError:
                size = None
            found.append({"name": name, "path": str(path), "size": size})
    return found


def _top_level_entries(iter_dir: Optional[Path]) -> List[str]:
    if iter_dir is None:
        return []
    try:
        return sorted(entry.name for entry in iter_dir.iterdir() if entry.is_file())[:60]
    except OSError:
        return []


def _failure_text(
    run: Dict[str, Any],
    failed_iterations: Sequence[Dict[str, Any]],
    failed_phases: Sequence[Dict[str, Any]],
    failed_agents: Sequence[Dict[str, Any]],
    failed_logs: Sequence[Dict[str, Any]],
    timeline_errors: Sequence[Dict[str, Any]],
    stderr_tail: str,
) -> str:
    parts: List[str] = []
    for key in ("final_status", "last_outcome", "last_transition_label"):
        if run.get(key):
            parts.append(str(run[key]))
    for item in failed_iterations:
        parts.extend(str(item.get(key) or "") for key in ("status", "failure_reason", "outcome"))
    for item in failed_phases:
        parts.extend(str(item.get(key) or "") for key in ("phase", "status", "error"))
    for item in failed_agents:
        parts.extend(str(item.get(key) or "") for key in ("name", "role", "phase", "error"))
        if item.get("killed"):
            parts.append("killed")
    for item in failed_logs:
        parts.extend(str(item.get(key) or "") for key in ("status", "error"))
        if item.get("timed_out"):
            parts.append("timed_out")
    for item in timeline_errors:
        parts.extend(str(item.get(key) or "") for key in ("type", "payload"))
    if stderr_tail:
        parts.append(stderr_tail)
    return "\n".join(part for part in parts if part)[:12000]


def collect(
    state_dir: Path,
    workspace_dir: Optional[Path] = None,
    *,
    now: Optional[float] = None,
    stale_after_s: int = 900,
) -> Dict[str, Any]:
    """Collect one read-only snapshot of a MetaInfer task."""
    now = time.time() if now is None else float(now)
    state_dir = Path(state_dir).expanduser().resolve()
    if not (state_dir / "run.json").is_file() and (state_dir / "state" / "run.json").is_file():
        state_dir = state_dir / "state"
    if workspace_dir is None:
        candidate = state_dir.parent / "workspace"
        workspace_dir = candidate if candidate.is_dir() else None
    elif workspace_dir is not None:
        workspace_dir = Path(workspace_dir).expanduser().resolve()

    run = _load_json(state_dir / "run.json", {})
    if not isinstance(run, dict):
        run = {}
    requirements = _load_json(state_dir / "requirements.json", {})
    if not isinstance(requirements, dict):
        requirements = {}
    agents_doc = _load_json(state_dir / "agents.json", {})
    agents = agents_doc.get("agents", []) if isinstance(agents_doc, dict) else []
    if not isinstance(agents, list):
        agents = []
    timeline = _load_jsonl(state_dir / "timeline.jsonl")
    iteration_records: List[Dict[str, Any]] = []
    for path in sorted((state_dir / "iterations").glob("*.json")):
        record = _load_json(path, None)
        if isinstance(record, dict):
            record.setdefault("iteration", path.stem)
            iteration_records.append(record)

    failed_iterations, failed_phases = _iteration_failures(iteration_records)
    failed_agents = _agent_failures(agents)
    failed_logs = _log_failures(state_dir)
    timeline_errors = _timeline_errors(timeline)
    latest = _latest_record(iteration_records)
    iteration = run.get("current_iteration") or (latest or {}).get("iteration")
    iter_dir = _iteration_dir(workspace_dir, iteration)
    stderr_tail = _tail(iter_dir / "server.stderr") if iter_dir else ""
    artifacts = _artifacts(iter_dir)

    last_update = _as_float(run.get("last_update"))
    if last_update is None:
        try:
            last_update = (state_dir / "run.json").stat().st_mtime
        except OSError:
            last_update = None
    state_age_s = None if last_update is None else max(0.0, round(now - last_update, 1))
    last_event_ts = _as_float(timeline[-1].get("ts")) if timeline else None
    last_event_age_s = None if last_event_ts is None else max(0.0, round(now - last_event_ts, 1))
    latest_log_age_s = _latest_mtime_age(state_dir / "logs", now)

    pid_doc = _load_json(state_dir / "orchestrator.pid", {})
    pid = pid_doc.get("pid") if isinstance(pid_doc, dict) else None
    live_orchestrator = _pid_alive(pid) and not run.get("finished")

    active_agents = []
    for agent in agents:
        if not isinstance(agent, dict):
            continue
        status = str(agent.get("phase") or agent.get("status") or "").casefold()
        age = _as_float(agent.get("last_output_age_s"))
        if status in ACTIVE_AGENT_STATES and (age is None or age <= stale_after_s):
            active_agents.append({
                "name": agent.get("name"),
                "role": agent.get("role"),
                "phase": agent.get("phase"),
                "last_output_age_s": age,
            })

    stalled = bool(
        not run.get("finished")
        and state_age_s is not None
        and state_age_s > stale_after_s
        and (last_event_age_s is None or last_event_age_s > stale_after_s)
        and (latest_log_age_s is None or latest_log_age_s > stale_after_s)
        and not active_agents
        and not live_orchestrator
    )

    failure_text = _failure_text(
        run, failed_iterations, failed_phases, failed_agents,
        failed_logs, timeline_errors, stderr_tail,
    )
    signatures = Counter(
        _normalize_failure(text)
        for text in (
            [item.get("failure_reason") for item in failed_iterations]
            + [item.get("error") for item in failed_phases]
            + [item.get("error") for item in failed_agents]
            + [item.get("error") for item in failed_logs]
        )
        if text
    )
    repeated = [
        {"signature": signature, "count": count}
        for signature, count in signatures.most_common()
        if count >= 2
    ]

    events = []
    for event in timeline[-12:]:
        events.append({
            "ts": event.get("ts"),
            "type": event.get("type"),
            "payload": _short(json.dumps(event.get("payload"), ensure_ascii=False, default=str))
            if event.get("payload") is not None else "",
        })

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": _iso(now),
        "task": {
            "task_id": run.get("task_id") or requirements.get("task_id"),
            "task_type": requirements.get("task_type"),
            "label": requirements.get("label"),
            "state_dir": str(state_dir),
            "workspace_dir": str(workspace_dir) if workspace_dir else None,
            "input_ok": bool(run),
            "iteration": iteration,
            "iteration_dir": str(iter_dir) if iter_dir else None,
            "current_phase": run.get("current_phase"),
            "finished": bool(run.get("finished")),
            "final_status": run.get("final_status"),
            "last_update": last_update,
            "state_age_s": state_age_s,
            "last_event_age_s": last_event_age_s,
            "latest_log_age_s": latest_log_age_s,
            "live_orchestrator": live_orchestrator,
        },
        "state": {
            "run": run,
            "requirements_summary": {
                key: requirements.get(key)
                for key in ("task_type", "label", "target_model", "target_hardware", "max_iterations")
                if requirements.get(key) is not None
            },
            "iteration_records": iteration_records,
            "agents": agents,
        },
        "timeline": {
            "count": len(timeline),
            "recent": events,
            "errors": timeline_errors,
            "event_types": Counter(str(event.get("type") or "") for event in timeline).most_common(12),
        },
        "logs": {
            "failed_status_files": failed_logs,
        },
        "artifacts": {
            "iteration_dir": str(iter_dir) if iter_dir else None,
            "files": artifacts,
            "top_level": _top_level_entries(iter_dir),
            "server_stderr_tail": stderr_tail,
        },
        "failures": {
            "iterations": failed_iterations,
            "phases": failed_phases,
            "agents": failed_agents,
            "logs": failed_logs,
            "timeline": timeline_errors,
            "repeated_signatures": repeated,
            "text": failure_text,
        },
        "activity": {
            "active_agents": active_agents,
            "live_orchestrator": live_orchestrator,
            "latest_log_age_s": latest_log_age_s,
            "stalled": stalled,
            "stale_after_s": stale_after_s,
        },
        "warnings": [
            warning for warning in (
                None if (state_dir / "run.json").is_file() else "run.json missing",
                None if (state_dir / "timeline.jsonl").is_file() else "timeline.jsonl missing",
                None if agents else "agents.json has no agents",
                None if workspace_dir else "workspace directory not provided and not inferred",
            ) if warning
        ],
    }


def observe(evidence: Dict[str, Any]) -> Dict[str, Any]:
    """Turn raw evidence into a small, explicit observation."""
    task = evidence.get("task", {})
    failures = evidence.get("failures", {})
    activity = evidence.get("activity", {})
    signals: List[Dict[str, Any]] = []

    if not task.get("input_ok", True):
        signals.append({
            "code": "state_missing",
            "detail": "run.json is not readable or not present",
            "source": "state directory",
        })
    if task.get("finished"):
        signals.append({
            "code": "task_finished",
            "detail": f"final_status={task.get('final_status')}",
            "source": "run.json",
        })
    if evidence.get("activity", {}).get("stalled"):
        signals.append({
            "code": "task_stalled",
            "detail": f"state_age_s={task.get('state_age_s')} > {activity.get('stale_after_s')}",
            "source": "run.json",
        })
    for item in failures.get("agents", []):
        signals.append({
            "code": "agent_failed",
            "detail": f"{item.get('role') or item.get('name')}: {item.get('error') or item.get('phase')}",
            "source": item.get("log_file") or "agents.json",
        })
    for item in failures.get("iterations", []):
        signals.append({
            "code": "iteration_failed",
            "detail": f"iter {item.get('iteration')}: {item.get('failure_reason') or item.get('status')}",
            "source": "iterations/*.json",
        })
    for item in failures.get("phases", [])[:8]:
        signals.append({
            "code": "phase_failed",
            "detail": f"iter {item.get('iteration')} {item.get('phase')}: {item.get('error') or item.get('status')}",
            "source": "iterations/*.json",
        })
    for item in failures.get("logs", [])[:8]:
        signals.append({
            "code": "log_failed",
            "detail": f"{item.get('status')}: {item.get('error')}",
            "source": item.get("path"),
        })
    for item in failures.get("repeated_signatures", []):
        signals.append({
            "code": "repeated_failure",
            "detail": f"count={item.get('count')} signature={item.get('signature')}",
            "source": "normalized failure text",
        })

    failed = bool(
        failures.get("iterations") or failures.get("agents")
        or failures.get("phases") or failures.get("logs")
    )
    final_status = str(task.get("final_status") or "").casefold()
    if not task.get("input_ok", True):
        health = "unknown"
    elif task.get("finished") and (not final_status or final_status in SUCCESS_STATES):
        health = "completed"
    elif task.get("finished"):
        health = "failed"
    elif activity.get("stalled"):
        health = "stalled"
    elif failed:
        health = "failed"
    else:
        health = "healthy"

    return {
        "health": health,
        "signals": signals[:20],
        "counts": {
            "agents": len(failures.get("agents", [])),
            "iterations": len(failures.get("iterations", [])),
            "phases": len(failures.get("phases", [])),
            "logs": len(failures.get("logs", [])),
            "repeated_signatures": len(failures.get("repeated_signatures", [])),
        },
        "summary": _observation_summary(health, task, failures, activity),
    }


def _observation_summary(
    health: str,
    task: Dict[str, Any],
    failures: Dict[str, Any],
    activity: Dict[str, Any],
) -> str:
    if health == "completed":
        return f"task finished with final_status={task.get('final_status')}"
    if health == "stalled":
        return "no recent state/agent activity; the task may be stuck, dead, or waiting outside the state file"
    if health == "healthy":
        return "task is active and no failed agent/iteration/phase was found in the collected evidence"
    return (
        f"failed agents={len(failures.get('agents', []))}, "
        f"failed iterations={len(failures.get('iterations', []))}, "
        f"failed phases={len(failures.get('phases', []))}; "
        f"stalled={bool(activity.get('stalled'))}"
    )


def _contains(text: str, terms: Iterable[str]) -> Optional[str]:
    for term in terms:
        if term in text:
            return term
    return None


def diagnose(evidence: Dict[str, Any], observation: Dict[str, Any]) -> Dict[str, Any]:
    """Classify the observation and choose the smallest safe intervention."""
    task = evidence.get("task", {})
    failures = evidence.get("failures", {})
    text = str(failures.get("text") or "").casefold()
    failed_count = (
        len(failures.get("agents", []))
        + len(failures.get("iterations", []))
        + len(failures.get("phases", []))
        + len(failures.get("logs", []))
    )
    repeated = bool(failures.get("repeated_signatures"))
    stalled = bool(evidence.get("activity", {}).get("stalled"))

    if not task.get("input_ok", True):
        return _diagnosis(
            "input_error", "high",
            "run.json is missing or unreadable; there is no authoritative task state",
            observation, [], human=True, scope="human", gate="human_gate",
            actions=[
                "Locate the correct state directory or restore the missing state file.",
                "Do not infer task health from a partial workspace.",
            ],
            do_not=[
                "Do not treat a missing state file as a healthy or completed task.",
                "Do not start a new run until the old state is preserved.",
            ],
        )

    if observation.get("health") == "completed":
        return _diagnosis(
            "completed", "high",
            "run.json is finished and final_status is a success state",
            observation, [], human=False, scope="none", gate="continue",
            actions=["Archive the evidence bundle and update the retrospective."],
            do_not=["Do not re-run a completed task without a new hypothesis."],
        )

    if observation.get("health") == "healthy":
        return _diagnosis(
            "healthy", "medium",
            "no failed artifact, agent, iteration, or phase found",
            observation, [], human=False, scope="none", gate="continue",
            actions=["Keep observing; do not intervene without a new signal."],
            do_not=["Do not change the generator merely because the run is active."],
        )

    contract_term = _contains(text, CONTRACT_TERMS)
    knowledge_term = _contains(text, KNOWLEDGE_TERMS)
    env_term = _contains(text, ENVIRONMENT_TERMS)
    artifact_term = _contains(text, ARTIFACT_TERMS)

    if contract_term:
        return _diagnosis(
            "contract", "high" if failed_count >= 2 else "medium",
            f"failure text matches contract term: {contract_term}",
            observation, failures.get("repeated_signatures", []),
            human=True, scope="human", gate="human_gate",
            actions=[
                "Stop automatic promotion.",
                "Show the contract, oracle/threshold diff, and failing evidence to a human.",
                "Only a human may change a frozen suite, tolerance, threshold, or acceptance contract.",
            ],
            do_not=[
                "Do not edit the frozen test/oracle to make the failure disappear.",
                "Do not promote a candidate through a changed contract.",
            ],
        )

    if knowledge_term:
        return _diagnosis(
            "knowledge", "medium",
            f"failure text matches knowledge term: {knowledge_term}",
            observation, failures.get("repeated_signatures", []),
            human=False, scope="knowledge", gate="meta_intervene",
            actions=[
                "Identify the conflicting, expired, or missing knowledge entry.",
                "Patch the knowledge source, not the failing artifact.",
                "Re-run the same gate after the knowledge change.",
            ],
            do_not=[
                "Do not overwrite the knowledge base without recording the conflict and source.",
                "Do not use an unverified note as a contract.",
            ],
        )

    if env_term:
        return _diagnosis(
            "environment", "high",
            f"failure text matches environment term: {env_term}",
            observation, failures.get("repeated_signatures", []),
            human=False, scope="environment", gate="retry_or_halt",
            actions=[
                "Fix or retry the environment/toolchain; keep the generator and artifact unchanged.",
                "If the dependency cannot be restored, stop and preserve the evidence.",
            ],
            do_not=[
                "Do not send an environment failure to the meta-evolution loop.",
                "Do not rewrite the artifact to mask a missing binary or device.",
            ],
        )

    if repeated:
        return _diagnosis(
            "generator", "high",
            "the same normalized failure recurs across independent evidence items",
            observation, failures.get("repeated_signatures", []),
            human=False, scope="meta", gate="meta_intervene",
            actions=[
                "Change one generator policy only: plan contract, retry policy, context budget, or review gate.",
                "Record the current generator snapshot and a rollback point before the change.",
                "Keep the artifact contract and frozen suites unchanged.",
                "If the change touches a high-risk path or contract, route it to a human.",
            ],
            do_not=[
                "Do not patch the artifact again with the same retry.",
                "Do not change multiple generator variables in one iteration.",
            ],
        )

    if artifact_term:
        return _diagnosis(
            "artifact", "medium" if failed_count == 1 else "high",
            f"failure text matches artifact term: {artifact_term}",
            observation, failures.get("repeated_signatures", []),
            human=False, scope="inner", gate="inner_retry",
            actions=[
                "Keep the generator frozen; repair the failing artifact in the inner loop.",
                "Cite the failing test, build log, numeric report, or server log.",
                "Re-run the same gate after the repair.",
            ],
            do_not=[
                "Do not change the planning or evolution policy for one artifact-local failure.",
                "Do not relax a frozen test or tolerance to get a PASS.",
            ],
        )

    if stalled:
        return _diagnosis(
            "stalled", "medium",
            "the task has no recent state or active agent but has not finished",
            observation, failures.get("repeated_signatures", []),
            human=True, scope="human", gate="human_gate",
            actions=[
                "Check the orchestrator/agent process and the last state/log timestamp.",
                "Resume from the last durable checkpoint if the process is dead.",
                "Preserve the evidence before restarting.",
            ],
            do_not=[
                "Do not blindly replay the same phase or kill/restart without a checkpoint.",
                "Do not treat a dead process as an artifact failure.",
            ],
        )

    return _diagnosis(
        "unknown", "low",
        "failures exist but the evidence does not match a known artifact/environment/contract class",
        observation, failures.get("repeated_signatures", []),
        human=True,
        scope="human",
        gate="human_gate",
        actions=[
            "Preserve the evidence and collect one more independent signal.",
            "Do not make a meta or contract change on an unknown class.",
        ],
        do_not=[
            "Do not infer a root cause from a single line.",
            "Do not promote or rewrite a contract without human review.",
        ],
    )


def _diagnosis(
    klass: str,
    confidence: str,
    reason: str,
    observation: Dict[str, Any],
    repeated: Sequence[Dict[str, Any]],
    *,
    human: bool,
    scope: str,
    gate: str,
    actions: Sequence[str],
    do_not: Sequence[str],
) -> Dict[str, Any]:
    return {
        "class": klass,
        "confidence": confidence,
        "reason": reason,
        "observation": observation,
        "repeated_signatures": list(repeated),
        "human_required": human,
        "gate": {
            "decision": gate,
            "human_required": human,
            "rule": f"class={klass}; repeated={bool(repeated)}; scope={scope}",
        },
        "intervention": {
            "scope": scope,
            "automatic": False,
            "actions": list(actions),
            "do_not": list(do_not),
        },
        "learning": {
            "candidate": _candidate_lesson(klass, reason, repeated),
            "status": "candidate_only",
            "promote_to_knowledge": False,
        },
    }


def _candidate_lesson(
    klass: str,
    reason: str,
    repeated: Sequence[Dict[str, Any]],
) -> str:
    if repeated:
        signature = repeated[0].get("signature")
        return f"{klass}: recurring signature {signature}; record the failed generator decision and the rollback evidence."
    return f"{klass}: {reason}; record only after an independent reproduction."


def build_report(
    evidence: Dict[str, Any],
    observation: Dict[str, Any],
    diagnosis: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": evidence.get("generated_at"),
        "read_only": True,
        "task": evidence.get("task"),
        "evidence": {
            "timeline": evidence.get("timeline"),
            "logs": evidence.get("logs"),
            "artifacts": evidence.get("artifacts"),
            "failures": evidence.get("failures"),
            "activity": evidence.get("activity"),
            "warnings": evidence.get("warnings"),
        },
        "observation": observation,
        "diagnosis": {
            key: diagnosis.get(key)
            for key in (
                "class", "confidence", "reason", "repeated_signatures",
                "human_required", "gate", "intervention", "learning",
            )
        },
    }


def render_markdown(report: Dict[str, Any]) -> str:
    task = report.get("task") or {}
    obs = report.get("observation") or {}
    diag = report.get("diagnosis") or {}
    gate = diag.get("gate") or {}
    intervention = diag.get("intervention") or {}
    learning = diag.get("learning") or {}

    lines = [
        f"# Overseer snapshot: {task.get('task_id') or '(unknown task)'}",
        "",
        f"- Generated: `{report.get('generated_at')}`",
        f"- Task type: `{task.get('task_type') or '-'}`",
        f"- State: `{task.get('state_dir') or '-'}`",
        f"- Workspace: `{task.get('workspace_dir') or '-'}`",
        f"- Iteration/phase: `{task.get('iteration')}` / `{task.get('current_phase') or '-'}`",
        f"- Finished: `{task.get('finished')}`; final_status: `{task.get('final_status')}`",
        f"- State age: `{task.get('state_age_s')}` s; last event age: `{task.get('last_event_age_s')}` s; "
        f"latest log age: `{task.get('latest_log_age_s')}` s; live orchestrator: `{task.get('live_orchestrator')}`",
        "",
        "## Evidence",
        f"- Health: **{obs.get('health')}**",
        f"- Counts: `{obs.get('counts')}`",
        f"- Summary: {obs.get('summary')}",
        "",
        "### Signals",
    ]
    signals = obs.get("signals") or []
    if signals:
        for signal in signals:
            lines.append(
                f"- `{signal.get('code')}`: {signal.get('detail')} "
                f"(`{signal.get('source')}`)"
            )
    else:
        lines.append("- No failure signal collected.")

    lines.extend([
        "",
        "## Diagnose",
        f"- Class: **{diag.get('class')}**",
        f"- Confidence: `{diag.get('confidence')}`",
        f"- Reason: {diag.get('reason')}",
    ])
    repeated = diag.get("repeated_signatures") or []
    if repeated:
        lines.append("- Repeated signatures:")
        for item in repeated:
            lines.append(f"  - count={item.get('count')} `{item.get('signature')}`")

    lines.extend([
        "",
        "## Meta-evaluation gate",
        f"- Decision: **{gate.get('decision')}**",
        f"- Human required: `{gate.get('human_required')}`",
        f"- Rule: `{gate.get('rule')}`",
        "",
        "## Intervention (recommendation only)",
        f"- Scope: `{intervention.get('scope')}`",
        f"- Automatic: `{intervention.get('automatic')}`",
    ])
    for action in intervention.get("actions") or []:
        lines.append(f"- Do: {action}")
    for item in intervention.get("do_not") or []:
        lines.append(f"- Do not: {item}")

    lines.extend([
        "",
        "## Learn",
        f"- Candidate: {learning.get('candidate')}",
        f"- Status: `{learning.get('status')}`; promote_to_knowledge: `{learning.get('promote_to_knowledge')}`",
        "",
        "## Evidence files",
    ])
    artifacts = (report.get("evidence") or {}).get("artifacts") or {}
    for item in artifacts.get("files") or []:
        lines.append(f"- `{item.get('path')}` ({item.get('size')} bytes)")
    warnings = (report.get("evidence") or {}).get("warnings") or []
    if warnings:
        lines.extend(["", "## Warnings"])
        lines.extend(f"- {warning}" for warning in warnings)
    lines.append("")
    return "\n".join(lines)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def write_report(report: Dict[str, Any], out_dir: Path) -> Dict[str, str]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    monitor_path = out_dir / "monitor.json"
    decision_path = out_dir / "decision.json"
    markdown_path = out_dir / "diagnosis.md"
    _write_json(monitor_path, report)
    _write_json(decision_path, {
        "schema_version": report.get("schema_version"),
        "generated_at": report.get("generated_at"),
        "task": report.get("task"),
        "observation": report.get("observation"),
        "diagnosis": report.get("diagnosis"),
    })
    markdown_path.write_text(render_markdown(report), encoding="utf-8")
    return {
        "monitor": str(monitor_path),
        "decision": str(decision_path),
        "diagnosis": str(markdown_path),
    }


def run_monitor(
    state_dir: Path,
    workspace_dir: Optional[Path] = None,
    out_dir: Optional[Path] = None,
    *,
    now: Optional[float] = None,
    stale_after_s: int = 900,
) -> Dict[str, Any]:
    evidence = collect(
        state_dir,
        workspace_dir,
        now=now,
        stale_after_s=stale_after_s,
    )
    observation = observe(evidence)
    diagnosis = diagnose(evidence, observation)
    report = build_report(evidence, observation, diagnosis)
    if out_dir is not None:
        report["outputs"] = write_report(report, out_dir)
    return report
