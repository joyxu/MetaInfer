"""Iteration loop for verify-patch-series.

One iteration = one verification round.  The six-gate ladder is run by
the immutable oracle (:mod:`.oracles.gates`); agents plan, derive the
reproducer, diagnose infra faults, review the evidence chain, attribute
the problem's origin, and write the final report.  The series itself is
never modified — when the D review gate rejects the evidence chain, the
NEXT iteration strengthens the plan/repro and re-runs the gates.

Termination semantics:

* ``final_status="success"``  — the evidence chain was accepted by D and
  the final verdict was computed (the verdict itself may be *verified*,
  *rejected*, or anything in between — the task's job is the chain).
* ``final_status="stopped"``  — iteration cap hit with the chain still
  unaccepted (verdict stays inconclusive).
* ``final_status="aborted"``  — token budget exhausted mid-round.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from metainfer.orchestrator.iteration import IterationWorkspace
from metainfer.orchestrator.state import StateStore
from metainfer.orchestrator.subagent_manager import AgentResult, AgentSpec

from . import failure_routing, prompts, validation
from .oracles.gates import GateInfraError, GateRunner, compute_verdict
from .plugin import PLUGIN

_ROLE_TIMEOUT_S = {
    "planner": 1800,
    "repro_engineer": 1800,
    "reviewer": 1800,
    "historian": 1800,
    "reporter": 1200,
}


@dataclass
class OrchestratorConfig:
    workdir: Path                 # state_dir (metadata, worktrees live here)
    repo_root: Path
    notebooks_dir: Path
    iterations_root: Path         # workspace/<task_id>/
    logs_root: Path               # state_dir/logs/
    state_dir: Path
    max_iterations: int = 5


class Pipeline:
    def __init__(
        self,
        req: Dict[str, Any],
        store: StateStore,
        cfg: OrchestratorConfig,
        manager: Any,
        budget: Any = None,
    ) -> None:
        self.req = req
        self.store = store
        self.cfg = cfg
        self.manager = manager
        self.budget = budget
        self.contract: Dict[str, Any] = req["contract"]
        self.workspace = IterationWorkspace(
            cfg.iterations_root, cfg.logs_root,
            diagnostic_globs=PLUGIN.diagnostic_globs,
        )
        self.carried_failures: List[str] = []
        self.review_feedback: str = ""

    # ------------------------------------------------------------------ #
    # Agent plumbing
    # ------------------------------------------------------------------ #

    def _run_agent(
        self,
        name: str,
        role: str,
        prompt_text: str,
        iter_dir: Path,
        logs_dir: Path,
        timeout_s: int,
    ) -> AgentResult:
        logs_dir.mkdir(parents=True, exist_ok=True)
        prompt_file = logs_dir / f"{name}.prompt.txt"
        prompt_file.write_text(prompt_text, encoding="utf-8")
        spec = AgentSpec(
            name=name,
            role=role,
            prompt_file=prompt_file,
            workdir=iter_dir,
            log_dir=logs_dir,
            timeout_s=timeout_s,
            stuck_timeout_s=min(timeout_s, 900),
        )
        self.store.append_timeline("agent_launched",
                                   {"agent": name, "role": role})
        self.manager.launch(spec)
        result = self.manager.result(name)
        if result is None:
            result = AgentResult(
                name=name, role=role, success=False, returncode=-1,
                duration_s=0.0, error="manager returned no result",
                failure_mode="logic",
            )
        self.store.append_timeline(
            "agent_done",
            {
                "agent": name,
                "role": role,
                "success": bool(result.success),
                "failure_mode": result.failure_mode,
                "duration_s": round(result.duration_s, 1),
            },
        )
        return result

    def _budget_aborted(self) -> bool:
        return (
            self.budget is not None
            and self.budget.snapshot().exhausted
        )

    def _scan_forbidden(self, result: AgentResult) -> Optional[str]:
        """Agents verify; they never mutate the series, the kernel tree,
        or oracle worktrees, and in ssh mode they must not bypass the
        oracle by reaching the gate host themselves.

        Prompts are not an enforcement boundary — the event stream is
        scanned post-hoc.  IMPORTANT: only BASH tool invocations are
        scanned, not the whole event blob: agents legitimately *mention*
        the remote host or the ssh command in prose and artifacts
        (quoting the frozen contract), and flagging mere mentions burned
        a whole iteration once (B_repro false positive)."""
        kernel = str(self.contract.get("kernel_source", ""))
        wt_root_local = str(self.cfg.state_dir / "wt")
        bash_cmds: List[str] = []
        for ev in result.events or []:
            if not isinstance(ev, dict):
                continue
            part = ev.get("part")
            if not isinstance(part, dict) or part.get("tool") != "bash":
                continue
            bash_cmds.append(json.dumps(part.get("input", {}),
                                         default=str))
        blob = "\n".join(bash_cmds)
        forbidden = [
            f"git -C {kernel} am",
            f"git -C {kernel} apply",
            f"git -C {kernel} commit",
            f"git -C {kernel} checkout",
            f"git -C {kernel} reset",
            f"git -C {kernel} worktree",
            wt_root_local + "/",
            "git push",
        ]
        # ssh mode: action-shaped needles only — an actual ssh/sshpass
        # RUN in a bash tool, never a bare mention of the host.
        remote_host = str(self.contract.get("remote_host") or "")
        if self.contract.get("remote_mode") == "ssh":
            forbidden.append("sshpass")
            if remote_host:
                forbidden.append(f"ssh {remote_host}")
        for needle in forbidden:
            if needle in blob:
                return f"forbidden command pattern detected: {needle!r}"
        return None

    # ------------------------------------------------------------------ #
    # Iteration bookkeeping
    # ------------------------------------------------------------------ #

    def _record(
        self,
        n: int,
        phases: Dict[str, Any],
        *,
        status: str,
        started_at: float,
        failure_reason: Optional[str] = None,
        verdict: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        rec: Dict[str, Any] = {
            "n": n,
            "status": status,
            "started_at": started_at,
            "ended_at": time.time(),
            "phases": phases,
        }
        if failure_reason:
            rec["failure_reason"] = failure_reason
        if verdict:
            rec["verdict"] = verdict
        rec["duration_s"] = max(0.0, rec["ended_at"] - started_at)
        self.store.write_iteration(n, rec)
        return rec

    def _set_phase(self, phase: str, outcome: Optional[str] = None,
                   label: Optional[str] = None) -> None:
        kwargs: Dict[str, Any] = {"current_phase": phase}
        if outcome is not None:
            kwargs["last_outcome"] = outcome
        if label is not None:
            kwargs["last_transition_label"] = label
        self.store.update_run(**kwargs)

    # ------------------------------------------------------------------ #
    # Main loop
    # ------------------------------------------------------------------ #

    def run(self, is_resume: bool = False) -> None:
        max_iter = int(self.contract.get("max_iterations", 5) or 5)
        if is_resume:
            # Crash recovery: drop the top incomplete iteration (its dir
            # and record) and continue after the last complete one.
            dropped = self.workspace.discard_latest_incomplete()
            if dropped is not None:
                self.store.delete_iteration(dropped)
                self.store.append_timeline(
                    "iteration_discarded",
                    {"iteration": dropped,
                     "reason": "incomplete at orchestrator resume"},
                )
        n = self.workspace.latest_complete_number()
        while n < max_iter:
            if self._budget_aborted():
                self.store.update_run(
                    finished=True, final_status="aborted",
                    current_phase="finished",
                    notes=["token budget exhausted before iteration start"],
                )
                return
            n += 1
            if self._run_one_iteration(n):
                return  # finished (success path closed the run)
        self.store.update_run(
            finished=True, final_status="stopped",
            current_phase="finished",
            notes=[f"iteration cap ({max_iter}) reached with the evidence "
                   f"chain still unaccepted; verdict remains inconclusive"],
        )

    def _run_one_iteration(self, n: int) -> bool:
        """Run iteration ``n``. Returns True when the run is finished."""
        started_at = time.time()
        iter_dir = self.workspace.open_iteration(n)
        logs_dir = self.cfg.logs_root / f"{n:03d}"
        prev_iter_dir = logs_dir / "prev-iter"
        phases: Dict[str, Any] = {}
        self.store.update_run(current_iteration=n)
        self.store.append_timeline("iteration_started", {"iteration": n})

        # ---------------- A_plan ----------------
        self._set_phase("A_plan")
        result = self._run_agent(
            f"iter{n}-planner", "planner",
            prompts.plan_prompt(
                self.contract, iter_dir, logs_dir, prev_iter_dir,
                self.carried_failures, self.review_feedback,
            ),
            iter_dir, logs_dir, _ROLE_TIMEOUT_S["planner"],
        )
        phases["A_plan"] = {"outcome": "ok" if result.success else "fail"}
        if not result.success:
            return self._close_failed(
                n, started_at, phases, iter_dir,
                f"A_plan agent failed: {result.error or result.returncode}",
            )
        plan_check = validation.validate_plan_artifacts(iter_dir, self.contract)
        phases["A_plan"]["plan_gate"] = "ok" if plan_check["passed"] else "fail"
        if not plan_check["passed"]:
            return self._close_failed(
                n, started_at, phases, iter_dir,
                "A_plan machine gate: " + "; ".join(plan_check["failures"]),
            )

        # ---------------- B_repro ----------------
        self._set_phase("B_repro", "ok", "continue")
        result = self._run_agent(
            f"iter{n}-repro", "repro_engineer",
            prompts.repro_prompt(
                self.contract, iter_dir, logs_dir, prev_iter_dir,
                self.carried_failures, self.review_feedback,
            ),
            iter_dir, logs_dir, _ROLE_TIMEOUT_S["repro_engineer"],
        )
        phases["B_repro"] = {"outcome": "ok" if result.success else "fail"}
        if not result.success:
            return self._close_failed(
                n, started_at, phases, iter_dir,
                f"B_repro agent failed: {result.error or result.returncode}",
            )
        forbidden = self._scan_forbidden(result)
        if forbidden:
            return self._close_failed(
                n, started_at, phases, iter_dir, f"B_repro: {forbidden}",
            )
        repro_check = validation.validate_repro_artifact(iter_dir, self.contract)
        phases["B_repro"]["repro_gate"] = (
            "ok" if repro_check["passed"] else "fail"
        )
        if not repro_check["passed"]:
            return self._close_failed(
                n, started_at, phases, iter_dir,
                "B_repro machine gate: " + "; ".join(repro_check["failures"]),
            )
        repro_script = (
            iter_dir / "repro" / "run.sh"
            if repro_check.get("repro_source") == "agent-derived"
            else None
        )

        # ---------------- C_verify ----------------
        self._set_phase("C_verify", "ok", "continue")
        oracle_report = self._run_gates_with_debug(
            n, iter_dir, logs_dir, phases, repro_script,
        )
        if oracle_report is None:
            # Gate ladder could not run even after diagnosis; carried
            # failure already recorded.
            return self._close_failed(
                n, started_at, phases, iter_dir,
                "C_verify: gate ladder could not run (infra)",
            )
        phases["C_verify"] = {
            "outcome": "ok",
            "passed": oracle_report.get("passed") is True,
            "stage_summary": {
                s.get("id"): {
                    "passed": s.get("passed") is True,
                    "skipped": s.get("skipped") is True,
                    "summary": s.get("summary", ""),
                }
                for s in oracle_report.get("stages", [])
            },
        }
        self.store.append_timeline(
            "oracle_done",
            {"iteration": n, "passed": oracle_report.get("passed") is True},
        )

        # ---------------- D_review ----------------
        self._set_phase("D_review", "ok", "gates-done")
        result = self._run_agent(
            f"iter{n}-reviewer", "reviewer",
            prompts.review_prompt(self.contract, iter_dir, logs_dir, prev_iter_dir),
            iter_dir, logs_dir, _ROLE_TIMEOUT_S["reviewer"],
        )
        phases["D_review"] = {"outcome": "ok" if result.success else "fail"}
        review_md = iter_dir / "review.md"
        parsed = validation.parse_review_verdict(review_md)
        phases["D_review"]["verdict"] = parsed["verdict"]
        if not result.success or parsed["verdict"] is None:
            reason = parsed.get("reason") or f"agent failed: {result.error}"
            return self._close_failed(
                n, started_at, phases, iter_dir,
                f"D_review: {reason}",
            )
        self.review_feedback = (
            review_md.read_text(encoding="utf-8", errors="replace")
            if review_md.is_file() else ""
        )
        if parsed["verdict"] != "PASS":
            return self._close_failed(
                n, started_at, phases, iter_dir,
                "D_review: evidence chain rejected (NEEDS_FIX)",
            )

        # ---------------- E_attr ----------------
        self._set_phase("E_attr", "ok", "evidence-ok")
        result = self._run_agent(
            f"iter{n}-historian", "historian",
            prompts.attribution_prompt(
                self.contract, iter_dir, logs_dir, prev_iter_dir,
            ),
            iter_dir, logs_dir, _ROLE_TIMEOUT_S["historian"],
        )
        phases["E_attr"] = {"outcome": "ok" if result.success else "fail"}
        attr_path = iter_dir / "attribution.md"
        attr_check = validation.validate_attribution(
            attr_path,
            [iter_dir, logs_dir, prev_iter_dir, Path(self.contract["kernel_source"])],
        )
        phases["E_attr"]["evidence_gate"] = (
            "ok" if attr_check["passed"] else "fail"
        )
        if not result.success or not attr_check["passed"]:
            reason = "; ".join(attr_check["failures"]) or "agent failed"
            return self._close_failed(
                n, started_at, phases, iter_dir, f"E_attr: {reason}",
            )

        # ---------------- F_report + machine verdict ----------------
        self._set_phase("F_report", "ok", "continue")
        result = self._run_agent(
            f"iter{n}-reporter", "reporter",
            prompts.report_prompt(self.contract, iter_dir, logs_dir),
            iter_dir, logs_dir, _ROLE_TIMEOUT_S["reporter"],
        )
        phases["F_report"] = {"outcome": "ok" if result.success else "fail"}
        verdict = compute_verdict(oracle_report, parsed["verdict"])
        verdict_path = iter_dir / "verdict.json"
        verdict_path.write_text(
            json.dumps(verdict, indent=2) + "\n", encoding="utf-8"
        )
        if not result.success:
            return self._close_failed(
                n, started_at, phases, iter_dir,
                f"F_report agent failed: {result.error or result.returncode}",
                verdict=verdict,
            )

        # Promotion analog: the accepted evidence chain is promoted as the
        # stable verdict snapshot (oracle report anchored by sha256).
        self._promote_stable_verdict(n, verdict, verdict_path)
        self._set_phase("finished", "ok", "finish")
        self._record(
            n, phases, status="success", started_at=started_at,
            failure_reason=None, verdict=verdict,
        )
        self.workspace.mark_complete(n)
        self.store.update_run(
            finished=True, final_status="success", current_phase="finished",
            notes=[
                f"verdict: {verdict['overall']} "
                f"(axes: {', '.join(f'{k}={v}' for k, v in verdict['axes'].items())})"
            ],
        )
        self.store.append_timeline(
            "verification_complete",
            {"iteration": n, "verdict": verdict["overall"]},
        )
        return True

    # ------------------------------------------------------------------ #
    # Gates + bounded infra diagnosis
    # ------------------------------------------------------------------ #

    def _run_gates_with_debug(
        self,
        n: int,
        iter_dir: Path,
        logs_dir: Path,
        phases: Dict[str, Any],
        repro_script: Optional[Path],
    ) -> Optional[Dict[str, Any]]:
        """Run the ladder; on infra faults run ONE bounded diagnosis and
        retry once.  Returns the oracle report, or None when the ladder
        could not run at all."""
        # Worktrees live next to the tree being verified: local state_dir
        # in local mode, the contract's remote workdir in ssh mode.
        if self.contract.get("remote_mode") == "ssh":
            wt_root: Path = Path(self.contract["remote_workdir"]) / str(n)
        else:
            wt_root = self.cfg.state_dir / "wt" / str(n)
        attempt = 0
        while True:
            attempt += 1
            runner = GateRunner(
                self.contract,
                logs_dir=logs_dir,
                worktree_root=wt_root,
                repro_script=repro_script,
            )
            try:
                return runner.run()
            except GateInfraError as exc:
                text = f"gate infra failure: {exc}"
                route = failure_routing.classify_failure(text)
                self.store.append_timeline(
                    "gate_infra_failure",
                    {"iteration": n, "route": route["route_id"],
                     "attempt": attempt, "error": text[-500:]},
                )
                if attempt > 1 or route["category"] not in ("infra", "unclassified"):
                    self.carried_failures.append(
                        f"iter{n} C_verify infra: {text} (route={route['route_id']})"
                    )
                    return None
                # One bounded diagnosis attempt, then retry the ladder.
                self._set_phase("C_debug", "fail", "infra-fail")
                debug_result = self._run_agent(
                    f"iter{n}-c-debugger.attempt{attempt}", "c_debugger",
                    prompts.debug_prompt(
                        self.contract, iter_dir, logs_dir, route, text,
                    ),
                    iter_dir, logs_dir, route.get("debugger_timeout_s", 900),
                )
                phases.setdefault("C_debug", {"attempts": []})
                phases["C_debug"]["attempts"].append(
                    {"route": route["route_id"],
                     "outcome": "ok" if debug_result.success else "fail"}
                )
                self._set_phase("C_verify", "ok", "retry-once")

    def _promote_stable_verdict(
        self, n: int, verdict: Dict[str, Any], verdict_path: Path,
    ) -> None:
        import hashlib
        try:
            verdict_sha = hashlib.sha256(
                verdict_path.read_bytes()
            ).hexdigest()
        except OSError:
            verdict_sha = ""
        payload = {
            "schema_version": 1,
            "iteration": n,
            "promoted_at": time.time(),
            "verdict": verdict,
            "verdict_path": str(verdict_path.resolve()),
            "verdict_sha256": verdict_sha,
        }
        path = self.cfg.state_dir / "stable_verdict.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)
        self.store.append_timeline(
            "stable_verdict_promotion",
            {"iteration": n, "overall": verdict.get("overall")},
        )

    # ------------------------------------------------------------------ #

    def _close_failed(
        self,
        n: int,
        started_at: float,
        phases: Dict[str, Any],
        iter_dir: Path,
        reason: str,
        verdict: Optional[Dict[str, Any]] = None,
    ) -> bool:
        self.carried_failures.append(f"iter{n} {reason}")
        self._record(
            n, phases, status="failed", started_at=started_at,
            failure_reason=reason, verdict=verdict,
        )
        self.workspace.mark_complete(n)
        self._set_phase("A_plan", "fail", "needs-fix")
        self.store.append_timeline(
            "iteration_failed", {"iteration": n, "reason": reason[-500:]},
        )
        return False
