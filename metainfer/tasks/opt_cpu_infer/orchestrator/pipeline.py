"""Iteration loop for opt-cpu-infer.

One iteration = ONE mechanism-classified optimization hypothesis,
replayed deterministically by the oracle (candidate worktree + build +
correctness + bench) and judged by the ratchet.  Accepted candidates
update ``best_candidate.json``; the final report summarizes the whole
journey.  A rejected candidate is a legitimate finding — negative
results are recorded, never hidden.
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

from . import prompts, validation
from .oracles.gates import GateInfraError, OptGateRunner
from .plugin import PLUGIN

_ROLE_TIMEOUT_S = {
    "planner": 1800,
    "implementer": 1800,
    "reviewer": 1800,
    "perf_planner": 1800,
    "reporter": 1200,
}


@dataclass
class OrchestratorConfig:
    workdir: Path
    repo_root: Path
    notebooks_dir: Path
    iterations_root: Path
    logs_root: Path
    state_dir: Path
    max_iterations: int = 5


class Pipeline:
    def __init__(self, req, store: StateStore, cfg: OrchestratorConfig,
                 manager, budget=None) -> None:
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
        self.runner = OptGateRunner(
            self.contract,
            logs_dir=cfg.logs_root / "000-baseline",  # switched per iteration
            state_dir=cfg.state_dir,
        )
        self._runner_logs_root = cfg.logs_root
        self.baseline: Optional[Dict[str, Any]] = None
        self.iteration_summaries: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------ #

    def _run_agent(self, name, role, prompt_text, iter_dir, logs_dir,
                   timeout_s):
        logs_dir.mkdir(parents=True, exist_ok=True)
        prompt_file = logs_dir / f"{name}.prompt.txt"
        prompt_file.write_text(prompt_text, encoding="utf-8")
        spec = AgentSpec(
            name=name, role=role, prompt_file=prompt_file,
            workdir=iter_dir, log_dir=logs_dir, timeout_s=timeout_s,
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
            {"agent": name, "role": role, "success": bool(result.success),
             "failure_mode": result.failure_mode,
             "duration_s": round(result.duration_s, 1)},
        )
        return result

    def _budget_aborted(self) -> bool:
        return (self.budget is not None
                and self.budget.snapshot().exhausted)

    def _set_phase(self, phase, outcome=None, label=None):
        kwargs: Dict[str, Any] = {"current_phase": phase}
        if outcome is not None:
            kwargs["last_outcome"] = outcome
        if label is not None:
            kwargs["last_transition_label"] = label
        self.store.update_run(**kwargs)

    def _record(self, n, phases, *, status, started_at,
                failure_reason=None, hypothesis=None, accepted=None,
                gain_pct=None, oracle_report=None,
                oracle_report_stage_summary=None):
        rec: Dict[str, Any] = {
            "n": n, "status": status,
            "started_at": started_at, "ended_at": time.time(),
            "phases": phases,
        }
        if failure_reason:
            rec["failure_reason"] = failure_reason
        if hypothesis is not None:
            rec["hypothesis"] = hypothesis
        if accepted is not None:
            rec["accepted"] = accepted
        if gain_pct is not None:
            rec["gain_pct"] = gain_pct
        if oracle_report_stage_summary is not None:
            rec["oracle_report_stage_summary"] = oracle_report_stage_summary
        self.iteration_summaries.append(rec)
        self.store.write_iteration(n, rec)

    def _promote_best(self, n, report, iter_dir, change_kinds):
        best_path = self.cfg.state_dir / "best_candidate.json"
        e = {}
        for s in report.get("stages", []):
            if s.get("id") == "E_perf":
                e = s
        if not e.get("passed"):
            return
        prev = None
        if best_path.exists():
            try:
                prev = json.loads(best_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                prev = None
        if prev and prev.get("primary_ts", 0) >= e.get("primary_ts", 0):
            return
        payload = {
            "schema_version": 1,
            "iteration": n,
            "promoted_at": time.time(),
            "mechanism": "see iteration record",
            "primary_ts": e.get("primary_ts"),
            "baseline_ts": e.get("baseline_primary_ts"),
            "gain_pct": e.get("gain_pct"),
            "change_kinds": change_kinds,
            "evidence_dir": str(iter_dir.resolve()),
        }
        tmp = best_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n",
                       encoding="utf-8")
        tmp.replace(best_path)
        self.store.append_timeline("best_candidate_promotion",
                                   {"iteration": n,
                                    "gain_pct": e.get("gain_pct")})

    # ------------------------------------------------------------------ #
    # Main loop
    # ------------------------------------------------------------------ #

    def run(self, is_resume: bool = False) -> None:
        max_iter = int(self.contract.get("max_iterations", 5) or 5)
        if is_resume:
            dropped = self.workspace.discard_latest_incomplete()
            if dropped is not None:
                self.store.delete_iteration(dropped)
        n = self.workspace.latest_complete_number()

        # Baseline first: the ratchet floor must exist before planning.
        try:
            self.baseline = self.runner.baseline()
            self.store.append_timeline(
                "baseline_measured",
                {"ppl": self.baseline["ppl"],
                 "primary_ts": self.baseline["primary_ts"],
                 "secondary_ts": self.baseline.get("secondary_ts")},
            )
        except GateInfraError as exc:
            self.store.update_run(
                finished=True, final_status="stopped",
                current_phase="finished",
                notes=[f"baseline measurement failed: {exc}"],
            )
            return

        while n < max_iter:
            if self._budget_aborted():
                self.store.update_run(
                    finished=True, final_status="aborted",
                    current_phase="finished",
                    notes=["token budget exhausted"],
                )
                return
            n += 1
            self._run_one_iteration(n)
        self._final_report(n)

    def _run_one_iteration(self, n: int) -> None:
        started_at = time.time()
        iter_dir = self.workspace.open_iteration(n)
        logs_dir = self._runner_logs_root / f"{n:03d}"
        prev_iter_dir = logs_dir / "prev-iter"
        self.runner.logs_dir = logs_dir
        self.store.update_run(current_iteration=n)
        self.store.append_timeline("iteration_started", {"iteration": n})
        phases: Dict[str, Any] = {}
        change_kinds: List[str] = []
        hypothesis: Optional[Dict[str, Any]] = None

        # ---------------- A_plan ----------------
        self._set_phase("A_plan")
        result = self._run_agent(
            f"iter{n}-planner", "planner",
            prompts.plan_prompt(
                self.contract, iter_dir, logs_dir, prev_iter_dir,
                self.baseline, self.iteration_summaries,
            ),
            iter_dir, logs_dir, _ROLE_TIMEOUT_S["planner"],
        )
        phases["A_plan"] = {"outcome": "ok" if result.success else "fail"}
        if not result.success:
            self._close_failed(n, started_at, phases,
                               f"A_plan agent failed: "
                               f"{result.error or result.returncode}")
            return
        plan_check = validation.validate_plan_artifacts(iter_dir)
        phases["A_plan"]["plan_gate"] = (
            "ok" if plan_check["passed"] else "fail")
        if not plan_check["passed"]:
            self._close_failed(n, started_at, phases,
                               "A_plan machine gate: "
                               + "; ".join(plan_check["failures"]))
            return
        hypothesis = plan_check.get("hypothesis")

        # ---------------- B_change ----------------
        self._set_phase("B_change", "ok", "continue")
        result = self._run_agent(
            f"iter{n}-implementer", "implementer",
            prompts.change_prompt(
                self.contract, iter_dir, logs_dir, prev_iter_dir,
                self.baseline, self.iteration_summaries,
            ),
            iter_dir, logs_dir, _ROLE_TIMEOUT_S["implementer"],
        )
        phases["B_change"] = {"outcome": "ok" if result.success else "fail"}
        if not result.success:
            self._close_failed(n, started_at, phases,
                               f"B_change agent failed: "
                               f"{result.error or result.returncode}")
            return
        change_check = validation.validate_change_artifacts(iter_dir)
        change_kinds = change_check.get("kinds", [])
        phases["B_change"]["change_gate"] = (
            "ok" if change_check["passed"] else "fail")
        if not change_check["passed"]:
            self._close_failed(n, started_at, phases,
                               "B_change machine gate: "
                               + "; ".join(change_check["failures"]))
            return
        change_dir = iter_dir / "change"

        # ---------------- C_verify (oracle) ----------------
        self._set_phase("C_verify", "ok", "continue")
        report = self._gates_with_debug(n, iter_dir, logs_dir, phases,
                                        change_dir)
        if report is None:
            self._close_failed(n, started_at, phases,
                               "C_verify: gate ladder could not run (infra)")
            return
        build_ok = False
        for s in report.get("stages", []):
            if s.get("id") == "C2_build":
                build_ok = s.get("passed") is True
        phases["C_verify"] = {
            "outcome": "ok",
            "build_ok": build_ok,
            "stage_summary": {
                s.get("id"): {"passed": s.get("passed") is True,
                              "skipped": s.get("skipped") is True,
                              "summary": s.get("summary", "")}
                for s in report.get("stages", [])
            },
        }

        # ---------------- D_review ----------------
        self._set_phase("D_review", "ok", "gates-done")
        result = self._run_agent(
            f"iter{n}-reviewer", "reviewer",
            prompts.review_prompt(
                self.contract, iter_dir, logs_dir, prev_iter_dir,
                self.baseline, self.iteration_summaries,
            ),
            iter_dir, logs_dir, _ROLE_TIMEOUT_S["reviewer"],
        )
        review_md = iter_dir / "review.md"
        parsed = validation.parse_review_verdict(review_md)
        phases["D_review"] = {"outcome": "ok" if result.success else "fail",
                              "verdict": parsed["verdict"]}
        if not result.success or parsed["verdict"] is None:
            self._close_failed(
                n, started_at, phases,
                f"D_review: {parsed.get('reason') or result.error}",
                hypothesis=hypothesis,
                oracle_report=report,
            )
            return
        if parsed["verdict"] != "PASS":
            # Chain rejected: no bench, candidate rejected by review.
            self._close_failed(
                n, started_at, phases,
                "D_review: evidence chain rejected (NEEDS_FIX)",
                hypothesis=hypothesis, oracle_report=report,
                accepted=False,
            )
            return

        # ---------------- E_perf (oracle) ----------------
        if build_ok:
            self._set_phase("E_perf", "ok", "evidence-ok")
            report = self._bench_with_debug(n, iter_dir, logs_dir,
                                            phases, change_dir)
            e_stage = {}
            for s in report.get("stages", []):
                if s.get("id") == "E_perf":
                    e_stage = s
            phases["E_perf"] = {
                "outcome": "ok",
                "accepted": report.get("accepted") is True,
                "summary": e_stage.get("summary", ""),
            }
            if report.get("accepted") is True:
                self._promote_best(n, report, iter_dir, change_kinds)
        else:
            phases["E_perf"] = {"outcome": "ok", "accepted": False,
                                "summary": "skipped: candidate build failed"}

        # ---------------- F_perf_plan ----------------
        self._set_phase("F_perf_plan", "ok", "measured")
        final = (n >= int(self.contract.get("max_iterations", 5) or 5))
        result = self._run_agent(
            f"iter{n}-perfplanner", "perf_planner",
            prompts.perf_plan_prompt(
                self.contract, iter_dir, logs_dir, prev_iter_dir,
                self.baseline, self.iteration_summaries, final=final,
            ),
            iter_dir, logs_dir, _ROLE_TIMEOUT_S["perf_planner"],
        )
        phases["F_perf_plan"] = {"outcome": "ok" if result.success else "fail"}
        analysis_ok = validation.validate_analysis(iter_dir, logs_dir)
        accepted = phases.get("E_perf", {}).get("accepted") is True
        gain = None
        for s in report.get("stages", []):
            if s.get("id") == "E_perf" and "gain_pct" in s:
                gain = s["gain_pct"]
        self._record(
            n, phases, status="success", started_at=started_at,
            hypothesis=hypothesis, accepted=accepted, gain_pct=gain,
        )
        self.workspace.mark_complete(n)
        self._set_phase("A_plan", "ok", "next-iter")
        self.store.append_timeline("iteration_complete",
                                   {"iteration": n, "accepted": accepted,
                                    "gain_pct": gain})

    # ------------------------------------------------------------------ #

    def _gates_with_debug(self, n, iter_dir, logs_dir, phases, change_dir):
        attempt = 0
        while True:
            attempt += 1
            try:
                report = self.runner.prepare(n, change_dir)
                # C_verify = prepare + correctness: correctness runs only
                # when the candidate build succeeded.
                if any(s.get("id") == "C2_build" and s.get("passed") is True
                       for s in report.get("stages", [])):
                    report = self.runner.correctness(n, change_dir)
                return report
            except GateInfraError as exc:
                if attempt > 1:
                    self.store.append_timeline(
                        "gate_infra_failure",
                        {"iteration": n, "attempt": attempt,
                         "error": str(exc)[-400:]},
                    )
                    return None
                self._set_phase("C_debug", "fail", "infra-fail")
                self._run_agent(
                    f"iter{n}-c-debugger.attempt{attempt}", "c_debugger",
                    prompts.debug_prompt(self.contract, iter_dir, logs_dir,
                                         str(exc)),
                    iter_dir, logs_dir, 900,
                )
                self._set_phase("C_verify", "ok", "retry-once")

    def _bench_with_debug(self, n, iter_dir, logs_dir, phases, change_dir):
        try:
            return self.runner.bench(n, change_dir)
        except GateInfraError as exc:
            phases["E_perf"] = {"outcome": "fail",
                                "summary": f"bench infra failure: {exc}"}
            return {"stages": [], "accepted": False}

    def _final_report(self, last_n: int) -> None:
        self._set_phase("G_report", "ok", "cap-reached")
        iter_dir = self.workspace.open_iteration(max(1, last_n))
        logs_dir = self._runner_logs_root / f"{max(1, last_n):03d}"
        result = self._run_agent(
            "final-reporter", "reporter",
            prompts.perf_plan_prompt(
                self.contract, iter_dir, logs_dir, None,
                self.baseline, self.iteration_summaries, final=True,
            ),
            iter_dir, logs_dir, _ROLE_TIMEOUT_S["reporter"],
        )
        best_path = self.cfg.state_dir / "best_candidate.json"
        best = None
        if best_path.exists():
            try:
                best = json.loads(best_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                best = None
        notes = []
        if best:
            notes.append(
                f"best candidate: iter {best['iteration']} "
                f"+{best['gain_pct']}% ({best['baseline_ts']} → "
                f"{best['primary_ts']} t/s) via {best['change_kinds']}"
            )
        else:
            notes.append("no candidate accepted; negative results "
                         "recorded in iteration analyses")
        self.store.update_run(
            finished=True, final_status="success",
            current_phase="finished", notes=notes,
        )
        self.store.append_timeline("optimization_complete",
                                   {"best": best})

    def _close_failed(self, n, started_at, phases, reason, *,
                       hypothesis=None, oracle_report=None, accepted=None):
        rec_kwargs: Dict[str, Any] = {}
        if hypothesis is not None:
            rec_kwargs["hypothesis"] = hypothesis
        if accepted is not None:
            rec_kwargs["accepted"] = accepted
        if oracle_report is not None:
            rec_kwargs["oracle_report_stage_summary"] = {
                s.get("id"): {"passed": s.get("passed") is True,
                              "summary": s.get("summary", "")}
                for s in oracle_report.get("stages", [])
            }
        self._record(n, phases, status="failed", started_at=started_at,
                     failure_reason=reason, **rec_kwargs)
        self.workspace.mark_complete(n)
        self._set_phase("A_plan", "fail", "needs-fix")
        self.store.append_timeline("iteration_failed",
                                   {"iteration": n,
                                    "reason": reason[-400:]})
