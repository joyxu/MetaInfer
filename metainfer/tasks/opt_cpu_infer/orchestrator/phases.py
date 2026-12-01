"""State machine definition for opt-cpu-infer.

One iteration = ONE optimization hypothesis, measured against the
frozen baseline.  The ratchet (best candidate) accumulates across
iterations; the product is the best accepted change set + final report.

    A_plan → B_change → C_verify → D_review → E_perf → F_perf_plan → (next iter)

Transitions of note:

* ``C_verify --infra-fail--> C_debug``: one bounded diagnosis when the
  ladder itself could not run; candidate failures are findings, not
  retries.
* ``D_review --needs_fix--> A_plan (next iteration)``: the evidence chain
  was rejected (bad hypothesis artifacts, unsound change, dishonest
  analysis).
* ``E_perf`` runs even for candidates that failed correctness in C3 —
  a correctness-regressing speedup is exactly the finding the loop
  must record, not hide.  Acceptance requires BOTH.
"""

from __future__ import annotations

from typing import Any, List, Optional

PHASE_IDLE = "idle"
PHASE_A_PLAN = "A_plan"
PHASE_B_CHANGE = "B_change"
PHASE_C_VERIFY = "C_verify"
PHASE_C_DEBUG = "C_debug"
PHASE_D_REVIEW = "D_review"
PHASE_E_PERF = "E_perf"
PHASE_F_PERF_PLAN = "F_perf_plan"
PHASE_G_REPORT = "G_report"
PHASE_FINISHED = "finished"

NODES = [
    PHASE_A_PLAN, PHASE_B_CHANGE, PHASE_C_VERIFY, PHASE_C_DEBUG,
    PHASE_D_REVIEW, PHASE_E_PERF, PHASE_F_PERF_PLAN, PHASE_G_REPORT,
    PHASE_FINISHED,
]

EDGES = [
    {"from": PHASE_A_PLAN, "to": PHASE_B_CHANGE, "label": "continue",
     "outcome": "ok"},
    {"from": PHASE_B_CHANGE, "to": PHASE_C_VERIFY, "label": "continue",
     "outcome": "ok"},
    {"from": PHASE_B_CHANGE, "to": PHASE_A_PLAN, "label": "replan",
     "outcome": "fail"},
    {"from": PHASE_C_VERIFY, "to": PHASE_D_REVIEW, "label": "gates-done",
     "outcome": "ok"},
    {"from": PHASE_C_VERIFY, "to": PHASE_C_DEBUG, "label": "infra-fail",
     "outcome": "fail"},
    {"from": PHASE_C_DEBUG, "to": PHASE_C_VERIFY, "label": "retry-once",
     "outcome": "ok"},
    {"from": PHASE_D_REVIEW, "to": PHASE_E_PERF, "label": "evidence-ok",
     "outcome": "ok"},
    {"from": PHASE_D_REVIEW, "to": PHASE_A_PLAN, "label": "needs-fix",
     "outcome": "fail"},
    {"from": PHASE_E_PERF, "to": PHASE_F_PERF_PLAN, "label": "measured",
     "outcome": "ok"},
    {"from": PHASE_F_PERF_PLAN, "to": PHASE_A_PLAN, "label": "next-iter",
     "outcome": "ok"},
    {"from": PHASE_F_PERF_PLAN, "to": PHASE_G_REPORT, "label": "cap-reached",
     "outcome": "ok"},
    {"from": PHASE_G_REPORT, "to": PHASE_FINISHED, "label": "finish",
     "outcome": "ok"},
]

OUTCOME_LEGEND = {
    "ok": "phase completed normally",
    "fail": "phase failed; transition per the optimization loop rules",
}


def graph_payload(
    current: str,
    last_outcome: Optional[str] = None,
    last_label: Optional[str] = None,
) -> dict[str, Any]:
    """Return a dict ready for the WebUI state-graph panel."""
    active_edge = None
    if last_outcome and last_label:
        for e in EDGES:
            if e["outcome"] == last_outcome and e["label"] == last_label:
                active_edge = e["label"]
                break
    return {
        "current": current,
        "nodes": NODES,
        "edges": EDGES,
        "active_edge": active_edge,
        "last_outcome": last_outcome,
        "terminal_nodes": [PHASE_FINISHED],
        "outcome_legend": OUTCOME_LEGEND,
    }


def terminal_phases() -> List[str]:
    return [PHASE_FINISHED]
