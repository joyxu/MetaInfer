"""State machine definition for verify-patch-series.

One iteration = one verification round.  The patch series is NEVER
modified: when the D review gate says the evidence chain is incomplete,
the next iteration strengthens the plan / reproducer / diagnosis and
re-runs the oracle.  A gate failure is a legitimate *finding* — the
verification task succeeds as long as the evidence chain is sound, and
the verdict records whether the patch is verified or rejected.

Phase order::

    A_plan → B_repro → C_verify → D_review → E_attr → F_report → done

Transitions of note:

* ``C_verify --fail--> C_debug``: exactly one bounded diagnosis attempt
  when the gate ladder itself could not run (base tree broken, missing
  tool).  Patch-attributed gate failures do NOT loop here — they carry
  on to D_review so the failure becomes evidence, not a retry spiral.
* ``D_review --needs_fix--> A_plan (next iteration)``: the evidence
  chain was rejected; the next round must fix the plan/repro/diagnosis.
* ``D_review --pass--> E_attr`` regardless of whether the patch passed
  the gates: attribution explains the original problem either way.
"""

from __future__ import annotations

from typing import Any, List, Optional

PHASE_IDLE = "idle"
PHASE_A_PLAN = "A_plan"
PHASE_B_REPRO = "B_repro"
PHASE_C_VERIFY = "C_verify"
PHASE_C_DEBUG = "C_debug"
PHASE_D_REVIEW = "D_review"
PHASE_E_ATTR = "E_attr"
PHASE_F_REPORT = "F_report"
PHASE_FINISHED = "finished"

NODES = [
    PHASE_A_PLAN,
    PHASE_B_REPRO,
    PHASE_C_VERIFY,
    PHASE_C_DEBUG,
    PHASE_D_REVIEW,
    PHASE_E_ATTR,
    PHASE_F_REPORT,
    PHASE_FINISHED,
]

EDGES = [
    {"from": PHASE_A_PLAN, "to": PHASE_B_REPRO, "label": "continue",
     "outcome": "ok"},
    {"from": PHASE_B_REPRO, "to": PHASE_C_VERIFY, "label": "continue",
     "outcome": "ok"},
    {"from": PHASE_B_REPRO, "to": PHASE_A_PLAN, "label": "replan",
     "outcome": "fail"},
    {"from": PHASE_C_VERIFY, "to": PHASE_D_REVIEW, "label": "gates-done",
     "outcome": "ok"},
    {"from": PHASE_C_VERIFY, "to": PHASE_C_DEBUG, "label": "infra-fail",
     "outcome": "fail"},
    {"from": PHASE_C_DEBUG, "to": PHASE_C_VERIFY, "label": "retry-once",
     "outcome": "ok"},
    {"from": PHASE_D_REVIEW, "to": PHASE_E_ATTR, "label": "evidence-ok",
     "outcome": "ok"},
    {"from": PHASE_D_REVIEW, "to": PHASE_A_PLAN, "label": "needs-fix",
     "outcome": "fail"},
    {"from": PHASE_E_ATTR, "to": PHASE_F_REPORT, "label": "continue",
     "outcome": "ok"},
    {"from": PHASE_F_REPORT, "to": PHASE_FINISHED, "label": "finish",
     "outcome": "ok"},
]

OUTCOME_LEGEND = {
    "ok": "phase completed normally",
    "fail": "phase failed; transition per the verification loop rules",
}

# Edge used when a D_review NEEDS_FIX closes an iteration: the next
# iteration restarts at A_plan with the failure + review feedback carried.
INTER_ITERATION_EDGE = {"from": PHASE_D_REVIEW, "to": PHASE_A_PLAN,
                        "label": "needs-fix", "outcome": "fail"}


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
