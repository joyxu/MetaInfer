"""Failure routing for verify-patch-series gate failures.

Classifies a gate failure's text against ``../failure_routes.yaml`` and
joins the matching playbook entry from ``../failure_playbook.yaml``.
The two YAMLs' route-id sets must match exactly — the loader refuses to
run otherwise, so a half-added route (routes without discipline, or
discipline without route) can never silently ship.

Categories map to the loop's routing decision:

* ``artifact``  — the patch failed a gate; a FINDING, flows to D_review
                 as evidence.  Never retried by looping C.
* ``infra``     — the environment broke the ladder; bounded C_debug
                 retry is allowed.
* ``contract``  — the frozen contract is implicated; human gate.
* ``generator``— the verification loop itself produced unusable
                 evidence; fix the loop, next iteration.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

_YAML_DIR = Path(__file__).resolve().parent.parent

DEFAULT_ROUTE = {
    "id": "unclassified",
    "category": "unclassified",
    "priority": 0,
    "likely_files": [],
    "targeted_checks": [],
    "debugger_timeout_s": 900,
    "matched_term": "",
}

_ROUTER: Optional["_FailureRouter"] = None


class _FailureRouter:
    def __init__(self) -> None:
        routes_doc = yaml.safe_load(
            (_YAML_DIR / "failure_routes.yaml").read_text(encoding="utf-8")
        )
        playbook_doc = yaml.safe_load(
            (_YAML_DIR / "failure_playbook.yaml").read_text(encoding="utf-8")
        )
        defaults = routes_doc.get("defaults", {}) or {}
        self.defaults = defaults
        routes: Dict[str, Dict[str, Any]] = {}
        for entry in routes_doc.get("routes", []) or []:
            merged = {**defaults, **entry}
            routes[entry["id"]] = merged
        playbook: Dict[str, Dict[str, Any]] = {}
        for rid, entry in (playbook_doc.get("routes", {}) or {}).items():
            playbook[rid] = {
                **playbook_doc.get("defaults", {}),
                **entry,
            }
        if set(routes) != set(playbook):
            raise RuntimeError(
                f"failure_routes.yaml and failure_playbook.yaml disagree: "
                f"routes={sorted(routes)} playbook={sorted(playbook)}"
            )
        self.routes = routes
        self.playbook = playbook

    def classify(self, text: str) -> Dict[str, Any]:
        lowered = text.casefold()
        best: Dict[str, Any] = {**DEFAULT_ROUTE, "matched_term": ""}
        for rid, route in self.routes.items():
            for term in route.get("match_any", []) or []:
                if term.casefold() in lowered:
                    if (route.get("priority", 0) > best.get("priority", 0)
                            or best["id"] == "unclassified"):
                        best = {**route, "matched_term": term}
                    break  # first matching term of this route is enough
        signature = _signature(best["id"], best.get("matched_term", ""), text)
        out: Dict[str, Any] = {
            "route_id": best["id"],
            "category": best.get("category", "unclassified"),
            "matched_term": best.get("matched_term", ""),
            "likely_files": best.get("likely_files", []),
            "targeted_checks": best.get("targeted_checks", []),
            "debugger_timeout_s": best.get("debugger_timeout_s", 900),
            "signature": signature,
        }
        out["playbook"] = self.playbook.get(best["id"], self.playbook.get("defaults", {}))
        return out


def _router() -> _FailureRouter:
    global _ROUTER
    if _ROUTER is None:
        _ROUTER = _FailureRouter()
    return _ROUTER


def classify_failure(text: str) -> Dict[str, Any]:
    """Route one gate-failure text. Always returns a full classification."""
    return _router().classify(text)


def reset_router() -> None:
    """Test hook: force re-loading of the YAML pair."""
    global _ROUTER
    _ROUTER = None


def _normalize_failure(text: str) -> str:
    """Normalize volatile detail so the same failure yields the same
    signature across attempts and iterations (paths → <path>, hex →
    <hex>, numbers → <n>)."""
    out = text
    out = re.sub(r"[\w./~:+-]+/[\w./~:+-]+", "<path>", out)
    out = re.sub(r"\b[0-9a-fA-F]{7,40}\b", "<hex>", out)
    out = re.sub(r"\d+", "<n>", out)
    return " ".join(out.split())


def _signature(route_id: str, matched_term: str, text: str) -> str:
    blob = f"{route_id}:{matched_term}:{_normalize_failure(text)}"
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]
