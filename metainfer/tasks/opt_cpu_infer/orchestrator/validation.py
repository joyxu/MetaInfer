"""Machine validation of agent-produced artifacts for opt-cpu-infer."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

_COMMIT_RE = re.compile(r"\b[0-9a-f]{7,40}\b")
_VERDICT_RE = re.compile(r"^\s*(?:#+\s*)?Verdict:\s*(PASS|NEEDS_FIX)\s*$",
                         re.IGNORECASE)
_PATH_IN_PATCH_RE = re.compile(r"^(?:---|\+\+\+) (?:a|b)/(\S+)")


def validate_plan_artifacts(iter_dir: Path) -> Dict[str, Any]:
    """Gate for A: plan.md + hypothesis.json with ONE mechanism-classified
    change hypothesis and a numeric expected gain."""
    result: Dict[str, Any] = {"passed": False, "failures": []}
    failures: List[str] = result["failures"]
    if not (iter_dir / "plan.md").is_file():
        failures.append("plan.md is missing")
        return result
    hypo_path = iter_dir / "hypothesis.json"
    if not hypo_path.is_file():
        failures.append("hypothesis.json is missing")
        return result
    try:
        h = json.loads(hypo_path.read_text(encoding="utf-8"))
    except ValueError as exc:
        failures.append(f"hypothesis.json is not valid JSON: {exc}")
        return result
    if not isinstance(h, dict):
        failures.append("hypothesis.json must be a JSON object")
        return result
    for field in ("mechanism", "expected_gain_pct", "risk"):
        if not str(h.get(field, "")).strip():
            failures.append(f"hypothesis.json missing '{field}'")
    mech = str(h.get("mechanism") or "")
    valid_mechanisms = ("memory", "compute", "parallel", "io",
                        "scheduling", "build")
    if mech and mech.split(":")[0].strip().lower() not in valid_mechanisms:
        failures.append(
            f"mechanism must start with one of {valid_mechanisms} "
            f"(KPBot bottleneck classes), got {mech!r}")
    try:
        g = float(h.get("expected_gain_pct"))
        if not (-100.0 < g < 10000.0):
            raise ValueError
    except (TypeError, ValueError):
        failures.append("expected_gain_pct must be a number (percent)")
    result["passed"] = not failures
    result["hypothesis"] = h
    return result


def validate_change_artifacts(iter_dir: Path) -> Dict[str, Any]:
    """Gate for B: the change set must be deterministic artifacts.

    Accepted change kinds (any combination, at least one):
      * ``change/cmake-flags.txt`` — ONE line of cmake args
      * ``change/env.sh``          — sourced before correctness+bench
      * ``change/change.patch``    — unified diff applied to the source

    The patch must only touch paths INSIDE the source tree (no .., no
    absolute paths, no scripts outside) — agents must not reach around
    the oracle to fake a benchmark.
    """
    result: Dict[str, Any] = {"passed": False, "failures": []}
    failures: List[str] = result["failures"]
    change_dir = iter_dir / "change"
    if not change_dir.is_dir():
        failures.append("change/ directory is missing")
        return result
    kinds: List[str] = []
    flags_file = change_dir / "cmake-flags.txt"
    if flags_file.is_file():
        flags = flags_file.read_text(encoding="utf-8",
                                      errors="replace").strip()
        if not flags:
            failures.append("change/cmake-flags.txt is empty")
        elif len([ln for ln in flags.splitlines() if ln.strip()]) > 1:
            failures.append("cmake-flags.txt must be exactly ONE line")
        else:
            kinds.append("cmake-flags")
            low = flags.lower()
            if ("benchmark" in low or "-p force" in low
                    or "clob" in low):
                failures.append("cmake flags look like they tamper with "
                                "measurement, not the build")
    env_file = change_dir / "env.sh"
    if env_file.is_file():
        kinds.append("env")
    patch_file = change_dir / "change.patch"
    if patch_file.is_file():
        kinds.append("patch")
        text = patch_file.read_text(encoding="utf-8", errors="replace")
        if not text.strip():
            failures.append("change.patch is empty")
        for m in _PATH_IN_PATCH_RE.finditer(text):
            p = m.group(1)
            if p.startswith("/") or ".." in p:
                failures.append(
                    f"patch touches path outside the source tree: {p}")
                break
    if not kinds:
        failures.append("no change artifact: need at least one of "
                        "cmake-flags.txt / env.sh / change.patch")
    result["kinds"] = kinds
    result["passed"] = not failures
    return result


def parse_review_verdict(review_md_path: Path) -> Dict[str, Any]:
    """Same conservative-placeholder discipline as verify-patch-series:
    the LAST explicit verdict line wins; a mid-review crash leaves the
    NEEDS_FIX placeholder standing."""
    if not review_md_path.is_file():
        return {"verdict": None,
                "reason": "review.md is missing; expected explicit Verdict"}
    text = review_md_path.read_text(encoding="utf-8", errors="replace")
    verdict: Optional[str] = None
    for line in text.splitlines():
        m = _VERDICT_RE.match(line)
        if m:
            verdict = m.group(1).upper()
    if verdict is None:
        return {"verdict": None,
                "reason": "no explicit 'Verdict: PASS|NEEDS_FIX' line"}
    return {"verdict": verdict, "reason": ""}


def validate_analysis(iter_dir: Path, logs_dir: Path) -> Dict[str, Any]:
    """Gate for F: perf-analysis.md must be evidence-grounded."""
    result: Dict[str, Any] = {"passed": False, "failures": []}
    failures: List[str] = result["failures"]
    path = iter_dir / "perf-analysis.md"
    if not path.is_file():
        failures.append("perf-analysis.md is missing")
        return result
    text = path.read_text(encoding="utf-8", errors="replace")
    if "## Evidence" not in text:
        failures.append("perf-analysis.md has no '## Evidence' section")
    cited = re.findall(r"`([^`\n]+)`", text)
    existing = [c for c in cited
                if (logs_dir / c.split("::")[0]).exists()
                or (iter_dir / c).exists()]
    result["cited"] = cited
    result["existing"] = existing
    if cited and not existing:
        failures.append("no cited evidence path exists")
    result["passed"] = not failures
    return result
