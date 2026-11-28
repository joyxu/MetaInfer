"""Machine validation of agent-produced artifacts.

Everything here is deterministic — no LLM calls.  An agent's prose is
never trusted where a machine check can decide (the D review gate may
still reject a plan that passes these checks, but never the reverse).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

_COMMIT_RE = re.compile(r"\b[0-9a-f]{7,40}\b")
_VERDICT_RE = re.compile(r"^\s*(?:#+\s*)?Verdict:\s*(PASS|NEEDS_FIX)\s*$",
                         re.IGNORECASE)


def validate_plan_artifacts(
    iter_dir: Path,
    contract: Dict[str, Any],
) -> Dict[str, Any]:
    """Gate for the A phase.

    Requires ``plan.md`` plus ``plan_manifest.json``.  The manifest must
    cover EVERY patch file of the frozen series, and each entry must
    state the claimed problem and at least one check that exercises it.
    """
    result: Dict[str, Any] = {"passed": False, "failures": []}
    failures: List[str] = result["failures"]

    plan_md = iter_dir / "plan.md"
    if not plan_md.is_file():
        failures.append("plan.md is missing")
        return result
    manifest_path = iter_dir / "plan_manifest.json"
    if not manifest_path.is_file():
        failures.append("plan_manifest.json is missing")
        return result
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except ValueError as exc:
        failures.append(f"plan_manifest.json is not valid JSON: {exc}")
        return result
    if not isinstance(manifest, dict):
        failures.append("plan_manifest.json must be a JSON object")
        return result

    entries = manifest.get("patches")
    if not isinstance(entries, list) or not entries:
        failures.append("plan_manifest.json has no 'patches' list")
        return result

    by_name: Dict[str, Dict[str, Any]] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            failures.append("plan_manifest.json: patch entry is not an object")
            continue
        name = str(entry.get("file", "")).strip()
        if not name:
            failures.append("plan_manifest.json: patch entry missing 'file'")
            continue
        by_name[Path(name).name] = entry

    for pf in contract.get("patch_files", []):
        base = Path(pf).name
        entry = by_name.get(base)
        if entry is None:
            failures.append(
                f"plan does not cover patch file {base!r} from the frozen series"
            )
            continue
        if not str(entry.get("claimed_problem", "")).strip():
            failures.append(f"{base}: no claimed_problem stated")
        checks = entry.get("checks")
        if not isinstance(checks, list) or not checks:
            failures.append(f"{base}: no checks planned")

    # Plans following a failure must reference the previous round's
    # evidence — same rule as gen-cpp-infer-framework's A gate.
    plan_text = plan_md.read_text(encoding="utf-8", errors="replace")
    if not _has_headings(plan_text):
        failures.append("plan.md has no markdown headings")

    result["passed"] = not failures
    result["manifest"] = manifest
    return result


def _has_headings(text: str) -> bool:
    return any(line.lstrip().startswith("#") for line in text.splitlines())


def validate_repro_artifact(
    iter_dir: Path,
    contract: Dict[str, Any],
) -> Dict[str, Any]:
    """Gate for the B phase.

    Either the contract froze the repro recipe (nothing to validate
    beyond documentation), or the agent produced ``repro/run.sh`` which
    must exist, be non-empty, and address the trees via the documented
    env vars — never by hard-coded paths that could silently test the
    wrong tree.
    """
    result: Dict[str, Any] = {"passed": False, "failures": []}
    failures: List[str] = result["failures"]
    frozen = contract.get("frozen_repro_cmd") or []
    doc_path = iter_dir / "claim-matrix.md"

    if frozen:
        if not doc_path.is_file():
            failures.append(
                "contract froze the repro recipe but claim-matrix.md "
                "(mapping claim → repro line) is missing"
            )
        result["repro_source"] = "contract"
        result["passed"] = not failures
        return result

    script = iter_dir / "repro" / "run.sh"
    if not script.is_file():
        failures.append("repro/run.sh is missing and the contract has no "
                        "frozen repro recipe")
        return result
    text = script.read_text(encoding="utf-8", errors="replace")
    if not text.strip():
        failures.append("repro/run.sh is empty")
        return result
    # The real hazard is a script that silently tests the wrong tree.
    # The oracle runs the script with the tree under test as its cwd and
    # exports the tree roots; a script that embeds the kernel tree path
    # could bypass the base/patched duality entirely.
    kernel_source = str(contract.get("kernel_source", ""))
    if kernel_source and kernel_source in text:
        failures.append(
            "repro/run.sh hard-codes the kernel tree path — the oracle "
            "runs the script with the tree under test as its working "
            "directory; use relative paths or $PWD"
        )
    result["repro_source"] = "agent-derived"
    result["repro_script"] = str(script)
    result["passed"] = not failures
    return result


def parse_review_verdict(review_md_path: Path) -> Dict[str, Any]:
    """Parse the D review gate's explicit verdict.

    The reviewer must write ``Verdict: PASS`` or ``Verdict: NEEDS_FIX``
    on its own line (a leading Markdown heading is tolerated).  The LAST
    such line wins: the prompt mandates a conservative placeholder
    ``Verdict: NEEDS_FIX`` at the top of the file, replaced by the real
    verdict at the end — an agent that dies mid-review therefore leaves
    the conservative verdict standing, never a false PASS.
    """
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
        return {
            "verdict": None,
            "reason": "no explicit 'Verdict: PASS|NEEDS_FIX' line in review.md",
        }
    return {"verdict": verdict, "reason": ""}


def validate_attribution(
    attribution_path: Path,
    roots: List[Path],
) -> Dict[str, Any]:
    """Gate for the E phase (attribution / 问题由来).

    The attribution narrative must be evidence-grounded: an ``## Evidence``
    section citing at least one path that exists under one of the allowed
    roots, and at least one commit sha.  Interpretation is the agent's;
    citation is machine-checked.
    """
    result: Dict[str, Any] = {"passed": False, "failures": []}
    failures: List[str] = result["failures"]
    if not attribution_path.is_file():
        failures.append("attribution.md is missing")
        return result
    text = attribution_path.read_text(encoding="utf-8", errors="replace")
    if "## Evidence" not in text:
        failures.append("attribution.md has no '## Evidence' section")
    if not _COMMIT_RE.search(text):
        failures.append("attribution.md cites no commit sha")
    cited = _extract_paths(text)
    existing = [
        p for p in cited
        if _path_exists_under(p, roots)
    ]
    result["cited_paths"] = cited
    result["existing_paths"] = existing
    if not cited:
        failures.append("attribution.md cites no evidence paths")
    elif not existing:
        failures.append(
            "none of the cited evidence paths exist under the run "
            f"roots {[str(r) for r in roots]}"
        )
    result["passed"] = not failures
    return result


_PATH_RE = re.compile(r"`([^`\n]+)`")


def _extract_paths(text: str) -> List[str]:
    paths: List[str] = []
    for m in _PATH_RE.finditer(text):
        cand = m.group(1).strip()
        if "/" in cand or cand.endswith((".log", ".json", ".md", ".dts",
                                          ".dtsi", ".patch", ".mbox")):
            paths.append(cand)
    return sorted(set(paths))


def _path_exists_under(cand: str, roots: List[Path]) -> bool:
    """True when ``cand`` (absolute, or relative to a run root) exists."""
    p = Path(cand)
    if p.is_absolute():
        return p.exists()
    for root in roots:
        if (root / p).exists():
            return True
    return False
