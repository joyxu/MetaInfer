"""Role prompt templates for verify-patch-series.

Every prompt contains, in order:

1. The frozen contract (machine-rendered; never negotiable).
2. The iteration paths (iter dir, logs dir, prev-iter evidence).
3. The knowledge route (deterministic; from notebooks/routing.yaml).
4. Carried context: previous round's failures, D review feedback.
5. The role mission + output contract.

Discipline rules inherited from the gen-cpp-infer-framework playbook:

* The reviewer MUST start review.md with a conservative placeholder
  ``Verdict: NEEDS_FIX`` and end with the real verdict; the parser takes
  the LAST verdict line, so a mid-review crash can never leave a false
  PASS behind.
* The repro engineer never edits the patch series, the kernel source
  tree, or the oracle worktrees — verification artifacts only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

_NOTEBOOKS_DIR = Path(__file__).resolve().parent.parent / "notebooks"

# Kept deliberately short — the task's own notebooks are starter-sized.
# Reading discipline mirrors NOTEBOOKS_HINT: required docs are mandatory,
# optional docs capped at the route's limit.

REVIEWER_PLACEHOLDER_RULE = """
Output discipline (MANDATORY):
- Start review.md with the line: `Verdict: NEEDS_FIX` (conservative
  placeholder — if you die mid-review this MUST remain the verdict).
- End review.md with the REAL verdict line: `Verdict: PASS` or
  `Verdict: NEEDS_FIX` on its own line. The machine gate reads the LAST
  such line.
- PASS means: the verification evidence chain is complete and sound —
  NOT that the patch is good. A patch that fails gates with sound,
  complete evidence gets PASS for the chain and the verdict records the
  patch as rejected.
"""

NO_SERIES_EDIT_RULE = """
Hard boundary (MANDATORY):
- You verify a patch series; you NEVER modify it, the kernel source
  tree, or any `wt/` worktree under the state dir. Those are oracle
  property and re-created from the frozen base on every gate run.
- All your writes stay inside the iteration directory given below.
"""


def _load_routing() -> Dict[str, Any]:
    path = _NOTEBOOKS_DIR / "routing.yaml"
    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def knowledge_route(role: str) -> Dict[str, List[str]]:
    """Deterministic per-role reading list from notebooks/routing.yaml."""
    doc = _load_routing()
    routes = doc.get("role_routes", {}) or {}
    entry = routes.get(role) or {}
    return {
        "required": list(entry.get("required", []) or []),
        "optional": list(entry.get("optional", []) or [])[: entry.get("optional_limit", 2) or 2],
    }


def render_frozen_contract(contract: Dict[str, Any]) -> str:
    remote = contract.get("remote_mode") == "ssh"
    patch_paths = contract.get("agent_patch_files") or contract.get("patch_files", [])
    lines = [
        "# Task requirements (frozen)",
        "",
        "These values were frozen when the task was created. Changing any",
        "of them is a human decision, never yours.",
        "",
        f"- execution mode:      {'SSH remote (gates run on ' + str(contract.get('remote_host')) + ')' if remote else 'local'}",
        f"- patch series (gate): {contract.get('patch_series_path')}",
        f"- patch files (yours): {', '.join(Path(p).name for p in patch_paths)}",
        f"- kernel tree:         {contract.get('kernel_source')} (read-only{'; REMOTE — not readable from here' if remote else ''})",
        f"- frozen base commit:  {contract.get('base_commit')}",
        f"- arch:                {contract.get('arch')}",
        f"- cross prefix:        {contract.get('cross_compile') or '(native)'}",
        f"- build targets:       {' '.join(contract.get('build_targets', []))}",
        f"- schema gate:         {'dtbs_check' if contract.get('schema_check_enabled') else 'disabled'}",
        f"- post-check commands: {len(contract.get('extra_post_cmds') or [])} frozen",
        f"- repro recipe:       {'frozen in contract' if contract.get('frozen_repro_cmd') else 'derive one (B phase)'}",
        "",
    ]
    if remote:
        series_hint = [
            "# Where to read the patches",
            "",
            "The series lives on the remote gate host. Your local readable",
            "copies are under the iteration's state dir series-cache:",
        ]
        for p in patch_paths:
            series_hint.append(f"- {p}")
        series_hint.append("")
        return "\n".join(lines) + "\n".join(series_hint)
    return "\n".join(lines)


def render_iteration_paths(
    iter_dir: Path,
    logs_dir: Path,
    prev_iter_dir: Optional[Path],
) -> str:
    lines = [
        "# Working paths",
        "",
        f"- iteration dir (your writes go here): {iter_dir}",
        f"- logs dir (oracle evidence lands here): {logs_dir}",
    ]
    if prev_iter_dir and prev_iter_dir.is_dir():
        lines.append(
            f"- previous round's evidence snapshot: {prev_iter_dir} "
            "(READ it before planning)"
        )
    lines.append("")
    return "\n".join(lines)


def render_knowledge_section(role: str) -> str:
    route = knowledge_route(role)
    docs = _load_routing().get("documents", {}) or {}
    lines = ["# Deterministic knowledge route (MANDATORY)", ""]
    req = route["required"]
    opt = route["optional"]
    if req:
        lines.append("Required reading (read fully before acting):")
        for doc_id in req:
            info = docs.get(doc_id, {})
            lines.append(f"- {_NOTEBOOKS_DIR / str(info.get('path', doc_id))}"
                         f"  — {info.get('summary', '')}")
    if opt:
        lines.append(f"Optional reading (choose at most {len(opt)}):")
        for doc_id in opt:
            info = docs.get(doc_id, {})
            lines.append(f"- {_NOTEBOOKS_DIR / str(info.get('path', doc_id))}"
                         f"  — {info.get('summary', '')}")
    if not req and not opt:
        lines.append("(no notebook route for this role — rely on the "
                     "contract and evidence files)")
    lines.append("")
    return "\n".join(lines)


def render_carried_context(
    failures: List[str],
    review_feedback: str,
) -> str:
    lines: List[str] = []
    if failures:
        lines += [
            "# Carried context from previous rounds (READ BEFORE ACTING)",
            "",
            "A previous verification round failed. The failures, in order:",
        ]
        for f in failures[-5:]:
            lines.append(f"- {f}")
        lines.append("")
    if review_feedback:
        clipped = review_feedback[-8000:]
        lines += [
            "# Previous round's review (ACT ON IT)",
            "",
            "```",
            clipped,
            "```",
            "",
        ]
    return "\n".join(lines)


def plan_prompt(
    contract: Dict[str, Any],
    iter_dir: Path,
    logs_dir: Path,
    prev_iter_dir: Optional[Path],
    failures: List[str],
    review_feedback: str,
) -> str:
    return "\n".join([
        "You are the verification planner for a Linux kernel patch series "
        f"on {contract.get('arch', 'arm64')}.",
        "",
        render_frozen_contract(contract),
        render_iteration_paths(iter_dir, logs_dir, prev_iter_dir),
        render_knowledge_section("planner"),
        render_carried_context(failures, review_feedback),
        NO_SERIES_EDIT_RULE,
        "# Mission (A_plan)",
        "",
        "Read every patch file of the series (patch -v / cat is fine) and "
        "produce in the iteration dir:",
        "",
        "1. `plan.md` — for each patch: its subject, the problem it CLAIMS "
        "to solve, affected files, and how each of the six verification "
        "axes applies to it (apply / build / function / regression / claim "
        "+ attribution). Use markdown headings.",
        "2. `plan_manifest.json` — machine-checked manifest:",
        '   {"patches": [{"file": "<basename>", "subject": "...",',
        '     "claimed_problem": "...", "affected_files": [...],',
        '     "checks": [...]}], "risks": [...]}',
        "   EVERY patch file of the frozen series must appear, each with a "
        "non-empty claimed_problem and at least one check.",
        "",
        "The claimed_problem text matters: the claim gate replays the "
        "problem on base and the patched tree, and the review gate checks "
        "the reproducer against exactly this claim.",
    ])


def repro_prompt(
    contract: Dict[str, Any],
    iter_dir: Path,
    logs_dir: Path,
    prev_iter_dir: Optional[Path],
    failures: List[str],
    review_feedback: str,
) -> str:
    frozen = bool(contract.get("frozen_repro_cmd"))
    mission: List[str]
    if frozen:
        mission = [
            "# Mission (B_repro)",
            "",
            "The contract froze the reproduction recipe. Produce "
            "`claim-matrix.md`: for each patch, map its claimed problem to "
            "the exact frozen repro line that exercises it, and state the "
            "expected outcome on base (FAIL) and patched (PASS).",
        ]
    else:
        mission = [
            "# Mission (B_repro)",
            "",
            "Derive a reproducer for the problem the series claims to fix:",
            "",
            "1. Read plan.md and the patch files.",
            "2. Write `repro/run.sh` — a bash script that exits non-zero "
            "when the claimed problem is present, zero when it is fixed.",
            "   The oracle runs it TWICE with the tree under test as its "
            "working directory (first the frozen base — where the problem "
            "must manifest — then the patched tree). Use relative paths "
            "or `$PWD`; `$BASE_TREE`/`$PATCHED_TREE` are exported for "
            "cross-references only. NEVER hard-code tree paths.",
            "   Prefer cheap mechanical checks (grep a config, dtc-level "
            "probe, file existence, dtbs_check on one file) over building "
            "or booting anything.",
            "3. Document in `claim-matrix.md` why the script tests exactly "
            "the claim, and its expected rc on each tree.",
        ]
    return "\n".join([
        "You are the reproducer engineer for the verification round.",
        "",
        render_frozen_contract(contract),
        render_iteration_paths(iter_dir, logs_dir, prev_iter_dir),
        render_knowledge_section("repro_engineer"),
        render_carried_context(failures, review_feedback),
        NO_SERIES_EDIT_RULE,
        *mission,
    ])


def debug_prompt(
    contract: Dict[str, Any],
    iter_dir: Path,
    logs_dir: Path,
    route: Dict[str, Any],
    failure_text: str,
) -> str:
    playbook = route.get("playbook", {}) or {}
    return "\n".join([
        "You are the gate-failure diagnostician. A verification gate could "
        "not run or failed; your job is DIAGNOSIS ONLY — attribute the "
        "failure precisely, propose nothing irreversible.",
        "",
        render_frozen_contract(contract),
        f"- iteration dir: {iter_dir}",
        f"- logs dir: {logs_dir}",
        "",
        "# Failure being diagnosed",
        "",
        "```",
        failure_text[-4000:],
        "```",
        "",
        f"- route: {route.get('route_id')} (category: {route.get('category')})",
        f"- likely files: {', '.join(route.get('likely_files', []) or []) or '—'}",
        f"- targeted checks: {' / '.join(route.get('targeted_checks', []) or []) or '—'}",
        "",
        "# Playbook discipline (MANDATORY)",
        "",
        *[
            f"- {ln}"
            for ln in (playbook.get("root_cause_checks", [])
                       or ["Identify the first concrete error, not a later warning."])
        ],
        *[
            f"- evidence: {ln}"
            for ln in playbook.get("evidence_required", []) or []
        ],
        "",
        "Write `failure-diagnosis.md` in the iteration dir with a "
        "`## Evidence` section citing exact log paths. State clearly "
        "whether the fault is: the patch (artifact), the environment "
        "(infra), or the verification loop itself (generator).",
        "",
        NO_SERIES_EDIT_RULE,
    ])


def review_prompt(
    contract: Dict[str, Any],
    iter_dir: Path,
    logs_dir: Path,
    prev_iter_dir: Optional[Path],
) -> str:
    return "\n".join([
        "You are the independent review gate for this verification round. "
        "You did not write the plan, the reproducer, or the gates' "
        "evidence — judge the EVIDENCE CHAIN, not the patch's merits.",
        "",
        render_frozen_contract(contract),
        render_iteration_paths(iter_dir, logs_dir, prev_iter_dir),
        render_knowledge_section("reviewer"),
        REVIEWER_PLACEHOLDER_RULE,
        "",
        "# Review checklist",
        "",
        "1. Read plan.md + plan_manifest.json: does every patch have a "
        "claim and checks? Does the plan cover all six axes?",
        "2. Read the reproducer (repro/run.sh or the frozen recipe in "
        "claim-matrix.md): does it test the CLAIMED problem, or something "
        "adjacent and easier?",
        "3. Read the oracle evidence in the logs dir (oracle-report.json, "
        "gate-*.log, repro-*.log): is every stage outcome backed by its "
        "log file? Any contradiction between report and raw logs?",
        "4. Regression: are 'expected changes' justified by the series' "
        "file set? Any unexpected change waved away without evidence?",
        "5. If a gate failed: is the failure evidence complete enough for "
        "a human to act on?",
        "",
        "Write `review.md` in the iteration dir. Findings must cite "
        "evidence paths. THEN state the final verdict line.",
    ])


def attribution_prompt(
    contract: Dict[str, Any],
    iter_dir: Path,
    logs_dir: Path,
    prev_iter_dir: Optional[Path],
) -> str:
    mission: List[str] = []
    if contract.get("remote_mode") == "ssh":
        mission += [
            "The kernel tree lives on the REMOTE gate host — you cannot run",
            "git against it from here. Use the oracle's captured",
            "archaeology evidence instead: `gate-history.log` in the logs",
            "dir holds the oneline history of every file the series",
            "touches (sha + subject). Combine it with the oracle logs and",
            "the patch files themselves. Do not attempt to reach the",
            "remote host.",
            "",
        ]
    else:
        mission += [
            "The kernel tree is READ-ONLY but fully available to you for "
            "archaeology: `git log`, `git blame`, `git log -S...` on the "
            "affected files are your tools (read-only, cheap).",
            "",
        ]
    mission += [
        "Write `attribution.md` in the iteration dir:",
        "- When/how the problem was introduced (commit, release, binding "
        "change, hardware quirk — cite the sha).",
        "- Why it went unnoticed until now (if determinable).",
        "- The mechanism of the fix in this series, hunk by hunk.",
        "- Scope: who else is affected by the same root cause.",
        "",
        "MACHINE GATE: the file must contain a `## Evidence` section "
        "citing at least one existing evidence path (backtick-quoted) and "
        "at least one commit sha. Speculation must be labeled as such.",
    ]
    return "\n".join([
        "You are the historian: explain WHERE the patched problem came "
        "from (问题由来) and how the series addresses it.",
        "",
        render_frozen_contract(contract),
        render_iteration_paths(iter_dir, logs_dir, prev_iter_dir),
        render_knowledge_section("historian"),
        NO_SERIES_EDIT_RULE,
        "",
        "# Mission (E_attr)",
        "",
        *mission,
    ])


def report_prompt(
    contract: Dict[str, Any],
    iter_dir: Path,
    logs_dir: Path,
) -> str:
    return "\n".join([
        "You are the report writer. Synthesize the verification round for "
        "a human maintainer who will decide what to do with the series.",
        "",
        render_frozen_contract(contract),
        f"- iteration dir: {iter_dir}",
        f"- logs dir: {logs_dir}",
        "",
        "# Mission (F_report)",
        "",
        "Write `verify-report.md` in the iteration dir:",
        "1. Verdict summary — which of the six axes passed/failed and in "
        "one sentence why (the machine verdict.json is authoritative; "
        "your prose explains, never contradicts).",
        "2. Per-patch findings with evidence links.",
        "3. The problem's origin in two paragraphs (from attribution.md).",
        "4. Recommended human action: merge / fix / drop, and what a "
        "human must look at personally.",
        "",
        "Do not re-run anything; read only. `verdict.json` is computed by "
        "the machine from the oracle report — do not create or edit it.",
    ])
