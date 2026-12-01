"""Role prompt templates for opt-cpu-infer.

The KPBot app-tuner methodology (evidence-chained profiling, mechanism-
classified optimization actions) is baked into the planner and perf
roles; the original skill files are delivered as required/optional
reading through the deterministic knowledge route.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

_NOTEBOOKS_DIR = Path(__file__).resolve().parent.parent / "notebooks"

REVIEWER_PLACEHOLDER_RULE = """
Output discipline (MANDATORY):
- Start review.md with the line: `Verdict: NEEDS_FIX` (conservative
  placeholder — if you die mid-review this MUST remain the verdict).
- End review.md with the REAL verdict line: `Verdict: PASS` or
  `Verdict: NEEDS_FIX` on its own line. The machine gate reads the LAST
  such line.
- PASS means: this iteration's evidence chain and change artifacts are
  complete, honest, and mechanistically sound — NOT that the candidate
  beat the baseline (a rejected candidate with sound evidence is a
  perfectly PASS-worthy chain).
"""

ONE_CHANGE_DISCIPLINE = """
Hard discipline (MANDATORY):
- ONE change per iteration. The ratchet only means anything if each
  accepted delta is attributable to exactly one mechanism.
- Never touch the frozen baseline build or the benchmark binaries.
  Candidates live in their own worktree + build dir; the oracle owns
  that isolation — do not fight it.
- Measurement evidence lives in the logs dir; cite it, never re-run it
  yourself.
"""


def _load_routing() -> Dict[str, Any]:
    path = _NOTEBOOKS_DIR / "routing.yaml"
    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def knowledge_route(role: str, contract: Dict[str, Any]) -> Dict[str, List[str]]:
    """Deterministic reading list: package notebooks + KPBot originals."""
    doc = _load_routing()
    routes = doc.get("role_routes", {}) or {}
    entry = routes.get(role) or {}
    items: List[str] = list(entry.get("required", []) or [])
    optional = list(entry.get("optional", []) or [])
    opt_limit = int(entry.get("optional_limit", 2) or 2)
    documents = doc.get("documents", {}) or {}
    out: List[str] = []
    for doc_id in items:
        info = documents.get(doc_id, {})
        out.append(str(_NOTEBOOKS_DIR / str(info.get("path", doc_id))))
    opt_out: List[str] = []
    for doc_id in optional[:opt_limit]:
        info = documents.get(doc_id, {})
        opt_out.append(str(_NOTEBOOKS_DIR / str(info.get("path", doc_id))))
    kp = str(contract.get("kpbot_skills_dir") or "")
    if kp:
        if role in ("planner", "perf_planner"):
            out.append(f"{kp}/Plugins/app-tuner/skills/"
                       f"kpbot-profiling-advisor/SKILL.md")
        if role in ("planner", "implementer", "perf_planner"):
            opt_out.append(f"{kp}/Plugins/app-tuner/skills/"
                           f"ascend_kunpeng/DOMAIN.md")
        if role == "implementer":
            opt_out.append(f"{kp}/Plugins/code-optimizer/skills/"
                           f"3fs-hotspot-code-optimization/SKILL.md")
    return {"required": out, "optional": opt_out}


def render_frozen_contract(contract: Dict[str, Any],
                           baseline: Optional[Dict[str, Any]] = None) -> str:
    remote = contract.get("remote_mode") == "ssh"
    lines = [
        "# Task requirements (frozen)",
        "",
        f"- app root:            {contract.get('app_root')}",
        f"- source dir:          {contract.get('llama_dir')} (frozen at "
        f"{str(contract.get('base_commit'))[:12]})",
        f"- baseline build:      {contract.get('base_build_dir')} "
        f"(read-only, the ratchet floor is measured from HERE)",
        f"- model:               {contract.get('model_path')}",
        f"- corpus:              {contract.get('corpus_file')}",
        f"- bench command:       {contract.get('bench_cmd')}",
        f"- correctness command:  {contract.get('correctness_cmd')}",
        f"- base cmake args:     {contract.get('base_cmake_args')}",
        f"- primary metric:      {contract.get('primary_test')} @ "
        f"{contract.get('bench_threads')} threads",
        f"- secondary metric:    {contract.get('secondary_test')}",
        f"- min improvement:     {contract.get('min_improvement_pct')}%",
        f"- ppl tolerance:       {contract.get('ppl_tolerance_pct')}%",
        f"- execution mode:      "
        f"{'SSH remote (gates on ' + str(contract.get('remote_host')) + ')' if remote else 'local'}",
        "",
    ]
    if baseline:
        lines += [
            "# Oracle-measured baseline (ratchet floor)",
            "",
            f"- perplexity:      {baseline.get('ppl')}",
            f"- primary t/s:     {baseline.get('primary_ts')} "
            f"({contract.get('primary_test')})",
            f"- secondary t/s:   {baseline.get('secondary_ts')}",
            "",
        ]
    return "\n".join(lines)


def render_knowledge(role: str, contract: Dict[str, Any]) -> str:
    route = knowledge_route(role, contract)
    lines = ["# Deterministic knowledge route (MANDATORY)", ""]
    if route["required"]:
        lines.append("Required reading:")
        lines += [f"- {p}" for p in route["required"]]
    if route["optional"]:
        lines.append(f"Optional reading (choose at most "
                     f"{len(route['optional'])}):")
        lines += [f"- {p}" for p in route["optional"]]
    if not route["required"] and not route["optional"]:
        lines.append("(no route for this role — rely on contract + logs)")
    return "\n".join(lines) + "\n"


def _history(iterations: List[Dict[str, Any]]) -> str:
    if not iterations:
        return ("(this is the first iteration — the oracle baseline "
                "is your ratchet floor)\n")
    lines = ["# Ratchet history (measured, machine-verified)", ""]
    for rec in iterations:
        rep = rec.get("oracle_report") or {}
        e = {}
        for s in rep.get("stages", []):
            if s.get("id") == "E_perf":
                e = s
        h = rec.get("hypothesis") or {}
        lines.append(
            f"- iter {rec.get('n')}: mechanism="
            f"{str(h.get('mechanism'))[:60]} accepted="
            f"{rep.get('accepted')} "
            f"{e.get('summary', '(no measurement)')}"
        )
    lines.append("")
    return "\n".join(lines)


def plan_prompt(contract, iter_dir, logs_dir, prev_iter_dir,
                baseline, iterations) -> str:
    return "\n".join([
        "You are the optimization planner for a CPU LLM inference "
        "application on a big aarch64 server. One mechanism-classified "
        "hypothesis per iteration, ratcheted by the oracle.",
        "",
        render_frozen_contract(contract, baseline),
        _history(iterations),
        f"# Paths\n\n- iteration dir (your writes): {iter_dir}\n"
        f"- oracle evidence dir: {logs_dir}\n"
        f"- previous iteration's evidence: {prev_iter_dir}\n",
        render_knowledge("planner", contract),
        ONE_CHANGE_DISCIPLINE,
        "# Mission (A_plan)",
        "",
        "Write in the iteration dir:",
        "1. `plan.md` — profile-informed analysis: what the baseline "
        "numbers say, where the cost concentrates (use the KPBot "
        "bottleneck classes: memory/compute/parallel/io/scheduling/"
        "build), and the ONE change this iteration tries.",
        "2. `hypothesis.json` — machine-checked:",
        '   {"mechanism": "<class>: <specific mechanism>",',
        '    "expected_gain_pct": <number>, "risk": "...",',
        '    "change_kind": "cmake-flags|env|patch|combination"}',
        "   `mechanism` MUST start with one of the class words.",
        "Read the previous iterations' oracle logs before choosing — "
        "the ratchet only moves for attributable deltas.",
    ])


def change_prompt(contract, iter_dir, logs_dir, prev_iter_dir,
                  baseline, iterations) -> str:
    return "\n".join([
        "You are the optimization implementer. Turn the planner's "
        "hypothesis into deterministic change artifacts the oracle can "
        "replay exactly.",
        "",
        render_frozen_contract(contract, baseline),
        render_knowledge("implementer", contract),
        ONE_CHANGE_DISCIPLINE,
        "# Mission (B_change)",
        "",
        "Read plan.md + hypothesis.json, then write under `change/`:",
        "- `cmake-flags.txt` — ONE line of cmake args appended to the "
        "frozen base args (e.g. `-DGGML_NATIVE=ON`), for build-level "
        "changes;",
        "- `env.sh` — runtime environment for correctness+bench (e.g. "
        "numactl/mask/affinity exports; it is SOURCED, so export vars "
        "or define wrappers with exec-safe names);",
        "- `change.patch` — unified diff against the frozen source "
        "(git-applyable, paths inside the tree only), for code-level "
        "changes.",
        "Include exactly the artifacts your hypothesis needs (at least "
        "one). Do not invent extra knobs.",
    ])


def debug_prompt(contract, iter_dir, logs_dir, failure_text) -> str:
    return "\n".join([
        "You are the gate-failure diagnostician. The candidate ladder "
        "could not RUN (infra) — diagnosis only, no fixes.",
        "",
        render_frozen_contract(contract),
        "",
        "# Failure being diagnosed",
        "",
        "```",
        failure_text[-3000:],
        "```",
        "",
        f"- iteration dir: {iter_dir}",
        f"- oracle evidence dir: {logs_dir}",
        "",
        "Write `failure-diagnosis.md` with a `## Evidence` section "
        "citing log paths. State whether the fault is the environment "
        "(infra) or the candidate itself.",
    ])


def review_prompt(contract, iter_dir, logs_dir, prev_iter_dir,
                  baseline, iterations) -> str:
    return "\n".join([
        "You are the independent review gate for this optimization "
        "iteration. Judge the EVIDENCE CHAIN and the change's soundness "
        "— not whether the candidate won.",
        "",
        render_frozen_contract(contract, baseline),
        f"- iteration dir: {iter_dir}\n- oracle evidence dir: {logs_dir}\n",
        render_knowledge("reviewer", contract),
        REVIEWER_PLACEHOLDER_RULE,
        "",
        "# Review checklist",
        "",
        "1. plan.md + hypothesis.json: is the mechanism claim actually "
        "supported by the baseline numbers and the class evidence?",
        "2. change/ artifacts: does the change do EXACTLY what the "
        "hypothesis says — one mechanism, no benchmark tampering, no "
        "touching the frozen baseline build?",
        "3. oracle logs: does the measurement back the claimed outcome "
        "(compare stage summaries against the raw logs)?",
        "4. correctness: is a ppl drift within tolerance honestly "
        "reported, and a drifting-fast candidate REJECTED by the "
        "oracle?",
        "5. If the candidate was rejected: is the analysis honest "
        "about why, rather than explaining it away?",
        "",
        "Write `review.md` citing evidence paths, then the verdict line.",
    ])


def perf_plan_prompt(contract, iter_dir, logs_dir, prev_iter_dir,
                     baseline, iterations, final) -> str:
    mission = [
        "# Mission (F_perf_plan)",
        "",
        "Analyze THIS iteration's measured outcome with the KPBot "
        "profiling-advisor discipline: 测了谁、如何得到这个数、它支持"
        "什么判断、还有什么无法确定.",
        "",
        "Write `perf-analysis.md` in the iteration dir:",
        "- `## Evidence` section citing exact oracle log paths;",
        "- the measured delta vs baseline and vs the ratchet best;",
        "- whether the hypothesis was CONFIRMED / REFUTED / INCONCLUSIVE "
        "and the mechanism-level reason;",
        "- the next most promising lever, in mechanism class terms.",
    ]
    if final:
        mission = [
            "# Mission (G_report — final)",
            "",
            "You are writing the FINAL optimization report. Read every "
            "iteration's records, oracle reports and analyses.",
            "",
            "Write `optimization-report.md` in the iteration dir:",
            "1. The ratchet journey: baseline → each iteration's "
            "mechanism and measured delta → final best.",
            "2. The winning change set (exact artifacts) and how to "
            "reproduce it.",
            "3. What was tried and refuted — with evidence — so the "
            "next round starts from knowledge, not hope.",
            "4. Remaining levers, in mechanism-class order.",
        ]
    return "\n".join([
        "You are the performance analyst for the optimization loop.",
        "",
        render_frozen_contract(contract, baseline),
        _history(iterations),
        f"- iteration dir: {iter_dir}\n- oracle evidence dir: {logs_dir}\n",
        render_knowledge("perf_planner", contract),
        *mission,
    ])
