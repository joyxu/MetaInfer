#!/usr/bin/env python3
"""Compare two ``evaluate_framework.py`` reports (baseline vs candidate).

The A/B question this answers: *do the Ascend notebooks make MetaInfer generate a
better inference framework?* Run the evaluator once per MetaInfer build, then:

    python compare_results.py baseline_result.json ascend_kb_result.json \
        --out comparison.json

The report shows, side by side: boot, NPU usage, correctness rate, TTFT and
decode throughput, plus per-prompt output agreement between the two frameworks.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional


def _normalize(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower())


def _pct(value: Optional[float]) -> str:
    return "-" if value is None else f"{value * 100:.1f}%"


def _ratio(a: Optional[float], b: Optional[float]) -> str:
    if not a or not b:
        return "-"
    return f"{b / a:.2f}x"


def _by_id(results: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {r.get("id"): r for r in results}


def compare(base: Dict[str, Any], cand: Dict[str, Any]) -> Dict[str, Any]:
    bs, cs = base.get("summary", {}), cand.get("summary", {})
    base_by, cand_by = _by_id(base.get("results", [])), _by_id(cand.get("results", []))
    agreement: List[Dict[str, Any]] = []
    for pid in sorted(set(base_by) | set(cand_by)):
        b = base_by.get(pid, {}).get("output")
        c = cand_by.get(pid, {}).get("output")
        agreement.append({
            "id": pid,
            "match": _normalize(b) == _normalize(c),
            "baseline_ok": base_by.get(pid, {}).get("ok"),
            "candidate_ok": cand_by.get(pid, {}).get("ok"),
        })
    agree_rate = (
        sum(1 for a in agreement if a["match"]) / len(agreement) if agreement else 0.0
    )
    return {
        "baseline_name": base.get("framework_name"),
        "candidate_name": cand.get("framework_name"),
        "boot": {"baseline": base.get("boot", {}).get("ok"),
                 "candidate": cand.get("boot", {}).get("ok")},
        "npu_used": {"baseline": bs.get("npu_used"), "candidate": cs.get("npu_used")},
        "correct_rate": {"baseline": bs.get("correct_rate"),
                         "candidate": cs.get("correct_rate")},
        "ttft_ms_p50": {"baseline": bs.get("ttft_ms_p50"),
                        "candidate": cs.get("ttft_ms_p50"),
                        "candidate_over_baseline": _ratio(bs.get("ttft_ms_p50"),
                                                          cs.get("ttft_ms_p50"))},
        "decode_tok_s_mean": {"baseline": bs.get("decode_tok_s_mean"),
                              "candidate": cs.get("decode_tok_s_mean"),
                              "candidate_over_baseline": _ratio(
                                  bs.get("decode_tok_s_mean"),
                                  cs.get("decode_tok_s_mean"))},
        "output_agreement_rate": round(agree_rate, 4),
        "output_agreement": agreement,
        "verdicts": {"baseline": base.get("verdict"), "candidate": cand.get("verdict")},
    }


def render_markdown(cmp: Dict[str, Any]) -> str:
    bs, cs = cmp["baseline_name"], cmp["candidate_name"]
    lines = [
        f"# A/B: {bs}  vs  {cs}",
        "",
        "| metric | baseline | candidate |",
        "| --- | --- | --- |",
        f"| boot | {cmp['boot']['baseline']} | {cmp['boot']['candidate']} |",
        f"| npu_used | {cmp['npu_used']['baseline']} | {cmp['npu_used']['candidate']} |",
        f"| correct_rate | {_pct(cmp['correct_rate']['baseline'])} | "
        f"{_pct(cmp['correct_rate']['candidate'])} |",
        f"| ttft_ms_p50 | {cmp['ttft_ms_p50']['baseline']} | "
        f"{cmp['ttft_ms_p50']['candidate']} ({cmp['ttft_ms_p50']['candidate_over_baseline']}) |",
        f"| decode_tok_s_mean | {cmp['decode_tok_s_mean']['baseline']} | "
        f"{cmp['decode_tok_s_mean']['candidate']} "
        f"({cmp['decode_tok_s_mean']['candidate_over_baseline']}) |",
        f"| output_agreement | - | {_pct(cmp['output_agreement_rate'])} |",
        "",
        "Per-prompt agreement:",
    ]
    for a in cmp["output_agreement"]:
        flag = "match" if a["match"] else "DIFF"
        lines.append(
            f"- `{a['id']}`: {flag} (base_ok={a['baseline_ok']}, "
            f"cand_ok={a['candidate_ok']})"
        )
    return "\n".join(lines) + "\n"


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    parser.add_argument("--out", default="comparison.json")
    args = parser.parse_args(argv)

    base = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    cand = json.loads(Path(args.candidate).read_text(encoding="utf-8"))
    cmp = compare(base, cand)
    Path(args.out).write_text(json.dumps(cmp, indent=2, ensure_ascii=False),
                              encoding="utf-8")
    print(render_markdown(cmp))
    print(f"[compare] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
