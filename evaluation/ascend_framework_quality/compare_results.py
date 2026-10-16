#!/usr/bin/env python3
"""Compare two ``evaluate_framework.py`` reports (baseline vs candidate), and
optionally a third reference (e.g. vLLM-Ascend) on TTFT/throughput.

The A/B question this answers: *do the Ascend notebooks make MetaInfer generate a
better inference framework?* Run the evaluator once per MetaInfer build, and once
against vLLM as the reference:

    python evaluate_framework.py --launch "bash <baseline-fw>/serve.sh" --framework-name baseline   --out baseline_result.json
    python evaluate_framework.py --launch "bash <ascend-fw>/serve.sh"   --framework-name ascend-kb  --out ascend_kb_result.json
    python evaluate_framework.py --launch "bash <vllm-ascend>/serve.sh" --framework-name vllm-ascend --out vllm_result.json

    python compare_results.py baseline_result.json ascend_kb_result.json \
        --reference vllm_result.json --min-ratio 0.5 --out comparison.json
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


def _ratio_str(a: Optional[float], b: Optional[float]) -> str:
    if not a or not b:
        return "-"
    return f"{b / a:.2f}x"


def _num_ratio(num: Optional[float], den: Optional[float]) -> Optional[float]:
    if num is None or not den:
        return None
    return num / den


def _by_id(results: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {r.get("id"): r for r in results}


def compare(base: Dict[str, Any], cand: Dict[str, Any],
            reference: Optional[Dict[str, Any]] = None,
            min_ratio: float = 0.5) -> Dict[str, Any]:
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
    out: Dict[str, Any] = {
        "baseline_name": base.get("framework_name"),
        "candidate_name": cand.get("framework_name"),
        "boot": {"baseline": base.get("boot", {}).get("ok"),
                 "candidate": cand.get("boot", {}).get("ok")},
        "npu_used": {"baseline": bs.get("npu_used"), "candidate": cs.get("npu_used")},
        "correct_rate": {"baseline": bs.get("correct_rate"),
                         "candidate": cs.get("correct_rate")},
        "ttft_ms_p50": {"baseline": bs.get("ttft_ms_p50"),
                        "candidate": cs.get("ttft_ms_p50"),
                        "candidate_over_baseline": _ratio_str(bs.get("ttft_ms_p50"),
                                                              cs.get("ttft_ms_p50"))},
        "decode_tok_s_mean": {"baseline": bs.get("decode_tok_s_mean"),
                              "candidate": cs.get("decode_tok_s_mean"),
                              "candidate_over_baseline": _ratio_str(
                                  bs.get("decode_tok_s_mean"),
                                  cs.get("decode_tok_s_mean"))},
        "throughput_tok_s_peak": {"baseline": bs.get("throughput_tok_s_peak"),
                                  "candidate": cs.get("throughput_tok_s_peak"),
                                  "candidate_over_baseline": _ratio_str(
                                      bs.get("throughput_tok_s_peak"),
                                      cs.get("throughput_tok_s_peak"))},
        "output_agreement_rate": round(agree_rate, 4),
        "output_agreement": agreement,
        "verdicts": {"baseline": base.get("verdict"), "candidate": cand.get("verdict")},
    }

    if reference is not None:
        rs = reference.get("summary", {})
        vs: Dict[str, Any] = {
            "reference_name": reference.get("framework_name"),
            "min_ratio": min_ratio,
            "reference_throughput_tok_s_peak": rs.get("throughput_tok_s_peak"),
            "reference_ttft_ms_p50": rs.get("ttft_ms_p50"),
        }
        for label, summary in (("baseline", bs), ("candidate", cs)):
            tput_ratio = _num_ratio(summary.get("throughput_tok_s_peak"),
                                    rs.get("throughput_tok_s_peak"))
            ttft_ratio = _num_ratio(summary.get("ttft_ms_p50"),
                                    rs.get("ttft_ms_p50"))
            vs[label] = {
                "throughput_ratio_vs_reference": (
                    round(tput_ratio, 3) if tput_ratio is not None else None),
                "ttft_ratio_vs_reference": (
                    round(ttft_ratio, 3) if ttft_ratio is not None else None),
                "meets_min_throughput_ratio": bool(
                    tput_ratio is not None and tput_ratio >= min_ratio),
            }
        out["vs_reference"] = vs
    return out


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
        f"| throughput_tok_s_peak | {cmp['throughput_tok_s_peak']['baseline']} | "
        f"{cmp['throughput_tok_s_peak']['candidate']} "
        f"({cmp['throughput_tok_s_peak']['candidate_over_baseline']}) |",
        f"| output_agreement | - | {_pct(cmp['output_agreement_rate'])} |",
        "",
    ]
    vs = cmp.get("vs_reference")
    if vs:
        lines += [
            f"## vs reference: {vs['reference_name']} "
            f"(min throughput ratio {vs['min_ratio']})",
            "",
            f"- reference throughput_tok_s_peak = {vs['reference_throughput_tok_s_peak']}, "
            f"ttft_ms_p50 = {vs['reference_ttft_ms_p50']}",
            "",
            "| side | throughput vs vLLM | TTFT vs vLLM | meets min ratio |",
            "| --- | --- | --- | --- |",
        ]
        for label in ("baseline", "candidate"):
            e = vs[label]
            lines.append(
                f"| {label} | {e['throughput_ratio_vs_reference']} | "
                f"{e['ttft_ratio_vs_reference']} | {e['meets_min_throughput_ratio']} |"
            )
        lines.append("")
    lines.append("Per-prompt agreement:")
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
    parser.add_argument("--reference",
                        help="Optional reference result.json (e.g. vLLM-Ascend)")
    parser.add_argument("--min-ratio", type=float, default=0.5,
                        help="Minimum candidate/reference throughput ratio (default 0.5)")
    parser.add_argument("--out", default="comparison.json")
    args = parser.parse_args(argv)

    base = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    cand = json.loads(Path(args.candidate).read_text(encoding="utf-8"))
    reference = (json.loads(Path(args.reference).read_text(encoding="utf-8"))
                 if args.reference else None)
    cmp = compare(base, cand, reference=reference, min_ratio=args.min_ratio)
    Path(args.out).write_text(json.dumps(cmp, indent=2, ensure_ascii=False),
                              encoding="utf-8")
    print(render_markdown(cmp))
    print(f"[compare] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
