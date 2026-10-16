#!/usr/bin/env python3
"""A/B driver: evaluate two MetaInfer-generated frameworks and compare them.

This is the top-level "end-to-end test case". Point it at the two frameworks
produced by (a) the baseline MetaInfer build and (b) the Ascend-knowledge build,
and it boots + scores each with the same harness, then emits a side-by-side
comparison.

    python run_ab.py \
        --baseline-name  baseline   --baseline-launch  "bash <baseline-fw>/serve.sh" \
        --candidate-name ascend-kb  --candidate-launch "bash <ascend-fw>/serve.sh" \
        --out-dir ab_results

Each framework must expose an OpenAI-compatible server on --endpoint
(default http://127.0.0.1:8000). If two frameworks both need port 8000, run them
one after another (default) or pass distinct --*-endpoint values with the servers
already started.

Use --self-test to validate the whole A/B pipeline against two mock servers
(no NPU required).
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
from http.server import HTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

import evaluate_framework as ev
import compare_results as cmp


def _mock_server(reply: str) -> HTTPServer:
    class Handler(ev._MockHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            self.rfile.read(length)
            if not self.path.rstrip("/").endswith("/v1/chat/completions"):
                self._json({"error": "not found"}, 404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for piece in (reply,):
                chunk = {"choices": [{"delta": {"content": piece}}]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    return HTTPServer(("127.0.0.1", 0), Handler)


def _run_one(args: argparse.Namespace, side: str, base_url: str,
             launch: Optional[str], prompts: Dict[str, Any]) -> Dict[str, Any]:
    name = getattr(args, f"{side}_name")
    print(f"[run_ab] evaluating {side} ({name}) at {base_url} ...", file=sys.stderr)
    return ev.evaluate(
        base_url=base_url, model=args.model, prompts=prompts,
        framework_name=name, launch_command=launch,
        workdir=Path(args.out_dir) / side, boot_timeout_s=args.boot_timeout,
        request_timeout_s=args.request_timeout,
        correct_rate_threshold=args.correct_rate_threshold,
    )


def self_test() -> int:
    prompts = {
        "generation": {"temperature": 0.0, "max_tokens": 16},
        "prompts": [{"id": "m", "messages": [{"role": "user", "content": "capital?"}],
                     "expect_any": ["paris"]}],
    }
    base_srv = _mock_server(" Paris")
    cand_srv = _mock_server(" Paris")
    for srv in (base_srv, cand_srv):
        threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        base = ev.evaluate(
            base_url=f"http://127.0.0.1:{base_srv.server_address[1]}", model="mock",
            prompts=prompts, framework_name="base", launch_command=None,
            workdir=Path("."), boot_timeout_s=5, request_timeout_s=10,
            correct_rate_threshold=0.8,
        )
        cand = ev.evaluate(
            base_url=f"http://127.0.0.1:{cand_srv.server_address[1]}", model="mock",
            prompts=prompts, framework_name="cand", launch_command=None,
            workdir=Path("."), boot_timeout_s=5, request_timeout_s=10,
            correct_rate_threshold=0.8,
        )
        result = cmp.compare(base, cand)
        assert result["output_agreement_rate"] == 1.0, result
        print("SELF-TEST OK: A/B pipeline produces a comparison report.")
        return 0
    finally:
        for srv in (base_srv, cand_srv):
            srv.shutdown()


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline-name", default="baseline")
    parser.add_argument("--baseline-launch")
    parser.add_argument("--baseline-endpoint", default="http://127.0.0.1:8000")
    parser.add_argument("--candidate-name", default="ascend-kb")
    parser.add_argument("--candidate-launch")
    parser.add_argument("--candidate-endpoint", default="http://127.0.0.1:8000")
    parser.add_argument("--reference-name", default="vllm-ascend",
                        help="Reference name (e.g. vLLM-Ascend)")
    parser.add_argument("--reference-launch",
                        help="Launch command for the reference (e.g. vLLM-Ascend)")
    parser.add_argument("--reference-endpoint",
                        help="Endpoint of an already-running reference server")
    parser.add_argument("--min-ratio", type=float, default=0.5,
                        help="Minimum framework/reference throughput ratio")
    parser.add_argument("--model", default="qwen3")
    parser.add_argument("--prompts",
                        default=str(Path(__file__).with_name("prompts.json")))
    parser.add_argument("--out-dir", default="ab_results")
    parser.add_argument("--boot-timeout", type=float, default=900.0)
    parser.add_argument("--request-timeout", type=float, default=300.0)
    parser.add_argument("--correct-rate-threshold", type=float, default=0.8)
    parser.add_argument("--config",
                        help="JSON file supplying any of the options above (CLI wins)")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)

    if args.config:
        # Re-parse so config values become defaults that CLI flags override.
        cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
        dests = {action.dest for action in parser._actions}
        parser.set_defaults(**{k: v for k, v in cfg.items()
                               if k in dests and v is not None})
        args = parser.parse_args(argv)

    if args.self_test:
        return self_test()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prompts = json.loads(Path(args.prompts).read_text(encoding="utf-8"))

    base = _run_one(args, "baseline", args.baseline_endpoint,
                    args.baseline_launch, prompts)
    (out_dir / "baseline_result.json").write_text(
        json.dumps(base, indent=2, ensure_ascii=False), encoding="utf-8")

    cand = _run_one(args, "candidate", args.candidate_endpoint,
                    args.candidate_launch, prompts)
    (out_dir / "candidate_result.json").write_text(
        json.dumps(cand, indent=2, ensure_ascii=False), encoding="utf-8")

    reference = None
    if args.reference_launch or args.reference_endpoint:
        reference = _run_one(args, "reference",
                             args.reference_endpoint or "http://127.0.0.1:8000",
                             args.reference_launch, prompts)
        (out_dir / "reference_result.json").write_text(
            json.dumps(reference, indent=2, ensure_ascii=False), encoding="utf-8")

    result = cmp.compare(base, cand, reference=reference, min_ratio=args.min_ratio)
    (out_dir / "comparison.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "comparison.md").write_text(cmp.render_markdown(result),
                                           encoding="utf-8")
    print(cmp.render_markdown(result))
    print(f"[run_ab] wrote {out_dir}/comparison.json and comparison.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
