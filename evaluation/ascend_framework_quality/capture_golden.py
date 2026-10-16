#!/usr/bin/env python3
"""Capture "golden" reference continuations for the Ascend framework evaluator.

Golden = the greedy (deterministic) continuation the *target model* produces for
each prompt. It must come from a trusted reference for the same model/weights
(a correct framework, or HuggingFace ``transformers`` on the same checkpoint) --
never from a different model. The evaluator then checks a generated framework's
greedy output against it.

Two capture modes
-----------------
* ``--endpoint URL``  query any OpenAI-compatible reference server (e.g. a
  known-good framework, or vLLM-Ascend) with temperature=0.
* ``--hf PATH``       run the model locally through ``transformers`` (greedy),
  on CPU or NPU (``torch_npu`` is used automatically if importable).

Examples
--------
    # from a trusted reference endpoint
    python capture_golden.py --endpoint http://127.0.0.1:8000 --model qwen3 \
        --out golden.json

    # from local HuggingFace weights (on an Ascend box, install torch_npu first)
    python capture_golden.py --hf /models/Qwen3-8B --out golden.json

Validate capture logic without a model:

    python capture_golden.py --self-test
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import sys
import threading
from http.server import HTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

import evaluate_framework as ev


def capture_from_endpoint(base_url: str, model: str, prompts: Dict[str, Any],
                          timeout_s: float) -> Dict[str, str]:
    generation = prompts.get("generation") or {}
    max_tokens = int(generation.get("max_tokens", 64))
    golden: Dict[str, str] = {}
    for spec in prompts.get("prompts", []):
        gen = ev.chat_stream(base_url, model, spec.get("messages") or [], 0.0,
                             max_tokens, timeout_s)
        golden[spec["id"]] = gen["text"]
        print(f"[capture] {spec['id']}: {gen['text'][:80]!r}", file=sys.stderr)
    return golden


def capture_from_hf(model_path: str, prompts: Dict[str, Any],
                    max_tokens: int) -> Dict[str, str]:
    import torch  # local import: optional dependency
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cpu"
    try:
        import torch_npu  # noqa: F401
        if torch.npu.is_available():
            device = "npu"
    except Exception:  # noqa: BLE001 — torch_npu optional
        pass

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype="auto")
    model.to(device).eval()

    golden: Dict[str, str] = {}
    for spec in prompts.get("prompts", []):
        messages = spec.get("messages") or [
            {"role": "user", "content": str(spec.get("prompt", ""))}
        ]
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )
        inputs = tokenizer(text, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(**inputs, do_sample=False, max_new_tokens=max_tokens)
        new_tokens = out[0][inputs["input_ids"].shape[1]:]
        golden[spec["id"]] = tokenizer.decode(new_tokens, skip_special_tokens=True)
        print(f"[capture] {spec['id']}: {golden[spec['id']][:80]!r}", file=sys.stderr)
    return golden


def _write(out_path: Path, model: str, source: str, golden: Dict[str, str]) -> None:
    payload = {
        "schema_version": 1,
        "model": model,
        "source": source,
        "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "verified": True,
        "golden": golden,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                        encoding="utf-8")
    print(f"[capture] wrote {out_path} ({len(golden)} prompts)")


def self_test() -> int:
    server = HTTPServer(("127.0.0.1", 0), ev._MockHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        prompts = {
            "generation": {"temperature": 0.0, "max_tokens": 16},
            "prompts": [{"id": "m", "messages": [{"role": "user", "content": "capital?"}]}],
        }
        golden = capture_from_endpoint(
            f"http://127.0.0.1:{server.server_address[1]}", "mock", prompts, 10,
        )
        assert golden.get("m", "").strip() == "Paris.", golden
        print("SELF-TEST OK: endpoint golden capture works.")
        return 0
    finally:
        server.shutdown()


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--endpoint", help="Trusted OpenAI-compatible reference server")
    parser.add_argument("--hf", help="Local HuggingFace model path")
    parser.add_argument("--model", default="qwen3", help="Model name for endpoint mode")
    parser.add_argument("--prompts",
                        default=str(Path(__file__).with_name("prompts.json")))
    parser.add_argument("--out", default="golden.json")
    parser.add_argument("--request-timeout", type=float, default=300.0)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)

    if args.self_test:
        return self_test()
    if not args.endpoint and not args.hf:
        parser.error("provide --endpoint <url> or --hf <model_path>")

    prompts = json.loads(Path(args.prompts).read_text(encoding="utf-8"))
    if args.endpoint:
        golden = capture_from_endpoint(args.endpoint, args.model, prompts,
                                       args.request_timeout)
        _write(Path(args.out), args.model, f"endpoint:{args.endpoint}", golden)
    else:
        max_tokens = int((prompts.get("generation") or {}).get("max_tokens", 64))
        golden = capture_from_hf(args.hf, prompts, max_tokens)
        _write(Path(args.out), args.hf, f"hf:{args.hf}", golden)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
