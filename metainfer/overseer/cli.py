"""CLI for the read-only MetaInfer overseer harness."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from .monitor import run_monitor


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m metainfer.overseer.cli",
        description="Collect evidence and emit a MetaInfer overseer gate decision.",
    )
    parser.add_argument("--state-dir", required=True, type=Path,
                        help="MetaInfer task state directory (or its parent)")
    parser.add_argument("--workspace-dir", type=Path, default=None,
                        help="task workspace directory; defaults to <state>/../workspace")
    parser.add_argument("--out", type=Path, default=None,
                        help="output directory; defaults to <state>/../monitor")
    parser.add_argument("--stale-after", type=int, default=900,
                        help="seconds without state/agent activity before calling it stalled")
    parser.add_argument("--now", type=float, default=None,
                        help="epoch override for deterministic replay/tests")
    parser.add_argument("--json", action="store_true",
                        help="print the complete report as JSON instead of a one-line summary")
    parser.add_argument("--no-write", action="store_true",
                        help="do not write monitor.json / decision.json / diagnosis.md")
    args = parser.parse_args(argv)

    if not args.state_dir.exists():
        print(f"state directory not found: {args.state_dir}", file=sys.stderr)
        return 2
    out = None if args.no_write else (args.out or (args.state_dir.parent / "monitor"))
    report = run_monitor(
        args.state_dir,
        args.workspace_dir,
        out,
        now=args.now,
        stale_after_s=args.stale_after,
    )
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    else:
        diag = report.get("diagnosis") or {}
        gate = diag.get("gate") or {}
        obs = report.get("observation") or {}
        print(
            "overseer: "
            f"health={obs.get('health')} "
            f"class={diag.get('class')} "
            f"gate={gate.get('decision')} "
            f"human={gate.get('human_required')}"
        )
        outputs = report.get("outputs") or {}
        if outputs:
            print(f"outputs: {outputs}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
