"""CLI for the opt-cpu-infer orchestrator subprocess."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="metainfer-orchestrator",
        description="MetaInfer per-task orchestrator (opt-cpu-infer).",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    run_p = sub.add_parser("run")
    run_p.add_argument("requirements", type=Path)
    run_p.add_argument("--state-dir", type=Path, default=None)
    run_p.add_argument("--workspace-dir", type=Path, default=None)
    run_p.add_argument("--claude-bin", default=None)
    run_p.add_argument("--model", default=None)
    run_p.add_argument("--max-iterations", type=int, default=None)
    args = parser.parse_args(argv)

    if args.cmd == "run":
        from .orchestrator import run_with_requirements
        return run_with_requirements(
            requirements_path=args.requirements,
            state_dir=args.state_dir,
            workspace_dir=args.workspace_dir,
            claude_bin=args.claude_bin,
            model=args.model,
            max_iterations=args.max_iterations,
        )
    return 1


if __name__ == "__main__":
    sys.exit(main())
