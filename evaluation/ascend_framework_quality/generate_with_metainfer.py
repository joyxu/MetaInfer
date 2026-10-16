#!/usr/bin/env python3
"""Drive MetaInfer to generate the framework under test (end-to-end step 1).

Runs a MetaInfer checkout's task orchestrator non-interactively with a fixed
requirements file, using the opencode agent backend. MetaInfer itself installs
nothing and downloads nothing: you provision the model + CANN beforehand.

    # baseline MetaInfer build
    python generate_with_metainfer.py \
        --metainfer-root ../MetaInfer-baseline \
        --requirements requirements.ascend.gen-cpp.json \
        --model-path /models/Qwen3-8B/qwen3-8b-f16.gguf \
        --run-dir runs/baseline

    # Ascend-knowledge MetaInfer build
    python generate_with_metainfer.py \
        --metainfer-root . \
        --requirements requirements.ascend.gen-cpp.json \
        --model-path /models/Qwen3-8B/qwen3-8b-f16.gguf \
        --run-dir runs/ascend-kb

Add --dry-run to print the resolved command/requirements without generating.

After it finishes, locate the produced server and feed it to evaluate_framework.py:

    find runs/ascend-kb/workspace -name serve.sh
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional


# task_type -> orchestrator CLI module (registry: metainfer/orchestrator/tasks).
TASK_CLI = {
    "gen-cpp-infer-framework": "metainfer.tasks.gen_cpp_infer_framework.orchestrator.cli",
    "gen-infer-framework-cpp": "metainfer.tasks.gen_infer_framework_cpp.orchestrator.cli",
    "gen-infer-framework": "metainfer.tasks.gen_infer_framework.orchestrator.cli",
}


def _resolve_requirements(path: Path, model_path: Optional[str],
                          max_iterations: Optional[int]) -> Dict[str, Any]:
    req = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(req, dict):
        raise SystemExit(f"requirements must be a JSON object: {path}")
    req.pop("_comment", None)
    if model_path:
        req["target_model"] = model_path
    if max_iterations is not None:
        req["max_iterations"] = str(max_iterations)
    task_type = req.get("task_type")
    if task_type not in TASK_CLI:
        raise SystemExit(
            f"unsupported task_type {task_type!r}; known: {', '.join(TASK_CLI)}"
        )
    return req


def _find_serve_scripts(workspace: Path) -> List[str]:
    return sorted(str(p) for p in workspace.rglob("serve.sh"))


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metainfer-root", default=".",
                        help="MetaInfer checkout to run (baseline or ascend-kb)")
    parser.add_argument("--requirements", required=True,
                        help="Fixed requirements JSON (e.g. requirements.ascend.gen-cpp.json)")
    parser.add_argument("--run-dir", required=True,
                        help="Where to write state/workspace for this run")
    parser.add_argument("--model-path", help="Override target_model (local model path)")
    parser.add_argument("--max-iterations", type=int, help="Override max_iterations")
    parser.add_argument("--agent-backend", default="opencode",
                        help="METAINFER_AGENT_BACKEND (default opencode)")
    parser.add_argument("--opencode-bin", help="Path to the opencode binary if not on PATH")
    parser.add_argument("--python", default=sys.executable, help="Python interpreter to use")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    root = Path(args.metainfer_root).resolve()
    if not (root / "metainfer").is_dir():
        raise SystemExit(f"not a MetaInfer checkout (no metainfer/ package): {root}")

    run_dir = Path(args.run_dir).resolve()
    state_dir = run_dir / "state"
    workspace_dir = run_dir / "workspace"
    state_dir.mkdir(parents=True, exist_ok=True)
    workspace_dir.mkdir(parents=True, exist_ok=True)

    req = _resolve_requirements(Path(args.requirements), args.model_path,
                                args.max_iterations)
    req_path = run_dir / "requirements.json"
    req_path.write_text(json.dumps(req, indent=2, ensure_ascii=False), encoding="utf-8")

    cli_module = TASK_CLI[req["task_type"]]
    cmd = [args.python, "-m", cli_module, "run", str(req_path),
           "--state-dir", str(state_dir), "--workspace-dir", str(workspace_dir)]

    env = dict(os.environ)
    env["METAINFER_AGENT_BACKEND"] = args.agent_backend
    env["METAINFER_ROOT"] = str(run_dir)
    env["PYTHONPATH"] = (str(root) + os.pathsep + env.get("PYTHONPATH", "")).rstrip(os.pathsep)
    if args.opencode_bin:
        env["METAINFER_OPENCODE_BIN"] = args.opencode_bin

    print(f"[generate] metainfer root : {root}")
    print(f"[generate] task           : {req['task_type']}")
    print(f"[generate] model          : {req.get('target_model')}")
    print(f"[generate] hardware       : {req.get('target_hardware')}")
    print(f"[generate] agent backend  : {args.agent_backend}")
    print(f"[generate] command        : {' '.join(cmd)}")
    if args.dry_run:
        print("[generate] --dry-run: not executing")
        return 0

    for tool in ("npu-smi", "ccec"):
        if not shutil.which(tool):
            print(f"[generate] WARNING: {tool!r} not on PATH; generation may fail "
                  "on the target and produce a CPU-fallback framework.", file=sys.stderr)

    proc = subprocess.run(cmd, cwd=str(root), env=env)
    if proc.returncode != 0:
        print(f"[generate] orchestrator exited with {proc.returncode}", file=sys.stderr)
        return proc.returncode

    servers = _find_serve_scripts(workspace_dir)
    print(f"[generate] workspace       : {workspace_dir}")
    if servers:
        print("[generate] generated server(s):")
        for s in servers:
            print(f"  {s}")
        print("[generate] evaluate with:\n"
              f"  python evaluate_framework.py --launch \"bash {servers[-1]}\" "
              f"--framework-name <name> --out <name>_result.json")
    else:
        print("[generate] no serve.sh found under the workspace; inspect the run dir.",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
