"""Contract resolution for opt-cpu-infer.

"Contract first": the optimization targets are frozen before A_plan can
run.  The frozen pieces:

* the application (a llama.cpp checkout on the gate host) and its base
  commit + the untouched baseline build directory;
* the model, corpus, benchmark command and correctness command templates;
* the baseline's own numbers — measured ONCE by the oracle from the
  baseline build (self-calibrating: no stale contract numbers), stored
  in ``<state_dir>/oracle-baseline.json`` and reused as the ratchet
  floor for every later iteration;
* the minimum improvement a candidate must show to be accepted.

Agents never touch the baseline build.  Every iteration produces a
candidate in its OWN worktree + build dir under ``remote_workdir``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from metainfer.orchestrator.requirements import (
    req_field,
    req_field_int,
)
from metainfer.orchestrator.transport import (
    LocalTransport,
    build_transport,
)

RESOLVED_CONTRACT_FILE = "resolved_contract.json"
BASELINE_FILE = "oracle-baseline.json"

_SCHEMA_VERSION = 1


class ContractError(ValueError):
    """A frozen requirement is missing, malformed, or not actionable."""

    def __init__(self, field: str, message: str) -> None:
        super().__init__(f"{field}: {message}")
        self.field = field


def _req_transport(req: Dict[str, Any]) -> Any:
    probe = {
        "remote_mode": req_field(req, "remote_mode") or "local",
        "remote_host": req_field(req, "remote_host"),
        "remote_ssh_command": req_field(req, "remote_ssh_command"),
    }
    try:
        return build_transport(probe)
    except ValueError as exc:
        raise ContractError("remote_mode", str(exc)) from exc


def _test_path(transport: Any, op: str, path: str) -> bool:
    return transport.run(["test", op, path], Path("/"), 60).rc == 0


def resolve_contract(req: Dict[str, Any],
                     transport: Optional[Any] = None) -> Dict[str, Any]:
    """Compile the flat form answers into the frozen optimization contract."""
    transport = transport or _req_transport(req)
    remote = bool(getattr(transport, "remote", False))

    app_root = str(req_field(req, "app_root") or "").strip()
    if not app_root:
        raise ContractError("app_root", "required field is empty")
    llama_dir = str(req_field(req, "llama_dir")
                    or (app_root.rstrip("/") + "/llama.cpp")).strip()
    base_build_dir = str(req_field(req, "base_build_dir")
                         or (llama_dir.rstrip("/") + "/build")).strip()

    model_path = str(req_field(req, "model_path") or "").strip()
    corpus_file = str(req_field(req, "corpus_file") or "").strip()

    for label, p in (("app_root", app_root), ("llama_dir", llama_dir),
                     ("base_build_dir", base_build_dir),
                     ("model_path", model_path),
                     ("corpus_file", corpus_file)):
        if p and not _test_path(transport, "-e", p):
            raise ContractError(label, f"{p} does not exist on the gate host")
    if not model_path:
        raise ContractError("model_path", "required field is empty")
    if not corpus_file:
        raise ContractError("corpus_file", "required field is empty")

    # Freeze the source commit the candidates must be built from.
    git = transport.run(
        ["git", "-C", llama_dir, "rev-parse", "--verify", "HEAD^{commit}"],
        Path("/"), 120,
    )
    if git.rc != 0 or not git.stdout.strip():
        raise ContractError("llama_dir",
                            f"{llama_dir} is not a git work tree")
    base_commit = git.stdout.strip().splitlines()[0]
    dirty = transport.run(["git", "-C", llama_dir, "status", "--porcelain"],
                          Path("/"), 120)
    if dirty.stdout.strip():
        raise ContractError(
            "llama_dir",
            f"{llama_dir} has uncommitted changes; freeze a clean tree first "
            f"(candidates branch off the frozen commit): "
            f"{dirty.stdout.strip()[:200]}",
        )

    arch = str(req_field(req, "arch") or "aarch64").strip() or "aarch64"
    bench_threads = req_field_int(req, "bench_threads", default=32) or 32
    primary_test = str(req_field(req, "primary_test") or "tg128").strip()
    secondary_test = str(req_field(req, "secondary_test") or "pp512").strip()

    # Command templates.  {BIN} is the build's bin/ dir, {MODEL}/{CORPUS}
    # the frozen artifacts, {THREADS} the frozen thread count.
    bench_cmd = str(req_field(req, "bench_cmd") or "").strip() or (
        "{BIN}/llama-bench -m {MODEL} -t {THREADS} -p 512 -n 128 -r 3"
    )
    correctness_cmd = str(req_field(req, "correctness_cmd") or "").strip() or (
        "{BIN}/llama-perplexity -m {MODEL} -f {CORPUS} --chunks 2 "
        "--ppl-stride 64"
    )
    base_cmake_args = str(req_field(req, "base_cmake_args") or "").strip() or (
        "-DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ "
        "-DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF"
    )

    ppl_tolerance_pct = float(req_field(req, "ppl_tolerance_pct") or 1.0)
    min_improvement_pct = float(req_field(req, "min_improvement_pct") or 3.0)

    remote_host = ""
    remote_workdir = ""
    remote_ssh_command = ""
    kpbot_skills_dir = ""
    if remote:
        remote_host = str(req_field(req, "remote_host") or "").strip()
        remote_ssh_command = str(
            req_field(req, "remote_ssh_command") or ""
        ).strip()
        workdir_raw = str(
            req_field(req, "remote_workdir")
            or "~/.metainfer-opt-wt"
        ).strip()
        expand = transport.run(
            ["bash", "-c", f"echo {workdir_raw}"], Path("/"), 60,
        )
        remote_workdir = (expand.stdout.strip().splitlines() or [workdir_raw])[0]

    kpbot_raw = str(req_field(req, "kpbot_skills_dir") or "").strip()
    if kpbot_raw:
        kp = Path(kpbot_raw).expanduser()
        if kp.is_dir():
            kpbot_skills_dir = str(kp.resolve())

    return {
        "schema_version": _SCHEMA_VERSION,
        "remote_mode": "ssh" if remote else "local",
        "remote_host": remote_host,
        "remote_ssh_command": remote_ssh_command,
        "remote_workdir": remote_workdir,
        "app_root": app_root,
        "llama_dir": llama_dir,
        "base_build_dir": base_build_dir,
        "base_commit": base_commit,
        "model_path": model_path,
        "corpus_file": corpus_file,
        "arch": arch,
        "bench_threads": bench_threads,
        "primary_test": primary_test,
        "secondary_test": secondary_test,
        "bench_cmd": bench_cmd,
        "correctness_cmd": correctness_cmd,
        "base_cmake_args": base_cmake_args,
        "ppl_tolerance_pct": ppl_tolerance_pct,
        "min_improvement_pct": min_improvement_pct,
        "kpbot_skills_dir": kpbot_skills_dir,
        "max_iterations": req_field_int(req, "max_iterations", default=5) or 5,
    }


def freeze_contract(req: Dict[str, Any], state_dir: Path,
                    transport: Optional[Any] = None) -> Dict[str, Any]:
    """Resolve once, persist, reuse the frozen snapshot on restarts."""
    path = state_dir / RESOLVED_CONTRACT_FILE
    if path.exists():
        try:
            frozen = json.loads(path.read_text(encoding="utf-8"))
            if (isinstance(frozen, dict)
                    and frozen.get("schema_version") == _SCHEMA_VERSION):
                return frozen
        except (OSError, ValueError):
            pass
    transport = transport or _req_transport(req)
    contract = resolve_contract(req, transport)
    state_dir.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(contract, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return contract


def load_contract(state_dir: Path) -> Optional[Dict[str, Any]]:
    path = state_dir / RESOLVED_CONTRACT_FILE
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None
