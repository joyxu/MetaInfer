"""Contract resolution for verify-patch-series.

"Contract first": before A_plan can run, the raw form answers are
compiled into a frozen :func:`resolve_contract` snapshot written to
``<state_dir>/resolved_contract.json``.  Restarts reuse the frozen
snapshot; editing requirements.json underneath a live run is a human
decision (see README: contract failures are human-gated).

Two execution modes:

* **local** (default) — kernel tree and patch series live on this
  host; the oracle runs everything as local subprocesses.
* **ssh** — MetaInfer runs on THIS host while the kernel tree, patch
  series and all gate commands live on a REMOTE host.  Path checks run
  through the SSH transport; ``~`` in ``remote_workdir`` is expanded ON
  THE REMOTE; and the patch series is fetched into
  ``<state_dir>/series-cache/`` so local agents (planner, repro
  engineer, reviewer, historian) can read the patches they reason
  about while the oracle applies the remote originals.
"""

from __future__ import annotations

import json
import shlex
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

from metainfer.orchestrator.requirements import (
    req_field,
    req_field_int,
)
from metainfer.orchestrator.transport import (
    CmdResult,
    LocalTransport,
    SshTransport,
    build_transport,
)

RESOLVED_CONTRACT_FILE = "resolved_contract.json"

_SCHEMA_VERSION = 2


class ContractError(ValueError):
    """A frozen requirement is missing, malformed, or not actionable."""

    def __init__(self, field: str, message: str) -> None:
        super().__init__(f"{field}: {message}")
        self.field = field


def _req_transport(req: Dict[str, Any]) -> Any:
    """Build the transport from RAW form answers (pre-contract)."""
    probe = {
        "remote_mode": req_field(req, "remote_mode") or "local",
        "remote_host": req_field(req, "remote_host"),
        "remote_ssh_command": req_field(req, "remote_ssh_command"),
    }
    try:
        return build_transport(probe)
    except ValueError as exc:
        raise ContractError("remote_mode", str(exc)) from exc


def _test_path(transport: Any, op: str, path: str) -> CmdResult:
    """``test -e/-f/-d`` via the transport (works for local and ssh)."""
    return transport.run(["test", op, path], Path("/"), 60)


def _list_patch_dir(transport: Any, dir_path: str) -> List[str]:
    """Ordered .patch files inside a directory, via the transport."""
    probe = (
        f"find {shlex.quote(dir_path)} -maxdepth 1 -name '*.patch' "
        f"| sort"
    )
    res = transport.run(["bash", "-c", probe], Path("/"), 60)
    if res.rc != 0:
        return []
    return [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]


def _git(transport: Any, kernel: str, *args: str) -> CmdResult:
    return transport.run(["git", "-C", kernel, *args], Path(kernel), 120)


def _resolve_base_commit(transport: Any, kernel: str,
                         requested: Optional[str]) -> str:
    """Resolve the frozen base to a full commit sha.

    ``requested`` may be empty (→ HEAD), a ref, or a sha.  The
    resolution happens once here (on the host that owns the tree) so
    every later oracle run is pinned to the exact commit, immune to the
    tree's HEAD moving.
    """
    ref = requested or "HEAD"
    res = _git(transport, kernel, "rev-parse", "--verify", f"{ref}^{{commit}}")
    if res.rc != 0 or not res.stdout.strip():
        raise ContractError(
            "base_commit",
            f"cannot resolve {ref!r} in {kernel}: {res.stderr.strip()[:300]}",
        )
    return res.stdout.strip().splitlines()[0]


def _expand_remote_workdir(transport: Any, workdir: str) -> str:
    """Expand ``~`` in remote_workdir ON THE REMOTE host."""
    res = transport.run(
        ["bash", "-c", f"echo {shlex.quote(workdir)}"], Path("/"), 60,
    )
    if res.rc == 0 and res.stdout.strip():
        return res.stdout.strip().splitlines()[0]
    return workdir


def _collect_patch_files(transport: Any, series_path: str) -> List[str]:
    if _test_path(transport, "-f", series_path).rc == 0:
        return [series_path]
    if _test_path(transport, "-d", series_path).rc == 0:
        files = _list_patch_dir(transport, series_path)
        if not files:
            raise ContractError(
                "patch_series_path",
                f"directory {series_path} contains no *.patch files",
            )
        return files
    raise ContractError(
        "patch_series_path", f"{series_path} is not a file or directory",
    )


def _fetch_series_locally(transport: Any, patch_files: List[str],
                          state_dir: Path) -> List[str]:
    """ssh mode: copy the series into <state_dir>/series-cache/ so the
    local agents can read the patches they reason about.  Returns the
    LOCAL paths; the oracle keeps using the remote originals."""
    cache = state_dir / "series-cache"
    cache.mkdir(parents=True, exist_ok=True)
    local_paths: List[str] = []
    for pf in patch_files:
        res = transport.run(["cat", pf], Path("/"), 120)
        if res.rc != 0:
            raise ContractError(
                "patch_series_path",
                f"cannot fetch remote patch {pf}: {res.stderr.strip()[:200]}",
            )
        local = cache / Path(pf).name
        local.write_text(res.stdout, encoding="utf-8")
        local_paths.append(str(local))
    return local_paths


def resolve_contract(req: Dict[str, Any],
                      transport: Optional[Any] = None) -> Dict[str, Any]:
    """Compile the flat form answers into the frozen gate contract."""
    transport = transport or _req_transport(req)
    remote = bool(getattr(transport, "remote", False))

    series_raw = req_field(req, "patch_series_path")
    if not series_raw:
        raise ContractError("patch_series_path", "required field is empty")
    series_path = str(series_raw).strip()
    patch_files = _collect_patch_files(transport, series_path)

    kernel_raw = req_field(req, "kernel_source")
    if not kernel_raw:
        raise ContractError("kernel_source", "required field is empty")
    kernel_source = str(kernel_raw).strip()
    git_check = _git(transport, kernel_source, "rev-parse", "--git-dir")
    if git_check.rc != 0:
        raise ContractError(
            "kernel_source", f"{kernel_source} is not a git work tree",
        )

    base_commit = _resolve_base_commit(
        transport, kernel_source, req_field(req, "base_commit")
    )

    arch = str(req_field(req, "arch") or "arm64").strip() or "arm64"
    cross = str(req_field(req, "cross_compile") or "").strip()
    targets_raw = str(req_field(req, "build_targets") or "dtbs").strip()
    build_targets = targets_raw.split()

    schema_choice = str(req_field(req, "schema_check") or "").strip()
    schema_check_enabled = not schema_choice.startswith("skip")

    dt_schema_raw = str(req_field(req, "dt_schema_files") or "").strip()
    dt_schema_files = dt_schema_raw.split()

    extra_raw = str(req_field(req, "extra_post_cmds") or "").strip()
    extra_post_cmds = [
        ln.strip() for ln in extra_raw.splitlines() if ln.strip()
    ]

    repro_raw = str(req_field(req, "repro_cmd") or "").strip()
    repro_cmd = [ln.strip() for ln in repro_raw.splitlines() if ln.strip()]

    agent_patch_files = list(patch_files)
    remote_host = ""
    remote_workdir = ""
    remote_ssh_command = ""
    if remote:
        remote_host = str(req_field(req, "remote_host") or "").strip()
        remote_ssh_command = str(
            req_field(req, "remote_ssh_command") or ""
        ).strip()
        workdir_raw = str(
            req_field(req, "remote_workdir")
            or "~/.metainfer-vps-wt"
        ).strip()
        remote_workdir = _expand_remote_workdir(transport, workdir_raw)

    return {
        "schema_version": _SCHEMA_VERSION,
        "remote_mode": "ssh" if remote else "local",
        "remote_host": remote_host,
        "remote_ssh_command": remote_ssh_command,
        "remote_workdir": remote_workdir,
        "patch_series_path": series_path,
        # gate-side patch paths (remote originals in ssh mode)
        "patch_files": [str(p) for p in patch_files],
        # agent-side patch paths (local copies in ssh mode)
        "agent_patch_files": [str(p) for p in agent_patch_files],
        "kernel_source": kernel_source,
        "base_commit": base_commit,
        "arch": arch,
        "cross_compile": cross,
        "build_targets": build_targets,
        "schema_check_enabled": schema_check_enabled,
        "dt_schema_files": dt_schema_files,
        "extra_post_cmds": extra_post_cmds,
        # Empty list = the B phase derives a reproducer; the D review
        # gate then explicitly confirms it tests the claimed problem.
        "frozen_repro_cmd": repro_cmd,
        "max_iterations": req_field_int(req, "max_iterations", default=5) or 5,
    }


def freeze_contract(req: Dict[str, Any], state_dir: Path,
                    transport: Optional[Any] = None) -> Dict[str, Any]:
    """Resolve once, persist to state_dir, reuse the snapshot on restarts.

    The snapshot on disk is the authority: a restart never re-resolves
    against the (possibly moved) filesystem, so the verification stays
    pinned to what was recorded when the task was created.

    In ssh mode the resolution needs the transport (remote path checks
    + series fetch); a RESTART reuses the frozen snapshot and therefore
    needs no connection at all.
    """
    path = state_dir / RESOLVED_CONTRACT_FILE
    if path.exists():
        try:
            frozen = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(frozen, dict) and frozen.get("schema_version") == _SCHEMA_VERSION:
                return frozen
        except (OSError, ValueError):
            pass  # fall through and re-freeze
    transport = transport or _req_transport(req)
    contract = resolve_contract(req, transport)
    if contract["remote_mode"] == "ssh":
        # agent-readable copies require the transport before the freeze
        contract["agent_patch_files"] = [
            str(p) for p in
            _fetch_series_locally(transport, contract["patch_files"],
                                  state_dir)
        ]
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
