"""Contract resolution for verify-patch-series.

"Contract first": before A_plan can run, the raw form answers are
compiled into a frozen :func:`resolve_contract` snapshot written to
``<state_dir>/resolved_contract.json``.  Restarts reuse the frozen
snapshot; editing requirements.json underneath a live run is a human
decision (see README: contract failures are human-gated).

The contract deliberately contains ONLY facts that the oracle needs to
run the six gates.  Anything the agents are free to reconsider (plans,
reproducers, diagnoses) lives in iteration directories instead.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
from typing import Any, Dict, List, Optional

from metainfer.orchestrator.requirements import (
    req_field,
    req_field_int,
)

RESOLVED_CONTRACT_FILE = "resolved_contract.json"

_SCHEMA_VERSION = 1


class ContractError(ValueError):
    """A frozen requirement is missing, malformed, or not actionable."""

    def __init__(self, field: str, message: str) -> None:
        super().__init__(f"{field}: {message}")
        self.field = field


def _resolve_base_commit(kernel_source: Path, requested: Optional[str]) -> str:
    """Resolve the frozen base to a full commit sha.

    ``requested`` may be empty (→ HEAD), a ref, or a sha.  The resolution
    happens once here so every later oracle run is pinned to the exact
    commit, immune to the tree's HEAD moving.
    """
    ref = requested or "HEAD"
    try:
        out = subprocess.run(
            ["git", "-C", str(kernel_source), "rev-parse", "--verify", f"{ref}^{{commit}}"],
            capture_output=True, text=True, timeout=60,
            check=True,
        )
    except (subprocess.SubprocessError, OSError) as exc:
        raise ContractError(
            "base_commit",
            f"cannot resolve {ref!r} in {kernel_source} ({exc})",
        ) from exc
    return out.stdout.strip()


def _collect_patch_files(patch_series_path: Path) -> List[Path]:
    """Enumerate the ordered patch files for the apply gate.

    Accepts a single .patch/.mbox file, or a directory whose *.patch
    files sort lexically (git's natural ordering: 0001-..., 0002-...).
    """
    if patch_series_path.is_file():
        return [patch_series_path]
    if patch_series_path.is_dir():
        files = sorted(
            p for p in patch_series_path.glob("*.patch") if p.is_file()
        )
        if not files:
            raise ContractError(
                "patch_series_path",
                f"directory {patch_series_path} contains no *.patch files",
            )
        return files
    raise ContractError(
        "patch_series_path",
        f"{patch_series_path} is neither a file nor a directory",
    )


def resolve_contract(req: Dict[str, Any]) -> Dict[str, Any]:
    """Compile the flat form answers into the frozen gate contract."""
    series_raw = req_field(req, "patch_series_path")
    if not series_raw:
        raise ContractError("patch_series_path", "required field is empty")
    series_path = Path(str(series_raw)).expanduser()
    if not series_path.exists():
        raise ContractError(
            "patch_series_path", f"{series_path} does not exist on this host"
        )
    patch_files = _collect_patch_files(series_path)

    kernel_raw = req_field(req, "kernel_source")
    if not kernel_raw:
        raise ContractError("kernel_source", "required field is empty")
    kernel_source = Path(str(kernel_raw)).expanduser()
    if not (kernel_source / ".git").exists() and not subprocess.run(
        ["git", "-C", str(kernel_source), "rev-parse", "--git-dir"],
        capture_output=True, timeout=60,
    ).returncode == 0:
        raise ContractError(
            "kernel_source", f"{kernel_source} is not a git work tree"
        )

    base_commit = _resolve_base_commit(
        kernel_source, req_field(req, "base_commit")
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

    return {
        "schema_version": _SCHEMA_VERSION,
        "patch_series_path": str(series_path),
        "patch_files": [str(p) for p in patch_files],
        "kernel_source": str(kernel_source),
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


def freeze_contract(req: Dict[str, Any], state_dir: Path) -> Dict[str, Any]:
    """Resolve once, persist to state_dir, reuse the snapshot on restarts.

    The snapshot on disk is the authority: a restart never re-resolves
    against the (possibly moved) filesystem, so the verification stays
    pinned to what was recorded when the task was created.
    """
    path = state_dir / RESOLVED_CONTRACT_FILE
    if path.exists():
        try:
            frozen = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(frozen, dict) and frozen.get("schema_version") == _SCHEMA_VERSION:
                return frozen
        except (OSError, ValueError):
            pass  # fall through and re-freeze
    contract = resolve_contract(req)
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
