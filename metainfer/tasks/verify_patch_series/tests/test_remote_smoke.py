"""Real-SSH remote-mode smoke test (env-gated).

Set ``METAINFER_VPS_SSH_CMD`` to a full ssh command prefix to enable::

    METAINFER_VPS_SSH_CMD="sshpass -p '…' ssh -F /dev/null \\
        -o StrictHostKeyChecking=no xuwei@192.168.90.48" \\
    python -m pytest metainfer/tasks/verify_patch_series/tests/test_remote_smoke.py -q

The test then, ON THE REMOTE HOST: builds the tiny kernel fixture,
resolves the contract (remote path validation), runs the full six-gate
ladder (remote worktrees, remote make, hash inventory, repro via ssh
stdin), and finally drives the whole A→F pipeline with mocked agents on
top of the REAL remote oracle — asserting a ``verified`` verdict with a
local evidence chain.

Without the env var the test is skipped (no network, no credentials).
"""

from __future__ import annotations

import json
import os
import shlex
import time
from pathlib import Path

import pytest

from metainfer.orchestrator.state import StateStore
from metainfer.testing import MockAgentManager

from metainfer.tasks.verify_patch_series.orchestrator.contract import (
    freeze_contract,
)
from metainfer.tasks.verify_patch_series.orchestrator.oracles.gates import (
    GateRunner,
    compute_verdict,
)
from metainfer.tasks.verify_patch_series.orchestrator.oracles.transport import (
    SshTransport,
)
from metainfer.tasks.verify_patch_series.orchestrator.pipeline import (
    OrchestratorConfig,
    Pipeline,
)
from ._helpers import (
    REPRO_SCRIPT,
    remote_fixture_script,
)

pytestmark = pytest.mark.skipif(
    not os.environ.get("METAINFER_VPS_SSH_CMD"),
    reason="set METAINFER_VPS_SSH_CMD to a full ssh command prefix to run",
)


def _remote_root() -> str:
    return os.environ.get(
        "METAINFER_VPS_REMOTE_ROOT",
        f"/tmp/metainfer-vps-smoke-{int(time.time())}",
    )


@pytest.fixture()
def remote_env(tmp_path: Path):
    """Remote fixture + frozen ssh-mode contract; cleans up remotely."""
    prefix = shlex.split(os.environ["METAINFER_VPS_SSH_CMD"])
    transport = SshTransport(prefix)
    root = _remote_root()

    setup = transport.run_stdin(
        ["bash", "-s", root], remote_fixture_script(root), "/",
        timeout_s=120,
    )
    assert setup.rc == 0, f"remote fixture setup failed:\n{setup.stderr}"

    base_res = transport.run(["cat", f"{root}/base_commit"], Path("/"), 30)
    assert base_res.rc == 0 and base_res.stdout.strip()

    req = {
        "task_id": "remote-smoke-1",
        "task_type": "verify-patch-series",
        "created_at": 0.0,
        "patch_series_path": f"{root}/series",
        "kernel_source": f"{root}/kernel",
        "base_commit": base_res.stdout.strip().splitlines()[0],
        "arch": "arm64",
        "cross_compile": "",
        "build_targets": "dtbs",
        "schema_check": "skip",
        "remote_mode": "ssh",
        "remote_host": "",
        "remote_ssh_command": os.environ["METAINFER_VPS_SSH_CMD"],
        "remote_workdir": f"{root}/wt",
        "max_iterations": 3,
    }
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    (state_dir / "requirements.json").write_text(
        json.dumps(req, indent=2), encoding="utf-8",
    )
    contract = freeze_contract(req, state_dir, transport)
    assert contract["remote_mode"] == "ssh"
    # agent-side copies fetched from the remote
    assert contract["agent_patch_files"], "series must be fetched locally"
    local_series = Path(contract["agent_patch_files"][0])
    assert local_series.is_file()
    assert "board-b" in local_series.read_text(encoding="utf-8")

    try:
        yield {"root": root, "contract": contract,
               "state_dir": state_dir, "transport": transport}
    finally:
        transport.run(["rm", "-rf", root], Path("/"), 60)


def test_remote_full_ladder(remote_env, tmp_path: Path):
    env = remote_env
    contract = env["contract"]
    repro = tmp_path / "repro.sh"
    repro.write_text(REPRO_SCRIPT, encoding="utf-8")

    runner = GateRunner(
        contract,
        logs_dir=tmp_path / "logs",
        worktree_root=Path(contract["remote_workdir"]),
        repro_script=repro,
    )
    report = runner.run()

    assert report["transport"] == "ssh"
    by_id = {s["id"]: s for s in report["stages"]}
    assert by_id["C1_apply"]["passed"] is True
    assert by_id["C1_apply"]["changed_files"] == [
        "arch/arm64/boot/dts/Makefile",
        "arch/arm64/boot/dts/board-b.dts",
    ]
    assert by_id["C2_build"]["passed"] is True
    assert by_id["C5_regression"]["identical_count"] == 2
    assert by_id["C5_regression"]["unexpected_changes"] == []
    assert by_id["C6_claim"]["base_rc"] != 0
    assert by_id["C6_claim"]["patched_rc"] == 0
    assert report["passed"] is True
    assert compute_verdict(report, "PASS")["overall"] == "verified"

    # the whole evidence chain lives on the LOCAL side
    logs = tmp_path / "logs"
    for name in ("gate-apply-status.log", "gate-build-base.log",
                 "gate-build-patched.log", "gate-history.log",
                 "repro-base.log", "repro-patched.log",
                 "oracle-report.json"):
        assert (logs / name).is_file(), f"missing local evidence: {name}"


def _remote_agent_writer():
    """Mock agent that cites LOCAL evidence paths (remote mode)."""

    def respond(spec) -> str:
        wd = Path(spec.workdir)
        logs = Path(spec.log_dir)
        role = spec.role
        if role == "planner":
            manifest = {
                "patches": [{
                    "file": "0001-add-board-b.patch",
                    "subject": "arm64: dts: add board-b",
                    "claimed_problem": "board-b.dts is missing from the "
                                       "arm64 dts Makefile.",
                    "affected_files": ["arch/arm64/boot/dts/Makefile"],
                    "checks": ["build dtbs", "repro file existence"],
                }],
            }
            (wd / "plan.md").write_text("# Plan\n\n## Matrix\n",
                                        encoding="utf-8")
            (wd / "plan_manifest.json").write_text(
                json.dumps(manifest, indent=2), encoding="utf-8")
        elif role == "repro_engineer":
            (wd / "repro").mkdir(exist_ok=True)
            (wd / "repro" / "run.sh").write_text(REPRO_SCRIPT,
                                                 encoding="utf-8")
            (wd / "claim-matrix.md").write_text("# m\n", encoding="utf-8")
        elif role == "reviewer":
            (wd / "review.md").write_text(
                "## Review\n\nVerdict: NEEDS_FIX\n\nchecked.\n\n"
                "Verdict: PASS\n",
                encoding="utf-8",
            )
        elif role == "historian":
            (wd / "attribution.md").write_text(
                "## Problem origin\n\nThe board was never added.\n\n"
                "## Evidence\n"
                f"- `{logs}/gate-history.log` — history of touched files\n"
                f"- `{logs}/oracle-report.json` — gate outcomes\n"
                "- commit 0123456789ab — placeholder base sha\n",
                encoding="utf-8",
            )
        elif role == "reporter":
            (wd / "verify-report.md").write_text(
                "# Verification report\n", encoding="utf-8")
        return "ok"

    return respond


def test_remote_full_pipeline(remote_env, tmp_path: Path):
    """Whole A→F loop over the REAL remote oracle, agents mocked."""
    env = remote_env
    contract = env["contract"]
    state_dir = env["state_dir"]
    workspace_dir = tmp_path / "workspace"
    workspace_dir.mkdir()

    store = StateStore(state_dir)
    store.init_or_resume("remote-smoke-1")

    req = json.loads(
        (state_dir / "requirements.json").read_text(encoding="utf-8")
    )
    runtime_req = dict(req)
    runtime_req["contract"] = contract

    cfg = OrchestratorConfig(
        workdir=state_dir,
        repo_root=Path(__file__).resolve().parents[3],
        notebooks_dir=Path(__file__).resolve().parents[1] / "notebooks",
        iterations_root=workspace_dir,
        logs_root=state_dir / "logs",
        state_dir=state_dir,
        max_iterations=3,
    )
    pipeline = Pipeline(runtime_req, store, cfg,
                        MockAgentManager(response_fn=_remote_agent_writer()))
    pipeline.run()

    run = store.load_run()
    assert run.final_status == "success"
    iterations = store.load_all_iterations()
    assert len(iterations) == 1
    assert iterations[0]["verdict"]["overall"] == "verified"
    assert (workspace_dir / "001" / "verdict.json").is_file()
    stable = json.loads(
        (state_dir / "stable_verdict.json").read_text(encoding="utf-8")
    )
    assert stable["verdict"]["overall"] == "verified"
