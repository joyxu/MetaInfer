"""Shared fixtures: a tiny kernel-ish git repo + a real patch series.

Everything here is a real subprocess (git, make, bash) on a handful of
tiny files — small enough to stay fast, real enough to exercise the
oracle's worktree plumbing the way a kernel tree would.

Layout produced by :func:`make_kernel_repo`::

    <tmp>/kernel/                     the "kernel tree"
      Makefile                        fake `dtbs` target producing .dtb
      arch/arm64/boot/dts/
        Makefile                      dtb list (like the real dts Makefile)
        board-a.dts
    <tmp>/series/0001-add-board-b.patch   adds board-b.dts + Makefile entry
    <tmp>/workspaces/...              scratch dirs for state/workspace

The "problem the series claims to fix": board-b.dts does not exist in
base.  The reproducer checks for the file; base FAILS, patched PASSES.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

_ROOT_MAKEFILE = """\
all: dtbs

dtbs:
\t@find arch -name '*.dts' 2>/dev/null | while read f; do \\
\t\tcp "$$f" "$${f%.dts}.dtb"; \\
\tdone; true
.PHONY: all dtbs
"""

_DTS_MAKEFILE = """\
dtb-y += board-a.dtb
always := $(dtb-y)
"""

_BOARD_A = """\
/dts-v1/;
/ {
    model = "Test Board A";
    compatible = "test,board-a";
    #address-cells = <1>;
    #size-cells = <1>;
};
"""

_BOARD_C = """\
/dts-v1/;
/ {
    model = "Test Board C (vendor)";
    compatible = "test,board-c";
    #address-cells = <1>;
    #size-cells = <1>;
};
"""

_BOARD_B = """\
/dts-v1/;
/ {
    model = "Test Board B";
    compatible = "test,board-b";
    #address-cells = <1>;
    #size-cells = <1>;
};
"""

_DTS_MAKEFILE_PATCHED = """\
dtb-y += board-a.dtb
dtb-y += board-b.dtb
always := $(dtb-y)
"""

CLAIMED_PROBLEM = (
    "board-b.dts (and its dtb) is missing from the arm64 dts Makefile, "
    "so the board cannot be built."
)

REPRO_SCRIPT = """\
#!/bin/bash
# Reproducer: the claimed problem is that board-b.dts cannot be built.
# Runs inside the tree under test (cwd = the tree).
if [ ! -f "$PWD/arch/arm64/boot/dts/board-b.dts" ]; then
    echo "problem present: board-b.dts missing"
    exit 1
fi
exit 0
"""


def remote_fixture_script(root: str) -> str:
    """Bash script that builds the tiny kernel repo + series on a REMOTE
    host.  Mirrors :func:`make_kernel_repo` exactly (same file content,
    same commit structure) so remote-mode results equal local ones.

    Run it via ``transport.run_stdin(["bash", "-s"], script, "/")`` with
    the root path as $1.
    """
    return f"""set -eu
ROOT="$1"
rm -rf "$ROOT"
mkdir -p "$ROOT/kernel/arch/arm64/boot/dts/vendor" "$ROOT/series"
cd "$ROOT/kernel"
cat > Makefile <<'MK'
all: dtbs

dtbs:
\t@find arch -name "*.dts" 2>/dev/null | while read f; do cp "$$f" "$${{f%.dts}}.dtb"; done; true
.PHONY: all dtbs
MK
cat > arch/arm64/boot/dts/Makefile <<'MK'
dtb-y += board-a.dtb
always := $(dtb-y)
MK
cat > arch/arm64/boot/dts/board-a.dts <<'DTS'
{ _BOARD_A.rstrip() }
DTS
cat > arch/arm64/boot/dts/vendor/board-c.dts <<'DTS'
{ _BOARD_C.rstrip() }
DTS
git init -q -b main
git config user.email test@test
git config user.name Test
git add -A
git commit -q -m "base: board-a only"
git rev-parse HEAD > "$ROOT/base_commit"
cat > arch/arm64/boot/dts/board-b.dts <<'DTS'
{ _BOARD_B.rstrip() }
DTS
cat > arch/arm64/boot/dts/Makefile <<'MK'
dtb-y += board-a.dtb
dtb-y += board-b.dtb
always := $(dtb-y)
MK
git add -A
git diff --cached > "$ROOT/series/0001-add-board-b.patch"
git reset -q HEAD
git checkout -q -- .
rm -f arch/arm64/boot/dts/board-b.dts
test -s "$ROOT/series/0001-add-board-b.patch"
"""


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(cwd), *args],
        capture_output=True, text=True, timeout=60,
    )
    if proc.returncode != 0:
        raise AssertionError(f"git {args} failed: {proc.stderr}")
    return proc.stdout


def make_kernel_repo(tmp: Path) -> dict:
    """Create the tiny kernel repo + series; return paths dict."""
    kernel = tmp / "kernel"
    dts_dir = kernel / "arch" / "arm64" / "boot" / "dts"
    vendor_dir = dts_dir / "vendor"
    dts_dir.mkdir(parents=True)
    vendor_dir.mkdir(parents=True)
    (kernel / "Makefile").write_text(_ROOT_MAKEFILE, encoding="utf-8")
    (dts_dir / "Makefile").write_text(_DTS_MAKEFILE, encoding="utf-8")
    (dts_dir / "board-a.dts").write_text(_BOARD_A, encoding="utf-8")
    (vendor_dir / "board-c.dts").write_text(_BOARD_C, encoding="utf-8")

    _git(kernel, "init", "-q", "-b", "main")
    _git(kernel, "config", "user.email", "test@test")
    _git(kernel, "config", "user.name", "Test")
    _git(kernel, "add", "-A")
    _git(kernel, "commit", "-q", "-m", "base: board-a only")
    base_commit = _git(kernel, "rev-parse", "HEAD").strip()

    # Build the series on a throw-away branch, then reset back.
    (dts_dir / "board-b.dts").write_text(_BOARD_B, encoding="utf-8")
    (dts_dir / "Makefile").write_text(_DTS_MAKEFILE_PATCHED, encoding="utf-8")
    _git(kernel, "add", "-A")
    diff = _git(kernel, "diff", "--cached")
    _git(kernel, "reset", "-q", "HEAD")
    _git(kernel, "checkout", "-q", "--", ".")
    (dts_dir / "board-b.dts").unlink(missing_ok=True)

    series_dir = tmp / "series"
    series_dir.mkdir()
    patch = series_dir / "0001-add-board-b.patch"
    patch.write_text(diff, encoding="utf-8")

    return {
        "kernel": kernel,
        "series_dir": series_dir,
        "patch": patch,
        "base_commit": base_commit,
        "dts_dir": dts_dir,
    }


def make_requirements(fix: dict, task_id: str = "vps-1",
                      **overrides) -> dict:
    """Flat requirements.json payload (production shape: flat top level)."""
    req = {
        "task_id": task_id,
        "task_type": "verify-patch-series",
        "created_at": 0.0,
        "patch_series_path": str(fix["series_dir"]),
        "kernel_source": str(fix["kernel"]),
        "base_commit": fix["base_commit"],
        "arch": "arm64",
        "cross_compile": "",
        "build_targets": "dtbs",
        "schema_check": "skip",
        "max_iterations": 3,
        **overrides,
    }
    return req


def write_state_bundle(tmp: Path, req: dict) -> dict:
    """Create state_dir + workspace_dir; write requirements.json."""
    state_dir = tmp / "state"
    workspace_dir = tmp / "workspace"
    state_dir.mkdir(parents=True, exist_ok=True)
    workspace_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / "requirements.json").write_text(
        json.dumps(req, indent=2), encoding="utf-8"
    )
    return {"state_dir": state_dir, "workspace_dir": workspace_dir}


def agent_artifact_writer(fix: dict):
    """Build a MockAgentManager response_fn that writes each role's
    artifacts into the agent's workdir, then returns a short report text.

    This is the scripted "coding agent" of the tests: the pipeline
    treats it exactly like a real agent (files appear, result.success).
    """

    def respond(spec) -> str:
        wd = Path(spec.workdir)
        logs = Path(spec.log_dir)
        role = spec.role
        if role == "planner":
            manifest = {
                "patches": [{
                    "file": "0001-add-board-b.patch",
                    "subject": "arm64: dts: add board-b",
                    "claimed_problem": CLAIMED_PROBLEM,
                    "affected_files": [
                        "arch/arm64/boot/dts/Makefile",
                        "arch/arm64/boot/dts/board-b.dts",
                    ],
                    "checks": ["build dtbs", "repro file existence"],
                }],
                "risks": ["dtb not listed in Makefile"],
            }
            (wd / "plan.md").write_text(
                "# Plan\n\n## Verification matrix\n- apply/build/claim\n",
                encoding="utf-8",
            )
            (wd / "plan_manifest.json").write_text(
                json.dumps(manifest, indent=2), encoding="utf-8",
            )
            return "planned"
        if role == "repro_engineer":
            repro_dir = wd / "repro"
            repro_dir.mkdir(parents=True, exist_ok=True)
            (repro_dir / "run.sh").write_text(REPRO_SCRIPT, encoding="utf-8")
            (wd / "claim-matrix.md").write_text(
                "# Claim matrix\n- claim -> file existence check\n",
                encoding="utf-8",
            )
            return "repro ready"
        if role == "reviewer":
            review = (
                "## Review\nplaceholder first.\n\n"
                "Verdict: NEEDS_FIX\n"  # conservative placeholder line
                "\nChecked the evidence chain; all stages backed by logs.\n"
                "Verdict: PASS\n"
            )
            (wd / "review.md").write_text(review, encoding="utf-8")
            return "reviewed"
        if role == "historian":
            attribution = (
                "## Problem origin\n\n"
                "The base commit never shipped board-b.dts "
                f"(`{fix['base_commit'][:12]}`).\n\n"
                "## Evidence\n"
                f"- `{logs}/oracle-report.json` — gate outcomes\n"
                f"- `{fix['kernel']}/arch/arm64/boot/dts/Makefile` — the "
                "file the series extends\n"
                f"- commit {fix['base_commit']} introduced the base.\n"
            )
            (wd / "attribution.md").write_text(attribution, encoding="utf-8")
            return "attributed"
        if role == "reporter":
            (wd / "verify-report.md").write_text(
                "# Verification report\n\nSee verdict.json.\n",
                encoding="utf-8",
            )
            return "reported"
        if role == "c_debugger":
            (wd / "failure-diagnosis.md").write_text(
                "## Evidence\n- none needed\n", encoding="utf-8",
            )
            return "diagnosed"
        return "ok"

    return respond
