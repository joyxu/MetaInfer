"""Immutable gate ladder for verify-patch-series.

The oracle is the sole producer of verification evidence.  Agents never
run gates: every stage below re-creates its worktrees from the frozen
base commit, so any tampering with intermediate state is erased by
construction and every re-run is reproducible.

Six stages, cheap-first (see form.yaml for the axes):

* ``C1_apply``      — the series applies cleanly onto base (git apply)
* ``C2_build``      — base AND patched trees build the frozen targets
* ``C3_schema``     — make dtbs_check (advisory-skip when dtschema is
                      unavailable; violations are COMPARED vs base)
* ``C4_extra``      — frozen post-check commands pass on the patched tree
* ``C5_regression`` — build artifacts for boards the series does NOT
                      touch must be byte-identical to base
* ``C6_claim``      — the claimed problem FAILS on base and PASSES on
                      patched

Outputs (written under ``logs_dir``):

* ``oracle-stages.json``  — progressive stage record (overwritten per stage)
* ``oracle-report.json``  — final report consumed by D_review / F_report
* ``gate-*.log``           — raw command evidence per stage

Class ``GateInfraError`` separates "the gate could not run" (broken base
tree, missing tool, dead environment) from "the gate ran and the patch
failed it".  Only the former may trigger a C_debug retry; the latter is
a legitimate finding that flows to the review gate as evidence.
"""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

STAGES = ["C1_apply", "C2_build", "C3_schema", "C4_extra", "C5_regression", "C6_claim"]

APPLY_TIMEOUT_S = 300
BUILD_TIMEOUT_S = 3600
SCHEMA_TIMEOUT_S = 3600
EXTRA_TIMEOUT_S = 1800
REPRO_TIMEOUT_S = 1800

# Markers that mean "dtbs_check could not run because dtschema is not
# installed", as opposed to "dtbs_check ran and reported violations".
_DTSCHEMA_MISSING_MARKERS = (
    "dtschema",          # "error: ... dtschema ...", bare name is enough
    "dt-validate",
    "Cannot find dt-schema",
    "dt_binding_check",
)


class GateInfraError(RuntimeError):
    """The gate ladder itself could not run (environment/infra fault)."""


@dataclass
class CmdResult:
    rc: int
    stdout: str
    stderr: str
    cmd: List[str]
    cwd: Optional[Path] = None


def _run_cmd(
    cmd: List[str],
    cwd: Path,
    timeout_s: int,
    env: Optional[Dict[str, str]] = None,
) -> CmdResult:
    """Run one command, capture everything. Never raises on rc != 0."""
    merged = dict(os.environ)
    if env:
        merged.update(env)
    try:
        proc = subprocess.run(
            cmd, cwd=str(cwd), capture_output=True, text=True,
            timeout=timeout_s, env=merged,
        )
        return CmdResult(proc.returncode, proc.stdout, proc.stderr, cmd, cwd)
    except subprocess.TimeoutExpired as exc:
        return CmdResult(124, exc.stdout or "", exc.stderr or "", cmd, cwd)
    except OSError as exc:
        return CmdResult(127, "", str(exc), cmd, cwd)


def _atomic_write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _write_log(logs_dir: Path, name: str, result: CmdResult) -> str:
    """Persist raw command evidence; return the file name."""
    logs_dir.mkdir(parents=True, exist_ok=True)
    path = logs_dir / name
    header = (
        f"# cmd: {shlex.join(result.cmd)}\n"
        f"# cwd: {result.cwd}\n"
        f"# rc: {result.rc}\n"
    )
    path.write_text(
        header + "\n--- stdout ---\n" + result.stdout
        + "\n--- stderr ---\n" + result.stderr,
        encoding="utf-8",
    )
    return name


class GateRunner:
    """Executes the six-gate ladder for one iteration.

    ``contract`` is the frozen contract (see :mod:`..contract`).  All
    worktrees are created under ``worktree_root`` (inside state_dir, out
    of agents' reach) and re-created from the frozen base commit on
    every run.
    """

    def __init__(
        self,
        contract: Dict[str, Any],
        *,
        logs_dir: Path,
        worktree_root: Path,
        repro_script: Optional[Path] = None,
        jobs: Optional[int] = None,
    ) -> None:
        self.c = contract
        self.logs_dir = Path(logs_dir)
        self.wt_root = Path(worktree_root)
        self.repro_script = Path(repro_script) if repro_script else None
        self.jobs = jobs or (os.cpu_count() or 4)
        # Filled by _ensure_worktrees.
        self.wt_base: Optional[Path] = None
        self.wt_patched: Optional[Path] = None
        # Changed files, evidence of C1.
        self.changed_files: List[str] = []

    # ------------------------------------------------------------------ #
    # Public entry
    # ------------------------------------------------------------------ #

    def run(self) -> Dict[str, Any]:
        """Run all stages; return the oracle report dict.

        Raises :class:`GateInfraError` when the ladder could not run at
        all (bad base tree, git failure).  Gate FAILURES do not raise —
        they are findings recorded in the report.
        """
        started = time.time()
        stages: List[Dict[str, Any]] = []
        report: Dict[str, Any] = {
            "schema_version": 1,
            "started_at": started,
            "contract_base_commit": self.c.get("base_commit"),
            "stages": stages,
        }

        def record(stage: Dict[str, Any]) -> None:
            stages.append(stage)
            _atomic_write_json(
                self.logs_dir / "oracle-stages.json",
                {"full_oracle_completed": False, "stages": stages},
            )

        try:
            self._ensure_worktrees()
            record(self._stage_apply())
            record(self._stage_build())
            record(self._stage_schema())
            record(self._stage_extra())
            record(self._stage_regression())
            record(self._stage_claim())
        finally:
            report["stages"] = stages
            report["passed"] = all(
                s.get("passed") is True or s.get("skipped") is True
                for s in stages
            )
            report["duration_s"] = time.time() - started
            report["full_oracle_completed"] = True
            _atomic_write_json(self.logs_dir / "oracle-report.json", report)
        return report

    # ------------------------------------------------------------------ #
    # Worktrees
    # ------------------------------------------------------------------ #

    def _ensure_worktrees(self) -> None:
        """(Re-)create base and patched worktrees from the frozen commit."""
        kernel = Path(self.c["kernel_source"])
        commit = self.c["base_commit"]
        for name in ("base", "patched"):
            wt = self.wt_root / name
            if wt.exists():
                shutil.rmtree(wt, ignore_errors=True)
        # Drop any stale worktree registrations for these paths.
        _run_cmd(["git", "-C", str(kernel), "worktree", "prune"],
                 kernel, 60)
        self.wt_base = self._add_worktree(kernel, commit, "base")
        self.wt_patched = self._add_worktree(kernel, commit, "patched")

    def _add_worktree(self, kernel: Path, commit: str, name: str) -> Path:
        assert self.wt_base is not None or name == "base"
        wt = self.wt_root / name
        self.wt_root.mkdir(parents=True, exist_ok=True)
        res = _run_cmd(
            ["git", "-C", str(kernel), "worktree", "add", "--detach",
             "--no-checkout", str(wt), commit],
            kernel, 600,
        )
        if res.rc != 0:
            raise GateInfraError(
                f"git worktree add {name} failed: {res.stderr.strip()}"
            )
        # A bare --no-checkout then checkout keeps large trees lazy where
        # supported; fall back to a normal add when the fast path fails.
        res = _run_cmd(["git", "-C", str(wt), "checkout", commit], wt, 600)
        if res.rc != 0:
            shutil.rmtree(wt, ignore_errors=True)
            _run_cmd(["git", "-C", str(kernel), "worktree", "prune"], kernel, 60)
            res = _run_cmd(
                ["git", "-C", str(kernel), "worktree", "add", "--detach",
                 str(wt), commit],
                kernel, 600,
            )
            if res.rc != 0:
                raise GateInfraError(
                    f"git worktree add {name} failed: {res.stderr.strip()}"
                )
        return wt

    # ------------------------------------------------------------------ #
    # Stages
    # ------------------------------------------------------------------ #

    def _make_env(self) -> Dict[str, str]:
        env: Dict[str, str] = {"ARCH": self.c.get("arch", "arm64")}
        if self.c.get("cross_compile"):
            env["CROSS_COMPILE"] = self.c["cross_compile"]
        return env

    def _stage_apply(self) -> Dict[str, Any]:
        assert self.wt_patched is not None
        stage: Dict[str, Any] = {"id": "C1_apply", "name": "apply",
                                  "evidence_files": []}
        for pf in self.c["patch_files"]:
            res = _run_cmd(
                ["git", "-C", str(self.wt_patched), "apply", "--check",
                 str(Path(pf))],
                self.wt_patched, APPLY_TIMEOUT_S,
            )
            if res.rc != 0:
                stage["evidence_files"].append(
                    _write_log(self.logs_dir,
                               f"gate-apply-{Path(pf).name}.log", res))
                stage.update(
                    passed=False,
                    failed_patch=str(pf),
                    summary=f"series does not apply on frozen base "
                            f"({Path(pf).name})",
                )
                return stage
        # Apply for real and record the changed file set.
        for pf in self.c["patch_files"]:
            res = _run_cmd(
                ["git", "-C", str(self.wt_patched), "apply", str(Path(pf))],
                self.wt_patched, APPLY_TIMEOUT_S,
            )
            if res.rc != 0:
                stage["evidence_files"].append(
                    _write_log(self.logs_dir,
                               f"gate-apply-{Path(pf).name}.log", res))
                stage.update(passed=False, failed_patch=str(pf),
                             summary="git apply --check passed but apply failed")
                return stage
        status = _run_cmd(
            ["git", "-C", str(self.wt_patched), "status", "--porcelain"],
            self.wt_patched, APPLY_TIMEOUT_S,
        )
        changed = []
        for line in status.stdout.splitlines():
            path = line[3:].strip().strip('"')
            if path:
                changed.append(path)
        self.changed_files = sorted(changed)
        stage.update(
            passed=True,
            changed_files=self.changed_files,
            summary=f"{len(self.c['patch_files'])} patch file(s) applied; "
                    f"{len(self.changed_files)} file(s) changed",
        )
        stage["evidence_files"].append(
            _write_log(self.logs_dir, "gate-apply-status.log", status))
        return stage

    def _build_one(self, wt: Path, label: str) -> CmdResult:
        assert wt is not None
        cmd = ["make", "-C", str(wt), f"-j{self.jobs}",
               *self.c.get("build_targets", ["dtbs"])]
        res = _run_cmd(cmd, wt, BUILD_TIMEOUT_S, env=self._make_env())
        _write_log(self.logs_dir, f"gate-build-{label}.log", res)
        return res

    def _stage_build(self) -> Dict[str, Any]:
        assert self.wt_base is not None and self.wt_patched is not None
        stage: Dict[str, Any] = {"id": "C2_build", "name": "build",
                                 "evidence_files": [
                                     f"gate-build-{l}.log"
                                     for l in ("base", "patched")]}
        base_res = self._build_one(self.wt_base, "base")
        if base_res.rc != 0:
            # BASE failing to build is an infra fault, not a finding: the
            # frozen base must be buildable for any comparison to mean
            # anything.  The pipeline routes this to C_debug.
            raise GateInfraError(
                "frozen BASE tree does not build; see gate-build-base.log"
            )
        patched_res = self._build_one(self.wt_patched, "patched")
        stage["passed"] = patched_res.rc == 0
        stage["summary"] = (
            f"patched build rc={patched_res.rc} "
            f"({'ok' if patched_res.rc == 0 else 'FAILED'})"
        )
        return stage

    def _run_schema(self, wt: Path, label: str) -> CmdResult:
        cmd = ["make", "-C", str(wt), f"-j{self.jobs}", "dtbs_check"]
        schema_files = self.c.get("dt_schema_files") or []
        if schema_files:
            cmd.append(f"DT_SCHEMA_FILES={' '.join(schema_files)}")
        res = _run_cmd(cmd, wt, SCHEMA_TIMEOUT_S, env=self._make_env())
        _write_log(self.logs_dir, f"gate-schema-{label}.log", res)
        return res

    @staticmethod
    def _schema_violations(res: CmdResult) -> List[str]:
        """Extract normalized violation lines from dtbs_check output."""

        def norm(line: str) -> str:
            # Normalize the worktree path so base/patched outputs are
            # comparable: only the repo-relative part matters.
            if res.cwd and res.cwd.name in line:
                idx = line.find(res.cwd.name)
                if idx >= 0:
                    line = line[idx + len(res.cwd.name) + 1:]
            return " ".join(line.split())

        out: List[str] = []
        for line in (res.stdout + res.stderr).splitlines():
            low = line.lower()
            if ("warning:" in low or "error:" in low
                    or "unevaluated" in low or "failed to match" in low):
                out.append(norm(line))
        return sorted(set(out))

    @staticmethod
    def _dtschema_missing(res: CmdResult) -> bool:
        blob = (res.stdout + res.stderr).lower()
        # make prints guidance mentioning these markers when the python
        # dtschema package is absent. "dtschema" alone also appears in
        # normal guidance text, so require it near a missing/need word.
        if "dtschema" in blob or "dt-validate" in blob:
            for marker in ("not found", "not installed", "no module named",
                           "can't find", "cannot find", "install"):
                if marker in blob:
                    return True
        return False

    def _stage_schema(self) -> Dict[str, Any]:
        stage: Dict[str, Any] = {
            "id": "C3_schema", "name": "schema",
            "evidence_files": ["gate-schema-base.log", "gate-schema-patched.log"],
        }
        if not self.c.get("schema_check_enabled", True):
            stage.update(skipped=True, passed=True,
                         reason="schema gate disabled by contract")
            return stage
        assert self.wt_base is not None and self.wt_patched is not None
        base_res = self._run_schema(self.wt_base, "base")
        patched_res = self._run_schema(self.wt_patched, "patched")
        if self._dtschema_missing(base_res) and self._dtschema_missing(patched_res):
            stage.update(skipped=True, passed=True,
                         reason="dtschema not installed on this host; "
                                "contract allows advisory skip")
            return stage
        base_v = self._schema_violations(base_res)
        patched_v = self._schema_violations(patched_res)
        new_v = [v for v in patched_v if v not in set(base_v)]
        stage["violations_base"] = base_v
        stage["violations_patched"] = patched_v
        stage["new_violations"] = new_v
        stage["passed"] = len(new_v) == 0
        stage["summary"] = (
            f"{len(patched_v)} violation(s) on patched, "
            f"{len(new_v)} NEW vs base"
        )
        return stage

    def _stage_extra(self) -> Dict[str, Any]:
        stage: Dict[str, Any] = {"id": "C4_extra", "name": "function",
                                 "evidence_files": []}
        cmds = self.c.get("extra_post_cmds") or []
        assert self.wt_patched is not None
        if not cmds:
            stage.update(skipped=True, passed=True,
                         reason="no frozen post-check commands in contract")
            return stage
        failures: List[str] = []
        for i, raw in enumerate(cmds, 1):
            res = _run_cmd(["bash", "-lc", raw], self.wt_patched,
                           EXTRA_TIMEOUT_S, env=self._make_env())
            name = _write_log(self.logs_dir, f"gate-extra-{i}.log", res)
            stage["evidence_files"].append(name)
            if res.rc != 0:
                failures.append(raw)
        stage["passed"] = not failures
        stage["failed_cmds"] = failures
        stage["summary"] = (
            f"{len(cmds) - len(failures)}/{len(cmds)} post-check command(s) passed"
        )
        return stage

    def _dtb_map(self, wt: Path) -> Dict[str, Path]:
        """Map repo-relative .dtb paths to files under the worktree."""
        arch = self.c.get("arch", "arm64")
        dts_root = wt / "arch" / arch / "boot" / "dts"
        out: Dict[str, Path] = {}
        if not dts_root.is_dir():
            return out
        for p in dts_root.rglob("*.dtb"):
            out[str(p.relative_to(wt))] = p
        return out

    def _stage_regression(self) -> Dict[str, Any]:
        stage: Dict[str, Any] = {"id": "C5_regression", "name": "regression",
                                 "evidence_files": []}
        assert self.wt_base is not None and self.wt_patched is not None
        base_map = self._dtb_map(self.wt_base)
        patched_map = self._dtb_map(self.wt_patched)
        unexpected: List[str] = []
        identical = 0
        expected_changes: List[str] = []
        for rel, patched_file in sorted(patched_map.items()):
            base_file = base_map.get(rel)
            if base_file is not None and self._same_bytes(base_file, patched_file):
                identical += 1
                continue
            if self._dtb_is_expected_change(rel):
                expected_changes.append(rel)
            else:
                unexpected.append(f"{rel} (changed, no DTS source in series)")
        for rel in sorted(set(base_map) - set(patched_map)):
            unexpected.append(f"{rel} (missing in patched)")
        stage["unexpected_changes"] = unexpected
        stage["expected_changes"] = expected_changes
        stage["identical_count"] = identical
        stage["passed"] = not unexpected
        stage["summary"] = (
            f"{identical} artifact(s) identical; "
            f"{len(expected_changes)} expected change(s); "
            f"{len(unexpected)} unexpected change(s)"
        )
        return stage

    # Directory-scoped inputs: a change here legitimately rebuilds dtbs
    # in the SAME directory or deeper (the dts Makefile for that vendor
    # dir, a co-located .dtsi, a header next to the board file).
    DTS_INPUT_EXTS = (".dts", ".dtsi", ".h", ".inc", ".overlay",
                      "Makefile", "makefile", ".mk")

    def _dtb_is_expected_change(self, dtb_rel: str) -> bool:
        """Is this dtb change explainable by the series' file set?

        Rules (deliberately conservative — byte-compare regression only
        has bite for dts-tree-scoped series):

        * Any changed file OUTSIDE ``arch/<arch>/boot/dts`` (e.g. a
          dt-binding header in ``include/``) may rebuild every board:
          all dtb changes become expected, recorded as global inputs.
        * Otherwise a dtb is expected when its .dts source is in the
          series, or a directory-scoped DTS input (same dir or a
          descendant of the dtb's dir) is in the series.  A Makefile in
          a PARENT dir does not mark a sibling subdir's boards — the
          kernel's per-vendor Makefiles are the scoped rebuild trigger.
        """
        changed = self.changed_files
        dts_prefix = f"arch/{self.c.get('arch', 'arm64')}/boot/dts/"
        if not changed:
            return False
        if any(not c.startswith(dts_prefix) for c in changed):
            return True
        if dtb_rel[:-4] + ".dts" in changed:
            return True
        dtb_dir = str(Path(dtb_rel).parent)
        for c in changed:
            if not c.endswith(self.DTS_INPUT_EXTS):
                continue
            c_dir = str(Path(c).parent)
            if c_dir == dtb_dir or c_dir.startswith(dtb_dir + os.sep):
                return True
        return False

    @staticmethod
    def _same_bytes(a: Path, b: Path) -> bool:
        try:
            return a.read_bytes() == b.read_bytes()
        except OSError:
            return False

    def _stage_claim(self) -> Dict[str, Any]:
        """The claim gate: repro must FAIL on base and PASS on patched."""
        stage: Dict[str, Any] = {"id": "C6_claim", "name": "claim",
                                 "evidence_files": []}
        assert self.wt_base is not None and self.wt_patched is not None
        recipe = list(self.c.get("frozen_repro_cmd") or [])
        if recipe:
            base_res = self._run_repro_lines(recipe, self.wt_base)
            patched_res = self._run_repro_lines(recipe, self.wt_patched)
            origin = "contract"
        elif self.repro_script is not None and self.repro_script.exists():
            base_res = self._run_repro_script(self.repro_script, self.wt_base)
            patched_res = self._run_repro_script(self.repro_script, self.wt_patched)
            origin = "agent-derived"
        else:
            stage.update(
                passed=False,
                reason="no reproducer available: contract has no repro_cmd "
                       "and no agent repro script was produced",
            )
            return stage
        stage["repro_origin"] = origin
        stage["base_rc"] = base_res.rc
        stage["patched_rc"] = patched_res.rc
        stage["evidence_files"] = ["repro-base.log", "repro-patched.log"]
        _write_log(self.logs_dir, "repro-base.log", base_res)
        _write_log(self.logs_dir, "repro-patched.log", patched_res)
        base_failed = base_res.rc != 0
        patched_passed = patched_res.rc == 0
        stage["passed"] = base_failed and patched_passed
        if not base_failed:
            stage["summary"] = (
                "claim NOT reproduced: repro PASSES on the frozen base — "
                "either the claim is wrong or the reproducer does not test "
                "it (human decision required)"
            )
        elif not patched_passed:
            stage["summary"] = (
                "claim NOT solved: repro still FAILS on the patched tree"
            )
        else:
            stage["summary"] = "claim verified: fails on base, passes on patched"
        return stage

    def _run_repro_lines(self, lines: List[str], wt: Path) -> CmdResult:
        env = self._make_env()
        # Run each line; overall rc = first failing line, else last rc.
        last: Optional[CmdResult] = None
        for raw in lines:
            last = _run_cmd(["bash", "-lc", raw], wt, REPRO_TIMEOUT_S,
                            env=env)
            if last.rc != 0:
                return last
        assert last is not None
        return last

    def _run_repro_script(self, script: Path, wt: Path) -> CmdResult:
        # The script runs INSIDE the tree under test: its working
        # directory IS the tree being exercised, so relative paths can
        # never target the wrong tree. BASE_TREE / PATCHED_TREE are
        # exported as cross-reference only.
        env = self._make_env()
        env["TREE_UNDER_TEST"] = str(wt)
        env["BASE_TREE"] = str(self.wt_base or wt)
        env["PATCHED_TREE"] = str(self.wt_patched or wt)
        return _run_cmd(["bash", str(script.resolve())], wt,
                        REPRO_TIMEOUT_S, env=env)


# --------------------------------------------------------------------------- #
# Verdict computation — deterministic, never agent-authored
# --------------------------------------------------------------------------- #

def compute_verdict(
    oracle_report: Dict[str, Any],
    review_verdict: Optional[str],
) -> Dict[str, Any]:
    """Derive ``verdict.json`` from gate outcomes + review gate.

    The verdict is computed from machine evidence only — an agent's prose
    never becomes the verdict.  ``review_verdict`` participates solely as
    the pass/needs-fix of the evidence-chain gate.
    """
    stage_by_id = {s.get("id"): s for s in oracle_report.get("stages", [])}
    axes: Dict[str, str] = {}
    for axis, sid in (
        ("apply", "C1_apply"),
        ("build", "C2_build"),
        ("schema", "C3_schema"),
        ("function", "C4_extra"),
        ("regression", "C5_regression"),
        ("claim", "C6_claim"),
    ):
        st = stage_by_id.get(sid)
        if st is None:
            axes[axis] = "missing"
        elif st.get("skipped") is True:
            axes[axis] = "skipped"
        elif st.get("passed") is True:
            axes[axis] = "pass"
        else:
            axes[axis] = "fail"

    gates_pass = all(v in ("pass", "skipped") for v in axes.values())
    evidence_ok = review_verdict == "PASS"

    if gates_pass and evidence_ok:
        overall = "verified"
    elif not gates_pass and evidence_ok:
        overall = "rejected"
    else:
        overall = "inconclusive"

    return {
        "schema_version": 1,
        "axes": axes,
        "gates_pass": gates_pass,
        "evidence_chain_ok": evidence_ok,
        "overall": overall,
        "oracle_report_sha256": _sha256_json(oracle_report),
    }


def _sha256_json(data: Dict[str, Any]) -> str:
    blob = json.dumps(data, sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()
