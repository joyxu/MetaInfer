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
                      touch must be identical to base (hash inventory)
* ``C6_claim``      — the claimed problem FAILS on base and PASSES on
                      patched

Remote mode: every command goes through the transport
(:mod:`.transport`) — :class:`LocalTransport` by default,
:class:`SshTransport` when the contract says ``remote_mode=ssh``.  All
evidence (command output, parsed reports) is captured through the
transport and written to the LOCAL logs dir, so the review and
attribution agents always read local files.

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
import re
import time
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Optional

from .transport import (
    CmdResult,
    LocalTransport,
    build_transport,
)

STAGES = ["C1_apply", "C2_build", "C3_schema", "C4_extra", "C5_regression", "C6_claim"]

APPLY_TIMEOUT_S = 300
BUILD_TIMEOUT_S = 3600
SCHEMA_TIMEOUT_S = 3600
EXTRA_TIMEOUT_S = 1800
REPRO_TIMEOUT_S = 1800
WORKTREE_TIMEOUT_S = 900
HISTORY_TIMEOUT_S = 300

# Markers that mean "dtbs_check could not run because dtschema is not
# installed", as opposed to "dtbs_check ran and reported violations".
_DTSCHEMA_MISSING_MARKERS = (
    "dtschema",          # "error: ... dtschema ...", bare name is enough
    "dt-validate",
    "Cannot find dt-schema",
    "dt_binding_check",
)

_SHA256_LINE = re.compile(r"^([0-9a-f]{64})\s\s(.*)$")


class GateInfraError(RuntimeError):
    """The gate ladder itself could not run (environment/infra fault)."""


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
        f"# cmd: {' '.join(result.cmd)}\n"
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
    worktrees are created under ``worktree_root`` — a LOCAL path in
    local mode, a REMOTE path in ssh mode — and re-created from the
    frozen base commit on every run.
    """

    def __init__(
        self,
        contract: Dict[str, Any],
        *,
        logs_dir: Path,
        worktree_root: Path,
        repro_script: Optional[Path] = None,
        jobs: Optional[int] = None,
        transport: Optional[Any] = None,
    ) -> None:
        self.c = contract
        self.logs_dir = Path(logs_dir)
        self.worktree_root = worktree_root
        self.repro_script = Path(repro_script) if repro_script else None
        self.jobs = jobs or (os.cpu_count() or 4)
        self.transport = transport or build_transport(contract)
        # Filled by _ensure_worktrees.
        self.wt_base: Optional[str] = None
        self.wt_patched: Optional[str] = None
        # Changed files, evidence of C1.
        self.changed_files: List[str] = []

    # ------------------------------------------------------------------ #
    # Command helper (transport-backed)
    # ------------------------------------------------------------------ #

    def _run(self, cmd: List[str], cwd: Path, timeout_s: int,
             env: Optional[Dict[str, str]] = None) -> CmdResult:
        return self.transport.run(cmd, cwd=cwd, timeout_s=timeout_s,
                                  env=env)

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
            "transport": "ssh" if getattr(self.transport, "remote", False)
                         else "local",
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
        """(Re-)create base and patched worktrees from the frozen commit.

        The worktrees live under ``worktree_root`` which may be a REMOTE
        path when the transport is SSH; cleanup therefore goes through
        the transport (``rm -rf``) instead of a local rmtree.
        """
        kernel = str(self.c["kernel_source"])
        commit = self.c["base_commit"]
        for name in ("base", "patched"):
            wt = f"{self.worktree_root}/{name}"
            self._run(["rm", "-rf", wt], Path(self.worktree_root),
                      WORKTREE_TIMEOUT_S)
        # Drop any stale worktree registrations for these paths.
        self._run(["git", "-C", kernel, "worktree", "prune"],
                  Path(kernel), WORKTREE_TIMEOUT_S)
        self.wt_base = self._add_worktree(kernel, commit, "base")
        self.wt_patched = self._add_worktree(kernel, commit, "patched")

    def _add_worktree(self, kernel: str, commit: str, name: str) -> str:
        wt = f"{self.worktree_root}/{name}"
        res = self._run(
            ["git", "-C", kernel, "worktree", "add", "--detach",
             "--no-checkout", wt, commit],
            Path(kernel), WORKTREE_TIMEOUT_S,
        )
        if res.rc != 0:
            raise GateInfraError(
                f"git worktree add {name} failed: {res.stderr.strip()}"
            )
        res = self._run(["git", "-C", wt, "checkout", commit], Path(wt),
                        WORKTREE_TIMEOUT_S)
        if res.rc != 0:
            self._run(["rm", "-rf", wt], Path(self.worktree_root),
                      WORKTREE_TIMEOUT_S)
            self._run(["git", "-C", kernel, "worktree", "prune"],
                      Path(kernel), WORKTREE_TIMEOUT_S)
            res = self._run(
                ["git", "-C", kernel, "worktree", "add", "--detach",
                 wt, commit],
                Path(kernel), WORKTREE_TIMEOUT_S,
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
        wt = self.wt_patched
        stage: Dict[str, Any] = {"id": "C1_apply", "name": "apply",
                                  "evidence_files": []}
        for pf in self.c["patch_files"]:
            res = self._run(
                ["git", "-C", wt, "apply", "--check", pf],
                Path(wt), APPLY_TIMEOUT_S,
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
        for pf in self.c["patch_files"]:
            res = self._run(
                ["git", "-C", wt, "apply", pf],
                Path(wt), APPLY_TIMEOUT_S,
            )
            if res.rc != 0:
                stage["evidence_files"].append(
                    _write_log(self.logs_dir,
                               f"gate-apply-{Path(pf).name}.log", res))
                stage.update(passed=False, failed_patch=str(pf),
                             summary="git apply --check passed but apply failed")
                return stage
        status = self._run(
            ["git", "-C", wt, "status", "--porcelain"],
            Path(wt), APPLY_TIMEOUT_S,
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
        # Archaeology material for the historian (essential in ssh mode,
        # where the kernel tree is not readable from the agent host):
        # the oneline history of the files this series touches.
        history = self._run(
            ["git", "-C", str(self.c["kernel_source"]), "log",
             "--oneline", "-n", "50", "--", *self.changed_files],
            Path(str(self.c["kernel_source"])), HISTORY_TIMEOUT_S,
        )
        stage["evidence_files"].append(
            _write_log(self.logs_dir, "gate-history.log", history))
        return stage

    def _build_one(self, wt: str, label: str) -> CmdResult:
        cmd = ["make", "-C", wt, f"-j{self.jobs}",
               *self.c.get("build_targets", ["dtbs"])]
        res = self._run(cmd, Path(wt), BUILD_TIMEOUT_S, env=self._make_env())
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

    def _run_schema(self, wt: str, label: str) -> CmdResult:
        cmd = ["make", "-C", wt, f"-j{self.jobs}", "dtbs_check"]
        schema_files = self.c.get("dt_schema_files") or []
        if schema_files:
            cmd.append(f"DT_SCHEMA_FILES={' '.join(schema_files)}")
        res = self._run(cmd, Path(wt), SCHEMA_TIMEOUT_S, env=self._make_env())
        _write_log(self.logs_dir, f"gate-schema-{label}.log", res)
        return res

    @staticmethod
    def _schema_violations(res: CmdResult) -> List[str]:
        """Extract normalized violation lines from dtbs_check output."""

        def norm(line: str) -> str:
            # Normalize the worktree path so base/patched outputs are
            # comparable: only the repo-relative part matters.
            if res.cwd:
                for marker in ("wt-base", "wt-patched", "base", "patched"):
                    idx = line.find(marker)
                    if idx >= 0:
                        line = line[idx + len(marker):].lstrip("/").lstrip()
                        break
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
                         reason="dtschema not installed on the gate host; "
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
            res = self._run(["bash", "-lc", raw], Path(self.wt_patched),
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

    # Directory-scoped inputs: a change here legitimately rebuilds dtbs
    # in the SAME directory or deeper (the dts Makefile for that vendor
    # dir, a co-located .dtsi, a header next to the board file).
    DTS_INPUT_EXTS = (".dts", ".dtsi", ".h", ".inc", ".overlay",
                      "Makefile", "makefile", ".mk")

    def _dtb_is_expected_change(self, dtb_rel: str) -> bool:
        """Is this dtb change explainable by the series' file set?

        Rules (deliberately conservative — hash-compare regression only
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
        dtb_dir = str(PurePosixPath(dtb_rel).parent)
        for c in changed:
            if not c.endswith(self.DTS_INPUT_EXTS):
                continue
            c_dir = str(PurePosixPath(c).parent)
            if c_dir == dtb_dir or c_dir.startswith(dtb_dir + "/"):
                return True
        return False

    def _dtb_inventory(self, wt: str) -> Dict[str, str]:
        """Map REPO-RELATIVE .dtb paths to content hashes.

        Runs ``find + sha256sum`` from the worktree ROOT through the
        transport, so keys line up with ``changed_files`` (also
        repo-relative, from ``git status --porcelain``) and everything
        works identically for local and ssh modes — the agent host never
        needs filesystem access to the gate host.
        """
        arch = self.c.get("arch", "arm64")
        probe = (
            f"find arch/{arch}/boot/dts -name '*.dtb' "
            f"-exec sha256sum {{}} + 2>/dev/null; true"
        )
        res = self._run(["bash", "-c", probe], Path(wt),
                        BUILD_TIMEOUT_S)
        out: Dict[str, str] = {}
        for line in res.stdout.splitlines():
            m = _SHA256_LINE.match(line.strip())
            if not m:
                continue
            digest, path = m.group(1), m.group(2).strip()
            rel = path[2:] if path.startswith("./") else path
            if rel:
                out[rel] = digest
        return out

    def _stage_regression(self) -> Dict[str, Any]:
        stage: Dict[str, Any] = {"id": "C5_regression", "name": "regression",
                                 "evidence_files": []}
        assert self.wt_base is not None and self.wt_patched is not None
        base_map = self._dtb_inventory(self.wt_base)
        patched_map = self._dtb_inventory(self.wt_patched)
        unexpected: List[str] = []
        identical = 0
        expected_changes: List[str] = []
        for rel, patched_hash in sorted(patched_map.items()):
            base_hash = base_map.get(rel)
            if base_hash is not None and base_hash == patched_hash:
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
        elif self.repro_script is not None and Path(self.repro_script).exists():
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

    def _run_repro_lines(self, lines: List[str], wt: str) -> CmdResult:
        env = self._make_env()
        # Run each line; overall rc = first failing line, else last rc.
        last: Optional[CmdResult] = None
        for raw in lines:
            last = self._run(["bash", "-lc", raw], Path(wt),
                             REPRO_TIMEOUT_S, env=env)
            if last.rc != 0:
                return last
        assert last is not None
        return last

    def _run_repro_script(self, script: Path, wt: str) -> CmdResult:
        # The script runs INSIDE the tree under test: its working
        # directory IS the tree being exercised, so relative paths can
        # never target the wrong tree.  The script body is piped through
        # the transport (``bash -s``), which works for both local and
        # ssh modes without any file staging.
        env = self._make_env()
        env["TREE_UNDER_TEST"] = str(wt)
        env["BASE_TREE"] = str(self.wt_base or wt)
        env["PATCHED_TREE"] = str(self.wt_patched or wt)
        body = Path(script).read_text(encoding="utf-8", errors="replace")
        return self.transport.run_stdin(["bash", "-s"], body, Path(wt),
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
