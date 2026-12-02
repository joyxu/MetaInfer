"""Immutable gate ladder for opt-cpu-infer.

The oracle owns every mechanical step of an optimization iteration:

* ``B0_baseline`` — measured ONCE from the untouched baseline build
  (perplexity + benchmark).  Self-calibrating: the ratchet floor is
  what the machine measured, never a number someone typed in.
* ``C1_worktree`` — a FRESH git worktree of the frozen source commit;
  the candidate never touches the baseline build.
* ``C2_build``  — candidate patch applied + cmake configured with the
  candidate flags + built.
* ``C3_correctness`` — perplexity of the candidate within a frozen
  tolerance of the baseline (numerically identical is NOT required:
  different optimization flags legitimately change rounding).
* ``E_perf`` — the frozen benchmark command against the candidate; the
  candidate is accepted only when correctness holds AND the primary
  metric beats baseline by the contract's minimum improvement.

All command output flows back through the transport and lands in the
LOCAL logs dir as evidence.  ``GateInfraError`` separates "could not
run" (bounded C_debug retry) from "ran and the candidate failed" (a
finding, recorded, iteration continues to review/analysis).
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from metainfer.orchestrator.transport import CmdResult, build_transport

from ..contract import BASELINE_FILE

WORKTREE_TIMEOUT_S = 900
BUILD_TIMEOUT_S = 3600
CORRECTNESS_TIMEOUT_S = 1800
BENCH_TIMEOUT_S = 1800
UPLOAD_TIMEOUT_S = 120

_PPL_RE = re.compile(r"PPL\D*([0-9]+(?:\.[0-9]+)?)")
_TS_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*(?:±|\+/-)")


class GateInfraError(RuntimeError):
    """The gate ladder itself could not run (environment/infra fault)."""


def _atomic_write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


_LOG_CAP_BYTES = 48 * 1024  # per stream head+tail cap


def _clip(text: str) -> str:
    """Cap a stream's size: keep head AND tail, mark the elided middle.
    A failed build can spray thousands of error lines — persisting the
    whole thing bloats the evidence dir and the agents' reading load."""
    cap = _LOG_CAP_BYTES
    if len(text.encode("utf-8", errors="replace")) <= 2 * cap:
        return text
    head = text[:cap]
    tail = text[-cap:]
    return (head
            + f"\n... [clipped {len(text) - 2 * cap} bytes: middle elided "
              f"by the evidence cap] ...\n"
            + tail)


def _write_log(logs_dir: Path, name: str, result: CmdResult) -> str:
    logs_dir.mkdir(parents=True, exist_ok=True)
    path = logs_dir / name
    header = (
        f"# cmd: {' '.join(result.cmd)}\n"
        f"# cwd: {result.cwd}\n"
        f"# rc: {result.rc}\n"
    )
    path.write_text(
        header + "\n--- stdout ---\n" + _clip(result.stdout)
        + "\n--- stderr ---\n" + _clip(result.stderr),
        encoding="utf-8",
    )
    return name


def _upload(transport: Any, local_path: Path, remote_path: str) -> None:
    """Copy a small local file to the gate host via bash stdin (works for
    both local and ssh transports — no scp dependency)."""
    body = Path(local_path).read_text(encoding="utf-8", errors="replace")
    res = transport.run_stdin(
        ["bash", "-c", f"cat > {remote_path}"], body, Path("/"),
        UPLOAD_TIMEOUT_S,
    )
    if res.rc != 0:
        raise GateInfraError(
            f"cannot upload {local_path.name} to {remote_path}: "
            f"{res.stderr.strip()[:200]}")


class OptGateRunner:
    """Runs baseline + candidate measurement for one optimization task."""

    def __init__(
        self,
        contract: Dict[str, Any],
        *,
        logs_dir: Path,
        state_dir: Path,
        jobs: Optional[int] = None,
        transport: Optional[Any] = None,
    ) -> None:
        import os
        self.c = contract
        self.logs_dir = Path(logs_dir)
        self.state_dir = Path(state_dir)
        self.jobs = jobs or (os.cpu_count() or 8)
        self.transport = transport or build_transport(contract)
        self._baseline: Optional[Dict[str, Any]] = None

    # ------------------------------------------------------------------ #
    # Command helpers
    # ------------------------------------------------------------------ #

    def _run(self, cmd: List[str], cwd: Path, timeout_s: int) -> CmdResult:
        return self.transport.run(cmd, cwd=cwd, timeout_s=timeout_s)

    def _resolve(self, template: str, bin_dir: str) -> str:
        return template.format(
            BIN=bin_dir,
            MODEL=self.c["model_path"],
            CORPUS=self.c["corpus_file"],
            THREADS=self.c["bench_threads"],
        )

    def _run_with_env(self, resolved_cmd: str, env_script: Optional[Path],
                      cwd: Path, timeout_s: int, log_name: str,
                      env_path_remote: Optional[str] = None) -> CmdResult:
        """Run a resolved command, optionally under the candidate's env.sh.

        The env is composed as a single bash script piped via stdin:
        ``source <env>; <cmd>`` — no quoting hazards, works for both
        local and ssh transports, and the composed script is echoed at
        the top of the evidence log.
        """
        script = ""
        if env_script is not None and Path(env_script).is_file():
            script += Path(env_script).read_text(
                encoding="utf-8", errors="replace").strip() + "\n"
        script += resolved_cmd + "\n"
        res = self.transport.run_stdin(["bash", "-s"], script, cwd,
                                       timeout_s)
        # Evidence: the composed script (env.sh included) goes into the
        # LOG so reviewers can see exactly what ran. The PARSEABLE
        # stdout stays pure — a contaminated stream once let a comment
        # line in env.sh ("... tg128 -9.01% (178.73±15.12 ...) ...")
        # shadow the real bench table for BOTH metrics.
        logged = CmdResult(res.rc,
                           f"# composed script (env + cmd):\n{script}\n"
                           + res.stdout,
                           res.stderr, res.cmd, res.cwd)
        _write_log(self.logs_dir, log_name, logged)
        return res

    # ------------------------------------------------------------------ #
    # Parsing
    # ------------------------------------------------------------------ #

    @staticmethod
    def _parse_ppl(text: str) -> Optional[float]:
        clean = [ln for ln in text.splitlines()
                 if not ln.lstrip().startswith("#")]
        matches = _PPL_RE.findall("\n".join(clean))
        if not matches:
            return None
        return float(matches[-1])

    @staticmethod
    def _parse_ts(text: str, test: str) -> Optional[float]:
        """Parse llama-bench's markdown table: the row for ``test`` and
        the number before the ± column.

        Hardened after a real incident: the composed-script echo used to
        precede the table in the parseable stream, and an env.sh COMMENT
        quoting a previous result ("... tg128 -9.01% (178.73±15.12) ...")
        was matched first for both metrics. Now: only markdown table rows
        count, comments are skipped, and the LAST match wins (the real
        table trails any preamble)."""
        matches = []
        for line in text.splitlines():
            if line.lstrip().startswith("#"):
                continue
            if "|" in line and test in line:
                m = _TS_RE.search(line)
                if m:
                    matches.append(float(m.group(1)))
        if matches:
            return matches[-1]
        return None

    # ------------------------------------------------------------------ #
    # Baseline (measured once, cached in state_dir)
    # ------------------------------------------------------------------ #

    def baseline(self) -> Dict[str, Any]:
        """Measure (or load) the frozen baseline: ppl + bench t/s."""
        cached = self.state_dir / BASELINE_FILE
        if cached.exists():
            try:
                data = json.loads(cached.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("ppl") is not None:
                    self._baseline = data
                    return data
            except (OSError, ValueError):
                pass
        base_bin = self.c["base_build_dir"].rstrip("/") + "/bin"
        stage: Dict[str, Any] = {"id": "B0_baseline", "evidence_files": []}

        corr = self._run_with_env(
            self._resolve(self.c["correctness_cmd"], base_bin),
            None, Path("/"), CORRECTNESS_TIMEOUT_S, "baseline-correctness.log",
        )
        stage["evidence_files"].append("baseline-correctness.log")
        # llama.cpp logs to STDERR; the PPL line lives there.
        ppl = self._parse_ppl(corr.stdout + "\n" + corr.stderr)
        if ppl is None:
            raise GateInfraError(
                "baseline correctness command produced no PPL; see "
                "baseline-correctness.log (fix the contract template)"
            )
        bench = self._run_with_env(
            self._resolve(self.c["bench_cmd"], base_bin),
            None, Path("/"), BENCH_TIMEOUT_S, "baseline-bench.log",
        )
        stage["evidence_files"].append("baseline-bench.log")
        primary = self._parse_ts(bench.stdout, self.c["primary_test"])
        secondary = self._parse_ts(bench.stdout, self.c["secondary_test"])
        if primary is None:
            raise GateInfraError(
                f"baseline bench produced no '{self.c['primary_test']}' row; "
                f"see baseline-bench.log (fix the contract template)"
            )
        data = {
            "measured_at": time.time(),
            "ppl": ppl,
            "primary_ts": primary,
            "secondary_ts": secondary,
            "stage": stage,
        }
        _atomic_write_json(cached, data)
        self._baseline = data
        return data

    # ------------------------------------------------------------------ #
    # Candidate ladder
    # ------------------------------------------------------------------ #

    # ------------------------------------------------------------------ #
    # Candidate ladder (staged: prepare -> correctness -> bench)
    # ------------------------------------------------------------------ #

    def _report_path(self) -> Path:
        return self.logs_dir / "oracle-report.json"

    def _load_report(self, n: int) -> Dict[str, Any]:
        if self._report_path().exists():
            try:
                return json.loads(self._report_path().read_text(
                    encoding="utf-8"))
            except (OSError, ValueError):
                pass
        return {
            "schema_version": 1,
            "iteration": n,
            "started_at": time.time(),
            "transport": "ssh" if getattr(self.transport, "remote", False)
                         else "local",
            "stages": [],
        }

    def _save_stage(self, report: Dict[str, Any], stage: Dict[str, Any],
                    *, full: bool = False) -> None:
        report.setdefault("stages", []).append(stage)
        _atomic_write_json(self.logs_dir / "oracle-stages.json",
                           {"full_oracle_completed": False,
                            "stages": report["stages"]})
        if full:
            report["full_oracle_completed"] = True
            report["duration_s"] = time.time() - report.get(
                "started_at", time.time())
        _atomic_write_json(self._report_path(), report)

    @staticmethod
    def _stage_ok(report: Dict[str, Any], sid: str) -> Optional[bool]:
        for s in report.get("stages", []):
            if s.get("id") == sid:
                return s.get("passed") is True
        return None

    def candidate_dirs(self, n: int) -> Dict[str, str]:
        wt_root = self.c.get("remote_workdir") or str(self.state_dir / "wt")
        return {
            "wt_root": wt_root,
            "src": f"{wt_root}/src-{n}",
            "build": f"{wt_root}/build-{n}",
            "cand_bin": f"{wt_root}/build-{n}/bin",
        }

    def prepare(self, n: int, change_dir: Path) -> Dict[str, Any]:
        """C1 worktree + C2 patch/configure/build."""
        d = self.candidate_dirs(n)
        report = self._load_report(n)
        report["started_at"] = time.time()

        # ---------------- C1 worktree ----------------
        self._run(["rm", "-rf", d["src"], d["build"]], Path(d["wt_root"]),
                  WORKTREE_TIMEOUT_S)
        self._run(["git", "-C", self.c["llama_dir"], "worktree", "prune"],
                  Path(self.c["llama_dir"]), WORKTREE_TIMEOUT_S)
        wt = self._run(
            ["git", "-C", self.c["llama_dir"], "worktree", "add",
             "--detach", d["src"], self.c["base_commit"]],
            Path(self.c["llama_dir"]), WORKTREE_TIMEOUT_S,
        )
        stage_c1 = {"id": "C1_worktree", "evidence_files": []}
        if wt.rc != 0:
            raise GateInfraError(
                f"git worktree add failed: {wt.stderr.strip()[:300]}")
        stage_c1["passed"] = True
        stage_c1["summary"] = f"candidate worktree at {d['src']}"
        self._save_stage(report, stage_c1)

        # ---------------- C2 apply + build ----------------
        stage_c2 = {"id": "C2_build", "evidence_files": []}
        patch_local = change_dir / "change.patch"
        if patch_local.is_file() and patch_local.stat().st_size > 0:
            remote_patch = f"{d['wt_root']}/cand-{n}.patch"
            _upload(self.transport, patch_local, remote_patch)
            chk = self._run(
                ["git", "-C", d["src"], "apply", "--check", remote_patch],
                Path(d["src"]), WORKTREE_TIMEOUT_S,
            )
            if chk.rc != 0:
                stage_c2.update(
                    passed=False,
                    summary="candidate patch does not apply on the "
                            "frozen source commit",
                )
                stage_c2["evidence_files"].append(
                    _write_log(self.logs_dir, f"gate-patch-{n}.log", chk))
                self._save_stage(report, stage_c2, full=True)
                return report
            ap = self._run(
                ["git", "-C", d["src"], "apply", remote_patch],
                Path(d["src"]), WORKTREE_TIMEOUT_S,
            )
            stage_c2["evidence_files"].append(
                _write_log(self.logs_dir, f"gate-patch-{n}.log", ap))

        flags_file = change_dir / "cmake-flags.txt"
        cand_flags = ""
        if flags_file.is_file():
            cand_flags = flags_file.read_text(
                encoding="utf-8", errors="replace").strip()

        import shlex
        cmake_cmd = [
            "cmake", "-S", d["src"], "-B", d["build"],
            *shlex.split(self.c["base_cmake_args"]),
            *shlex.split(cand_flags),
        ]
        cfg = self._run(cmake_cmd, Path(d["src"]), BUILD_TIMEOUT_S)
        stage_c2["evidence_files"].append(
            _write_log(self.logs_dir, f"gate-cmake-{n}.log", cfg))
        if cfg.rc != 0:
            stage_c2.update(passed=False,
                            summary="cmake configure failed (candidate "
                                    "flags rejected?)")
            self._save_stage(report, stage_c2, full=True)
            return report
        bld = self._run(["cmake", "--build", d["build"], f"-j{self.jobs}"],
                        Path(d["build"]), BUILD_TIMEOUT_S)
        stage_c2["evidence_files"].append(
            _write_log(self.logs_dir, f"gate-build-{n}.log", bld))
        if bld.rc != 0:
            stage_c2.update(passed=False, summary="candidate build failed")
            self._save_stage(report, stage_c2, full=True)
            return report
        stage_c2.update(passed=True,
                        summary="patch applied (if any) + configured + "
                                "built")
        self._save_stage(report, stage_c2)
        return report

    def correctness(self, n: int, change_dir: Path) -> Dict[str, Any]:
        """C3: candidate perplexity within frozen tolerance of baseline."""
        d = self.candidate_dirs(n)
        report = self._load_report(n)
        base = self.baseline()
        stage = {"id": "C3_correctness", "evidence_files": []}
        corr = self._run_with_env(
            self._resolve(self.c["correctness_cmd"], d["cand_bin"]),
            change_dir / "env.sh", Path("/"), CORRECTNESS_TIMEOUT_S,
            f"cand-{n}-correctness.log",
        )
        stage["evidence_files"].append(f"cand-{n}-correctness.log")
        cand_ppl = self._parse_ppl(corr.stdout + "\n" + corr.stderr)
        if cand_ppl is None:
            stage.update(passed=False,
                         summary="candidate produced no PPL output")
        else:
            drift = abs(cand_ppl - base["ppl"]) / base["ppl"] * 100.0
            tol = float(self.c["ppl_tolerance_pct"])
            stage.update(
                passed=drift <= tol, ppl=cand_ppl,
                baseline_ppl=base["ppl"], drift_pct=round(drift, 4),
                summary=(f"ppl {cand_ppl} vs baseline {base['ppl']} "
                         f"(drift {drift:.3f}% ≤ tol {tol}%)"
                         if drift <= tol else
                         f"ppl drift {drift:.3f}% > tol {tol}% — "
                         f"correctness regression"),
            )
        self._save_stage(report, stage)
        return report

    def bench(self, n: int, change_dir: Path) -> Dict[str, Any]:
        """E_perf: the frozen benchmark against the candidate."""
        d = self.candidate_dirs(n)
        report = self._load_report(n)
        base = self.baseline()
        stage = {"id": "E_perf", "evidence_files": []}
        # Side observation: gate-host load at measurement time, so floor
        # drift across sessions is attributable instead of confounded
        # (round-2 report §4.5.2: two reviews couldn't attribute the
        # 196.42 → 170.79 drift for lack of this data).
        load = self._run(
            ["bash", "-c",
             'echo "loadavg: $(cat /proc/loadavg)"'],
            Path("/"), 30,
        )
        _write_log(self.logs_dir, f"cand-{n}-loadavg.log", load)
        stage["evidence_files"].append(f"cand-{n}-loadavg.log")
        out = self._run_with_env(
            self._resolve(self.c["bench_cmd"], d["cand_bin"]),
            change_dir / "env.sh", Path("/"), BENCH_TIMEOUT_S,
            f"cand-{n}-bench.log",
        )
        stage["evidence_files"].append(f"cand-{n}-bench.log")
        primary = self._parse_ts(out.stdout, self.c["primary_test"])
        secondary = self._parse_ts(out.stdout, self.c["secondary_test"])
        if primary is None:
            stage.update(passed=False,
                         summary="candidate bench produced no "
                                 f"'{self.c['primary_test']}' row")
        else:
            gain = ((primary - base["primary_ts"])
                    / base["primary_ts"] * 100.0)
            need = float(self.c["min_improvement_pct"])
            stage.update(
                primary_ts=primary, baseline_primary_ts=base["primary_ts"],
                gain_pct=round(gain, 3), passed=gain >= need,
                summary=(f"{self.c['primary_test']}: {primary} t/s vs "
                         f"baseline {base['primary_ts']} t/s "
                         f"(+{gain:.2f}%, need ≥{need}%)"
                         if gain >= need else
                         f"{self.c['primary_test']}: {primary} t/s vs "
                         f"baseline {base['primary_ts']} t/s "
                         f"({gain:+.2f}% < {need}%) — not accepted"),
            )
            if secondary is not None:
                stage["secondary_ts"] = secondary
                stage["baseline_secondary_ts"] = base.get("secondary_ts")
        self._save_stage(report, stage, full=True)
        report["accepted"] = (
            self._stage_ok(report, "C2_build") is True
            and self._stage_ok(report, "C3_correctness") is True
            and self._stage_ok(report, "E_perf") is True
        )
        _atomic_write_json(self._report_path(), report)
        return report

