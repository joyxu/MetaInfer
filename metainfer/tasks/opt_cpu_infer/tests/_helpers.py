"""Shared fixtures: a tiny buildable fake llama.cpp-style app.

The fixture is a REAL git repo with a REAL cmake project whose
bin/llama-bench and bin/llama-perplexity are generated scripts whose
output is controlled by ``speed.conf``:

    TS_TG=100.00     # primary t/s printed for tg128
    TS_PP=400.00     # secondary t/s printed for pp512
    PPL=6.25         # perplexity printed by llama-perplexity
    TG_ENV_OVERRIDE= # bench prefers $TG_ENV_OVERRIDE when set (env.sh path)

A candidate patch editing speed.conf, or an env.sh exporting
TG_ENV_OVERRIDE, changes the measured numbers — exactly the levers the
oracle must replay deterministically.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

CMAKE_PROJECT = """\
cmake_minimum_required(VERSION 3.10)
project(fakeinfer NONE)
file(MAKE_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
configure_file(llama-bench.in ${CMAKE_BINARY_DIR}/bin/llama-bench @ONLY)
configure_file(llama-perplexity.in ${CMAKE_BINARY_DIR}/bin/llama-perplexity @ONLY)
file(CHMOD ${CMAKE_BINARY_DIR}/bin/llama-bench ${CMAKE_BINARY_DIR}/bin/llama-perplexity PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)
file(COPY speed.conf DESTINATION ${CMAKE_BINARY_DIR}/bin)
"""

BENCH_IN = """\
#!/bin/bash
. "$(dirname "$0")/speed.conf"
TG_FINAL="${TG_ENV_OVERRIDE:-$TS_TG}"
PP_FINAL="${PP_ENV_OVERRIDE:-$TS_PP}"
echo "| model               |     size |    params | backend | threads |     test |                t/s |"
echo "| -------------------- | -------: | -------: | ------- | ------: | -------: | -----------------: |"
echo "| qwen2 1B Q4_K       | 462 MiB |    630 M | CPU     |     $TS_T |    tg128 | $TG_FINAL ± 0.01 |"
echo "| qwen2 1B Q4_K       | 462 MiB |    630 M | CPU     |     $TS_T |    pp512 | $PP_FINAL ± 0.01 |"
"""

PERPLEXITY_IN = """\
#!/bin/bash
. "$(dirname "$0")/speed.conf"
# llama.cpp prints logs to stderr; the final PPL line lives there.
echo "perplexity: computing perplexity over 2 chunks" >&2
echo "Final estimate: PPL = $PPL" >&2
"""

SPEED_CONF = """\
TS_TG=100.00
TS_PP=400.00
TS_T=32
PPL=6.25
"""


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(cwd), *args],
        capture_output=True, text=True, timeout=60,
    )
    if proc.returncode != 0:
        raise AssertionError(f"git {args} failed: {proc.stderr}")
    return proc.stdout


def make_fake_app(tmp: Path, jobs: int = 8) -> dict:
    app_root = tmp / "app"
    llama_dir = app_root / "llama.cpp"
    llama_dir.mkdir(parents=True)
    (llama_dir / "CMakeLists.txt").write_text(CMAKE_PROJECT, encoding="utf-8")
    (llama_dir / "llama-bench.in").write_text(BENCH_IN, encoding="utf-8")
    (llama_dir / "llama-perplexity.in").write_text(
        PERPLEXITY_IN, encoding="utf-8")
    (llama_dir / "speed.conf").write_text(SPEED_CONF, encoding="utf-8")
    (llama_dir / ".gitignore").write_text("build/\n", encoding="utf-8")
    _git(llama_dir, "init", "-q", "-b", "main")
    _git(llama_dir, "config", "user.email", "t@t")
    _git(llama_dir, "config", "user.name", "T")
    _git(llama_dir, "add", "-A")
    _git(llama_dir, "commit", "-q", "-m", "fake base")
    base_commit = _git(llama_dir, "rev-parse", "HEAD").strip()

    # Baseline build (the frozen ratchet floor).
    subprocess.run(["cmake", "-S", str(llama_dir), "-B",
                    str(llama_dir / "build")], check=True,
                   capture_output=True, timeout=120)
    subprocess.run(["cmake", "--build", str(llama_dir / "build"),
                    f"-j{jobs}"], check=True, capture_output=True,
                   timeout=300)
    for f in ("llama-bench", "llama-perplexity"):
        p = llama_dir / "build" / "bin" / f
        p.chmod(0o755)

    model = app_root / "models" / "fake.gguf"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"fake-gguf")
    corpus = app_root / "corpus.txt"
    corpus.write_text("the quick brown fox " * 200, encoding="utf-8")

    return {
        "app_root": str(app_root),
        "llama_dir": str(llama_dir),
        "base_build_dir": str(llama_dir / "build"),
        "base_commit": base_commit,
        "model": str(model),
        "corpus": str(corpus),
    }


def make_requirements(fix: dict, task_id: str = "oci-1",
                     **overrides) -> dict:
    req = {
        "task_id": task_id,
        "task_type": "opt-cpu-infer",
        "created_at": 0.0,
        "app_root": fix["app_root"],
        "llama_dir": fix["llama_dir"],
        "base_build_dir": fix["base_build_dir"],
        "model_path": fix["model"],
        "corpus_file": fix["corpus"],
        "bench_threads": 32,
        "primary_test": "tg128",
        "secondary_test": "pp512",
        "ppl_tolerance_pct": 1.0,
        "min_improvement_pct": 3.0,
        "max_iterations": 2,
        "remote_mode": "local (this host)",
        **overrides,
    }
    return req


def make_change_dir(iter_dir: Path, *, flags=None, env=None, patch=None) -> Path:
    change = iter_dir / "change"
    change.mkdir(parents=True, exist_ok=True)
    if flags is not None:
        (change / "cmake-flags.txt").write_text(flags, encoding="utf-8")
    if env is not None:
        (change / "env.sh").write_text(env, encoding="utf-8")
    if patch is not None:
        (change / "change.patch").write_text(patch, encoding="utf-8")
    return change


def speed_conf_patch(fix: dict, edits) -> str:
    """A REAL unified diff (via git diff) editing speed.conf in the fake
    app.  ``edits`` is [(old, new), ...]; git supplies correct hunk
    headers AND context lines — git apply requires the context anchor."""
    import subprocess as sp
    conf = Path(fix["llama_dir"]) / "speed.conf"
    orig = conf.read_text(encoding="utf-8")
    for old, new in edits:
        assert old in orig, f"{old!r} not in speed.conf"
        orig = orig.replace(old, new)
    conf.write_text(orig, encoding="utf-8")
    diff = sp.run(["git", "-C", fix["llama_dir"], "diff", "--",
                   "speed.conf"], capture_output=True, text=True,
                  check=True).stdout
    sp.run(["git", "-C", fix["llama_dir"], "checkout", "--",
            "speed.conf"], check=True, capture_output=True)
    assert diff.strip(), "empty diff"
    return diff


# --------------------------------------------------------------------- #
# Mock agent writer for pipeline tests: iteration N plans patching the  #
# TS_TG value upward; iteration 2 plans a bigger jump (ratchet demo).   #
# --------------------------------------------------------------------- #

AGENTS_BY_ROLE = {
    "planner": ("plan.md", "hypothesis.json"),
    "implementer": ("change/",),
    "reviewer": ("review.md",),
    "perf_planner": ("perf-analysis.md",),
    "c_debugger": ("failure-diagnosis.md",),
}


def agent_writer(fix: dict, gains: dict):
    """gains: {iteration: new TS_TG value} the scripted candidates patch in."""

    def respond(spec) -> str:
        wd = Path(spec.workdir)
        logs = Path(spec.log_dir)
        role = spec.role
        import re as _re
        _m = _re.match(r"iter(\d+)", spec.name)
        n = int(_m.group(1)) if _m else 1
        if role == "planner":
            (wd / "plan.md").write_text(
                f"# Plan iter {n}\n\n## Analysis\nBaseline tg is slow.\n",
                encoding="utf-8")
            (wd / "hypothesis.json").write_text(json.dumps({
                "mechanism": "build: patch TS_TG lever",
                "expected_gain_pct": 30.0,
                "risk": "low",
                "change_kind": "patch",
            }), encoding="utf-8")
        elif role == "implementer":
            make_change_dir(
                wd, patch=speed_conf_patch(
                    fix, [("TS_TG=100.00",
                           f"TS_TG={gains.get(n, 130.0):.2f}")] ),
            )
        elif role == "reviewer":
            (wd / "review.md").write_text(
                "## Review\n\nVerdict: NEEDS_FIX\n\nChecked.\n\n"
                "Verdict: PASS\n",
                encoding="utf-8")
        elif role == "perf_planner":
            body = (
                "## Evidence\n"
                f"- `{logs}/cand-{n}-bench.log` — measurement\n"
                "- mechanism confirmed via TS_TG lever\n"
            )
            (wd / "perf-analysis.md").write_text(body, encoding="utf-8")
            (wd / "optimization-report.md").write_text(
                f"# Final report\n\n{body}", encoding="utf-8")
        elif role == "reporter":
            (wd / "optimization-report.md").write_text(
                "# Final report\n\nRatchet journey summarized.\n",
                encoding="utf-8")
        elif role == "c_debugger":
            (wd / "failure-diagnosis.md").write_text(
                "## Evidence\n- infra\n", encoding="utf-8")
        return "ok"

    return respond
