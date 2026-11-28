"""The TaskPlugin descriptor for verify-patch-series."""

from metainfer.orchestrator.tasks.base import TaskPlugin


# Diagnostic files copied forward from iteration N-1's logs into N's
# prev-iter/ snapshot so the next planner/debugger can root-cause the
# previous round's gate failures.  Standard artifact names are kept
# deliberately — the read-only overseer harness greps exactly these.
DIAGNOSTIC_GLOBS = (
    "oracle-report.json",
    "oracle-stages.json",
    "gate-*.log",
    "gate-*.json",
    "repro-*.log",
    "failure-diagnosis.md",
    "review.md",
    "attribution.md",
    "verify-report.md",
    "verdict.json",
    "*.prompt.txt",
    "*.status.json",
)

PLUGIN = TaskPlugin(
    task_type="verify-patch-series",
    cli_module="metainfer.tasks.verify_patch_series.orchestrator.cli",
    phases_module="metainfer.tasks.verify_patch_series.orchestrator.phases",
    diagnostic_globs=DIAGNOSTIC_GLOBS,
)
