"""The TaskPlugin descriptor for opt-cpu-infer."""

from metainfer.orchestrator.tasks.base import TaskPlugin


DIAGNOSTIC_GLOBS = (
    "oracle-report.json",
    "oracle-stages.json",
    "oracle-baseline.json",
    "gate-*.log",
    "cand-*.log",
    "baseline-*.log",
    "failure-diagnosis.md",
    "review.md",
    "perf-analysis.md",
    "*.prompt.txt",
    "*.status.json",
)

PLUGIN = TaskPlugin(
    task_type="opt-cpu-infer",
    cli_module="metainfer.tasks.opt_cpu_infer.orchestrator.cli",
    phases_module="metainfer.tasks.opt_cpu_infer.orchestrator.phases",
    diagnostic_globs=DIAGNOSTIC_GLOBS,
)
