# MetaInfer Overseer Harness

A read-only harness for the "Monitoring Agent / 元递归监督体" role in the
Meta-RSI diagram. It turns a task's state and workspace into an evidence
bundle, diagnoses whether the failure belongs to the artifact, the generator,
the knowledge base, the environment, or the human contract gate, and emits a
small decision.

It does **not** patch code, change a contract, promote a candidate, or write
inside the task. Its only writes are the output files you request.

## Why

The chart distinguishes two loops:

- **inner loop**: the artifact is wrong; repair it and keep the generator fixed;
- **outer / meta loop**: the same failure keeps recurring, so the generator
  (plan, tools, retries, review policy) must change.

Confusing those two loops is expensive: an artifact-local build failure can
trigger a policy rewrite, while a systemic generator defect can be retried
forever. This harness makes the distinction explicit and auditable.

## Usage

From the MetaInfer repository root:

```bash
PYTHONPATH=/mnt/workspace/MetaInfer python3 -m metainfer.overseer.cli \
  --state-dir /path/to/run/state \
  --workspace-dir /path/to/run/workspace \
  --out /path/to/run/monitor
```

If `--workspace-dir` is omitted, the harness tries `<state>/../workspace`.
If `--out` is omitted, it writes to `<state>/../monitor`.

Useful flags:

- `--json`: print the complete report;
- `--no-write`: print a summary without writing files;
- `--stale-after N`: seconds without state/agent activity before declaring the
  task stalled (default 900);
- `--now EPOCH`: deterministic replay.

## Outputs

- `monitor.json`: complete evidence + observation + diagnosis + gate;
- `decision.json`: the gate-sized subset for a caller/agent;
- `diagnosis.md`: human-readable report with evidence paths.

The top-level shape is:

```text
task
evidence { timeline, logs, artifacts, failures, activity, warnings }
observation { health, signals, counts, summary }
diagnosis {
  class, confidence, reason, repeated_signatures,
  human_required, gate, intervention, learning
}
```

## Decision classes

| Class | Meaning | Gate |
|---|---|---|
| `artifact` | build, numeric, correctness, server, perf, or regression failure | `inner_retry` |
| `generator` | recurring failure across evidence; plan/tool/retry/review policy is suspect | `meta_intervene` |
| `knowledge` | conflicting, expired, or missing knowledge | `meta_intervene` |
| `environment` | missing binary/tool, permission, device, or dependency failure | `retry_or_halt` |
| `contract` | frozen suite, tolerance, threshold, oracle, or acceptance contract touched | `human_gate` |
| `stalled` | no recent state/agent/log activity and no live orchestrator | `human_gate` |
| `unknown` | failures present but class is not established | `human_gate` |
| `input_error` | run.json is missing or unreadable | `human_gate` |
| `completed` | finished with a success final_status | `continue` |
| `healthy` | active with no failure signal | `continue` |

Repeated-signature detection is intentionally conservative: it normalizes
paths, IDs, and numbers and requires the same signature at least twice. A
meta-evolution recommendation is still only a recommendation; high-risk or
contract changes remain human-gated.

## Chart mapping

| Chart role | Harness output |
|---|---|
| 证据输入 | `evidence` |
| 观察 | `observation` |
| 诊断 | `diagnosis.class` + `reason` |
| 元评估门 | `diagnosis.gate` |
| 干预 | `diagnosis.intervention` |
| 学习 | `diagnosis.learning` |

## Boundaries

- Read-only evidence collection; no task mutation.
- No LLM call in the harness; the coding agent consumes the report and remains
  responsible for the intervention.
- `learning.candidate` is always `candidate_only`; it is never written back to
  the knowledge base automatically.
- A missing state file, missing timeline, or missing workspace is reported as a
  warning, not silently treated as a healthy task.
- Stalled detection checks run state, timeline, latest log mtime, active agents,
  and `/proc` liveness of `orchestrator.pid`; a long-running agent with a fresh
  log is not called stalled.
