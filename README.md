# MetaInfer

**A recursive self-improvement (RSI) harness for purpose-built LLM inference engines.**

<p align="center"><a href="README_CN.md">中文文档</a></p>

MetaInfer is not a generic inference framework. It is a loop:

> contract -> generated engine -> immutable evidence -> monitoring agent -> gate -> generator change -> next iteration

The generated artifact is allowed to be small and model-specific. The generator,
the evaluation contract, and the monitoring loop are the reusable assets.

## The RSI loop

```text
                 +-----------------------------+
                 | 1. Contract                 |
                 | model / hardware / SLO      |
                 | frozen tests / tolerances   |
                 +--------------+--------------+
                                |
                                v
                 +-----------------------------+
                 | 2. Generate                 |
                 | plan -> implement -> review |
                 | C++ / CUDA / Ascend engine  |
                 +--------------+--------------+
                                |
                                v
                 +-----------------------------+
                 | 3. Evaluate                 |
                 | numeric + API + server gate |
                 | throughput / latency        |
                 +--------------+--------------+
                                |
                                v
                 +-----------------------------+
                 | 4. Monitor                  |
                 | evidence -> observation     |
                 | diagnosis -> gate           |
                 +--------------+--------------+
                                |
              +-----------------+-----------------+
              |                 |                 |
              v                 v                 v
        inner retry        meta intervene     human gate
        fix artifact       change generator    stop / decide
              |                 |                 |
              +-----------------+-----------------+
                                |
                                v
                 +-----------------------------+
                 | 5. Learn                    |
                 | candidate lesson only       |
                 | reviewed before promotion   |
                 +--------------+--------------+
                                |
                                +---- next iteration
```

### Two loops, never mixed

| Loop | Failure belongs to | Action | What stays fixed |
|---|---|---|---|
| Inner loop | the generated artifact | repair code, test, or build | generator, contract, oracle |
| Outer loop | the generator or knowledge | change one generator variable | artifact contract |
| Human gate | contract, oracle, safety, ambiguity | stop and decide | everything |

The monitor exists to make that distinction explicit. It never patches the
artifact, promotes a candidate, or relaxes a gate.

## What is in this repository

| Path | Role |
|---|---|
| `metainfer/orchestrator/` | Task lifecycle, agent scheduling, state files, retries, review gates |
| `metainfer/tasks/gen_cpp_infer_framework/` | The engine-generation task: plans, prompts, Ascend profiles, contracts, acceptance |
| `metainfer/overseer/` | Read-only monitoring harness: evidence -> diagnosis -> gate |
| `examples/qwen3-v13-ascend910c/` | Reference generated artifact: a Qwen3-1.7B C++17/Ascend 910C engine |
| `evaluation/ascend_framework_quality/` | A/B evaluation harness and experiment reports against vLLM |
| `metainfer/tests/test_overseer.py` | Monitor gate tests |

### Harness changes included in this RSI edition

- Ascend 910C hardware profile, build/runtime detection, and routing.
- Qwen3-1.7B architecture contract (`H=2048, I=6144, L=28, Nq=16, Nkv=8, D=128`)
  used by the generated engine.
- Per-task `num_layers` override instead of the legacy Qwen3-8B resource template.
- Retry continuity: a retry can resume the failed agent's session id.
- Non-Claude backend safety: Claude-only flags are not passed to Codex/pi/opencode.
- Reviewer gate hardening: mandatory conservative placeholder and heading-aware
  `Verdict:` parsing.
- The read-only overseer harness and its gate tests.

The v13 engine is intentionally a **reference artifact**, not a supported
general-purpose runtime. It shows what the RSI loop can produce and gives the
monitor a real workspace to reason about.

## Quick start

### 1. Pick an agent backend

MetaInfer launches coding agents through `SubAgentManager`. The backend is
selected at runtime; credentials stay in the backend's own configuration.

```bash
# Option A: opencode
opencode auth login
METAINFER_AGENT_BACKEND=opencode ./serve.py

# Option B: Codex
codex login
METAINFER_AGENT_BACKEND=codex ./serve.py

# Option C: Claude-compatible ccb
npm i -g claude-code-best
METAINFER_AGENT_BACKEND=claude ./serve.py
```

See `docs/agent-sdk-guide.md` for backend details and session continuation.

### 2. Install and start the orchestrator

```bash
git clone https://gitcode.com/huangyizhe/MetaInfer.git
cd MetaInfer
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
./serve.py
```

`./serve.py` listens on `127.0.0.1:8765` by default. `127.0.0.1` is the
loopback address of the machine running the server, not a workspace-specific
address. If MetaInfer runs on your local machine, open
<http://127.0.0.1:8765>, create a task, choose `gen-cpp-infer-framework`, and
supply the model, hardware, and SLO contract. The startup line prints the exact
bind URL.

If MetaInfer runs on a remote host or container, `127.0.0.1` on your laptop
points to your laptop, not to that host. Prefer an SSH tunnel:

```bash
ssh -L 8765:127.0.0.1:8765 <user>@<host>
# then open http://127.0.0.1:8765 locally
```

For direct LAN access, bind explicitly with
`./serve.py --host 0.0.0.0 --port 8765` and open
`http://<server-ip>:8765`. Prefer the tunnel; the WebUI has no built-in
authentication, so do not expose it on an untrusted network.

### 3. Run the monitor on a task

The monitor is read-only. It writes only to the output directory you request.

```bash
PYTHONPATH="$PWD" python3 -m metainfer.overseer.cli \
  --state-dir /path/to/run/state \
  --workspace-dir /path/to/run/workspace \
  --out /path/to/run/monitor
```

Read the result in this order:

1. `monitor/decision.json` - gate-sized decision;
2. `monitor/diagnosis.md` - human-readable evidence trail;
3. `monitor/monitor.json` - full evidence bundle.

Typical decisions:

| Decision | Meaning | Allowed action |
|---|---|---|
| `continue` | task is healthy or finished | observe only |
| `inner_retry` | artifact-local failure | repair the artifact |
| `meta_intervene` | recurring generator/knowledge failure | change one generator variable |
| `retry_or_halt` | environment failure | fix environment, do not mask it |
| `human_gate` | contract, stalled, unknown, high risk | stop and ask a human |

## Reference engine: Qwen3-1.7B v13 on Ascend 910C

The reference artifact lives in
[`examples/qwen3-v13-ascend910c/`](examples/qwen3-v13-ascend910c/). It is a
C++17 engine with:

- a frozen Qwen3-1.7B architecture contract;
- GGUF weight loading and C++ tokenizer/chat-template handling;
- paged KV cache and continuous batching;
- CANN `aclnn` fused operators plus explicit layout/launch fusion;
- an OpenAI-compatible HTTP server.

It does **not** use PyTorch at serving time. The deployed artifact is the
binary plus the GGUF file; see the engine README for build and run commands.

```bash
cd examples/qwen3-v13-ascend910c
bash build.sh
bash serve.sh 8000 /path/to/qwen3-1.7b-f16.gguf
```

The engine README also records the exact hardware/CANN assumptions and the
known non-fused paths, so the artifact is described by evidence rather than by
marketing claims.

## RSI working rules

1. **Contract first.** Record model, hardware, tolerance, API, and performance
   gates before generating code.
2. **Evidence before diagnosis.** The monitor reads `run.json`, `timeline.jsonl`,
   `agents.json`, iteration records, and logs before classifying a failure.
3. **Do not confuse an artifact with the generator.** A broken build is not
   evidence that the generator policy is wrong.
4. **Change one variable at a time.** Generator interventions touch one of:
   plan contract, context budget, retry policy, review gate, or tool policy.
5. **Keep a rollback point.** Record the generator snapshot before an outer-loop
   change.
6. **No auto-promotion.** A learning candidate is `candidate_only` until a human
   reviews the evidence and reproduction.
7. **No contract relaxation.** Frozen suites, tolerances, thresholds, oracles,
   and acceptance gates require a human decision.
8. **Never commit secrets or model weights.** Credentials live outside the
   repository; GGUF files and build outputs are generated locally.

## Development

```bash
# Monitor gate tests
python3 -m pytest metainfer/tests/test_overseer.py -q

# Full test suite (needs the dev extra: pip install -e '.[dev]')
python3 -m pytest
```

Useful docs:

- `metainfer/overseer/README.md` - monitor evidence schema and decision classes;
- `metainfer/tasks/gen_cpp_infer_framework/notebooks/model/qwen3/qwen3_1.7b_contract.md` -
  the model contract used by the reference engine;
- `evaluation/ascend_framework_quality/README.md` - how the A/B harness captures
  golden outputs and compares generated engines;
- `CONTRIBUTING.md` - task-plugin conventions and shared-layer contracts.

## License

MIT.

## Academic research

The initial ideas and experimental data of MetaInfer are publicly available at
<https://arxiv.org/abs/2607.12875>. Related code is on the `arxiv-paper` branch.

```bibtex
@misc{miao2026metainferknowledgellminference,
      title={MetaInfer: A Knowledge Only LLM Inference Engine Generator SKILL Toolbox},
      author={Zhenwen Miao and Honglin Wang and Mingheng Mi},
      year={2026},
      eprint={2607.12875},
      archivePrefix={arXiv},
      primaryClass={cs.MA},
      url={https://arxiv.org/abs/2607.12875}
}
```
