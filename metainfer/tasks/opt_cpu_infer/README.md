# opt-cpu-infer

针对冻结 CPU 推理部署（llama.cpp @ aarch64 大服务器）的**棘轮式性能优化**
任务。每轮一个机制化假设，oracle 独立重放并裁决。

## 循环语义

```
A_plan → B_change → C_verify(oracle) → D_review → E_perf(oracle) → F_perf_plan → 下一轮
                    prepare(worktree+补丁+构建)
                    correctness(困惑度 ≤ 冻结容差)
                                          bench(冻结协议 vs 基线)
                                                              → G_report(封顶)
```

- **基线自校准**：B0 阶段从冻结的基线构建实测 ppl + t/s（`oracle-baseline.json`），
  棘轮地板是机器测的，不是人抄的数字
- **一轮一个杠杆**：候选变更 = `change/{cmake-flags.txt, env.sh, change.patch}`
  的确定性工件组合；oracle 在独立 git worktree 里重放（基线构建永不被触碰）
- **验收 = 正确性 ∧ 增益**：困惑度漂移超容差的速度提升会被拒（fast-but-wrong
  是发现，不是成绩）；主指标增益 ≥ min_improvement_pct 才 accepted
- **负结果是记录**：被拒候选的证据链照常进入评审/分析/最终报告
- **KPBot 方法论入环**：planner/perf_planner 必读 `kpbot-profiling-advisor`
  原件（由 `kpbot_skills_dir` 注入知识路由）；机制类分章纪律写进 prompt

## 变更工件协议（B 阶段产物，oracle 可重放）

| 工件 | 作用 | 说明 |
|---|---|---|
| `cmake-flags.txt` | 追加到冻结 cmake 基础参数 | 单行 |
| `env.sh` | correctness/bench 前 source | numactl/线程环境等 |
| `change.patch` | 应用到候选 worktree | 必须树内路径、可 git apply |

## 与 verify-patch-series 共享的机制

- transport（local/ssh）已提升到 `metainfer/orchestrator/transport.py`
  公共层；远端模式语义相同：MetaInfer 与 agent 在本机，工作树/构建/基准
  全在 gate host 上执行，证据经命令输出回流本地
- 保守裁决占位、机器门（A/B/F 产物校验）、oracle 不可变证据同样的
  "agent 只产证据叙事，机器产裁决" 原则

## 测试

```bash
.venv/bin/python -m pytest metainfer/tasks/opt_cpu_infer/tests/ -q
```

23 项测试用一个**可构建的迷你假应用**（真实 git+cmake，speed.conf 控制
假 bench/困惑度输出）走完整 oracle 链路：基线自校准、补丁候选（±阈值）、
fast-but-wrong 拒绝、env 覆盖、棘轮选优、mock-agent 全 pipeline。
