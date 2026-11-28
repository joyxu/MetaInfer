# verify-patch-series

针对 Linux kernel（ARM64 server）补丁系列的 **验证与归因** 任务。
产物不是被修改的补丁，而是一条可审计的证据链 + 机器裁决 + 问题由来分析。

## 验证五轴 + 归因轴

契约（form.yaml）冻结后，oracle 用六个确定性门产出不可变证据：

| 门 | 轴 | 检查什么 | 证据 |
|---|---|---|---|
| C1_apply | apply | 系列在冻结 base 上干净应用（`git apply`） | gate-apply-status.log |
| C2_build | build | base 与 patched 树都过冻结构建目标（base 失败 = 环境问题，不算补丁的账） | gate-build-{base,patched}.log |
| C3_schema | regression | dtbs_check 新增违例（与 base 的违例集做差，只惩罚增量） | gate-schema-*.log |
| C4_extra | function | 契约冻结的 post-check 命令逐条通过 | gate-extra-*.log |
| C5_regression | regression | 系列未触碰输入的 .dtb 必须与 base 字节一致 | oracle-report.json |
| C6_claim | claim | 所述问题在 base 上 **必须复现失败**、在 patched 上 **必须消失** | repro-{base,patched}.log |

第七轴（归因，E 阶段）：**问题由来** —— 何时/如何引入、为什么没被发现、
本系列逐 hunk 的修复机制、影响范围。机器只校验证据引用（commit sha +
存在的证据路径），解释权在 agent，审查权在 D 门。

## RSI 语义（本领域的闭环形态）

```
A_plan → B_repro → C_verify → D_review → E_attr → F_report
            ↑__________ NEEDS_FIX: 证据链被拒，下一轮加强 _________|
```

- **内循环**（自动）：验证轮次自我加强——计划覆盖、复现器质量、诊断
  深度随每轮的失败上下文 + 评审反馈提升。补丁永远不被修改。
- **门失败是发现，不是故障**：补丁把某个门搞挂了，证据链完整 ⇒ 任务
  `success`，verdict 记为 `rejected`（验证成功，补丁被拒）。
- **外循环**（人工晋升）：新失败形状 → monitor 的 `candidate_only`
  学习候选 → 人工评审后新增 failure route / notebook。overseer 零改动
  直接可跑（本任务保持全部标准产物名）。
- **人工门**：契约问题、claim 无法在 base 复现（要么 claim 错了要么
  复现器错了——这是人的判断）→ `human_gate`。

## 裁决（机器计算，agent 无权书写）

`verdict.json` 由 oracle 报告 + D 门结果确定性推导：

- `verified`：全轴 pass/skip + 证据链被接受
- `rejected`：有轴 fail，但证据链被接受（**验证成功，补丁被拒**）
- `inconclusive`：证据链未被接受（到达迭代上限）

`stable_verdict.json`（state_dir）是被 D 门接受的证据链快照，锚定
verdict 的 sha256 —— 与 gen-cpp 的 `stable_candidate.json` 同构。

## 安全边界

- 复现器以"被测树"为工作目录运行，禁止硬编码树路径（机器校验）；
- oracle worktree 每次门运行都从冻结 base 重建 —— agent 对中间状态的
  任何篡改都被构造性抹除；
- 禁改清单（内核树、补丁系列、wt/）由 prompt 声明 + 事件流事后扫描
  双保险执行；
- D 门必须先写保守占位 `Verdict: NEEDS_FIX`，最终裁决取最后一行——
  评审中途崩溃不可能留下假 PASS。

## SSH 远程验证模式（本机 MetaInfer + 远端 arm64 server）

契约选 `remote_mode = ssh` 后，职责分离为：

| 本机（MetaInfer 进程 + agent） | 远端 arm64 server（gate host） |
|---|---|
| 编排、A/B/D/E/F 各 agent、评审与归因 | 内核树、oracle worktree、全部六门命令 |
| 证据链（所有 gate-*.log / oracle-report.json 落本地） | 只跑命令，不存任何状态 |

机制要点：

- **transport 抽象**（`oracles/transport.py`）：`LocalTransport` / `SshTransport`
  可切换；每条门命令经 `cd <远程路径> && export … && <cmd>` 在远端执行，
  输出经 SSH 通道回流、**本地落盘为证据**——评审与归因 agent 只读本地文件
- **补丁系列自动取回**：ssh 模式下契约冻结时把系列 `cat` 到
  `<state_dir>/series-cache/`，planner/reviewer 读本地副本，oracle 用远端原件
- **复现器经 stdin 远程执行**：`bash -s` 管道传递，无文件暂存
- **哈希清单式回归**：dtb 对比用 `find + sha256sum` 远端算、本地比
- **远程考古证据**：C1 附带 `gate-history.log`（改动文件的 oneline 历史），
  historian 在远端树不可读时仍有归因材料
- 凭据只进 requirements.json（留在本机），oracle 不存储

验证方式（对着真实 arm64 server 跑机器证明）：

```bash
METAINFER_VPS_SSH_CMD="sshpass -p '…' ssh -F /dev/null \
    -o StrictHostKeyChecking=no xuwei@192.168.90.48" \
python -m pytest metainfer/tasks/verify_patch_series/tests/test_remote_smoke.py -q
```

已在 1650_48（Ascend ARM64 server）上实际跑通：远程 fixture → 远程契约
校验 → 六门全过 → mock-agent 全 pipeline → `verified`。

## 在 1650_48 上使用的现实形态

契约字段对应你现有的工作流：

- `patch_series_path` = `dtbs-hisi-v1-patches.mbox`（或补丁目录）
- `kernel_source` = `~/code/linux`（只读，oracle 自建 `wt/{n}/{base,patched}`）
- `build_targets` = `dtbs`（快）；`schema_check` 打开（用 `.venv-dtschema`
  的 dtschema，缺失时该门 advisory skip）
- `extra_post_cmds` = 上板/模块测试前可先放 `verify-hisi.sh` 的无副作用
  检查段
- `repro_cmd` = 可选的冻结复现命令；留空则由 B 阶段推导、D 门把关

## 测试

```bash
.venv-dev/bin/python -m pytest metainfer/tasks/verify_patch_series/tests/ -q
```

测试用真实的小型 git 仓库 + 真实 make/bash 走完整门梯队，agent 全部
mock（`MockAgentManager`），符合 CLAUDE.md 的"Agent 操作使用 Mock"规约。
