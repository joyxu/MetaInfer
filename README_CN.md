# MetaInfer

**面向专用 LLM 推理引擎的递归自我改进（RSI）框架。**

<p align="center"><a href="README.md">English</a></p>

MetaInfer 不是通用推理框架，而是一个循环：

> 契约 -> 生成引擎 -> 不可变证据 -> 监控代理 -> 门决策 -> 修改生成器 -> 下一轮

生成出来的引擎可以很小、只服务一个模型；真正可复用资产是生成器、评估契约和监控闭环。

## RSI 闭环

```text
                 +-----------------------------+
                 | 1. 契约                     |
                 | 模型 / 硬件 / SLO           |
                 | 冻结测试 / 容差             |
                 +--------------+--------------+
                                |
                                v
                 +-----------------------------+
                 | 2. 生成                     |
                 | 计划 -> 实现 -> 评审        |
                 | C++ / CUDA / Ascend 引擎    |
                 +--------------+--------------+
                                |
                                v
                 +-----------------------------+
                 | 3. 评估                     |
                 | 数值 + API + 服务门禁       |
                 | 吞吐 / 时延                 |
                 +--------------+--------------+
                                |
                                v
                 +-----------------------------+
                 | 4. 监控                     |
                 | 证据 -> 观察 -> 诊断 -> 门  |
                 +--------------+--------------+
                                |
              +-----------------+-----------------+
              |                 |                 |
              v                 v                 v
        内循环重试         元层干预           人工门
        修产物             改生成器           停下决策
              |                 |                 |
              +-----------------+-----------------+
                                |
                                v
                 +-----------------------------+
                 | 5. 学习                     |
                 | 只产出候选经验              |
                 | 人工评审后才能晋升          |
                 +--------------+--------------+
                                |
                                +---- 下一轮
```

### 两个循环，不能混用

| 循环 | 失败归属 | 动作 | 保持不变 |
|---|---|---|---|
| 内循环 | 生成的产物 | 修代码、测试或构建 | 生成器、契约、oracle |
| 外循环 | 生成器或知识库 | 一次只改一个生成器变量 | 产物契约 |
| 人工门 | 契约、oracle、安全、歧义 | 停下并决策 | 全部 |

监控器的职责就是把这条边界显式化、可审计化。它不会修改产物、不会自动晋升候选经验、也不会放松门禁。

## 仓库结构

| 路径 | 作用 |
|---|---|
| `metainfer/orchestrator/` | 任务生命周期、agent 调度、状态文件、重试和评审门 |
| `metainfer/tasks/gen_cpp_infer_framework/` | 推理引擎生成任务：计划、prompt、Ascend 配置、契约、验收 |
| `metainfer/overseer/` | 只读监控 harness：证据 -> 诊断 -> 门决策 |
| `examples/qwen3-v13-ascend910c/` | 参考产物：Qwen3-1.7B 的 C++17/Ascend 910C 引擎 |
| `evaluation/ascend_framework_quality/` | 与 vLLM 的 A/B 评估 harness 和实验报告 |
| `metainfer/tests/test_overseer.py` | 监控门测试 |

### 本 RSI 版本包含的 harness 变更

- Ascend 910C 硬件 profile、构建/运行时检测和路由。
- 生成引擎使用的 Qwen3-1.7B 架构契约（`H=2048, I=6144, L=28, Nq=16, Nkv=8, D=128`）。
- 用任务级 `num_layers` 覆盖旧的 Qwen3-8B 资源模板。
- 重试连续性：重试时可以恢复失败 agent 的 session id。
- 非 Claude 后端安全：不再把 Claude 专用参数传给 Codex/pi/opencode。
- 评审门加固：强制先写保守占位 verdict，并支持带 Markdown 标题的 `Verdict:` 解析。
- 只读 overseer harness 及其门测试。

v13 引擎是**参考产物**，不是通用运行时。它展示 RSI 闭环能生成什么，也给监控器提供真实 workspace 作为证据来源。

## 快速开始

### 1. 选择 agent 后端

MetaInfer 通过 `SubAgentManager` 拉起 coding agent。后端运行时选择，凭据保留在后端自己的配置里。

```bash
# 方式 A：opencode
opencode auth login
METAINFER_AGENT_BACKEND=opencode ./serve.py

# 方式 B：Codex
codex login
METAINFER_AGENT_BACKEND=codex ./serve.py

# 方式 C：Claude 兼容后端 ccb
npm i -g claude-code-best
METAINFER_AGENT_BACKEND=claude ./serve.py
```

后端细节和会话续接见 `docs/agent-sdk-guide.md`。

### 2. 安装并启动编排器

```bash
git clone https://gitcode.com/huangyizhe/MetaInfer.git
cd MetaInfer
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
./serve.py
```

`./serve.py` 默认监听 `127.0.0.1:8765`。`127.0.0.1` 是运行服务那台机器的
loopback 地址，不是本 workspace 专用地址。如果 MetaInfer 跑在本机，打开
<http://127.0.0.1:8765>，新建任务，选择 `gen-cpp-infer-framework`，填写模型、
硬件和 SLO 契约。启动日志会打印实际绑定 URL。

如果 MetaInfer 跑在远端主机或容器里，你笔记本上的 `127.0.0.1` 指向笔记本，
不是远端主机。优先使用 SSH 隧道：

```bash
ssh -L 8765:127.0.0.1:8765 <user>@<host>
# 然后在本地打开 http://127.0.0.1:8765
```

如果需要直接走局域网，显式绑定：
`./serve.py --host 0.0.0.0 --port 8765`，再打开
`http://<server-ip>:8765`。优先使用隧道；WebUI 没有内置认证，不要暴露在
不可信网络上。

### 3. 对任务运行监控器

监控器只读，只写入你指定的输出目录。

```bash
PYTHONPATH="$PWD" python3 -m metainfer.overseer.cli \
  --state-dir /path/to/run/state \
  --workspace-dir /path/to/run/workspace \
  --out /path/to/run/monitor
```

按顺序读取：

1. `monitor/decision.json` - 门决策；
2. `monitor/diagnosis.md` - 人类可读的证据链；
3. `monitor/monitor.json` - 完整证据包。

常见决策：

| 决策 | 含义 | 允许动作 |
|---|---|---|
| `continue` | 健康或已完成 | 只观察 |
| `inner_retry` | 产物局部失败 | 修产物 |
| `meta_intervene` | 重复出现的生成器/知识失败 | 一次改一个生成器变量 |
| `retry_or_halt` | 环境失败 | 修环境，不要掩盖 |
| `human_gate` | 契约、停滞、未知、高风险 | 停下并询问人类 |

## 参考引擎：Ascend 910C 上的 Qwen3-1.7B v13

参考产物位于
[`examples/qwen3-v13-ascend910c/`](examples/qwen3-v13-ascend910c/)。它是一个 C++17 引擎：

- 冻结的 Qwen3-1.7B 架构契约；
- GGUF 权重加载，C++ tokenizer/chat template；
- paged KV cache 和 continuous batching；
- CANN `aclnn` 融合算子 + 显式布局/launch 融合；
- OpenAI 兼容 HTTP 服务。

serving 路径**不使用 PyTorch**。部署产物是二进制 + GGUF 文件；构建和运行命令见引擎 README。

```bash
cd examples/qwen3-v13-ascend910c
bash build.sh
bash serve.sh 8000 /path/to/qwen3-1.7b-f16.gguf
```

引擎 README 还记录了硬件/CANN 前提和已知未融合路径。产物应该由证据描述，而不是由营销话术描述。

## RSI 工作规则

1. **契约先行。** 在生成代码前记录模型、硬件、容差、API 和性能门禁。
2. **先证据，后诊断。** 监控器先读 `run.json`、`timeline.jsonl`、`agents.json`、迭代记录和日志，再分类。
3. **不要混淆产物和生成器。** 一次构建失败不能证明生成器策略有问题。
4. **一次只改一个变量。** 生成器干预只动：计划契约、上下文预算、重试策略、评审门、工具策略之一。
5. **保留回滚点。** 外循环变更前记录生成器快照。
6. **禁止自动晋升。** 学习候选始终是 `candidate_only`，人工评审证据和复现后才能进入知识库。
7. **禁止放松契约。** 冻结测试、容差、阈值、oracle、验收门需要人类决策。
8. **不提交密钥和模型权重。** 凭据留在仓库外；GGUF 和构建产物本地生成。

## 开发

```bash
# 监控门测试
python3 -m pytest metainfer/tests/test_overseer.py -q

# 全量测试（需要 dev extra：pip install -e '.[dev]'）
python3 -m pytest
```

相关文档：

- `metainfer/overseer/README.md` - 监控证据 schema 和决策类；
- `metainfer/tasks/gen_cpp_infer_framework/notebooks/model/qwen3/qwen3_1.7b_contract.md` -
  参考引擎使用的模型契约；
- `evaluation/ascend_framework_quality/README.md` - A/B harness 如何抓 golden
  输出并对比生成引擎；
- `CONTRIBUTING.md` - 任务插件规范和公共层契约。

## License

MIT。

## 学术研究

MetaInfer 的最初想法和实验数据公开在
<https://arxiv.org/abs/2607.12875>，相关代码位于 `arxiv-paper` 分支。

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
