# 初步实验报告 —— MetaInfer 在 Ascend 910C（Qwen3-1.7B）上的实验

> **状态：已完成。** 运行窗口为 2026-10-27 11:00–17:30（CST，约 6.5 小时，含 13 分钟认证中断）。
> 第 4 轮迭代通过正确性校验并完成性能测量；vLLM-Ascend 基线已采集。报告定稿于 2026-10-27 18:40（CST）。
> NPU Pod 已于 ≈17:57（CST）关机；全部产物保存在 CPU 节点（`/mnt/workspace/backup/`，见第 10 节）。
> **事后修正（2026-10-28）：** 原对等表格用 (537 − 13) ms 除以 127 token，但该请求在约
> 59 token 处已因 EOS 停止。修正后的定长测量（所有请求生成 128 token）见第 8.1 节：
> TTFT 优势是**真实的**，但每 token 延迟**慢约 14 %**，并非更快。旧的 TPOT 4.13 ms 已作废。
> 本文件为英文版报告 `PRELIM_EXPERIMENT_REPORT.md` 的中文翻译版。

## 1. 目标

评估 MetaInfer 能否生成一个专用 C++ 推理框架，在 **Ascend 910C（CANN）** 上运行 **Qwen3-1.7B**，
并在同一台机器、同一套对等（like-for-like）协议下，与 **vLLM-Ascend** 基线对比 **TTFT / TPOT / TPS**。

## 2. 环境

| 项目 | 取值 |
|---|---|
| NPU | 1 张卡，**2 个 chip** Ascend910（A3），SoC `Ascend910_9362`（计算单元 `ascend910_93`） |
| 驱动 | 25.5.5 |
| CANN | **9.2.0**（build `9.2.0-20260903`）；工具链 `/home/developer/Ascend/ascend-toolkit/latest` |
| 镜像 | `py3.12-a3-arm-20261012-npu`（CANNLab Dev Space） |
| CPU / 内存 | 28 vCPU / **72 GiB** cgroup 上限（存在 OOM 风险） |
| Python | 3.12.9 |
| torch / torch_npu | 2.7.1+cpu / 2.7.1.post4 |
| transformers | 4.57.1 |
| vLLM / vllm-ascend | 0.11.0 / 0.11.0 |
| NNAL/ATB | 9.2.0，由 `ascend-cann-nnal-9.2.0-0.conda` 手动安装（vllm-ascend 依赖） |
| Agent 后端 | opencode 1.19.3，**cannbot** provider，模型 **Qwen3.8-Max**，effort `medium` |
| 代码仓库 | `/mnt/workspace/MetaInfer`（任务 `gen-cpp-infer-framework`） |

运维要点：

- **NNAL/ATB 安装步骤。** 镜像不自带 NNAL/ATB。下载
  `https://repo.huaweicloud.com/ascend/repos/conda/linux-aarch64/ascend-cann-nnal-9.2.0-0.conda`，
  解包（`unzip` → `zstd -dc pkg-*.tar.zst | tar -xf -`），再执行
  `Ascend-cann-nnal_9.2.0_linux-aarch64.run --install --install-path=/home/developer/Ascend --whitelist=atb --quiet`
  （**不要**使用 `--torch_atb`；不支持 Python 3.12）。随后 source
  `/home/developer/Ascend/nnal/atb/set_env.sh`，确保 `libatb.so` 可加载。已封装为 `tools/install_nnal.sh`。
- **vLLM-Ascend 在 NPU 上无法加载 GGUF** → 基线使用 HF safetensors；MetaInfer 使用 F16 GGUF。
  两者均为 16-bit 非量化权重，且来自同一 checkpoint。
- `/mnt/workspace` 为**单 Pod 私有**（不与 CPU 开发节点共享）。`remote_tool.sh` 的同步路径使用
  `rsync --delete` 且**不遵守 `.rsyncignore`**，曾清空 Pod 独有产物；因此所有操作只使用
  `remote_tool.sh exec --no-sync`。
- Pod 可能被重新调度或因 OOM 被杀；产物已备份到 CPU 节点 `/mnt/workspace/backup/`。
- Pod 空闲 **30 分钟**会自动关机；生成期间用 keepalive（`npu_keepalive.py`）占用 chip 1，
  实际生成使用 chip 0（`ASCEND_RT_VISIBLE_DEVICES=0`）。
- Cannbot JWT 有效期（TTL）为 **24 小时**；过期后返回 `401 Virtual Key is required`（见第 6.5 节）。

## 3. 方法

### 3.1 模型

Qwen3-1.7B，dense，非量化 16-bit：H=2048，I=6144，**L=28**，Nq=16，Nkv=8，D=128，
V=151936，`tie_word_embeddings=true`。GGUF 中共 311 个 tensor（= 28×11 + 3）。

### 3.2 任务与起点

- **任务**：`gen-cpp-infer-framework` —— 使用 CANN（ACL / aclnn / Ascend C）生成一个带
  OpenAI 兼容 HTTP API 的 C++ 服务端；由 **cannbot** agent 通过 ABCDEF 迭代循环完成。
- **起点（已核实）**：**不存在外部基线**。第 1 轮迭代是在空目录中**从零完整实现**，仅参考
  MetaInfer 内部模板与蓝图（`notebooks/reference/*.hpp`、`tokenizer.cpp`、
  `implementation_blueprint.md`）；**明确禁止参考 vLLM 源码**。第 2 轮及以后从**上一轮代码目录**
  增量改进。生成的 `tokenizer.cpp` 与知识库参考实现哈希不同（属于改写，而非复制）。
- **第 1 阶段（smoke）**：`features=[]`（单序列）、单 chip、上下文 4096。目的是在启用 paged KV /
  continuous batching / TP 之前先排除构建与 CANN 正确性风险。

### 3.3 正确性协议

- Oracle 执行 9 个对话用例：**8 个 hard** + 1 个 soft，以及 7 个冻结能力套件
  （`base.build_and_lifecycle`、`base.real_model_loading`、`base.operator_numerics`、
  `base.forward_numerics`、`base.tokenizer_and_chat_template`、`base.single_sequence_generation`、
  `base.openai_http_api`）。
- 结构化阶段：C0（产物）→ C1（构建）→ C2（数值，8.0 s）→ C3（修复，跳过）→
  C4（完整验收，17.7 s）。
- 实际判分模式为 **heuristic**（见第 6.3 节）。

### 3.4 性能协议与定义

- **吞吐扫描**：并发 **1 / 4 / 16**，每档 16 个请求，**输出 128 token**，`temperature=0`，
  关闭 thinking。
- **TTFT**：**6 次单 token 补全**延迟的中位数（代理值；框架没有 SSE）。
- **TPOT**：`(p50_latency − TTFT_proxy) / (completion_tokens − 1)`。
- **TPS**：该档位 `usage.completion_tokens` 总和 / 墙钟时间。
- `p50/p99` 为单请求端到端延迟。
- 第 8.1 节中的框架数据来自 `/tmp/opencode/sync_bench_cfg.py`；对等测试数值已存档于
  `like_for_like_result.json`（由控制台转录，原始 stdout 未保留）。
- Orchestrator 内部的 `E_perf_test` 是**不同的工作点**（c=1、45 个短请求、开启 msprof），
  单独列于第 6.2/8.5 节，**不是**主对比数字。

### 3.5 公平性控制

- 双方均使用 **FP16**、非量化。
- 双方均**关闭 thinking**：vLLM 通过 `chat_template_kwargs={"enable_thinking": false}`；
  生成的服务端默认 `enable_thinking=false`，并拒绝不支持的字段（HTTP 400）。
- 主要对比在**并发 1**（单流，严格对等）。vLLM 在 c=4/16 会进行 continuous batching；
  smoke 框架为单流 —— 对比时已注明该差异。
- 同一主机、同一 chip，`max_model_len`/`seq_len = 4096`，`temperature=0`，`max_tokens=128`。

### 3.6 服务配置

| | vLLM-Ascend 基线 | MetaInfer 第 4 轮 |
|---|---|---|
| 权重 | HF safetensors FP16 | F16 GGUF（`qwen3-1.7b-f16.gguf`，4,069,679,200 B） |
| 模型名 | `qwen3` | `qwen3-1.7b`（严格匹配；未知名称 → 400） |
| 并行 | TP=1 | 单 chip（`ASCEND_RT_VISIBLE_DEVICES=0`） |
| 最大长度 | 4096 | 4096（`seq_len`），prefill 分块 256 |
| 流式 | 是（标准运行）/ 关闭（对等测试） | **扩展前无 SSE**（`stream=true` → 400）；2026-10-28 已加入 SSE |
| 启动方式 | `vllm serve … --dtype float16 --tensor-parallel-size 1 --max-model-len 4096` | `serve.sh <port> [model]` → `build/metainfer_cpp_server` |

## 4. 输入与启动参数

MetaInfer 需求（`requirements.ascend.qwen3-1.7b.smoke.json`）：

- `target_hardware="Ascend 910C"`、`weight_format="F16 GGUF"`、`max_context_length=4096`、
  `cpp_standard="C++17"`、`features=[]`。
- `perf_target=Throughput`、`perf_reference=vLLM`、`perf_min_ratio=0.5`、`perf_concurrency=16`，
  输入 128 / 输出 128 token。
- `max_iterations=4`（字符串，通过 `req_field_int` 读取）。
- 构建约束：CMake；禁止联网下载；仅使用系统 CANN 库；单 NPU；通过系统自带的 `build.sh` 构建。
- 运行调优：`plan_timeout=5400 s`、`impl_timeout=32400 s`；重试会恢复 agent session。
- 评测提示词：`prompts.json`（6 条，`temperature=0`，`max_tokens=256`）。
- Harness 修复：`evaluate_framework.py` 中 `NpuMonitor._stop` → `_stop_evt`；`chat_template_kwargs`
  由环境变量控制（`EVAL_NO_THINKING=1`），避免发送给生成的服务端。
- 已加入硬件 profile `Ascend 910C`（`ascend-910c-cann`）：CANN 根目录
  `/home/developer/Ascend/ascend-toolkit/latest`、`target_arch=ascend910_93`、
  `soc_version=Ascend910_9362`、`collectives=hccl`；并接入 `hardware_profiles.yaml`、`form.yaml`
  和 `routing.yaml`。
- 新增并路由模型契约 `notebooks/model/qwen3/qwen3_1.7b_contract.md`；其中固定 L=28、
  KV dtype 为 FP32、tied embeddings 以及 G1 GGUF 偏移规则。

## 5. vLLM-Ascend 基线

### 5.1 流式（vLLM 标准数据）

模型 Qwen3-1.7B（FP16），TP=1，max-len 4096，关闭 thinking，正确性 **6/6**。
原始数据：`/mnt/workspace/backup/vllm_result2.json`。

| 并发 | 聚合 TPS | TTFT p50（ms） | TTFT p90（ms） | TPOT p50（ms） |
|---|---|---|---|---|
| 1 | **126.4** | **45.3** | 52.1 | **7.54** |
| 4 | 437.7 | 104.9 | 142.3 | 8.13 |
| 16 | **1347.8** | 361.3 | 363.2 | 9.05 |

汇总：TTFT p50 **54.5 ms**，decode 均值 **107.2 tok/s**，峰值 **1347.8 tok/s**，NPU 已使用
（AICore 峰值 61 %），0 错误。

### 5.2 非流式（原始协议；已被第 8.1 节取代）

> 下表使用会提前 EOS 的“ocean paragraph”提示词，仅保留作溯源；修正后的定长对比见第 8.1 节。

同一台机器，`stream=false`，输出 128 token，关闭 thinking。第 8.1 节使用此表。

| 并发 | 聚合 TPS | p50（ms） | p99（ms） |
|---|---|---|---|
| 1 | 121.87 | 640.6 | 727.3 |
| 4 | 394.81 | 769.5 | — |
| 16 | 1138.13 | 1093.1 | — |

TTFT 代理值（单 token 补全）：**30.9 ms**。0 错误。端点 `127.0.0.1:8003`，模型 `qwen3`。

### 5.3 已废弃的运行（thinking 开启 —— 截断伪影）

TTFT p50 31.9 ms，decode 135 tok/s，峰值 1376 tok/s，正确性 **5/6**。唯一失败项（`en_math`，
期望 `144`）是在 `max_tokens=64` 处 `<think>` 块被截断、答案尚未输出；其余 5 项“通过”只是因为
期望 token 出现在推理文本中。该结果已被第 5.1 节取代。

## 6. MetaInfer 生成结果

### 6.1 迭代情况

表中记录均属于最终（当前）这次尝试。运行中途两次短暂认证失败（第 3 轮首次尝试与一次空的第 4 轮）
单独列出。

| 轮次 | 结果 | 时长 | 阶段拆分 | 结果说明 |
|---|---|---|---|---|
| 1 | `logic_fail` | 78.8 min | A 32.0（2 次尝试）+ B 46.8 | 缺少 `CMakeLists.txt` / `serve.sh` / `src` / `include` |
| 2 | `logic_fail` | 66.4 min | A 42.6（2 次尝试）+ B 23.7 | 缺少 `serve.sh`、`src/main.cpp`、`src/engine.cpp`；12 个源文件 |
| 3a（空） | 认证失败 | 22.1 min | A 22.1 + B → 401 | JWT 过期；丢弃 |
| 4a（空） | 认证失败 | 0.9 min | A ×3 | JWT 过期；丢弃 |
| 3（有效） | `logic_fail` | 69.1 min | B 48.8 + C 10.7 + D 9.6 | 构建成功；**8/9 个 hard 用例返回 HTTP 500**（仅 1/9 通过） |
| 4 | **`success`** | **104.6 min** | B 20.0 + C 31.3 + D 17.8 + E 3.3 + F 32.1 | **8/8 hard 通过**；E_perf 78.71 tok/s；最终审计通过 |

观察：

- 第 1–2 轮失败在**产物完整性**，而非数值正确性：agent 大量调研 CANN API，在写完全部代码前耗尽预算。
  这两轮没有性能数据（从未进入 C/E 阶段）。
- 第 3 轮可编译、可启动服务，但推理路径在 8/9 个 hard 用例上返回 HTTP 500；C 阶段修复路径被跳过
  （没有可用的修复路由）。
- 第 4 轮定位到根因：**`EE1018` —— “no valid context is bound to the current thread”**
  （代码中没有任何 `aclrtSetCurrentContext` 调用）。修复方式是在每个 worker 线程绑定 ACL context
  且永不销毁；随后 C_test 以 8/8 hard 通过。
- 第 4 轮第一次 D 评审被解析为 “D review gate is missing; expected explicit PASS”，
  尽管评审实际写了 `## Verdict: PASS`（置信度 4/5）。这是**门禁/格式解析缺陷**。
  已修补验收正则，使其接受可选的 Markdown 标题（`orchestrator/acceptance.py:810`），
  并在 **C_test 处原地恢复**第 4 轮，重跑 C/D；复审输出裸 `Verdict: PASS`，
  最终审计于 17:30:38 以 `failures: []` 通过。

### 6.2 第 4 轮各阶段耗时

| 阶段 | 耗时 | 说明 |
|---|---|---|
| A_plan | ≈0（继承） | 恢复后复用已规划的产物 |
| B_implement | 20.0 min | 修复 ACL context 绑定 |
| C_test | 31.3 min | 8/8 hard，1 soft（判分假阴性） |
| D_review | 17.8 min | 复审 PASS，置信度 4/5 |
| E_perf_test | 3.3 min | c=1 下 78.71 tok/s，开启 msprof |
| F_perf_plan | 32.1 min | 355 行 `perf_plan.md`，包含现场复测 |

### 6.3 正确性（第 4 轮）

- 测试结果：**8/8 hard 通过**；唯一 soft 用例（`arith-basic`）被判失败，理由为
  `"response too short (heuristic)"`，但答案 **`56` 是正确的**。LLM judge 从未运行
  （三次尝试均为格式错误的 `opencode run --help` 调用），而 `oracle-report.json` 仍标注
  `judge_mode: "llm"`；所有理由都是 `heuristic: …`。**从语义上看模型是 9/9 正确。**
  不要为了迎合长度启发式而增加冗余输出。
- **7/7 个冻结套件**全部存在且 `passed: true`；`failed/missing/deferred_suites` 均为 `[]`。
- Oracle 用例平均 HTTP 延迟：**235.7 ms**；0 错误。
- 评审结论 **PASS**，置信度 **4/5**；**抄袭扫描干净**（vllm/sglang/tensorrt/llama.cpp/torch/hip/cuda/nccl
  等关键词零命中），**7,509 行**原创 C++17。

### 6.4 Token 用量（来自 `opencode.db`）

MetaInfer 不写 `token_budget.json`；cannbot 成本记为 0（内部）。以 opencode session DB 为准；
**所有** session 都使用 `Qwen3.8-Max`。≈ CNY 一列是按 Qwen-Max 档公开价格折算的
*等效商业价格*：缓存未命中输入 **¥6 / 1M**，缓存命中输入 **¥1.2 / 1M**，
输出+推理 **¥24 / 1M**（仅为估算；cannbot 本身免费/内部结算）。

| 轮次 | Session 数 | 输入（新增） | 输出 | 推理 | 缓存读取 | ≈ CNY |
|---|---|---|---|---|---|---|
| 1 | 26 | 3,561,568 | 688,960 | 629,391 | 140.35 M | 221.43 |
| 2 | 12 | 2,063,593 | 498,192 | 351,622 | 73.45 M | 120.92 |
| 3 | 13 | 1,753,109 | 317,797 | 228,248 | 53.83 M | 88.22 |
| 4 | 14 | 1,796,440 | 244,440 | 224,261 | 69.50 M | 105.43 |
| **合计（全部 session）** | **62** | **9,181,602** | **1,749,412** | **1,433,694** | **337.16 M** | **≈ 536** |

各轮 session 数包含少量 JWT 过期窗口产生的 `cannbot-error` session（0 token）。缓存读取占处理
token 的约 95 %。全量合计还包含同一约 24 小时窗口内更早那次丢失的运行。

### 6.5 时间线与认证中断

| 时间（CST） | 事件 |
|---|---|
| 11:00:47 | 第 1 轮开始 |
| 12:27:16 | 第 2 轮开始 |
| 13:51:13 | 第 3 轮开始（A_plan） |
| ≈14:09 | **Cannbot JWT 过期**（24 小时 TTL） |
| 14:13 | 第 3 轮 B 阶段以 401 失败；空的第 4 轮也失败（56.7 s） |
| 14:22:07 | 重新登录；从第 2 轮状态恢复，第 3 轮从 `B_implement` 重新开始 |
| 15:46:03 | 第 4 轮开始 |
| 16:29:53 | 第 4 轮首次运行被判失败（D 门禁解析） |
| 16:36:57 | 在 `C_test` 原地恢复（脚本 `/tmp/opencode/resume_iter4_c.py`） |
| 16:55:14 | 复审 PASS |
| 17:30:38 | 最终审计通过；第 4 轮 = `success` |
| ≈17:48–17:55 | 产物备份到 `/mnt/workspace/backup/` |
| ≈17:57 | NPU Pod 开始关机（`PHASE=STOPPING`） |

## 7. 生成的框架（第 4 轮）

### 7.1 实现事实

- C++17，CMake，**39+ 个源/头文件**，**7,509 行**原创代码。二进制：
  `build/metainfer_cpp_server`。
- 仅链接 `ascendcl opapi nnopbase runtime pthread dl`；无 CUDA/HIP/torch/vLLM 代码。
- HTTP 与 JSON 均为手写 POSIX 实现（`src/http_server.cpp`、`src/json.cpp`）。
- 端点：`/v1/models`、`/v1/chat/completions`；请求/响应兼容 OpenAI。
- `serve.sh <port> [model-path]`：前台运行，不 daemonize，无 mock 回退；默认模型为
  `/mnt/workspace/models/Qwen3-1.7B/qwen3-1.7b-f16.gguf`。
- **第 4 轮二进制无 SSE**：`stream=true` → `400 {"error":"stream=true is not supported; send stream=false"}`。2026-10-28 的扩展已加入 SSE（见隔夜补充报告）。
- 模型名严格匹配 `qwen3-1.7b`；不支持的字段/未知模型名 → HTTP 400。

### 7.2 能力边界（`/v1/models` 上报）

| 字段 | 取值 |
|---|---|
| `metainfer.capabilities` | `[]` |
| `max_active_requests` | 1 |
| `max_context_length` | 4096 |
| `num_layers` | 28 |
| `weight_format` | `f16_gguf` |
| `kv_dtype` | `fp32` |
| `attention_route` | `composed_aclnn_batch_matmul_softmax` |
| Paged KV / continuous batching / TP / speculative | **禁用** |

`RequestScheduler` 对整个生成过程持有一把独占互斥锁（`src/scheduler.cpp:30-42`）—— 符合冻结契约，
并非绕过实现。

### 7.3 模型加载与内存

- 模型加载 **1.924 s**；tokenizer 词表 151,936，EOS 151,645。
- GGUF：4,069,679,200 字节；311 个 tensor；`tensor_info_end=5,951,573`；`data_offset=5,951,584`
  （向上对齐到 32）；错误基址 `5,933,280` 被显式拒绝（门禁 G1）。
- 设备权重 **3,441,397,760 B**；FP32 KV **229,376 B/token × 4096 = 939,524,096 B**。
- 初始化后 HBM：**空闲 60.19 GB / 总计 65.79 GB**。
- 已正确处理 `tie_word_embeddings`：`output.weight` 与 `token_embd.weight` 逐字节一致；
  `lm_head` 复用该权重。
- 契约/蓝图写的是 36 层（错误）；实现使用 **28 层**，并由 GGUF 独立确认
  （`311 = 28×11 + 3`），且 KV 预算未超契约上限。

### 7.4 评审发现（均不阻塞；全文见 `state/logs/004/review.md`）

| 编号 | 严重度 | 发现 |
|---|---|---|
| I1 | HIGH | `--selftest-tokenizer` 为红（exit 1）：`main.cpp:212-213` 的 chat template 期望值过期（期望 `assistant\n\n\n\n`，但 thinking 关闭时模板会输出 `<think>` 标签），另有 4 个 special-token 断言失败。没有任何流水线阶段调用它，因此红门禁一直未被发现。 |
| I2 | HIGH | `test.sh` 与 `perf/` 不存在；性能阶段开始时完全没有测量工具（连续第二轮缺失）。 |
| I3 | HIGH | 当 `temperature > 0` 时，每个 token 在引擎锁内对全部 151,936 个词表做 `std::sort`。本次**未触发**（默认 `temperature=0.0`），但实测代价为 **+12.6 ms/token**；16 个客户端时会超过 60 s socket 超时。 |
| I4 | MEDIUM | 每个 token 下载 608 KB logits；`AscendOps::argmax_device` 已实现且数值已验证，但未接入服务路径（唯一调用点 `numeric_tests.cpp:422`）。 |
| I5 | MEDIUM | 每个 token 重建并重新上传 128×128 稠密 RoPE 矩阵（64 KB H2D，每层 2 次 BatchMatMul）。 |
| I6 | MEDIUM | Decode 受 launch 限制，仅为权重带宽 roofline 的约 24–25 %；每 token 约 821 次 host device 调用；无 QKV / gate-up 融合。 |
| I7 | MEDIUM | 共享 aclnn workspace 可在 kernel 仍在执行时被重新分配（扩容路径）—— 潜在设备端 use-after-free。 |
| I8 | MEDIUM | SIGTERM 无法进入优雅退出路径（信号掩码在 worker 线程创建后才安装）；退出码 143，关机日志为零。 |
| I9 | LOW/MED | Attention 为稠密实现而非 flash：C=256、S=4096 时 FP32 `scores/probs` 各 67 MB；每次 prefill 多 448 次 launch。数学已验证正确（`max_abs_err=0.000000`）。 |
| I10 | LOW | `max_prefill_tokens=256` 使 workspace 随分块尺寸呈 O(C·S) 增长；不要臆测性调大。 |
| I11 | LOW | `worker_threads=4` 对并发 16；12 个 fd 在 `pending_` 等待。c=16 最坏 19.7 s（< 60 s），当前不构成超时。 |
| I12 | LOW | `plan_manifest.json` 过期（`iteration: 2`），并残留开发产物（`num.err`、`num.json`、`smoke.*.log`）。 |
| — | — | Soft 用例判分假阴性（`56` 正确，被判“太短”）；LLM judge 从未运行。不要“修”模型。 |

已确认正确、不要回退的决策：`num_layers=28`、FP32 KV 未超预算、tied embeddings、G1 偏移算术，
以及简洁作答行为。

## 8. 结果 —— MetaInfer 框架 vs vLLM-Ascend

### 8.1 对等对比（定长，2026-10-28 修正）

双方使用同一提示词（长枚举请求）且 `max_tokens=128`；所有档位的 16 个请求均返回
`finish_reason="length"`，因此每次比较都严格使用 128 个输出 token（无 EOS 截断）。

| 指标 | vLLM-Ascend | MetaInfer 第 4 轮 | 比值（MI/vLLM） |
|---|---|---|---|
| 正确性 | 6/6 | 8/8 hard（语义上 9/9） | — |
| **TPS @ c=1，非流式** | 131.4 | 113.7 | **0.86×** |
| **TPS @ c=1，流式** | 127.7 | 112.6 | **0.88×** |
| **TTFT @ c=1，流式** | 32.3 ms | **14.6 ms** | 0.45×（MI 更快） |
| TTFT 代理 @ c=1（单 token） | 29.6 ms | **12.1 ms** | 0.41×（MI 更快） |
| **TPOT / ITL @ c=1，流式** | 7.60 ms | 8.64 ms | **1.14×（MI 更慢）** |
| Decode 斜率（16→256 tok） | 7.4–8.1 ms/tok | 8.6–9.1 ms/tok | 1.14× |
| p50 @ c=1，非流式 | 956.3 ms | 1119.9 ms | 1.17× |
| p99 @ c=1，非流式 | 1086.1 ms | 1201.5 ms | 1.11× |
| TPS @ c=4，非流式 | 410.9 | 115.2 | 0.28× |
| **TPS @ c=16，非流式** | 1294.7 | 113.7 | **0.088×** |
| TPS @ c=16，流式 | 959.9 | 113.9 | 0.12× |
| p50 @ c=16，非流式 | 1559 ms | 9723 ms | 慢 6.2× |
| 错误数 | 0 | 0 | — |

**测量修正。** 2026-10-27 版报告在“ocean paragraph”提示词上报告框架 p50 537 ms、TPOT 4.13 ms。
该回答在约 59 token 处因 EOS 停止，聚合 TPS 用了更少的 token，而 TPOT 却把 (537 − 13) ms 除以 127，
从而得出“比 vLLM 更快”的错误 TPOT。上面的定长运行消除了这两个误差。TTFT 优势是真实的
（固定服务开销更低）；TPOT 优势并不存在。公平性说明：同一提示词框架编码为 66 个 token，
vLLM 为 43 个，因为 `chat_template.cpp` 使用 FIM 占位符而非 `<|im_start|>`/`<|im_end|>`；
这给框架增加约 2 ms prefill，因此其 TTFT 优势若按同 token 数比较只会更大。评估精细 TTFT
差异前应先修正模板。

### 8.2 解读

- **单流（c=1）下框架“首 token 更快、吞吐略低”**：TPS 0.86–0.88×，
  **TTFT 14.6 ms vs 32.3 ms（0.45×）**，但**每 token 延迟 8.64 ms vs 7.60 ms（慢 1.14×）**，
  p50 1120 ms vs 956 ms。旧稿“MI 的 TPOT 更快”是 EOS token 计数伪影（见第 8.1 节修正）。
- **c≥4 时 vLLM 大幅领先**（410.9 / 1294.7 vs 115.2 / 113.7 tok/s），因为它执行 **continuous
  batching**；smoke 框架为单流，只能排队。
- 生成的框架现在支持 **SSE 流式输出**，因此上表的 TTFT/ITL 是真实流式值（这是第 4 轮之后
  新增的，见隔夜补充报告）。vLLM 标准流式运行（第 5.1 节）仍是原始协议的参考。
- 内部 `E_perf_test`（78.7 tok/s、p50 265 ms、p99 3139 ms、0 错误）是**不同的工作点**
  （c=1、短输出、开启 profiler），不应直接比较（第 8.5 节）。

### 8.3 并发差距的原因（算术问题，而非单算子缺陷）

`RequestScheduler` 对整个生成过程持有一把独占互斥锁。c=16、128/128 时，一个请求约 1.22 s
（约 4 ms prefill + 128 × 9.5 ms decode），16 个请求串行约 19.5 s，聚合约 104 tok/s ——
实测 c=1/4/16 为 95 → 104.1 → 104.0 tok/s，完全持平。第 16 个客户端等待约 19.7 s，
仍在 60 s socket 超时之内。**在 batching 禁用时，c=16 的 `perf_min_ratio=0.5` 在算术上不可达**
（能力集不匹配，符合预期）。该问题已上升到 orchestrator 层面处理，而不是在代码里绕过。

### 8.4 内部分析（现场复测，`perf_plan.md`）

- 流水线自身的 E 阶段**从未跑过冻结工作点**（c=16、128/128）；`perf_plan.md` 已明确指出这一点。
- 干净的单流 decode：**9.5 ms/token ≈ 105 tok/s**（不是 78.71 —— 见第 8.5 节）。
- **Host CPU 是瓶颈**：每次 decode 9.478 ms 中有 8.135 ms 在 host = **单核 85.8 %**；
  每 token **821 次 host device 调用**（其中约 760 次为两阶段 aclnn `GetWorkspaceSize` + launch），
  平均 **≈9.9 µs/次**。
- Decode 斜率对上下文长度几乎持平：S≈95 时 8.97 ms/token → S≈1064 时 10.39 ms（KV 扩大 11×
  仅增加 16 %），说明在该规模下**不是**带宽或 attention 受限。定长 harness 测得 8.6–9.1 ms/token；
  vLLM 测得 7.4–8.1 ms/token。
- 设备 roofline：每 token 重读 3.44 GB 权重 / 约 1.6 TB/s ≈ **2.15 ms/token ≈ 465 tok/s**；
  实测 device-busy ≈ 5.7 ms → 有效约 600 GB/s，约为 roofline 的 **24–25 %**。通过 launch 削减
  与融合，第 5 轮现实上限为 **4.0–5.0 ms/token（200–250 tok/s，1.9–2.4×）**。
- Prefill 边际成本 **0.097 ms/token**（114 tok 用时 17.2 ms）；decode 占 128/128 请求的 99.6 %。
- 冷启动：**首请求 1,136 ms，稳定后 40 ms**（aclnn tiling 懒编译 + workspace 首次触达），
  这解释了 p99 = 3,139 ms 的离群值。Warmup 必须覆盖真实提示词的 shape。
- 采样：`temperature 0.0 → 0.7` 时 **12.3 → 24.9 ms/token**（+12.6 ms）；`top_k=40` 无额外悬崖
  （13.0 ms）。
- c=16 最坏延迟 **19.68 s**；HBM 空闲 60.19 GB / 65.79 GB。

### 8.5 为什么 E_perf（78.71）与 harness（113.7）不同

`perf_report.json` 记录的是 **c=1**、45 个异构短请求（平均约 20 输入 / 55 输出），且**开启
msprof aicore 采样**；聚合 TPS 用总输出除以总墙钟，短请求下 prefill/HTTP 开销占比很高。
干净的对等 harness 使用定长 128/128 且不挂 profiler，测得 **113.7 tok/s**（单副本），不是 78.71。
profiler 也没有导出算子汇总（只有 640 MB 原始切片），既没有收益又干扰了数字。
**下一轮应以 9.5 ms/token（105 tok/s）为基线。**

## 9. 注意事项与有效性威胁

- **流式/代理值**：修正后的第 8.1 节使用框架的真实 SSE TTFT/ITL（第 4 轮之后新增的扩展）。
  2026-10-27 版报告的非流式 TPOT 4.13 ms 已作废：它把 (537 − 13) ms 除以 127 token，而回答实际在
  约 59 token 处停止。
- **权重格式**：基线为 HF FP16，MetaInfer 为 F16 GGUF —— 两者都是同一 checkpoint 的 16-bit
  非量化权重，可能存在细微数值差异。
- **c>1 时能力集不匹配**：vLLM continuous batching vs 单流 smoke。
- **绝对数字依赖主机**；只有同机比值有意义。
- **判分**：LLM judge 从未运行，所有判分均为 heuristic。soft 失败是假阴性。
- **运行元数据不一致（仅影响观感）**：`run.json` 仍保留恢复前审计留下的 `notes`
  （`"iteration status is 'failed'"`、`"D_review outcome is 'logic_fail'"`），
  但 `finished=true`、`final_status=success`，且 17:30:38 的最终审计事件以 `failures: []` 通过。
- **溯源缺口**：对等测试数值由控制台转录到 `like_for_like_result.json`，原始 stdout 未存档
  （vLLM 流式运行已完整存档于 `vllm_result2.json`）。
- **环境不稳定**：72 GiB cgroup OOM 风险、Pod 重调度、30 分钟空闲关机、24 小时 JWT ——
  已通过 keepalive、`--no-sync` 和 CPU 备份缓解。
- **仅使用了一个 chip**；TP=2 已配置（`requirements…tp2.json`）但从未运行。

## 10. 状态、产物与恢复方式

**状态**：第 4 轮成功（8/8 hard、7/7 套件、评审 PASS）；基线已采集；报告已定稿；
**NPU Pod 已关机**。卡时在 `Stopped` 状态停止计费。2026-10-28 已在原框架上原地扩展
（SSE + 多副本服务）并重新测量；见隔夜补充报告。

产物（CPU 安全存储，`/mnt/workspace/backup/`）：

| 项目 | 路径 | 大小 / 说明 |
|---|---|---|
| 生成的框架（第 4 轮） | `final_iter4_framework/004/` | 2.8 GB；源码、`CMakeLists.txt`、`serve.sh`、`perf_plan.md`、`build/metainfer_cpp_server` |
| 运行状态 + 日志 | `final_smoke_state/` | 19 MB；`iterations/001..004.json`、计划/评审/oracle 日志、`run.json` |
| GGUF 模型 | `final_models/Qwen3-1.7B/` | 4,069,679,200 B（3.79 GiB） |
| HF 模型 | `final_models/Qwen3-1.7B-hf/` | 3.8 GB |
| 报告 | `PRELIM_EXPERIMENT_REPORT.md`（+ `.zh.md`） | 仓库内亦有 |
| 对等测试基准 | `like_for_like_result.json` | 转录数值与协议 |
| vLLM 原始结果 | `vllm_result2.json`（流式、无 thinking）、`vllm_result.json`（已废弃） | 完整 harness JSON |
| 产物索引 | `ARTIFACTS.md` | 路径 + 恢复步骤 |
| 较早快照 | `iter4_final_1736/`、`iter4_framework_1618/`、`smoke_run_1420/`、`smoke_workspace_1400/` | 历史 |

恢复步骤：

1. 启动配对的 NPU Pod；用 `remote_tool.sh exec --no-sync --command 'npu-smi info'` 验证。
   **始终使用 `--no-sync`**；默认的 `rsync --delete` 会清空 Pod 独有文件。
2. 若为新 Pod，重装 NNAL/ATB：`bash tools/install_nnal.sh`。
3. 若 Pod 被重建，从 `backup/` 恢复框架与模型。
4. 启动框架：`bash final_iter4_framework/004/serve.sh <port>`（模型默认指向 GGUF 路径）；
   vLLM：见 `tools/serve_vllm.sh`（PORT、HF 模型、`--dtype float16 --tensor-parallel-size 1`）。
5. 复现对等扫描：`SYNC_BASE=... SYNC_MODEL=qwen3-1.7b python3 sync_bench_cfg.py`。

## 11. 下一步

- ✅ 第 4 轮成功；✅ vLLM 基线已采集；✅ 事后 **SSE + 4 副本代理**
  （c=16 约 293 tok/s，`npu_used=True`；见 `OVERNIGHT_REPORT_2026-10-28.zh.md`）。

1. **启用 continuous batching + paged KV**（真正的 B>1），进行公平的高并发对比。注意这是
   **契约变更**：batching/paged KV/TP 当前属于禁用能力；在这些能力禁用时，c=16 的
   `perf_min_ratio=0.5` 无法达成。下一轮前需以书面形式上调该比值或调整能力集。
2. **增加 ACLGraph 等价的 decode 图捕获与算子融合**，缩小每 token 差距。
3. **修复高价值缺陷**（按评审优先级）：I3 采样器提前返回、I4 设备端 argmax、I6 QKV/gate-up 融合、
   I5 RoPE 查表、I2 `test.sh`/`perf/bench.py`、I8 SIGTERM 掩码、I7 workspace 同步、
   I1 tokenizer 自测。预计单流可获得 1.9–2.4× 提升（在 roofline 之前）。
4. **正确复测冻结工作点**：c=16、128/128，每档 ≥3 次运行、≥3 次 warmup；将 decode 斜率与聚合
   TPS 分开报告（提前 EOS 的请求会污染聚合值）。
5. **提高 `max_iterations`** 以继续改进 —— 无需重建。

### 无需重建即可扩展迭代

在已完成的运行上重新调用 orchestrator 时，`pipeline.run()` 会清除终止标志 `finished`，
并**保留**现有 `iterations/`、workspace 与 timeline；`max_iterations` 会从 `requirements.json`
重新读取（`_resolve_max_iterations`）。因此：

1. 在 `requirements.json` 中调大 `max_iterations`（例如 4 → 8）。
2. 对同一 `--run-dir` 重新调用 orchestrator。它会清除 `finished`、保留历史，并带着既有计划、
   复盘和 agent session 上下文开始第 N+1 轮。

无需从零重建。此前那次状态丢失是 `rsync --delete` 同步 bug 导致的，不是 orchestrator 的问题。
