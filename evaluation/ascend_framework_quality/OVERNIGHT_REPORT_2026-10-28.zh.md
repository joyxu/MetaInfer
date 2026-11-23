# 隔夜工作报告（2026-10-27 21:00 – 2026-10-28 09:00）

> **状态：全部三项任务已完成；第 5 轮 MetaInfer 迭代作为附加项在后台运行。**
> 工作窗口：2026-10-27 21:00 – 2026-10-28 09:00（CST）。报告定稿：2026-10-28 09:00。
> 环境：Ascend 910C（1 卡 2 chip）、CANN 9.2.0、Qwen3-1.7B、FP16、单 chip 测量。
> 所有性能数字均为同机、`temperature=0`、关闭 thinking、固定 128 输出 token、每档 16 请求。

## 0. 执行摘要

1. **“TPS 低但 TTFT/TPOT 高”部分成立，且并不矛盾。**
   - **TTFT 更低是真实的**：框架流式 TTFT **14.6 ms**，vLLM **32.3 ms**（0.45×）。
   - **TPOT 更高是测量伪影**：旧稿的 4.13 ms 来自一个在约 59 token 处 EOS 的回答，
     却除以了 127 个 token。定长复测后框架 ITL **8.64 ms**，vLLM **7.60 ms**（框架慢 1.14×）。
   - **TPS 更低也是真实的**：c=1 框架 113.7 vs vLLM 131.4 tok/s（0.86×），正好由每 token
     慢 14 % 解释。
   - 机制：框架固定服务开销低（单进程、无 IPC/调度队列）→ TTFT 低；但每 token 约
     **821 次 host device 调用**、无 ACLGraph/融合 → 每 token 慢。

2. **架构差异的根因是“服务架构”，不是单个 kernel。**
   - vLLM：continuous batching + PagedAttention + ACLGraph + 融合算子 + 设备端采样 +
     API/EngineCore 双进程。
   - 框架：B=1、单锁串行、连续 KV（FP32）、逐原语 aclnn、host 采样、单进程。
   - c=1 差距（约 14 %）来自每 token 的 launch/算子效率；c=16 差距（8–11×）来自
     **无法 batching**。详见 `VLLM_VS_FRAMEWORK_ARCH.zh.md`。

3. **可以在第 4 轮基础上原地扩展，无需从零重建；已完成 SSE + 高并发（数据并行）扩展。**
   - SSE 流式：C++ 实现，支持 `chat/completions`，UTF-8 安全增量、usage、`[DONE]`；
     真实 TTFT 可测。
   - 高并发：`serve_multi.sh` + `tools/proxy.py`，每 chip 1–2 个副本、TCP 级 least-connections。
     c=16 聚合：1 副本 113.7 → 2 副本 **240** → 4 副本 **293** → 6 副本 **314** tok/s。
   - 仍不是 continuous batching；B=1 的本质未变，这是下一阶段的架构工作。
   - MetaInfer 原地续跑机制已验证（提升 `max_iterations`、保留 iterations/workspace、
     复制上一轮代码），并已在副本上启动第 5 轮作为附加优化实验。

4. **验证**：数值测试 11/11 通过；`evaluate_framework.py` 6/6 正确、`verdict pass`、
   `npu_used=True`；SSE 中文输出正确；SIGTERM 优雅退出码 0；4 副本 c=4 连续 8 轮
   0 错误。

## 1. 环境恢复与注意事项

- 控制面显示 NPU Pod `PHASE=RUNNING`（同一 pod，`/mnt/workspace` 数据保留）。
- `/mnt/workspace/models/Qwen3-1.7B/qwen3-1.7b-f16.gguf` 只有 **1.62 GB**（截断）；
  从 `/mnt/workspace/backup/final_models/` 恢复为完整 **4,069,679,200 B**；HF 权重一并恢复。
- 框架从 `backup/final_iter4_framework/004` 恢复到 `runs/smoke/workspace/004`，
  `backup/final_smoke_state/state` 恢复到 `runs/smoke/state`。
- 重新安装 NNAL/ATB 9.2.0（vLLM 依赖）：`tools/install_nnal.sh`，`source
  /home/developer/Ascend/nnal/atb/set_env.sh`。
- **Python 环境漂移**：`/opt/buildtools/python-3.12.9/bin/python3.12` 实际报告 3.12.3，
  与 3.12.9 的 `_ctypes` 扩展 ABI 不一致，`import ctypes` 报
  `undefined symbol: _PyErr_SetLocaleString`；同时 `.local` 下 `pydantic` 缺失。
  解决：`pip install "pydantic>=2.0"`（2.14.1），并在启动 MetaInfer 时设置
  `LD_PRELOAD=/opt/buildtools/python-3.12.9/lib/libpython3.12.so`。
  这是本 pod 的已知环境问题，下次重建 pod 需检查。
- vLLM-Ascend 0.11.0 可正常启动（修复后）；框架 C++ 二进制不依赖 Python，正常。

## 2. 任务 1：TTFT/TPOT 悖论的复核

### 2.1 旧结论

旧报告（2026-10-27 版）称：框架 TPS 0.88×，但 TTFT 0.42×、TPOT 0.86×（框架更快），
因此“TPS 低但 TTFT/TPOT 高，似乎不太可能”。

### 2.2 复核方法

- 旧协议使用 “Write a short paragraph about the ocean.”，`max_tokens=128`；模型在约
  **59 token** 处自然 EOS，16 个请求并非都生成 128 token。
- 旧 TPOT 公式为 `(p50_latency − TTFT_proxy) / (completion_tokens − 1)`，但代码里
  `completion_tokens` 被**假定为 128**，而不是每请求实际 `usage.completion_tokens`。
  `(537 − 13) ms / 127 = 4.13 ms`，而 `(537 − 13) ms / 58 ≈ 9.0 ms`。
- 新协议：使用长枚举提示词（“Write the integers from 1 to 500…”），使所有请求在
  `max_tokens=128/256` 处被 **length** 截断；逐请求记录 `usage.completion_tokens`；
  用 16→32→64→128→256 的延迟斜率单独测 decode；再用 SSE 测真实 TTFT/ITL。

### 2.3 定长复测结果

| 指标 | vLLM-Ascend | MetaInfer iter-4 | 比值 |
|---|---|---|---|
| TPS @ c=1（非流式） | 131.4 | 113.7 | 0.86× |
| TPS @ c=1（流式） | 127.7 | 112.6 | 0.88× |
| TTFT @ c=1（流式，真实） | 32.3 ms | **14.6 ms** | 0.45× |
| TTFT 代理（单 token） | 29.6 ms | **12.1 ms** | 0.41× |
| TPOT / ITL @ c=1（流式） | 7.60 ms | 8.64 ms | **1.14×（框架更慢）** |
| Decode 斜率（16→256） | 7.4–8.1 ms/tok | 8.6–9.1 ms/tok | 1.14× |
| p50 @ c=1（非流式） | 956.3 ms | 1119.9 ms | 1.17× |
| p99 @ c=1（非流式） | 1086.1 ms | 1201.5 ms | 1.11× |
| TPS @ c=4（非流式） | 410.9 | 115.2 | 0.28× |
| TPS @ c=16（非流式） | 1294.7 | 113.7 | 0.088× |
| TPS @ c=16（流式） | 959.9 | 113.9（1 副本）/ 292.9（4 副本） | 0.12× / 0.31× |
| p50 @ c=16（非流式） | 1559 ms | 9723 ms | 6.2× 慢 |

所有 16 个请求、所有档位的 `finish_reason` 均为 `length`，无 EOS 截断。

### 2.4 解释：为什么“TTFT 低、每 token 慢”是自洽的

- **TTFT 由固定开销主导**。框架是单进程：HTTP 解析 → 模板/编码 → prefill（66 token 约
  1–3 ms）→ 首个 token；没有 IPC、调度队列、独立 tokenizer 进程。vLLM 的
  FastAPI + EngineCore IPC + scheduler step + tokenizer + 首次 detokenize 约 30 ms。
- **每 token 由 host dispatch 主导**。框架每 token 约 821 次 host device 调用
  （约 760 次两阶段 aclnn `GetWorkspaceSize` + launch），每次约 9.9 µs，host CPU
  占单核约 86 %；vLLM 用 ACLGraph 把整个 decode step 捕获，host 只 dispatch 一次，
  并用融合算子/设备采样。
- **c>1 由 batching 主导**。框架单锁使 aggregate ≡ single-stream；vLLM 16 条序列共享
  一次权重读取和一次 launch 序列。
- **模板差异（公平性说明）**：同一长提示词，框架 `prompt_tokens=66`，vLLM `prompt_tokens=43`。
  原因是 `src/chat_template.cpp` 使用了 `<|fim_prefix|>` / `<|fim_middle|>` 作为占位符，
  而它们在该 GGUF 中被当作普通文本（每个拆成多个 BPE），官方模板应使用
  `<|im_start|>` / `<|im_end|>`。这给框架多约 23 个 prefill token（约 2 ms），
  因此 TTFT 优势若按同 token 数比较只会更大；但模板本身是非标准的，建议后续修正
  （见 §4.6）。
- 因此：**TTFT 优势真实，TPS/TPOT 劣势也真实**；它们由不同机制解释，不矛盾。
  旧稿的“TPOT 优势”是 EOS token 计数错误。

### 2.5 结论

- “TPS 低但 TTFT 高” → **成立**，原因是固定开销 vs 每 token 效率。
- “TPOT 高（更快）” → **不成立**；定长复测框架每 token 慢 14 %。
- 原报告 §8.1 已修正（英文 + 中文），旧 `like_for_like_result.json` 标记为 superseded，
  新数据在 `fixed_length_result.json`。

## 3. 任务 2：vLLM 与生成框架的架构对比

完整对比见 `VLLM_VS_FRAMEWORK_ARCH.zh.md`。核心差异：

| 组件 | vLLM-Ascend 0.11.0 | 生成框架 | 性能后果 |
|---|---|---|---|
| 调度 | continuous batching，token budget，chunked prefill，preemption | 单锁串行，B=1 | c>1 差距的决定因素 |
| KV | PagedAttention，block table，前缀缓存 | 连续 4096/序列，FP32 | 无法拼 batch；长上下文 KV 2× |
| 执行 | ACLGraph 捕获 decode step | 逐算子 eager aclnn | 每 token 慢约 14 % |
| 算子 | 融合/专用 RMSNorm/RoPE/SiLU/attention | 逐原语组合 | launch 数 821/token |
| 采样 | 设备/torch sampler | host argmax + 608 KB D2H（已改设备 argmax） | 原 0.3–0.6 ms/token |
| 进程 | API 进程 + EngineCore 进程 | 单进程 + 线程池 | vLLM TTFT +约 20 ms |
| 流式 | 增量 detokenize + SSE | 本次新增 SSE | 已对齐 |
| 并行 | TP/DP/EP + HCCL | 单 chip；本次多副本数据并行 | 2–2.75×，仍非 batching |
| KV dtype | 默认随模型 FP16 | 硬编码 FP32 | 长上下文带宽 |

**因果结论**：

- c=1 的 14 % 差距：框架每 token 8.6–9.1 ms vs vLLM 7.4–8.1 ms，来自 821 次 launch、
  无 ACLGraph、无融合、host 采样；不是某个算子“算错/算慢”。
- c=16 的 8–11× 差距：vLLM 的 16 条序列共享一次权重读取（3.44 GB/step）和一次 launch
  序列；框架 16 次串行，aggregate 持平在约 114 tok/s。
- 多副本只能把“单锁”变成“每副本一把锁”：2 副本 2.0×、4 副本 2.6×、6 副本 2.75×；
  同 chip 多副本会争 AICore/HBM，ITL 从 8.2 ms 升到 13.3/18.2 ms。

## 4. 任务 3：第 4 轮之后的原地扩展

### 4.1 可行性结论：**可以，无需从零重建**

- 第 4 轮代码是模块化的（HTTP / OpenAI API / engine / scheduler / runtime / ops /
  sampler / KV 分离），可以直接在 `workspace/004` 的副本上修改。
- 我们在 `/mnt/workspace/work/framework_ext` 复制第 4 轮源码，**构建成功**，
  数值测试 11/11 通过，说明扩展没有破坏核心。
- MetaInfer 本身也支持原地续跑：
  - `pipeline.run()` 在已完成任务上清空 `finished`，保留 `iterations/`、workspace、
    timeline（`orchestrator/pipeline.py:288-315`）。
  - `_resolve_max_iterations()` 从 `requirements.json` 重新读取上限（`:2096`）。
  - `open_iteration(n>1)` 会把上一轮代码目录复制到新一轮（`metainfer/orchestrator/
    iteration.py:145-170`）。
  - 因此提升 `max_iterations` 后重新调用 orchestrator 即可 “N+1”，不需要重建。
- 由于直接扩展可行（且更快），本轮**没有把“再跑多轮”作为主路径**；作为附加项，
  我们在 `runs/iter5` 的副本上启动了第 5 轮（见 §4.5），用于验证续跑机制并尝试优化。

### 4.2 已实现的 SSE 流式

代码改动：

- `include/metainfer/engine.hpp` / `src/engine.cpp`：
  - 新增 `generate_stream()` 与 `StreamCallback`；
  - 在生成循环内逐 token 解码，取 **最长合法 UTF-8 前缀**，只发送完整字符，避免
    byte-level BPE 把多字节汉字截断；
  - 回调返回 false 时中止生成（客户端断开）。
- `include/metainfer/http_server.hpp` / `src/http_server.cpp`：
  - `HttpResponse` 新增 `stream` / `stream_body`；
  - 服务端发送 `Transfer-Encoding: chunked` 的 `text/event-stream`；
  - 每帧 `data: {...}\n\n`，结束 `0\r\n\r\n`。
- `src/openai_api.cpp`：
  - `parse_common` 接受 `stream`、`stream_options.include_usage`；
  - `/v1/chat/completions` 与 `/v1/completions` 输出 OpenAI 兼容 SSE：
    role chunk → content chunks → finish chunk →（可选）usage chunk → `[DONE]`。
- `src/main.cpp`：
  - worker 线程 4→16（配合并发/流式连接）；
  - SIGTERM/SIGINT 处理改为“进程级 `sigaction` + accept loop 轮询”，修复了
    原框架 `SIGTERM` 退出码 143 的问题；实测 **exit 0**，日志出现
    `shutdown signal observed` / `accept loop exited`。
- `src/sampler.cpp`：`top_k<=0 && top_p>=1` 时跳过 151,936 元素的 `std::sort`
  （避免 temperature>0 时的 100 s 悬崖）。
- `src/qwen3_runtime.*`：greedy 路径增加设备端 `aclnnArgMax`，下载 8 B 而不是 608 KB
  logits（实测中性：多一次 launch，省一次 D2H，二者相抵）。
- `CMakeLists.txt`：`-O2` → `-O3`（实测中性/略好）。

验证：

- `curl -N` SSE 输出正常，含 `[DONE]`；中文 delta 为完整 UTF-8（例如 “中国”）。
- `evaluate_framework.py` 使用流式协议：6/6 正确、`verdict pass`。
- SIGTERM 测试：`EXIT_CODE=0`。

### 4.3 已实现的高并发（数据并行）

- `serve_multi.sh`：按 `CHIPS`（默认 `0 1`）与 `replicas_per_chip` 启动多个
  `metainfer_cpp_server`，每个副本独立 ACL context；启动前若二进制不存在会先构建一次
  （避免多副本并发构建竞争）。
- `tools/proxy.py`：TCP 级 least-connections 代理（带失败重试），**不解析 HTTP**，因此对 SSE/chunked
  透明；一个客户端连接固定到一个后端。
- `stop_multi.sh`：停止所有副本与代理。

结果（固定 128 token，单流/流式，c=1/4/16）：

| 配置 | c=1 TPS | c=4 TPS | c=16 TPS | c=16 TTFT p50 | c=16 ITL p50 |
|---|---|---|---|---|---|
| 1 副本（单 chip） | 112.6 | 114.5 | 113.9 | 8396 ms | 8.47 ms |
| 2 副本（每 chip 1 个）+ 代理 | 115.1 | 229.8 | **239.8** | 3749 ms | 8.08 ms |
| 4 副本（每 chip 2 个）+ 代理 | 111.2 | 289.5 | **292.9** | 2602 ms | 13.26 ms |
| 6 副本（每 chip 3 个，直连） | — | — | **314.5** | 2367 ms | 18.23 ms |
| vLLM（参考） | 127.7 | 420.6 | **959.9** | 368 ms | 9.21 ms |

非流式聚合与流式接近（2 副本 c=16 215.6；4 副本 c=16 289.8）。

**解读**：

- 2 副本（跨 chip）是“保 ITL”的配置：约 2.1× 吞吐，ITL 仍 8.1 ms。
- 4 副本是“保吞吐”的配置：约 2.6×，c=4 TTFT 仅 21.3 ms；但同 chip 两副本争用，
  ITL 升到 13.3 ms。
- 6 副本收益递减（2.75×），ITL 18.2 ms。
- 与 vLLM 仍有 3.3×（4 副本 vs vLLM 流式 c=16）差距；这不是加副本能解决的，
  必须做 continuous batching + paged KV。

### 4.4 验证汇总

| 项 | 结果 |
|---|---|
| 数值测试 `qwen3_numeric_tests` | **11/11 PASS**（含 greedy、prefill/decode、GQA、RoPE、KV、权重指纹） |
| `evaluate_framework.py`（4 副本代理） | **6/6 正确**，`verdict pass`，`npu_used=True`，吞吐 269.9 tok/s（harness 口径） |
| SSE 中文 | 正确（完整 UTF-8） |
| SSE vs 非流式 | 同一提示词输出**逐字节一致**，`usage.completion_tokens=47` 正确 |
| 客户端断开 | 流式中途断开后，服务仍正常；下一请求 200（44 ms） |
| 长上下文 | 约 1000 token prompt + 48 输出：200，TTFT 1.08 s |
| SIGTERM | **exit 0**，优雅退出日志 |
| `temperature=0.7` / `top_k=40` | 无 100 s 悬崖；64 token 约 0.8 s |
| 稳定性 | 4 副本 c=4 连续 8 轮，0 错误，277–294 tok/s；c=16 连续 8 轮，288–296 tok/s，0 错误 |
| 故障切换 | 杀掉 4 副本中的 1 个后，代理自动重试，全部请求 0 错误（3 副本约 229 tok/s） |
| 错误率 | 所有基准 0 错误 |

### 4.5 附加：MetaInfer 第 5 轮

- 在 `runs/iter5`（`runs/smoke` 的副本）上，将 `max_iterations` 提升到 5，
  清空 `resolved_requirements.json` 以重新冻结能力契约，重新调用 orchestrator。
- 22:08 启动，`current_iteration=5`、`current_phase=A_plan`；用于验证“第 4 轮后原地续跑”
  并尝试让 agent 按 `perf_plan.md` 的 P0/P1 继续优化。
- 结果在 09:00 前更新到本报告 §4.5.1（若未完成则保留“运行中”状态）。

#### 4.5.1 第 5 轮结果

- **时间线**：22:08 A_plan 开始（20.4 min）→ 22:28 B_implement（30.1 min）→ 22:58 C_test。
- **C_test 结果**：B 阶段实际落地了部分 P0/P1：I7 workspace grow 前同步、sampler 无截断早退、
  SIGTERM/worker 链；**未落地** descriptor cache、QKV/gate-up 融合、设备 argmax、启动 warmup。
  第一次构建失败（`main.cpp` 两个编译错误）。
  C 调试器在 **600 s** 超时被杀（`failure_mode=infra`），迭代 5 被标记
  `failed / replan`。
- **最终审计**：由于 `max_iterations=5` 已耗尽，orchestrator 用**稳定候选（iteration 4）**
  通过最终审计（`used_stable_candidate=true, audited_iteration=4, latest_iteration=5`），
  `run.json` 的 `final_status=success` 指的是第 4 轮，**不是第 5 轮**。
- **人工补救验证**：第 5 轮源码在 implementer 后续修订后可以构建；我们手动执行
  `bash build.sh` 成功，`qwen3_numeric_tests` **11/11 PASS**。
- **性能对比（同 chip 1，非流式，固定 128 token，3 次）**：
  - 第 5 轮：110.0 / 113.2 / 113.6 tok/s，p50 约 1110–1121 ms；
  - 我们的扩展版：114.8 / 118.4 / 114.3 tok/s，p50 约 1071–1111 ms。
  - 第 5 轮**没有提升**（约慢 1–3 %），因此**未采纳**；最终版本仍是第 4 轮 + 我们的扩展。
- **结论**：MetaInfer 的“第 4 轮后原地续跑”机制本身工作（成功创建 iteration 5、复制 004、
  执行 A/B/C），但本轮实际落地的改动没有带来收益；这从侧面说明 host dispatch 仍是主瓶颈，
  仅靠同步/采样器/信号层面的修补不足以突破。descriptor cache、QKV/gate-up 融合、设备 argmax
  仍需在后续迭代中单独验证；真正的突破口仍是 batching/PagedAttention 或 ACLGraph 级别的改造。

#### 4.5.2 Descriptor cache 原型（未采纳）

- 在独立副本 `framework_desc` 中实现全局不可变 `aclTensor` 描述符缓存
  （按 `(ptr, dtype, dims, strides, storage)` 复用），用于削减每 token 约 3000 次
  `aclCreateTensor`/`aclDestroyTensor`。
- `qwen3_numeric_tests` **11/11 PASS**。
- 性能（同 chip 1，c=1，固定 128 token，各 8 轮）：缓存版中位 **116.3 tok/s**，
  未缓存扩展版中位 **118.0 tok/s** —— **无提升/略慢**，因此未采纳。
- 解释：host 时间主要花在 `aclnnGetWorkspaceSize` + launch（约 9.9 µs/次），
  而不是描述符创建/销毁；这与 `perf_plan.md` 的结论一致。
- 产物：`backup/overnight_2026-10-28/descriptor_cache_prototype/`、
  `results/descr*.json`、`results/extr*.json`。

### 4.6 限制

- **不是 continuous batching**：每个副本仍是 B=1、单锁；副本只是数据并行。
- **代理单点**：`tools/proxy.py` 是单进程 TCP 代理；生产应加健康检查/多代理/keepalive。
- **同 chip 争用**：每 chip 2 副本时 ITL 从 8.2 升到 13.3 ms；4 副本适合吞吐优先，
  2 副本适合延迟优先。
- **显存/进程**：每副本约 4.4 GB（3.44 GB 权重 + 0.94 GB KV），4 副本约 17.6 GB；
  65 GB HBM 足够，但每副本都独立加载权重。
- **未做**：paged KV、prefix cache、TP=2、ACLGraph、QKV/gate-up 融合、FP16 KV。
- **聊天模板非标准**：`chat_template.cpp` 用 FIM 占位符而非 `<|im_start|>`/`<|im_end|>`，
  同一提示词多约 23 个 token；6/6 正确性不受影响，但精确对等/质量评估前应修正。

## 5. 完整基准矩阵

> 协议：固定长提示词，`max_tokens=128`，16 请求/档，`temperature=0`，thinking off，
> `finish_reason=length`。TTFT 为流式首 content chunk；ITL 为相邻 content chunk 间隔
> 中位数；非流式 TPOT 为 decode 斜率。

| 配置 | 并发 | TPS | TTFT p50 (ms) | ITL/TPOT p50 (ms) | p50 (ms) |
|---|---|---|---|---|---|
| vLLM 非流式 | 1 | 131.4 | 29.6（代理） | 7.8（斜率） | 956.3 |
| vLLM 非流式 | 4 | 410.9 | — | — | 1211.1 |
| vLLM 非流式 | 16 | 1294.7 | — | — | 1559.2 |
| vLLM 流式 | 1 | 127.7 | 32.3 | 7.60 | — |
| vLLM 流式 | 4 | 420.6 | 93.8 | 8.44 | — |
| vLLM 流式 | 16 | 959.9 | 367.6 | 9.21 | — |
| MI 单副本 非流式 | 1 | 113.7 | 12.1（代理） | 8.8（斜率） | 1119.9 |
| MI 单副本 非流式 | 4 | 115.2 | — | — | 4430.9 |
| MI 单副本 非流式 | 16 | 113.7 | — | — | 9723.1 |
| MI 单副本 流式 | 1 | 112.6 | 14.6 | 8.64 | — |
| MI 单副本 流式 | 4 | 114.5 | 2232.5 | 8.44 | — |
| MI 单副本 流式 | 16 | 113.9 | 8395.6 | 8.47 | — |
| MI 2 副本 代理 流式 | 1 | 115.1 | 15.0 | 8.08 | — |
| MI 2 副本 代理 流式 | 4 | 229.8 | 1082.5 | 8.09 | — |
| MI 2 副本 代理 流式 | 16 | 239.8 | 3749.3 | 8.08 | — |
| MI 4 副本 代理 流式 | 1 | 111.2 | 15.2 | 8.36 | — |
| MI 4 副本 代理 流式 | 4 | 289.5 | 21.3 | 13.31 | — |
| MI 4 副本 代理 流式 | 16 | 292.9 | 2602.0 | 13.26 | — |

## 6. 代码与产物

### 6.1 扩展代码

位置：

- CPU：`/mnt/workspace/work/framework_ext/`
- Pod：`/mnt/workspace/work/framework_ext/`（已构建）
- 备份：`/mnt/workspace/backup/overnight_2026-10-28/framework_ext/`

关键文件：

```
src/engine.cpp                generate_stream + UTF-8 安全增量
src/http_server.cpp           chunked SSE + 进程级 SIGTERM handler
include/metainfer/http_server.hpp
src/openai_api.cpp            chat/completions SSE
src/main.cpp                  worker 16 + signal 处理
src/sampler.cpp               无截断早退
src/qwen3_runtime.cpp         设备 argmax（greedy）
include/metainfer/qwen3_runtime.hpp
CMakeLists.txt                -O3
serve_multi.sh                多副本启动 + 代理
stop_multi.sh                 停止副本/代理
tools/proxy.py                TCP least-connections 代理（失败自动重试）
```

构建：

```bash
source /home/developer/Ascend/ascend-toolkit/latest/set_env.sh
cd /mnt/workspace/work/framework_ext
bash build.sh
```

运行：

```bash
# 2 副本（每 chip 1 个），代理 :8000
bash serve_multi.sh 1 8100 8000
# 4 副本（每 chip 2 个），代理 :8000
bash serve_multi.sh 2 8100 8000
# 停止
bash stop_multi.sh
```

### 6.2 数据

- `/mnt/workspace/work/results/`：
  - `fw_detailed.json`、`fw_stream.json`（原框架非流式/流式）
  - `vllm_detailed.json`、`vllm_stream.json`
  - `fw2_detail.json`、`fw2_stream.json`（扩展后单副本）
  - `proxy2ext2_*.json`、`proxy4ext2_*.json`
  - `eval_ext_proxy2.json`、`eval_ext_4rep.json`
  - `numeric_ext2.log`、`sigtest.log`
  - `fixed_length_result.json`
- 备份：`/mnt/workspace/backup/overnight_2026-10-28/results/`
- 一键下载包：
  - `/mnt/workspace/backup/overnight_reports_2026-10-28.tar.gz`
    （含报告/数据/README，完整性用 `sha256sum` 校验）
  - `/mnt/workspace/backup/framework_ext_source.tar.gz`
    （含扩展源码/脚本，无 build）

### 6.3 文档

- 本报告：`OVERNIGHT_REPORT_2026-10-28.zh.md`
- 架构对比：`VLLM_VS_FRAMEWORK_ARCH.zh.md`
- 主报告修正：`PRELIM_EXPERIMENT_REPORT.md` / `.zh.md`（§8.1 定长修正）
- 旧数据标记：`like_for_like_result.json`（superseded）

## 7. 对原报告的修正

- 原 §8.1 的 TPOT 4.13 ms、“MI 更快”已删除/修正为定长数据：
  - 框架 ITL **8.64 ms** vs vLLM **7.60 ms**（框架慢 1.14×）。
  - TTFT 仍为框架更快（14.6 vs 32.3 ms）。
  - TPS 0.86–0.88×。
- 原 `like_for_like_result.json` 标记 `superseded`，新增 `fixed_length_result.json`。
- 原因：旧提示词在约 59 token EOS，TPOT 却按 127 token 计算；聚合 TPS 与 TPOT 都受
  不同 token 数影响。

## 8. 时间线（CST）

| 时间 | 事件 |
|---|---|
| 21:00 | 检查 pod；控制面 RUNNING；恢复模型/框架/state |
| 21:06 | 恢复完整 GGUF（4.07 GB）与 HF 权重 |
| 21:12 | 安装 NNAL/ATB 9.2.0 |
| 21:16 | 启动 vLLM-Ascend（:8003） |
| 21:20 | 定长非流式/流式基准（vLLM + 原框架） |
| 21:28 | SSE/信号/采样器代码修改 |
| 21:36 | 扩展框架构建通过；SIGTERM exit 0 |
| 21:40 | 多副本 + TCP 代理；2/4/6 副本测量 |
| 21:50 | `evaluate_framework` 6/6、数值 11/11、8 轮稳定性 |
| 22:00 | 架构对比与主报告修正 |
| 22:08 | 第 5 轮 MetaInfer 在 `runs/iter5` 启动（A_plan） |
| 22:58 | 第 5 轮进入 C_test；首次构建失败（两个 `main.cpp` 编译错误） |
| 23:09 | C 调试器 600 s 超时被杀（infra）；迭代 5 记为 failed/replan |
| 23:13 | 最终审计用稳定候选 iteration 4 通过；run 结束 |
| 23:15 | 人工构建第 5 轮源码并跑 numeric 11/11；性能对比后不采纳 |
| 09:00 | 本报告定稿；第 5 轮结果见 §4.5.1 |

## 9. Pod 状态与下一步

- Pod 仍在运行；第 5 轮 MetaInfer 已结束（failed/replan，最终审计用稳定候选 iteration 4），
  chip 0/1 已空闲。当前已启动 **4 副本代理（每 chip 2 个）**，入口 `http://127.0.0.1:8000`
  （pod 内）；如需从笔记本访问，用 SSH 端口转发 `-L 8000:127.0.0.1:8000`。
  重启用 `bash serve_multi.sh 2 8100 8000`，停止用 `bash stop_multi.sh`。
- 下一步优先级：
  1. **continuous batching + PagedAttention**（运行时 batch 维 + block table + 调度器）；
     这是把 c=16 从 293 提升到接近 vLLM 的唯一路径。
  2. **ACLGraph 等价物**（捕获 decode step），降低 821 次 host launch。
  3. **QKV / gate-up 融合、RoPE 查表、描述符缓存**，把单流 8.6–9.1 ms 压到
     4.0–5.0 ms（perf_plan 估计 1.9–2.4×）。
  4. **FP16 KV**（当前 FP32，长上下文带宽 2×）。
  5. **TP=2**（当前未启用；单流收益有限，大 batch 才有意义）。
  6. 把 SSE/多副本改动合并回 MetaInfer 的第 4 轮 workspace，供第 6 轮继续优化。
- 第 5 轮未带来提升，已保留第 4 轮 + 我们的扩展作为最终版本；第 5 轮源码
  （`backup/overnight_2026-10-28/iter5_workspace/`）保留作负面参考。
- 若要把本扩展交给 MetaInfer 继续迭代：把 `framework_ext` 的 `src/`、`include/`、
  `CMakeLists.txt` 覆盖到 `workspace/004`，提升 `max_iterations` 后重新调用 orchestrator；
  或直接以 `framework_ext` 为基线开始第 6 轮。

---

### 附：一句话回答最初的问题

**“TPS 低但 TTFT/TPOT 高”并不完全成立**：TTFT 低是真的（固定开销小），TPS 低是真的
（每 token 慢），但 **TPOT 高是旧测量的 EOS token 计数错误**；定长复测后框架每 token
慢 14 %。vLLM 的 c>1 优势来自 continuous batching，而不是单个算子；生成框架要在
c>1 接近 vLLM，必须实现 batching + paged KV，而不是继续加副本。
