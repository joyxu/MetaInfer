# vLLM-Ascend 0.11.0 与 MetaInfer 生成框架的架构对比

> 目的：解释为什么在 Qwen3-1.7B / Ascend 910C 上，vLLM-Ascend 在 c=1 时 TPS 仅高约 14 %，
> 而在 c=16 时高约 8–11×；以及为什么生成框架的 TTFT 更低、每 token 延迟更高。
> 所有数字来自 2026-10-27/28 的同机测量（见 `OVERNIGHT_REPORT_2026-10-28.zh.md`）。
> 代码位置基于本机安装的 vLLM 0.11.0 + vllm-ascend 0.11.0 与生成框架第 4 轮源码。

## 0. 一句话结论

vLLM 的优势**不是单个算子更快**，而是**服务架构**：continuous batching + PagedAttention +
ACLGraph + 融合算子 + 设备端采样，把“每 token 的固定开销”摊薄到 batch 上；生成框架是
**B=1、单锁、逐算子 aclnn、host 采样**，所以 c=1 延迟低（固定开销小），但每 token 慢，
c>1 时完全无法扩展。我们新增的 SSE 与多副本只解决了“流式”和“数据并行”，没有改变 B=1 的本质。

## 1. vLLM-Ascend 的组件地图

### 1.1 请求路径（前后端分离）

| 层 | 位置 | 作用 |
|---|---|---|
| OpenAI HTTP | `vllm/entrypoints/openai/api_server.py`（FastAPI） | 解析请求、鉴权、路由 |
| Chat serving | `vllm/entrypoints/openai/serving_chat.py:59`、`chat_completion_stream_generator:478` | 模板、流式生成器、增量 detokenize |
| Async engine | `vllm/v1/engine/async_llm.py:52` (`AsyncLLM`) | 异步提交/输出队列 |
| Engine core | `vllm/v1/engine/core.py:63` (`EngineCore`)、`:453` (`EngineCoreProc`) | 独立进程执行调度+模型；与前端通过 IPC 通信 |
| Input/output processor | `vllm/v1/engine/processor.py`、`output_processor.py` | 输入校验、输出组装、停止条件 |

关键点：**API 进程与 EngineCore 进程分离**。这带来隔离性/可扩展性，也带来每请求的 IPC、
序列化和调度延迟——这是 c=1 TTFT 约 30 ms 的重要来源之一。

### 1.2 调度器：continuous batching

- `vllm/v1/core/sched/scheduler.py:43` (`Scheduler`)，`schedule():179`。
- `max_num_running_reqs = scheduler_config.max_num_seqs`，`max_num_scheduled_tokens =
  max_num_batched_tokens`（`:53-56`）。
- 每个 step 从 `running` + `waiting` 队列选择请求，按 token budget 组 batch；支持 chunked
  prefill、FCFS/priority、显存不足时 preemption（把请求放回 waiting，释放 KV）。
- 因此 c=16 时 16 条序列共享**一次**权重读取和一次 kernel launch 序列。

### 1.3 KV cache：PagedAttention

- `vllm/v1/core/kv_cache_manager.py:85` (`KVCacheManager`)，`get_computed_blocks:154`，
  `allocate_slots:193`。
- `vllm/v1/core/block_pool.py:118` (`BlockPool`)：固定大小 block、block table、前缀缓存、
  copy-on-write、按需分配/回收。
- 好处：KV 不要求连续；不同长度序列可拼 batch；前缀复用；显存按 block 精细管理。

### 1.4 模型执行：批处理 + ACLGraph

- 通用：`vllm/v1/worker/gpu_model_runner.py:176` (`GPUModelRunner`)，
  `_prepare_inputs:923`，`execute_model:2231`。
- Ascend：`vllm_ascend/worker/model_runner_v1.py:240` (`NPUModelRunner`)，
  `execute_model:1922`；`use_aclgraph`/`aclgraph_dispatcher`（`:454-461`）把 decode step
  捕获为 ACLGraph，减少每 token 的 host launch。
- Attention：`vllm_ascend/attention/attention_v1.py:46` (`AscendAttentionBackend`)、
  `:298` (`AscendAttentionBackendImpl`)、`:565` (`forward`)，按 block table 做 paged attention。

### 1.5 采样与输出

- `vllm/v1/sample/sampler.py:22` (`Sampler`)：logits 在设备/torch 侧处理，支持 greedy、
  temperature、top-k/top-p、penalties、logprobs；避免把 608 KB logits 拉回 host。
- 流式：输出处理器逐 token 增量 detokenize，`serving_chat.py` 直接 yield SSE `data:` 帧。

## 2. 生成框架（第 4 轮 + 本次扩展）的组件地图

| 层 | 位置 | 作用 |
|---|---|---|
| HTTP | `src/http_server.cpp` | 手写 POSIX HTTP/1.1；本次新增 chunked SSE；worker 4→16 |
| OpenAI API | `src/openai_api.cpp` | `/v1/models`、`/v1/chat/completions`、`/v1/completions`；本次新增 SSE |
| 引擎 | `src/engine.cpp` | 模板/编码/prefill/decode/采样/停止；本次新增 `generate_stream` |
| 调度 | `src/scheduler.cpp:30` | **一把独占互斥锁**，整个请求串行；`max_active_requests=1` |
| 运行时 | `src/qwen3_runtime.cpp` | B=1 forward；prefill 分块 256；逐层 aclnn 组合 |
| KV | `src/kv_cache.cpp` | 连续 KV，单序列 4096 容量，FP32，939,524,096 B |
| 算子 | `src/ascend_ops.cpp` | aclnn 原语：linear/rms_norm/rope/bmm/softmax/… |
| 采样 | `src/sampler.cpp` | host 端 greedy/softmax；本次新增无截断早退 + 设备 argmax |

关键点：**单进程、B=1、单锁**。c=1 时没有 IPC/调度/批处理开销，所以 TTFT 很低；
但每 token 要发约 **821 次 host device 调用**（其中约 760 次是两阶段 aclnn
`GetWorkspaceSize` + launch），这是每 token 约 8.6–9.1 ms 的主因。

## 3. 组件级差异表

| 组件 | vLLM-Ascend | 生成框架（iter4 + ext） | 对 c=1 的影响 | 对 c>1 的影响 |
|---|---|---|---|---|
| 调度 | continuous batching，token budget，chunked prefill，preemption | 单锁串行，一次一个请求 | 略增固定开销 | **决定性**：vLLM 可并行 16 条，框架只能排队 |
| Batch | 动态 B（≤ `max_num_seqs`） | B=1 | 无 | 权重读取/launch 无法摊薄 |
| KV cache | PagedAttention，block table，前缀缓存 | 连续 4096/序列，FP32 | 小（128 tok） | 无法拼 batch；长上下文 KV 翻倍 |
| Attention | paged/flash 风格 Ascend backend | 稠密 `BatchMatMul + Softmax`，物化 scores/probs | 略慢 | 显存/带宽随 S 增长 |
| 算子融合 | RMSNorm/RoPE/SiLU/attention 等融合/专用 | 逐原语组合（rms_norm→cast→linear…） | **每 token 慢约 14 %** | 叠加 launch 开销 |
| 图捕获 | ACLGraph 捕获 decode step | 无；每次 eager aclnn | 固定 launch 开销 | 每 token 开销无法摊薄 |
| 采样 | 设备/torch sampler | host argmax + 608 KB D2H（本次改为设备 argmax） | 原为 0.3–0.6 ms/token；改后中性 | 设备 argmax 仍逐 token |
| Prefill | chunked prefill，token budget | 固定 256 分块 | 短 prompt 影响小 | 长 prompt 吞吐/延迟 |
| 进程模型 | API 进程 + EngineCore 进程（IPC） | 单进程 + 线程池 | **vLLM TTFT 高约 20 ms** | 隔离性好 |
| 流式 | 增量 detokenize + SSE | 本次新增 SSE（UTF-8 安全增量） | 已对齐 | 已对齐 |
| 并行 | TP/DP/EP + HCCL | 单 chip；本次新增多副本数据并行 | 无 | 副本 2→2.0×，4→2.6×；仍非 batching |
| KV dtype | 默认随模型 FP16（`cache_dtype=auto`） | 硬编码 FP32 | 短上下文影响小 | 长上下文 KV 带宽 2× |

## 4. 用测量解释差异

### 4.1 c=1：TTFT 低、每 token 慢，二者不矛盾

- 生成框架 TTFT **14.6 ms**（流式），vLLM **32.3 ms**。框架是单进程、无 IPC、无调度队列，
  66 token 的 prefill 约 1–3 ms，HTTP 开销约 1 ms；vLLM 的 FastAPI + EngineCore IPC +
  scheduler step + tokenizer + 首次 detokenize 构成约 30 ms 固定开销。
- 生成框架每 token **8.64 ms**（流式 ITL），vLLM **7.60 ms**。框架的 821 次 host device
  calls × 约 9.9 µs ≈ 8.1 ms/核；vLLM 用 ACLGraph 把整段 decode 捕获，host 只做一次 dispatch，
  加上融合算子，所以每 token 更快。
- 因此 **TPS 0.86–0.88×** 完全由每 token 延迟解释；**TTFT 0.45×** 由固定开销解释。
  两个方向相反，但机制一致。

### 4.2 c>1：vLLM 的 8–11× 来自 batching，不是单算子

- vLLM c=16 1294.7 tok/s（非流式）/ 959.9 tok/s（流式）；框架 113.7 / 113.9。
- 连续 batching 让 16 条序列共享一次权重读取（3.44 GB/step，而不是 3.44 GB/token）和
  一次 launch 序列；PagedAttention 让不同长度序列拼 batch；ACLGraph 进一步摊薄 dispatch。
- 框架单锁使 aggregate ≡ single-stream（113.7 → 115.2 → 113.7，c=1/4/16 基本持平）。
- 多副本把“单锁”变成“每副本一把锁”：2 副本（每 chip 1 个）约 **236 tok/s**（2.0×），
  4 副本（每 chip 2 个）约 **291 tok/s**（2.6×），6 副本约 **314 tok/s**（2.75×）。
  同 chip 多副本会争 AICore/HBM，ITL 从 8.2 ms 升到 13.3/18.2 ms；这是数据并行的上限，
  不是 batching。

### 4.3 长上下文/内存的差异

- 框架 KV 为 FP32、按 4096 连续分配：229,376 B/token × 4096 = 939 MB；vLLM 默认 FP16 KV +
  paged 分配，同样 4096 上下文约 470 MB，且可按 block 复用/共享。
- 框架的稠密 attention 在 C=256、S=4096 时物化 `scores/probs` 各 67 MB；vLLM 的 paged
  attention 不会为整个 S 物化这两个矩阵。短上下文（128/128）不是瓶颈，长上下文会放大。

## 5. 哪些差异是“可补的”，哪些是“架构性的”

| 能力 | 难度 | 预期收益 | 说明 |
|---|---|---|---|
| SSE 流式 | 低（已完成） | 可测真实 TTFT/ITL | 已实现，正确性 6/6 |
| 多副本 + 代理 | 低（已完成） | 2–2.75× c=16 | 数据并行；受同 chip 争用限制 |
| 设备 argmax | 低（已完成） | 中性（launch 主导） | 省 608 KB D2H，但多一次 argmax launch |
| Sampler 无截断早退 | 低（已完成） | 避免 temperature>0 的 100 s 悬崖 | 正确性不变 |
| `-O3` | 低（已完成） | 中性/略好 | 原为 -O2 |
| 描述符缓存 | 中 | **实测 ≈0（116.3 vs 118.0 tok/s）** | 已做原型，未采纳；host 主要在 GetWorkspaceSize/launch |
| 零分配/span 化 | 中 | 未测（预计 5–10 %） | 约 11k malloc/token；需改 TensorView/标量池 |
| QKV / gate-up 融合 | 中 | 1.2–1.4× | 每层少 3 次 launch，提升 M=1 Cube 利用率 |
| RoPE 查表 + `aclnnApplyRotaryPosEmb` | 中 | 5–10 % | 去掉每 token 64 KB H2D 和 2 次 BMM/layer |
| ACLGraph 等价物 | 高 | 1.3–1.6× | 需要捕获 aclnn 序列；框架当前无图机制 |
| Continuous batching + paged KV | 很高（1–2 周） | c=16 2–4× | 需要 batch 维、block table、调度器、KV 管理；这是 vLLM 的核心 |
| TP=2 | 高（3–5 天） | 大 batch 约 2× | 单流受通信/同步影响，未必提升 |
| FP16 KV | 中 | 长上下文 10–20 % | 需数值验证；当前契约冻结 FP32 |

## 6. 结论

1. **TTFT 更低是真实的**：框架的固定服务开销远小于 vLLM 的 API+IPC+scheduler 路径。
2. **每 token 更慢也是真实的**：框架是 launch-bound 的 B=1 eager 执行；vLLM 用 ACLGraph、
   融合算子和设备采样把每 token 开销压低。
3. **c>1 的 8–11× 差距是架构性的**：continuous batching + PagedAttention，而不是某个 kernel。
   多副本只能拿到 2–2.75×，且会牺牲每流 ITL；要接近 vLLM，必须在运行时实现 batch 维和
   paged KV，而不是继续加副本。
4. **原报告“TPOT 更快”是测量伪影**，修正后框架每 token 慢约 14 %；详见第 8.1 节修正和
   隔夜报告。
