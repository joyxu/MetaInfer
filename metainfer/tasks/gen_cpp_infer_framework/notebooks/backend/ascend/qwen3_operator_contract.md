# Qwen3-8B Ascend C / CANN 算子与调用契约

> 用途：给生成昇腾（Ascend 910B）单卡 C++ / Ascend C 推理框架的 Agent 一份算子接线契约。
> 本文描述昇腾算子边界的**约定**、dtype 数据流、张量布局、workspace 生命周期、prefill/decode
> 调用顺序与已知缺口。
>
> 状态：**initial-validation**。与 Z200 契约不同，昇腾侧不提供独立的 `.hip.cpp` 参考源码，
> 算子实现由生成的 Ascend C 工程/CANN 调用完成；本文只固定**接口与边界**，不虚构未经验证的
> kernel 源码。实现细节须以 CANN 版本文档与实机测试为准。
>
> 平台约束与存储层次见 `platform/ascend_910b_hardware.md`。
> 模型数学与权重 shape 见 `model/qwen3/qwen3_8b_contract.md`。

## 0. 核心约定：矩阵乘走 Cube，非线性走 Vector，标量走 Scalar

与在 GPU 上“矩阵乘也写成一个自定义 kernel”不同，昇腾上：

1. **所有带权重的矩阵乘都交给 Cube**：优先 `AscendC::Matmul`；或调用 CANN 库算子（`aclnn`
   系列，如 `aclnnMatmul`/`aclnnLinear`）。
2. **数据变换与非线性算子走 Vector**：Embedding 查表、RMSNorm、RoPE、SwiGLU、残差。
3. **Attention 作为融合算子实现**（Cube 做 QK/PV，Vector 做 softmax 缩放），或调用 CANN 的
   fused attention 接口（`aclnn` 系列，若版本提供）。

dtype 数据流（混精）：

```text
FP32 hidden
  -> Vector 变换（Cast/Norm/RoPE）
  -> FP16/BF16 activation + FP16/BF16 weight
  -> Cube Matmul（FP32 accumulate）-> FP32 output
  -> Vector 变换
```

**不要**宣称“纯 FP32 GEMM”：Cube 常用 FP16/BF16 输入 + FP32 累加，须按混精验收。

## 1. 首版目标和硬件边界

目标运行环境：一张 Ascend 910B。当前支持：

- Qwen3-8B Dense；
- 单卡、单请求、`B=1`；
- 权重常驻 HBM（FP16/BF16；量化格式见第 4 节约束）；
- Cube 处理所有线性层；
- Vector 处理 Embedding、RMSNorm、RoPE、KV cache 写入、GQA attention 的 softmax 部分、SwiGLU、残差；
- 先保证 prefill/decode 数值正确，再优化 decode 性能。

> **多并发 / Tensor Parallel 覆盖说明：** 本文的 `B=1` 为基线。选择 Continuous Batching 时以
> `runtime/continuous_batching.md` 为准；选择 TP 时以 `distributed/tensor_parallel.md` 为准，并把
> 其中的 NCCL/RCCL 集体通信替换为 **HCCL**。

## 2. 全局张量布局和 dtype

除非某接口另有说明，所有数组在 HBM 上都是 contiguous row-major：

| 张量 | shape | 当前 dtype |
| --- | --- | --- |
| hidden state | `[T, H]` | FP32 |
| compact Q | `[T, 32, 128]` | FP32 |
| compact K/V | `[T, 8, 128]` | FP32 |
| attention 输出 | `[T, 32, 128]`，字节上等价 `[T,H]` | FP32 |
| compact gate/up | 各自 `[T, 12288]` | FP32 |
| SwiGLU 输出 | `[T, 12288]` | FP32 |
| dense K/V cache | `[max_seq_len, 8, 128]` | FP32；Paged/Continuous 为 FP16 |
| logits | `[1, 151936]` | FP32 |
| 模型矩阵权重 | `[N,K]`（HF 的 `[out,in]`） | FP16 / BF16（量化见第 4 节） |
| Cube 输入 workspace | `[M,K]` / `[N,K]` | FP16 / BF16 |

线性层统一：

```text
Y[M,N] = X[M,K] @ W[N,K]^T
```

`M=T`（prefill）或 `M=1`（decode）。所有尺寸参数是**元素数或维度**，不是字节数。

## 3. 当前公开算子边界

昇腾侧不导出单卡的 `extern "C"` HIP 风格 wrapper；算子边界为 **Ascend C 自定义算子 + CANN aclnn
调用**的组合。建议生成框架时建立一个薄封装层，把下列语义固定下来：

| 语义算子 | 实现路径（推荐） | 输出 |
| --- | --- | --- |
| Cast（FP32↔FP16/BF16） | Ascend C `Cast`（Vector） | FP16/BF16 或 FP32 |
| Embedding lookup | Ascend C 查表 kernel（Vector） | FP32 `[T,H]` |
| Linear（Q/K/V/O/gate/up/down/LM Head） | `AscendC::Matmul` 或 `aclnn` matmul/linear | FP32 `[M,N]` |
| RMSNorm（hidden / final） | Ascend C 复现（Vector + 层级规约） | FP32 `[rows,dim]` |
| per-head RMSNorm（Q/K） | Ascend C（Vector） | FP32 |
| RoPE | Ascend C（Vector，NEOX/rotate_half） | 原地 FP32 |
| KV cache 写入 | Ascend C `DataCopy`（GM） | FP32（或 FP16）cache |
| GQA attention | Ascend C 融合算子 或 CANN fused attention | FP32 `[T,H]` / `[H]` |
| Greedy argmax | Ascend C（标量/`ArgMax` 类接口） | device `int32_t[1]` |
| SwiGLU | Ascend C（`silu(gate)*up`，Vector） | FP32 `[T,I]` |
| Add / AddInplace（残差） | Ascend C（Vector） | FP32 |

声明必须唯一；不要让多个 `.cpp` 手写不同版本 prototype。

> 若某个语义算子暂时没有 Ascend C 实现，**优先用 CANN aclnn 等价接口**，而不是在 Vector 上
> 手写矩阵乘。

## 4. 权重格式与量化（约束）

- **基线**：FP16 / BF16 权重常驻 HBM，Cube 直接消费；hidden 用 FP32。
- **量化**：昇腾有 INT8/其他量化算子（CANN 提供量化 matmul/linear 接口），但 Qwen3 的 GGUF
  `Q8_0`（每 32 个 K 元素一个 FP16 scale 的 34-byte block）**不能**直接把 block 指针强转成 `int8_t*`
  丢给 Cube 通用 INT8 GEMM——因为 scale 粒度与布局不同。
- 若要做量化，必须：
  1. 先按昇腾量化算子要求的**per-channel / per-token scale** 布局做转换；
  2. 或先 dequant 到 FP16/BF16 再进 Cube；
  3. 并用 `M>=2` 且每行不同的数据验证反量化/布局正确性。

**不要在正确性测试通过前同时改量化格式、attention 算法与执行调度。**

## 5. 各线性层的 M/N/K

| 线性层 | M | N | K | 输出 shape |
| --- | ---: | ---: | ---: | --- |
| Q projection | `T` | 4096 | 4096 | `[T,4096]` |
| K projection | `T` | 1024 | 4096 | `[T,1024]` |
| V projection | `T` | 1024 | 4096 | `[T,1024]` |
| O projection | `T` | 4096 | 4096 | `[T,4096]` |
| gate projection | `T` | 12288 | 4096 | `[T,12288]` |
| up projection | `T` | 12288 | 4096 | `[T,12288]` |
| down projection | `T` | 4096 | 12288 | `[T,4096]` |
| LM Head | **1** | 151936 | 4096 | `[1,151936]` |

prefill 也只对最后一个 hidden row 调 LM Head，故其 `M=1`，不是 prompt 长度 `T`。

## 6. 非线性算子的调用规则

### 6.1 Embedding

- 输出 compact `[T,H]` FP32；
- 只解本次 token 对应行，禁止先展开整个 `[V,H]`；
- 越界 token id 由 runtime 校验并报错。

### 6.2 Hidden RMSNorm

- attention/FFN norm：`rows=T, dim=4096`；final norm 可只传最后一行 `rows=1`；
- `weight` FP32 `[dim]`；
- 规约走 Vector 层级接口，不要用 GPU shuffle 思维；
- 输入输出不可 alias。

### 6.3 Q/K per-head RMSNorm

- Q：`n_heads=32`，compact `row_stride=4096`；K：`n_heads=8`，`row_stride=1024`；
- `weight` 为 `[128]`，每 head 复用；V 不做。

### 6.4 RoPE

- 对已 per-head RMSNorm 的 Q/K **原地**执行；
- Qwen3 使用 half-split `rotate_half`（NEOX）；
- table layout `[max_position, head_dim/2]`；
- runtime 必须检查 `start_pos + T <= max_position`。

### 6.5 KV cache 写入

- 输入 compact `[T,8,128]`，cache layout `[max_seq_len,8,128]`；
- 写入已完成 Q/K norm + RoPE 的 K；V 直接来自 projection；
- runtime 必须提前检查 `start_pos + T <= max_seq_len`，不能依赖 kernel 静默跳过。

### 6.6 GQA attention

- prefill：Q `[T,32,128]`，causal，`head/4` 映射到 KV head；
- decode：单 token，读取长度 `current_pos + 1`；
- softmax 数值稳定（running max）；
- 优先使用 CANN fused attention（若版本提供），否则 Ascend C 融合实现。

### 6.7 SwiGLU 与残差

- SwiGLU = `silu(gate) * up`；要求 gate/up 均为独立 compact `[T,12288]`；
- 残差：`add(residual, branch)` 或 `add_inplace`。

### 6.8 Greedy argmax

- 对 device logits 做确定性 argmax；
- `d_next_token` 在初始化时一次性分配，禁止每 decode step 分配；
- stop token、temperature、top-k/top-p 不属于该算子；需要改 logits 的策略走 CPU sampler（在无 GPU/NPU logit processor 前）；
- kernel、D2H copy 与 forward 使用同一 stream/context 保证顺序。

## 7. 单卡完整调用顺序

### 7.1 初始化阶段

```text
aclInit / aclrtSetDevice(device_id)
read config -> 校验 H/I/L/Nq/Nkv/D/V
read GGUF -> 校验并上传 FP16/BF16 权重到 HBM
create aclrtStream；所有算子/搬运绑定同一 stream
build cos/sin RoPE table
allocate 36-layer KV cache
allocate reusable FP32 activations/intermediates
allocate decode scores workspace
create external sampler 并分配 d_next_token[1]
```

所有 workspace 只分配一次；逐层 forward 与逐 token decode 中禁止反复 `aclrtMalloc/aclrtFree`。

### 7.2 Prefill

```text
Embedding lookup -> x[T,H]
for layer = 0..35:
    residual = x
    RMSNorm(x) -> h
    Matmul(h, q_weight, M=T,N=4096,K=4096) -> q_compact
    Matmul(h, k_weight, M=T,N=1024,K=4096) -> k_compact
    Matmul(h, v_weight, M=T,N=1024,K=4096) -> v_compact
    per_head_rms(q_compact) -> q_norm
    per_head_rms(k_compact) -> k_norm
    RoPE(q_norm, start_pos, NEOX); RoPE(k_norm, start_pos, NEOX)
    KV write(k_norm, v_compact, start_pos)
    prefill GQA(q_norm, layer cache) -> attn
    Matmul(attn, o_proj, M=T,N=4096,K=4096) -> attn_proj
    add(residual, attn_proj) -> x
    residual = x
    RMSNorm(x) -> h
    Matmul(h, gate_weight, M=T,N=12288,K=4096) -> gate
    Matmul(h, up_weight, M=T,N=12288,K=4096) -> up
    SwiGLU(gate, up) -> ffn[T,12288]
    Matmul(ffn, down, M=T,N=4096,K=12288) -> down
    add(residual, down) -> x
final RMSNorm(x[T-1]); Matmul(last_hidden, lm_head, M=1,N=151936,K=4096) -> logits[V]
```

若 prompt 分 chunk，`start_pos` 是当前 chunk 绝对起点；仅在最后一个 chunk 执行 final norm 与 LM Head。

### 7.3 Decode

```text
Embedding lookup(token_id) -> x[1,H]
current_pos = cache.length
for layer = 0..35:
    RMSNorm; Q/K/V Matmul(M=1); per-head RMSNorm; RoPE(current_pos)
    KV write(current_pos); decode GQA
    O Matmul; residual; RMSNorm; gate/up Matmul; SwiGLU; down Matmul; residual
final RMSNorm; LM Head Matmul(M=1)
cache.length = current_pos + 1
greedy argmax -> d_next_token -> copy one int32 to host
```

## 8. 单卡 workspace 与 HBM 规划

- LM Head 不分块时权重缓冲需求（FP16）：

  ```text
  151936 * 4096 * 2 bytes ≈ 1.159 GiB
  ```

  HBM 余量不足时沿 vocab 行分块做 Matmul。
- FP16 Cube 输入 workspace 至少容纳当前最大 `M*K`；prefill 由 down projection 的 `T*12288` 决定，
  按允许的 chunk size 计算复用，不能按最大 context 申请。
- 复用但不允许异步覆盖：hidden/residual ping-pong、norm output、compact Q/K/V、attention 输出、
  compact gate/up 与 SwiGLU、logits、decode scores。
- KV cache（dense FP32，4096 context）：

  ```text
  2 * 36 * 4096 * 8 * 128 * 4 bytes = 1.125 GiB
  ```

  40960 context 会到 11.25 GiB，单卡无法同时容纳模型与 workspace；默认 context 建议 4096 或更小，
  启动时按实际空闲 HBM 拒绝不安全配置。选 Paged KV / Continuous Batching 时改 FP16 KV 并使用
  对应 FP16 writer/attention。

## 9. Stream / Context、错误处理与同步

- 所有搬运与计算绑定同一 `aclrtStream`，或用 event 明确跨 stream 依赖；
- 每个算子/搬运调用后检查 `aclError`；错误日志包含 layer、op、shape、position；
- 不要在正常逐层路径调用不必要的全局同步；
- 共享 Cube 输入 workspace 时不得并发执行两个使用它的线性层；
- cache、RoPE、token id 的越界必须由 caller 先检查。

## 10. 必须先做的正确性测试

1. Cast：FP32↔FP16/BF16 往返与舍入；
2. Linear 小矩阵：CPU/PyTorch reference vs Cube Matmul（`M>=2` 且每行不同）；
3. Embedding：重复 token + 越界拒绝；
4. RMSNorm：hidden `[T,4096]` 与 per-head `[T,N,128]`；
5. RoPE：`start_pos=0` 与非零位置，确认 NEOX；
6. 独立 Q/K/V：`T>=2` 验证 compact layout；
7. 独立 gate/up + SwiGLU：`T>=2` 验证每行配对；
8. KV + attention：prefill 最后位置 vs 逐 token decode 最后位置；
9. 整层：attention/FFN residual；
10. 全模型：固定 prompt 比较最后 logits / greedy token，再多步 decode。

静态源码契约测试只能检查接口与关键配置存在，不能替代**实机编译与数值测试**。

## 11. 正确后再做的优化顺序

1. decode `M=1`：提高 Cube 小 M 利用率或使用 GEMV 路径；
2. KV cache 与 attention 统一为 FP16，降低 HBM 带宽压力；
3. 优化 prefill/decode attention（CANN fused attention 或 Ascend C 融合 + MIX）；
4. 适度融合 QKV split、Q/K norm、RoPE、KV write；
5. 实测 HBM 不足时再做 LM Head vocab 分块；
6. 未选择的并发/Paged/TP 不隐式扩展；已选择的能力必须在 correctness vertical slice 中实现。

## 12. 参考资料

- 华为昇腾社区 / CANN 文档中心：`https://www.hiascend.com/document`
- `Ascend/samples` Ascend C 自定义算子样例：`https://github.com/Ascend/samples`
- `mamba-ascendc`（AscendC + torch_npu + custom OPP 实践）：`https://github.com/So-cean/mamba-ascendc`
- 平台约束：`platform/ascend_910b_hardware.md`
