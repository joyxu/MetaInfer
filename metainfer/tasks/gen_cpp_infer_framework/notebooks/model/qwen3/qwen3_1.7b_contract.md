# Qwen3-1.7B C++ 推理实现契约

> 用途：定义“必须实现什么、张量应是什么形状、权重怎样装载、prefill/decode 怎样共用 KV cache”，不绑定某个张量库。
> 本文是本任务（`target_model = Qwen3-1.7B`, `weight_format = F16 GGUF`, `target_hardware = Ascend`）的模型真值。
> 后端算子边界见 `backend/ascend/qwen3_operator_contract.md`（Ascend/CANN、aclnn/Ascend C、HCCL）；GGUF 解析见 `formats/gguf/qwen3_loader.md`；运行时见 `runtime/*.md`。
> 说明：`model/qwen3/qwen3_8b_contract.md` 是旧 8B（Z200/Q8_0）历史契约，**不适用于本任务**；若两文冲突，以本文为准。

## 1. 首个可用版本的范围

本节描述 **Qwen3-1.7B Dense、单请求（B=1）** 的基础自回归生成；任务选择的 TP、Paged KV 和 Continuous Batching 在此数学基线上增加独立能力分支：

```text
Qwen3-1.7B F16 GGUF
        ↓
ModelConfig / WeightLoader
        ↓
Qwen3Model::forward_prefill() 或 forward_decode()
        ↓
KVCache + BackendOps (GEMM / RMSNorm / RoPE / GQA)
        ↓
最后一个位置的 logits → Sampler → 下一个 token
```

第一版不需要实现 paged allocator、CUDA Graph、LoRA、MoE 或 speculative decoding。它们是吞吐优化/框架能力；先让单序列的 logits 与参考实现一致。

> **多并发覆盖说明：** 选择 Continuous Batching 时遵守 `runtime/continuous_batching.md`，使用 per-sequence KV view 和 packed rows；只有同时选择 Paged KV 时才再读取 `runtime/paged_kv_cache.md`。

> **Tensor Parallel 覆盖说明：** 选择 TP 时以 `distributed/tensor_parallel.md` 为准，并把它里面的 NCCL/RCCL 集体通信替换为 **HCCL**（Ascend）。本文的 config、shape、GQA、RoPE、residual 和数值验收契约仍然有效。

## 2. 配置：固定 Qwen3-1.7B，GGUF metadata 用于校验

当前小框架不做通用模型注册，只支持固定 Qwen3-1.7B。下表是 runtime 真值；Loader 读取 GGUF metadata 后逐项校验，任何关键字段不一致都应报错，而不是动态切换到其他尺寸。

| 字段 | Qwen3-1.7B 参考值 | C++ 用途 |
| --- | ---: | --- |
| `hidden_size` (`H`) | 2048 | token hidden state 的宽度 |
| `intermediate_size` (`I`) | 6144 | SwiGLU 的 gate/up 宽度 |
| `num_hidden_layers` (`L`) | 28 | Decoder block 数 |
| `num_attention_heads` (`Nq`) | 16 | Query head 数 |
| `num_key_value_heads` (`Nkv`) | 8 | Key/Value head 数，说明使用 GQA |
| `head_dim` (`D`) | 128 | 每个 attention head 的维度 |
| `vocab_size` (`V`) | 151936 | embedding 与 lm head 行数 |
| `rms_norm_eps` | `1e-6` | 所有 RMSNorm 的 epsilon |
| `rope_theta` | `1_000_000` | RoPE 基频 |
| `max_position_embeddings` | 40960 | cache/position 的参考最大长度 |
| `tie_word_embeddings` | **`true`** | **1.7B 的 lm head 与 embedding 共享权重** |

必须满足：

```text
H == Nq * D == 16 * 128 == 2048
GQA group size = Nq / Nkv == 2
q_size = Nq * D == 2048
kv_size = Nkv * D == 1024
fused_qkv_size = q_size + 2 * kv_size == 4096
```

`Nq % Nkv == 0` 是 GQA 内核可直接按组映射的前提；不要只因 `H` 对得上就跳过它。

**Tied embeddings 处理：** `tie_word_embeddings == true`，`lm_head.weight` 与 `model.embed_tokens.weight` 是同一份 `[V, H]`。GGUF 里此时通常只有 `token_embd.weight`，没有独立的 `output.weight`。若缺 `output.weight`，**必须复用 embedding 权重指针**（不得报错、不得填充随机值）；若存在 `output.weight`，校验它与 embedding 一致后再各自使用。反例：旧 8B 契约要求 `output.weight` 独立存在——本任务不适用。

## 3. 推荐的 C++ 数据模型

以下接口把模型常量、权重、运行期 KV 状态分开。`linear(x, w)` 的数学含义必须统一为 `x @ w^T`（HF 的 `[out_features, in_features]`）。

```cpp
struct ModelConfig {
    int hidden_size;          // H  = 2048
    int intermediate_size;    // I  = 6144
    int num_layers;           // L  = 28
    int num_q_heads;          // Nq = 16
    int num_kv_heads;         // Nkv = 8
    int head_dim;             // D  = 128
    int vocab_size;           // V  = 151936
    int max_seq_len;
    float rms_norm_eps;       // 1e-6
    float rope_theta;         // 1e6
    bool tie_word_embeddings; // true
};

struct LayerWeights {
    Tensor attn_norm;         // [H]      = [2048]
    Tensor q_proj;            // [Nq*D, H] = [2048, 2048]
    Tensor k_proj;            // [Nkv*D, H]= [1024, 2048]
    Tensor v_proj;            // [Nkv*D, H]= [1024, 2048]
    Tensor q_norm;            // [D]      = [128]
    Tensor k_norm;            // [D]      = [128]
    Tensor o_proj;            // [H, Nq*D] = [2048, 2048]
    Tensor ffn_norm;          // [H]
    Tensor gate_proj;         // [I, H]   = [6144, 2048]
    Tensor up_proj;           // [I, H]   = [6144, 2048]
    Tensor down_proj;         // [H, I]   = [2048, 6144]
};

struct KVCacheLayer {
    Tensor key;               // [capacity, Nkv, D]
    Tensor value;             // [capacity, Nkv, D]
};

struct KVCache {
    std::vector<KVCacheLayer> layers;  // L = 28 层独立 K/V
    int capacity;
    int length;                        // 已写入 token 数
};
```

`KVCache::length` 是一个请求的逻辑长度。每一层必须在同一个 position 写入 K/V；否则层间会读取不同 token 历史，结果会静默错误。

## 4. 权重加载布局

GGUF 为当前目标提供独立 Q/K/V 和 gate/up tensor。首版保持独立，直接匹配算子契约的接口；后续可以融合，但融合只改变存储/调度，不能改变行段顺序。

| HF key | HF shape（1.7B） | C++ 目标 | 操作 |
| --- | --- | --- | --- |
| `model.embed_tokens.weight` | `[V, H]` = `[151936, 2048]` | `embed_tokens` | 直接复制 |
| `layers.i.self_attn.q_proj.weight` | `[2048, 2048]` | `q_proj` | 首版独立保存 |
| `layers.i.self_attn.k_proj.weight` | `[1024, 2048]` | `k_proj` | 首版独立保存 |
| `layers.i.self_attn.v_proj.weight` | `[1024, 2048]` | `v_proj` | 首版独立保存 |
| `layers.i.self_attn.o_proj.weight` | `[2048, 2048]` | `o_proj` | 直接复制 |
| `layers.i.self_attn.q_norm.weight` | `[128]` | `q_norm` | 直接复制 |
| `layers.i.self_attn.k_norm.weight` | `[128]` | `k_norm` | 直接复制 |
| `layers.i.input_layernorm.weight` | `[2048]` | `attn_norm` | 直接复制 |
| `layers.i.post_attention_layernorm.weight` | `[2048]` | `ffn_norm` | 直接复制 |
| `layers.i.mlp.gate_proj.weight` | `[6144, 2048]` | `gate_proj` | 首版独立保存 |
| `layers.i.mlp.up_proj.weight` | `[6144, 2048]` | `up_proj` | 首版独立保存 |
| `layers.i.mlp.down_proj.weight` | `[2048, 6144]` | `down_proj` | 直接复制 |
| `model.norm.weight` | `[2048]` | `final_norm` | 直接复制 |
| `lm_head.weight` | `[V, H]` = `[151936, 2048]` | `lm_head` | **tie=true：复用 embedding；GGUF 缺 `output.weight` 时按复用处理** |

若后续启用融合，两条不可交换的顺序是：

```text
qkv     = concat(Q, K, V, dim=0)       // 不是 Q-V-K
gate_up = concat(gate, up, dim=0)      // 不是 up-gate
```

加载完成后检查每个张量的名称、dtype、shape、字节数和是否已填充。加载失败时立即报错；不要为缺失的 `q_norm`/`k_norm` 填 1 并继续运行。

## 5. 单层前向：唯一的数学顺序

设输入 `x` 为 `[T, H]`，prefill 时 `T` 是本次 prompt token 数，decode 时 `T=1`：

```text
residual = x
h        = RMSNorm(x, attn_norm)

q = linear(h, q_proj)
k = linear(h, k_proj)
v = linear(h, v_proj)
q = reshape(q, [T, 16, 128])
k = reshape(k, [T,  8, 128])
v = reshape(v, [T,  8, 128])

q = RMSNorm_per_head(q, q_norm)
k = RMSNorm_per_head(k, k_norm)
q = RoPE(q, positions)
k = RoPE(k, positions)

write_kv(layer_cache, positions, k, v)
a = GQA(q, layer_cache.K[0:kv_end], layer_cache.V[0:kv_end], causal_mask)
x = residual + linear(reshape(a, [T, H]), o_proj)

residual = x
h        = RMSNorm(x, ffn_norm)
gate = linear(h, gate_proj)
up   = linear(h, up_proj)
x = residual + linear(silu(gate) * up, down_proj)
```

层循环结束后：

```text
hidden = RMSNorm(x, final_norm)
logits = linear(hidden, lm_head)       // [T, V]
```

RMSNorm 标量定义：

```text
rms_norm(x, w) = x * rsqrt(mean(x * x, dim=-1) + eps) * w
```

`q_norm`/`k_norm` 的 weight 是 `[D]`，独立作用于每个 head 的最后一维；不能把它们误当为长度 `H` 的 layer norm。

## 6. Attention、RoPE 与 GQA

对 query head `hq`，其对应 KV head：

```text
hkv = hq / (Nq / Nkv) = hq / 2
score[t] = dot(q[hq], K[t, hkv]) / sqrt(D)
```

缩放系数固定为 `1 / sqrt(128) ≈ 0.08838835`。

Qwen3 顺序是 **Q/K per-head RMSNorm → RoPE → 写 K cache / attention**。不能把未 RoPE 的 K 写进 cache，也不能遗漏 Q/K norm。V 不做这两个变换，直接写入 V cache。

RoPE 用绝对 position：本次输入第 `j` 个 token 使用 `position = start_pos + j`。缓存复用后 decode token 不能又从 position 0 开始旋转。

## 7. Prefill 与 Decode 的运行时契约

| 阶段 | 输入 | position / KV 写入 | attention 可读范围 | 需要的 logits |
| --- | --- | --- | --- | --- |
| Prefill | prompt `[S]` | 写 `[start_pos, start_pos + S)` | 每个 token 只读到自身，保持 causal | 通常只保留最后一行 |
| Decode | 新 token `[1]` | 写 `cache.length` | `0 .. cache.length`（含刚写入位置） | 这一行用于采样下一个 token |

推荐入口：

```cpp
Tensor Qwen3Model::forward_prefill(std::span<const int32_t> token_ids,
                                   KVCache& cache, int start_pos);
Tensor Qwen3Model::forward_decode(int32_t token_id, KVCache& cache);
```

两者最终调用同一 `forward_tokens(token_ids, positions, cache, causal)`。prefill 完成后置 `cache.length = start_pos + S`；decode 成功后递增一次。超出 `cache.capacity` 必须返回错误。

以 FP16 cache、全上下文 `max_position_embeddings=40960` 为例，单序列 K/V cache 约为：

```text
2 (K,V) * 28 * 40960 * 8 * 128 * 2 bytes
= 4,697,620,480 bytes ≈ 4.375 GiB
```

`max_seq_len` 是真实的显存接口。运行时默认 `max_seq_len` 可取 4096（FP16 时约 0.4375 GiB），但必须按实际空闲 HBM 校验，不能因 `config.max_position_embeddings==40960` 就无条件分配 40960。

## 8. Tensor Parallel（TP=2，Ascend）

本任务冻结 `TP=2`。shape 必须按 rank 数 `P=2` 从全局 config 推导（见 `distributed/tensor_parallel.md`，集体通信用 **HCCL**）。

每 rank（`P=2`）：

```text
local_Nq  = Nq  / P == 8
local_Nkv = Nkv / P == 4          # Nkv % P == 0 是前提
local_q_size  = local_Nq  * D == 1024
local_kv_size = local_Nkv * D == 512
local_gate_up = 2 * (I / P) == 6144
```

- `q/k/v_proj` 与 `gate/up_proj` 是 column-parallel（沿输出维切分）；每 rank 计算自己的分片。
- `o_proj` 与 `down_proj` 是 row-parallel（沿输入维切分）；各 rank 计算部分和后对 hidden 输出做 **AllReduce（HCCL）**。每层恰好两次 `[T,H]` AllReduce 是基础实现的不变量。
- 每 rank 的 K/V cache 只存自己的 `local_Nkv=4` 个 KV heads；不要复制全量 KV heads。
- embedding / lm head 沿 vocab 维切分；若不 gather，sampler 需做跨 rank 的 global argmax/sampling。

## 9. 生成循环与验证顺序

```text
prefill(prompt) → last_logits → sample(token_0)
decode(token_0) → logits      → sample(token_1)
...
```

先实现 greedy：`argmax(last_logits)`。temperature/top-k/top-p 只影响采样，不放进模型 forward，也不改变 KV 位置推进。

验收顺序（最快定位错误）：

1. 加载检查：28 层每个独立 Q/K/V、gate/up key 存在且 shape 正确；`lm_head` 按 tie 规则复用 embedding。
2. 固定小 prompt，逐级比较 embedding、第 1 层 Q/K/V、第 1 层 attention 输出、第 1 层 MLP 输出、最终最后一行 logits。
3. 对同一 token 序列，比较「一次性 full prefill 的最后 logits」与「前 `S-1` token prefill + 第 `S` token decode」的最后 logits。
4. 固定 greedy，比较连续生成 token id；不一致时优先查 Q/K/V layout、gate/up 配对、Q/K norm、RoPE position、KV 写入索引、残差加法。

## 10. 实现前检查表

- [ ] 使用固定 Qwen3-1.7B config，并读 GGUF metadata 验证 `H == Nq*D`（2048）、`Nq % Nkv == 0` 及全部目标尺寸。
- [ ] HF 权重名使用 `model.layers.*` 前缀。
- [ ] `tie_word_embeddings=true`：`lm_head` 复用 `embed_tokens`；GGUF 缺 `output.weight` 不报错。
- [ ] 首版 Q/K/V 和 gate/up 权重独立；若融合，顺序必须 Q→K→V、gate→up。
- [ ] 每层独立 K/V cache；K 在 q/k norm 和 RoPE 后写入。
- [ ] 注意力缩放 `1/sqrt(head_dim)=1/sqrt(128)`，GQA 每 2 个 Q head 共享 1 个 KV head。
- [ ] attention 后、MLP 后各一次残差加法。
- [ ] 最终 RMSNorm 后才做 lm head，第一版仅取最后位置 logits。
- [ ] F16 路径直接用 F16 权重 GEMM，不走 Q8_0 dequant（本任务 `weight_format=F16 GGUF`）。
- [ ] Embedding 只查表本次 token 行；未展开整个 `[V,H]`。
- [ ] TP=2：每 rank `local_Nq=8`、`local_Nkv=4`；每层两次 HCCL AllReduce；KV 只存本地 heads。
- [ ] 逐层复用初始化时分配的 workspace，forward 内无反复分配。
- [ ] 先完成 prefill/decode 等价性测试，再做融合或并行优化。
