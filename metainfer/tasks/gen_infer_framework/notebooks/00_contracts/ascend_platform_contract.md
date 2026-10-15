# Ascend NPU 平台契约（torch_npu / vLLM-Ascend）

> 关联：本文件补充 `kernel_contracts.md` §kernel 选择规则的平台路由，覆盖华为昇腾 NPU。
> 关联 notebooks: `00_contracts/kernel_contracts.md`、`06_profiling/02_ascend_msprof.md`、
> `04_parallel_strategies/01_tensor_parallel.md`。
> 状态：initial-validation，接口与可用性须以目标 CANN / torch_npu / vLLM-Ascend 版本为准。

## 1. 平台检测

在 `model_specs.md` §Platform Detection 中，昇腾平台的判据：

```bash
python3 - <<'PY'
try:
    import torch, torch_npu
    print("torch_npu", torch_npu.__version__)
    print("npu available:", torch.npu.is_available())
except Exception as e:
    print("no torch_npu:", e)
PY
npu-smi info | head -20        # 设备与 CANN 版本
```

- 设备字符串使用 `"npu"`（`torch.device("npu")`）；
- 可见设备由 `ASCEND_RT_VISIBLE_DEVICES` 控制，进程内 device index 相对该集合；
- 单卡/多卡均使用同一份 kernel 契约，只有集合通信后端不同（见第 4 节）。

## 2. kernel 路由（分层，与 GPU 契约同构）

契约层（7 个数值基元的接口语义）**完全不变**；只有实现层的后端选择不同：

1. 优先 **`torch_npu` 融合算子**；
2. 其次 **vLLM-Ascend**（`vllm-ascend`）提供的 kernel / 自定义算子；
3. 再次自研 **Ascend C** 算子（走 CANN 算子工程）；
4. 最后纯 PyTorch 逐元素实现（**必须**标 `PLATFORM_FALLBACK`）。

**禁止**直接使用 vLLM 的 CUDA C++ 扩展（`vllm._custom_ops` / `vllm._C`）——
它们在 NPU 上不可用；应改走 vLLM-Ascend 的等价接口。

7 个 kernel 的 Ascend 首选（名称以实际 torch_npu 版本的可用性为准，须先 Probe）：

| kernel（契约名） | Ascend 首选实现 |
| --- | --- |
| `rms_norm` | `torch_npu.npu_rms_norm`（内部 fp32） |
| `fused_add_rms_norm` | `torch_npu.npu_add_rms_norm` |
| `silu_and_mul` | `torch_npu.npu_swiglu` |
| `rotary_embedding` | `torch_npu.npu_rotary_mul`（NeoX 语义）或 vLLM-Ascend 的 rope op |
| `flash_attn_varlen_func`（prefill） | vLLM-Ascend attention / `torch_npu.npu_fusion_attention`（causal） |
| `flash_attn_with_kvcache`（decode） | vLLM-Ascend paged attention / `torch_npu` 的 paged attention 接口 |
| `index_copy_`（KV 写入） | `torch_npu` 的 scatter/index 类算子或 vLLM-Ascend 的 KV writer |

**Probe 规则**：每个候选算子必须在目标环境先 `hasattr(torch_npu, ...)` / 试跑，
确认存在且数值正确后才启用；否则降级到下一层并记录。

## 3. dtype 与精度

与 GPU 契约一致：

- RMSNorm 内部 fp32 计算；`silu_and_mul`、attention 为 bf16/fp16；
- cos/sin cache 以 fp32 创建后 `.to(input_dtype)`；
- 输入 contiguous 约束不变（RMSNorm 传入 view 结果需 `.contiguous()`）。

## 4. 集合通信

Tensor Parallel 的集合通信在昇腾上使用 **HCCL**，替换 NCCL/RCCL：

- `torch.distributed` 使用 `hccl` 后端；
- 需要 rank table / 环境变量配置（以 CANN 版本为准）；
- 逻辑切分规则（列并行 N、行并行 K、AllReduce）与硬件无关，保持不变。

## 5. 只读、可移植的约束

- 不修改设备可见性之外的硬件状态（不 set perf level、不 reset）；
- 设备同步用 `torch.npu.synchronize()`；
- 首次运行有算子编译/加载（ACL / 算子缓存）开销，benchmark 必须 warmup；
- 不要假设 CUDA 语义（warp、stream priority、graph capture 细节）在 NPU 上等价。

## 6. 兜底

若 `torch_npu` / `vllm-ascend` 不可用或所需算子缺失：

- 退回纯 PyTorch 逐元素实现；
- 在 `phase_report/` 标 `PLATFORM_FALLBACK`；
- 记录与目标平台的性能差距和缺失算子清单。

## 7. 参考

- 昇腾社区 / CANN 文档中心：`https://www.hiascend.com/document`
- `Ascend/torchair`、`Ascend/triton-ascend`、`vllm-ascend`（GitHub / Gitee）
- 本任务 `06_profiling/02_ascend_msprof.md`
