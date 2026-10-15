# CANN / Ascend C 算子优化计划

先读：`03_operators/06_cann_ascend_backend.md`、`06_profiling/04_msprof.md`、
`platform/ascend_910b_hardware.md`（若已随硬件画像注入）。

## 1. 原则

- 一次只改一个主维度，并用固定 Benchmark 验证；
- 正确性（C Oracle）通过前不做激进融合；
- 每个优化都要有 `msprof` 证据说明改前的瓶颈是 Cube / Vector / Move 哪一段。

## 2. 优化维度

### 2.1 Cube（GEMM）

- Tiling：调整 M/N/K 的 tile 大小与循环深度，匹配 L0A/L0B/L0C 容量；
- 双缓冲：L1→L0 搬运与 Cube 计算重叠；
- 分形布局：减少 or 规避开销大的 layout 转换；
- 累加精度：确认 FP16/BF16 输入 + FP32 累加的 tolerance；
- 小 M（decode）：提高小 M 利用率或改走 GEMV 路径。

### 2.2 Vector

- 按 chunk 处理，避免逐元素循环；
- 规约用层级接口（WholeReduceSum / BlockReduceSum）；
- Cast 与对齐；
- 减少 UB 往返与重复搬运。

### 2.3 搬运与流水

- DataCopy 对齐（常见 32B）；
- CopyIn / Compute / CopyOut 三级流水；
- 避免过度 `PipeBarrier` / `SyncAll` 串行化；
- 必要的融合（QKV split、Q/K norm、RoPE、KV write）。

### 2.4 MIX（AIC/AIV）

- 把 GEMM 放 Cube、逐元素/规约放 Vector，用 SyncAll/队列协调；
- 评估 MIX 收益是否超过协同开销。

## 3. 证据与晋升门槛

每个候选优化必须提供：

```text
改前/改后 msprof 摘要（瓶颈段、Top Kernel 时间）
数值正确性（对 reference，混精 tolerance）
固定 shape/dtype 的 benchmark 对比
支持范围（shape/dtype/SoC）与 fallback 说明
```

只有正确性通过且目标 shape 有可复现提升，才允许晋升为 stable candidate；
否则回退到上一稳定候选。
