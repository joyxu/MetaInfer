# Ascend C GEMM 优化路线

先读：`15_ascend910b_hardware_ISA.md`。从**实测的 shape 分类**出发，而不是一次性套用所有技术。
状态：initial-validation，需在实机用 `msprof` + 正确性回归验证。

## 0. 分类先行

- **compute-bound**（大 M/N/K）：看 Cube tile 利用率、K 循环展开、L0C 累加、epilogue 融合；
- **memory/launch-bound**：看 DataCopy 对齐与宽度、L1 命中、split-K 开销、kernel 数量；
- **small-M / decode**：占用与启动开销往往比峰值算力更重要，考虑 GEMV 或 MIX。

## 1. Cube 侧

1. **Tiling**：调整 M/N/K 的 block 大小与循环深度，匹配 L0A/L0B/L0C 容量；避免 L0C 溢出或利用率过低；
2. **双缓冲**：L1→L0 搬运与 Cube 计算重叠，隐藏搬运延迟；
3. **分形布局**：减少或消除昂贵的 layout 转换；
4. **K 方向分块累加**：大 K 时保持 L0C 高占用；
5. **small-M**：小 M 时 Cube 利用率低，评估 GEMV（Vector）或专门 tile。

## 2. Vector / MIX 侧

- 逐元素与规约走 Vector（按 chunk，不逐元素循环）；
- 可 MIX 时把 GEMM 放 Cube、把 dequant/epilogue 放 Vector，用 SyncAll 协调；
- 评估 MIX 协同开销是否小于收益。

## 3. 搬运与流水

- DataCopy 对齐（常见 32B）；
- CopyIn / Compute / CopyOut 三级流水；
- 避免过度 `PipeBarrier` / `SyncAll` 串行化。

## 4. 量化 GEMM（INT8/W8A8）

- scale 粒度必须匹配算子契约（per-tensor/per-channel/per-token）；
- 反量化/布局转换要有独立正确性测试；
- 不要假定通用 INT8 GEMM 能直接消费自定义量化 block。

## 5. 迭代纪律

每次只改一个主维度，并保留安全 fallback：

1. block 与 tile；
2. 流水深度与 GM→L1 搬运；
3. 对齐/向量化路径；
4. split-K / persistent 调度；
5. 反量化 / bias / 激活 epilogue 融合；
6. shape 专用 dispatch + fallback。

对齐或维度不满足专用路径的 shape，**必须**走显式 fallback，不能静默产生错误结果。

## 6. 证据与晋升

每个候选必须提供：改前/改后 `msprof` 摘要、对 reference 的混精 tolerance 结果、固定
shape/dtype 的 benchmark、支持范围与 fallback 说明。正确性通过且目标 shape 有可复现提升才晋升。
