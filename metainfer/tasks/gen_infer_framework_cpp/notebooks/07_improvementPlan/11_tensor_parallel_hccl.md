# Tensor Parallel over HCCL 计划

先读：`04_parallel_strategies/01_tensor_parallel.md`、`04_parallel_strategies/02_qwen_dense_tp.md`、
`04_parallel_strategies/05_hccl_collectives.md`。

## 1. 目标

在 Ascend 多卡上用 HCCL 实现 Qwen3 Dense 的 Tensor Parallel，替换参考栈中的
NCCL/RCCL 集体通信，保持逻辑切分规则不变。

## 2. 切分规则（与硬件无关，保持不变）

- 列并行：QKV / gate-up 的 N 维按 Rank 切分；
- 行并行：O / down 的 K 维按 Rank 切分，后接 AllReduce；
- Embedding / LM Head 的分词维按 Rank 切分（若选择）；
- 每个 Rank 的激活布局与单卡一致，只有权重分片不同。

## 3. HCCL 接入

- 初始化：每 Rank `aclrtSetDevice` + 创建 HCCL Communicator（root info/rank table）；
- 需要的集合操作：AllReduce（行并行输出）、Broadcast（权重/初始状态）、AllGather（可选）；
- 通信 Stream 与计算 Stream 用 Event 建立依赖；
- 所有 Rank 按一致的 Sequence/Kind/Count/DType/Root 调用。

## 4. 可复现要求

- `ASCEND_RT_VISIBLE_DEVICES` 与 Rank→device 映射写入 Manifest；
- 每 Rank 的 HCCL Artifact 与 `msprof` Trace 独立保存；
- 1/2/4 Rank 的 AllReduce/Broadcast 数值与单卡 reference 对比在 tolerance 内；
- 单 Rank 退出 / Count 不一致 / 通信超时的有界诊断。

## 5. 晋升门槛

正确性（多 Rank 数值一致）通过、且 TP 相对单卡的吞吐/延迟在目标 shape 上有
可复现收益，才允许晋升。部分 Rank 失败必须整体失败，不能返回 HTTP 成功。
