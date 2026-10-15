# Ascend 910B / Ascend C GEMM 硬件与编程知识库

> 适用对象：基于 CANN、Ascend C 开发高性能 GEMM Kernel 的开发者。
> 重点场景：FP16/BF16 GEMM、INT8 量化 GEMM、小 M（decode）GEMM、数据搬运与软件流水。
> 状态：**initial-validation**。本文依据 CANN / Ascend C 公开资料与 `npu-smi`/`msprof` 可获得的
> 证据整理，**未在实机上给出可复现的绝对算力数字**；凡涉及具体容量/峰值，一律标注为需官方规格确认。

---

## 0. 结论先行

- 昇腾是 **Cube（矩阵）+ Vector（向量）+ Scalar（标量）** 的显式架构，**不是 SIMT**；
- GEMM 必须走 **Cube**（`AscendC::Matmul` 或 `Mmad`），不能在 Vector 上手写；
- Cube 常以 **FP16/BF16 输入 + FP32 累加** 工作，应按**混精**验收精度；
- 数据搬运（`DataCopy`）与计算分离，**对齐敏感**（常见 32B）；
- 用 **msprof** 判断是 Cube-bound / Vector-bound 还是搬运-bound。

---

## 1. 执行模型

一个 AI Core 由多类单元组成：

| 单元 | 职责 |
| --- | --- |
| Cube | 矩阵乘/矩阵乘加（GEMM） |
| Vector | 逐元素与规约 |
| Scalar | 标量控制、地址计算 |

并行单位是 **block**（`GetBlockIdx()`），不是线程/lane。没有 warp/wavefront、没有
`threadIdx.x`、没有 `__syncthreads()`。**不能**沿用 GPU 的 `32` / `64` lane 常量。

---

## 2. 存储层次与容量约束

```text
GM (HBM)
  ↓ DataCopy                       ↓ DataCopy
L1 (Cube 输入 staging)            UB (Vector 工作区)
  ↓
L0A / L0B (Matmul A/B fragment)
  ↓
L0C (Matmul 输出/累加 fragment，FP32 累加)
  ↓ DataCopy
GM
```

- 各层容量有限，L0A/L0B/L0C 与 UB 大小随型号不同；以官方规格与编译报错为准；
- **对齐**：`DataCopy` 常见要求 32B 对齐；设计 tile 时以对齐为前提；
- 搬运与计算必须显式交织才能形成流水。

---

## 3. Ascend C GEMM 形态

高层用 `AscendC::Matmul`：

```text
GM -> L1 -> L0A/L0B -> Cube(K 累加) -> L0C -> (可选 UB) -> GM
```

典型设置：

```cpp
matmulObj.SetTensorA(aGlobal);
matmulObj.SetTensorB(bGlobal);
matmulObj.IterateAll(cGlobal);   // 内部按 tile 迭代并累加到 L0C
```

要点：

- **Tiling**：M/N/K 的分块必须匹配 L0A/L0B/L0C 容量；K 方向可分块累加；
- **分形（fractal）布局**：`Matmul` 可自动做 layout 转换，但转换有搬运开销；极致性能时
  需显式构造 fragment 布局；
- **双缓冲**：L1→L0 搬运与 Cube 计算重叠；
- 大 K/小 M 场景关注是否被搬运支配。

---

## 4. 精度与量化

- 基线：FP16/BF16 输入 + FP32 累加；输出可按需 Cast；
- 验收按混精：**NRMSE / cosine / 有限性 / 定向梯度检查**，不要宣称纯 FP32 GEMM；
- **INT8 / W8A8**：昇腾有量化 matmul 接口，但 scale 粒度（per-tensor / per-channel /
  per-token）必须与算子要求匹配。不能把“每 N 个 K 元素一个 scale”的自定义 block（如 GGUF
  Q8_0）直接强转成 `int8_t*` 丢给通用 INT8 GEMM；
- 量化路径需单独做反量化/布局正确性测试（`M>=2` 且每行不同）。

---

## 5. 编译与 SoC 目标

- 使用 CANN 提供的 `ccec`/`bisheng` 前端与算子工程脚手架（`msopgen`）；
- 必须指定正确的 **SoC 版本**（如 `ascend910b`）；用错目标会生成不支持的指令；
- 环境：`source .../set_env.sh`，`ASCEND_HOME_PATH` 指向 CANN；
- 构建由 system-owned `build.sh` 负责，Agent 不直接调用 `ccec`/`msopgen`。

---

## 6. Profiling

```bash
npu-smi info
msprof --output=./prof --application="<你的可执行>"
```

用 `msprof` 判断瓶颈：Cube 利用率、Vector 利用率、搬运时间、Top Kernel。
单算子耗时用 device event / 多次 warmup+repeat，不依赖单次 profile 读数。
详见 `17_ascend_msprof.md`。

---

## 7. 常见错误认知

1. **把 GPU SPMD GEMM 直接搬过来**——错误：无 lane/warp，且 GEMM 属于 Cube。
2. **在 Vector 上手写 GEMM**——错误：损失绝大部分吞吐。
3. **假设所有 910B 规格相同**——错误：B1/B2/B3/B4 的核数/HBM/频率不同。
4. **DataCopy 不需要对齐**——错误：不对齐会少拷/越界/性能骤降。
5. **Cube 混精等于 FP32 GEMM**——错误：按混精验收。
6. **`npu-smi` 利用率就是瓶颈**——不准确：需 `msprof` 定位 Cube/Vector/Move 段。

---

## 8. 可确认 / 不可确认边界

**可确认**：芯片名、Health、功耗、温度、AICore 利用率、HBM 占用、CANN 版本、工具链可用性。

**需官方文档/实测确认**：AI Core 数量、L1/L0/UB 容量与带宽、HBM 峰值带宽、FP16/BF16/INT8
峰值算力、ISA 指令集、HCCL 拓扑。

---

## 9. 参考

- 华为昇腾社区 / CANN 文档中心：`https://www.hiascend.com/document`
- `Ascend/samples` Ascend C 自定义算子样例：`https://github.com/Ascend/samples`
- `mamba-ascendc`（AscendC + custom OPP + msprof 实践）：`https://github.com/So-cean/mamba-ascendc`
- 同目录 `16_ascend_c_gemm_opt.md`、`17_ascend_msprof.md`
