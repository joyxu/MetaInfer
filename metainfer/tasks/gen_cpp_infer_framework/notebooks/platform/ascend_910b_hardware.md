# Huawei Ascend 910B NPU 底层架构与 Ascend C 开发知识库

> 本知识库用于指导华为昇腾 Ascend 910B（Da Vinci 架构）的 Ascend C Kernel 开发与性能调优，
> 供生成 C++ / Ascend C 推理框架的 Agent 使用。
>
> 文中明确区分：
>
> 1. 本机 `npu-smi info` 实测属性；
> 2. CANN/Ascend C 编程模型所能确认的约束；
> 3. 需要通过华为官方规格书、CANN 文档或实际 profiling 进一步确认的微架构行为。
>
> 与 GPU（CUDA/HIP）最大的不同：**昇腾不是 SIMT 模型**。它是显式的 **Cube（矩阵）+ Vector
> （向量）+ Scalar（标量）** 多单元架构，编程模型是 Ascend C 的 block 级 Tiling 与显式搬运，
> 而不是“每个线程一条 lane”的 SPMD。迁移 CUDA/HIP kernel 时必须整体重写数据流与并行映射。
>
> 联网资料来源见文末第 16 节。

---

## 1. 硬件规格与系统拓扑

### 1.1 本机系统拓扑

单个 NPU、多 NPU、以及 CPU↔NPU 的 PCIe/NUMA 关系属于服务器级配置，不是 910B 芯片本身的固定属性。

在系统中需要区分以下编号：

- Ascend `device_id`（逻辑设备号，供 `aclrtSetDevice` / `ASCEND_RT_VISIBLE_DEVICES` 使用）
- `npu-smi` 报告的 NPU ID / Chip ID
- PCIe BDF
- Linux NUMA Node
- 卡的物理槽位

这些编号不能直接互相替代。

建议执行：

```bash
npu-smi info
npu-smi info -l
lscpu -e=CPU,NODE,SOCKET,CORE
numactl --hardware
ls /dev/davinci* /dev/davinci_manager /dev/hisi_hdc 2>/dev/null
```

若需要 NUMA 与 BDF：

```bash
npu-smi info -t board -i <npu_id> -c <chip_id>
cat /sys/bus/pci/devices/0000:BB:DD.F/numa_node
```

多卡 Host 代码应尽量满足：

- 调用 `aclrtSetDevice(device_id)` 选择目标设备；
- Host 提交线程绑定到目标 NPU 的近端 CPU NUMA 节点；
- H2D/D2H 提交线程与目标 NPU 保持 NUMA 亲和性；
- 避免无必要的跨 Socket PCIe 数据传输。

> 注意：`ASCEND_RT_VISIBLE_DEVICES` 会改变进程内可见的逻辑设备编号。一旦设置，
> 代码里的 `device_id` 是相对于可见集合的序号，而不是物理卡号。

---

### 1.2 Ascend 910B 实测与规格边界

`npu-smi info` 能直接给出：芯片名（如 `910B` / `Ascend 910B3`）、Health、Power(W)、
Temp(C)、AICore 利用率、HBM 占用。

示例（`npu-smi info` 表体）：

```text
| NPU     Name      | Health          | Power(W)     Temp(C)           Hugepages-Usage(page) |
| Chip    Device    | Bus-Id          | AICore(%)    Memory-Usage(MB)   HBM-Usage(MB)         |
| 0       910B      | OK              | 88.5         45                 0 / 0                 |
| 0       0         | 0000:82:00.0    | 0            0 / 0              1234 / 65536          |
```

可以确认的量：

- 产品名（`910B`）；
- 每 chip 的 Health / 功耗 / 温度；
- AICore 利用率；
- HBM 占用（MiB）。

**不能**从 `npu-smi` 直接得到、需要官方规格书确认的量：

- AI Core 的精确数量；
- 每 AI Core 的 Cube 吞吐、Vector 宽度；
- L1/L0A/L0B/L0C/UB 的精确容量与带宽；
- HBM 峰值带宽；
- 各数据类型（FP16/BF16/INT8/FP8）的峰值算力；
- 时钟频率档位。

910B 存在 **B1/B2/B3/B4** 等多个型号，AI Core 数量、HBM 容量与频率档不同。
**不要**把某个型号的数字写成所有 910B 都成立。

---

### 1.3 Da Vinci 执行模型：Cube / Vector / Scalar

一个 AI Core 由多类计算单元组成，与 GPU 的“统一 SIMT 阵列”不同：

| 单元 | 职责 | 类比（仅功能类比） |
| --- | --- | --- |
| **Cube** | 矩阵乘/矩阵乘加（GEMM） | NVIDIA Tensor Core / AMD Matrix Core |
| **Vector** | 逐元素与规约运算 | GPU 的 VALU/SIMD lanes |
| **Scalar** | 标量控制、地址计算、指令流 | GPU 的标量/SFU 分支 |

关键后果：

- 矩阵乘**不属于** Vector；GEMM 必须显式走 Cube（`Matmul` / `Mmad`）；
- Vector 算子按 **element chunk** 处理，不按“每个 thread 一个 lane”；
- Cube 与 Vector 在 **MIX kernel** 中可以并行（AIC/AIV 协同），这是性能优化的核心手段之一；
- 同一份工作拆到 Cube 还是 Vector，决定了数据在 L0 与 UB 之间的搬运路径。

因此，把 CUDA/HIP 的 `__global__` SPMD 逻辑直接搬到 Ascend C 是错误做法。

---

### 1.4 Block 与 Tiling 执行模型

Ascend C kernel 的并行单位是 **block**（对应一个 AI Core 上的核函数实例），由 `GetBlockIdx()`
区分；block 内是 Vector/Matmul 的 chunk 级操作。

```text
grid（一次 launch 的 block 数）
  └─ block b = GetBlockIdx()
        └─ 该 block 负责的数据 tile
              └─ tile 内部再切成 UB / L1 / L0 的 chunk
```

设计要点：

- 每个 block 处理一个**可整除的 tile**，不能假设“任意线程切片”；
- tail（非整除）必须显式处理，或用 Padding 填充；
- 编程模型里没有 warp/wavefront；禁止沿用 `32` / `64` 之类的 lane 常量；
- 一个 AI Core 上可同时驻留的 block 数与 UB/L1 占用、编译器资源分配相关。

---

### 1.5 存储层次与容量约束

昇腾的存储层次与 GPU 差异很大，必须显式规划：

```text
GM (Global Memory / HBM)
  ↓ DataCopy (搬运，对齐敏感)
L1 (Cube 的输入缓存)          UB (Unified Buffer, Vector 的工作区)
  ↓                              ↑
L0A / L0B (Cube 输入)          Vector 计算
  ↓
L0C (Cube 输出 / 累加器)
  ↓ DataCopy (回写)
GM
```

| 层 | 归属 | 角色 |
| --- | --- | --- |
| GM | 全局 | 输入/输出/权重，HBM |
| L1 | Cube | 矩阵乘的 A/B 输入 staging |
| L0A / L0B | Cube | `Matmul` 的 A/B fragment |
| L0C | Cube | `Matmul` 输出/累加 fragment（FP32 累加） |
| UB | Vector | 逐元素/规约 kernel 的工作缓冲 |

关键约束：

- **各层容量有限**，L0A/L0B/L0C 与 UB 的大小随芯片型号不同；必须以官方规格与编译报错为准；
- **搬运（DataCopy）与计算（Vector/Matmul）是分离的**，必须显式交织才能形成流水；
- **对齐**：`DataCopy` 通常要求 **32 字节对齐**（不同 CANN 版本/接口可能要求 32B 或 512B），
  设计 tile 时必须以对齐为前提。

---

## 2. Ascend C 编程模型

### 2.1 Kernel 形态

Ascend C kernel 用 C++ 编写，通过宏与类型系统暴露设备端接口：

```cpp
#include "kernel_operator.h"

class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t totalLength) {
        this->totalLength = totalLength;
        xGm.SetGlobalBuffer((__gm__ half*)x, totalLength);
        yGm.SetGlobalBuffer((__gm__ half*)y, totalLength);
        zGm.SetGlobalBuffer((__gm__ half*)z, totalLength);
        pipe.InitBuffer(inQueueX, BUFFER_NUM, TILE_LENGTH * sizeof(half));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, TILE_LENGTH * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, TILE_LENGTH * sizeof(half));
    }

    __aicore__ inline void Process() {
        int32_t loopCount = (this->totalLength + TILE_LENGTH - 1) / TILE_LENGTH;
        for (int32_t i = 0; i < loopCount; i++) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }
    // ...
private:
    GlobalTensor<half> xGm, yGm, zGm;
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    // ...
};
```

核心抽象：

| 名称 | 作用 |
| --- | --- |
| `GlobalTensor<T>` | GM 上的张量视图，`.SetGlobalBuffer(ptr, len)` |
| `LocalTensor<T>` | UB/L1/L0 上的局部张量 |
| `TPipe` | 管理 UB/L1 上的 Buffer 分配 |
| `TQue` | 生产者/消费者队列（CopyIn↔Compute↔CopyOut 的同步载体） |

**没有 `threadIdx.x`、没有 `__syncthreads()`、没有 warp 概念。**

### 2.2 Tiling 是接口的一部分

Ascend C 算子的 shape 参数通常作为 **Tiling 结构体**从 Host 传入（`GET_TILING_DATA`），
例如 `TilingData { totalLength; tileNum; tileLength; }`。这意味着：

- Host 端负责计算切分方案；
- Kernel 端按 Tiling 的字段决定 block/loop 划分；
- Tiling 必须在 Host/Kernel 两侧保持一致的定义。

### 2.3 Tiling 结构

AppendData 与分块：

- `GetBlockNum()` 给出本次 launch 的 block 数；
- 数据按 `ceil(total / (blockNum * tileLength))` 类的方式切分；
- 尾部不足一个 tile 的 block 必须单独处理，或用 0 Padding；
- Padding 会引入额外计算，必要时用 `DataCopyPad`。

---

## 3. 编译与构建环境

> **任务级构建优先级：** 本节的 `cmake`、`ccec`/`bisheng`、`msopgen`、`msprof` 命令用于说明
> system-owned `build.sh` 或人工平台诊断应采用的参数。Implementer 只能编辑源码与
> `CMakeLists.txt` 并执行 `bash build.sh`，不得直接运行 `ccec`、`msopgen`、`cmake` 或
> `msprof`；直接执行会触发 `bypass-system-build-sh` 策略。

### 3.1 工具链

CANN 提供昇腾的编译器与构建脚手架：

| 工具 | 作用 |
| --- | --- |
| `ccec` / `bisheng` | Ascend C / 昇腾设备端编译前端（CANN 自带） |
| `msopgen` | 自定义算子工程脚手架（生成 op 工程、prototype、tiling） |
| `op_build` / `bash build.sh` | 自定义算子编译并打包成 custom OPP |
| `cmake` | 宿主侧 / 工程组织 |

### 3.2 环境变量

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
```

`ASCEND_HOME_PATH` 指向 CANN 安装目录，构建脚本与运行时都依赖它。

### 3.3 SoC 版本

自定义算子构建通常需要指定 **SoC version / 芯片目标**（如 `ascend910b` / `ascend910_93x` 等），
不同版本对应不同 ISA 与可用指令。**不要用 `ascend310` 或 `ascend910a` 的目标去编译
910B 的算子**，否则可能生成设备不支持的指令。

```bash
bash build.sh --soc=ascend910b        # 示意；以实际工程脚本签名为准
```

### 3.4 CMake 形态（宿主侧示意）

```cmake
cmake_minimum_required(VERSION 3.16)
project(ascend_infer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(ASCEND_CANN_PACKAGE_PATH $ENV{ASCEND_HOME_PATH})
# 工程需 include CANN 的 tiling、runtime、算子头文件，并链接 ascendcl / ascendc runtime
```

实际链接库名与 include 路径随 CANN 版本变化，应以 CANN 官方算子工程样例（Ascend/samples）为准。

---

## 4. 显式数据搬运与对齐

### 4.1 DataCopy：GM ↔ UB/L1

GPU 的“load 到寄存器”在昇腾上对应 **DataCopy**，且必须显式指定源、目的、长度：

```cpp
xLocal = xQueue.AllocTensor<half>();
DataCopy(xLocal, xGm[offset], TILE_LENGTH);   // GM -> UB
// ... compute ...
DataCopy(zGm[offset], zLocal, TILE_LENGTH);   // UB -> GM
```

关键点：

- DataCopy 长度通常是**元素个数**，但要满足 **对齐**（常见 32B）；
- `TILE_LENGTH * sizeof(dtype)` 应尽量是 32B 的整数倍；
- 当长度不足对齐时用 `DataCopyPad` 或补齐；
- 非连续/带步长访问需要显式处理，不能假设 stride 访问免费。

### 4.2 Vector 计算的 chunk 语义

Vector 指令一次处理一个 chunk（如 256B 对齐的若干元素），而不是“每个 lane 一个元素”。

- 先用 `Duplicate` / `Adds` / `Muls` 等算好数据；
- 规约用 `ReduceSum` / `WholeReduceSum` / `BlockReduceSum` 等**层级化**的接口；
- 不同 COF 的 `ReduceMax`/`ReduceSum` 的粒度不同，必须查 API 文档。

### 4.3 对齐错误的典型症状

- `DataCopy` 静默少拷/越界；
- 结果尾部出现垃圾值；
- 编译期报 “address not aligned”；
- 数值正确但性能骤降（退化为逐元素）。

---

## 5. Cube 矩阵乘（GEMM）

### 5.1 `Matmul` 是 Cube 的入口

带权重的矩阵乘应优先使用 Cube：

- 高层：`AscendC::Matmul` / `MatmulImpl`（推荐）；
- 旧接口：`Mmad`（需手动管理 L0A/L0B/L0C fragment）。

`Matmul` 内部完成：

```text
GM -> L1 -> L0A/L0B -> Cube(K 累加) -> L0C -> (可选) UB -> GM
```

### 5.2 mixed precision 与累加

- 输入常为 **FP16/BF16**，**累加通常是 FP32**；
- 因此不要宣称“纯 FP32 GEMM 精度”，而应按混精验收（NRMSE / cosine / 有限性 / 逐步梯度）；
- 参考实践：Cube 内部用 FP16 operand + FP32 accumulate，公开张量为 FP32。

### 5.3 分形格式与 layout

Cube 的 A/B fragment 有其偏好的分形（fractal）格式，`Matmul` 可自动转换，但会引入搬运开销。
当手写 `Mmad` 或需要极致性能时，必须显式构造 fragment 布局。

不要假设“行主序 contiguous 就是最优 layout”。

### 5.4 Tiling 设计

- L0A/L0B/L0C 容量决定了单次 Cube 的 M/N/K tile 上限；
- K 方向常需分块并累加到 L0C；
- 双缓冲（double buffer）用于隐藏 L1 搬运延迟；
- `Matmul` 的 `SetTensorA/SetTensorB/SetBias` + `IterateAll` 是典型的流水写法。

---

## 6. Vector 算子与规约

### 6.1 逐元素算子

Ascend C 提供 `Add` / `Mul` / `Sub` / `Div` / `Exp` / `Sqrt` / `Max` / `Min` / `Cast` 等，
在 UB 上按 chunk 执行。软硬件差异：

- 输入/输出必须在 UB（LocalTensor）；
- 作用域是 chunk，不是全张量；
- 溢出/饱和行为与浮点模型需按 API 说明确认。

### 6.2 规约

RMSNorm / Softmax / LayerNorm 的规约要用层级接口：

```text
Row 内部分归约 (WholeReduceSum / BlockReduceSum)
    -> 跨 chunk 合并
    -> 广播回去做归一化
```

不要用 GPU 的“warp shuffle 树”思维手写；昇腾的规约是显式的 chunk 级接口 + 手动合并。

### 6.3 数据类型转换

`Cast` 在 Vector 上执行。混精流程里常见：

```text
FP32 -> FP16 (Cube 输入)
FP32 (L0C 累加) -> FP32/FP16 (输出)
```

注意 Cast 的对齐与 round mode。

---

## 7. 流水与同步

### 7.1 Queue 即同步

`TQue` 的 `EnQue`/`DeQue` 承担了 GPU 里 `__syncthreads()` + 依赖管理的部分职责：

```text
CopyIn  : AllocTensor -> DataCopy -> EnQue
Compute : DeQue -> Vector/Matmul -> EnQue
CopyOut : DeQue -> DataCopy -> FreeTensor
```

**不要**在 Ascend C 里手写 GPU 风格的 barrier。

### 7.2 细粒度同步

当需要更细的流水控制时使用：

- `SetFlag` / `WaitFlag`（事件级依赖）；
- `PipeBarrier<PIPE_ALL>()`（管线屏障，慎用，会打断流水）；
- `SyncAll()`（核间同步，用于跨 block 协作 / Mix AIC-AIV 协同）。

### 7.3 双缓冲与流水

理想流水：

```text
预取 tile n+1 (DataCopy)
        ↓
计算 tile n (Vector/Cube)
        ↓
回写 tile n-1
```

要点：

- 用 `BUFFER_NUM >= 2` 的 Queue 实现 double buffer；
- 三级流水（CopyIn / Compute / CopyOut）尽量重叠；
- 过度 `PipeBarrier` 会把流水串行化。

### 7.4 AIC / AIV 协同（MIX kernel）

在 MIX 模式下，Cube（AIC）与 Vector（AIV）可以并行：把 GEMM 放 Cube、把逐元素/规约放 Vector，
用 `SyncAll` 或队列协调。这是 Ascend 高性能算子的核心手法。

---

## 8. FlashAttention / 融合算子迁移注意

从 NVIDIA/HIP Kernel 迁移到 Ascend C 时，需要重新设计：

- 一个 block 负责多少行 Q、多少个 head；
- Q/K/V/S 在 UB/L1 中的 tile 大小；
- score→softmax→@V 的融合层级（Cube 做 QK 与 PV，Vector 做 softmax 缩放）；
- online softmax 的 running max/sum 如何在 chunk 间维护；
- L0C 累加与 UB 中间结果的搬运；
- 是否使用 MIX（Cube+Vector 并行）；
- score tile 的 causal 掩码与 tail。

### 8.1 UB/L0 容量约束

FlashAttention 同时驻留 Q/K/V/S 的 tile 时，UB 与 L1 容量会很快耗尽。
必须精确核算：

```text
UB 需求 ≈ (各 LocalTensor 元素数 × sizeof(dtype)) × BUFFER_NUM
L1 需求 ≈ (K/V tile 元素数 × sizeof(dtype)) × 双缓冲
```

超限的典型处理：

- 缩小 block 处理的 Q 行数；
- 缩小 head_dim tile；
- K/V 只缓存当前需要的一段；
- 降低 BUFFER_NUM。

### 8.2 Softmax 数值

- 用 running max（subtract max）保证数值稳定；
- 缩放因子（1/sqrt(d)）可与 Q 预先相乘（注意 fp16 精度）；
- 规约用 VecReduce，避免逐元素循环。

---

## 9. 多卡与 HCCL

昇腾多卡集合通信使用 **HCCL**（对应 NVIDIA NCCL / AMD RCCL），而非 `nccl`/`rccl`。

- Host 侧通过 HCCL API（或框架封装）发起 allreduce / allgather / reducescatter / send/recv；
- 算子级通信（如 TP 的 allreduce）需要与计算流水重叠；
- 单机多卡与多机多卡部署细节不同，拓扑要点以 `npu-smi` 与 HCCL 文档为准。

Tensor Parallel 请参考任务知识库 `distributed/tensor_parallel.md` 的逻辑切分规则，
把其中的 NCCL/RCCL 集体调用替换为 HCCL 等价物。

---

## 10. 性能监控与 Profiling

### 10.1 基础监控

```bash
npu-smi info
watch -n 1 npu-smi info     # 观察 AICore%/HBM/功耗/温度
```

### 10.2 msprof

CANN 的 profile 工具是 `msprof`（对应 NVIDIA Nsight Systems/Compute、AMD rocprof 的近似物）：

```bash
msprof --output=./prof --application="<你的可执行或脚本>"
```

产物通常包括：

- `PROF_*` 目录；
- MindStudio Profiler 输出（timeline、算子耗时、AI Core 指标等）。

要点：

- 采集会显著影响性能，用于定位瓶颈，不用于最终性能数字；
- 单算子耗时尽量用 device event / 多次 warmup+repeat，而不是单次 profile 读数；
- 需要 root 或特定权限的操作要按环境确认。

### 10.3 与 GPU 工具的对应关系（仅功能类比）

| NVIDIA | Ascend 近似工具 |
| --- | --- |
| `nvidia-smi` | `npu-smi` |
| Nsight Systems | `msprof`（timeline） |
| Nsight Compute | `msprof`（AI Core / 算子指标） |
| `cuobjdump`/SASS | 无同等公开工具，需依赖官方工具链 |
| `nccl` | `hccl` |

**不能**认为指标名称、采集粒度与 Roofline 数据能一一对应。

---

## 11. ISA 与反汇编

昇腾不像 GPU 那样提供公开的 SASS/AMDGCN 反汇编工作流。可确认的手段有限：

- 依据 CANN 文档确认可用算子与指令；
- 依据编译告警/错误确认对齐与容量问题；
- 依据 `msprof` 定位是 Cube-bound 还是 Vector-bound 还是搬运-bound；
- 微基准（microbenchmark）测量具体操作的吞吐/延迟。

不要凭空推断某个 ISA 指令一定可用。

---

## 12. Kernel 优化检查顺序

1. 验证数值正确性（对 CPU/PyTorch reference）；
2. 验证边界与 tail（非整除 shape、非对齐长度）；
3. 检查 Tiling 与 block 切分是否整除、是否均衡；
4. 检查 DataCopy 对齐与长度；
5. 检查 UB 占用与 BUFFER_NUM（是否 double buffer）；
6. 检查是否用了 Cube 做 GEMM（而不是 Vector 手算）；
7. 检查 L0/L1 容量与 K 分块；
8. 检查 Vector 是否按 chunk 处理、规约是否用层级接口；
9. 检查 AIC/AIV 是否能并行（是否可 MIX）；
10. 检查流水是否真正重叠（CopyIn/Compute/CopyOut）；
11. 用 `msprof` 定位瓶颈（Cube / Vector / Move）；
12. 与 CANN 库算子（aclnn）对比。

---

## 13. 常见错误认知

### 错误 1：把 CUDA/HIP 的 SIMT kernel 直接搬过来

错误。昇腾没有 warp/lane 概念，且矩阵乘属于 Cube 而非 Vector。必须按 block + tiling + 显式搬运重写。

### 错误 2：Vector 里手写 GEMM

错误。GEMM 应走 Cube（`Matmul`/`Mmad`）；在 Vector 上算矩阵乘会损失绝大部分吞吐。

### 错误 3：假设所有 910B 规格相同

错误。910B1/B2/B3/B4 在 AI Core 数量、HBM、频率档上不同，必须以本机与官方规格为准。

### 错误 4：DataCopy 不需要对齐

错误。DataCopy 有对齐要求（常见 32B），不对齐会少拷/越界/性能骤降。

### 错误 5：Cube 混精等于 FP32 GEMM

错误。Cube 常用 FP16/BF16 输入 + FP32 累加，应按混精标准验收精度。

### 错误 6：`PipeBarrier`/`SyncAll` 可以随便用

错误。过度使用会把流水串行化、抹平 AIC/AIV 并行收益。

### 错误 7：`npu-smi` 的利用率就是算子瓶颈

不准确。它反映整卡 AICore 占用，需结合 `msprof` 才知是 Cube / Vector / Move 哪一段受限。

---

## 14. 当前可确认与不可确认边界

### 14.1 可由本机/工具确认

- 芯片名（`910B` 等）、Health、功耗、温度；
- AICore 利用率、HBM 占用；
- CANN 版本、`ASCEND_HOME_PATH`；
- 可用工具链（`ccec` / `msopgen` / `msprof`）；
- 设备节点 `/dev/davinci*` 是否存在。

### 14.2 仍需官方文档/实测确认

- AI Core 精确数量与 Cube/Vector 规格；
- L1/L0A/L0B/L0C/UB 的精确容量与带宽；
- HBM 峰值带宽；
- FP16/BF16/INT8/FP8 峰值算力；
- 时钟频率与功耗墙；
- 具体 ISA 指令集与可用 intrinsic；
- 382 版本之后各版本的行为差异；
- HCCL 拓扑与带宽。

这些内容应通过以下方式进一步确认：

```text
华为昇腾官方硬件规格书
CANN 官方文档与 Ascend C API 参考
Ascend/samples 官方样例
msprof 实测
微基准测试
```

---

## 15. 总结

针对 Ascend 910B 进行高性能 Ascend C Kernel 开发时，总体思路：

```text
Block + Tiling 模型
+ Cube 做 GEMM（Matmul/Mmad）
+ Vector 做逐元素与层级规约
+ 显式 DataCopy（对齐 32B）
+ TQue/TPipe 管理 UB 与同步
+ Double Buffer 流水
+ AIC/AIV (MIX) 并行
+ HCCL 多卡
+ msprof 定位瓶颈
```

不应直接照搬 CUDA/HIP 的：

```text
warp/lane 映射
__syncthreads / shuffle 规约
寄存器级 SPMD GEMM
cp.async / TMA
cuBLAS/hipBLAS 直接替换
nccl/rccl 直接替换
```

最关键边界：

1. 昇腾是 Cube + Vector + Scalar 的显式架构，不是 SIMT；
2. GEMM 必须走 Cube；
3. DataCopy 有对齐要求；
4. 容量（UB/L0/L1）决定了 tile 设计；
5. 910B 各型号规格不同，不能一概而论；
6. 精度按混精（FP16/BF16 输入 + FP32 累加）验收；
7. 用 `msprof` 而非 `npu-smi` 定位算子瓶颈。

---

## 16. 联网资料来源

编写本知识库时参考了以下公开资料（具体版本号以实际环境为准）：

- 华为昇腾社区官网与 CANN 文档中心：`https://www.hiascend.com/document`
- CANN `msprof` 性能调优工具文档（昇腾社区文档，step_trace / profiling 章节）
- `Ascend/samples` 官方 Ascend C 自定义算子样例：`https://github.com/Ascend/samples`
- `mamba-ascendc`（AscendC 原生算子实践，含 CANN + torch_npu + msprof 与 910B3/950PR 实测）：
  `https://github.com/So-cean/mamba-ascendc`
- `triton-ascend`：`https://github.com/Ascend/triton-ascend`
- CANN `ops-transformer` 实验性 Mamba 子算子：
  `https://gitcode.com/cann/ops-transformer`

> 其中 AscendC 的执行路径、AIC/AIV 协同、Cube FP16 operand + FP32 accumulate、custom OPP 打包、
> `ASCEND_HOME_PATH`、910B3/950PR 验证组合等细节，来自对上述公开仓库 README 的核对。
> 具体的 AI Core 数量、带宽、峰值算力等微架构数字未在公开 README 中给出，本文按要求标注为
> “需官方规格书确认”，不做臆测。
