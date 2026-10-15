# DCU Kernel Auto-Opt — Ascend NPU 迁移工作流（知识/迁移文档）

> 维护说明：本文档是 `WORKFLOW.md`（DCU/K100 版本）的 **Ascend 对应版**，用于把同一套
> “多 Agent + 多卡 → 生成/优化 → 可信正确性+性能 → 串行回归 → 报告”的闭环，迁移到华为昇腾
> （Ascend 910B / CANN）。
>
> **边界声明（重要）**：当前控制面引擎（`orchestrator/*.py`、`bridge/`、`assets/w8a8_baseline/`）
> 是 **DCU/HIP 专属**的，本文只提供**迁移知识与工作流对照**，不替换运行时代码。
> 所有 Ascend 细节为 `initial-validation`，须以目标 CANN 版本与实机为准；
> **不臆造** AI Core 数量、L0/UB 容量、峰值算力等微架构数字。
>
> 交叉参考：MetaInfer 的 Ascend 知识库——
> `opt_GEMM_kernel/notebooks/15_ascend910b_hardware_ISA.md`、`16_ascend_c_gemm_opt.md`、`17_ascend_msprof.md`；
> `gen_infer_framework_cpp/notebooks/03_operators/06_cann_ascend_backend.md`。

## 0. 这个功能是什么（DCU 版回顾）

在一个节点（worker29，4×K500SM_AI/gfx928）上用多 Agent + 4 GPU 对 DCU 算子做闭环优化，
当前主算子是 **INT8 W8A8 GEMM**（DeepSeek-V4 TP4/TP8 的六个逻辑 GEMM），内核语言 HIP C++
（DUMMA Tensor Core）。

**Ascend 版目标**：同样的闭环，主算子是 **INT8 W8A8 GEMM**，内核语言改为 **Ascend C**
（Cube INT8 matmul，FP32 累加），工具链改为 **CANN（ccec/bisheng + msopgen）**，
profiling 改为 **msprof**，集合通信改为 **HCCL**。

## 1. 阶段状态机映射

DCU 状态机（`orchestrator/phases.py`）：
`prepare → generate_kernel_repo → baseline → parallel_explore → skill_synthesis → serial_validate → report → finished`

Ascend 版**逐阶段等价**，只有“阶段内部实现”不同：

| 阶段 | DCU 实现 | Ascend 对应 |
|---|---|---|
| prepare | 解析表单 + 冻结 API 契约（M/N/K 合法性） | 相同；W8A8 量化布局按 CANN 校验（见 §3） |
| generate_kernel_repo | 渲染 HIP 扩展工程（`csrc/w8a8_gemm_hip.hip`） | 渲染 **CANN 算子工程**（`msopgen` 骨架：kernel/tiling/prototype） |
| baseline | 固定 **Triton Graph** 基线表 | 固定 **CANN aclnn / torch_npu / vLLM-Ascend** 基线表 |
| parallel_explore | 每 GPU 一个 worker 改 `w8a8_gemm_hip.hip` | 每 NPU 一个 worker 改 **Ascend C kernel**（tiling + kernel） |
| skill_synthesis | 合并 accepted object + 渲染 dispatch | 合并 accepted **OPP/kernel** + 渲染 dispatch |
| serial_validate | 串行验证全部 API shape + 回归 | 相同（含 msprof 证据） |
| report | `final_report.json` | 相同 |

## 2. 角色与职责边界（沿用）

DCU 版的三层强制（提示词 + 运行时 `--disallowedTools` + 控制面 digest/git 校验）在 Ascend
版**完全适用**，只是“worker 只能改的文件”从 `csrc/w8a8_gemm_hip.hip` 变为
CANN 算子工程内的 **kernel/ tiling 源文件**（例如 `kernel/*.cpp`、`tiling/*`），
控制面仍拥有 API/backend/bindings/build/harness。

推荐保持同样的 **ADD-ONLY / 不碰控制面文件** 纪律。

## 3. 固定接口映射（W8A8）

DCU 固定调用面（`WORKFLOW.md §2.2`）：

```text
w8a8_gemm_out(x_q[M,K] int8, packed_weight, x_scale[M,1] fp32,
              packed_weight_scale[N,1] fp32, out[M,N] bf16, workspace) -> out
out[m,n] = bf16( int32_dot(x_q[m,:], weight[:,n]) * x_scale[m] * weight_scale[n] )
```

Ascend 对应：

- 计算主体使用 **Cube INT8 matmul + FP32 累加**（`AscendC::Matmul` 的 int8 配置，或 CANN 量化
  matmul 接口）；
- **per-token** `x_scale[M]` 与 **per-channel** `weight_scale[N]` 的反量化必须匹配 CANN 的
  量化 matmul 契约（scale 布局、累加精度、round 模式）；
- 输出 `bf16`/`fp16`；
- `workspace` 生命周期与 DCU 版一致（在 Graph/图捕获前分配，不计时）；
- **禁止**把自定义量化 block 直接强转成 `int8_t*` 丢给通用 INT8 GEMM（scale 粒度不匹配）。

## 4. 基线（Baseline）映射

- DCU：`w8a8_baselines.py::fixed_triton_graph_baseline` 按 `(tp, M, N, K)` 查 Triton Graph 基线。
- Ascend：建立等价的**固定基线表**，基线实现取 CANN 生态里的量化 GEMM：
  - 首选 `aclnn` 量化 matmul（若版本提供）；
  - 或 `torch_npu` / vLLM-Ascend 的量化 GEMM；
  - 计时用 **device event + 多次 warmup+repeat**（NPU 首次运行有算子编译/缓存开销，必须 warmup）。
- **新 shape 必须先补基线表**，查不到直接失败（与 DCU 版同一纪律）。

## 5. 构建与工具链映射

| DCU | Ascend |
|---|---|
| `hipcc` / DTK，`--offload-arch=gfx928` | `ccec`/`bisheng` + CANN，SoC 目标（如 `ascend910b`） |
| 扩展工程 `setup.py` + `csrc/*.hip` | CANN 算子工程（`msopgen` 骨架）编译为 **custom OPP** |
| CMake/Ninja 构建 | `build.sh`（system-owned）+ cmake，`ASCEND_HOME_PATH` |
| 环境 `DTK` | `source .../set_env.sh`；容器需透传 `/dev/davinci*`、`/dev/davinci_manager`、`/dev/hisi_hdc` |

Agent **不得**直接调用 `ccec`/`msopgen`/`cmake`，只能编辑源码并执行 `build.sh`（与 DCU 版一致）。

## 6. Profiling 映射

| DCU | Ascend |
|---|---|
| `profile_pmc.sh` + `hipprof` PMC | **`msprof`**（AI Core 指标 / 算子耗时 / timeline） |
| 关注 VGPR/LDS/Wave64 等 | 关注 **Cube / Vector / Move** 哪一段受限 |

用 `msprof` 判断瓶颈段，单算子耗时用 device event / 多次 warmup+repeat。详见
`opt_GEMM_kernel/notebooks/17_ascend_msprof.md`。

## 7. 关键常量与 shape 契约

DCU 版的 shape 契约（`M/N/K`、`K%32==0`、`N%16==0`、TP4/TP8 的 (K,N) 表、`MIN_M/MAX_M`、
`WORKSPACE_BUDGET_BYTES`）在 Ascend 版**沿用**，但需补充：

- Ascend Cube 的 **tile 对齐**要求（分形布局、DataCopy 32B 对齐）；
- 量化 matmul 的 **scale 粒度**校验；
- SoC 目标与可用的 INT8 能力（须 Probe，不能假定）。

## 8. 知识要点（Ascend C W8A8 GEMM）

- 昇腾是 **Cube + Vector + Scalar** 架构，GEMM 走 **Cube**（`Matmul`/`Mmad`），不能在 Vector 手写；
- Cube INT8 通常 **INT8 输入 + INT32/FP32 累加**，再乘 `x_scale`/`weight_scale` 反量化到 bf16/fp16；
- 存储层次 **GM/L1/L0A/L0B/L0C/UB**，`DataCopy` 对齐敏感（常见 32B）；
- 流水用 **Double Buffer**（L1→L0）；避免过度 `PipeBarrier`/`SyncAll`；
- 优化路线见 `opt_GEMM_kernel/notebooks/16_ascend_c_gemm_opt.md`。

## 9. 迁移清单与风险（诚实边界）

**需要做但本文未实现（控制面代码仍为 DCU 专属）**：

1. `w8a8_baselines.py` 增加 Ascend 基线表；
2. `gen_and_opt_pipeline` / `w8a8_pipeline` 的构建路径改为 CANN 算子工程；
3. `assets/w8a8_baseline/` 增加 Ascend 版基线（`ccec` 工程 + `build.sh` + harness）；
4. `pmc_profile.py` → `msprof` 采集；
5. `config.py` 的 `target_hardware`/`kernel_language` 增加 Ascend 选项并放行对应校验；
6. `form.yaml` 增加 Ascend 目标与 Ascend C 语言选项。

**风险 / 未验证**：

- CANN 各版本量化 matmul 的接口与 scale 布局差异；
- custom OPP 打包与算子缓存带来的首次运行开销；
- 实机精度（INT8 混精）与 DCU 基线的可比性；
- 本文所有 Ascend 细节均未在实机验证。

## 10. 参考

- `WORKFLOW.md`（DCU 版本，权威现状）
- `opt_GEMM_kernel/notebooks/15_ascend910b_hardware_ISA.md`、`16_ascend_c_gemm_opt.md`、`17_ascend_msprof.md`
- `gen_infer_framework_cpp/notebooks/03_operators/06_cann_ascend_backend.md`、`01_framework_design/11_cmake_cann_toolchain.md`
- 华为昇腾社区 / CANN 文档中心：`https://www.hiascend.com/document`
