# CANN / Ascend C 后端契约

> 权威级别：选择 Huawei CANN / Ascend C，或在昇腾设备上选择通用 ACL 时的强制契约。

## 1. 工具链选择

编译器、SDK、Library 和 SoC 目标必须来自 `hardware_profile.json`。
`/usr/local/Ascend/ascend-toolkit/latest` 只是常见路径，不是可以无条件写死的规范。

Configure 日志至少记录：

```text
CMake version / C++ standard
ccec / bisheng compiler path and version
ASCEND_HOME_PATH
SoC version (ascend910b / ascend910_93x ...)
ACL runtime / aclnn / HCCL resolved library path
enabled/disabled capabilities and probe result
```

推荐 CMake 入口：

```cmake
cmake_minimum_required(VERSION 3.16)
project(native_qwen3 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT DEFINED ENV{ASCEND_HOME_PATH})
  message(FATAL_ERROR "ASCEND_HOME_PATH must come from hardware discovery")
endif()

add_library(metainfer_acl
  src/backend/acl_backend.cpp
  src/operators/rms_norm.cpp
  src/operators/rope.cpp)
target_include_directories(metainfer_acl PUBLIC include
  $ENV{ASCEND_HOME_PATH}/include)
target_link_libraries(metainfer_acl PUBLIC
  ascendcl acl_op_compiler ascendc_runtime)
```

具体最低 CMake 版本、库名与 include 布局随 CANN 版本变化，必须在目标环境验证。

## 2. 统一错误处理

每个 ACL Runtime、aclnn、HCCL 返回值都必须检查：

```cpp
#define ACL_RETURN_IF_ERROR(expr)                                        \
  do {                                                                   \
    const aclError _status = (expr);                                     \
    if (_status != ACL_SUCCESS) {                                        \
      return BackendError(#expr, AclGetErrorString(_status),             \
                          __FILE__, __LINE__, CurrentRankAndDevice());   \
    }                                                                    \
  } while (false)
```

宏只是示意。错误必须包含 Operation、Rank、Device、Source Location 和 SDK Error。

Kernel 提交后及时读取提交错误，异步错误在明确的 Stream 边界观察：

```cpp
kernel_launch(args, blockDim, stream);
ACL_RETURN_IF_ERROR(aclrtGetLastError());
// 不在每个生产算子后 aclrtSynchronizeStream()；在 Step/Event 边界检查异步状态。
```

## 3. Dispatch 层级

1. Dense GEMM 优先使用“目标 CANN 已提供且 Probe 通过”的 `aclnn` 公开算子
   （如 `aclnnMatmul` / `aclnnLinear`）；
2. RMSNorm、RoPE、KV 搬运等使用可移植的 Ascend C Vector 基线；
3. 融合 / MIX（Cube+Vector）Kernel 只能在能力检查、正确性和性能测试后启用；
4. 缺少必须 Library 时，选择已验证的 Ascend C 替代或明确失败。

禁止：

- 把上游最新 CANN API 当作目标 CANN 版本必然支持；
- 照搬 CUDA Warp Size / SM 数量 / Shared Memory 或 HIP wavefront 限制；
- 在 Vector 上手写矩阵乘替代 Cube；
- Accelerator 错误后静默执行 CPU 算子；
- 服务启动时下载/编译第三方依赖。

## 4. Backend 能力结构

```cpp
struct AscendCapabilities {
  int runtime_version = 0;
  std::string soc_name;               // 来自 hardware_profile / npu-smi
  int aicore_count = 0;
  std::size_t ub_bytes = 0;
  std::size_t l1_bytes = 0;
  std::size_t l0c_bytes = 0;
  bool bf16 = false;
  bool int8 = false;
  bool fp8 = false;
  bool hccl = false;
  bool msprof = false;
};

Result<AscendCapabilities> ProbeAscendCapabilities(int logical_device);
```

所有优化分派必须依赖这些“已验证能力”，不能只写 `if (soc_name == "910B")`。

## 5. 必需 Probe

在框架实现前先完成：

```text
aclrtGetDeviceCount / aclrtGetDeviceProperties
aclrtSetDevice -> aclrtMalloc -> aclrtMemcpy -> 自定义 Ascend C Kernel -> 校验 -> aclrtFree
指定 DType 的 aclnn Matmul 与 Host Reference 对比
TP 需要的 Broadcast / AllReduce（HCCL）
msprof（如果声明支持）
```

Probe 的 Source、Build Command、Exit Code、Output 和设备映射必须存档。

## 6. 性能可移植性

Ascend C Kernel 的 block 数、Tiling（tile 大小、循环深度）、UB/L1 占用必须从
Runtime Properties 和实测中选择。每个 Specialized/Fused Kernel 必须记录支持的
Shape、DType、SoC、Tolerance、Benchmark Range 和 Fallback ID。

平台细节见 `platform/ascend_910b_hardware.md`；量化边界见
`07_improvementPlan/06_quantization_and_weight_formats.md`。
