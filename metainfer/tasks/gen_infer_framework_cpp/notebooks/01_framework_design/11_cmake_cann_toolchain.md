# CMake 与华为 CANN 工具链

先读：`00_contracts/hardware_profile_contracts.md`、`03_operators/06_cann_ascend_backend.md`。

## 1. 从硬件画像配置，而不是写死路径

典型命令结构：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DMETAINFER_CANN_ROOT="$ASCEND_HOME_PATH" \
  -DMETAINFER_SOC_VERSION="<hardware-profile-soc>"
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

`<...>` 是必须替换的探测值，不能原样复制。禁止根据 `910B` 猜测 SoC 版本；
必须以 `npu-smi` / `hardware_profile.json` 的芯片目标为准。

如果 `hardware_profile.json` 中没有 SoC 版本：

1. 查阅 `npu-smi info` 与 CANN 版本证据；
2. 运行 ACL Runtime Probe（`aclrtGetSocName` 类接口）；
3. 仍无法确认则报告 blocker；
4. 只有用户显式给出 Override 时才允许继续，并写入 Build Manifest。

## 2. 推荐顶层 CMake

```cmake
cmake_minimum_required(VERSION 3.16)
project(metainfer_native_qwen3 VERSION 0.1.0 LANGUAGES CXX)

option(METAINFER_ENABLE_ASCEND "Build CANN/Ascend backend" ON)
option(METAINFER_ENABLE_TESTS "Build tests" ON)
option(METAINFER_ENABLE_PROFILING "Enable native tracing hooks" ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(METAINFER_ENABLE_ASCEND)
  if(NOT METAINFER_CANN_ROOT)
    message(FATAL_ERROR "CANN root must be provided by hardware discovery")
  endif()
endif()

add_library(metainfer_core
  src/common/status.cpp
  src/common/tensor.cpp
  src/model/qwen3/config.cpp
  src/model/qwen3/weight_loader.cpp
  src/engine/scheduler.cpp
  src/engine/paged_kv_cache.cpp)
target_include_directories(metainfer_core PUBLIC include)
target_compile_features(metainfer_core PUBLIC cxx_std_17)

if(METAINFER_ENABLE_ASCEND)
  add_library(metainfer_ascend
    src/backend/ascend/acl_backend.cpp
    src/operators/rms_norm.cpp
    src/operators/rope.cpp
    src/operators/kv_cache.cpp)
  target_include_directories(metainfer_ascend PUBLIC include
    ${METAINFER_CANN_ROOT}/include)
  target_link_libraries(metainfer_ascend PUBLIC metainfer_core)
endif()

add_executable(metainfer_server
  src/main.cpp
  src/service/http_server.cpp)
target_link_libraries(metainfer_server PRIVATE metainfer_core metainfer_ascend)

if(METAINFER_ENABLE_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
```

该示例展示 Target 边界，不代表所有 CANN 版本都接受同一最低 CMake 版本或算子工程行为。
Agent 必须在目标服务器验证。

## 3. 依赖探测与能力编译

不要仅根据 Header 存在就启用能力。推荐“Find + Try Compile + Runtime Probe”三层判断。

```cmake
find_path(ACL_INCLUDE_DIR acl/acl.h
  HINTS "${METAINFER_CANN_ROOT}/include")
find_library(ACL_RUNTIME_LIBRARY
  NAMES ascendcl
  HINTS "${METAINFER_CANN_ROOT}/lib64" "${METAINFER_CANN_ROOT}/lib")
```

- Try Compile 一个最小 Ascend C 算子，确认 `ccec`/`bisheng` 与 SoC 目标可用；
- Runtime Probe 确认 ACL 初始化、设备数量与 aclnn 可用；
- 任何一层失败都降级或明确 blocker，不能静默启用。

## 4. 自定义算子工程

需要自定义 Ascend C 算子时，使用 CANN 的算子工程脚手架（`msopgen`）生成
prototype / tiling / kernel 骨架，并编译为 custom OPP 后加载。构建命令由
system-owned `build.sh` 负责，Agent 不要直接调用 `ccec` / `msopgen`。

## 5. 构建 Manifest

每个成功构建必须记录：CANN 版本、`ASCEND_HOME_PATH`、SoC 版本、编译器版本、
链接的 acl/aclnn/HCCL 库路径、启用的能力与 Probe 结果。数字必须可追溯到固件版本。
