cmake_minimum_required(VERSION 3.16)
project(metainfer CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(ASCEND_CANN_PACKAGE_PATH "/home/developer/Ascend/ascend-toolkit/latest"
    CACHE PATH "CANN toolkit root")

if(NOT EXISTS "${ASCEND_CANN_PACKAGE_PATH}/include/acl/acl.h")
  message(FATAL_ERROR
    "CANN toolkit not found at ${ASCEND_CANN_PACKAGE_PATH} "
    "(expected include/acl/acl.h). Refusing to build without the system ACL/aclnn libraries.")
endif()

add_compile_options(-O3 -g -Wall -Wextra -Wno-unused-parameter)

include_directories(${CMAKE_SOURCE_DIR}/include ${ASCEND_CANN_PACKAGE_PATH}/include)
link_directories(${ASCEND_CANN_PACKAGE_PATH}/lib64)

set(METAINFER_CORE_SRC
    src/status.cpp
    src/gguf.cpp
    src/qwen3_config.cpp
    src/model_loader.cpp
    src/unicode_ranges.cpp
    src/bpe_pretokenizer.cpp
    src/chat_template.cpp
    src/tokenizer.cpp
    src/ascend_device.cpp
    src/ascend_ops.cpp
    src/paged_kv.cpp
    src/batch_types.cpp
    src/batch_assembler.cpp
    src/qwen3_batch_runtime.cpp
    src/qwen3_runtime.cpp
    src/sampler.cpp
    src/scheduler.cpp
    src/inference_service.cpp
    src/engine.cpp
    src/json.cpp
    src/http_server.cpp
    src/openai_api.cpp
    src/op_probes.cpp
    src/selftests.cpp)

add_executable(metainfer_cpp_server src/main.cpp ${METAINFER_CORE_SRC})
add_executable(qwen3_numeric_tests
    src/numeric_tests.cpp
    src/cpu_reference.cpp
    ${METAINFER_CORE_SRC})

foreach(tgt metainfer_cpp_server qwen3_numeric_tests)
  target_link_libraries(${tgt} PRIVATE ascendcl opapi nnopbase runtime pthread dl)
endforeach()
