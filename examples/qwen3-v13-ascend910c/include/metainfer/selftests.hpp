#pragma once

#include <string>

#include "metainfer/engine.hpp"

namespace metainfer {

// In-process gates driven by metainfer_cpp_server.  Each prints exactly one
// JSON object on stdout and returns 0 only when every check passed.

// Paged block-manager transaction matrix (paged_kv.block_lifecycle).
int run_selftest_paged_kv(const EngineOptions& opts);

// 16 distinct greedy prompts: batch-16 token sequences must equal the batch-1
// sequences exactly (continuous_batching.sequence_isolation).
int run_selftest_equivalence(Qwen3Engine& engine);

// Admission / backpressure / no-serialisation gate
// (continuous_batching.admission + integration).
int run_selftest_batching(Qwen3Engine& engine);

}  // namespace metainfer
