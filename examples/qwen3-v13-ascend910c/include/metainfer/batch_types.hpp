#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "metainfer/paged_kv.hpp"
#include "metainfer/status.hpp"

namespace metainfer {

// ---------------------------------------------------------------------------
// Scheduler output (StepPlan) and the ragged packed batch metadata derived
// from it (PackedSequenceBatch).  continuous_batching.md §11/§14.
// ---------------------------------------------------------------------------

enum class StepKind { kPrefill = 0, kDecode = 1 };

// C++17 non-owning view; the pointee must stay stable for the whole in-flight
// step (the scheduler never mutates token history before Apply()).
struct TokenRange {
  const int32_t* data = nullptr;
  size_t size = 0;
};

struct SamplingConfig {
  float temperature = 0.0f;
  int32_t top_k = 0;       // 0 == disabled
  float top_p = 1.0f;      // 1.0 == disabled
  float repetition_penalty = 1.0f;
  uint64_t seed = 0;

  Status Validate() const;
  bool greedy() const { return temperature <= 0.0f; }
};

struct ScheduledSequence {
  SequenceId sequence_id = 0;
  StepKind kind = StepKind::kDecode;
  TokenRange input_token_ids;
  int64_t start_position = 0;   // == past_length
  int64_t past_length = 0;      // KV committed tokens before this step
  bool samples_token = false;   // this row produces a sampled output token
  uint64_t sequence_generation = 0;
  SamplingConfig sampling;

  int64_t q_len() const { return static_cast<int64_t>(input_token_ids.size); }
  int64_t kv_len() const { return past_length + q_len(); }
};

struct StepPlan {
  uint64_t plan_id = 0;
  // Decode rows first, prefill rows last: each kind forms one contiguous row
  // range so the runtime can execute it as one packed sub-batch.
  std::vector<ScheduledSequence> rows;
  int64_t scheduled_tokens = 0;
  int64_t decode_rows = 0;
  int64_t prefill_rows = 0;

  bool empty() const { return rows.empty(); }
};

enum class KvAddressKind { kPagedBlocks = 0 };

// One contiguous row range executed by a single packed forward.  Owns the
// gather/mask geometry for exactly those rows, so a mixed tick never forces
// short decode rows to gather a long-context row's padded key length.
struct SubBatch {
  StepKind kind = StepKind::kDecode;
  int32_t row_begin = 0;
  int32_t row_end = 0;
  int32_t token_begin = 0;
  int32_t token_end = 0;
  int32_t gather_blocks_per_row = 0;  // mb
  int32_t kv_len_max = 0;             // S_max == block_size * mb
  int32_t q_len_max = 0;              // prefill only
  bool needs_mask = true;

  // Fine-grained IndexSelect mapping that lands the gathered KV directly in a
  // [rows, Nkv, S_max, D] contiguous buffer, which is what makes the batched
  // GQA matmul expressible as a 3-D strided view (batch index b*Nkv+n has the
  // uniform stride group*D on q and S_max*D on the gathered K/V).
  //   gather_slot_index[(r*Nkv + n)*S_max + s] = physical_slot(r,s)*Nkv + n
  std::vector<int64_t> gather_index;   // [rows * Nkv * S_max]
  // Iteration-13 A4: the DOUBLED index for the merged K|V gather over the
  // layer-interleaved pool view [2*pool_rows, D]: entry i is gather_index[i]
  // (a K row) and entry n+i is gather_index[i] + gather_plane_rows (the matching
  // V row), so ONE aclnnIndexSelect lands K rows then V rows in one scratch.
  // Empty when the merged route is not served; the separate route ignores it.
  std::vector<int64_t> gather_index2;  // [2 * rows * Nkv * S_max]
  // Iteration-13 A4: the DOUBLED slot index for the merged K|V scatter over the
  // interleaved pool view [2*pool_rows, row_elems]: entry t is slot_rows[t] (a K
  // row) and entry n_tok+t is slot_rows[t] + write_plane_rows (its V row), so
  // ONE aclnnInplaceIndexCopy scatters the contiguous merged fp16 [T, 2*KV]
  // staging buffer.  Empty when the merged route is not served.
  std::vector<int64_t> slot_rows2;     // [2 * tokens]
  // Iteration-13 A5: true when the prefill mask below is replicated over the Nq
  // query heads on the HOST ([rows * Nq * q_len_max * S_max]) so the device
  // issues ONE same-shape add instead of Nq per-head adds.  False keeps the
  // iteration-12 [rows * q_len_max * S_max] layout and the Nq adds.
  bool mask_head_expanded = false;
  std::vector<float> mask;             // decode:   [group * rows * Nkv * S_max], head expanded
                                       // prefill:  [rows * q_len_max * S_max], or
                                       //           [rows * Nq * q_len_max * S_max] when
                                       //           mask_head_expanded
  std::vector<int32_t> row_sample_slot;      // [rows] -1 or index into the R rows
  std::vector<int32_t> sample_token_index;   // [R] token index local to token_begin

  int64_t rows() const { return row_end - row_begin; }
  int64_t tokens() const { return token_end - token_begin; }
  int64_t sample_rows() const { return static_cast<int64_t>(sample_token_index.size()); }
};

constexpr size_t kMaxSubBatches = 2;

// Ragged packed batch.  B rows, T = sum(q_lens) tokens, no padding of the
// token axis.  All vectors are owned by the assembler's reusable buffers.
struct PackedSequenceBatch {
  std::vector<SequenceId> sequence_ids;     // [B]
  std::vector<int32_t> token_ids;           // [T]
  std::vector<int32_t> positions;           // [T]
  std::vector<int32_t> sequence_offsets;    // [B+1]
  std::vector<int32_t> token_rows;          // [T]
  std::vector<int32_t> past_lengths;        // [B]
  std::vector<int32_t> q_lens;              // [B]
  std::vector<uint8_t> row_is_decode;       // [B]
  KvAddressKind kv_address_kind = KvAddressKind::kPagedBlocks;
  std::vector<int32_t> block_tables;        // [B * stride], -1 == unused
  std::vector<int64_t> slot_rows;           // [T] physical KV slot written this tick
  int32_t block_table_stride = 0;
  int64_t max_total_tokens = 0;             // configured T upper bound
  int64_t vocab_size = 0;                   // token-id range check
  bool all_greedy = false;                  // all sampling rows use temperature<=0
  uint64_t plan_id = 0;

  std::vector<SubBatch> sub_batches;        // 1 (pure) or 2 (mixed tick)

  int64_t rows() const { return static_cast<int64_t>(sequence_ids.size()); }
  int64_t tokens() const { return static_cast<int64_t>(token_ids.size()); }

  // Every invariant of paged_kv_cache.md §13.1 and continuous_batching.md §14,
  // checked against the live cache BEFORE any upload and before any kernel.
  Status Validate(const PagedKvCache& kv) const;
};

}  // namespace metainfer
