#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "metainfer/batch_types.hpp"
#include "metainfer/paged_kv.hpp"
#include "metainfer/status.hpp"

namespace metainfer {

struct BatchLimits {
  int64_t max_rows = 16;               // B_max == max_active_sequences
  int64_t max_tokens = 640;            // T_max == max_batched_tokens
  int64_t block_table_stride = 256;    // ceil(max_context / block_size)
  int64_t max_kv_len = 4096;           // S_max upper bound
  int64_t max_prefill_rows = 2;
  int64_t max_prefill_chunk = 256;
  int64_t vocab_size = 151936;
  int64_t num_q_heads = 16;            // for the head-expanded route-C gather
};

// Turns a frozen StepPlan plus the committed KV views into the ragged packed
// batch metadata, validates every invariant, and uploads the device copies.
// All host and device buffers are allocated once in Initialize(): the tick
// path performs no allocation.
class BatchAssembler {
 public:
  BatchAssembler() = default;
  ~BatchAssembler() = default;
  BatchAssembler(const BatchAssembler&) = delete;
  BatchAssembler& operator=(const BatchAssembler&) = delete;

  Status Initialize(const PagedKvConfig& kv_config, const BatchLimits& limits);

  // Host-side assembly.  Does NOT touch the device.  Decode rows must come
  // first in the plan so each kind forms one contiguous row range.
  Status Assemble(const StepPlan& plan, const PagedKvCache& kv, PackedSequenceBatch* out);
  // All invariants, checked before any upload and before any kernel launch.
  Status Validate(const PackedSequenceBatch& batch, const PagedKvCache& kv) const;
  // Stream-ordered H2D of every device metadata array used this tick.
  Status Upload(const PackedSequenceBatch& batch);

  // ---- global device metadata (valid after Upload) --------------------------
  const int64_t* dev_token_ids() const { return ids_i64_.as<int64_t>(); }
  const int64_t* dev_positions() const { return positions_i64_.as<int64_t>(); }
  const int64_t* dev_slot_rows_i64() const { return slot_rows_i64_.as<int64_t>(); }
  const int32_t* dev_slot_rows_i32() const { return slot_rows_i32_.as<int32_t>(); }
  const int32_t* dev_block_tables() const { return block_tables_.as<int32_t>(); }
  const int32_t* dev_past_lengths() const { return past_lengths_.as<int32_t>(); }

  // ---- per sub-batch device metadata ----------------------------------------
  const int64_t* dev_gather_index(size_t sub) const {
    return gather_index_[sub].as<int64_t>();
  }
  // Iteration-13 A4 merged K|V routes: the doubled index arrays (valid after
  // Upload; empty/unused when the merged route is not served).
  const int64_t* dev_gather_index2(size_t sub) const {
    return gather_index2_[sub].as<int64_t>();
  }
  const int64_t* dev_slot_rows2(size_t sub) const { return slot_rows2_[sub].as<int64_t>(); }
  // Plane row counts the doubled indices are offset by (K plane then V plane).
  int64_t write_plane_rows() const;
  int64_t gather_plane_rows() const;
  // Iteration-13 A5: the byte cap on the host-expanded prefill mask.  The
  // expanded route is taken only when rows*Nq*q_len_max*kv_len_max*4 fits in
  // BOTH this cap and the already-allocated mask buffer, so a long-context
  // chunked prefill can never be asked to fill and upload 16x its mask.
  size_t prefill_mask_expand_cap() const { return mask_expand_cap_; }
  const float* dev_mask(size_t sub) const { return mask_[sub].as<float>(); }
  const int64_t* dev_sample_index(size_t sub) const { return sample_index_[sub].as<int64_t>(); }

  uint64_t upload_count() const { return upload_count_; }

 private:
  PagedKvConfig kv_config_;
  BatchLimits limits_;
  bool ready_ = false;

  DeviceBuffer ids_i64_;
  DeviceBuffer positions_i64_;
  DeviceBuffer slot_rows_i64_;
  DeviceBuffer slot_rows_i32_;
  DeviceBuffer block_tables_;
  DeviceBuffer past_lengths_;
  DeviceBuffer gather_index_[kMaxSubBatches];
  DeviceBuffer gather_index2_[kMaxSubBatches];
  DeviceBuffer slot_rows2_[kMaxSubBatches];
  DeviceBuffer mask_[kMaxSubBatches];
  size_t mask_expand_cap_ = 0;
  DeviceBuffer sample_index_[kMaxSubBatches];

  // Reusable host staging for the widened int64 arrays.
  std::vector<int64_t> stage_ids_;
  std::vector<int64_t> stage_positions_;
  std::vector<int64_t> stage_samples_;
  std::vector<int32_t> stage_slot32_;

  uint64_t upload_count_ = 0;
};

}  // namespace metainfer
