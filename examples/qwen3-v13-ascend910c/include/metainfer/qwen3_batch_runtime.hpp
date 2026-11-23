#pragma once

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

#include "metainfer/ascend_device.hpp"
#include "metainfer/ascend_ops.hpp"
#include "metainfer/batch_assembler.hpp"
#include "metainfer/batch_types.hpp"
#include "metainfer/model_loader.hpp"
#include "metainfer/paged_kv.hpp"
#include "metainfer/qwen3_config.hpp"

namespace metainfer {

struct BatchRuntimeConfig {
  int32_t max_seq_len = 4096;
  int32_t max_rows = 16;
  int32_t max_tokens_per_step = 640;
  int32_t block_table_stride = 256;
  int32_t max_prefill_rows = 2;
  int32_t max_prefill_chunk = 256;
  // false => the per-row prefill attention loop only (always implemented);
  // kept as a switch so the numeric harness can exercise both routes.
  bool prefill_attn_batched = false;
  // Production scheduler uses decode-only device argmax; numeric equivalence
  // tests set this false so they can inspect the full logits rows.
  bool enable_device_greedy = true;
};

struct ForwardResult {
  std::vector<float> logits;              // [R, V] host copy, R == sampling rows
  std::vector<int32_t> row_of_sample;     // [R] -> StepPlan row index
  std::vector<int32_t> sample_slot_of_row;  // [B] -> index into [0,R), -1 if none
  std::vector<int32_t> greedy_ids;          // [B] device-argmax ids, -1 if not greedy
  bool all_greedy = false;
  int64_t rows_executed = 0;              // max packed rows of any executed sub-batch
  int64_t plan_rows = 0;
  int64_t tokens_executed = 0;
  bool finite_checked = false;
  bool greedy_range_checked = false;  // the [0,V) id check ran on the device path

  void clear(int64_t B) {
    logits.clear();
    row_of_sample.clear();
    sample_slot_of_row.assign(static_cast<size_t>(B), -1);
    greedy_ids.assign(static_cast<size_t>(B), -1);
    all_greedy = false;
    rows_executed = 0;
    plan_rows = B;
    tokens_executed = 0;
    finite_checked = false;
    greedy_range_checked = false;
  }
  int64_t sample_rows() const { return static_cast<int64_t>(row_of_sample.size()); }
};

// The ONE forward implementation in the tree: a packed multi-row Qwen3 forward
// over a ragged batch, reading and writing KV through each row's own paged
// block table.  Prefill and decode differ only in the attention call.
class Qwen3BatchRuntime {
 public:
  Qwen3BatchRuntime(Qwen3GgufModel& model, PagedKvCache& kv, const BatchRuntimeConfig& cfg);
  ~Qwen3BatchRuntime();
  Qwen3BatchRuntime(const Qwen3BatchRuntime&) = delete;
  Qwen3BatchRuntime& operator=(const Qwen3BatchRuntime&) = delete;

  bool initialize(std::string* err);  // every device buffer allocated once
  bool ready() const { return ready_; }

  // Iteration-10 W9: run the REAL aclnn ops on scratch buffers over the whole
  // served shape grid -- decode (B, mb) pairs and the packed prefill token
  // counts -- so every first-use tiling cost is paid at load instead of inside
  // the oracle's single-shot c=16 level.  It touches ONLY the op layer: no
  // Forward, no KV state, no scheduler, no block accounting, so
  // max_observed_batch_size and the continuous-batching evidence are untouched.
  bool warm_shapes(std::string* err);
  bool shape_warmup_enabled() const { return warm_enabled_; }
  int64_t shape_warmup_shapes() const { return warm_shapes_run_; }
  double shape_warmup_ms() const { return warm_ms_; }
  uint64_t shape_warmup_ws_grow_after() const { return warm_ws_grow_after_; }
  // Iteration-11 C4: prepared-executor cache entries populated by warm_shapes(),
  // i.e. BEFORE InferenceService::Start() opens the counter window.
  int64_t shape_warmup_op_cache_entries() const { return warm_op_cache_entries_; }

  // Runs every sub-batch of an already-validated, already-uploaded batch.
  bool Forward(const PackedSequenceBatch& batch, const BatchAssembler& assembler,
               ForwardResult* result, std::string* err);

  int32_t max_seq_len() const { return cfg_.max_seq_len; }
  // Test-only toggle so the numeric equivalence harness can drive the SAME
  // runtime (and its single KV pool) through both the host-logits path and the
  // served device-greedy path.  Serving never calls this (the value is fixed at
  // construction from BatchRuntimeConfig).
  void set_enable_device_greedy(bool on) { cfg_.enable_device_greedy = on; }
  uint64_t device_call_count() const { return device_calls_.load(); }
  uint64_t forward_count() const { return forwards_; }
  // Iteration-10 W0.2 denominators: the number of executed model sub-batch
  // calls, the packed rows they carried, and how many of them carried BOTH
  // prefill and decode rows (0 while a mixed tick is still split in two).
  uint64_t sub_batch_call_count() const { return sub_batch_calls_; }
  uint64_t rows_executed_total() const { return rows_executed_total_; }
  uint64_t mixed_forward_count() const { return mixed_forwards_; }
  uint64_t decode_forward_count() const { return decode_forwards_; }
  uint64_t prefill_forward_count() const { return prefill_forwards_; }
  // Iteration-11 C3 (P0.2): the forward phase split.  `dispatch` is the host
  // time spent enqueuing every aclnn launch of the sub-batch; `sync_wait` is the
  // single trailing aclrtSynchronizeStream PLUS the D2H argmax/logits download
  // that follows it, so dispatch + sync_wait == the sub-batch wall exactly.
  // Both are cumulative over sub-batch calls and written only by the owner
  // thread (relaxed atomics: HTTP threads read them at /v1/models).
  uint64_t dispatch_us_total() const { return dispatch_us_.load(std::memory_order_relaxed); }
  uint64_t sync_wait_us_total() const { return sync_wait_us_.load(std::memory_order_relaxed); }
  double avg_dispatch_ms() const;
  double avg_sync_wait_ms() const;
  // Iteration-13 A1-lite: the sync_wait phase split, cumulative over sub-batch
  // calls and written only by the owner thread (relaxed atomics; HTTP threads
  // read them at /v1/models).  sync_stream + d2h + sample_host == sync_wait by
  // construction, over the identical window and denominator.
  uint64_t sync_stream_us_total() const { return sync_stream_us_.load(std::memory_order_relaxed); }
  uint64_t d2h_us_total() const { return d2h_us_.load(std::memory_order_relaxed); }
  uint64_t sample_host_us_total() const { return sample_host_us_.load(std::memory_order_relaxed); }
  double avg_sync_stream_ms() const;
  double avg_d2h_ms() const;
  double avg_sample_host_ms() const;
  const char* prefill_attention_route() const;
  // Iteration-10 live route evidence (all probe-resolved, never literals).
  const char* rope_route() const;
  const char* swiglu_route() const;
  const char* attention_scale_route() const;
  const char* kv_write_cast_route() const;
  const char* attention_probs_route() const;
  const char* attention_out_route() const;
  const char* decode_attention_route() const;
  const char* fused_projection_route() const;
  const char* kv_attention_dtype() const;
  double last_sub_batch_seconds() const { return last_sub_batch_seconds_; }

 private:
  bool ForwardSubBatch(const PackedSequenceBatch& batch, const SubBatch& sb, size_t sub_index,
                       const BatchAssembler& assembler, ForwardResult* result, std::string* err);
  bool build_rope_table(std::string* err);
  bool build_rope_sin_cos_cache(std::string* err);
  bool probe_routes(std::string* err);
  // Iteration-10: in-process parity checks for the candidate routes whose child
  // verdict is ok.  A candidate that does not reproduce the incumbent here is
  // disabled, so the served path only ever runs a doubly verified route.
  bool probe_iteration10_routes(std::string* err);
  // Iteration-13 A4 gate: byte-identity of the merged K|V scatter/gather against
  // the incumbent separate pair over the real layer-interleaved pool.
  bool probe_merged_kv_routes(int64_t pool_rows_write, int64_t row_elems, std::string* err);

  Qwen3GgufModel& model_;
  PagedKvCache& kv_;
  BatchRuntimeConfig cfg_;
  const Qwen3Config* cfg_model_ = nullptr;
  bool ready_ = false;

  AclWorkspace ws_;
  AscendOps ops_{&ws_};

  DeviceBuffer emb_f16_;
  DeviceBuffer in_f16_;
  DeviceBuffer attn_in_f16_;
  DeviceBuffer swiglu_f16_;
  DeviceBuffer residual_[2];
  DeviceBuffer normed_;
  DeviceBuffer rstd_;
  DeviceBuffer q_;
  DeviceBuffer k_;
  DeviceBuffer v_;
  DeviceBuffer qkv_;        // [T, Q+2*KV] fp32 fused QKV matmul output (W2)
  DeviceBuffer qn_;
  DeviceBuffer kn_;
  DeviceBuffer qr_;
  DeviceBuffer kr_;
  DeviceBuffer q_scaled_;
  DeviceBuffer q_f16_;
  DeviceBuffer attn_;
  DeviceBuffer proj_;
  DeviceBuffer gate_;
  DeviceBuffer up_;
  DeviceBuffer gate_up_;    // [T, 2I] fp32 fused gate|up matmul output (W2)
  DeviceBuffer silu_scratch_;
  DeviceBuffer swiglu_;
  DeviceBuffer k_f16_;
  DeviceBuffer v_f16_;
  DeviceBuffer rope_table_;   // [max_seq_len, D, D] fp32, built once (incumbent
                              // RoPE route; freed at init when the fused
                              // sin/cos-cache route is selected)
  DeviceBuffer rope_r_;       // [T, D, D] fp32, one IndexSelect per sub-batch
  DeviceBuffer warm_pos_;     // iteration-10 W9: [max_tokens_per_step] int64
                              // zero positions for the shape warm-up only
  DeviceBuffer rope_cache_;   // iteration-10: [max_seq_len, D] fp32 cos|sin
                              // cache (2 MB instead of the 268 MB matrix)
  DeviceBuffer kv32_;         // iteration-10: [T, 2*KV] fp32 K|V staging, so ONE
                              // merged cast feeds both paged-KV index copies
  DeviceBuffer kv16_;         // [T, 2*KV] fp16 result of that merged cast
  // Iteration-13 A4: ONE fp16 gather landing zone holding K rows then V rows
  // (2 * rows*Nq*S*D elements, the SAME total bytes the two separate buffers
  // used, one fewer device allocation).  The merged index_select writes K at
  // offset 0 and V immediately after; the separate route writes K at offset 0
  // and V at gather_elems_exp_.  k_g16_ptr()/v_g16_ptr() give the separate-route
  // views, merged_v_ptr(n_elems) the merged-route V view.
  int64_t gather_elems_exp_ = 0;
  DeviceBuffer kv_g16_;
  uint16_t* k_g16_ptr() const { return kv_g16_.as<uint16_t>(); }
  uint16_t* v_g16_ptr() const {
    return kv_g16_.as_offset<uint16_t>(static_cast<size_t>(gather_elems_exp_));
  }
  uint16_t* merged_v_ptr(int64_t k_elems) const {
    return kv_g16_.as_offset<uint16_t>(static_cast<size_t>(k_elems));
  }
  DeviceBuffer k_g32_;        // fp32 mirror, used only on the fp32 attention route
  DeviceBuffer v_g32_;
  DeviceBuffer scores_;
  DeviceBuffer probs_;
  DeviceBuffer probs16_;
  DeviceBuffer attn_f16_;     // [max_rows, Nq*D] fp16 fused-attention output ==
                              // the o_proj fp16 input at decode (T == B)
  DeviceBuffer sample_hidden_;
  DeviceBuffer sample_normed_;
  DeviceBuffer sample_f16_;
  DeviceBuffer sample_rstd_;
  DeviceBuffer logits_;
  DeviceBuffer argmax_idx_;    // [B] int64 greedy ids
  DeviceBuffer argmax_val_;    // [B] fp32 row maxima (max_dim/amax routes; finiteness guard)

  float* h_logits_ = nullptr;  // pinned host staging for the logits download
  size_t h_logits_bytes_ = 0;
  std::vector<int64_t> h_argmax_;
  std::vector<float> h_argmax_val_;   // host staging for the row maxima
  std::vector<int64_t> seq_lens_i64_;  // [max_rows] actualSeqLengths staging

  std::vector<int32_t> slot_rows_host_;  // mirror of the device slot mapping
  std::vector<int32_t> prefill_offsets_;

  std::atomic<uint64_t> device_calls_{0};
  std::atomic<uint64_t> dispatch_us_{0};
  std::atomic<uint64_t> sync_wait_us_{0};
  // Iteration-13 A1-lite: sync_wait_us_ == sync_stream_us_ + d2h_us_ +
  // sample_host_us_ over the identical window (the three measurement points are
  // t_dispatch_end -> t_sync_end -> t_d2h_end -> t_end).
  std::atomic<uint64_t> sync_stream_us_{0};
  std::atomic<uint64_t> d2h_us_{0};
  std::atomic<uint64_t> sample_host_us_{0};
  uint64_t forwards_ = 0;
  uint64_t decode_forwards_ = 0;
  uint64_t prefill_forwards_ = 0;
  uint64_t sub_batch_calls_ = 0;
  uint64_t rows_executed_total_ = 0;
  uint64_t mixed_forwards_ = 0;
  bool warm_enabled_ = false;
  int64_t warm_shapes_run_ = 0;
  double warm_ms_ = 0.0;
  uint64_t warm_ws_grow_after_ = 0;
  int64_t warm_op_cache_entries_ = 0;
  double last_sub_batch_seconds_ = 0.0;
  int64_t vocab_ = 0;
};

}  // namespace metainfer
