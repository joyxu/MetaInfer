#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "metainfer/batch_assembler.hpp"
#include "metainfer/batch_types.hpp"
#include "metainfer/model_loader.hpp"
#include "metainfer/paged_kv.hpp"
#include "metainfer/qwen3_batch_runtime.hpp"
#include "metainfer/qwen3_config.hpp"
#include "metainfer/sampler.hpp"

namespace metainfer {

// B=1 façade over the ONE batched forward implementation.
//
// It exists so the numeric harness and the single-sequence generation gate run
// on exactly the code path the server uses: it owns a private one-sequence
// PagedKvCache (256 blocks == one full 4096-token context) and a private
// Qwen3BatchRuntime, builds a one-row StepPlan per step and calls Forward().
// There is no second forward implementation in the tree.
//
// Commit semantics: current_pos / the KV committed length advance only after
// Forward's single aclrtSynchronizeStream succeeded.

struct RuntimeConfig {
  int32_t max_seq_len = 4096;
  int32_t max_prefill_tokens = 256;
};

struct RuntimeState {
  int32_t current_pos = 0;
  int32_t n_prompt = 0;
  bool initialized = false;
  bool valid = false;
  bool has_logits = false;
};

class Qwen3Runtime {
 public:
  Qwen3Runtime(Qwen3GgufModel& model, const RuntimeConfig& rcfg);
  ~Qwen3Runtime() = default;
  Qwen3Runtime(const Qwen3Runtime&) = delete;
  Qwen3Runtime& operator=(const Qwen3Runtime&) = delete;

  bool initialize(std::string* err);  // allocates the private pool + buffers once
  void reset();

  bool prefill(const std::vector<int32_t>& token_ids, std::string* err);
  bool decode(int32_t token_id, std::string* err);

  // Downloads the [V] logits to host (already finite-checked inside Forward)
  // and stores them in *out.  Requires has_logits().
  bool copy_logits_to_host(std::vector<float>* out, std::string* err);

  // Greedy fast path: host argmax with the batch-equivalence tie epsilon.
  void set_greedy_mode(bool on) { greedy_mode_ = on; }
  bool greedy_mode() const { return greedy_mode_; }
  bool copy_argmax_to_host(int32_t* out, std::string* err);

  const RuntimeState& state() const { return state_; }
  int32_t current_pos() const { return state_.current_pos; }
  int32_t max_seq_len() const { return rcfg_.max_seq_len; }
  bool has_logits() const { return state_.has_logits; }
  bool valid() const { return state_.valid; }

  PagedKvCache& kv() { return *kv_; }
  const PagedKvCache& kv() const { return *kv_; }
  Qwen3BatchRuntime* batch_runtime() { return runtime_.get(); }
  SequenceId sequence_id() const { return kFacadeSequenceId; }

  static constexpr SequenceId kFacadeSequenceId = 1;

 private:
  bool run_step(const int32_t* host_ids, int32_t n_tokens, int32_t past, bool produce_logits,
                std::string* err);

  Qwen3GgufModel& model_;
  RuntimeConfig rcfg_;
  RuntimeState state_;
  const Qwen3Config* cfg_ = nullptr;
  bool greedy_mode_ = false;

  std::unique_ptr<PagedKvCache> kv_;
  std::unique_ptr<BatchAssembler> assembler_;
  std::unique_ptr<Qwen3BatchRuntime> runtime_;

  StepPlan plan_;
  PackedSequenceBatch batch_;
  ForwardResult result_;
  std::vector<float> h_logits_;
  uint64_t plan_id_ = 0;
};

}  // namespace metainfer
