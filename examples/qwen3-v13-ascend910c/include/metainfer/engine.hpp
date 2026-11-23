#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "metainfer/batch_assembler.hpp"
#include "metainfer/inference_service.hpp"
#include "metainfer/model_loader.hpp"
#include "metainfer/paged_kv.hpp"
#include "metainfer/qwen3_batch_runtime.hpp"
#include "metainfer/qwen3_config.hpp"
#include "metainfer/sampler.hpp"
#include "metainfer/scheduler.hpp"
#include "metainfer/tokenizer.hpp"

namespace metainfer {

struct GenerateRequest {
  // Either chat messages (chat completions) or a raw prompt (completions).
  std::vector<ChatMessage> messages;
  std::string raw_prompt;
  bool use_raw_prompt = false;

  int32_t max_new_tokens = 128;
  float temperature = 0.0f;
  int32_t top_k = 0;
  float top_p = 1.0f;
  uint64_t seed = 0;
  bool enable_thinking = false;
  bool ignore_eos = false;
  std::vector<int32_t> stop_token_ids;
  bool return_token_ids = false;
};

struct GenerateResult {
  std::string text;
  std::vector<int32_t> prompt_ids;
  std::vector<int32_t> generated_ids;
  int32_t prompt_tokens = 0;
  int32_t completion_tokens = 0;
  bool stopped_by_eos = false;
  std::string finish_reason = "length";  // "stop" | "length" | "cancelled" | "error"
  bool ok = true;
  std::string error;
  // Iteration-9 G11 fix: the async rejection class carried by the terminal
  // event (kUnavailable for queue backpressure -> HTTP 503 + Retry-After;
  // kInternal -> 500 as before).
  StatusCode status = StatusCode::kInternal;
};

struct EngineOptions {
  int32_t device_id = 0;
  int64_t max_active_sequences = 16;
  int64_t max_batched_tokens = 1536;
  int64_t prefill_chunk_tokens = 256;
  int64_t max_prefill_sequences_per_tick = 4;
  int64_t max_queue_size = 64;
  int64_t command_queue_capacity = 256;
  int64_t queue_timeout_ms = 30000;
  int64_t kv_block_size = 16;
  KvCapacityPolicy kv_policy = KvCapacityPolicy::kFullContextPerRequest;
  int64_t shared_token_budget = 0;
  bool prefill_attn_batched = false;
  bool warmup = true;
  // HTTP workers block for the whole request (synchronous drain of their own
  // channel), so the worker pool caps how many requests can ever REACH the
  // scheduler.  It must exceed max_active_sequences + max_queue_size (16+64)
  // for the scheduler's bounded waiting queue and its 503+Retry-After
  // backpressure to be exercisable over HTTP at all; 128 gives headroom for
  // the saturation bursts the admission suite drives.  Workers issue no ACL
  // work (tokenize + channel drain only), so extra idle threads are cheap.
  int32_t http_worker_threads = 128;
};

// Owns the model, tokenizer, paged KV pool, batched runtime, batch assembler,
// continuous scheduler, sampler and the inference service.  One instance per
// process.  There is NO engine-wide generation mutex: generate() tokenizes,
// submits to the scheduler-owner thread and drains its own channel.
class Qwen3Engine {
 public:
  Qwen3Engine();
  ~Qwen3Engine();
  Qwen3Engine(const Qwen3Engine&) = delete;
  Qwen3Engine& operator=(const Qwen3Engine&) = delete;

  bool initialize(const std::string& model_path, const EngineOptions& opts, std::string* err);
  bool initialize(const std::string& model_path, int32_t device_id, std::string* err);

  // ---- async path used by the HTTP handlers --------------------------------
  uint64_t next_request_id();
  Status submit(uint64_t request_id, const GenerateRequest& req,
                std::shared_ptr<RequestChannel>* channel, std::string* err);
  Status submit_spec(uint64_t request_id, RequestSpec spec,
                     std::shared_ptr<RequestChannel>* channel);
  Status cancel(uint64_t request_id);
  bool await_event(const std::shared_ptr<RequestChannel>& channel, EngineEvent* out,
                   int64_t timeout_ms);
  void finish(uint64_t request_id);
  bool build_spec(const GenerateRequest& req, RequestSpec* spec, std::string* err) const;

  // ---- blocking helpers (selftests; submit + drain, no engine-wide lock) ----
  using StreamCallback = std::function<bool(const std::string& delta)>;
  // Drains one request's channel until its terminal event.  No engine-wide lock
  // is held: this only waits on the request's own bounded channel.
  bool drain_channel(uint64_t request_id, const std::shared_ptr<RequestChannel>& channel,
                     GenerateResult* result, const StreamCallback* on_delta, std::string* err);
  bool generate(const GenerateRequest& req, GenerateResult* result, std::string* err);
  bool generate_stream(const GenerateRequest& req, GenerateResult* result,
                       const StreamCallback& on_delta, std::string* err);

  Status shutdown();

  bool ready() const { return ready_.load(); }
  const Qwen3Config& config() const { return model_->config(); }
  const ModelLoadReport& load_report() const { return model_->report(); }
  const Qwen3Tokenizer& tokenizer() const { return tokenizer_; }
  const PagedKvCache& kv() const { return *kv_; }
  const ContinuousScheduler& scheduler() const { return *scheduler_; }
  const SchedulerConfig& scheduler_config() const { return scheduler_cfg_; }
  const InferenceService& service() const { return *service_; }
  const EngineOptions& options() const { return opts_; }
  const Qwen3GgufModel& model() const { return *model_; }
  int64_t max_observed_batch_size() const { return service_->max_observed_batch_size(); }
  const char* service_kv_attn_dtype() const { return runtime_->kv_attention_dtype(); }
  // Iteration-10 W9 shape warm-up evidence (reported live by GET /v1/models).
  bool shape_warmup_enabled() const { return runtime_->shape_warmup_enabled(); }
  int64_t shape_warmup_shapes() const { return runtime_->shape_warmup_shapes(); }
  double shape_warmup_ms() const { return runtime_->shape_warmup_ms(); }
  uint64_t shape_warmup_ws_grow_after() const { return runtime_->shape_warmup_ws_grow_after(); }
  int64_t shape_warmup_op_cache_entries() const {
    return runtime_->shape_warmup_op_cache_entries();
  }
  const char* rope_route() const { return runtime_->rope_route(); }
  const char* swiglu_route() const { return runtime_->swiglu_route(); }
  const char* service_prefill_attention_route() const { return runtime_->prefill_attention_route(); }
  // Iteration-13 A4 evidence: whether the paged pool's per-layer K and V planes
  // are adjacent (one interleaved allocation), which is the precondition for the
  // merged scatter/gather route.
  bool kv_planes_adjacent() const { return kv_ ? kv_->planes_adjacent() : false; }
  // Iteration-13 A5: the byte cap the assembler applies before taking the
  // host-expanded prefill mask route.
  size_t prefill_mask_expand_cap() const {
    return assembler_ ? assembler_->prefill_mask_expand_cap() : 0;
  }
  const char* service_decode_attention_route() const { return runtime_->decode_attention_route(); }
  double model_load_seconds() const { return model_load_seconds_; }

 private:
  std::atomic<bool> ready_{false};
  std::mutex shutdown_mutex_;
  EngineOptions opts_;
  SchedulerConfig scheduler_cfg_;
  std::unique_ptr<Qwen3GgufModel> model_;
  Qwen3Tokenizer tokenizer_;
  std::unique_ptr<PagedKvCache> kv_;
  std::unique_ptr<BatchAssembler> assembler_;
  std::unique_ptr<Qwen3BatchRuntime> runtime_;
  std::unique_ptr<Sampler> sampler_;
  std::unique_ptr<ContinuousScheduler> scheduler_;
  std::unique_ptr<InferenceService> service_;
  std::atomic<uint64_t> request_counter_{0};
  double model_load_seconds_ = 0.0;
};

}  // namespace metainfer
