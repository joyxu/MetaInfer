#include "metainfer/engine.hpp"

#include "metainfer/op_probes.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>

#include "metainfer/ascend_device.hpp"
#include "metainfer/status.hpp"

namespace metainfer {

namespace {

// Length of the longest valid UTF-8 prefix.  The byte-level BPE decoder can end
// a token sequence in the middle of a multibyte codepoint; SSE frames must
// contain complete UTF-8 strings, so the incomplete tail is held back until the
// next token completes it.
size_t utf8_valid_prefix(const std::string& s) {
  size_t i = 0;
  while (i < s.size()) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    size_t len = 0;
    if (c < 0x80) {
      len = 1;
    } else if ((c & 0xE0) == 0xC0) {
      len = 2;
    } else if ((c & 0xF0) == 0xE0) {
      len = 3;
    } else if ((c & 0xF8) == 0xF0) {
      len = 4;
    } else {
      return i;
    }
    if (i + len > s.size()) return i;
    for (size_t k = 1; k < len; ++k) {
      if ((static_cast<unsigned char>(s[i + k]) & 0xC0) != 0x80) return i;
    }
    i += len;
  }
  return i;
}

constexpr int64_t kDrainTimeoutMs = 300000;  // 5 min per event: bounded, never infinite

}  // namespace

Qwen3Engine::Qwen3Engine() = default;

Qwen3Engine::~Qwen3Engine() {
  Status st = shutdown();
  if (!st.ok()) log_warn("engine shutdown reported: " + st.to_string());
}

bool Qwen3Engine::initialize(const std::string& model_path, int32_t device_id, std::string* err) {
  EngineOptions opts;
  opts.device_id = device_id;
  return initialize(model_path, opts, err);
}

bool Qwen3Engine::initialize(const std::string& model_path, const EngineOptions& opts,
                             std::string* err) {
  if (ready_.load()) return set_error(err, "engine already initialised");
  opts_ = opts;

  // Iteration-10 W0.3: candidate-op probes run in FORKED CHILDREN before this
  // process touches ACL at all (forking after aclInit would duplicate device
  // state).  The served path may not launch an op whose child verdict is not
  // ok=true; every verdict is published live by GET /v1/models.
  {
    const char* off = std::getenv("METAINFER_CHILD_PROBES");
    if (off == nullptr || std::string(off) != "off") {
      const std::vector<std::string> names = {
          "swi_glu",      "rope_with_sin_cos_cache", "bmm_f16_out",
          "softmax_f16_out", "mm_fp16_out",          "add_rms_norm_cast",
          "qkv_rms_norm_rope_cache",                 "add_broadcast",
          // Iteration-11 C4: the prepared-executor cache may only be enabled in
          // the serving process when this child verified reuse is bit-exact.
          // It is kept registered and DISABLED (op_cache_route=eager): iteration
          // 11 measured the cache as numerically wrong, so the verdict is
          // published as live evidence, never acted on.
          "executor_reuse",
          // Iteration-13 A2: fp16-output fused Vector ops whose result feeds the
          // next Cube op.  rms_norm_f16_out was implemented in iteration 10 but
          // never registered, so it never produced a verdict; it is registered
          // here for completeness (platform/ascend_910c_hardware.md 4.2 records
          // aclnnRmsNorm fp32->fp16 out failing EZ1009/161002, and no launch
          // saving is budgeted from it).
          "rms_norm_f16_out", "add_rms_norm_f16_y2", "swi_glu_f16_out"};
      run_child_op_probes(names, 25000);
    } else {
      log_warn("child op probes disabled by METAINFER_CHILD_PROBES=off: every candidate op "
               "route falls back to the incumbent");
    }
  }

  if (!AscendDevice::instance().initialize(opts_.device_id, err)) return false;

  model_ = std::make_unique<Qwen3GgufModel>();
  const auto t0 = std::chrono::steady_clock::now();
  if (!model_->load(model_path, err)) return false;
  if (!model_->verify_known_tensors(err)) return false;  // fingerprint gate before ANY forward
  const auto t1 = std::chrono::steady_clock::now();
  model_load_seconds_ = std::chrono::duration<double>(t1 - t0).count();
  std::printf("LOAD_REPORT %s\n", model_->load_report_json().c_str());
  std::fflush(stdout);
  log_info("model load took " + std::to_string(model_load_seconds_) + " s");

  if (!tokenizer_.load(model_->tokenizer_data(), err)) {
    return set_error(err, std::string("tokenizer load failed: ") + *err);
  }
  log_info("tokenizer loaded: vocab=" + std::to_string(tokenizer_.vocab_size()) +
           " eos=" + std::to_string(tokenizer_.eos_token_id()));

  const Qwen3Config& m = model_->config();
  const int64_t max_context = m.max_seq_len;

  // ---- paged KV pool: the single source of truth for every capacity number --
  PagedKvConfig kcfg =
      PagedKvConfig::FromContract(m, max_context, opts_.kv_block_size, opts_.max_active_sequences,
                                  opts_.kv_policy, opts_.shared_token_budget);
  kv_ = std::make_unique<PagedKvCache>();
  Status st = kv_->Create(kcfg);
  if (!st.ok()) return set_error(err, "paged KV pool creation failed: " + st.to_string());
  log_info("paged KV pool: " + std::to_string(kcfg.num_layers) + " layers x " +
           std::to_string(kcfg.num_blocks) + " blocks x " + std::to_string(kcfg.block_size_tokens) +
           " tokens x " + std::to_string(kcfg.num_kv_heads) + " kv heads x " +
           std::to_string(kcfg.head_dim) + " dim " + kv_dtype_name(kcfg.dtype) + ", " +
           std::to_string(kcfg.pool_bytes()) + " bytes (" +
           kv_capacity_policy_name(kcfg.policy) + ", guaranteed full-context requests " +
           std::to_string(kcfg.guaranteed_full_context_requests()) + ")");

  // ---- batched runtime + assembler -----------------------------------------
  BatchRuntimeConfig bcfg;
  bcfg.max_seq_len = static_cast<int32_t>(max_context);
  bcfg.max_rows = static_cast<int32_t>(opts_.max_active_sequences);
  bcfg.max_tokens_per_step = static_cast<int32_t>(opts_.max_batched_tokens);
  bcfg.block_table_stride = static_cast<int32_t>(kcfg.blocks_per_full_context_request());
  bcfg.max_prefill_rows = static_cast<int32_t>(opts_.max_prefill_sequences_per_tick);
  bcfg.max_prefill_chunk = static_cast<int32_t>(opts_.prefill_chunk_tokens);
  bcfg.prefill_attn_batched = opts_.prefill_attn_batched;
  runtime_ = std::make_unique<Qwen3BatchRuntime>(*model_, *kv_, bcfg);
  if (!runtime_->initialize(err)) return false;

  BatchLimits limits;
  limits.max_rows = opts_.max_active_sequences;
  limits.max_tokens = opts_.max_batched_tokens;
  limits.block_table_stride = bcfg.block_table_stride;
  limits.max_kv_len = max_context;
  limits.max_prefill_rows = opts_.max_prefill_sequences_per_tick;
  limits.max_prefill_chunk = opts_.prefill_chunk_tokens;
  limits.vocab_size = m.vocab_size;
  assembler_ = std::make_unique<BatchAssembler>();
  st = assembler_->Initialize(kcfg, limits);
  if (!st.ok()) return set_error(err, "batch assembler init failed: " + st.to_string());

  // ---- sampler + scheduler + service ---------------------------------------
  sampler_ = std::make_unique<Sampler>(m.vocab_size);

  scheduler_cfg_.max_model_len = max_context;
  scheduler_cfg_.max_active_sequences = opts_.max_active_sequences;
  scheduler_cfg_.max_batched_tokens = opts_.max_batched_tokens;
  scheduler_cfg_.max_queue_size = opts_.max_queue_size;
  scheduler_cfg_.prefill_chunk_tokens = opts_.prefill_chunk_tokens;
  scheduler_cfg_.max_prefill_sequences_per_tick = opts_.max_prefill_sequences_per_tick;
  scheduler_cfg_.max_commands_per_tick = 128;
  scheduler_cfg_.command_queue_capacity = opts_.command_queue_capacity;
  scheduler_cfg_.queue_timeout_ms = opts_.queue_timeout_ms;
  scheduler_cfg_.vocab_size = m.vocab_size;
  scheduler_cfg_.eos_token_id = tokenizer_.eos_token_id();
  st = scheduler_cfg_.Validate();
  if (!st.ok()) return set_error(err, "scheduler config invalid: " + st.to_string());
  scheduler_ = std::make_unique<ContinuousScheduler>(scheduler_cfg_, sampler_.get());

  // Iteration-10 W9: pay every first-use tiling cost on the op layer BEFORE
  // InferenceService::Start() opens the reported counter window, so no warm-up
  // launch can contaminate avg_*_per_tick.  It never goes through Forward(), so
  // max_observed_batch_size, KV state, block accounting and the scheduler are
  // untouched -- no synthetic batch may inflate the batching evidence.
  {
    std::string warm_err;
    if (!runtime_->warm_shapes(&warm_err)) {
      log_warn(std::string("shape warm-up failed (serving continues; the first ticks pay the "
                           "tiling cost): ") + warm_err);
    }
    const int64_t free_after = kv_ != nullptr ? kv_->free_blocks() : -1;
    log_info("post-warm-up invariants: kv_free_blocks=" + std::to_string(free_after) +
             " kv_active_sequences=" + std::to_string(kv_ != nullptr ? kv_->active_sequences() : -1) +
             " device_allocation_count=" + std::to_string(device_allocation_count()));
  }

  service_ = std::make_unique<InferenceService>();
  if (!service_->Start(kv_.get(), scheduler_.get(), runtime_.get(), assembler_.get(), err)) {
    return false;
  }

  // Observe from the start so the startup warmup's real packed batch is
  // included in max_observed_batch_size (strictly monotonic, never reset).
  service_->BeginObservingBatches();

  // ---- startup self-warmup: drives every aclnn tiling compile and the aclnn
  // workspace to its high-water mark before the first real request arrives.
  if (opts_.warmup) {
    const auto w0 = std::chrono::steady_clock::now();
    std::vector<uint64_t> ids;
    std::vector<std::shared_ptr<RequestChannel>> channels;
    for (int i = 0; i < 2; ++i) {
      RequestSpec spec;
      spec.prompt_token_ids = {9707, 11, 358, 1079, 1128, 3238, 374, 4322, 264, 10950,
                               1788, 624, 4933, 13, 576, 6975, 1128, 3238};
      spec.max_new_tokens = 2;
      spec.sampling.temperature = 0.0f;
      spec.sampling.seed = 1234 + static_cast<uint64_t>(i);
      const uint64_t rid = next_request_id();
      std::shared_ptr<RequestChannel> ch;
      Status s = service_->Submit(rid, spec, &ch);
      if (!s.ok()) {
        log_warn("warmup submit failed: " + s.to_string());
        continue;
      }
      ids.push_back(rid);
      channels.push_back(ch);
    }
    for (size_t i = 0; i < channels.size(); ++i) {
      for (;;) {
        EngineEvent ev;
        if (!service_->AwaitEvent(channels[i], &ev, 60000)) break;
        if (std::holds_alternative<TerminalEvent>(ev)) break;
      }
      service_->Finish(ids[i]);
    }
    const auto w1 = std::chrono::steady_clock::now();
    log_info("startup self-warmup took " +
             std::to_string(std::chrono::duration<double>(w1 - w0).count()) + " s");
  }
  ready_.store(true);
  log_info("engine ready: " + m.describe() + " | paged_kv blocks=" +
           std::to_string(kv_->total_blocks()) + " max_concurrency=" +
           std::to_string(opts_.max_active_sequences) + " max_batched_tokens=" +
           std::to_string(opts_.max_batched_tokens) +
           // Iteration-9 W5.1 (I-7): the REAL served paged fp16 KV figures,
           // printed next to the fp32 dense reference in describe() so the two
           // are never confused (the frozen contract + /v1/models report these).
           " paged_fp16_kv_bytes_per_token=" + std::to_string(kv_->bytes_per_token()) +
           " paged_pool_bytes=" + std::to_string(kv_->pool_bytes()));
  return true;
}

Status Qwen3Engine::shutdown() {
  std::lock_guard<std::mutex> lock(shutdown_mutex_);
  if (!ready_.exchange(false)) return Status::Ok();
  Status st = service_ ? service_->Shutdown() : Status::Ok();
  // Iteration-11 C4: destroy every prepared executor and free every workspace
  // slab AFTER the scheduler-owner thread has joined (it is the only thread that
  // touches the cache) and BEFORE the ACL device teardown, so no executor
  // outlives the context that created it (openai_http_server.md 11 destruction
  // order).
  const size_t entries = op_cache().entries();
  op_cache().clear();
  if (entries > 0) {
    log_info("aclnn prepared-executor cache cleared: " + std::to_string(entries) +
             " executors destroyed, workspace arena released");
  }
  return st;
}

uint64_t Qwen3Engine::next_request_id() { return request_counter_.fetch_add(1) + 1; }

bool Qwen3Engine::build_spec(const GenerateRequest& req, RequestSpec* spec,
                             std::string* err) const {
  std::string prompt;
  if (req.use_raw_prompt) {
    prompt = req.raw_prompt;
  } else {
    if (!tokenizer_.format_chat_prompt(req.messages, /*add_generation_prompt=*/true,
                                       req.enable_thinking, &prompt, err)) {
      return false;
    }
  }
  EncodeOptions enc;
  enc.parse_special = true;
  enc.add_bos = false;
  enc.add_eos = false;
  std::vector<int32_t> prompt_ids;
  try {
    prompt_ids = tokenizer_.encode(prompt, enc);
  } catch (const std::exception& e) {
    return set_error(err, std::string("prompt encoding failed: ") + e.what());
  }
  if (prompt_ids.empty()) return set_error(err, "prompt encoded to zero tokens");

  spec->prompt_token_ids = std::move(prompt_ids);
  spec->max_new_tokens = req.max_new_tokens;
  spec->sampling.temperature = req.temperature;
  spec->sampling.top_k = req.top_k;
  spec->sampling.top_p = req.top_p;
  spec->sampling.seed = req.seed;
  spec->ignore_eos = req.ignore_eos;
  spec->stop_token_ids = req.stop_token_ids;
  const int32_t eos = tokenizer_.eos_token_id();
  if (!req.ignore_eos && eos >= 0 &&
      std::find(spec->stop_token_ids.begin(), spec->stop_token_ids.end(), eos) ==
          spec->stop_token_ids.end()) {
    spec->stop_token_ids.push_back(eos);
  }
  return true;
}

Status Qwen3Engine::submit(uint64_t request_id, const GenerateRequest& req,
                           std::shared_ptr<RequestChannel>* channel, std::string* err) {
  if (!ready_.load()) return Status::Make(StatusCode::kUnavailable, "engine is not initialised");
  RequestSpec spec;
  if (!build_spec(req, &spec, err)) {
    return Status::Make(StatusCode::kInvalidArgument, *err);
  }
  return service_->Submit(request_id, std::move(spec), channel);
}

Status Qwen3Engine::submit_spec(uint64_t request_id, RequestSpec spec,
                                std::shared_ptr<RequestChannel>* channel) {
  if (!ready_.load()) return Status::Make(StatusCode::kUnavailable, "engine is not initialised");
  return service_->Submit(request_id, std::move(spec), channel);
}

Status Qwen3Engine::cancel(uint64_t request_id) { return service_->Cancel(request_id); }

bool Qwen3Engine::await_event(const std::shared_ptr<RequestChannel>& channel, EngineEvent* out,
                              int64_t timeout_ms) {
  return service_->AwaitEvent(channel, out, timeout_ms);
}

void Qwen3Engine::finish(uint64_t request_id) { service_->Finish(request_id); }

bool Qwen3Engine::drain_channel(uint64_t request_id,
                               const std::shared_ptr<RequestChannel>& channel,
                        GenerateResult* result, const StreamCallback* on_delta, std::string* err) {
  result->generated_ids.clear();
  result->completion_tokens = 0;
  result->stopped_by_eos = false;
  result->finish_reason = "length";
  result->ok = true;
  result->error.clear();
  std::string emitted_text;
  bool done = false;
  while (!done) {
    EngineEvent ev;
    if (!service_->AwaitEvent(channel, &ev, kDrainTimeoutMs)) {
      (void)service_->Cancel(request_id);
      result->ok = false;
      result->error = "timed out waiting for the scheduler";
      return set_error(err, result->error);
    }
    if (const TokenEvent* tok = std::get_if<TokenEvent>(&ev); tok != nullptr) {
      result->generated_ids.push_back(tok->token_id);
      if (on_delta != nullptr) {
        std::string full;
        try {
          full = tokenizer_.decode(result->generated_ids, /*skip_special=*/true);
        } catch (const std::exception& e) {
          (void)service_->Cancel(request_id);
          return set_error(err, std::string("stream detokenisation failed: ") + e.what());
        }
        const size_t valid = utf8_valid_prefix(full);
        if (valid > emitted_text.size() &&
            full.compare(0, emitted_text.size(), emitted_text) == 0) {
          std::string delta = full.substr(emitted_text.size(), valid - emitted_text.size());
          emitted_text.assign(full, 0, valid);
          if (!delta.empty() && !(*on_delta)(delta)) {
            (void)service_->Cancel(request_id);
            result->ok = false;
            result->error = "stream client disconnected";
            return set_error(err, result->error);
          }
        }
      }
      continue;
    }
    const TerminalEvent& term = std::get<TerminalEvent>(ev);
    result->ok = term.ok;
    result->error = term.error;
    result->status = term.status;
    result->finish_reason = finish_reason_wire(term.reason);
    result->stopped_by_eos = (term.reason == FinishReason::kEos);
    result->prompt_tokens = static_cast<int32_t>(term.prompt_tokens);
    result->completion_tokens = static_cast<int32_t>(term.completion_tokens);
    done = true;
  }
  service_->Finish(request_id);
  try {
    result->text = tokenizer_.decode(result->generated_ids, /*skip_special=*/true);
  } catch (const std::exception& e) {
    return set_error(err, std::string("detokenisation failed: ") + e.what());
  }
  result->completion_tokens = static_cast<int32_t>(result->generated_ids.size());
  if (!result->ok) return set_error(err, result->error);
  return true;
}

bool Qwen3Engine::generate(const GenerateRequest& req, GenerateResult* result, std::string* err) {
  if (!ready_.load()) return set_error(err, "engine is not initialised");
  RequestSpec spec;
  if (!build_spec(req, &spec, err)) return false;
  result->prompt_ids = spec.prompt_token_ids;
  result->prompt_tokens = static_cast<int32_t>(spec.prompt_token_ids.size());
  const uint64_t rid = next_request_id();
  std::shared_ptr<RequestChannel> channel;
  Status st = service_->Submit(rid, std::move(spec), &channel);
  if (!st.ok()) return set_error(err, st.to_string());
  return drain_channel(rid, channel, result, nullptr, err);
}

bool Qwen3Engine::generate_stream(const GenerateRequest& req, GenerateResult* result,
                                  const StreamCallback& on_delta, std::string* err) {
  if (!ready_.load()) return set_error(err, "engine is not initialised");
  RequestSpec spec;
  if (!build_spec(req, &spec, err)) return false;
  result->prompt_ids = spec.prompt_token_ids;
  result->prompt_tokens = static_cast<int32_t>(spec.prompt_token_ids.size());
  const uint64_t rid = next_request_id();
  std::shared_ptr<RequestChannel> channel;
  Status st = service_->Submit(rid, std::move(spec), &channel);
  if (!st.ok()) return set_error(err, st.to_string());
  return drain_channel(rid, channel, result, &on_delta, err);
}

}  // namespace metainfer
