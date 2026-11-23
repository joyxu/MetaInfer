#include "metainfer/openai_api.hpp"

#include "metainfer/op_probes.hpp"

#include <unistd.h>

#include <cassert>
#include <atomic>
#include <cmath>
#include <ctime>
#include <fstream>

#include "metainfer/ascend_device.hpp"
#include "metainfer/engine.hpp"
#include "metainfer/ascend_ops.hpp"
#include "metainfer/json.hpp"
#include "metainfer/status.hpp"

namespace metainfer {

namespace {

std::string path_only(const std::string& target) {
  const size_t q = target.find('?');
  return (q == std::string::npos) ? target : target.substr(0, q);
}

JsonValue error_body(const std::string& message, const std::string& type,
                     const std::string& code) {
  JsonValue root = JsonValue::make_object();
  JsonValue e = JsonValue::make_object();
  e.set("message", JsonValue(message));
  e.set("type", JsonValue(type));
  e.set("code", JsonValue(code));
  root.set("error", e);
  return root;
}

std::string sse_data(const std::string& payload) { return "data: " + payload + "\n\n"; }

JsonValue make_usage(int32_t prompt_tokens, int32_t completion_tokens) {
  JsonValue usage = JsonValue::make_object();
  usage.set("prompt_tokens", JsonValue(prompt_tokens));
  usage.set("completion_tokens", JsonValue(completion_tokens));
  usage.set("total_tokens", JsonValue(prompt_tokens + completion_tokens));
  return usage;
}

JsonValue make_chat_chunk(const std::string& id, int64_t created, const JsonValue& delta,
                          const JsonValue& finish_reason) {
  JsonValue choice = JsonValue::make_object();
  choice.set("index", JsonValue(static_cast<int32_t>(0)));
  choice.set("delta", delta);
  choice.set("finish_reason", finish_reason);
  JsonValue choices = JsonValue::make_array();
  choices.mutable_array().push_back(choice);

  JsonValue out = JsonValue::make_object();
  out.set("id", JsonValue(id));
  out.set("object", JsonValue(std::string("chat.completion.chunk")));
  out.set("created", JsonValue(created));
  out.set("model", JsonValue(std::string(kModelId)));
  out.set("choices", choices);
  return out;
}

JsonValue make_text_chunk(const std::string& id, int64_t created, const std::string& text,
                          const JsonValue& finish_reason) {
  JsonValue choice = JsonValue::make_object();
  choice.set("index", JsonValue(static_cast<int32_t>(0)));
  choice.set("text", JsonValue(text));
  choice.set("logprobs", JsonValue());
  choice.set("finish_reason", finish_reason);
  JsonValue choices = JsonValue::make_array();
  choices.mutable_array().push_back(choice);

  JsonValue out = JsonValue::make_object();
  out.set("id", JsonValue(id));
  out.set("object", JsonValue(std::string("text_completion")));
  out.set("created", JsonValue(created));
  out.set("model", JsonValue(std::string(kModelId)));
  out.set("choices", choices);
  return out;
}

// Shared request-field parsing for both completion endpoints.
struct CommonParams {
  int32_t max_tokens = 128;
  float temperature = 0.0f;
  int32_t top_k = 0;
  float top_p = 1.0f;
  uint64_t seed = 0;
  bool stream = false;
  bool include_usage = false;
  bool ignore_eos = false;
  bool return_token_ids = false;
  std::vector<int32_t> stop_token_ids;
};

bool parse_common(const JsonValue& root, CommonParams* p, std::string* err) {
  if (const JsonValue* stream = root.find("stream"); stream != nullptr) {
    if (!stream->is_bool()) {
      *err = "stream must be a boolean";
      return false;
    }
    p->stream = stream->as_bool();
  }
  if (const JsonValue* so = root.find("stream_options"); so != nullptr && so->is_object()) {
    if (const JsonValue* iu = so->find("include_usage"); iu != nullptr && iu->is_bool()) {
      p->include_usage = iu->as_bool();
    }
  }
  if (const JsonValue* mt = root.find("max_tokens"); mt != nullptr) {
    if (!mt->is_number()) {
      *err = "max_tokens must be a number";
      return false;
    }
    p->max_tokens = static_cast<int32_t>(mt->as_int());
    if (p->max_tokens <= 0) {
      *err = "max_tokens must be >= 1";
      return false;
    }
  }
  if (const JsonValue* mc = root.find("max_completion_tokens"); mc != nullptr && mc->is_number()) {
    p->max_tokens = static_cast<int32_t>(mc->as_int());
    if (p->max_tokens <= 0) {
      *err = "max_completion_tokens must be >= 1";
      return false;
    }
  }
  if (const JsonValue* t = root.find("temperature"); t != nullptr) {
    if (!t->is_number()) {
      *err = "temperature must be a number";
      return false;
    }
    p->temperature = static_cast<float>(t->as_number());
    if (!(p->temperature >= 0.0f)) {
      *err = "temperature must be >= 0";
      return false;
    }
  }
  if (const JsonValue* tk = root.find("top_k"); tk != nullptr && tk->is_number()) {
    p->top_k = static_cast<int32_t>(tk->as_int());
  }
  if (const JsonValue* tp = root.find("top_p"); tp != nullptr && tp->is_number()) {
    p->top_p = static_cast<float>(tp->as_number());
  }
  if (const JsonValue* s = root.find("seed"); s != nullptr && s->is_number()) {
    p->seed = static_cast<uint64_t>(s->as_int());
  }
  if (const JsonValue* ie = root.find("ignore_eos"); ie != nullptr && ie->is_bool()) {
    p->ignore_eos = ie->as_bool();
  }
  if (const JsonValue* rt = root.find("return_token_ids"); rt != nullptr && rt->is_bool()) {
    p->return_token_ids = rt->as_bool();
  }
  if (const JsonValue* st = root.find("stop_token_ids"); st != nullptr && st->is_array()) {
    for (const JsonValue& v : st->as_array()) {
      if (v.is_number()) p->stop_token_ids.push_back(static_cast<int32_t>(v.as_int()));
    }
  }
  return true;
}

int status_for(const Status& st) {
  switch (st.code) {
    case StatusCode::kInvalidArgument:
    case StatusCode::kOutOfRange: return 400;
    case StatusCode::kUnavailable:
    case StatusCode::kResourceExhausted: return 503;
    case StatusCode::kCancelled: return 499;
    default: return 500;
  }
}

const char* code_for(const Status& st) {
  switch (st.code) {
    case StatusCode::kInvalidArgument:
    case StatusCode::kOutOfRange: return "request_rejected";
    case StatusCode::kUnavailable:
    case StatusCode::kResourceExhausted: return "queue_full";
    default: return "generation_failed";
  }
}

}  // namespace

void OpenAiApi::error_response(HttpResponse* resp, int status, const std::string& message,
                               const std::string& type, const std::string& code) {
  resp->status = status;
  resp->content_type = "application/json; charset=utf-8";
  resp->body = error_body(message, type, code).dump();
  if (status == 503) resp->extra_headers.emplace_back("Retry-After", "1");
}

void OpenAiApi::handle(const HttpRequest& req, HttpResponse* resp) {
  const std::string path = path_only(req.target);

  if (path == "/v1/models") {
    if (req.method != "GET") {
      error_response(resp, 405, "method not allowed; use GET /v1/models", "invalid_request_error",
                     "method_not_allowed");
      return;
    }
    handle_models(resp);
    return;
  }
  if (path == "/health") {
    if (req.method != "GET") {
      error_response(resp, 405, "method not allowed", "invalid_request_error", "method_not_allowed");
      return;
    }
    resp->status = 200;
    resp->body = R"({"status":"ok"})";
    return;
  }
  if (path == "/v1/chat/completions") {
    if (req.method != "POST") {
      error_response(resp, 405, "method not allowed; use POST /v1/chat/completions",
                     "invalid_request_error", "method_not_allowed");
      return;
    }
    handle_chat(req.body, resp);
    return;
  }
  if (path == "/v1/completions") {
    if (req.method != "POST") {
      error_response(resp, 405, "method not allowed; use POST /v1/completions",
                     "invalid_request_error", "method_not_allowed");
      return;
    }
    handle_completions(req.body, resp);
    return;
  }
  error_response(resp, 404, "unknown route: " + path, "invalid_request_error", "not_found");
}

// Every value below is read from a live runtime object: the paged KV pool, the
// scheduler config, the scheduler stats, the inference service and the model
// load report.  Nothing here is a literal capacity constant, and the
// tensor-parallel / speculative fields are absent because those capabilities
// are disabled.
void OpenAiApi::handle_models(HttpResponse* resp) {
  const Qwen3Config& cfg = engine_->config();
  const ModelLoadReport& report = engine_->load_report();
  const PagedKvCache& kv = engine_->kv();
  const PagedKvConfig& kcfg = kv.config();
  const SchedulerConfig& scfg = engine_->scheduler_config();
  const SchedulerStats stats = engine_->service().stats();
  const PagedKvConfig& live = kcfg;

  JsonValue mi = JsonValue::make_object();

  JsonValue caps = JsonValue::make_array();
  // Capabilities are claimed only when the code paths that implement them are
  // actually live: the pool exists and the scheduler-owner thread is running.
  if (kv.created() && engine_->service().accepting()) {
    caps.mutable_array().push_back(JsonValue(std::string("paged_kv_cache")));
    caps.mutable_array().push_back(JsonValue(std::string("continuous_batching")));
  }
  mi.set("capabilities", caps);

  mi.set("max_context_length", JsonValue(cfg.max_seq_len));
  mi.set("max_concurrency", JsonValue(static_cast<int32_t>(scfg.max_active_sequences)));
  mi.set("max_active_requests", JsonValue(static_cast<int32_t>(scfg.max_active_sequences)));
  mi.set("kv_block_size", JsonValue(static_cast<int32_t>(kv.block_size())));
  mi.set("kv_capacity_policy", JsonValue(std::string(kv_capacity_policy_name(live.policy))));
  mi.set("kv_dtype", JsonValue(std::string(kv_dtype_name(live.dtype))));
  mi.set("kv_total_blocks", JsonValue(static_cast<int64_t>(kv.total_blocks())));
  mi.set("max_total_cached_tokens", JsonValue(kv.max_total_cached_tokens()));
  mi.set("guaranteed_full_context_requests", JsonValue(kv.guaranteed_full_context_requests()));
  mi.set("kv_bytes_per_token_per_rank", JsonValue(kv.bytes_per_token()));
  mi.set("kv_pool_bytes_per_rank", JsonValue(kv.pool_bytes()));
  mi.set("kv_blocks_per_full_context_request",
         JsonValue(live.blocks_per_full_context_request()));

  mi.set("kv_free_blocks", JsonValue(static_cast<int64_t>(kv.free_blocks())));
  mi.set("kv_reserved_blocks", JsonValue(static_cast<int64_t>(kv.reserved_blocks())));
  mi.set("kv_high_water_blocks", JsonValue(static_cast<int64_t>(kv.high_water_blocks())));
  mi.set("kv_active_sequences", JsonValue(static_cast<int64_t>(kv.active_sequences())));
  mi.set("kv_allocation_count", JsonValue(static_cast<int64_t>(kv.allocation_count())));
  mi.set("kv_release_count", JsonValue(static_cast<int64_t>(kv.release_count())));

  mi.set("max_observed_batch_size", JsonValue(engine_->max_observed_batch_size()));
  mi.set("max_observed_batch_size_observed",
         JsonValue(engine_->max_observed_batch_size() > 0));
  mi.set("max_observed_batch_size_source",
         JsonValue(std::string("runner_step_rows_executed")));
  mi.set("batch_observation_window", JsonValue(std::string("process_lifetime")));
  mi.set("batch_size_reset_count", JsonValue(static_cast<int64_t>(0)));
  mi.set("max_batched_tokens", JsonValue(static_cast<int32_t>(scfg.max_batched_tokens)));
  mi.set("prefill_chunk_tokens", JsonValue(static_cast<int32_t>(scfg.prefill_chunk_tokens)));
  mi.set("max_prefill_sequences_per_tick",
         JsonValue(static_cast<int32_t>(scfg.max_prefill_sequences_per_tick)));
  mi.set("max_queue_size", JsonValue(static_cast<int32_t>(scfg.max_queue_size)));
  mi.set("command_queue_capacity", JsonValue(static_cast<int32_t>(scfg.command_queue_capacity)));
  mi.set("queue_timeout_ms", JsonValue(static_cast<int64_t>(scfg.queue_timeout_ms)));

  mi.set("queued_requests", JsonValue(stats.queued));
  mi.set("active_prefill", JsonValue(stats.active_prefill));
  mi.set("active_decode", JsonValue(stats.active_decode));
  mi.set("in_flight_requests", JsonValue(stats.in_flight));
  mi.set("completed_requests", JsonValue(stats.finished));
  mi.set("admitted_requests", JsonValue(stats.admitted));
  mi.set("submitted_requests", JsonValue(stats.submitted));
  mi.set("cancelled_requests", JsonValue(stats.cancelled));
  mi.set("failed_requests", JsonValue(stats.failed));
  mi.set("rejected_impossible", JsonValue(stats.rejected_impossible));
  mi.set("rejected_waiting_queue_full", JsonValue(stats.rejected_waiting_queue_full));
  mi.set("rejected_command_queue_full", JsonValue(stats.rejected_command_queue_full));
  mi.set("waiting_for_sequence_slot", JsonValue(stats.waiting_for_sequence_slot));
  mi.set("waiting_for_kv_blocks", JsonValue(stats.waiting_for_kv_blocks));
  mi.set("waiting_for_token_budget", JsonValue(stats.waiting_for_token_budget));
  mi.set("model_batch_calls", JsonValue(stats.model_batch_calls));
  mi.set("decode_batch_calls", JsonValue(stats.decode_batch_calls));
  mi.set("prefill_batch_calls", JsonValue(stats.prefill_batch_calls));
  mi.set("mixed_ticks", JsonValue(stats.mixed_ticks));
  mi.set("empty_ticks", JsonValue(stats.empty_ticks));
  mi.set("rollbacks", JsonValue(stats.rollbacks));
  mi.set("queue_timeouts", JsonValue(stats.queue_timeouts));
  mi.set("max_batch_sequences", JsonValue(stats.max_batch_sequences));
  // Alias required by test_spec 7a: the largest StepPlan the Runner executed.
  mi.set("runner_max_batch_sequences", JsonValue(stats.max_batch_sequences));
  mi.set("http_worker_threads",
         JsonValue(static_cast<int64_t>(engine_->options().http_worker_threads)));
  // Iteration-10: routes for the candidates that were PROBED AND REJECTED, or
  // whose milestone was not reached, reported truthfully instead of omitted.
  // W4 (aclnnQkvRmsNormRopeCache) is rejected by the op prototype: the only
  // supported cache_mode is "PA_NZ", whose k_cache/v_cache shape is the fractal
  // [BlockNum, Nk*D/16, BlockSize, 16] -- not the frozen v2 paged-KV pool
  // [num_blocks, block_size, Nkv, head_dim] that kv_bytes_per_token_per_rank,
  // paged_kv.block_lifecycle and the paged_attention oracle are defined against.
  mi.set("qkv_prologue_route", JsonValue(std::string("none")));
  mi.set("qkv_prologue_route_reason",
         JsonValue(std::string("aclnnQkvRmsNormRopeCache rejected by the op prototype on "
                               "Ascend910_9362/CANN 9.2.0: qkv_size must be the 4-element "
                               "[Bqkv,Sqkv,Nqkv,Dqkv] and the only supported cache_mode is PA_NZ, "
                               "whose k_cache/v_cache layout is the fractal "
                               "[BlockNum,Nk*D/16,BlockSize,16], not the frozen BSH pool; the "
                               "child probe verdict is published under child_op_probes")));
  // W8 (AclGraph capture) is a stretch item that was not attempted: the eager
  // path is the only path, and the counters stay at zero truthfully.
  mi.set("graph_route", JsonValue(std::string("eager")));
  mi.set("graph_route_reason",
         JsonValue(std::string("aclgraph_capture not attempted inside the iteration-10 budget; "
                               "every tick runs eagerly (see V10_PERF.md W8)")));
  mi.set("graph_captures", JsonValue(static_cast<int64_t>(0)));
  mi.set("graph_replays", JsonValue(static_cast<int64_t>(0)));
  mi.set("graph_evictions", JsonValue(static_cast<int64_t>(0)));
  mi.set("graph_fallbacks", JsonValue(static_cast<int64_t>(0)));
  // W7 (unified mixed tick) was not landed: a mixed tick still runs two
  // single-kind sub-batch passes, so the honest count is 0.
  mi.set("unified_mixed_ticks", JsonValue(static_cast<int64_t>(0)));
  mi.set("max_batch_tokens", JsonValue(stats.max_batch_tokens));
  mi.set("scheduled_tokens", JsonValue(stats.scheduled_tokens));
  mi.set("tick_count", JsonValue(static_cast<int64_t>(engine_->service().tick_count())));
  mi.set("failed_ticks", JsonValue(static_cast<int64_t>(engine_->service().failed_ticks())));
  mi.set("device_call_count",
         JsonValue(static_cast<int64_t>(engine_->service().device_call_count())));
  // Iteration-9 W0: true two-phase aclnn launch evidence.  aclnn_launch_count
  // is the process-lifetime count of successful aclnn launches; the two
  // averages divide by model_batch_calls (== the number of executed ticks),
  // rounded to 2 decimals.
  mi.set("aclnn_launch_count",
         JsonValue(static_cast<int64_t>(engine_->service().aclnn_launch_count())));
  mi.set("avg_top_level_ops_per_tick",
         JsonValue(std::round(engine_->service().avg_top_level_ops_per_tick() * 100.0) / 100.0));
  mi.set("avg_aclnn_launches_per_tick",
         JsonValue(std::round(engine_->service().avg_aclnn_launches_per_tick() * 100.0) / 100.0));
  // Iteration-10 W0.2: the per-op-family launch histogram over the SAME window
  // as aclnn_launch_count (their sum is asserted equal by gate G7), plus the
  // model-call denominators that make a "-N launches per tick" claim measurable.
  {
    uint64_t hist[static_cast<size_t>(OpFamily::kCount)] = {0};
    engine_->service().launch_hist_window(hist);
    JsonValue hist_obj = JsonValue::make_object();
    JsonValue per_tick = JsonValue::make_object();
    const double calls =
        static_cast<double>(std::max<uint64_t>(1, engine_->service().sub_batch_calls()));
    uint64_t sum = 0;
    for (uint16_t i = 0; i < static_cast<uint16_t>(OpFamily::kCount); ++i) {
      const OpFamily f = static_cast<OpFamily>(i);
      const std::string name = op_family_name(f);
      hist_obj.set(name, JsonValue(static_cast<int64_t>(hist[i])));
      per_tick.set(name, JsonValue(std::round(static_cast<double>(hist[i]) / calls * 100.0) / 100.0));
      sum += hist[i];
    }
    // Per-tick denominator identical to avg_aclnn_launches_per_tick (executed
    // model_batch_calls) so the two families of averages are comparable.
    const double ticks = static_cast<double>(std::max<int64_t>(1, stats.model_batch_calls));
    JsonValue per_tick_model = JsonValue::make_object();
    for (uint16_t i = 0; i < static_cast<uint16_t>(OpFamily::kCount); ++i) {
      per_tick_model.set(op_family_name(static_cast<OpFamily>(i)),
                         JsonValue(std::round(static_cast<double>(hist[i]) / ticks * 100.0) / 100.0));
    }
    mi.set("launch_hist", hist_obj);
    mi.set("avg_launch_hist_per_tick", per_tick_model);
    mi.set("avg_launch_hist_per_call", per_tick);
    mi.set("launch_hist_sum", JsonValue(static_cast<int64_t>(sum)));
  }
  mi.set("avg_rows_per_call",
         JsonValue(std::round(engine_->service().avg_rows_per_call() * 100.0) / 100.0));
  mi.set("model_forward_calls",
         JsonValue(static_cast<int64_t>(engine_->service().model_forward_calls())));
  mi.set("sub_batch_calls",
         JsonValue(static_cast<int64_t>(engine_->service().sub_batch_calls())));
  mi.set("mixed_batch_calls",
         JsonValue(static_cast<int64_t>(engine_->service().mixed_batch_calls())));
  mi.set("device_allocation_count", JsonValue(static_cast<int64_t>(device_allocation_count())));
  mi.set("avg_assemble_validate_ms", JsonValue(engine_->service().avg_assemble_ms()));
  mi.set("avg_upload_ms", JsonValue(engine_->service().avg_upload_ms()));
  mi.set("avg_forward_ms", JsonValue(engine_->service().avg_forward_ms()));
  mi.set("avg_apply_ms", JsonValue(engine_->service().avg_apply_ms()));
  // ---- iteration-11 C3 (P0.2): the tick-phase attribution ------------------
  // avg_forward_ms keeps its inherited meaning (the Forward() wall per tick) and
  // is now split into the host dispatch and the device wait, so the iteration-10
  // "1.869 ms/tick unaccounted" residual becomes attributable.
  mi.set("avg_dispatch_ms", JsonValue(engine_->service().avg_dispatch_ms()));
  mi.set("avg_sync_wait_ms", JsonValue(engine_->service().avg_sync_wait_ms()));
  // ---- iteration-13 A1-lite: the two attribution splits --------------------
  // dispatch >= prepare + launch_submit (the residual is the framework's own
  // host glue between launches, reported as avg_dispatch_glue_ms, never hidden);
  // sync_wait == sync_stream + d2h + sample_host exactly.  All five are per tick
  // over the window opened in InferenceService::Start().
  mi.set("avg_prepare_ms", JsonValue(engine_->service().avg_prepare_ms()));
  mi.set("avg_launch_submit_ms", JsonValue(engine_->service().avg_launch_submit_ms()));
  mi.set("avg_dispatch_glue_ms", JsonValue(engine_->service().avg_dispatch_glue_ms()));
  mi.set("avg_sync_stream_ms", JsonValue(engine_->service().avg_sync_stream_ms()));
  mi.set("avg_d2h_ms", JsonValue(engine_->service().avg_d2h_ms()));
  mi.set("avg_sample_host_ms", JsonValue(engine_->service().avg_sample_host_ms()));
  mi.set("avg_build_next_ms", JsonValue(engine_->service().avg_build_next_ms()));
  mi.set("avg_publish_ms", JsonValue(engine_->service().avg_publish_ms()));
  mi.set("engine_idle_ms",
         JsonValue(static_cast<int64_t>(engine_->service().engine_idle_ms())));
  mi.set("queue_wait_ms_p50", JsonValue(stats.queue_wait_ms_p50));
  mi.set("queue_wait_ms_p99", JsonValue(stats.queue_wait_ms_p99));
  mi.set("queue_wait_samples", JsonValue(stats.queue_wait_samples));
  mi.set("avg_rows_per_call_level",
         JsonValue(std::round(engine_->service().avg_rows_per_call_level() * 100.0) / 100.0));
  {
    // Distribution of the REAL packed rows per executed sub-batch over the same
    // window as launch_hist (buckets 1, 2, 3-4, 5-8, 9-12, 13-16).
    uint64_t hist[InferenceService::kRowsHistBuckets] = {0};
    engine_->service().batch_rows_hist_window(hist);
    static const char* kNames[InferenceService::kRowsHistBuckets] = {"1", "2", "3-4", "5-8",
                                                                     "9-12", "13-16"};
    JsonValue obj = JsonValue::make_object();
    uint64_t sum = 0;
    for (size_t i = 0; i < InferenceService::kRowsHistBuckets; ++i) {
      obj.set(kNames[i], JsonValue(static_cast<int64_t>(hist[i])));
      sum += hist[i];
    }
    mi.set("batch_rows_hist", obj);
    mi.set("batch_rows_hist_sum", JsonValue(static_cast<int64_t>(sum)));
  }
  // ---- iteration-11 C1 (P0.3.1/2): live CPU placement evidence -------------
  mi.set("owner_cpuset", JsonValue(engine_->service().owner_cpuset()));
  mi.set("http_cpuset", JsonValue(http_cpuset_string()));
  mi.set("affinity_route", JsonValue(std::string(engine_->service().affinity_route())));
  mi.set("affinity_source", JsonValue(std::string(engine_->service().affinity_source())));
  // ---- iteration-11 C4 (P0.1): prepared-executor cache evidence ------------
  {
    PreparedOpCache& cache = op_cache();
    mi.set("op_cache_route", JsonValue(std::string(cache.route())));
    mi.set("op_cache_disabled_reason", JsonValue(cache.disabled_reason()));
    mi.set("op_cache_entries", JsonValue(static_cast<int64_t>(cache.entries())));
    mi.set("op_cache_capacity", JsonValue(static_cast<int64_t>(cache.capacity())));
    mi.set("op_cache_hits", JsonValue(static_cast<int64_t>(cache.hits())));
    mi.set("op_cache_misses", JsonValue(static_cast<int64_t>(cache.misses())));
    mi.set("op_cache_evictions", JsonValue(static_cast<int64_t>(cache.evictions())));
    mi.set("op_cache_hit_rate", JsonValue(std::round(cache.hit_rate() * 1000000.0) / 1000000.0));
    mi.set("op_cache_workspace_bytes",
           JsonValue(static_cast<int64_t>(cache.workspace_bytes())));
    mi.set("op_cache_workspace_peak_bytes",
           JsonValue(static_cast<int64_t>(cache.workspace_peak_bytes())));
  }
  {
    // Host context the perf reports are measured under (loadavg was 3.85/5.36/6.10
    // on this 40-core box in iteration 10, so every number needs its window).
    mi.set("host_cpu_count", JsonValue(static_cast<int64_t>(sysconf(_SC_NPROCESSORS_ONLN))));
    double l1 = 0.0, l5 = 0.0, l15 = 0.0;
    // INVARIANT (iteration-13 W8, review Issue #5): HTTP workers never bind an
  // ACL context (see the worker hook in src/main.cpp).  BuildModelsResponse only
  // reads live atomics and plain counters -- it issues NO device call.  Any
  // future handler that ever does must first call
  // AscendDevice::instance().bind_to_current_thread(), otherwise every device
  // API on that thread fails with EE1018 "No valid context is bound to the
  // current thread".  Asserted in debug builds so the invariant cannot rot
  // silently; a release build pays nothing.
#ifndef NDEBUG
  assert(!AscendDevice::instance().current_thread_bound() &&
         "an HTTP worker must not hold the ACL context: generation happens only on the "
         "scheduler-owner thread (EE1018 guard, see src/main.cpp)");
#endif
  std::ifstream la("/proc/loadavg");
    if (la.is_open()) la >> l1 >> l5 >> l15;
    JsonValue obj = JsonValue::make_object();
    obj.set("load1", JsonValue(l1));
    obj.set("load5", JsonValue(l5));
    obj.set("load15", JsonValue(l15));
    mi.set("host_loadavg", obj);
  }
  // C8 (HTTP keep-alive) was not landed: every response still closes its socket.
  mi.set("http_keepalive_route", JsonValue(std::string("close_per_request")));
  // Iteration-13 A2: live route strings for the sanctioned fp16 fused-Vector
  // outputs.  "fp16_y2"/"fp16_out" mean the fused op writes the next Cube op's
  // fp16 input directly (bit-identical to cast_f32_to_f16 of its fp32 output, so
  // the per-layer cast launch is deleted with zero numeric change); the fp32
  // residual/hidden stream never becomes fp16.  Never a literal.
  mi.set("fused_residual_norm_out_route",
         JsonValue(std::string(AscendOps::fused_residual_norm_out_route())));
  mi.set("swiglu_out_route", JsonValue(std::string(AscendOps::swiglu_out_route())));
  // NOTE: JsonValue's bool and std::string constructors are both explicit, and a
  // const char* converts to bool by a STANDARD conversion (which beats the
  // user-defined conversion to std::string), so the string form must be spelled
  // out or this key silently becomes a JSON boolean.
  mi.set("paged_kv_merged_planes_adjacent",
         JsonValue(std::string(engine_->kv_planes_adjacent() ? "true" : "false")));

  mi.set("paged_kv_write_route", JsonValue(std::string(AscendOps::paged_kv_write_route())));
  mi.set("paged_kv_gather_route", JsonValue(std::string(AscendOps::paged_kv_gather_route())));
  mi.set("prefill_attention_route",
         JsonValue(std::string(engine_->service_prefill_attention_route())));
  // Iteration-9 W1: live route string from the startup probe, never a literal.
  mi.set("decode_attention_route",
         JsonValue(std::string(engine_->service_decode_attention_route())));
  // Iteration-10 W1: live launch-layout string for the composed decode
  // attention (the probe verified the collapsed layout against the incumbent
  // at <= 1e-5 before it could be selected).
  mi.set("decode_attention_group_layout",
         JsonValue(std::string(AscendOps::decode_attention_group_layout())));
  // Iteration-9 W2: live fused-projection route from the strided-consumer probe.
  mi.set("fused_projection_route",
         JsonValue(std::string(AscendOps::fused_projection_route())));
  // Iteration-9 W3: live decode greedy route + the probe-OBSERVED tie-break.
  mi.set("decode_greedy_route", JsonValue(std::string(AscendOps::decode_greedy_route())));
  // Iteration-9 W7: live residual+norm fusion route (probe-verified).
  mi.set("fused_residual_norm_route",
         JsonValue(std::string(AscendOps::fused_residual_norm_route())));
  // Iteration-10 live route strings: every one is resolved by a forked child-op
  // verdict plus an in-process parity check against the incumbent, and each has
  // an env override.  None is a literal.
  mi.set("rope_route", JsonValue(std::string(AscendOps::rope_route())));
  // Iteration-13 A2c: live route string.  A2c was not shipped (its sibling fp16
  // outputs were prototype-rejected), so this is truthfully "fp32_out" -- a live
  // flag read, not a literal.  See V13_PERF.md section 3.
  mi.set("rope_out_route", JsonValue(std::string(AscendOps::rope_out_route())));
  mi.set("swiglu_route", JsonValue(std::string(AscendOps::swiglu_route())));
  mi.set("attention_scale_route", JsonValue(std::string(AscendOps::attention_scale_route())));
  mi.set("kv_write_cast_route", JsonValue(std::string(AscendOps::kv_write_cast_route())));
  mi.set("attention_probs_route", JsonValue(std::string(AscendOps::attention_probs_route())));
  mi.set("attention_out_route", JsonValue(std::string(AscendOps::attention_out_route())));
  mi.set("prefill_mask_route", JsonValue(std::string(AscendOps::prefill_mask_route())));
  // Iteration-13 A5: live usage counters so the route string stays truthful when
  // the mandatory size cap forces a long-context chunked prefill to fall back to
  // the per-head adds.  Both count PREFILL ROWS, not launches.
  mi.set("prefill_mask_expanded_calls",
         JsonValue(static_cast<int64_t>(AscendOps::prefill_mask_expanded_calls())));
  mi.set("prefill_mask_per_head_calls",
         JsonValue(static_cast<int64_t>(AscendOps::prefill_mask_per_head_calls())));
  mi.set("prefill_mask_expand_cap_bytes",
         JsonValue(static_cast<int64_t>(engine_->prefill_mask_expand_cap())));
  {
    // Iteration-10 W9: shape warm-up evidence.  It runs on the op layer only,
    // before Start() opens the counter window, so no avg_* value includes it.
    JsonValue warm = JsonValue::make_object();
    warm.set("enabled", JsonValue(engine_->shape_warmup_enabled()));
    warm.set("shapes", JsonValue(engine_->shape_warmup_shapes()));
    warm.set("elapsed_ms", JsonValue(engine_->shape_warmup_ms()));
    warm.set("workspace_grow_count_after",
             JsonValue(static_cast<int64_t>(engine_->shape_warmup_ws_grow_after())));
    // Iteration-11 C4: the cache must already be populated when Start() opens the
    // counter window, so the number of entries the warm-up left behind is
    // published as its own evidence.
    warm.set("op_cache_entries_after_warmup",
             JsonValue(engine_->shape_warmup_op_cache_entries()));
    warm.set("grid", JsonValue(std::string("decode B in {1,2,4,8,16} x mb in {1,2,4,8,16,32}; "
                                           "packed T in {1,2,4,8,16,32,64,128,256,640}; "
                                           "paged KV write/gather over the same grids")));
    mi.set("shape_warmup", warm);
  }
  {
    // Iteration-10 W0.3: the forked child-op verdicts.  An op the child did not
    // verify is never launched by this process; the reason is published verbatim.
    JsonValue probes;
    child_probe_verdicts_json(&probes);
    mi.set("child_op_probes", probes);
  }
  mi.set("decode_mask_route", JsonValue(std::string("expanded_same_shape_add")));
  mi.set("kv_attn_dtype", JsonValue(std::string(engine_->service_kv_attn_dtype())));

  JsonValue sampler = JsonValue::make_object();
  sampler.set("greedy_tie_epsilon", JsonValue(static_cast<double>(Sampler::kGreedyTieEpsilon)));
  sampler.set("location", JsonValue(std::string("host_uniform_per_row")));
  // Iteration-9 W3: the tie-break the selected device greedy route was PROBED
  // to use (measured, never assumed), and whether it returns row maxima so the
  // non-finite guard runs on device.
  sampler.set("device_tie_break", JsonValue(std::string(AscendOps::decode_greedy_tie_break())));
  sampler.set("device_returns_values", JsonValue(AscendOps::decode_greedy_returns_values()));
  mi.set("sampler", sampler);

  mi.set("num_layers", JsonValue(cfg.num_layers));
  mi.set("hidden_size", JsonValue(cfg.hidden_size));
  mi.set("intermediate_size", JsonValue(cfg.intermediate_size));
  mi.set("num_attention_heads", JsonValue(cfg.num_q_heads));
  mi.set("num_key_value_heads", JsonValue(cfg.num_kv_heads));
  mi.set("head_dim", JsonValue(cfg.head_dim));
  mi.set("vocab_size", JsonValue(cfg.vocab_size));
  mi.set("tie_word_embeddings", JsonValue(cfg.tie_word_embeddings));
  mi.set("weight_format", JsonValue(std::string("f16_gguf")));
  mi.set("data_offset", JsonValue(static_cast<int64_t>(report.data_offset)));
  mi.set("tensor_count", JsonValue(static_cast<int64_t>(report.n_tensors)));
  mi.set("sum_tensor_bytes", JsonValue(static_cast<int64_t>(report.sum_tensor_bytes)));
  mi.set("device_weight_bytes", JsonValue(report.device_weight_bytes));
  // Iteration-10 P0.5: DERIVED device buffers (the scaled q gammas).  Kept out
  // of device_weight_bytes, which stays the frozen loaded-weight total.
  mi.set("derived_weight_bytes", JsonValue(report.derived_weight_bytes));
  mi.set("soc_version", JsonValue(AscendDevice::instance().soc_name()));
  mi.set("cann_version", JsonValue(std::string("9.2.0")));
  mi.set("model_load_seconds", JsonValue(engine_->model_load_seconds()));
  // Disabled capabilities are absent on purpose: tensor_parallelism and
  // speculative_decoding are not implemented, so tp_size / world_size / rank /
  // device_ids / weight_sharding / collective_backend must not appear.

  JsonValue model = JsonValue::make_object();
  model.set("id", JsonValue(std::string(kModelId)));
  model.set("object", JsonValue(std::string("model")));
  model.set("created", JsonValue(static_cast<int64_t>(0)));
  model.set("owned_by", JsonValue(std::string("metainfer")));
  model.set("metainfer", mi);

  JsonValue data = JsonValue::make_array();
  data.mutable_array().push_back(model);

  JsonValue root = JsonValue::make_object();
  root.set("object", JsonValue(std::string("list")));
  root.set("data", data);

  resp->status = 200;
  resp->body = root.dump();
}

OpenAiApi::Submitted OpenAiApi::submit_common(const GenerateRequest& greq, std::string* err) {
  Submitted sub;
  RequestSpec spec;
  if (!engine_->build_spec(greq, &spec, err)) {
    sub.status = 400;
    return sub;
  }
  sub.prompt_tokens = static_cast<int32_t>(spec.prompt_token_ids.size());
  sub.prompt_ids = spec.prompt_token_ids;
  sub.request_id = engine_->next_request_id();
  const Status st = engine_->submit_spec(sub.request_id, std::move(spec), &sub.channel);
  if (!st.ok()) {
    sub.status = status_for(st);
    *err = st.message;
    sub.code = code_for(st);
    sub.type = (st.code == StatusCode::kInvalidArgument || st.code == StatusCode::kOutOfRange)
                   ? "invalid_request_error"
                   : "overloaded_error";
    return sub;
  }
  sub.status = 200;
  return sub;
}

void OpenAiApi::handle_chat(const std::string& body, HttpResponse* resp) {
  JsonValue root;
  std::string jerr;
  if (!JsonValue::parse(body, &root, &jerr) || !root.is_object()) {
    error_response(resp, 400, "malformed JSON body: " + jerr, "invalid_request_error",
                   "invalid_json");
    return;
  }

  const JsonValue* messages = root.find("messages");
  if (messages == nullptr || !messages->is_array() || messages->as_array().empty()) {
    error_response(resp, 400, "messages must be a non-empty array", "invalid_request_error",
                   "invalid_messages");
    return;
  }

  GenerateRequest greq;
  for (const JsonValue& m : messages->as_array()) {
    if (!m.is_object()) {
      error_response(resp, 400, "each message must be an object", "invalid_request_error",
                     "invalid_messages");
      return;
    }
    const JsonValue* role = m.find("role");
    const JsonValue* content = m.find("content");
    if (role == nullptr || !role->is_string()) {
      error_response(resp, 400, "message.role must be a string", "invalid_request_error",
                     "invalid_messages");
      return;
    }
    if (content == nullptr || !content->is_string()) {
      error_response(resp, 400, "message.content must be a string", "invalid_request_error",
                     "invalid_content");
      return;
    }
    ChatMessage cm;
    cm.role = role->as_string();
    cm.content = content->as_string();
    greq.messages.push_back(std::move(cm));
  }

  CommonParams cp;
  if (!parse_common(root, &cp, &jerr)) {
    error_response(resp, 400, jerr, "invalid_request_error", "invalid_parameters");
    return;
  }
  greq.max_new_tokens = cp.max_tokens;
  greq.temperature = cp.temperature;
  greq.top_k = cp.top_k;
  greq.top_p = cp.top_p;
  greq.seed = cp.seed;
  greq.ignore_eos = cp.ignore_eos;
  greq.stop_token_ids = cp.stop_token_ids;
  greq.enable_thinking = false;  // frozen pipeline default

  std::string serr;
  const Submitted sub = submit_common(greq, &serr);
  if (sub.status != 200) {
    error_response(resp, sub.status, serr, sub.type, sub.code);
    return;
  }

  int64_t counter;
  {
    std::lock_guard<std::mutex> lock(counter_mutex_);
    counter = ++request_counter_;
  }
  const std::string id = "chatcmpl-metainfer-" + std::to_string(counter);
  const int64_t created = static_cast<int64_t>(std::time(nullptr));

  if (cp.stream) {
    const uint64_t rid = sub.request_id;
    std::shared_ptr<RequestChannel> channel = sub.channel;
    resp->status = 200;
    resp->content_type = "text/event-stream; charset=utf-8";
    resp->stream = true;
    resp->stream_body = [this, rid, channel, id, created, include_usage = cp.include_usage,
                         prompt_tokens = sub.prompt_tokens](
                            const HttpResponse::StreamSink& sink) {
      auto emit = [&sink](const JsonValue& v) { return sink(sse_data(v.dump())); };

      JsonValue role_delta = JsonValue::make_object();
      role_delta.set("role", JsonValue(std::string("assistant")));
      role_delta.set("content", JsonValue(std::string("")));
      if (!emit(make_chat_chunk(id, created, role_delta, JsonValue()))) return;

      GenerateResult result;
      std::string err;
      Qwen3Engine::StreamCallback on_delta = [&emit, &id, &created](const std::string& delta) {
        JsonValue d = JsonValue::make_object();
        d.set("content", JsonValue(delta));
        return emit(make_chat_chunk(id, created, d, JsonValue()));
      };
      const bool ok = engine_->drain_channel(rid, channel, &result, &on_delta, &err);
      if (!ok) {
        engine_->finish(rid);
        emit(error_body(err, "server_error", "generation_failed"));
        sink("data: [DONE]\n\n");
        return;
      }
      if (!emit(make_chat_chunk(id, created, JsonValue::make_object(),
                                JsonValue(result.finish_reason)))) {
        return;
      }
      if (include_usage) {
        JsonValue usage_chunk = make_chat_chunk(id, created, JsonValue::make_object(), JsonValue());
        usage_chunk.set("usage", make_usage(prompt_tokens, result.completion_tokens));
        if (!emit(usage_chunk)) return;
      }
      sink("data: [DONE]\n\n");
    };
    return;
  }

  GenerateResult result;
  std::string err;
  if (!engine_->drain_channel(sub.request_id, sub.channel, &result, nullptr, &err)) {
    // Queue-full / queue-timeout rejections arrive as async terminal events
    // carrying kUnavailable; they map to 503 and error_response attaches
    // Retry-After, so the bounded-queue backpressure is visible over HTTP.
    // Every other failure stays a 500.
    if (result.status == StatusCode::kUnavailable) {
      error_response(resp, 503, err, "overloaded_error", "queue_full");
    } else {
      error_response(resp, 500, err, "server_error", "generation_failed");
    }
    return;
  }

  JsonValue message = JsonValue::make_object();
  message.set("role", JsonValue(std::string("assistant")));
  message.set("content", JsonValue(result.text));

  JsonValue choice = JsonValue::make_object();
  choice.set("index", JsonValue(static_cast<int32_t>(0)));
  choice.set("message", message);
  choice.set("finish_reason", JsonValue(result.finish_reason));

  JsonValue choices = JsonValue::make_array();
  choices.mutable_array().push_back(choice);

  JsonValue out = JsonValue::make_object();
  out.set("id", JsonValue(id));
  out.set("object", JsonValue(std::string("chat.completion")));
  out.set("created", JsonValue(created));
  out.set("model", JsonValue(std::string(kModelId)));
  out.set("choices", choices);
  out.set("usage", make_usage(sub.prompt_tokens, result.completion_tokens));
  if (cp.return_token_ids) {
    JsonValue mine = JsonValue::make_object();
    JsonValue ids = JsonValue::make_array();
    for (int32_t t : result.generated_ids) {
      ids.mutable_array().push_back(JsonValue(static_cast<int64_t>(t)));
    }
    JsonValue pids = JsonValue::make_array();
    for (int32_t t : sub.prompt_ids) {
      pids.mutable_array().push_back(JsonValue(static_cast<int64_t>(t)));
    }
    mine.set("token_ids", ids);
    mine.set("prompt_token_ids", pids);
    out.set("metainfer", mine);
  }

  resp->status = 200;
  resp->body = out.dump();
}

void OpenAiApi::handle_completions(const std::string& body, HttpResponse* resp) {
  JsonValue root;
  std::string jerr;
  if (!JsonValue::parse(body, &root, &jerr) || !root.is_object()) {
    error_response(resp, 400, "malformed JSON body: " + jerr, "invalid_request_error",
                   "invalid_json");
    return;
  }
  const JsonValue* prompt = root.find("prompt");
  if (prompt == nullptr || !prompt->is_string()) {
    error_response(resp, 400, "prompt must be a string", "invalid_request_error", "invalid_prompt");
    return;
  }

  GenerateRequest greq;
  greq.use_raw_prompt = true;
  greq.raw_prompt = prompt->as_string();

  CommonParams cp;
  if (!parse_common(root, &cp, &jerr)) {
    error_response(resp, 400, jerr, "invalid_request_error", "invalid_parameters");
    return;
  }
  greq.max_new_tokens = cp.max_tokens;
  greq.temperature = cp.temperature;
  greq.top_k = cp.top_k;
  greq.top_p = cp.top_p;
  greq.seed = cp.seed;
  greq.ignore_eos = cp.ignore_eos;
  greq.stop_token_ids = cp.stop_token_ids;

  std::string serr;
  const Submitted sub = submit_common(greq, &serr);
  if (sub.status != 200) {
    error_response(resp, sub.status, serr, sub.type, sub.code);
    return;
  }

  int64_t counter;
  {
    std::lock_guard<std::mutex> lock(counter_mutex_);
    counter = ++request_counter_;
  }
  const std::string id = "cmpl-metainfer-" + std::to_string(counter);
  const int64_t created = static_cast<int64_t>(std::time(nullptr));

  if (cp.stream) {
    const uint64_t rid = sub.request_id;
    std::shared_ptr<RequestChannel> channel = sub.channel;
    resp->status = 200;
    resp->content_type = "text/event-stream; charset=utf-8";
    resp->stream = true;
    resp->stream_body = [this, rid, channel, id, created, include_usage = cp.include_usage,
                         prompt_tokens = sub.prompt_tokens](
                            const HttpResponse::StreamSink& sink) {
      auto emit = [&sink](const JsonValue& v) { return sink(sse_data(v.dump())); };
      GenerateResult result;
      std::string err;
      Qwen3Engine::StreamCallback on_delta = [&emit, &id, &created](const std::string& delta) {
        return emit(make_text_chunk(id, created, delta, JsonValue()));
      };
      const bool ok = engine_->drain_channel(rid, channel, &result, &on_delta, &err);
      if (!ok) {
        engine_->finish(rid);
        emit(error_body(err, "server_error", "generation_failed"));
        sink("data: [DONE]\n\n");
        return;
      }
      if (!emit(make_text_chunk(id, created, std::string(), JsonValue(result.finish_reason)))) {
        return;
      }
      if (include_usage) {
        JsonValue usage_chunk = make_text_chunk(id, created, std::string(), JsonValue());
        usage_chunk.set("usage", make_usage(prompt_tokens, result.completion_tokens));
        if (!emit(usage_chunk)) return;
      }
      sink("data: [DONE]\n\n");
    };
    return;
  }

  GenerateResult result;
  std::string err;
  if (!engine_->drain_channel(sub.request_id, sub.channel, &result, nullptr, &err)) {
    // Queue-full / queue-timeout rejections arrive as async terminal events
    // carrying kUnavailable; they map to 503 and error_response attaches
    // Retry-After, so the bounded-queue backpressure is visible over HTTP.
    // Every other failure stays a 500.
    if (result.status == StatusCode::kUnavailable) {
      error_response(resp, 503, err, "overloaded_error", "queue_full");
    } else {
      error_response(resp, 500, err, "server_error", "generation_failed");
    }
    return;
  }

  JsonValue choice = JsonValue::make_object();
  choice.set("index", JsonValue(static_cast<int32_t>(0)));
  choice.set("text", JsonValue(result.text));
  choice.set("logprobs", JsonValue());
  choice.set("finish_reason", JsonValue(result.finish_reason));

  JsonValue choices = JsonValue::make_array();
  choices.mutable_array().push_back(choice);

  JsonValue out = JsonValue::make_object();
  out.set("id", JsonValue(id));
  out.set("object", JsonValue(std::string("text_completion")));
  out.set("created", JsonValue(created));
  out.set("model", JsonValue(std::string(kModelId)));
  out.set("choices", choices);
  out.set("usage", make_usage(sub.prompt_tokens, result.completion_tokens));
  if (cp.return_token_ids) {
    JsonValue mine = JsonValue::make_object();
    JsonValue ids = JsonValue::make_array();
    for (int32_t t : result.generated_ids) {
      ids.mutable_array().push_back(JsonValue(static_cast<int64_t>(t)));
    }
    JsonValue pids = JsonValue::make_array();
    for (int32_t t : sub.prompt_ids) {
      pids.mutable_array().push_back(JsonValue(static_cast<int64_t>(t)));
    }
    mine.set("token_ids", ids);
    mine.set("prompt_token_ids", pids);
    out.set("metainfer", mine);
  }

  resp->status = 200;
  resp->body = out.dump();
}

}  // namespace metainfer
