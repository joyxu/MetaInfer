#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "metainfer/batch_assembler.hpp"
#include "metainfer/paged_kv.hpp"
#include "metainfer/qwen3_batch_runtime.hpp"
#include "metainfer/scheduler.hpp"
#include "metainfer/status.hpp"

namespace metainfer {

// ---- iteration-11 C1: CPU placement helpers (shared with main.cpp) --------
// Resolves the CPU set for the single ACL-owner thread: METAINFER_OWNER_CPUSET
// ("38-39" or "38,39") when it names online CPUs, otherwise the LAST TWO online
// CPUs (the quietest tail of the set on a shared box).  `*source` receives
// "env" or "default_last_two" for truthful /v1/models evidence.
std::vector<int> default_owner_cpus(const std::string& spec, const char** source);
// Pins the CALLING thread; returns false when pthread_setaffinity_np failed.
bool apply_cpuset_to_current_thread(const std::vector<int>& cpus);
// The online CPU list minus `owner`, i.e. the complement handed to HTTP workers.
std::vector<int> complement_cpus(const std::vector<int>& owner);
std::string format_cpu_list(const std::vector<int>& cpus);
// The complement set main.cpp hands to the HTTP worker pool, published by
// GET /v1/models so gate G7 can assert owner_cpuset and http_cpuset are disjoint.
void set_http_cpuset_string(const std::string& cpus);
const std::string& http_cpuset_string();

// Per-request bounded output channel.  The scheduler-owner thread only ever
// pushes (a bounded deque under a short mutex); an HTTP worker only ever pops.
// A slow or vanished client can never block the tick: on overflow the request
// is terminated with an error, not the scheduler.
struct RequestChannel {
  std::mutex mutex;
  std::condition_variable cv;
  std::deque<EngineEvent> events;
  bool terminal = false;
  bool overflow = false;
  uint64_t request_id = 0;
  int64_t prompt_tokens = 0;

  static constexpr size_t kMaxEvents = 1024;
};

// Owns the ONE scheduler-owner thread: the only thread in the process that
// issues ACL work.  HTTP workers submit/cancel and drain their own channel.
class InferenceService {
 public:
  InferenceService() = default;
  ~InferenceService();
  InferenceService(const InferenceService&) = delete;
  InferenceService& operator=(const InferenceService&) = delete;

  bool Start(PagedKvCache* kv, ContinuousScheduler* scheduler, Qwen3BatchRuntime* runtime,
             BatchAssembler* assembler, std::string* err);
  Status Shutdown();  // idempotent; joins the worker; never detached

  // Non-blocking: bounded command queue, kUnavailable when saturated.
  Status Submit(uint64_t request_id, RequestSpec spec, std::shared_ptr<RequestChannel>* out);
  Status Cancel(uint64_t request_id);
  // Blocks up to `timeout_ms` for the next event.  Returns false on timeout or
  // after the terminal event has been delivered.
  bool AwaitEvent(const std::shared_ptr<RequestChannel>& channel, EngineEvent* out,
                  int64_t timeout_ms);
  // Removes the channel once the HTTP worker is done with it.
  void Finish(uint64_t request_id);

  bool accepting() const { return !stopping_.load() && running_.load(); }
  int64_t max_observed_batch_size() const { return max_observed_batch_size_.load(); }
  void BeginObservingBatches();  // called after the startup self-warmup
  uint64_t tick_count() const { return tick_count_.load(); }
  double avg_assemble_ms() const;
  double avg_upload_ms() const;
  double avg_forward_ms() const;
  double avg_apply_ms() const;
  uint64_t failed_ticks() const { return failed_ticks_.load(); }
  uint64_t device_call_count() const;
  // Iteration-9 W0 host-dispatch instrumentation (process-lifetime averages,
  // matching the frozen batch_observation_window == "process_lifetime").
  uint64_t aclnn_launch_count() const;
  double avg_top_level_ops_per_tick() const;
  double avg_aclnn_launches_per_tick() const;
  // Iteration-10 W0.2: the per-op-family launch histogram over the SAME window
  // (sum == aclnn_launch_count()), plus the model-call denominators.
  void launch_hist_window(uint64_t* out) const;
  double avg_rows_per_call() const;
  uint64_t model_forward_calls() const;
  uint64_t sub_batch_calls() const;
  uint64_t mixed_batch_calls() const;
  SchedulerStats stats() const;
  Status CheckInvariants() const;
  bool failed() const { return failed_.load(); }

  // ---- iteration-11 C1: owner-thread CPU placement ------------------------
  // The single ACL-owner thread is the only thread that issues device work, so
  // a scheduler migration or a co-tenant on its core shows up directly as tick
  // jitter.  ApplyOwnerAffinity() pins it (best effort; a failure is a warning,
  // never a start-up error) and the complement set is handed to the HTTP pool
  // by main.cpp so the protocol threads cannot preempt the dispatch thread.
  std::string owner_cpuset() const { return owner_cpuset_; }
  bool affinity_applied() const { return affinity_applied_.load(); }
  const char* affinity_route() const { return affinity_applied_.load() ? "owner_pinned" : "unpinned"; }
  const char* affinity_source() const { return affinity_source_; }

  // ---- iteration-11 C3: measurement substrate -----------------------------
  double avg_build_next_ms() const;
  double avg_publish_ms() const;
  // Forward-phase split, PER TICK (same denominator as avg_forward_ms), so
  // avg_forward_ms == avg_dispatch_ms + avg_sync_wait_ms within rounding.
  double avg_dispatch_ms() const;
  double avg_sync_wait_ms() const;
  // Iteration-13 A1-lite attribution, PER TICK (the same denominator as
  // avg_forward_ms / avg_dispatch_ms / avg_sync_wait_ms) and windowed from
  // Start(), so warm_shapes(), the child-op probes and the start-up parity
  // blocks are never counted:
  //   avg_dispatch_ms  >= avg_prepare_ms + avg_launch_submit_ms  (the residual
  //                      is the framework's own host glue between launches)
  //   avg_sync_wait_ms == avg_sync_stream_ms + avg_d2h_ms + avg_sample_host_ms
  double avg_prepare_ms() const;
  double avg_launch_submit_ms() const;
  double avg_sync_stream_ms() const;
  double avg_d2h_ms() const;
  double avg_sample_host_ms() const;
  double avg_dispatch_glue_ms() const;
  // Total milliseconds the owner thread spent inside the idle wait (measured,
  // not assumed), over the process lifetime.
  uint64_t engine_idle_ms() const { return idle_ms_.load(std::memory_order_relaxed); }
  // Histogram of the packed rows of every executed sub-batch over the SAME
  // window as launch_hist (base snapshot taken in Start()).
  static constexpr size_t kRowsHistBuckets = 6;
  void batch_rows_hist_window(uint64_t* out) const;
  // avg_rows_per_call restricted to the same window (numerator AND denominator).
  double avg_rows_per_call_level() const;

 private:
  void WorkerLoop();
  bool ApplyOwnerAffinity(std::string* err);
  bool RunTick();
  void Publish(const std::vector<EngineEvent>& events);
  void PublishAll(std::vector<EngineEvent>* events);
  void FailAllOutstanding(const std::string& reason);

  PagedKvCache* kv_ = nullptr;
  ContinuousScheduler* scheduler_ = nullptr;
  Qwen3BatchRuntime* runtime_ = nullptr;
  BatchAssembler* assembler_ = nullptr;

  std::mutex shutdown_mutex_;
  std::thread worker_;
  std::atomic<bool> running_{false};
  std::atomic<bool> stopping_{false};
  std::atomic<bool> failed_{false};
  std::atomic<int64_t> max_observed_batch_size_{0};
  std::atomic<bool> observe_batches_{false};
  std::atomic<uint64_t> tick_count_{0};
  std::atomic<uint64_t> failed_ticks_{0};
  // Snapshot of the process-wide aclnn launch counter taken in Start(), i.e.
  // AFTER every startup probe and BEFORE the warmup ticks: the reported
  // aclnn_launch_count and avg_aclnn_launches_per_tick therefore count exactly
  // the launches issued for executed ticks (same window as device_call_count /
  // model_batch_calls), never the one-shot route probes.
  std::atomic<uint64_t> launch_base_{0};
  // Per-family snapshot of the same window start (written once in Start(),
  // before the worker thread exists, and read by HTTP threads afterwards).
  uint64_t launch_hist_base_[static_cast<size_t>(OpFamily::kCount)] = {};
  uint64_t sub_batch_base_ = 0;
  uint64_t rows_base_ = 0;
  uint64_t mixed_base_ = 0;

  std::mutex wake_mutex_;
  std::condition_variable wake_cv_;

  mutable std::mutex channels_mutex_;
  std::unordered_map<uint64_t, std::shared_ptr<RequestChannel>> channels_;

  double ms_assemble_ = 0.0;
  double ms_upload_ = 0.0;
  double ms_forward_ = 0.0;
  double ms_apply_ = 0.0;
  std::chrono::steady_clock::time_point ms_apply_start_;
  // Iteration-11 C3: the two tick phases that were previously folded into the
  // "unaccounted" residual (1.869 ms/tick at c=16 in iteration 10).
  double ms_build_next_ = 0.0;
  double ms_publish_ = 0.0;
  uint64_t build_next_calls_ = 0;
  uint64_t publish_calls_ = 0;
  // Iteration-11 C1: owner-thread placement (written once by the owner thread
  // before the first tick, read by HTTP threads afterwards).
  std::string owner_cpuset_;
  const char* affinity_source_ = "default_last_two";
  std::atomic<bool> affinity_applied_{false};
  // Iteration-11 C3: packed-rows histogram + idle time, relaxed atomics only.
  std::atomic<uint64_t> batch_rows_hist_[kRowsHistBuckets] = {};
  uint64_t rows_hist_base_[kRowsHistBuckets] = {};
  std::atomic<uint64_t> rows_hist_sum_{0};
  uint64_t rows_hist_sum_base_ = 0;
  std::atomic<uint64_t> idle_ms_{0};
  // Runtime forward-phase counters snapshotted at the same window start.
  uint64_t dispatch_us_base_ = 0;
  uint64_t sync_wait_us_base_ = 0;
  uint64_t sync_stream_us_base_ = 0;
  uint64_t d2h_us_base_ = 0;
  uint64_t sample_host_us_base_ = 0;
  uint64_t prepare_ns_base_ = 0;
  uint64_t submit_ns_base_ = 0;

  // Reused across ticks: the tick path performs no allocation.
  StepPlan plan_;
  PackedSequenceBatch batch_;
  ForwardResult result_;
  std::vector<EngineEvent> events_;
};

}  // namespace metainfer
