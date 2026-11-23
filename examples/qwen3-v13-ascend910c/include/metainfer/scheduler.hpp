#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

#include "metainfer/batch_types.hpp"
#include "metainfer/paged_kv.hpp"
#include "metainfer/qwen3_batch_runtime.hpp"
#include "metainfer/sampler.hpp"
#include "metainfer/status.hpp"

namespace metainfer {

// ---------------------------------------------------------------------------
// Continuous batching scheduler (continuous_batching.md).
//
// ONE owner thread (the InferenceService worker) mutates scheduler state and
// is the only thread issuing ACL work.  HTTP workers may only Submit/Cancel,
// which append to a bounded command queue under a short mutex.
// ---------------------------------------------------------------------------

enum class RequestState { kQueued = 0, kPrefilling, kDecoding, kFinished, kCancelled, kFailed };
enum class FinishReason { kNone = 0, kEos, kStop, kLength, kCancelled, kError };

const char* request_state_name(RequestState s);
const char* finish_reason_name(FinishReason r);
// OpenAI wire spelling of a finish reason.
const char* finish_reason_wire(FinishReason r);

struct RequestSpec {
  std::vector<int32_t> prompt_token_ids;
  int64_t max_new_tokens = 1;
  SamplingConfig sampling;
  std::vector<int32_t> stop_token_ids;
  bool ignore_eos = false;

  Status Validate(int64_t max_model_len, int64_t vocab_size) const;
};

struct SequenceState {
  uint64_t request_id = 0;
  SequenceId sequence_id = 0;
  RequestState state = RequestState::kQueued;
  RequestSpec spec;

  int64_t prefill_cursor = 0;
  std::vector<int32_t> generated_tokens;
  // Stable one-element storage for the decode row's TokenRange.
  int32_t decode_input = 0;

  bool in_flight = false;
  bool cancel_pending = false;
  bool kv_attached = false;
  bool terminal_published = false;
  uint64_t step_generation = 0;

  FinishReason finish_reason = FinishReason::kNone;
  std::string error_message;
  // HTTP mapping for an async terminal failure (iteration-9 G11 fix): a
  // waiting-queue-full or queue-timeout rejection is backpressure and must
  // surface as 503 + Retry-After; everything else stays kInternal (500).
  StatusCode terminal_status = StatusCode::kInternal;
  std::chrono::steady_clock::time_point queued_at;
  size_t owner_slot = 0;  // index into the owner-thread state pool

  // Counter-seeded RNG: depends only on (request seed, generated index), never
  // on the batch row index (continuous_batching.md §18).
  uint64_t rng_counter = 0;

  int64_t prompt_length() const { return static_cast<int64_t>(spec.prompt_token_ids.size()); }
  bool terminal() const {
    return state == RequestState::kFinished || state == RequestState::kCancelled ||
           state == RequestState::kFailed;
  }
};

struct SchedulerConfig {
  int64_t max_model_len = 4096;
  int64_t max_active_sequences = 16;
  int64_t max_batched_tokens = 640;
  int64_t max_queue_size = 64;
  int64_t prefill_chunk_tokens = 256;
  int64_t max_prefill_sequences_per_tick = 2;
  int64_t max_stop_sequence_tokens = 16;
  int64_t max_commands_per_tick = 128;
  int64_t command_queue_capacity = 256;
  int64_t queue_timeout_ms = 30000;
  int64_t vocab_size = 151936;   // logits row stride for per-row sampling
  int32_t eos_token_id = -1;     // distinguishes FinishReason::kEos from kStop

  Status Validate() const;
};

struct SchedulerStats {
  int64_t queued = 0;
  int64_t active_prefill = 0;
  int64_t active_decode = 0;
  int64_t in_flight = 0;
  int64_t finished = 0;
  int64_t cancelled = 0;
  int64_t failed = 0;
  int64_t admitted = 0;
  int64_t submitted = 0;
  int64_t rejected_command_queue_full = 0;
  int64_t rejected_waiting_queue_full = 0;
  int64_t rejected_impossible = 0;
  int64_t waiting_for_sequence_slot = 0;
  int64_t waiting_for_kv_blocks = 0;
  int64_t waiting_for_token_budget = 0;
  int64_t model_batch_calls = 0;
  int64_t decode_batch_calls = 0;
  int64_t prefill_batch_calls = 0;
  int64_t mixed_ticks = 0;
  int64_t empty_ticks = 0;
  int64_t rollbacks = 0;
  int64_t queue_timeouts = 0;
  int64_t max_batch_sequences = 0;
  int64_t max_batch_tokens = 0;
  int64_t scheduled_tokens = 0;
  // Iteration-11 C3 (P0.2): admission latency of the requests that were
  // actually admitted, in milliseconds.  Computed from a fixed owner-thread
  // ring (no hot-path allocation) only when /v1/models asks for it.
  double queue_wait_ms_p50 = 0.0;
  double queue_wait_ms_p99 = 0.0;
  int64_t queue_wait_samples = 0;
};

struct TokenEvent {
  uint64_t request_id = 0;
  int32_t token_id = 0;
  int64_t generated_index = 0;
};

struct TerminalEvent {
  uint64_t request_id = 0;
  FinishReason reason = FinishReason::kError;
  bool ok = false;
  std::string error;
  int64_t prompt_tokens = 0;
  int64_t completion_tokens = 0;
  // Carries the async rejection class to the HTTP layer (kUnavailable -> 503 +
  // Retry-After for queue backpressure; kInternal -> 500 as before).
  StatusCode status = StatusCode::kInternal;
};

using EngineEvent = std::variant<TokenEvent, TerminalEvent>;

class ContinuousScheduler {
 public:
  explicit ContinuousScheduler(const SchedulerConfig& cfg, RowSampler* sampler);
  ~ContinuousScheduler();
  ContinuousScheduler(const ContinuousScheduler&) = delete;
  ContinuousScheduler& operator=(const ContinuousScheduler&) = delete;

  // ---- HTTP worker side (thread-safe, bounded, never blocks on the device) --
  Status Submit(uint64_t request_id, RequestSpec spec);
  Status Cancel(uint64_t request_id);

  // ---- scheduler-owner side -------------------------------------------------
  // One tick: drain commands, cancel idle, reclaim terminal, budgets, decode
  // rows, prefill chunks, admission, ReserveBatch -> CommitBatch, freeze.
  Status BuildNext(PagedKvCache& kv, StepPlan* plan, std::vector<EngineEvent>* events);
  // After a successful forward + AdvanceBatch: sample, stop-check, publish.
  Status Apply(const StepPlan& plan, const ForwardResult& result, PagedKvCache& kv,
               std::vector<EngineEvent>* events);
  // After a failed forward or a metadata validation failure.
  Status FailTick(const StepPlan& plan, const Status& cause, PagedKvCache& kv,
                  std::vector<EngineEvent>* events);
  // Shutdown path: terminate every queued and active sequence exactly once and
  // release all of their KV blocks.  Only the owner thread may call this.
  void CancelAll(PagedKvCache& kv, std::vector<EngineEvent>* events);

  // True when something is queued, active or awaiting reclaim.
  bool HasWork() const;
  // Deadline for the worker's condition-variable wait (queue timeouts).
  bool HasDeadline() const;

  SchedulerStats Stats() const;
  Status CheckInvariants() const;
  const SchedulerConfig& config() const { return cfg_; }
  int64_t active_sequences() const { return static_cast<int64_t>(active_.size()); }
  int64_t queued_requests() const { return static_cast<int64_t>(waiting_.size()); }
  uint64_t last_plan_id() const { return last_plan_id_; }

 private:
  struct Command {
    enum Kind { kSubmit, kCancel } kind = kSubmit;
    uint64_t request_id = 0;
    std::shared_ptr<RequestSpec> spec;
  };

  void DrainCommands(std::vector<EngineEvent>* events);
  void ApplyIdleCancellations(std::vector<EngineEvent>* events);
  void ExpireQueueTimeouts(std::vector<EngineEvent>* events);
  void ReclaimTerminal(PagedKvCache& kv, std::vector<EngineEvent>* events);
  void PublishTerminal(SequenceState* s, std::vector<EngineEvent>* events);
  SequenceState* FindByRequest(uint64_t request_id);
  void TerminateActive(SequenceState* s, FinishReason reason, const std::string& msg);
  // Deferred termination: BuildNext iterates `active_` by index, so erasing
  // from it mid-loop would shift indices and could schedule one sequence twice.
  struct PendingEnd {
    SequenceState* state = nullptr;
    FinishReason reason = FinishReason::kError;
    std::string message;
  };
  void ApplyPendingEnds(std::vector<PendingEnd>* ends);
  void TerminateQueued(SequenceState* s, FinishReason reason, const std::string& msg,
                       StatusCode status = StatusCode::kInternal);
  void Retire(SequenceState* s);
  void Compact();
  static bool ContainsStop(const std::vector<int32_t>& ids, int32_t token);

  SchedulerConfig cfg_;
  RowSampler* sampler_ = nullptr;

  mutable std::mutex cmd_mutex_;
  std::deque<Command> commands_;

  // Owner-thread state.  `all_` owns every live SequenceState; unique_ptr keeps
  // the pointed-to objects at stable addresses so the round-robin cursors and
  // the raw-pointer lists stay valid.  Retired states move to `retired_` and are
  // destroyed by Compact() at the start of a later tick.
  std::vector<std::unique_ptr<SequenceState>> all_;
  std::vector<std::unique_ptr<SequenceState>> retired_;
  std::unordered_map<uint64_t, SequenceState*> by_request_;
  std::unordered_map<SequenceId, SequenceState*> by_sequence_;
  std::deque<SequenceState*> waiting_;
  std::vector<SequenceState*> active_;
  std::deque<SequenceId> decode_rr_;
  std::deque<SequenceId> prefill_rr_;
  std::vector<SequenceState*> reclaim_;
  std::vector<SequenceState*> active_snapshot_;
  std::vector<PendingEnd> pending_ends_;

  // Iteration-11 C3: fixed ring of admission waits (microseconds).  Written only
  // by the owner thread at the admission point; sorted on demand in Stats().
  static constexpr size_t kAdmitWaitRing = 8192;
  // Iteration-13 W8 (review Issue #2, latent UB): the ring is written by the
  // scheduler-owner thread and READ by an HTTP thread inside Stats() (called from
  // GET /v1/models).  A plain std::array + size_t read concurrently with a write
  // is a data race, so both are relaxed atomics and Stats() bounds its snapshot
  // by the atomic count.  Metrics only: no published key changes meaning, and
  // relaxed ordering is sufficient because the count is published AFTER the slot
  // it describes is stored.
  std::array<std::atomic<uint64_t>, kAdmitWaitRing> admit_wait_us_{};
  std::atomic<size_t> admit_wait_n_{0};

  uint64_t next_plan_id_ = 1;
  uint64_t last_plan_id_ = 0;
  bool has_in_flight_plan_ = false;
  size_t decode_cursor_ = 0;
  size_t prefill_cursor_ = 0;
  SchedulerStats stats_;
};

}  // namespace metainfer
