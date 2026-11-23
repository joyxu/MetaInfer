#include "metainfer/scheduler.hpp"

#include <algorithm>
#include <limits>
#include <unordered_set>

namespace metainfer {

const char* request_state_name(RequestState s) {
  switch (s) {
    case RequestState::kQueued: return "queued";
    case RequestState::kPrefilling: return "prefilling";
    case RequestState::kDecoding: return "decoding";
    case RequestState::kFinished: return "finished";
    case RequestState::kCancelled: return "cancelled";
    case RequestState::kFailed: return "failed";
  }
  return "unknown";
}

const char* finish_reason_name(FinishReason r) {
  switch (r) {
    case FinishReason::kNone: return "none";
    case FinishReason::kEos: return "eos";
    case FinishReason::kStop: return "stop";
    case FinishReason::kLength: return "length";
    case FinishReason::kCancelled: return "cancelled";
    case FinishReason::kError: return "error";
  }
  return "unknown";
}

const char* finish_reason_wire(FinishReason r) {
  switch (r) {
    case FinishReason::kEos:
    case FinishReason::kStop: return "stop";
    case FinishReason::kLength: return "length";
    case FinishReason::kCancelled: return "cancelled";
    case FinishReason::kError: return "error";
    default: return "length";
  }
}

namespace {
Status invalid(const std::string& msg) {
  return Status::Make(StatusCode::kInvalidArgument, msg);
}
Status internal(const std::string& msg) { return Status::Make(StatusCode::kInternal, msg); }
}  // namespace

Status RequestSpec::Validate(int64_t max_model_len, int64_t vocab_size) const {
  if (prompt_token_ids.empty()) return invalid("prompt has no tokens");
  if (max_new_tokens <= 0) return invalid("max_new_tokens must be > 0");
  const int64_t p = static_cast<int64_t>(prompt_token_ids.size());
  if (p > max_model_len) {
    return invalid("prompt_tokens " + std::to_string(p) + " exceeds max_context_length " +
                   std::to_string(max_model_len));
  }
  if (p + max_new_tokens > max_model_len) {
    return invalid("prompt_tokens " + std::to_string(p) + " + max_tokens " +
                   std::to_string(max_new_tokens) + " exceeds max_context_length " +
                   std::to_string(max_model_len));
  }
  for (int32_t id : prompt_token_ids) {
    if (id < 0 || (vocab_size > 0 && id >= static_cast<int32_t>(vocab_size))) {
      return invalid("prompt token id out of range: " + std::to_string(id));
    }
  }
  for (int32_t id : stop_token_ids) {
    if (id < 0 || (vocab_size > 0 && id >= static_cast<int32_t>(vocab_size))) {
      return invalid("stop token id out of range: " + std::to_string(id));
    }
  }
  return sampling.Validate();
}

Status SchedulerConfig::Validate() const {
  if (max_model_len <= 0 || max_active_sequences <= 0 || max_batched_tokens <= 0 ||
      max_queue_size <= 0 || prefill_chunk_tokens <= 0 || max_commands_per_tick <= 0 ||
      command_queue_capacity <= 0 || max_prefill_sequences_per_tick <= 0 || vocab_size <= 0) {
    return invalid("SchedulerConfig has a non-positive bound");
  }
  // Decode rows must never lock out prefill (continuous_batching.md §10).
  if (max_batched_tokens < max_active_sequences) {
    return invalid("max_batched_tokens " + std::to_string(max_batched_tokens) +
                   " cannot host max_active_sequences " + std::to_string(max_active_sequences));
  }
  if (prefill_chunk_tokens > max_batched_tokens) {
    return invalid("prefill_chunk_tokens exceeds max_batched_tokens");
  }
  return Status::Ok();
}

ContinuousScheduler::ContinuousScheduler(const SchedulerConfig& cfg, RowSampler* sampler)
    : cfg_(cfg), sampler_(sampler) {}

ContinuousScheduler::~ContinuousScheduler() = default;

bool ContinuousScheduler::ContainsStop(const std::vector<int32_t>& ids, int32_t token) {
  return std::find(ids.begin(), ids.end(), token) != ids.end();
}

// ---------------------------------------------------------------------------
// HTTP worker side: bounded, never blocks on the device
// ---------------------------------------------------------------------------

Status ContinuousScheduler::Submit(uint64_t request_id, RequestSpec spec) {
  Status st = spec.Validate(cfg_.max_model_len, cfg_.vocab_size);
  if (!st.ok()) {
    ++stats_.rejected_impossible;
    return st;
  }
  std::lock_guard<std::mutex> lock(cmd_mutex_);
  if (static_cast<int64_t>(commands_.size()) >= cfg_.command_queue_capacity) {
    ++stats_.rejected_command_queue_full;
    return Status::Make(StatusCode::kUnavailable, "command queue is full");
  }
  Command c;
  c.kind = Command::kSubmit;
  c.request_id = request_id;
  c.spec = std::make_shared<RequestSpec>(std::move(spec));
  commands_.push_back(std::move(c));
  ++stats_.submitted;
  return Status::Ok();
}

Status ContinuousScheduler::Cancel(uint64_t request_id) {
  std::lock_guard<std::mutex> lock(cmd_mutex_);
  if (static_cast<int64_t>(commands_.size()) >= cfg_.command_queue_capacity) {
    return Status::Make(StatusCode::kUnavailable, "command queue is full");
  }
  Command c;
  c.kind = Command::kCancel;
  c.request_id = request_id;
  commands_.push_back(std::move(c));
  return Status::Ok();
}

SequenceState* ContinuousScheduler::FindByRequest(uint64_t request_id) {
  const auto it = by_request_.find(request_id);
  return it == by_request_.end() ? nullptr : it->second;
}

// ---------------------------------------------------------------------------
// Owner-thread state pool
// ---------------------------------------------------------------------------

void ContinuousScheduler::Compact() {
  retired_.clear();
  if (all_.size() < 128) return;
  std::vector<std::unique_ptr<SequenceState>> kept;
  kept.reserve(all_.size());
  for (std::unique_ptr<SequenceState>& up : all_) {
    if (!up) continue;
    up->owner_slot = kept.size();
    kept.push_back(std::move(up));
  }
  all_.swap(kept);
}

void ContinuousScheduler::Retire(SequenceState* s) {
  if (s == nullptr) return;
  by_request_.erase(s->request_id);
  by_sequence_.erase(s->sequence_id);
  if (s->owner_slot < all_.size() && all_[s->owner_slot]) {
    retired_.push_back(std::move(all_[s->owner_slot]));
  }
}

void ContinuousScheduler::PublishTerminal(SequenceState* s, std::vector<EngineEvent>* events) {
  if (s == nullptr || s->terminal_published) return;
  s->terminal_published = true;
  TerminalEvent ev;
  ev.request_id = s->request_id;
  ev.reason = s->finish_reason;
  ev.ok = (s->finish_reason == FinishReason::kEos || s->finish_reason == FinishReason::kStop ||
           s->finish_reason == FinishReason::kLength);
  ev.error = s->error_message;
  ev.status = s->terminal_status;
  ev.prompt_tokens = s->prompt_length();
  ev.completion_tokens = static_cast<int64_t>(s->generated_tokens.size());
  if (events != nullptr) events->push_back(ev);
  switch (s->state) {
    case RequestState::kFinished: ++stats_.finished; break;
    case RequestState::kCancelled: ++stats_.cancelled; break;
    case RequestState::kFailed: ++stats_.failed; break;
    default: break;
  }
}

void ContinuousScheduler::TerminateActive(SequenceState* s, FinishReason reason,
                                          const std::string& msg) {
  if (s == nullptr || s->terminal()) return;
  s->state = (reason == FinishReason::kCancelled)
                 ? RequestState::kCancelled
                 : (reason == FinishReason::kError ? RequestState::kFailed
                                                   : RequestState::kFinished);
  s->finish_reason = reason;
  s->error_message = msg;
  const auto it = std::find(active_.begin(), active_.end(), s);
  if (it != active_.end()) active_.erase(it);
  reclaim_.push_back(s);
}

void ContinuousScheduler::ApplyPendingEnds(std::vector<PendingEnd>* ends) {
  for (const PendingEnd& pe : *ends) {
    TerminateActive(pe.state, pe.reason, pe.message);
  }
  ends->clear();
}

void ContinuousScheduler::TerminateQueued(SequenceState* s, FinishReason reason,
                                          const std::string& msg, StatusCode status) {
  if (s == nullptr || s->terminal()) return;
  s->state = (reason == FinishReason::kCancelled)
                 ? RequestState::kCancelled
                 : (reason == FinishReason::kError ? RequestState::kFailed
                                                   : RequestState::kFinished);
  s->finish_reason = reason;
  s->error_message = msg;
  s->terminal_status = status;
  const auto it = std::find(waiting_.begin(), waiting_.end(), s);
  if (it != waiting_.end()) waiting_.erase(it);
  reclaim_.push_back(s);
}

// ---------------------------------------------------------------------------
// Tick stages
// ---------------------------------------------------------------------------

void ContinuousScheduler::DrainCommands(std::vector<EngineEvent>* events) {
  std::deque<Command> batch;
  {
    std::lock_guard<std::mutex> lock(cmd_mutex_);
    const size_t n =
        std::min<size_t>(commands_.size(), static_cast<size_t>(cfg_.max_commands_per_tick));
    for (size_t i = 0; i < n; ++i) {
      batch.push_back(std::move(commands_.front()));
      commands_.pop_front();
    }
  }
  for (Command& c : batch) {
    if (c.kind == Command::kCancel) {
      SequenceState* s = FindByRequest(c.request_id);
      if (s == nullptr || s->terminal()) continue;
      // Never release KV here: an in-flight step may still be reading it.
      s->cancel_pending = true;
      continue;
    }
    if (c.spec == nullptr) continue;
    if (FindByRequest(c.request_id) != nullptr) continue;  // duplicate submit: ignore
    auto owned = std::make_unique<SequenceState>();
    owned->request_id = c.request_id;
    owned->sequence_id = static_cast<SequenceId>(c.request_id);
    owned->state = RequestState::kQueued;
    owned->spec = *c.spec;
    owned->queued_at = std::chrono::steady_clock::now();
    SequenceState* raw = owned.get();
    raw->owner_slot = all_.size();
    all_.push_back(std::move(owned));
    by_request_.emplace(raw->request_id, raw);
    by_sequence_.emplace(raw->sequence_id, raw);
    if (static_cast<int64_t>(waiting_.size()) >= cfg_.max_queue_size) {
      ++stats_.rejected_waiting_queue_full;
      // Backpressure: kUnavailable makes the HTTP layer answer 503 +
      // Retry-After (the OpenAI-compatible overloaded signal) instead of a
      // generic 500 for this async rejection.
      TerminateQueued(raw, FinishReason::kError, "waiting queue is full",
                      StatusCode::kUnavailable);
      continue;
    }
    waiting_.push_back(raw);
  }
}

void ContinuousScheduler::ApplyIdleCancellations(std::vector<EngineEvent>* events) {
  (void)events;
  for (size_t i = waiting_.size(); i-- > 0;) {
    SequenceState* s = waiting_[i];
    if (!s->cancel_pending) continue;
    TerminateQueued(s, FinishReason::kCancelled, "");
  }
}

void ContinuousScheduler::ExpireQueueTimeouts(std::vector<EngineEvent>* events) {
  (void)events;
  if (cfg_.queue_timeout_ms <= 0) return;
  const auto now = std::chrono::steady_clock::now();
  for (size_t i = waiting_.size(); i-- > 0;) {
    SequenceState* s = waiting_[i];
    const auto waited =
        std::chrono::duration_cast<std::chrono::milliseconds>(now - s->queued_at).count();
    if (waited < cfg_.queue_timeout_ms) continue;
    ++stats_.queue_timeouts;
    TerminateQueued(s, FinishReason::kError,
                    "request waited longer than queue_timeout_ms (" +
                        std::to_string(cfg_.queue_timeout_ms) + " ms)",
                    StatusCode::kUnavailable);
  }
}

void ContinuousScheduler::ReclaimTerminal(PagedKvCache& kv, std::vector<EngineEvent>* events) {
  if (reclaim_.empty()) return;
  for (SequenceState* s : reclaim_) {
    if (s->kv_attached) {
      SequenceKvView view;
      Status st = kv.ViewSequence(s->sequence_id, &view);
      if (st.ok()) {
        st = kv.ReleaseSequence(view);
        if (!st.ok()) {
          log_warn("KV release failed for sequence " + std::to_string(s->sequence_id) + ": " +
                   st.to_string());
        }
      } else if (kv.Exists(s->sequence_id)) {
        log_warn("KV view failed for sequence " + std::to_string(s->sequence_id) + ": " +
                 st.to_string());
      }
      s->kv_attached = false;
    }
    PublishTerminal(s, events);
    Retire(s);
  }
  reclaim_.clear();
}

// ---------------------------------------------------------------------------
// BuildNext: the paged_continuous_state_machine tick order
// ---------------------------------------------------------------------------

Status ContinuousScheduler::BuildNext(PagedKvCache& kv, StepPlan* plan,
                                     std::vector<EngineEvent>* events) {
  if (plan == nullptr) return invalid("BuildNext needs an output StepPlan");
  if (events == nullptr) return invalid("BuildNext needs an event sink");
  if (has_in_flight_plan_) return internal("BuildNext called while a plan is still in flight");
  Compact();
  // Queued cancels, queue timeouts and blocks reclaimed from the previous tick
  // publish their terminal events through the same channel path.

  plan->rows.clear();
  plan->plan_id = next_plan_id_;
  plan->scheduled_tokens = 0;
  plan->decode_rows = 0;
  plan->prefill_rows = 0;

  DrainCommands(events);
  ApplyIdleCancellations(events);
  ExpireQueueTimeouts(events);
  ReclaimTerminal(kv, events);

  int64_t token_budget = cfg_.max_batched_tokens;
  std::vector<PendingEnd> ends;

  // ---- 1. cancellations of active sequences (never touch in-flight KV) -----
  for (SequenceState* s : active_) {
    if (s->cancel_pending && !s->in_flight) {
      ends.push_back(PendingEnd{s, FinishReason::kCancelled, ""});
    }
  }
  ApplyPendingEnds(&ends);
  ReclaimTerminal(kv, events);

  // ---- 2. decode rows: one token each, round-robin over a STABLE snapshot ---
  active_snapshot_.assign(active_.begin(), active_.end());
  const size_t n_active = active_snapshot_.size();
  size_t decode_served = 0;
  for (size_t k = 0; k < n_active; ++k) {
    const size_t i = (decode_cursor_ + k) % n_active;
    SequenceState* s = active_snapshot_[i];
    if (s->state != RequestState::kDecoding) continue;
    if (token_budget < 1) {
      ++stats_.waiting_for_token_budget;
      break;
    }
    int64_t committed = 0;
    Status st = kv.CommittedTokens(s->sequence_id, &committed);
    if (!st.ok()) {
      ends.push_back(PendingEnd{s, FinishReason::kError, "KV view lost: " + st.message});
      continue;
    }
    if (s->generated_tokens.empty()) {
      ends.push_back(
          PendingEnd{s, FinishReason::kError, "decode row has no previously sampled token"});
      continue;
    }
    if (committed + 1 > cfg_.max_model_len) {
      ends.push_back(PendingEnd{s, FinishReason::kLength, ""});
      continue;
    }
    s->decode_input = s->generated_tokens.back();
    ScheduledSequence row;
    row.sequence_id = s->sequence_id;
    row.kind = StepKind::kDecode;
    row.input_token_ids = TokenRange{&s->decode_input, 1};
    row.start_position = committed;
    row.past_length = committed;
    row.samples_token = true;
    row.sequence_generation = s->step_generation;
    row.sampling = s->spec.sampling;
    plan->rows.push_back(row);
    plan->scheduled_tokens += 1;
    plan->decode_rows += 1;
    --token_budget;
    ++decode_served;
  }
  if (n_active > 0) decode_cursor_ = (decode_cursor_ + decode_served + 1) % n_active;
  ApplyPendingEnds(&ends);
  ReclaimTerminal(kv, events);

  // ---- 3. continuing prefill chunks, round-robin over a STABLE snapshot -----
  int64_t prefill_rows_this_tick = 0;
  active_snapshot_.assign(active_.begin(), active_.end());
  const size_t n_active2 = active_snapshot_.size();
  // The round-robin start is captured ONCE: mutating prefill_cursor_ inside the
  // loop would recompute the index from the new cursor and could visit the same
  // sequence twice in one plan.
  const size_t prefill_start = n_active2 > 0 ? (prefill_cursor_ % n_active2) : 0;
  size_t last_prefill_index = 0;
  bool scheduled_any_prefill = false;
  for (size_t k = 0;
       k < n_active2 && prefill_rows_this_tick < cfg_.max_prefill_sequences_per_tick; ++k) {
    const size_t i = (prefill_start + k) % n_active2;
    SequenceState* s = active_snapshot_[i];
    if (s->state != RequestState::kPrefilling) continue;
    const int64_t remaining = s->prompt_length() - s->prefill_cursor;
    if (remaining <= 0) continue;
    int64_t chunk = std::min(remaining, cfg_.prefill_chunk_tokens);
    chunk = std::min(chunk, token_budget);
    if (chunk <= 0) {
      ++stats_.waiting_for_token_budget;
      break;
    }
    int64_t committed = 0;
    Status st = kv.CommittedTokens(s->sequence_id, &committed);
    if (!st.ok()) {
      ends.push_back(PendingEnd{s, FinishReason::kError, "KV view lost: " + st.message});
      continue;
    }
    if (committed != s->prefill_cursor) {
      ends.push_back(PendingEnd{s, FinishReason::kError,
                                "prefill_cursor disagrees with the KV committed length"});
      continue;
    }
    ScheduledSequence row;
    row.sequence_id = s->sequence_id;
    row.kind = StepKind::kPrefill;
    row.input_token_ids =
        TokenRange{s->spec.prompt_token_ids.data() + s->prefill_cursor, static_cast<size_t>(chunk)};
    row.start_position = committed;
    row.past_length = committed;
    row.samples_token = (s->prefill_cursor + chunk == s->prompt_length());
    row.sequence_generation = s->step_generation;
    row.sampling = s->spec.sampling;
    plan->rows.push_back(row);
    plan->scheduled_tokens += chunk;
    plan->prefill_rows += 1;
    token_budget -= chunk;
    ++prefill_rows_this_tick;
    last_prefill_index = i;
    scheduled_any_prefill = true;
  }
  if (scheduled_any_prefill && n_active2 > 0) {
    prefill_cursor_ = (last_prefill_index + 1) % n_active2;
  } else if (n_active2 > 0) {
    prefill_cursor_ = prefill_start;
  }
  ApplyPendingEnds(&ends);
  ReclaimTerminal(kv, events);

  // ---- 4. admission of queued requests -------------------------------------
  std::vector<SequenceState*> candidates;
  std::vector<int64_t> candidate_chunks;
  std::vector<SequenceReservationRequest> reservations;
  while (!waiting_.empty() &&
         static_cast<int64_t>(active_.size() + candidates.size()) < cfg_.max_active_sequences &&
         token_budget >= 1 && prefill_rows_this_tick < cfg_.max_prefill_sequences_per_tick) {
    SequenceState* s = waiting_.front();
    if (s->state != RequestState::kQueued ||
        std::find(active_.begin(), active_.end(), s) != active_.end() ||
        std::find(candidates.begin(), candidates.end(), s) != candidates.end()) {
      // Defensive: a waiting entry must be a fresh kQueued state.  Dropping it
      // here keeps one bad bookkeeping edge from duplicating a packed row.
      waiting_.pop_front();
      log_error(std::string("dropping a malformed waiting entry: request=") +
                std::to_string(s->request_id) + " state=" + request_state_name(s->state));
      ends.push_back(PendingEnd{s, FinishReason::kError, "malformed waiting queue entry"});
      ApplyPendingEnds(&ends);
      continue;
    }
    if (s->cancel_pending) {
      waiting_.pop_front();
      ends.push_back(PendingEnd{s, FinishReason::kCancelled, ""});
      ApplyPendingEnds(&ends);
      continue;
    }
    const int64_t need_tokens = s->prompt_length() + s->spec.max_new_tokens;
    if (need_tokens > cfg_.max_model_len) {
      // Impossible request: reject immediately instead of queueing it forever.
      waiting_.pop_front();
      ++stats_.rejected_impossible;
      ends.push_back(
          PendingEnd{s, FinishReason::kError, "prompt + max_tokens can never fit the context"});
      ApplyPendingEnds(&ends);
      continue;
    }
    int64_t chunk = std::min(s->prompt_length(), cfg_.prefill_chunk_tokens);
    chunk = std::min(chunk, token_budget);
    if (chunk <= 0) {
      ++stats_.waiting_for_token_budget;
      break;
    }
    int64_t blocks_needed = 0;
    Status st = kv.NeededBlocks(s->sequence_id, need_tokens, &blocks_needed);
    if (!st.ok()) {
      waiting_.pop_front();
      ends.push_back(PendingEnd{s, FinishReason::kError, st.message});
      ApplyPendingEnds(&ends);
      continue;
    }
    if (blocks_needed > static_cast<int64_t>(kv.free_blocks())) {
      ++stats_.waiting_for_kv_blocks;
      break;  // stay queued; the bounded queue plus queue_timeout_ms guarantee progress
    }
    waiting_.pop_front();
    candidates.push_back(s);
    candidate_chunks.push_back(chunk);
    reservations.push_back(SequenceReservationRequest{s->sequence_id, need_tokens});
    token_budget -= chunk;
    ++prefill_rows_this_tick;
  }
  ReclaimTerminal(kv, events);

  // ---- 5. ONE capacity transaction for every newly admitted row -------------
  if (!reservations.empty()) {
    KvReservationBatch batch;
    Status st = kv.ReserveBatch(reservations, &batch);
    if (!st.ok()) {
      // A failed ReserveBatch changed nothing; roll back defensively so the
      // transaction is provably all-or-nothing, then retry with the first
      // candidate alone so one greedy request cannot block the others.
      (void)kv.RollbackBatch(std::move(batch));
      ++stats_.rollbacks;
      if (reservations.size() > 1) {
        std::vector<SequenceReservationRequest> first{reservations.front()};
        batch = KvReservationBatch();
        st = kv.ReserveBatch(first, &batch);
        if (st.ok()) {
          for (size_t i = candidates.size(); i-- > 1;) {
            waiting_.push_front(candidates[i]);
            token_budget += candidate_chunks[i];
            --prefill_rows_this_tick;
          }
          candidates.resize(1);
          candidate_chunks.resize(1);
        }
      }
      if (!st.ok()) {
        (void)kv.RollbackBatch(std::move(batch));
        ++stats_.waiting_for_kv_blocks;
        for (size_t i = candidates.size(); i-- > 0;) {
          waiting_.push_front(candidates[i]);
        }
        candidates.clear();
        candidate_chunks.clear();
      }
    }
    if (!candidates.empty()) {
      Status cst = kv.CommitBatch(std::move(batch));
      if (!cst.ok()) return cst;
      for (size_t i = 0; i < candidates.size(); ++i) {
        SequenceState* s = candidates[i];
        if (std::find(active_.begin(), active_.end(), s) != active_.end()) {
          log_error("refusing to admit sequence " + std::to_string(s->sequence_id) + " twice");
          continue;
        }
        s->kv_attached = true;
        s->state = RequestState::kPrefilling;
        active_.push_back(s);
        ++stats_.admitted;
        // Iteration-11 C3: record the admission latency of a request that was
        // ACTUALLY admitted (submit -> first scheduled tick), into the fixed
        // owner-thread ring.  No allocation, no lock, one modulo.
        {
          const uint64_t wait_us = static_cast<uint64_t>(
              std::chrono::duration_cast<std::chrono::microseconds>(
                  std::chrono::steady_clock::now() - s->queued_at)
                  .count());
          // Iteration-13 W8 (review Issue #2): store the slot first, then publish
          // the count, so a concurrent Stats() reader can never observe a count
          // that includes a slot it has not seen written.
          const size_t seq = admit_wait_n_.load(std::memory_order_relaxed);
          admit_wait_us_[seq % kAdmitWaitRing].store(wait_us, std::memory_order_relaxed);
          admit_wait_n_.store(seq + 1, std::memory_order_relaxed);
        }
        const int64_t chunk = candidate_chunks[i];
        ScheduledSequence row;
        row.sequence_id = s->sequence_id;
        row.kind = StepKind::kPrefill;
        row.input_token_ids = TokenRange{s->spec.prompt_token_ids.data(), static_cast<size_t>(chunk)};
        row.start_position = 0;
        row.past_length = 0;
        row.samples_token = (chunk == s->prompt_length());
        row.sequence_generation = s->step_generation;
        row.sampling = s->spec.sampling;
        plan->rows.push_back(row);
        plan->scheduled_tokens += chunk;
        plan->prefill_rows += 1;
      }
    }
  }

  // ---- 6. freeze the plan ---------------------------------------------------
  if (plan->rows.empty()) {
    ++stats_.empty_ticks;
    return Status::Ok();
  }
  {
    std::unordered_set<SequenceId> planned;
    for (ScheduledSequence& row : plan->rows) {
      const auto it = by_sequence_.find(row.sequence_id);
      if (it == by_sequence_.end()) return internal("frozen plan references an unknown sequence");
      SequenceState* s = it->second;
      if (s->in_flight) {
        std::string dump = "sequence " + std::to_string(row.sequence_id) +
                           " was still in flight (state=" + request_state_name(s->state) +
                           ", request=" + std::to_string(s->request_id) +
                           ", gen=" + std::to_string(s->step_generation) +
                           ", cursor=" + std::to_string(s->prefill_cursor) +
                           ", generated=" + std::to_string(s->generated_tokens.size()) +
                           ", last_plan=" + std::to_string(last_plan_id_) + ", this_plan=" +
                           std::to_string(plan->plan_id) + ", rows=[";
        for (const ScheduledSequence& rr : plan->rows) {
          dump += std::to_string(rr.sequence_id) +
                  (rr.kind == StepKind::kDecode ? "D" : "P") +
                  "q" + std::to_string(rr.q_len()) + " ";
        }
        dump += "] active=" + std::to_string(active_.size()) +
                " waiting=" + std::to_string(waiting_.size());
        return internal(dump);
      }
      if (!planned.insert(row.sequence_id).second) {
        return internal("sequence " + std::to_string(row.sequence_id) +
                        " appears twice in one StepPlan");
      }
      s->in_flight = true;
    }
  }
  last_plan_id_ = plan->plan_id;
  ++next_plan_id_;
  has_in_flight_plan_ = true;
  return Status::Ok();
}

// ---------------------------------------------------------------------------
// Apply / FailTick
// ---------------------------------------------------------------------------

Status ContinuousScheduler::Apply(const StepPlan& plan, const ForwardResult& result,
                                  PagedKvCache& kv, std::vector<EngineEvent>* events) {
  if (events == nullptr) return invalid("Apply needs an event sink");
  if (!has_in_flight_plan_ || plan.plan_id != last_plan_id_) {
    return internal("Apply for a plan that is not in flight");
  }
  has_in_flight_plan_ = false;

  ++stats_.model_batch_calls;
  stats_.max_batch_sequences =
      std::max<int64_t>(stats_.max_batch_sequences, static_cast<int64_t>(plan.rows.size()));
  stats_.max_batch_tokens = std::max(stats_.max_batch_tokens, plan.scheduled_tokens);
  stats_.scheduled_tokens += plan.scheduled_tokens;
  if (plan.decode_rows > 0) ++stats_.decode_batch_calls;
  if (plan.prefill_rows > 0) ++stats_.prefill_batch_calls;
  if (plan.decode_rows > 0 && plan.prefill_rows > 0) ++stats_.mixed_ticks;

  // 1. atomic logical advance for the WHOLE batch (never per row).
  std::vector<SequenceAdvance> advances;
  advances.reserve(plan.rows.size());
  for (const ScheduledSequence& row : plan.rows) {
    advances.push_back(SequenceAdvance{row.sequence_id, row.q_len()});
  }
  Status st = kv.AdvanceBatch(advances);
  if (!st.ok()) return FailTick(plan, st, kv, events);

  // 2. stable row order: sample, stop-check, publish.
  for (size_t i = 0; i < plan.rows.size(); ++i) {
    const ScheduledSequence& row = plan.rows[i];
    const auto it = by_sequence_.find(row.sequence_id);
    if (it == by_sequence_.end()) continue;
    SequenceState* s = it->second;
    s->in_flight = false;
    ++s->step_generation;
    if (row.kind == StepKind::kPrefill) s->prefill_cursor += row.q_len();
    if (row.sequence_generation + 1 != s->step_generation) {
      TerminateActive(s, FinishReason::kError, "stale plan row applied twice");
      continue;
    }
    if (s->cancel_pending) {
      TerminateActive(s, FinishReason::kCancelled, "");
      continue;
    }
    if (!row.samples_token) continue;  // continuing prefill chunk: no output yet

    const int32_t slot = (i < result.sample_slot_of_row.size())
                             ? result.sample_slot_of_row[i]
                             : static_cast<int32_t>(-1);
    int32_t token = -1;
    std::string serr;
    if (i < result.greedy_ids.size() && result.greedy_ids[i] >= 0) {
      token = result.greedy_ids[i];
    } else {
      if (slot < 0 || slot >= result.sample_rows() || result.logits.empty()) {
        TerminateActive(s, FinishReason::kError,
                        "forward produced no logits row for this sequence");
        continue;
      }
      const float* row_logits =
          result.logits.data() + static_cast<size_t>(slot) * static_cast<size_t>(cfg_.vocab_size);
      token = sampler_->SampleRow(row_logits, cfg_.vocab_size, s->spec.sampling,
                                  s->rng_counter, &serr);
    }
    if (token < 0) {
      TerminateActive(s, FinishReason::kError, serr.empty() ? "sampling failed" : serr);
      continue;
    }
    ++s->rng_counter;

    if (ContainsStop(s->spec.stop_token_ids, token)) {
      const FinishReason reason =
          (cfg_.eos_token_id >= 0 && token == cfg_.eos_token_id) ? FinishReason::kEos
                                                                 : FinishReason::kStop;
      TerminateActive(s, reason, "");
      continue;
    }
    s->generated_tokens.push_back(token);
    events->push_back(TokenEvent{s->request_id, token,
                                 static_cast<int64_t>(s->generated_tokens.size()) - 1});
    if (static_cast<int64_t>(s->generated_tokens.size()) >= s->spec.max_new_tokens) {
      TerminateActive(s, FinishReason::kLength, "");
      continue;
    }
    s->state = RequestState::kDecoding;
    s->decode_input = token;
  }

  // 3. reclaim terminal sequences.  Forward already synchronised the stream, so
  //    no kernel can still be reading these blocks.
  ReclaimTerminal(kv, events);
  return CheckInvariants();
}

Status ContinuousScheduler::FailTick(const StepPlan& plan, const Status& cause, PagedKvCache& kv,
                                     std::vector<EngineEvent>* events) {
  has_in_flight_plan_ = false;
  ++stats_.rollbacks;
  log_warn(std::string("tick failed, rolling the whole batch back: ") + cause.to_string());
  for (const ScheduledSequence& row : plan.rows) {
    const auto it = by_sequence_.find(row.sequence_id);
    if (it == by_sequence_.end()) continue;
    SequenceState* s = it->second;
    s->in_flight = false;
    if (s->terminal()) continue;
    TerminateActive(s, FinishReason::kError, "tick failed: " + cause.to_string());
  }
  ReclaimTerminal(kv, events);
  return Status::Ok();
}

void ContinuousScheduler::CancelAll(PagedKvCache& kv, std::vector<EngineEvent>* events) {
  has_in_flight_plan_ = false;
  for (size_t i = waiting_.size(); i-- > 0;) {
    TerminateQueued(waiting_[i], FinishReason::kCancelled, "server shutting down");
  }
  for (size_t i = active_.size(); i-- > 0;) {
    SequenceState* s = active_[i];
    s->in_flight = false;
    TerminateActive(s, FinishReason::kCancelled, "server shutting down");
  }
  ReclaimTerminal(kv, events);
  waiting_.clear();
  active_.clear();
}

// ---------------------------------------------------------------------------
// Queries
// ---------------------------------------------------------------------------

bool ContinuousScheduler::HasWork() const {
  if (!waiting_.empty() || !active_.empty() || !reclaim_.empty()) return true;
  std::lock_guard<std::mutex> lock(cmd_mutex_);
  return !commands_.empty();
}

bool ContinuousScheduler::HasDeadline() const { return !waiting_.empty(); }

SchedulerStats ContinuousScheduler::Stats() const {
  SchedulerStats out = stats_;
  // Iteration-11 C3: admission-latency percentiles.  Stats() is called from an
  // HTTP thread only at GET /v1/models (never per tick), so the sorted copy is
  // off the hot path.
  // Iteration-13 W8 (review Issue #2): the ring is NOT owner-thread-only -- this
  // function reads it from an HTTP thread -- so the snapshot is taken with
  // relaxed atomic loads and bounded by the atomically published count.  A torn
  // or stale sample can only perturb a metric, never a scheduling decision.
  {
    const size_t published = admit_wait_n_.load(std::memory_order_relaxed);
    const size_t n = published < kAdmitWaitRing ? published : kAdmitWaitRing;
    out.queue_wait_samples = static_cast<int64_t>(n);
    if (n > 0) {
      std::vector<uint64_t> sorted;
      sorted.reserve(n);
      for (size_t i = 0; i < n; ++i) {
        sorted.push_back(admit_wait_us_[i].load(std::memory_order_relaxed));
      }
      std::sort(sorted.begin(), sorted.end());
      const auto pct = [&sorted](double p) {
        size_t idx = static_cast<size_t>(p * static_cast<double>(sorted.size() - 1) + 0.5);
        if (idx >= sorted.size()) idx = sorted.size() - 1;
        return static_cast<double>(sorted[idx]) / 1000.0;
      };
      out.queue_wait_ms_p50 = pct(0.50);
      out.queue_wait_ms_p99 = pct(0.99);
    }
  }
  out.queued = static_cast<int64_t>(waiting_.size());
  out.in_flight = 0;
  out.active_prefill = 0;
  out.active_decode = 0;
  for (const SequenceState* s : active_) {
    if (s->in_flight) ++out.in_flight;
    if (s->state == RequestState::kPrefilling) {
      ++out.active_prefill;
    } else if (s->state == RequestState::kDecoding) {
      ++out.active_decode;
    }
  }
  return out;
}

Status ContinuousScheduler::CheckInvariants() const {
  if (by_request_.size() != by_sequence_.size()) {
    return internal("request and sequence indexes disagree");
  }
  for (const auto& kv : by_request_) {
    if (kv.second == nullptr) return internal("null state in the request index");
    if (kv.second->request_id != kv.first) return internal("request index key mismatch");
  }
  for (const SequenceState* s : active_) {
    if (s == nullptr) return internal("null state in the active set");
    if (s->terminal()) return internal("a terminal sequence is still active");
    if (!s->kv_attached) return internal("an active sequence holds no KV reservation");
  }
  for (const SequenceState* s : waiting_) {
    if (s == nullptr) return internal("null state in the waiting queue");
    if (s->state != RequestState::kQueued) return internal("a non-queued state is waiting");
    if (s->kv_attached) return internal("a queued sequence holds KV capacity");
  }
  if (has_in_flight_plan_) {
    int64_t in_flight = 0;
    for (const SequenceState* s : active_) {
      if (s->in_flight) ++in_flight;
    }
    if (in_flight == 0) return internal("an in-flight plan covers no active sequence");
  }
  return Status::Ok();
}

}  // namespace metainfer
