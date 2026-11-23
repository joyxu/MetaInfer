#include "metainfer/inference_service.hpp"

#include <pthread.h>
#include <sched.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <vector>

#include "metainfer/ascend_device.hpp"

namespace metainfer {

namespace {

// Reads the online CPU list ("/sys/devices/system/cpu/online", e.g. "0-39").
std::string& http_cpuset_ref() {
  static std::string value = "<unset>";
  return value;
}

std::vector<int> detail_online_cpus() {
  std::vector<int> cpus;
  std::ifstream in("/sys/devices/system/cpu/online");
  std::string line;
  if (in.is_open() && std::getline(in, line)) {
    std::stringstream ss(line);
    std::string item;
    while (std::getline(ss, item, ',')) {
      const size_t dash = item.find('-');
      if (dash == std::string::npos) {
        cpus.push_back(std::atoi(item.c_str()));
      } else {
        const int lo = std::atoi(item.substr(0, dash).c_str());
        const int hi = std::atoi(item.substr(dash + 1).c_str());
        for (int c = lo; c <= hi; ++c) cpus.push_back(c);
      }
    }
  }
  if (cpus.empty()) {
    const long n = static_cast<long>(sysconf(_SC_NPROCESSORS_ONLN));
    for (long c = 0; c < n; ++c) cpus.push_back(static_cast<int>(c));
  }
  return cpus;
}

// Parses "38-39" or "38,39" into a sorted unique CPU list.
std::vector<int> parse_cpuset(const std::string& spec) {
  std::vector<int> cpus;
  std::stringstream ss(spec);
  std::string item;
  while (std::getline(ss, item, ',')) {
    while (!item.empty() && (item.front() == ' ' || item.front() == '\t')) item.erase(item.begin());
    if (item.empty()) continue;
    const size_t dash = item.find('-');
    if (dash == std::string::npos) {
      cpus.push_back(std::atoi(item.c_str()));
    } else {
      const int lo = std::atoi(item.substr(0, dash).c_str());
      const int hi = std::atoi(item.substr(dash + 1).c_str());
      for (int c = lo; c <= hi; ++c) cpus.push_back(c);
    }
  }
  std::sort(cpus.begin(), cpus.end());
  cpus.erase(std::unique(cpus.begin(), cpus.end()), cpus.end());
  return cpus;
}

}  // namespace

std::string format_cpu_list(const std::vector<int>& cpus) {
  std::string out;
  for (size_t i = 0; i < cpus.size(); ++i) {
    if (i != 0) out += ",";
    out += std::to_string(cpus[i]);
  }
  return out;
}

void set_http_cpuset_string(const std::string& cpus) { http_cpuset_ref() = cpus; }
const std::string& http_cpuset_string() { return http_cpuset_ref(); }

std::vector<int> complement_cpus(const std::vector<int>& owner) {
  std::vector<int> out;
  const std::vector<int> online = detail_online_cpus();
  for (int c : online) {
    if (std::find(owner.begin(), owner.end(), c) == owner.end()) out.push_back(c);
  }
  return out;
}

std::vector<int> default_owner_cpus(const std::string& spec, const char** source) {
  std::vector<int> online = detail_online_cpus();
  if (!spec.empty()) {
    std::vector<int> want = parse_cpuset(spec);
    // Only keep CPUs that are actually online, so a stale env value degrades to
    // the default instead of failing the pin.
    std::vector<int> valid;
    for (int c : want) {
      if (std::find(online.begin(), online.end(), c) != online.end()) valid.push_back(c);
    }
    if (!valid.empty()) {
      if (source != nullptr) *source = "env";
      return valid;
    }
  }
  // Default: the LAST TWO online CPUs.  Co-tenants on this box (and the
  // kernel's own work queues) overwhelmingly land on the low-numbered cores,
  // so the tail of the online set is the quietest place for the one thread that
  // must never be preempted mid-dispatch.
  std::vector<int> tail;
  const size_t n = online.size();
  if (n >= 2) {
    tail.push_back(online[n - 2]);
    tail.push_back(online[n - 1]);
  } else if (n == 1) {
    tail.push_back(online[0]);
  }
  if (source != nullptr) *source = "default_last_two";
  return tail;
}

bool apply_cpuset_to_current_thread(const std::vector<int>& cpus) {
  if (cpus.empty()) return false;
  cpu_set_t set;
  CPU_ZERO(&set);
  for (int c : cpus) {
    if (c >= 0 && c < CPU_SETSIZE) CPU_SET(c, &set);
  }
  return pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &set) == 0;
}

InferenceService::~InferenceService() {
  Status st = Shutdown();
  if (!st.ok()) log_warn("InferenceService shutdown reported: " + st.to_string());
}

bool InferenceService::Start(PagedKvCache* kv, ContinuousScheduler* scheduler,
                             Qwen3BatchRuntime* runtime, BatchAssembler* assembler,
                             std::string* err) {
  if (running_.load()) return set_error(err, "InferenceService is already running");
  if (kv == nullptr || scheduler == nullptr || runtime == nullptr || assembler == nullptr) {
    return set_error(err, "InferenceService::Start needs every collaborator");
  }
  kv_ = kv;
  scheduler_ = scheduler;
  runtime_ = runtime;
  assembler_ = assembler;
  launch_base_.store(AscendDevice::instance().launch_count(), std::memory_order_relaxed);
  // Iteration-10 W0.2: window the per-op-family histogram AND the model-call
  // counters at the same point, so one-shot start-up probes, the child-op
  // probes and the shape warm-up are excluded from every reported average.
  AscendDevice::instance().launch_hist_snapshot(launch_hist_base_);
  sub_batch_base_ = runtime_->sub_batch_call_count();
  rows_base_ = runtime_->rows_executed_total();
  mixed_base_ = runtime_->mixed_forward_count();
  // Iteration-11 C3: the forward-phase split and the packed-rows histogram are
  // windowed at the SAME point, so start-up probes, the child-op probes and
  // warm_shapes() are excluded from every reported average by construction.
  dispatch_us_base_ = runtime_->dispatch_us_total();
  sync_wait_us_base_ = runtime_->sync_wait_us_total();
  // Iteration-13 A1-lite: window the attribution counters at the SAME point.
  sync_stream_us_base_ = runtime_->sync_stream_us_total();
  d2h_us_base_ = runtime_->d2h_us_total();
  sample_host_us_base_ = runtime_->sample_host_us_total();
  prepare_ns_base_ = AscendDevice::instance().prepare_ns_total();
  submit_ns_base_ = AscendDevice::instance().submit_ns_total();
  for (size_t i = 0; i < kRowsHistBuckets; ++i) {
    rows_hist_base_[i] = batch_rows_hist_[i].load(std::memory_order_relaxed);
  }
  rows_hist_sum_base_ = rows_hist_sum_.load(std::memory_order_relaxed);
  stopping_.store(false);
  failed_.store(false);
  running_.store(true);
  worker_ = std::thread([this] { WorkerLoop(); });
  return true;
}

Status InferenceService::Shutdown() {
  std::lock_guard<std::mutex> shutdown_lock(shutdown_mutex_);
  if (!running_.exchange(false)) return Status::Ok();
  stopping_.store(true);
  wake_cv_.notify_all();
  if (worker_.joinable()) worker_.join();
  log_info("scheduler thread joined");

  // Anything the worker did not reach (submitted between the last drain and the
  // stop) still needs exactly one terminal event.
  FailAllOutstanding("server shutting down");

  std::string err;
  if (AscendDevice::instance().ready()) {
    if (!AscendDevice::instance().synchronize(&err)) {
      log_warn(std::string("stream sync during shutdown failed: ") + err);
    }
  }
  if (kv_ != nullptr) kv_->ReleaseAll();
  return Status::Ok();
}

Status InferenceService::Submit(uint64_t request_id, RequestSpec spec,
                                std::shared_ptr<RequestChannel>* out) {
  if (out == nullptr) return Status::Make(StatusCode::kInvalidArgument, "Submit needs a channel");
  if (!running_.load() || stopping_.load()) {
    return Status::Make(StatusCode::kUnavailable, "inference service is not accepting requests");
  }
  if (failed_.load()) {
    return Status::Make(StatusCode::kUnavailable, "inference service entered a failed state");
  }
  auto channel = std::make_shared<RequestChannel>();
  channel->request_id = request_id;
  channel->prompt_tokens = static_cast<int64_t>(spec.prompt_token_ids.size());
  Status st = scheduler_->Submit(request_id, std::move(spec));
  if (!st.ok()) return st;
  {
    std::lock_guard<std::mutex> lock(channels_mutex_);
    channels_.emplace(request_id, channel);
  }
  *out = channel;
  wake_cv_.notify_all();
  return Status::Ok();
}

Status InferenceService::Cancel(uint64_t request_id) {
  if (scheduler_ == nullptr) return Status::Make(StatusCode::kInvalidArgument, "no scheduler");
  Status st = scheduler_->Cancel(request_id);
  wake_cv_.notify_all();
  return st;
}

void InferenceService::Finish(uint64_t request_id) {
  std::lock_guard<std::mutex> lock(channels_mutex_);
  channels_.erase(request_id);
}

bool InferenceService::AwaitEvent(const std::shared_ptr<RequestChannel>& channel, EngineEvent* out,
                                  int64_t timeout_ms) {
  if (channel == nullptr || out == nullptr) return false;
  std::unique_lock<std::mutex> lock(channel->mutex);
  const bool got = channel->cv.wait_for(lock, std::chrono::milliseconds(timeout_ms), [&] {
    return !channel->events.empty() || channel->overflow;
  });
  if (!got) return false;
  if (channel->overflow && channel->events.empty()) return false;
  *out = channel->events.front();
  channel->events.pop_front();
  return true;
}

void InferenceService::Publish(const std::vector<EngineEvent>& events) {
  if (events.empty()) return;
  // Iteration-11 C3: Publish is a real tick phase (per-event channel lookup +
  // mutex + condvar wake); it was previously folded into the unattributed
  // residual.  Measured here so EVERY call site is covered by one instrument.
  const auto p0 = std::chrono::steady_clock::now();
  struct PublishTimer {
    InferenceService* svc;
    std::chrono::steady_clock::time_point t0;
    ~PublishTimer() {
      svc->ms_publish_ +=
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      ++svc->publish_calls_;
    }
  } publish_timer{this, p0};
  for (const EngineEvent& ev : events) {
    const uint64_t rid = std::holds_alternative<TokenEvent>(ev)
                             ? std::get<TokenEvent>(ev).request_id
                             : std::get<TerminalEvent>(ev).request_id;
    std::shared_ptr<RequestChannel> channel;
    {
      std::lock_guard<std::mutex> lock(channels_mutex_);
      const auto it = channels_.find(rid);
      if (it == channels_.end()) continue;  // client already went away
      channel = it->second;
    }
    std::lock_guard<std::mutex> lock(channel->mutex);
    const bool is_terminal = std::holds_alternative<TerminalEvent>(ev);
    if (channel->events.size() >= RequestChannel::kMaxEvents) {
      // Bounded channel: terminate this request, never the scheduler.
      channel->overflow = true;
      channel->terminal = true;
      channel->events.clear();
      TerminalEvent t;
      t.request_id = rid;
      t.reason = FinishReason::kError;
      t.ok = false;
      t.error = "output channel overflowed; the client is not draining events";
      channel->events.push_back(t);
      channel->cv.notify_all();
      continue;
    }
    channel->events.push_back(ev);
    if (is_terminal) channel->terminal = true;
    channel->cv.notify_all();
  }
}

void InferenceService::FailAllOutstanding(const std::string& reason) {
  std::vector<std::shared_ptr<RequestChannel>> pending;
  {
    std::lock_guard<std::mutex> lock(channels_mutex_);
    pending.reserve(channels_.size());
    for (auto& kv : channels_) pending.push_back(kv.second);
  }
  for (const std::shared_ptr<RequestChannel>& channel : pending) {
    std::lock_guard<std::mutex> lock(channel->mutex);
    if (channel->terminal) continue;
    channel->terminal = true;
    channel->events.clear();
    TerminalEvent t;
    t.request_id = channel->request_id;
    t.reason = FinishReason::kCancelled;
    t.ok = false;
    t.error = reason;
    t.prompt_tokens = channel->prompt_tokens;
    channel->events.push_back(t);
    channel->cv.notify_all();
  }
}

void InferenceService::BeginObservingBatches() {
  // Strictly monotonic over the process lifetime; never reset after warmup.
  observe_batches_.store(true);
}

uint64_t InferenceService::device_call_count() const {
  return runtime_ != nullptr ? runtime_->device_call_count() : 0;
}

uint64_t InferenceService::aclnn_launch_count() const {
  const uint64_t total = AscendDevice::instance().launch_count();
  const uint64_t base = launch_base_.load(std::memory_order_relaxed);
  return total >= base ? total - base : total;
}

double InferenceService::avg_top_level_ops_per_tick() const {
  const int64_t ticks = stats().model_batch_calls;
  const double n = static_cast<double>(ticks > 0 ? ticks : 1);
  return static_cast<double>(device_call_count()) / n;
}

double InferenceService::avg_aclnn_launches_per_tick() const {
  const int64_t ticks = stats().model_batch_calls;
  const double n = static_cast<double>(ticks > 0 ? ticks : 1);
  return static_cast<double>(aclnn_launch_count()) / n;
}

void InferenceService::launch_hist_window(uint64_t* out) const {
  uint64_t now[static_cast<size_t>(OpFamily::kCount)] = {0};
  AscendDevice::instance().launch_hist_snapshot(now);
  for (size_t i = 0; i < static_cast<size_t>(OpFamily::kCount); ++i) {
    out[i] = now[i] >= launch_hist_base_[i] ? now[i] - launch_hist_base_[i] : now[i];
  }
}

double InferenceService::avg_rows_per_call() const {
  const uint64_t calls = sub_batch_calls();
  const uint64_t rows_total = runtime_ != nullptr ? runtime_->rows_executed_total() : 0;
  const uint64_t rows = rows_total >= rows_base_ ? rows_total - rows_base_ : rows_total;
  if (calls == 0) return 0.0;
  return static_cast<double>(rows) / static_cast<double>(calls);
}

uint64_t InferenceService::model_forward_calls() const {
  return runtime_ != nullptr ? runtime_->forward_count() : 0;
}

uint64_t InferenceService::sub_batch_calls() const {
  const uint64_t total = runtime_ != nullptr ? runtime_->sub_batch_call_count() : 0;
  return total >= sub_batch_base_ ? total - sub_batch_base_ : total;
}

uint64_t InferenceService::mixed_batch_calls() const {
  const uint64_t total = runtime_ != nullptr ? runtime_->mixed_forward_count() : 0;
  return total >= mixed_base_ ? total - mixed_base_ : total;
}

double InferenceService::avg_assemble_ms() const {
  const double n = static_cast<double>(std::max<uint64_t>(1, tick_count_.load()));
  return ms_assemble_ / n;
}
double InferenceService::avg_upload_ms() const {
  const double n = static_cast<double>(std::max<uint64_t>(1, tick_count_.load()));
  return ms_upload_ / n;
}
double InferenceService::avg_forward_ms() const {
  const double n = static_cast<double>(std::max<uint64_t>(1, tick_count_.load()));
  return ms_forward_ / n;
}
double InferenceService::avg_apply_ms() const {
  const double n = static_cast<double>(std::max<uint64_t>(1, tick_count_.load()));
  return ms_apply_ / n;
}

// Iteration-11 C3: BuildNext and Publish were the two tick phases that iteration
// 10 could not attribute (the 1.869 ms/tick residual).  Both are measured here,
// on the owner thread only, with no allocation.
double InferenceService::avg_build_next_ms() const {
  const double n = static_cast<double>(std::max<uint64_t>(1, build_next_calls_));
  return ms_build_next_ / n;
}
double InferenceService::avg_publish_ms() const {
  const double n = static_cast<double>(std::max<uint64_t>(1, publish_calls_));
  return ms_publish_ / n;
}

// The forward phase split, expressed PER TICK (the same denominator as
// avg_forward_ms) so the identity
//   avg_forward_ms == avg_dispatch_ms + avg_sync_wait_ms
// holds by construction: the runtime accumulates both windows over every
// sub-batch call, and one tick runs one or more sub-batch calls.
double InferenceService::avg_dispatch_ms() const {
  if (runtime_ == nullptr) return 0.0;
  const uint64_t total = runtime_->dispatch_us_total();
  const uint64_t base = dispatch_us_base_;
  const double n = static_cast<double>(std::max<uint64_t>(1, tick_count_.load()));
  return static_cast<double>(total >= base ? total - base : total) / 1000.0 / n;
}
double InferenceService::avg_sync_wait_ms() const {
  if (runtime_ == nullptr) return 0.0;
  const uint64_t total = runtime_->sync_wait_us_total();
  const uint64_t base = sync_wait_us_base_;
  const double n = static_cast<double>(std::max<uint64_t>(1, tick_count_.load()));
  return static_cast<double>(total >= base ? total - base : total) / 1000.0 / n;
}

// Iteration-13 A1-lite attribution.  All five are expressed PER TICK with the
// same denominator as avg_forward_ms, over the window opened in Start().
double InferenceService::avg_prepare_ms() const {
  const uint64_t total = AscendDevice::instance().prepare_ns_total();
  const double n = static_cast<double>(std::max<uint64_t>(1, tick_count_.load()));
  return static_cast<double>(total >= prepare_ns_base_ ? total - prepare_ns_base_ : total) /
         1e6 / n;
}
double InferenceService::avg_launch_submit_ms() const {
  const uint64_t total = AscendDevice::instance().submit_ns_total();
  const double n = static_cast<double>(std::max<uint64_t>(1, tick_count_.load()));
  return static_cast<double>(total >= submit_ns_base_ ? total - submit_ns_base_ : total) / 1e6 / n;
}
double InferenceService::avg_dispatch_glue_ms() const {
  const double glue = avg_dispatch_ms() - avg_prepare_ms() - avg_launch_submit_ms();
  return glue > 0.0 ? glue : 0.0;
}
double InferenceService::avg_sync_stream_ms() const {
  if (runtime_ == nullptr) return 0.0;
  const uint64_t total = runtime_->sync_stream_us_total();
  const uint64_t base = sync_stream_us_base_;
  const double n = static_cast<double>(std::max<uint64_t>(1, tick_count_.load()));
  return static_cast<double>(total >= base ? total - base : total) / 1000.0 / n;
}
double InferenceService::avg_d2h_ms() const {
  if (runtime_ == nullptr) return 0.0;
  const uint64_t total = runtime_->d2h_us_total();
  const uint64_t base = d2h_us_base_;
  const double n = static_cast<double>(std::max<uint64_t>(1, tick_count_.load()));
  return static_cast<double>(total >= base ? total - base : total) / 1000.0 / n;
}
double InferenceService::avg_sample_host_ms() const {
  if (runtime_ == nullptr) return 0.0;
  const uint64_t total = runtime_->sample_host_us_total();
  const uint64_t base = sample_host_us_base_;
  const double n = static_cast<double>(std::max<uint64_t>(1, tick_count_.load()));
  return static_cast<double>(total >= base ? total - base : total) / 1000.0 / n;
}

void InferenceService::batch_rows_hist_window(uint64_t* out) const {
  if (out == nullptr) return;
  for (size_t i = 0; i < kRowsHistBuckets; ++i) {
    const uint64_t now = batch_rows_hist_[i].load(std::memory_order_relaxed);
    out[i] = now >= rows_hist_base_[i] ? now - rows_hist_base_[i] : now;
  }
}

double InferenceService::avg_rows_per_call_level() const {
  const uint64_t calls = sub_batch_calls();
  if (calls == 0) return 0.0;
  const uint64_t rows_now = rows_hist_sum_.load(std::memory_order_relaxed);
  const uint64_t rows = rows_now >= rows_hist_sum_base_ ? rows_now - rows_hist_sum_base_ : rows_now;
  return static_cast<double>(rows) / static_cast<double>(calls);
}

SchedulerStats InferenceService::stats() const {
  return scheduler_ != nullptr ? scheduler_->Stats() : SchedulerStats{};
}

Status InferenceService::CheckInvariants() const {
  Status st = scheduler_ != nullptr ? scheduler_->CheckInvariants() : Status::Ok();
  if (!st.ok()) return st;
  return kv_ != nullptr ? kv_->CheckInvariants() : Status::Ok();
}

bool InferenceService::RunTick() {
  events_.clear();
  const auto b0 = std::chrono::steady_clock::now();
  Status st = scheduler_->BuildNext(*kv_, &plan_, &events_);
  ms_build_next_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                             b0)
                        .count();
  ++build_next_calls_;
  if (!st.ok()) {
    // A scheduling error must never kill the server: terminate the requests it
    // affects, keep the owner thread alive and serve the next tick.
    ++failed_ticks_;
    log_error(std::string("BuildNext failed: ") + st.to_string());
    events_.clear();
    scheduler_->CancelAll(*kv_, &events_);
    Publish(events_);
    Status inv = CheckInvariants();
    if (!inv.ok()) {
      log_error(std::string("invariant violation after a failed BuildNext: ") + inv.to_string());
      failed_.store(true);
      FailAllOutstanding("scheduler invariant violation: " + inv.to_string());
      return false;
    }
    return true;
  }
  Publish(events_);
  if (plan_.empty()) return true;

  ++tick_count_;
  events_.clear();
  const auto c0 = std::chrono::steady_clock::now();
  // batch_ keeps its vector capacity across ticks: Assemble() resizes in place.
  st = assembler_->Assemble(plan_, *kv_, &batch_);
  if (st.ok()) st = assembler_->Validate(batch_, *kv_);
  const auto c1 = std::chrono::steady_clock::now();
  if (st.ok()) st = assembler_->Upload(batch_);
  const auto c2 = std::chrono::steady_clock::now();
  if (st.ok()) {
    std::string err;
    if (!runtime_->Forward(batch_, *assembler_, &result_, &err)) {
      st = Status::Make(StatusCode::kBackendError, err);
    }
  }
  const auto c3 = std::chrono::steady_clock::now();
  ms_assemble_ += std::chrono::duration<double, std::milli>(c1 - c0).count();
  ms_upload_ += std::chrono::duration<double, std::milli>(c2 - c1).count();
  ms_forward_ += std::chrono::duration<double, std::milli>(c3 - c2).count();
  ms_apply_start_ = std::chrono::steady_clock::now();
  if (st.ok()) {
    if (observe_batches_.load()) {
      const int64_t rows = result_.rows_executed;
      int64_t prev = max_observed_batch_size_.load();
      while (rows > prev && !max_observed_batch_size_.compare_exchange_weak(prev, rows)) {
      }
      // Iteration-11 C3: distribution of the REAL packed rows per executed
      // sub-batch (buckets 1, 2, 3-4, 5-8, 9-12, 13-16), relaxed atomics only.
      size_t bucket = 0;
      if (rows <= 1) {
        bucket = 0;
      } else if (rows == 2) {
        bucket = 1;
      } else if (rows <= 4) {
        bucket = 2;
      } else if (rows <= 8) {
        bucket = 3;
      } else if (rows <= 12) {
        bucket = 4;
      } else {
        bucket = 5;
      }
      batch_rows_hist_[bucket].fetch_add(1, std::memory_order_relaxed);
      rows_hist_sum_.fetch_add(static_cast<uint64_t>(rows > 0 ? rows : 0),
                               std::memory_order_relaxed);
    }
    st = scheduler_->Apply(plan_, result_, *kv_, &events_);
  } else {
    ++failed_ticks_;
    log_error(std::string("tick failed, rolling back: ") + st.to_string());
    (void)scheduler_->FailTick(plan_, st, *kv_, &events_);
  }
  Publish(events_);
  ms_apply_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                          ms_apply_start_).count();
  if (log_verbose() && tick_count_.load() % 20 == 0) {
    const double n = static_cast<double>(tick_count_.load());
    log_debug("tick avg ms: assemble+validate=" + std::to_string(ms_assemble_ / n) +
              " upload=" + std::to_string(ms_upload_ / n) +
              " forward=" + std::to_string(ms_forward_ / n) +
              " apply+publish=" + std::to_string(ms_apply_ / n) + " rows=" +
              std::to_string(plan_.rows.size()) + " tokens=" +
              std::to_string(plan_.scheduled_tokens));
  }

  Status inv = CheckInvariants();
  if (!inv.ok()) {
    log_error(std::string("invariant violation after a tick: ") + inv.to_string());
    failed_.store(true);
    FailAllOutstanding("invariant violation: " + inv.to_string());
    return false;
  }
  return true;
}

bool InferenceService::ApplyOwnerAffinity(std::string* err) {
  const char* env = std::getenv("METAINFER_OWNER_CPUSET");
  std::string spec = (env != nullptr) ? std::string(env) : std::string();
  const char* source = "default_last_two";
  const std::vector<int> cpus = default_owner_cpus(spec, &source);
  affinity_source_ = source;
  owner_cpuset_ = format_cpu_list(cpus);
  if (cpus.empty()) {
    affinity_applied_.store(false);
    return set_error(err, "no online CPU could be resolved for the owner thread");
  }
  if (!apply_cpuset_to_current_thread(cpus)) {
    affinity_applied_.store(false);
    return set_error(err, "pthread_setaffinity_np failed on cpus " + owner_cpuset_);
  }
  affinity_applied_.store(true);
  return true;
}

void InferenceService::WorkerLoop() {
  // FIRST statement: bind the shared ACL context to this thread, otherwise
  // every device call fails with EE1018.
  std::string err;
  if (!AscendDevice::instance().bind_to_current_thread(&err)) {
    log_error("scheduler thread could not bind the ACL context: " + err);
    running_.store(false);
    failed_.store(true);
    FailAllOutstanding("scheduler thread could not bind the ACL context");
    return;
  }
  // Iteration-11 C1 (P0.3.1): pin this thread immediately after the ACL bind.
  // Nothing else in WorkerLoop changes.
  std::string affinity_err;
  if (!ApplyOwnerAffinity(&affinity_err)) {
    log_warn("owner-thread affinity not applied (continuing unpinned): " + affinity_err);
  }
  log_info("scheduler-owner thread started (the only thread issuing ACL work) affinity=" +
           std::string(affinity_route()) + " owner_cpuset=" +
           (owner_cpuset_.empty() ? std::string("<default>") : owner_cpuset_));

  while (!stopping_.load()) {
    if (!scheduler_->HasWork()) {
      std::unique_lock<std::mutex> lock(wake_mutex_);
      const int64_t wait_ms = scheduler_->HasDeadline() ? 5 : 20;
      // Iteration-11 C3: the idle wait is MEASURED, not assumed, so the tick
      // wall can be fully attributed.
      const auto i0 = std::chrono::steady_clock::now();
      wake_cv_.wait_for(lock, std::chrono::milliseconds(wait_ms),
                        [this] { return stopping_.load() || scheduler_->HasWork(); });
      idle_ms_.fetch_add(
          static_cast<uint64_t>(
              std::chrono::duration_cast<std::chrono::milliseconds>(
                  std::chrono::steady_clock::now() - i0)
                  .count()),
          std::memory_order_relaxed);
      if (stopping_.load()) break;
      if (!scheduler_->HasWork()) continue;
    }
    if (!RunTick()) break;
  }

  // Shutdown: the current tick already finished (or was never started).  Cancel
  // everything exactly once, release every block, then exit.
  events_.clear();
  scheduler_->CancelAll(*kv_, &events_);
  Publish(events_);
  FailAllOutstanding("server shutting down");
  Status inv = CheckInvariants();
  if (!inv.ok()) log_warn(std::string("invariant violation at shutdown: ") + inv.to_string());
  log_info("scheduler-owner thread exiting");
}

}  // namespace metainfer
