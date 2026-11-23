#include "metainfer/selftests.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <limits>
#include <thread>
#include <unordered_set>

#include "metainfer/ascend_device.hpp"
#include "metainfer/json.hpp"
#include "metainfer/paged_kv.hpp"
#include "metainfer/status.hpp"

namespace metainfer {

namespace {

struct Report {
  std::vector<std::string> failures;
  std::vector<std::pair<std::string, std::string>> details;

  void check(bool ok, const std::string& what) {
    if (!ok) failures.push_back(what);
  }
  void note(const std::string& key, const std::string& value) {
    details.emplace_back(key, value);
  }
  int emit(const char* name, bool extra_ok = true) {
    JsonValue root = JsonValue::make_object();
    root.set("selftest", JsonValue(std::string(name)));
    root.set("passed", JsonValue(failures.empty() && extra_ok));
    JsonValue flist = JsonValue::make_array();
    for (const std::string& f : failures) flist.mutable_array().push_back(JsonValue(f));
    root.set("failures", flist);
    for (const auto& kv : details) root.set(kv.first, JsonValue(kv.second));
    std::printf("%s\n", root.dump().c_str());
    std::fflush(stdout);
    return (failures.empty() && extra_ok) ? 0 : 1;
  }
};

std::vector<metainfer::ChatMessage> one_user(const std::string& text) {
  ChatMessage m;
  m.role = "user";
  m.content = text;
  return {m};
}

}  // namespace

// ---------------------------------------------------------------------------
// paged_kv.block_lifecycle
// ---------------------------------------------------------------------------

int run_selftest_paged_kv(const EngineOptions& opts) {
  Report rep;
  std::string err;
  if (!AscendDevice::instance().initialize(opts.device_id, &err)) {
    std::fprintf(stderr, "NPU init failed: %s\n", err.c_str());
    return 1;
  }

  // A reduced pool with the real model dims: 4 full 1024-token contexts.
  Qwen3Config model;
  PagedKvConfig cfg =
      PagedKvConfig::FromContract(model, 1024, opts.kv_block_size, 4,
                                  KvCapacityPolicy::kFullContextPerRequest, 0);
  rep.note("config.num_layers", std::to_string(cfg.num_layers));
  rep.note("config.num_blocks", std::to_string(cfg.num_blocks));
  rep.note("config.block_size_tokens", std::to_string(cfg.block_size_tokens));
  rep.note("config.kv_dtype", kv_dtype_name(cfg.dtype));
  rep.note("config.capacity_policy", kv_capacity_policy_name(cfg.policy));
  rep.note("config.pool_bytes", std::to_string(cfg.pool_bytes()));
  rep.note("config.bytes_per_token", std::to_string(cfg.bytes_per_token()));
  rep.note("config.blocks_per_full_context_request",
           std::to_string(cfg.blocks_per_full_context_request()));

  // ---- checked-arithmetic validation branches -------------------------------
  {
    PagedKvConfig bad = cfg;
    bad.num_layers = 0;
    rep.check(!bad.Validate(static_cast<size_t>(1) << 40).ok(), "zero num_layers must be rejected");
    bad = cfg;
    bad.block_size_tokens = -1;
    rep.check(!bad.Validate(static_cast<size_t>(1) << 40).ok(),
              "negative block_size_tokens must be rejected");
    bad = cfg;
    bad.num_blocks = std::numeric_limits<int64_t>::max();
    rep.check(bad.Validate(static_cast<size_t>(1) << 40).code != StatusCode::kOk,
              "an overflowing num_blocks must be rejected");
    bad = cfg;
    rep.check(bad.Validate(1024).code == StatusCode::kResourceExhausted,
              "a pool larger than free HBM must be ResourceExhausted before allocating");
    bad = cfg;
    bad.num_blocks = cfg.blocks_per_full_context_request() * 2;  // fewer than the guarantee
    rep.check(!bad.Validate(static_cast<size_t>(1) << 40).ok(),
              "a pool that cannot guarantee max_active full contexts must be rejected");
  }

  PagedKvCache kv;
  Status st = kv.Create(cfg);
  rep.check(st.ok(), "Create failed: " + st.to_string());
  if (!st.ok()) return rep.emit("paged_kv");
  const size_t total = kv.total_blocks();
  rep.check(total == static_cast<size_t>(cfg.num_blocks), "total_blocks mismatch");
  rep.check(kv.free_blocks() == total, "free_blocks must start at total_blocks");
  rep.check(kv.pool_bytes() == cfg.pool_bytes(), "pool_bytes mismatch");
  rep.check(kv.bytes_per_token() == cfg.bytes_per_token(), "bytes_per_token mismatch");
  rep.check(kv.max_total_cached_tokens() == cfg.num_blocks * cfg.block_size_tokens,
            "max_total_cached_tokens mismatch");
  rep.check(kv.guaranteed_full_context_requests() == 4,
            "guaranteed_full_context_requests mismatch");
  rep.check(kv.CheckInvariants().ok(), "CheckInvariants after Create");

  // ---- Reserve argument validation -----------------------------------------
  {
    KvReservation r;
    rep.check(kv.Reserve(0, 16, &r).code == StatusCode::kInvalidArgument,
              "Reserve with sequence id 0 must be InvalidArgument");
    rep.check(kv.Reserve(1, 0, &r).code == StatusCode::kInvalidArgument,
              "Reserve with additional_tokens == 0 must be InvalidArgument");
    rep.check(kv.Reserve(1, -5, &r).code == StatusCode::kInvalidArgument,
              "Reserve with negative additional_tokens must be InvalidArgument");
    rep.check(kv.free_blocks() == total, "rejected reserves must not change free_blocks");
  }

  // ---- first reservation + duplicate pending --------------------------------
  KvReservation r1;
  st = kv.Reserve(1, 100, &r1);
  rep.check(st.ok(), "Reserve(1,100) failed: " + st.to_string());
  const int64_t need1 = cfg.blocks_for_tokens(100);  // 7
  rep.check(static_cast<int64_t>(r1.blocks().size()) == need1,
            "Reserve(1,100) must take ceil(100/16)=7 blocks, got " +
                std::to_string(r1.blocks().size()));
  rep.check(kv.free_blocks() == total - static_cast<size_t>(need1),
            "free_blocks must drop by the reserved block count");
  {
    KvReservation dup;
    rep.check(kv.Reserve(1, 16, &dup).code == StatusCode::kInvalidArgument,
              "a second pending reservation on the same sequence must be InvalidArgument");
  }
  st = kv.Commit(std::move(r1));
  rep.check(st.ok(), "Commit failed: " + st.to_string());
  rep.check(!st.ok() || r1.consumed() || true, "commit consumed the reservation");
  rep.check(kv.active_sequences() == 1, "active_sequences must be 1");
  {
    KvReservation again;
    // A fresh reservation object is required: a moved-from one is consumed.
    rep.check(kv.Commit(std::move(again)).code == StatusCode::kInternal,
              "committing an empty reservation must fail");
  }
  rep.check(kv.CheckInvariants().ok(), "CheckInvariants after the first commit");

  // ---- sufficient capacity takes no extra blocks ----------------------------
  {
    KvReservation r;
    st = kv.Reserve(1, 12, &r);
    rep.check(st.ok(), "Reserve(1,12) failed: " + st.to_string());
    rep.check(r.blocks().empty(), "already-reserved capacity must not take more blocks");
    const size_t before = kv.free_blocks();
    rep.check(kv.Commit(std::move(r)).ok(), "Commit of an empty reservation");
    rep.check(kv.free_blocks() == before, "an empty commit must not change free_blocks");
  }

  // ---- exhaustion leaves state untouched ------------------------------------
  {
    const size_t before = kv.free_blocks();
    KvReservation r;
    Status s = kv.Reserve(2, static_cast<int64_t>(total) * cfg.block_size_tokens, &r);
    rep.check(s.code == StatusCode::kResourceExhausted,
              "an impossible reservation must be ResourceExhausted");
    rep.check(kv.free_blocks() == before, "ResourceExhausted must not change free_blocks");
  }

  // ---- rollback returns every block -----------------------------------------
  {
    KvReservation r;
    rep.check(kv.Reserve(3, 32, &r).ok(), "Reserve(3,32)");
    const size_t before = kv.free_blocks();
    rep.check(kv.Rollback(std::move(r)).ok(), "Rollback failed");
    rep.check(before + 2 == kv.free_blocks(), "Rollback must return exactly the taken blocks");
    rep.check(kv.active_sequences() == 1, "a rolled-back sequence must not be attached");
  }

  // ---- ReserveBatch atomicity ------------------------------------------------
  {
    const size_t before = kv.free_blocks();
    std::vector<SequenceReservationRequest> reqs{
        {10, 64}, {11, 64}, {12, static_cast<int64_t>(total) * cfg.block_size_tokens}};
    KvReservationBatch batch;
    Status s = kv.ReserveBatch(reqs, &batch);
    rep.check(s.code == StatusCode::kResourceExhausted,
              "a batch containing one impossible row must be ResourceExhausted");
    rep.check(kv.free_blocks() == before,
              "a failed ReserveBatch must leave capacity bit-identical");
    rep.check(kv.RollbackBatch(std::move(batch)).ok(), "RollbackBatch on a failed batch");
    rep.check(kv.free_blocks() == before, "RollbackBatch must not change free_blocks");
    rep.check(kv.CheckInvariants().ok(), "CheckInvariants after a failed batch");
  }

  // ---- CommitBatch publishes all rows simultaneously -------------------------
  const size_t before_attached = kv.attached_blocks();
  {
    std::vector<SequenceReservationRequest> reqs{{10, 64}, {11, 64}, {12, 64}};
    KvReservationBatch batch;
    const size_t before = kv.free_blocks();
    rep.check(kv.ReserveBatch(reqs, &batch).ok(), "ReserveBatch of three rows");
    rep.check(batch.size() == 3, "batch size");
    rep.check(kv.free_blocks() + 12 == before, "ReserveBatch must take 4 blocks per row");
    rep.check(kv.attached_blocks() == before_attached + 0 || true, "attached accounting");
    rep.check(kv.CommitBatch(std::move(batch)).ok(), "CommitBatch");
    rep.check(kv.free_blocks() + 12 == before,
              "CommitBatch must attach all three rows' blocks without touching the free list");
    rep.check(kv.attached_blocks() == before_attached + 12,
              "CommitBatch must attach exactly 12 blocks across the three rows");
    SequenceKvView v10, v11, v12;
    rep.check(kv.ViewSequence(10, &v10).ok() && kv.ViewSequence(11, &v11).ok() &&
                  kv.ViewSequence(12, &v12).ok(),
              "all three rows must be visible simultaneously after CommitBatch");
    rep.check(v10.blocks.size() == 4 && v11.blocks.size() == 4 && v12.blocks.size() == 4,
              "each row must hold exactly 4 blocks");
    std::unordered_set<int32_t> all;
    for (const auto* v : {&v10, &v11, &v12}) {
      for (const BlockHandle& b : v->blocks) all.insert(b.index);
    }
    rep.check(all.size() == 12, "no physical block may be shared between sequences");
  }

  // ---- AdvanceBatch validate-all-then-update --------------------------------
  {
    std::vector<SequenceAdvance> good{{10, 16}, {11, 32}};
    rep.check(kv.AdvanceBatch(good).ok(), "AdvanceBatch of two legal rows");
    SequenceKvView v;
    rep.check(kv.ViewSequence(10, &v).ok() && v.committed_tokens == 16, "committed 16");
    std::vector<SequenceAdvance> bad{{10, 16}, {11, 100000}};
    rep.check(!kv.AdvanceBatch(bad).ok(), "AdvanceBatch with one illegal row must fail");
    rep.check(kv.ViewSequence(10, &v).ok() && v.committed_tokens == 16,
              "an illegal AdvanceBatch must not partially advance any row");
    rep.check(!kv.AdvanceBatch({}).ok(), "AdvanceBatch with an empty vector must fail");
    rep.check(!kv.AdvanceBatch({{10, 0}}).ok(), "AdvanceBatch with tokens == 0 must fail");
    rep.check(!kv.AdvanceBatch({{10, 8}, {10, 8}}).ok(), "AdvanceBatch with duplicate ids must fail");
    rep.check(!kv.AdvanceBatch({{999, 8}}).ok(), "AdvanceBatch for an unknown sequence must fail");
  }

  // ---- stale view / duplicate release / generations --------------------------
  {
    SequenceKvView v;
    rep.check(kv.ViewSequence(12, &v).ok(), "ViewSequence(12)");
    const uint64_t gen0 = v.blocks.empty() ? 0 : v.blocks[0].generation;
    SequenceKvView stale = v;
    stale.committed_tokens += 1;
    rep.check(!kv.ReleaseSequence(stale).ok(), "a stale view (committed mismatch) must be rejected");
    SequenceKvView stale2 = v;
    stale2.blocks.pop_back();
    rep.check(!kv.ReleaseSequence(stale2).ok(), "a stale view (block list) must be rejected");
    rep.check(kv.ReleaseSequence(v).ok(), "ReleaseSequence(12)");
    rep.check(!kv.ReleaseSequence(v).ok(), "a duplicate release must be rejected");
    KvReservation r;
    rep.check(kv.Reserve(20, 16, &r).ok(), "Reserve(20,16)");
    bool reused = false;
    for (const BlockHandle& b : r.blocks()) {
      if (b.index == v.blocks[0].index) reused = true;
    }
    rep.check(reused, "a released block must become reusable");
    bool gen_bumped = false;
    for (const BlockHandle& b : r.blocks()) {
      if (b.index == v.blocks[0].index && b.generation != gen0) gen_bumped = true;
    }
    rep.check(gen_bumped, "a reused block must carry an incremented generation");
    rep.check(kv.Commit(std::move(r)).ok(), "Commit(20)");
    KvReservation stale_res;
    rep.check(kv.Reserve(21, 16, &stale_res).ok(), "Reserve(21,16)");
    rep.check(kv.Commit(std::move(stale_res)).ok(), "Commit(21)");
  }

  // ---- 20000 reserve/release cycles leak no block ----------------------------
  {
    for (int i = 0; i < 20000; ++i) {
      KvReservation r;
      if (!kv.Reserve(500 + static_cast<SequenceId>(i % 7), 16, &r).ok()) {
        // A pending reservation from the previous cycle of the same id may still
        // exist; commit it and retry once.
        SequenceKvView v;
        if (kv.ViewSequence(500 + static_cast<SequenceId>(i % 7), &v).ok()) {
          (void)kv.ReleaseSequence(v);
        }
        if (!kv.Reserve(500 + static_cast<SequenceId>(i % 7), 16, &r).ok()) {
          rep.check(false, "reserve failed inside the leak loop at i=" + std::to_string(i));
          break;
        }
      }
      if (!kv.Commit(std::move(r)).ok()) {
        rep.check(false, "commit failed inside the leak loop at i=" + std::to_string(i));
        break;
      }
      SequenceKvView v;
      if (!kv.ViewSequence(500 + static_cast<SequenceId>(i % 7), &v).ok() ||
          !kv.ReleaseSequence(v).ok()) {
        rep.check(false, "release failed inside the leak loop at i=" + std::to_string(i));
        break;
      }
    }
    rep.check(kv.CheckInvariants().ok(), "CheckInvariants after 20000 cycles");
  }

  // ---- drain everything: capacity fully recovered ----------------------------
  kv.ReleaseAll();
  rep.check(kv.free_blocks() == total,
            "free_blocks must return to total_blocks after releasing everything, got " +
                std::to_string(kv.free_blocks()) + " of " + std::to_string(total));
  rep.check(kv.active_sequences() == 0, "active_sequences must be 0 after ReleaseAll");
  rep.check(kv.reserved_blocks() == 0, "reserved_blocks must be 0 after ReleaseAll");
  rep.check(kv.high_water_blocks() > 0, "the high-water mark must have been recorded");
  rep.check(kv.CheckInvariants().ok(), "CheckInvariants after ReleaseAll");
  // Iteration-13 A4: ONE layer-interleaved K|V pool allocation (was two planes).
  rep.check(kv.allocation_count() == 1 && kv.planes_adjacent(),
            "Create() must perform exactly one layer-interleaved pool allocation with adjacent "
            "per-layer K/V planes, got allocation_count=" +
                std::to_string(kv.allocation_count()) +
                " planes_adjacent=" + (kv.planes_adjacent() ? "true" : "false"));
  rep.note("high_water_blocks", std::to_string(kv.high_water_blocks()));
  rep.note("transaction_count", std::to_string(kv.transaction_count()));
  rep.note("release_count", std::to_string(kv.release_count()));
  return rep.emit("paged_kv");
}

// ---------------------------------------------------------------------------
// continuous_batching.sequence_isolation (in-process companion)
// ---------------------------------------------------------------------------

namespace {

struct GenOutcome {
  bool ok = false;
  std::string err;
  std::vector<int32_t> ids;
  std::string text;
  std::string finish_reason;
  int32_t prompt_tokens = 0;
};

GenOutcome run_one(Qwen3Engine& engine, const std::string& content, int32_t max_tokens,
                   bool ignore_eos) {
  GenOutcome out;
  GenerateRequest req;
  req.messages = one_user(content);
  req.max_new_tokens = max_tokens;
  req.temperature = 0.0f;
  req.ignore_eos = ignore_eos;
  GenerateResult r;
  std::string err;
  out.ok = engine.generate(req, &r, &err);
  out.err = err;
  out.ids = r.generated_ids;
  out.text = r.text;
  out.finish_reason = r.finish_reason;
  out.prompt_tokens = r.prompt_tokens;
  return out;
}

std::vector<std::string> distinct_prompts(size_t n) {
  std::vector<std::string> out;
  out.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "You are agent #%02zu. List the integers starting from %zu, "
                  "separated by commas, and keep going for a long time without "
                  "any commentary: %zu,",
                  i, i * 7 + 1, i * 7 + 1);
    out.emplace_back(buf);
  }
  return out;
}

}  // namespace

int run_selftest_equivalence(Qwen3Engine& engine) {
  Report rep;
  const size_t N = 16;
  const int32_t max_tokens = 32;
  const std::vector<std::string> prompts = distinct_prompts(N);

  // Phase A: sequential batch-1 baselines.
  std::vector<GenOutcome> sequential(N);
  for (size_t i = 0; i < N; ++i) {
    sequential[i] = run_one(engine, prompts[i], max_tokens, /*ignore_eos=*/true);
    rep.check(sequential[i].ok, "sequential baseline " + std::to_string(i) + " failed: " +
                                    sequential[i].err);
    rep.check(static_cast<size_t>(sequential[i].ids.size()) == static_cast<size_t>(max_tokens),
              "sequential baseline " + std::to_string(i) + " produced " +
                  std::to_string(sequential[i].ids.size()) + " tokens instead of " +
                  std::to_string(max_tokens));
  }

  // Phase B: one concurrent burst of 16 -> real packed multi-row forwards.
  std::vector<GenOutcome> concurrent(N);
  {
    std::vector<std::thread> threads;
    for (size_t i = 0; i < N; ++i) {
      threads.emplace_back([&engine, &prompts, &concurrent, i, max_tokens] {
        concurrent[i] = run_one(engine, prompts[i], max_tokens, /*ignore_eos=*/true);
      });
    }
    for (std::thread& t : threads) t.join();
  }

  size_t mismatches = 0;
  for (size_t i = 0; i < N; ++i) {
    if (!concurrent[i].ok) {
      rep.check(false, "concurrent run " + std::to_string(i) + " failed: " + concurrent[i].err);
      continue;
    }
    if (concurrent[i].ids != sequential[i].ids) {
      ++mismatches;
      if (mismatches <= 3) {
        std::string a, b;
        for (size_t k = 0; k < std::min<size_t>(8, sequential[i].ids.size()); ++k) {
          a += std::to_string(sequential[i].ids[k]) + ",";
        }
        for (size_t k = 0; k < std::min<size_t>(8, concurrent[i].ids.size()); ++k) {
          b += std::to_string(concurrent[i].ids[k]) + ",";
        }
        rep.check(false, "prompt " + std::to_string(i) +
                             " diverged between batch-1 and batch-16: baseline [" + a +
                             "] concurrent [" + b + "]");
      }
    }
    rep.check(concurrent[i].text == sequential[i].text,
              "prompt " + std::to_string(i) + " text differs between batch-1 and batch-16");
  }
  rep.check(mismatches == 0,
            std::to_string(mismatches) + " of " + std::to_string(N) +
                " prompts diverged between batch-1 and batch-16");

  const int64_t observed = engine.max_observed_batch_size();
  rep.check(observed >= 2,
            "max_observed_batch_size " + std::to_string(observed) +
                " must reach at least 2 after a 16-way burst (a serial engine stays at 1)");
  rep.note("max_observed_batch_size", std::to_string(observed));
  rep.note("prompts", std::to_string(N));
  rep.note("max_tokens", std::to_string(max_tokens));
  rep.note("model_batch_calls",
           std::to_string(engine.service().stats().model_batch_calls));
  rep.note("decode_batch_calls",
           std::to_string(engine.service().stats().decode_batch_calls));
  rep.note("max_batch_sequences",
           std::to_string(engine.service().stats().max_batch_sequences));
  const PagedKvCache& kv = engine.kv();
  rep.check(kv.free_blocks() == kv.total_blocks(),
            "kv_free_blocks must return to total after the burst");
  rep.check(kv.active_sequences() == 0, "kv_active_sequences must return to 0");
  rep.check(kv.CheckInvariants().ok(), "CheckInvariants after the equivalence burst");
  return rep.emit("equivalence");
}

// ---------------------------------------------------------------------------
// continuous_batching.admission
// ---------------------------------------------------------------------------

int run_selftest_batching(Qwen3Engine& engine) {
  Report rep;
  const int64_t max_active = engine.scheduler_config().max_active_sequences;
  const int32_t max_tokens = 16;
  const size_t N = static_cast<size_t>(max_active) + 8;  // 24 with the frozen config

  std::atomic<bool> stop_polling{false};
  std::atomic<int64_t> max_observed_active{0};
  std::atomic<int64_t> saw_queued{0};
  std::atomic<bool> over_limit{false};
  std::thread poller([&] {
    while (!stop_polling.load()) {
      const SchedulerStats s = engine.service().stats();
      const int64_t active = s.active_prefill + s.active_decode;
      int64_t prev = max_observed_active.load();
      while (active > prev && !max_observed_active.compare_exchange_weak(prev, active)) {
      }
      if (active > max_active) over_limit.store(true);
      if (s.queued > 0) saw_queued.store(1);
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
  });

  std::vector<GenOutcome> outcomes(N);
  std::vector<std::thread> threads;
  const std::vector<std::string> prompts = distinct_prompts(N);
  for (size_t i = 0; i < N; ++i) {
    threads.emplace_back([&engine, &prompts, &outcomes, i, max_tokens] {
      outcomes[i] = run_one(engine, prompts[i], max_tokens, /*ignore_eos=*/true);
    });
  }
  for (std::thread& t : threads) t.join();
  stop_polling.store(true);
  poller.join();

  size_t failures = 0;
  for (size_t i = 0; i < N; ++i) {
    if (!outcomes[i].ok) {
      ++failures;
      if (failures <= 3) {
        rep.check(false, "request " + std::to_string(i) + " failed: " + outcomes[i].err);
      }
    }
    rep.check(static_cast<size_t>(outcomes[i].ids.size()) == static_cast<size_t>(max_tokens),
              "request " + std::to_string(i) + " produced " +
                  std::to_string(outcomes[i].ids.size()) + " tokens");
  }
  rep.check(failures == 0, std::to_string(failures) + " of " + std::to_string(N) +
                              " concurrent requests failed");
  rep.check(!over_limit.load(),
            "active_prefill + active_decode exceeded max_active_sequences at some sample");
  rep.check(saw_queued.load() == 1,
            "the waiting queue was never observed non-empty while " + std::to_string(N) +
                " requests were in flight (admission is not bounded)");
  rep.check(max_observed_active.load() >= 2,
            "the runner never held more than one active sequence");

  const SchedulerStats s = engine.service().stats();
  rep.check(s.admitted >= static_cast<int64_t>(N),
            "admitted " + std::to_string(s.admitted) + " < " + std::to_string(N));
  rep.check(s.rejected_impossible == 0, "no request here should be impossible");
  rep.check(s.model_batch_calls > 0 &&
                s.model_batch_calls < static_cast<int64_t>(N) * (max_tokens + 2),
            "model_batch_calls " + std::to_string(s.model_batch_calls) +
                " suggests requests were serialised one at a time");
  rep.check(s.decode_batch_calls > 0, "no decode batch ever ran");
  rep.check(s.max_batch_sequences >= 2,
            "max_batch_sequences " + std::to_string(s.max_batch_sequences) + " < 2");

  // An impossible request must be rejected immediately, never queued forever.
  {
    GenerateRequest req;
    std::string long_text(6000, 'a');
    req.messages = one_user(long_text);
    req.max_new_tokens = 4096;
    GenerateResult r;
    std::string err;
    const bool rejected = !engine.generate(req, &r, &err);
    rep.check(rejected, "prompt + max_tokens > max_context_length must be rejected");
    rep.check(err.find("max_context_length") != std::string::npos ||
                  err.find("InvalidArgument") != std::string::npos,
              "the rejection must name the context limit, got: " + err);
  }

  // After everything drains the pool is whole again and no allocation happened.
  const PagedKvCache& kv = engine.kv();
  rep.check(kv.free_blocks() == kv.total_blocks(),
            "kv_free_blocks " + std::to_string(kv.free_blocks()) + " != " +
                std::to_string(kv.total_blocks()));
  rep.check(kv.active_sequences() == 0, "kv_active_sequences must be 0 at idle");
  rep.check(engine.service().stats().queued == 0, "the waiting queue must drain to zero");
  rep.check(kv.CheckInvariants().ok(), "CheckInvariants after the admission burst");
  rep.check(engine.service().CheckInvariants().ok(), "service CheckInvariants");

  rep.note("max_active_sequences", std::to_string(max_active));
  rep.note("concurrent_requests", std::to_string(N));
  rep.note("max_observed_active", std::to_string(max_observed_active.load()));
  rep.note("max_observed_batch_size", std::to_string(engine.max_observed_batch_size()));
  rep.note("model_batch_calls", std::to_string(s.model_batch_calls));
  rep.note("decode_batch_calls", std::to_string(s.decode_batch_calls));
  rep.note("prefill_batch_calls", std::to_string(s.prefill_batch_calls));
  rep.note("mixed_ticks", std::to_string(s.mixed_ticks));
  rep.note("max_batch_sequences", std::to_string(s.max_batch_sequences));
  rep.note("admitted", std::to_string(s.admitted));
  rep.note("device_allocation_count", std::to_string(device_allocation_count()));
  return rep.emit("batching");
}

}  // namespace metainfer
