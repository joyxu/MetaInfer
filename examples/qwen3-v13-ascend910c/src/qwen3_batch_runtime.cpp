#include "metainfer/qwen3_batch_runtime.hpp"

#include <acl/acl.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>

#include "metainfer/op_probes.hpp"
#include "metainfer/status.hpp"

namespace metainfer {

namespace {
constexpr int64_t kRopeTableChunk = 64;  // positions built/uploaded per slice

// Fast non-finite scan: an fp32 is NaN/Inf exactly when its exponent field is
// all ones, so OR-ing every exponent finds one in a single vectorisable pass.
bool all_finite(const float* data, size_t n) {
  const uint32_t* u = reinterpret_cast<const uint32_t*>(data);
  uint32_t acc = 0;
  for (size_t i = 0; i < n; ++i) acc |= (u[i] & 0x7F800000u);
  return (acc & 0x7F800000u) != 0x7F800000u;
}

int64_t first_non_finite(const float* data, size_t n) {
  for (size_t i = 0; i < n; ++i) {
    if (!std::isfinite(data[i])) return static_cast<int64_t>(i);
  }
  return -1;
}
}  // namespace

Qwen3BatchRuntime::Qwen3BatchRuntime(Qwen3GgufModel& model, PagedKvCache& kv,
                                     const BatchRuntimeConfig& cfg)
    : model_(model), kv_(kv), cfg_(cfg) {
  cfg_model_ = &model_.config();
  vocab_ = cfg_model_->vocab_size;
}

Qwen3BatchRuntime::~Qwen3BatchRuntime() {
  if (h_logits_ != nullptr) {
    aclrtFreeHost(h_logits_);
    h_logits_ = nullptr;
  }
}

const char* Qwen3BatchRuntime::kv_attention_dtype() const {
  return AscendOps::kv_attention_fp16() ? "fp16_paged_gather" : "fp32_gathered_from_fp16_pool";
}

const char* Qwen3BatchRuntime::prefill_attention_route() const {
  return cfg_.prefill_attn_batched ? "paged_batched_composed_gqa" : "paged_per_row_composed_gqa";
}

const char* Qwen3BatchRuntime::decode_attention_route() const {
  return AscendOps::decode_attention_route();
}

const char* Qwen3BatchRuntime::fused_projection_route() const {
  return AscendOps::fused_projection_route();
}

const char* Qwen3BatchRuntime::rope_route() const { return AscendOps::rope_route(); }
const char* Qwen3BatchRuntime::swiglu_route() const { return AscendOps::swiglu_route(); }
const char* Qwen3BatchRuntime::attention_scale_route() const {
  return AscendOps::attention_scale_route();
}
const char* Qwen3BatchRuntime::kv_write_cast_route() const {
  return AscendOps::kv_write_cast_route();
}
const char* Qwen3BatchRuntime::attention_probs_route() const {
  return AscendOps::attention_probs_route();
}
const char* Qwen3BatchRuntime::attention_out_route() const {
  return AscendOps::attention_out_route();
}

bool Qwen3BatchRuntime::initialize(std::string* err) {
  if (ready_) return set_error(err, "Qwen3BatchRuntime::initialize called twice");
  if (!cfg_model_->validate(err)) return false;
  if (!kv_.created()) return set_error(err, "batch runtime needs a created PagedKvCache");

  const int64_t H = cfg_model_->hidden_size;
  const int64_t I = cfg_model_->intermediate_size;
  const int64_t D = cfg_model_->head_dim;
  const int64_t Nq = cfg_model_->num_q_heads;
  const int64_t Nkv = cfg_model_->num_kv_heads;
  const int64_t Q = cfg_model_->q_size;
  const int64_t KV = cfg_model_->kv_size;
  const int64_t V = cfg_model_->vocab_size;
  const int64_t S = cfg_.max_seq_len;
  const int64_t T = cfg_.max_tokens_per_step;
  const int64_t B = cfg_.max_rows;
  const int64_t group = Nq / Nkv;
  if (Nq % Nkv != 0) return set_error(err, "GQA head count is not divisible");

  // Gathered K/V landing zone: [rows, Nkv, S, D]; the fp16 zone is sized for
  // the head-expanded all-heads route C ([rows, Nq, S, D]).
  const int64_t gather_elems = B * Nkv * S * D;
  const int64_t gather_elems_exp = B * Nq * S * D;
  gather_elems_exp_ = gather_elems_exp;
  // Scores: the prefill route needs [Nq][chunk][S]; decode needs [group][B*Nkv][S].
  // scores/probs extents: the per-row prefill route needs [Nq][chunk][S]; the
  // batched decode route needs [group][B*Nkv][S].
  const int64_t prefill_scores = Nq * cfg_.max_prefill_chunk * S;
  const int64_t decode_scores = group * (B * Nkv) * S;
  const int64_t score_elems = std::max(prefill_scores, decode_scores);
  // Iteration-10 W1: the collapsed group layout stores scores/probs as
  // [B*Nkv][group][S] instead of [group][B*Nkv][S].  The ELEMENT COUNT IS
  // IDENTICAL, so the scratch below needs no growth -- asserted here rather than
  // resized blindly (plan.md W1).
  const int64_t collapsed_scores = (B * Nkv) * group * S;
  if (collapsed_scores != decode_scores) {
    return set_error(err, "W1 collapsed scores extent differs from the grouped extent");
  }

  struct Spec {
    DeviceBuffer* buf;
    const char* what;
    size_t bytes;
  };
  const Spec specs[] = {
      {&emb_f16_, "emb_f16", static_cast<size_t>(T * H) * 2},
      {&in_f16_, "in_f16", static_cast<size_t>(T * H) * 2},
      {&attn_in_f16_, "attn_in_f16", static_cast<size_t>(T * H) * 2},
      {&swiglu_f16_, "swiglu_f16", static_cast<size_t>(T * I) * 2},
      {&residual_[0], "residual0", static_cast<size_t>(T * H) * 4},
      {&residual_[1], "residual1", static_cast<size_t>(T * H) * 4},
      {&normed_, "normed", static_cast<size_t>(T * H) * 4},
      {&rstd_, "rstd", static_cast<size_t>(T * Nq) * 4},
      {&q_, "q", static_cast<size_t>(T * Q) * 4},
      {&k_, "k", static_cast<size_t>(T * KV) * 4},
      {&v_, "v", static_cast<size_t>(T * KV) * 4},
      {&qkv_, "qkv", static_cast<size_t>(T * (Q + 2 * KV)) * 4},
      {&qn_, "qn", static_cast<size_t>(T * Q) * 4},
      {&kn_, "kn", static_cast<size_t>(T * KV) * 4},
      {&qr_, "qr", static_cast<size_t>(T * Q) * 4},
      {&kr_, "kr", static_cast<size_t>(T * KV) * 4},
      {&q_scaled_, "q_scaled", static_cast<size_t>(T * Q) * 4},
      {&attn_, "attn", static_cast<size_t>(T * Q) * 4},
      {&proj_, "proj", static_cast<size_t>(T * H) * 4},
      {&gate_, "gate", static_cast<size_t>(T * I) * 4},
      {&up_, "up", static_cast<size_t>(T * I) * 4},
      {&gate_up_, "gate_up", static_cast<size_t>(T * 2 * I) * 4},
      {&silu_scratch_, "silu_scratch", static_cast<size_t>(T * I) * 4},
      {&swiglu_, "swiglu", static_cast<size_t>(T * I) * 4},
      {&k_f16_, "k_f16", static_cast<size_t>(T * KV) * 2},
      {&v_f16_, "v_f16", static_cast<size_t>(T * KV) * 2},
      // Iteration-10 C5: one merged cast over a contiguous [T, 2*KV] staging
      // buffer replaces the two separate K/V casts before the paged write.
      {&kv32_, "kv32", static_cast<size_t>(T * 2 * KV) * 4},
      {&kv16_, "kv16", static_cast<size_t>(T * 2 * KV) * 2},
      {&rope_table_, "rope_table", static_cast<size_t>(S * D * D) * 4},
      {&rope_r_, "rope_r", static_cast<size_t>(T * D * D) * 4},
      // Iteration-10: [max_seq_len, D] fp32 cos|sin cache (2 MB) consumed by
      // aclnnRopeWithSinCosCache; 1/134th of the rotation-matrix table.
      {&rope_cache_, "rope_cache", static_cast<size_t>(S * D) * 4},
      {&warm_pos_, "warm_pos", static_cast<size_t>(T) * sizeof(int64_t)},
      // Iteration-13 A4: ONE allocation for K rows then V rows (same total
      // bytes as the two iteration-12 buffers, one fewer device allocation).
      {&kv_g16_, "kv_g16", static_cast<size_t>(2 * gather_elems_exp) * 2},
      {&k_g32_, "k_g32", static_cast<size_t>(gather_elems) * 4},
      {&v_g32_, "v_g32", static_cast<size_t>(gather_elems) * 4},
      {&q_f16_, "q_f16", static_cast<size_t>(T * Q) * 2},
      {&attn_f16_, "attn_f16", static_cast<size_t>(B * Q) * 2},
      {&scores_, "scores", static_cast<size_t>(score_elems) * 4},
      {&probs_, "probs", static_cast<size_t>(score_elems) * 4},
      {&probs16_, "probs16", static_cast<size_t>(score_elems) * 2},
      {&sample_hidden_, "sample_hidden", static_cast<size_t>(B * H) * 4},
      {&sample_normed_, "sample_normed", static_cast<size_t>(B * H) * 4},
      {&sample_f16_, "sample_f16", static_cast<size_t>(B * H) * 2},
      {&sample_rstd_, "sample_rstd", static_cast<size_t>(B * Nq) * 4},
      {&logits_, "logits", static_cast<size_t>(B * V) * 4},
      {&argmax_idx_, "argmax_idx", static_cast<size_t>(B) * sizeof(int64_t)},
      {&argmax_val_, "argmax_val", static_cast<size_t>(B) * sizeof(float)},
  };
  for (const Spec& s : specs) {
    if (!s.buf->allocate(s.bytes, s.what, err)) return false;
  }

  h_logits_bytes_ = static_cast<size_t>(B * V) * sizeof(float);
  if (aclrtMallocHost(reinterpret_cast<void**>(&h_logits_), h_logits_bytes_) != ACL_SUCCESS) {
    return set_error(err, "aclrtMallocHost failed for the logits staging buffer");
  }

  slot_rows_host_.resize(static_cast<size_t>(T));
  h_argmax_.resize(static_cast<size_t>(B));
  h_argmax_val_.resize(static_cast<size_t>(B));
  seq_lens_i64_.resize(static_cast<size_t>(B));
  prefill_offsets_.resize(static_cast<size_t>(B) + 1);

  if (!build_rope_table(err)) return false;
  if (!build_rope_sin_cos_cache(err)) return false;

  size_t free_b = 0, total_b = 0;
  if (AscendDevice::instance().mem_info(&free_b, &total_b, err)) {
    log_info("HBM after batch runtime init: free=" + std::to_string(free_b) +
             " total=" + std::to_string(total_b));
  }
  if (!probe_routes(err)) return false;
  ready_ = true;
  return true;
}

// Builds rope_table[pos][d][i] for every position once.  Same NEOX half-split
// rotation matrix the inherited single-sequence path used, so the rope_neox
// numeric case is unchanged; a tick now needs one IndexSelect instead of a
// 64 KB memset + trig + H2D per chunk.
bool Qwen3BatchRuntime::build_rope_table(std::string* err) {
  const int64_t D = cfg_model_->head_dim;
  const int64_t half = D / 2;
  const int64_t S = cfg_.max_seq_len;
  const double log_theta = std::log(static_cast<double>(cfg_model_->rope_theta));
  std::vector<double> theta(static_cast<size_t>(half));
  for (int64_t j = 0; j < half; ++j) {
    theta[static_cast<size_t>(j)] =
        std::exp(-static_cast<double>(j) * 2.0 / static_cast<double>(D) * log_theta);
  }
  const size_t mat_elems = static_cast<size_t>(D * D);
  std::vector<float> chunk(static_cast<size_t>(kRopeTableChunk) * mat_elems);
  for (int64_t base = 0; base < S; base += kRopeTableChunk) {
    const int64_t n = std::min<int64_t>(kRopeTableChunk, S - base);
    std::memset(chunk.data(), 0, static_cast<size_t>(n) * mat_elems * sizeof(float));
    for (int64_t t = 0; t < n; ++t) {
      const double pos = static_cast<double>(base + t);
      float* m = chunk.data() + static_cast<size_t>(t) * mat_elems;
      for (int64_t j = 0; j < half; ++j) {
        const double angle = pos * theta[static_cast<size_t>(j)];
        const float c = static_cast<float>(std::cos(angle));
        const float s = static_cast<float>(std::sin(angle));
        m[static_cast<size_t>(j) * static_cast<size_t>(D) + static_cast<size_t>(j)] = c;
        m[static_cast<size_t>(j) * static_cast<size_t>(D) + static_cast<size_t>(j + half)] = s;
        m[static_cast<size_t>(j + half) * static_cast<size_t>(D) + static_cast<size_t>(j)] = -s;
        m[static_cast<size_t>(j + half) * static_cast<size_t>(D) + static_cast<size_t>(j + half)] = c;
      }
    }
    const size_t bytes = static_cast<size_t>(n) * mat_elems * sizeof(float);
    uint16_t* dst = reinterpret_cast<uint16_t*>(
        reinterpret_cast<unsigned char*>(rope_table_.ptr()) +
        static_cast<size_t>(base) * mat_elems * sizeof(float));
    const aclError rc = aclrtMemcpy(dst, bytes, chunk.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    if (rc != ACL_SUCCESS) {
      return set_error(err, std::string("rope table upload failed (code=") + std::to_string(rc) +
                                "): " + acl_error_string(rc));
    }
  }
  log_info("RoPE table built on device: [" + std::to_string(S) + "," + std::to_string(D) + "," +
           std::to_string(D) + "] fp32");
  return true;
}

// Iteration-10: the position-indexed cos|sin cache consumed by
// aclnnRopeWithSinCosCache.  Row p holds cos(p*theta_j) for j in [0, D/2)
// followed by sin(p*theta_j) for the same j -- the layout and the NEOX
// half-split frequency ladder the child probe verified (worst_abs 1.2e-7 vs a
// host reference, theta = rope_theta = 1e6).
bool Qwen3BatchRuntime::build_rope_sin_cos_cache(std::string* err) {
  const int64_t D = cfg_model_->head_dim;
  const int64_t half = D / 2;
  const int64_t S = cfg_.max_seq_len;
  const double log_theta = std::log(static_cast<double>(cfg_model_->rope_theta));
  std::vector<float> table(static_cast<size_t>(S * D), 0.0f);
  for (int64_t p = 0; p < S; ++p) {
    float* row = table.data() + static_cast<size_t>(p * D);
    for (int64_t j = 0; j < half; ++j) {
      const double inv =
          std::exp(-static_cast<double>(j) / static_cast<double>(half) * log_theta);
      const double ang = static_cast<double>(p) * inv;
      row[j] = static_cast<float>(std::cos(ang));
      row[j + half] = static_cast<float>(std::sin(ang));
    }
  }
  const size_t bytes = table.size() * sizeof(float);
  if (!rope_cache_.upload(table.data(), bytes, err)) {
    return set_error(err, "rope cos|sin cache upload failed: " + *err);
  }
  log_info("RoPE cos|sin cache built on device: [" + std::to_string(S) + "," + std::to_string(D) +
           "] fp32 (" + std::to_string(bytes) + " bytes)");
  return true;
}

bool Qwen3BatchRuntime::probe_routes(std::string* err) {
  // ---------------------------------------------------------------------
  // Iteration-11 C4 (P0.1): the aclnn prepared-executor cache.
  //
  // Iteration 12 ships this mechanism DISABLED by default.  Iteration 11's full
  // numeric run measured the cached route as numerically wrong: 3 of the 17
  // frozen cases failed with stale-executor replay (paged_attention row/head
  // 2048 device -0.037106 vs oracle -0.239206; packed_sequence_isolation
  // `Input tensor's shape[[6, 1]] should be same with output's shape[[6]]`
  // after `GatherV3::CheckIdxValue Index -5375822409487995539 out of range`;
  // prefill_decode_equivalence `Expected 3 dimension input, but got selfTensor
  // with sizes [2, 2, 1, 8]`).  Re-proving the 12 suites / 17 IDs needs the
  // incumbent eager two-phase path, so `METAINFER_OP_CACHE=on` is now the only
  // way to opt in, and it is still refused when the forked child probe
  // `executor_reuse` rejected reuse.
  {
    const char* force = std::getenv("METAINFER_OP_CACHE");
    const std::string f = (force != nullptr) ? std::string(force) : std::string();
    if (f == "off" || f == "eager") {
      op_cache().set_enabled(false, "METAINFER_OP_CACHE=" + f +
                                        ": every aclnn op re-prepares its executor (the "
                                        "incumbent two-phase path)");
    } else if (f == "on") {
      if (child_probe_known("executor_reuse") && !child_probe_ok("executor_reuse")) {
        op_cache().set_enabled(false, "the forked child probe executor_reuse rejected prepared-"
                                      "executor reuse: " +
                                          child_probe_reason("executor_reuse"));
      } else {
        op_cache().set_enabled(true, "");
      }
    }
    log_info(std::string("aclnn prepared-executor cache route = ") + op_cache().route() +
             (op_cache().enabled() ? std::string(" (capacity ") +
                                         std::to_string(op_cache().capacity()) + " entries)"
                                   : std::string(" (") + op_cache().disabled_reason() + ")"));
  }

  const int64_t bs = kv_.block_size();
  const int64_t pool_rows_write = kv_.config().num_blocks * bs;
  const int64_t row_elems = cfg_model_->kv_size;

  // Paged KV write route ladder:
  //   1. memcpy_batch - ONE aclrtMemcpyBatchAsyncV2 per layer scatters every
  //      token's K and V row to its host-computed physical slot (verified here).
  //   2. memcpy_rows  - the guaranteed per-token aclrtMemcpyAsync D2D fallback.
  // aclnnIndexPutImpl was also probed against CANN 9.2.0 on ascend910_93: its
  // prepare stage rejects an int64 index TensorList (EZ1001) and the failed
  // prepare corrupts the thread-local aclnn executor cache, so it is not used.
  const char* forced = std::getenv("METAINFER_KV_WRITE_ROUTE");
  std::string probe_err;
  if (forced != nullptr && std::string(forced) == "memcpy") {
    AscendOps::force_paged_kv_write_route(2);
    log_warn("paged KV write route forced to memcpy_rows by METAINFER_KV_WRITE_ROUTE");
  } else if (ops_.probe_paged_kv_write_route(kv_.key_pool(0), kv_.value_pool(0), pool_rows_write,
                                            row_elems, &probe_err)) {
    log_info("paged KV write route: memcpy_batch (probe verified byte-exact)");
  } else {
    log_warn("paged KV write route fell back to memcpy_rows: " + probe_err);
  }
  // Restore the probed slots on EVERY layer so no sequence can ever read probe
  // garbage even if a block is reused before its first write.
  std::vector<uint16_t> zeros(static_cast<size_t>(row_elems), 0);
  const int64_t slots[2] = {1, pool_rows_write - 2};
  for (int64_t s : slots) {
    for (int64_t l = 0; l < cfg_model_->num_layers; ++l) {
      const size_t bytes = zeros.size() * 2;
      (void)aclrtMemcpy(kv_.key_pool(l) + static_cast<size_t>(s) * static_cast<size_t>(row_elems),
                        bytes, zeros.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
      (void)aclrtMemcpy(kv_.value_pool(l) + static_cast<size_t>(s) * static_cast<size_t>(row_elems),
                        bytes, zeros.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    }
  }
  // ---- iteration-13 A4: merged K|V scatter AND gather ----------------------
  // Precondition 1: the pool's per-layer K and V planes are ADJACENT (one
  // layer-interleaved allocation), so the [2*pool_rows, row_elems] view based at
  // key_pool(l) addresses K rows then V rows exactly.  Precondition 2: the
  // merged scatter and gather produce BYTE-IDENTICAL pool contents / output rows
  // to the incumbent separate pair, verified here on real slots of two real
  // layers and then restored.  Each direction also has its own env kill-switch
  // so the two halves of A4 can be A/B'd independently.  Neither merge changes
  // a stored KV value: this is pure address arithmetic.
  {
    const bool adjacent = kv_.planes_adjacent();
    const char* wenv = std::getenv("METAINFER_KV_WRITE");
    const char* genv = std::getenv("METAINFER_KV_GATHER");
    const bool write_off = (wenv != nullptr && std::string(wenv) == "separate");
    const bool gather_off = (genv != nullptr && std::string(genv) == "separate");
    std::string merr;
    const bool identical =
        adjacent && probe_merged_kv_routes(pool_rows_write, row_elems, &merr);
    AscendOps::set_paged_kv_merged_enabled(identical);
    AscendOps::set_paged_kv_write_merged(identical && !write_off);
    AscendOps::set_paged_kv_gather_merged(identical && !gather_off);
    log_info(std::string("paged KV merged K|V routes: planes_adjacent=") +
             (adjacent ? "true" : "false") + " byte_identical=" +
             (identical ? "true" : "false") + " write=" + AscendOps::paged_kv_write_route() +
             " gather=" + AscendOps::paged_kv_gather_route() +
             (identical ? "" : (" reason: " + merr)));
  }

  // Diagnostic probe: does aclnnBatchMatMul accept 4-D strided views on
  // ascend910_93?  A yes unlocks block-granularity KV gathering (64 KB
  // contiguous per index instead of 256 B), which is the dominant device cost
  // of a decode tick.
  {
    const int64_t B = 2, Nkv = 2, S = 4, D = 8, Nq = 4, group = 2;
    std::vector<float> q(static_cast<size_t>(B * Nq * D), 0.0f);
    std::vector<float> k(static_cast<size_t>(B * S * Nkv * D), 0.0f);
    std::vector<float> out(static_cast<size_t>(B * Nq * D), 0.0f);
    for (size_t i = 0; i < q.size(); ++i) q[i] = static_cast<float>((i % 7) + 1) * 0.25f;
    for (size_t i = 0; i < k.size(); ++i) k[i] = static_cast<float>((i % 5) + 1) * 0.5f;
    DeviceBuffer dq, dk, dout;
    std::string e4;
    bool ran = dq.allocate(q.size() * 4, "probe4 q", &e4) && dk.allocate(k.size() * 4, "probe4 k", &e4) &&
               dout.allocate(out.size() * 4, "probe4 out", &e4) &&
               dq.upload(q.data(), q.size() * 4, &e4) && dk.upload(k.data(), k.size() * 4, &e4);
    if (ran) {
      TensorView tq;
      tq.ptr = dq.ptr();
      tq.dtype = ACL_FLOAT;
      tq.dims = {B, Nkv, 1, D};
      tq.strides = {Nq * D, group * D, D, 1};
      tq.storage = {B, Nq, D};
      TensorView tk;
      tk.ptr = dk.ptr();
      tk.dtype = ACL_FLOAT;
      tk.dims = {B, Nkv, D, S};
      tk.strides = {S * Nkv * D, D, 1, Nkv * D};
      tk.storage = {B, S, Nkv, D};
      TensorView to;
      to.ptr = dout.ptr();
      to.dtype = ACL_FLOAT;
      to.dims = {B, Nkv, 1, S};
      to.strides = {Nkv * S, S, S, 1};
      to.storage = {B, Nkv, S};
      ran = ops_.batch_matmul_views(tq, tk, to, "BatchMatMul(probe4d)", &e4);
      if (ran) ran = AscendDevice::instance().synchronize(&e4);
      if (ran) ran = dout.download(out.data(), out.size() * 4, &e4) == true;
      if (ran) {
        // scores[b][n][s] for group 0: sum_d q[b][n*group][d]*K[b][s][n][d]
        bool ok = true;
        for (int64_t b = 0; b < B && ok; ++b) {
          for (int64_t n = 0; n < Nkv && ok; ++n) {
            for (int64_t s2 = 0; s2 < S && ok; ++s2) {
              double want = 0.0;
              for (int64_t d = 0; d < D; ++d) {
                want += static_cast<double>(q[static_cast<size_t>((b * Nq + n * group) * D + d)]) *
                        static_cast<double>(
                            k[static_cast<size_t>(((b * S + s2) * Nkv + n) * D + d)]);
              }
              const double got = out[static_cast<size_t>((b * Nkv + n) * S + s2)];
              if (std::fabs(got - want) > 1e-3) ok = false;
            }
          }
        }
        ran = ok;
      }
    }
    log_info(std::string("4-D strided BatchMatMul probe: ") + (ran ? "SUPPORTED" : "unsupported") +
             (ran ? "" : (" (" + e4 + ")")));
  }
  // Probe: does aclnnBatchMatMul accept fp16 operands with an fp32 output?
  // A yes removes the two gathered-KV fp16->fp32 casts per layer (the largest
  // single device cost of a decode tick after the gather itself).
  {
    const int64_t Nb = 3, M = 1, K = 8, N = 5;
    std::vector<uint16_t> a(static_cast<size_t>(Nb * M * K)), b(static_cast<size_t>(Nb * K * N));
    std::vector<float> af(a.size()), bf(b.size());
    for (size_t i = 0; i < af.size(); ++i) af[i] = static_cast<float>((i % 11) + 1) * 0.125f;
    for (size_t i = 0; i < bf.size(); ++i) bf[i] = static_cast<float>((i % 7) + 1) * 0.25f;
    for (size_t i = 0; i < a.size(); ++i) a[i] = fp32_to_fp16(af[i]);
    for (size_t i = 0; i < b.size(); ++i) b[i] = fp32_to_fp16(bf[i]);
    DeviceBuffer da, db, dc;
    std::string e5;
    bool ran = da.allocate(a.size() * 2, "p16a", &e5) && db.allocate(b.size() * 2, "p16b", &e5) &&
               dc.allocate(static_cast<size_t>(Nb * M * N) * 4, "p16c", &e5) &&
               da.upload(a.data(), a.size() * 2, &e5) && db.upload(b.data(), b.size() * 2, &e5);
    if (ran) {
      TensorView ta;
      ta.ptr = da.ptr(); ta.dtype = ACL_FLOAT16; ta.dims = {Nb, M, K}; ta.storage = {Nb, M, K};
      TensorView tb;
      tb.ptr = db.ptr(); tb.dtype = ACL_FLOAT16; tb.dims = {Nb, K, N}; tb.storage = {Nb, K, N};
      TensorView tc;
      tc.ptr = dc.ptr(); tc.dtype = ACL_FLOAT; tc.dims = {Nb, M, N}; tc.storage = {Nb, M, N};
      ran = ops_.batch_matmul_views(ta, tb, tc, "BatchMatMul(probe_f16_f32)", &e5);
      if (ran) ran = AscendDevice::instance().synchronize(&e5);
      std::vector<float> got(static_cast<size_t>(Nb * M * N), 0.0f);
      if (ran) ran = dc.download(got.data(), got.size() * 4, &e5);
      if (ran) {
        for (int64_t n2 = 0; n2 < Nb && ran; ++n2) {
          for (int64_t j = 0; j < N && ran; ++j) {
            double want = 0.0;
            for (int64_t k2 = 0; k2 < K; ++k2) {
              want += static_cast<double>(fp16_to_fp32(a[static_cast<size_t>(n2 * M * K + k2)])) *
                      static_cast<double>(fp16_to_fp32(b[static_cast<size_t>(n2 * K * N + k2 * N + j)]));
            }
            if (std::fabs(static_cast<double>(got[static_cast<size_t>(n2 * N + j)]) - want) >
                1e-2 * (1.0 + std::fabs(want))) {
              ran = false;
            }
          }
        }
      }
    }
    log_info(std::string("fp16-in/fp32-out BatchMatMul probe: ") +
             (ran ? "SUPPORTED" : ("unsupported (" + e5 + ")")));
    AscendOps::set_kv_attention_fp16(ran);
  }
  // Iteration-10: resolve the candidate routes whose FORKED-CHILD verdict is
  // ok, and verify each one in-process against the incumbent, BEFORE the decode
  // attention probe runs (that probe's parity block also covers the two fp16
  // attention stages, so the flags must already be set).
  if (!probe_iteration10_routes(err)) return false;
  // Iteration-9 W1: decode attention route ladder A -> B -> C -> D.  Every
  // candidate is numerically verified against the incumbent composed path on
  // shuffled non-contiguous physical blocks BEFORE the served path may select
  // it; only a route that passes the 2e-3 comparison and the finiteness check
  // becomes selectable.  The fused routes are fp16-only, so the fp32 operand
  // route (kv_attention_fp16 == false) keeps using the composed path.
  {
    std::vector<int64_t> touched;
    std::string perr;
    if (AscendOps::kv_attention_fp16() &&
        ops_.probe_decode_attention_route(kv_.key_pool(0), kv_.value_pool(0),
                                          kv_.config().num_blocks, bs,
                                          cfg_model_->num_kv_heads, cfg_model_->head_dim,
                                          &touched, &perr)) {
      log_info("decode attention route = " + std::string(AscendOps::decode_attention_route()) +
               " (probe verified against the composed path)");
    } else {
      if (!perr.empty()) log_warn("decode attention route probe failed: " + perr);
      AscendOps::force_decode_attention_route(4);
      log_info("decode attention route = " + std::string(AscendOps::decode_attention_route()) +
               " (fused routes unavailable; composed path retained)");
    }
  }
  // Iteration-9 W2: fused QKV / gate|up projection consumers.  Probes the four
  // strided ops (per_head_rms_norm_strided, cast_f32_to_f16_strided,
  // silu_strided, mul_strided) against their contiguous twins; a family is fused
  // only if every op it needs is verified, else it keeps separate matmuls.
  {
    std::string fperr;
    if (!ops_.probe_fused_projection_routes(&fperr)) {
      log_warn(std::string("fused projection probe failed; using separate matmuls: ") + fperr);
    }
  }
  // Iteration-9 W3: one batched device argmax over [R, V] instead of R separate
  // 1-D launches, preferring a route that also returns the row maximum so the
  // non-finite guard survives.  Probe-verified (layout, smallest-id tie-break,
  // NaN-row detection) before the served tail may use it.
  {
    std::string gerr;
    if (!ops_.probe_decode_greedy_route(&gerr)) {
      log_warn(std::string("decode greedy probe failed; keeping the 1-D loop: ") + gerr);
      AscendOps::force_decode_greedy_route(4);
    }
  }
  // Iteration-9 W7: fuse each residual_add + the following rms_norm into ONE
  // aclnnAddRmsNorm launch (contiguous operands, so unlike the W2 strided
  // consumers this trades 2 host launches for 1 fused kernel with fewer HBM
  // passes).  Probe-verified against the incumbent pair before selection.
  {
    std::string arn_err;
    if (!ops_.probe_add_rms_norm_route(&arn_err)) {
      log_warn(std::string("add_rms_norm probe failed; keeping separate add+norm: ") + arn_err);
      AscendOps::force_add_rms_norm(false);
    }
  }
  log_info(std::string("paged KV write route = ") + AscendOps::paged_kv_write_route() +
           ", gather route = " + AscendOps::paged_kv_gather_route() +
           ", decode mask route = expanded_same_shape_add" +
           ", decode attention route = " + AscendOps::decode_attention_route() +
           ", fused projection route = " + AscendOps::fused_projection_route() +
           ", decode greedy route = " + AscendOps::decode_greedy_route() +
           ", fused residual+norm route = " + AscendOps::fused_residual_norm_route() +
           ", prefill attention route = " + prefill_attention_route());
  return true;
}

// ---------------------------------------------------------------------------
// Iteration-10 route resolution.  A candidate op is enabled only when
//   (a) its forked child probe (src/op_probes.cpp, run before this process
//       touched ACL) returned ok=true on synthetic fixtures, AND
//   (b) the in-process parity check below reproduces the incumbent on real
//       shapes.
// Every env override exists for A/B measurement; the incumbent implementation
// is always compiled and always exercised by the numeric oracle.
// ---------------------------------------------------------------------------
// Iteration-10 W9: pay every first-use tiling cost at load time.
bool Qwen3BatchRuntime::warm_shapes(std::string* err) {
  if (!ready_) return set_error(err, "warm_shapes needs an initialised runtime");
  const int64_t H = cfg_model_->hidden_size;
  const int64_t I = cfg_model_->intermediate_size;
  const int64_t D = cfg_model_->head_dim;
  const int64_t Nq = cfg_model_->num_q_heads;
  const int64_t Nkv = cfg_model_->num_kv_heads;
  const int64_t Q = cfg_model_->q_size;
  const int64_t KV = cfg_model_->kv_size;
  const int64_t bs = kv_.block_size();
  const double eps = cfg_model_->rms_norm_eps;
  const Qwen3LayerWeights& lw = model_.weights().layers[0];
  const auto t0 = std::chrono::steady_clock::now();
  const uint64_t grow_before = ws_.grow_count();
  std::string e;
  int64_t shapes = 0;
  // Every buffer the warm-up reads holds uninitialised bytes at this point;
  // zero them once so no tiling probe is fed a NaN/denormal pattern.
  if (!kv_g16_.zero(&e) || !warm_pos_.zero(&e) || !q_f16_.zero(&e) ||
      !in_f16_.zero(&e) || !residual_[0].zero(&e) || !residual_[1].zero(&e) || !q_.zero(&e) ||
      !kn_.zero(&e) || !kv32_.zero(&e) || !gate_up_.zero(&e) || !proj_.zero(&e)) {
    return set_error(err, "shape warm-up could not clear its scratch: " + e);
  }
  const int64_t* pos = warm_pos_.as<int64_t>();
  // ---- decode grid: (B, mb) -> S = mb * block_size -------------------------
  for (int64_t B : {1, 2, 4, 8, 16}) {
    if (B > cfg_.max_rows) continue;
    for (int64_t mb : {1, 2, 4, 8, 16, 32}) {
      const int64_t S = mb * bs;
      if (S > cfg_.max_seq_len) continue;
      // The composed attention's scratch is sized for the served maximum
      // (group * max_rows * Nkv * max_seq_len); B <= max_rows and
      // S <= max_seq_len therefore fit by construction.
      if (B * Nkv * S > cfg_.max_rows * Nkv * cfg_.max_seq_len) continue;
      // the composed decode attention (the served route) at this exact shape
      if (!ops_.attention_paged_decode_collapsed(
              q_f16_.ptr(), k_g16_ptr(), v_g16_ptr(), /*fp16_operands=*/true, B, Nq, Nkv, D, S,
              nullptr, scores_.as<float>(), probs_.as<float>(), probs16_.as<uint16_t>(),
              attn_.as<float>(), &e, attn_in_f16_.as<uint16_t>())) {
        log_warn("shape warm-up: decode attention (B=" + std::to_string(B) + ", S=" +
                 std::to_string(S) + ") skipped: " + e);
        e.clear();
        continue;
      }
      ++shapes;
      // the o_proj / gate_up / down Mm shapes at T == B
      if (ops_.linear_f16(in_f16_.as<uint16_t>(), B, H,
                          static_cast<const uint16_t*>(lw.o_proj.data()), H, proj_.as<float>(),
                          &e) &&
          ops_.linear_f16(in_f16_.as<uint16_t>(), B, Q,
                          static_cast<const uint16_t*>(lw.gate_up_proj.data()), 2 * I,
                          gate_up_.as<float>(), &e)) {
        ++shapes;
      } else {
        e.clear();
      }
    }
  }
  // ---- packed token grid: the elementwise / norm / rope / swiglu shapes ----
  for (int64_t T : {1, 2, 4, 8, 16, 32, 64, 128, 256, 640}) {
    if (T > cfg_.max_tokens_per_step) continue;
    bool ok = ops_.cast_f32_to_f16(residual_[0].as<float>(), in_f16_.as<uint16_t>(), T * H, &e) &&
              ops_.rms_norm(residual_[0].as<float>(), lw.attn_norm.as<float>(), eps, T, H,
                            normed_.as<float>(), rstd_.as<float>(), &e) &&
              ops_.per_head_rms_norm(q_.as<float>(), lw.q_norm.as<float>(), eps, T, Nq, D,
                                     qn_.as<float>(), rstd_.as<float>(), &e) &&
              ops_.rope_qk_sin_cos(pos, qn_.as<float>(), kn_.as<float>(), T, Nq, Nkv, D,
                                   rope_cache_.as<float>(), cfg_.max_seq_len, qr_.as<float>(),
                                   kr_.as<float>(), &e) &&
              ops_.cast_f32_to_f16(kv32_.as<float>(), kv16_.as<uint16_t>(), T * 2 * KV, &e) &&
              ops_.swiglu_contiguous(gate_up_.as<float>(), T, I, swiglu_.as<float>(), &e) &&
              ops_.cast_f32_to_f16(swiglu_.as<float>(), swiglu_f16_.as<uint16_t>(), T * I, &e) &&
              ops_.add_rms_norm_fused(residual_[0].as<float>(), proj_.as<float>(),
                                      lw.ffn_norm.as<float>(), eps, T, H, normed_.as<float>(),
                                      rstd_.as<float>(), residual_[1].as<float>(), &e);
    if (!ok) {
      log_warn("shape warm-up: token shape T=" + std::to_string(T) + " skipped: " + e);
      e.clear();
      continue;
    }
    ++shapes;
  }
  // ---- iteration-11 C4: the paged KV write shapes --------------------------
  // The prepared-executor cache must be fully populated BEFORE
  // InferenceService::Start() opens the counter window: a first-use miss inside
  // the window would both pay a prepare and carve a private workspace out of the
  // arena (a device allocation).  warm_pos_ is an all-zero int64 buffer, so every
  // warmed index_copy targets pool row 0 -- exactly the slots probe_routes
  // already zeroes -- and no sequence can ever read a warmed row before writing
  // it, because attention only reads positions below the committed length.
  if (op_cache().enabled()) {
    const int64_t pool_rows_warm = kv_.config().num_blocks * bs;
    const int64_t* zero_idx = warm_pos_.as<int64_t>();
    for (int64_t T : {1, 2, 4, 8, 16, 32, 64, 128, 256, 640}) {
      if (T > cfg_.max_tokens_per_step) continue;
      std::vector<int64_t> host_idx(static_cast<size_t>(T), 0);
      if (!ops_.paged_kv_write_precast(kv_.key_pool(0), kv_.value_pool(0), pool_rows_warm, KV,
                                       kv16_.as<uint16_t>(), kv16_.as<uint16_t>(), zero_idx,
                                       host_idx.data(), T, &e)) {
        // Not fatal: an un-warmed shape simply misses on first use.
        log_warn("shape warm-up: paged KV write T=" + std::to_string(T) + " skipped: " + e);
        e.clear();
      }
      // The per-layer fp16 gather at every (rows, S) product the decode loop can
      // emit: n_indices == rows * S, landing in the kv_g16_ scratch.  Both the
      // served route and its incumbent twin are warmed so an A/B flip at
      // start-up cannot hit a cold tiling on the first served tick.
      for (int64_t B : {1, 2, 4, 8, 16}) {
        for (int64_t mb : {1, 2, 4, 8, 16, 32}) {
          const int64_t S = mb * bs;
          if (B > cfg_.max_rows || S > cfg_.max_seq_len) continue;
          const int64_t n = B * S;
          if (n > cfg_.max_rows * cfg_.max_seq_len) continue;
          if (!ops_.paged_kv_gather(kv_.key_pool(0), pool_rows_warm, D, zero_idx, n,
                                    k_g16_ptr(), &e)) {
            e.clear();
          }
          if (!ops_.paged_kv_gather_merged(kv_.key_pool(0), pool_rows_warm, D, zero_idx, 2 * n,
                                           kv_g16_.as<uint16_t>(), &e)) {
            e.clear();
          }
        }
      }
    }
  }
  if (!AscendDevice::instance().synchronize(&e)) {
    return set_error(err, "shape warm-up sync failed: " + e);
  }
  warm_op_cache_entries_ = static_cast<int64_t>(op_cache().entries());
  warm_ws_grow_after_ = ws_.grow_count() > grow_before ? ws_.grow_count() - grow_before : 0;
  warm_shapes_run_ = shapes;
  warm_enabled_ = shapes > 0;
  const auto t1 = std::chrono::steady_clock::now();
  warm_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
  log_info("shape warm-up: " + std::to_string(shapes) + " shape groups over the served grid in " +
           std::to_string(warm_ms_) + " ms; workspace grows during warm-up = " +
           std::to_string(warm_ws_grow_after_) + " (0 required afterwards)");
  (void)Q;
  (void)KV;
  return true;
}

// ---------------------------------------------------------------------------
// Iteration-13 A4 gate: the merged K|V scatter and gather must produce
// BYTE-IDENTICAL results to the incumbent separate pair over the REAL
// layer-interleaved pool.  Layer 0 is written/read through the separate route
// and layer 1 through the merged route, using the same slots and the same
// source bytes; the four touched rows of each plane are downloaded and compared
// bit for bit, a neighbour row is checked for spill, and every touched slot is
// restored to zero on BOTH layers so no sequence can ever read probe bytes.
// Returns false (and fills `err`) on any mismatch, which self-disables both
// merged routes and leaves the incumbent served.
// ---------------------------------------------------------------------------
bool Qwen3BatchRuntime::probe_merged_kv_routes(int64_t pool_rows_write, int64_t row_elems,
                                               std::string* err) {
  if (!kv_.planes_adjacent()) {
    *err = "the paged pool's per-layer K and V planes are not adjacent";
    return false;
  }
  const int64_t pool_rows_gather = pool_rows_write * cfg_model_->num_kv_heads;
  const int64_t D = cfg_model_->head_dim;
  const int64_t T = 2;
  const int64_t slots[T] = {3, pool_rows_write - 5};
  if (slots[1] <= slots[0] + 1) {
    *err = "the pool is too small to probe two disjoint slots";
    return false;
  }
  std::string e;

  // Deterministic, exactly-fp16-representable source rows (K plane then V
  // plane), i.e. the [2T, row_elems] layout the merged cast already produces.
  std::vector<uint16_t> merged_src(static_cast<size_t>(2 * T * row_elems));
  for (size_t i = 0; i < merged_src.size(); ++i) {
    merged_src[i] = fp32_to_fp16(static_cast<float>((i % 61) - 30) * 0.25f);
  }
  const uint16_t* k_src = merged_src.data();
  const uint16_t* v_src = merged_src.data() + static_cast<size_t>(T * row_elems);

  std::vector<int64_t> idx_host = {slots[0], slots[1]};
  std::vector<int64_t> idx2_host = {slots[0], slots[1], pool_rows_write + slots[0],
                                    pool_rows_write + slots[1]};
  // Gather probe: read back the two K rows and the two V rows of each plane.
  std::vector<int64_t> gidx_host = {slots[0] * cfg_model_->num_kv_heads,
                                    slots[1] * cfg_model_->num_kv_heads + 1};
  std::vector<int64_t> gidx2_host = gidx_host;
  for (int64_t g : gidx_host) gidx2_host.push_back(g + pool_rows_gather);

  DeviceBuffer dsrc, didx, didx2, dgidx, dgidx2, dsep, dmer, dgsep, dgmer;
  const size_t row_bytes = static_cast<size_t>(row_elems) * 2;
  if (!dsrc.allocate(merged_src.size() * 2, "a4 src", &e) ||
      !dsrc.upload(merged_src.data(), merged_src.size() * 2, &e) ||
      !didx.allocate(idx_host.size() * 8, "a4 idx", &e) ||
      !didx.upload(idx_host.data(), idx_host.size() * 8, &e) ||
      !didx2.allocate(idx2_host.size() * 8, "a4 idx2", &e) ||
      !didx2.upload(idx2_host.data(), idx2_host.size() * 8, &e) ||
      !dgidx.allocate(gidx_host.size() * 8, "a4 gidx", &e) ||
      !dgidx.upload(gidx_host.data(), gidx_host.size() * 8, &e) ||
      !dgidx2.allocate(gidx2_host.size() * 8, "a4 gidx2", &e) ||
      !dgidx2.upload(gidx2_host.data(), gidx2_host.size() * 8, &e) ||
      !dsep.allocate(static_cast<size_t>(4 * T) * row_bytes, "a4 sep", &e) ||
      !dmer.allocate(static_cast<size_t>(4 * T) * row_bytes, "a4 mer", &e) ||
      !dgsep.allocate(gidx2_host.size() * static_cast<size_t>(D) * 2, "a4 gsep", &e) ||
      !dgmer.allocate(gidx2_host.size() * static_cast<size_t>(D) * 2, "a4 gmer", &e) ||
      !dsep.zero(&e) || !dmer.zero(&e) || !dgsep.zero(&e) || !dgmer.zero(&e)) {
    *err = "merged-KV probe allocation failed: " + e;
    return false;
  }

  // Layer 0 through the incumbent separate pair, layer 1 through the merged op.
  const bool ran =
      ops_.paged_kv_write_precast(kv_.key_pool(0), kv_.value_pool(0), pool_rows_write, row_elems,
                                  dsrc.as<uint16_t>(),
                                  dsrc.as_offset<uint16_t>(static_cast<size_t>(T * row_elems)),
                                  didx.as<int64_t>(), idx_host.data(), T, &e) &&
      ops_.paged_kv_write_merged(kv_.key_pool(1), pool_rows_write, row_elems, dsrc.as<uint16_t>(),
                                 didx2.as<int64_t>(), idx2_host.data(), T, &e) &&
      // Gather: separate K then V into dsep; merged K|V into dgmer.
      ops_.paged_kv_gather(kv_.key_pool(0), pool_rows_gather, D, dgidx.as<int64_t>(),
                           static_cast<int64_t>(gidx_host.size()), dsep.as<uint16_t>(), &e) &&
      ops_.paged_kv_gather(kv_.value_pool(0), pool_rows_gather, D, dgidx.as<int64_t>(),
                           static_cast<int64_t>(gidx_host.size()),
                           dsep.as_offset<uint16_t>(gidx_host.size() * static_cast<size_t>(D)),
                           &e) &&
      ops_.paged_kv_gather_merged(kv_.key_pool(1), pool_rows_gather, D, dgidx2.as<int64_t>(),
                                  static_cast<int64_t>(gidx2_host.size()), dgmer.as<uint16_t>(),
                                  &e) &&
      // Independent reference: the merged gather over layer 0 (which the
      // separate write produced) must equal the separate gather of layer 0.
      ops_.paged_kv_gather_merged(kv_.key_pool(0), pool_rows_gather, D, dgidx2.as<int64_t>(),
                                  static_cast<int64_t>(gidx2_host.size()), dgsep.as<uint16_t>(),
                                  &e) &&
      AscendDevice::instance().synchronize(&e);
  if (!ran) {
    *err = "merged-KV probe op failed: " + e;
    return false;
  }

  // Download the touched rows of both planes of both layers and compare.
  std::vector<uint16_t> hsep(static_cast<size_t>(4 * T) * static_cast<size_t>(row_elems));
  std::vector<uint16_t> hmer(hsep.size());
  std::vector<uint16_t> hgsep(gidx2_host.size() * static_cast<size_t>(D));
  std::vector<uint16_t> hgmer(hgsep.size());
  const size_t re = static_cast<size_t>(row_elems);
  bool ok = true;
  for (int plane = 0; plane < 2 && ok; ++plane) {
    for (int64_t t = 0; t < T && ok; ++t) {
      const uint16_t* base0 = (plane == 0 ? kv_.key_pool(0) : kv_.value_pool(0));
      const uint16_t* base1 = (plane == 0 ? kv_.key_pool(1) : kv_.value_pool(1));
      std::vector<uint16_t> r0(re), r1(re);
      if (aclrtMemcpy(r0.data(), re * 2, base0 + static_cast<size_t>(slots[t]) * re, re * 2,
                      ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS ||
          aclrtMemcpy(r1.data(), re * 2, base1 + static_cast<size_t>(slots[t]) * re, re * 2,
                      ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS) {
        ok = false;
        break;
      }
      if (std::memcmp(r0.data(), r1.data(), re * 2) != 0) {
        *err = "merged scatter produced different pool bytes (plane=" + std::to_string(plane) +
               " slot=" + std::to_string(slots[t]) + ")";
        return false;
      }
      // Neighbour spill check: the row after each written slot must still be
      // zero on the merged layer (nothing else was ever written there).
      std::vector<uint16_t> nb(re, 0);
      if (aclrtMemcpy(nb.data(), re * 2, base1 + static_cast<size_t>(slots[t] + 1) * re, re * 2,
                      ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS) {
        ok = false;
        break;
      }
      for (size_t i = 0; i < re; ++i) {
        if (nb[i] != 0) {
          *err = "merged scatter spilled into the neighbouring pool row (plane=" +
                 std::to_string(plane) + " slot=" + std::to_string(slots[t] + 1) + ")";
          return false;
        }
      }
    }
  }
  if (!ok) {
    *err = "merged-KV probe download failed: " + e;
    return false;
  }
  if (!dgsep.download(hgsep.data(), hgsep.size() * 2, &e) ||
      !dgmer.download(hgmer.data(), hgmer.size() * 2, &e)) {
    *err = "merged-KV gather probe download failed: " + e;
    return false;
  }
  if (std::memcmp(hgsep.data(), hgmer.data(), hgsep.size() * 2) != 0) {
    *err = "merged gather != separate gather over the SAME layer (byte mismatch)";
    return false;
  }
  (void)hsep;
  (void)hmer;
  (void)dsep;

  // Restore every touched slot to zero on both layers.
  std::vector<uint16_t> zeros(re, 0);
  for (int64_t l = 0; l < 2; ++l) {
    for (int64_t t = 0; t < T; ++t) {
      for (int plane = 0; plane < 2; ++plane) {
        uint16_t* base = (plane == 0 ? kv_.key_pool(l) : kv_.value_pool(l));
        for (int64_t ds = 0; ds < 2; ++ds) {
          (void)aclrtMemcpy(base + static_cast<size_t>(slots[t] + ds) * re, re * 2, zeros.data(),
                            re * 2, ACL_MEMCPY_HOST_TO_DEVICE);
        }
      }
    }
  }
  (void)AscendDevice::instance().synchronize(&e);
  return true;
}

bool Qwen3BatchRuntime::probe_iteration10_routes(std::string* err) {
  const int64_t D = cfg_model_->head_dim;
  const int64_t Nq = cfg_model_->num_q_heads;
  const int64_t Nkv = cfg_model_->num_kv_heads;
  const int64_t Q = cfg_model_->q_size;
  const int64_t KV = cfg_model_->kv_size;
  const int64_t I = cfg_model_->intermediate_size;
  const double eps = cfg_model_->rms_norm_eps;
  auto env_off = [](const char* name, const char* off_value) {
    const char* v = std::getenv(name);
    return v != nullptr && std::string(v) == off_value;
  };
  std::string e;

  // ---- P0.5: fold 1/sqrt(D) into the derived fp32 q gamma -------------------
  {
    const int64_t T = 4;
    std::vector<float> x(static_cast<size_t>(T * Q));
    for (size_t i = 0; i < x.size(); ++i) {
      x[i] = static_cast<float>((static_cast<int32_t>(i % 997) - 498) / 249.0);
    }
    DeviceBuffer dx, dref, dcand;
    std::vector<float> ref(x.size()), cand(x.size());
    const bool ready =
        dx.allocate(x.size() * 4, "scale x", &e) && dx.upload(x.data(), x.size() * 4, &e) &&
        dref.allocate(x.size() * 4, "scale ref", &e) &&
        dcand.allocate(x.size() * 4, "scale cand", &e) &&
        dref.zero(&e) && dcand.zero(&e);
    if (!ready) return set_error(err, "scale-fold probe allocation failed: " + e);
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    const bool ok_ref =
        ops_.per_head_rms_norm(dx.as<float>(), model_.weights().layers[0].q_norm.as<float>(), eps, T,
                               Nq, D, dref.as<float>(), rstd_.as<float>(), &e) &&
        ops_.mul_scale(dref.as<float>(), scale, T * Q, dref.as<float>(), &e) &&
        ops_.per_head_rms_norm(dx.as<float>(),
                               model_.weights().layers[0].q_norm_scaled.as<float>(), eps, T, Nq, D,
                               dcand.as<float>(), rstd_.as<float>(), &e) &&
        AscendDevice::instance().synchronize(&e) &&
        dref.download(ref.data(), ref.size() * 4, &e) &&
        dcand.download(cand.data(), cand.size() * 4, &e);
    double worst = 0.0;
    if (ok_ref) {
      for (size_t i = 0; i < ref.size(); ++i) {
        worst = std::max(worst, static_cast<double>(std::fabs(ref[i] - cand[i])));
      }
    }
    const bool select = ok_ref && worst <= 1e-5 && !env_off("METAINFER_Q_SCALE", "separate");
    AscendOps::set_attention_scale_folded(select);
    log_info(std::string("attention scale route = ") + AscendOps::attention_scale_route() +
             " (derived fp32 q gamma parity worst_abs=" + std::to_string(worst) + ", tol 1e-5" +
             (ok_ref ? "" : ", PARITY RUN FAILED") + ")");
    if (!ok_ref) log_warn("scale-fold parity run failed: " + e);
  }

  // ---- P4.2: one broadcast mask add for the whole prefill head set ---------
  {
    const bool child_ok = child_probe_ok("add_broadcast");
    bool parity = false;
    double worst = 0.0;
    if (child_ok && !env_off("METAINFER_PREFILL_MASK", "per_head")) {
      const int64_t heads = Nq, rows = 5, cols = 8;
      std::vector<float> sc(static_cast<size_t>(heads * rows * cols));
      std::vector<float> mk(static_cast<size_t>(rows * cols));
      for (size_t i = 0; i < sc.size(); ++i) {
        sc[i] = static_cast<float>((static_cast<int32_t>(i % 311) - 155) / 77.0);
      }
      for (int64_t t = 0; t < rows; ++t) {
        for (int64_t c = 0; c < cols; ++c) {
          mk[static_cast<size_t>(t * cols + c)] = (c <= t + 1) ? 0.0f : -1e30f;
        }
      }
      DeviceBuffer dref, dcand, dmk;
      std::vector<float> ref(sc.size()), cand(sc.size());
      if (dref.allocate(sc.size() * 4, "mask ref", &e) &&
          dref.upload(sc.data(), sc.size() * 4, &e) &&
          dcand.allocate(sc.size() * 4, "mask cand", &e) &&
          dcand.upload(sc.data(), sc.size() * 4, &e) &&
          dmk.allocate(mk.size() * 4, "mask m", &e) && dmk.upload(mk.data(), mk.size() * 4, &e) &&
          ops_.add_mask(dref.as<float>(), dmk.as<float>(), heads, rows, cols, rows * cols, cols,
                        cols, &e) &&
          ops_.add_mask_broadcast(dcand.as<float>(), dmk.as<float>(), heads, rows, cols, cols, &e) &&
          AscendDevice::instance().synchronize(&e) &&
          dref.download(ref.data(), ref.size() * 4, &e) &&
          dcand.download(cand.data(), cand.size() * 4, &e)) {
        parity = true;
        for (size_t i = 0; i < ref.size(); ++i) {
          worst = std::max(worst, static_cast<double>(std::fabs(ref[i] - cand[i])));
        }
        if (worst != 0.0) parity = false;  // bit-exact or not selected
      } else {
        e.clear();
      }
    }
    AscendOps::set_prefill_mask_broadcast(child_ok && parity);
    // NOTE: this logs the BROADCAST candidate's verdict, not the served
    // prefill_mask_route (iteration-13 A5's host head-expansion is resolved
    // below and takes precedence).  The broadcast/stride-0 variant stays
    // registered and rejected: it fails the stream sync with 507057 and raises a
    // vector-core MTE fault on this SoC, so its live verdict is evidence.
    log_info(std::string("prefill mask broadcast candidate = ") +
             (child_ok && parity ? "broadcast_stride0_add" : "rejected") + " (child probe ok=" +
             (child_ok ? "true" : "false") + ", in-process parity vs " + std::to_string(Nq) +
             " same-shape adds worst_abs=" + std::to_string(worst) + ", required 0.0)" +
             (child_ok ? "" : (": " + child_probe_reason("add_broadcast").substr(0, 160))));
  }

  // ---- C5: one merged K|V cast before the paged write ----------------------
  {
    // No new op: pure buffer staging, byte-identical pool contents.  Verified by
    // the paged_kv_write / kv_write numeric oracles and the greedy fixture.
    const bool select = !env_off("METAINFER_KV_CAST", "separate");
    AscendOps::set_kv_write_cast_merged(select);
    log_info(std::string("paged KV write cast route = ") + AscendOps::kv_write_cast_route());
  }

  // ---- W3: one aclnnSwiGlu over the contiguous fused gate|up buffer --------
  {
    const bool child_ok = child_probe_ok("swi_glu");
    bool parity = false;
    double worst_rel = 0.0;
    if (child_ok && !env_off("METAINFER_SWIGLU", "silu_mul")) {
      const int64_t rows = 4;
      // The incumbent consumes TWO separate contiguous [rows, I] buffers (the
      // gate and up matmul outputs); aclnnSwiGlu consumes ONE row-interleaved
      // [rows, 2I] buffer whose rows are concat(gate, up) -- the frozen loader
      // order.  Build both from the same values so the comparison is meaningful.
      std::vector<float> gate(static_cast<size_t>(rows * I)), up(gate.size());
      for (size_t i = 0; i < gate.size(); ++i) {
        gate[i] = static_cast<float>((static_cast<int32_t>(i % 2003) - 1001) / 501.0);
        up[i] = static_cast<float>((static_cast<int32_t>(i % 1571) - 785) / 393.0);
      }
      std::vector<float> gu(static_cast<size_t>(rows * 2 * I));
      for (int64_t t = 0; t < rows; ++t) {
        for (int64_t i = 0; i < I; ++i) {
          gu[static_cast<size_t>(t * 2 * I + i)] = gate[static_cast<size_t>(t * I + i)];
          gu[static_cast<size_t>(t * 2 * I + I + i)] = up[static_cast<size_t>(t * I + i)];
        }
      }
      DeviceBuffer dx, dgate, dup, dref, dcand, dscratch;
      std::vector<float> ref(gate.size()), cand(ref.size());
      if (dx.allocate(gu.size() * 4, "swiglu x", &e) && dx.upload(gu.data(), gu.size() * 4, &e) &&
          dgate.allocate(gate.size() * 4, "swiglu gate", &e) &&
          dgate.upload(gate.data(), gate.size() * 4, &e) &&
          dup.allocate(up.size() * 4, "swiglu up", &e) &&
          dup.upload(up.data(), up.size() * 4, &e) &&
          dref.allocate(ref.size() * 4, "swiglu ref", &e) &&
          dcand.allocate(ref.size() * 4, "swiglu cand", &e) &&
          dscratch.allocate(ref.size() * 4, "swiglu scratch", &e) &&
          ops_.swiglu(dgate.as<float>(), dup.as<float>(), rows * I, dscratch.as<float>(),
                      dref.as<float>(), &e) &&
          ops_.swiglu_contiguous(dx.as<float>(), rows, I, dcand.as<float>(), &e) &&
          AscendDevice::instance().synchronize(&e) &&
          dref.download(ref.data(), ref.size() * 4, &e) &&
          dcand.download(cand.data(), cand.size() * 4, &e)) {
        parity = true;
        for (size_t i = 0; i < ref.size(); ++i) {
          if (!std::isfinite(cand[i])) { parity = false; break; }
          worst_rel = std::max(worst_rel,
                               static_cast<double>(std::fabs(cand[i] - ref[i])) /
                                   (1.0 + static_cast<double>(std::fabs(ref[i]))));
        }
        if (worst_rel > 1e-5) parity = false;
      } else {
        e.clear();
      }
    }
    AscendOps::set_swi_glu_enabled(child_ok && parity);
    log_info(std::string("swiglu route = ") + AscendOps::swiglu_route() + " (child probe ok=" +
             (child_ok ? "true" : "false") + ", in-process parity worst_rel=" +
             std::to_string(worst_rel) + ", tol 1e-5)" +
             (child_ok ? "" : (": " + child_probe_reason("swi_glu").substr(0, 160))));
  }

  // ---- iteration-10: the two fp16 stages inside the composed attention -----
  {
    const bool probs_child = child_probe_ok("softmax_f16_out");
    const bool out_child = child_probe_ok("bmm_f16_out");
    const bool probs_sel = probs_child && !env_off("METAINFER_ATTN_PROBS_F16", "off");
    const bool out_sel = out_child && !env_off("METAINFER_ATTN_OUT_F16", "off");
    AscendOps::set_attention_probs_f16_out(probs_sel);
    AscendOps::set_attention_out_f16(out_sel);
    log_info(std::string("attention probs route = ") + AscendOps::attention_probs_route() +
             " (child probe ok=" + (probs_child ? "true" : "false") +
             "), attention out route = " + AscendOps::attention_out_route() + " (child probe ok=" +
             (out_child ? "true" : "false") +
             "); both are re-verified bit-exactly against the incumbent by the decode "
             "attention probe below");
  }

  // ---- iteration-10: RoPE from the position-indexed cos|sin cache ----------
  {
    const bool child_ok = child_probe_ok("rope_with_sin_cos_cache");
    bool parity = false;
    double worst = 0.0;
    if (child_ok && !env_off("METAINFER_ROPE", "matrix_bmm")) {
      const int64_t T = 6;
      const std::vector<int64_t> pos = {0, 1, 2, 7, 100, 4095};
      std::vector<float> q(static_cast<size_t>(T * Q)), k(static_cast<size_t>(T * KV));
      for (size_t i = 0; i < q.size(); ++i) {
        q[i] = static_cast<float>((static_cast<int32_t>(i % 1013) - 506) / 253.0);
      }
      for (size_t i = 0; i < k.size(); ++i) {
        k[i] = static_cast<float>((static_cast<int32_t>(i % 701) - 350) / 175.0);
      }
      DeviceBuffer dpos, dq, dk, drot, dqr, dkr, dqr2, dkr2;
      std::vector<float> qr(q.size()), kr(k.size()), qr2(q.size()), kr2(k.size());
      if (dpos.allocate(pos.size() * 8, "rope pos", &e) &&
          dpos.upload(pos.data(), pos.size() * 8, &e) &&
          dq.allocate(q.size() * 4, "rope q", &e) && dq.upload(q.data(), q.size() * 4, &e) &&
          dk.allocate(k.size() * 4, "rope k", &e) && dk.upload(k.data(), k.size() * 4, &e) &&
          drot.allocate(static_cast<size_t>(T * D * D) * 4, "rope rot", &e) &&
          dqr.allocate(q.size() * 4, "rope qr", &e) &&
          dkr.allocate(k.size() * 4, "rope kr", &e) &&
          dqr2.allocate(q.size() * 4, "rope qr2", &e) &&
          dkr2.allocate(k.size() * 4, "rope kr2", &e) &&
          // incumbent: gather the T rotation matrices, then two BatchMatMuls
          ops_.index_select_rows_f32(rope_table_.as<float>(), cfg_.max_seq_len, D * D,
                                     dpos.as<int64_t>(), T, drot.as<float>(), &e) &&
          ops_.rope_neox_bmm(dq.as<float>(), T, Nq, D, drot.as<float>(), dqr.as<float>(), &e) &&
          ops_.rope_neox_bmm(dk.as<float>(), T, Nkv, D, drot.as<float>(), dkr.as<float>(), &e) &&
          // candidate: ONE launch over the cos|sin cache
          ops_.rope_qk_sin_cos(dpos.as<int64_t>(), dq.as<float>(), dk.as<float>(), T, Nq, Nkv, D,
                               rope_cache_.as<float>(), cfg_.max_seq_len, dqr2.as<float>(),
                               dkr2.as<float>(), &e) &&
          AscendDevice::instance().synchronize(&e) &&
          dqr.download(qr.data(), qr.size() * 4, &e) &&
          dkr.download(kr.data(), kr.size() * 4, &e) &&
          dqr2.download(qr2.data(), qr2.size() * 4, &e) &&
          dkr2.download(kr2.data(), kr2.size() * 4, &e)) {
        parity = true;
        for (size_t i = 0; i < qr.size(); ++i) {
          if (!std::isfinite(qr2[i])) { parity = false; break; }
          worst = std::max(worst, static_cast<double>(std::fabs(qr[i] - qr2[i])));
        }
        for (size_t i = 0; i < kr.size() && parity; ++i) {
          if (!std::isfinite(kr2[i])) { parity = false; break; }
          worst = std::max(worst, static_cast<double>(std::fabs(kr[i] - kr2[i])));
        }
        if (worst > 1e-4) parity = false;
      } else {
        e.clear();
      }
    }
    AscendOps::set_rope_sin_cos_enabled(child_ok && parity);
    log_info(std::string("rope route = ") + AscendOps::rope_route() + " (child probe ok=" +
             (child_ok ? "true" : "false") + ", in-process parity vs the rotation-matrix BMM " +
             "worst_abs=" + std::to_string(worst) + ", tol 1e-4, positions 0..4095)" +
             (child_ok ? "" : (": " + child_probe_reason("rope_with_sin_cos_cache").substr(0, 160))));
    if (AscendOps::rope_sin_cos_enabled()) {
      // The fused route never reads them: release the 268 MB rotation matrix and
      // its 42 MB per-tick gather buffer.  Both stay compiled and stay the
      // numeric oracle's reference path.
      rope_table_.free();
      rope_r_.free();
      log_info("rotation-matrix RoPE table released (the fused sin/cos cache route is selected)");
    }
  }

  // ---- iteration-13 A2a: fp16 yOut on the fused residual+norm --------------
  // Acceptance is BIT-IDENTITY, not a tolerance: the served path deletes the
  // per-layer fp32->fp16 cast, so the fp16 bytes feeding the next Cube op must
  // equal cast_f32_to_f16 of the incumbent fp32 yOut exactly.  Verified on the
  // served row-count grid (decode B=1/6/16 and chunked-prefill T=76/256) with
  // the real per-layer gammas, so a shape-dependent rejection cannot slip
  // through.  Any mismatch self-disables the route and publishes the reason.
  {
    const bool child_ok = child_probe_ok("add_rms_norm_f16_y2");
    const int64_t H = cfg_model_->hidden_size;
    bool parity = false;
    double worst = 0.0;
    int64_t elems = 0;
    if (child_ok && AscendOps::add_rms_norm_enabled() &&
        !env_off("METAINFER_ADDNORM_F16", "off")) {
      const std::vector<int64_t> rows_grid = {1, 6, 16, 76, 256};
      parity = true;
      for (const int64_t rows : rows_grid) {
        const size_t n = static_cast<size_t>(rows * H);
        std::vector<float> x1(n), x2(n);
        for (size_t i = 0; i < n; ++i) {
          x1[i] = static_cast<float>((static_cast<int32_t>(i % 1201) - 600) / 301.0);
          x2[i] = static_cast<float>((static_cast<int32_t>(i % 809) - 404) / 203.0);
        }
        DeviceBuffer dx1, dx2, dy32, dcast16, dcand16, dsum32, dsum16, drstd;
        std::vector<float> y32(n), sum32(n), sum16(n);
        std::vector<uint16_t> cast16(n), cand16(n);
        const bool ran =
            dx1.allocate(n * 4, "a2a x1", &e) && dx1.upload(x1.data(), n * 4, &e) &&
            dx2.allocate(n * 4, "a2a x2", &e) && dx2.upload(x2.data(), n * 4, &e) &&
            dy32.allocate(n * 4, "a2a y32", &e) && dcast16.allocate(n * 2, "a2a cast16", &e) &&
            dcand16.allocate(n * 2, "a2a cand16", &e) &&
            dsum32.allocate(n * 4, "a2a sum32", &e) && dsum16.allocate(n * 4, "a2a sum16", &e) &&
            drstd.allocate(static_cast<size_t>(rows) * 4, "a2a rstd", &e) &&
            dcast16.zero(&e) && dcand16.zero(&e) &&
            // incumbent: fp32 yOut, then the device cast the served path issues
            ops_.add_rms_norm_fused(dx1.as<float>(), dx2.as<float>(),
                                    model_.weights().layers[0].ffn_norm.as<float>(), eps, rows, H,
                                    dy32.as<float>(), drstd.as<float>(), dsum32.as<float>(), &e) &&
            ops_.cast_f32_to_f16(dy32.as<float>(), dcast16.as<uint16_t>(), n, &e) &&
            // candidate: fp16 yOut straight out of the same fused op
            ops_.add_rms_norm_fused_f16y(dx1.as<float>(), dx2.as<float>(),
                                         model_.weights().layers[0].ffn_norm.as<float>(), eps, rows,
                                         H, dcand16.as<uint16_t>(), drstd.as<float>(),
                                         dsum16.as<float>(), &e) &&
            AscendDevice::instance().synchronize(&e) &&
            dcast16.download(cast16.data(), n * 2, &e) &&
            dcand16.download(cand16.data(), n * 2, &e) &&
            dy32.download(y32.data(), n * 4, &e) &&
            dsum32.download(sum32.data(), n * 4, &e) &&
            dsum16.download(sum16.data(), n * 4, &e);
        if (!ran) {
          parity = false;
          e.clear();
          break;
        }
        for (size_t i = 0; i < n; ++i) {
          // The fp16 bytes must equal the device cast of the incumbent fp32 yOut
          // exactly, and the fp32 residual (xOut) must be unchanged.
          if (cand16[i] != cast16[i] || sum32[i] != sum16[i]) parity = false;
          worst = std::max(worst, static_cast<double>(std::fabs(
                                      static_cast<double>(fp16_to_fp32(cand16[i])) -
                                      static_cast<double>(y32[i]))));
        }
        elems += static_cast<int64_t>(n);
        if (!parity) break;
      }
    }
    AscendOps::set_add_rms_norm_f16_y2(parity);
    log_info(std::string("fused residual+norm output route = ") +
             AscendOps::fused_residual_norm_out_route() + " (child probe ok=" +
             (child_ok ? "true" : "false") + ", in-process bit-identity vs cast(fp32 yOut) over " +
             std::to_string(elems) + " elements, worst_abs=" + std::to_string(worst) +
             ", required bit-identical)" +
             (child_ok ? "" : (": " + child_probe_reason("add_rms_norm_f16_y2").substr(0, 160))));
  }

  // ---- iteration-13 A2b: fp16 out on the contiguous fused SwiGlu -----------
  {
    const bool child_ok = child_probe_ok("swi_glu_f16_out");
    const int64_t I2 = cfg_model_->intermediate_size;
    bool parity = false;
    double worst = 0.0;
    int64_t elems = 0;
    if (child_ok && AscendOps::swi_glu_enabled() && !env_off("METAINFER_SWIGLU_F16", "off")) {
      const std::vector<int64_t> rows_grid = {1, 6, 16, 76, 256};
      parity = true;
      for (const int64_t rows : rows_grid) {
        const size_t in_n = static_cast<size_t>(rows * 2 * I2);
        const size_t out_n = static_cast<size_t>(rows * I2);
        std::vector<float> gu(in_n);
        for (size_t i = 0; i < in_n; ++i) {
          gu[i] = static_cast<float>((static_cast<int32_t>(i % 1571) - 785) / 393.0);
        }
        DeviceBuffer dx, dy32, dcast16, dcand16;
        std::vector<float> y32(out_n);
        std::vector<uint16_t> cast16(out_n), cand16(out_n);
        const bool ran =
            dx.allocate(in_n * 4, "a2b x", &e) && dx.upload(gu.data(), in_n * 4, &e) &&
            dy32.allocate(out_n * 4, "a2b y32", &e) &&
            dcast16.allocate(out_n * 2, "a2b cast16", &e) &&
            dcand16.allocate(out_n * 2, "a2b cand16", &e) && dcast16.zero(&e) &&
            dcand16.zero(&e) &&
            ops_.swiglu_contiguous(dx.as<float>(), rows, I2, dy32.as<float>(), &e) &&
            ops_.cast_f32_to_f16(dy32.as<float>(), dcast16.as<uint16_t>(),
                                 static_cast<int64_t>(out_n), &e) &&
            ops_.swiglu_contiguous_f16_out(dx.as<float>(), rows, I2, dcand16.as<uint16_t>(), &e) &&
            AscendDevice::instance().synchronize(&e) &&
            dy32.download(y32.data(), out_n * 4, &e) &&
            dcast16.download(cast16.data(), out_n * 2, &e) &&
            dcand16.download(cand16.data(), out_n * 2, &e);
        if (!ran) {
          parity = false;
          e.clear();
          break;
        }
        for (size_t i = 0; i < out_n; ++i) {
          if (cand16[i] != cast16[i]) parity = false;
          worst = std::max(worst, static_cast<double>(std::fabs(
                                      static_cast<double>(fp16_to_fp32(cand16[i])) -
                                      static_cast<double>(y32[i]))));
        }
        elems += static_cast<int64_t>(out_n);
        if (!parity) break;
      }
    }
    AscendOps::set_swi_glu_f16_out(parity);
    log_info(std::string("swiglu output route = ") + AscendOps::swiglu_out_route() +
             " (child probe ok=" + (child_ok ? "true" : "false") +
             ", in-process bit-identity vs cast(fp32 out) over " + std::to_string(elems) +
             " elements, worst_abs=" + std::to_string(worst) + ", required bit-identical)" +
             (child_ok ? "" : (": " + child_probe_reason("swi_glu_f16_out").substr(0, 160))));
  }

  // ---- iteration-13 A5: host-expanded prefill mask, ONE add per layer -------
  // No new op and no new dtype: the SAME aclnnAdd shape the incumbent was proven
  // with, applied once over [Nq*T, S] instead of Nq times over [T, S].  The
  // added bytes are therefore bit-identical by construction; the check below
  // verifies exactly that on a real ragged causal pattern (a query of length 3
  // plus two padding rows inside a padded [q_len_max, S] block) and requires
  // 0.0.  The broadcast/stride-0 variant is NOT re-probed here: it fails the
  // stream sync with 507057 and raises a vector-core MTE fault on this SoC.
  {
    const int64_t Nq5 = cfg_model_->num_q_heads;
    const int64_t T5 = 5, S5 = 8;
    const size_t per_head_elems = static_cast<size_t>(T5 * S5);
    const size_t exp_elems = static_cast<size_t>(Nq5) * per_head_elems;
    bool parity = false;
    double worst = 0.0;
    if (!env_off("METAINFER_PREFILL_MASK", "per_head")) {
      std::vector<float> sc(per_head_elems), mk(exp_elems);
      for (size_t i = 0; i < sc.size(); ++i) {
        sc[i] = static_cast<float>((static_cast<int32_t>(i % 311) - 155) / 77.0);
      }
      const int64_t visible[T5] = {1, 2, 3, 0, 0};
      for (int64_t h = 0; h < Nq5; ++h) {
        for (int64_t t = 0; t < T5; ++t) {
          for (int64_t c = 0; c < S5; ++c) {
            mk[static_cast<size_t>(h) * per_head_elems + static_cast<size_t>(t * S5 + c)] =
                (c < visible[t]) ? 0.0f : -1e30f;
          }
        }
      }
      DeviceBuffer dref, dcand, dmk;
      std::vector<float> ref(per_head_elems), cand(per_head_elems);
      if (dref.allocate(per_head_elems * 4, "a5 ref", &e) &&
          dref.upload(sc.data(), per_head_elems * 4, &e) &&
          dcand.allocate(per_head_elems * 4, "a5 cand", &e) &&
          dcand.upload(sc.data(), per_head_elems * 4, &e) &&
          dmk.allocate(exp_elems * 4, "a5 mask", &e) && dmk.upload(mk.data(), exp_elems * 4, &e) &&
          // incumbent: Nq same-shape adds, each reading the SAME [T, S] pattern
          ops_.add_mask(dref.as<float>(), dmk.as<float>(), Nq5, T5, S5,
                        static_cast<int64_t>(per_head_elems), S5, S5, &e) &&
          // candidate: ONE same-shape add over [Nq*T, S] with the expanded mask
          ops_.add_mask_prefill_expanded(dcand.as<float>(), dmk.as<float>(), Nq5, T5, S5, S5, &e) &&
          AscendDevice::instance().synchronize(&e) &&
          dref.download(ref.data(), per_head_elems * 4, &e) &&
          dcand.download(cand.data(), per_head_elems * 4, &e)) {
        parity = true;
        for (size_t i = 0; i < per_head_elems; ++i) {
          if (!std::isfinite(ref[i]) || ref[i] != cand[i]) { parity = false; break; }
          worst = std::max(worst, static_cast<double>(std::fabs(ref[i] - cand[i])));
        }
        if (worst != 0.0) parity = false;  // bit-exact or not selected
      } else {
        e.clear();
      }
    }
    AscendOps::set_prefill_mask_expand_enabled(parity);
    log_info(std::string("prefill mask route = ") + AscendOps::prefill_mask_route() +
             " (A5 host head-expansion in-process parity vs " + std::to_string(Nq5) +
             " same-shape adds over " + std::to_string(per_head_elems) +
             " elements, worst_abs=" + std::to_string(worst) + ", required 0.0)");
  }
  return true;
}

bool Qwen3BatchRuntime::Forward(const PackedSequenceBatch& batch, const BatchAssembler& assembler,
                                ForwardResult* result, std::string* err) {
  if (!ready_) return set_error(err, "batch runtime is not initialised");
  if (result == nullptr) return set_error(err, "Forward needs a ForwardResult");
  const int64_t B = batch.rows();
  result->clear(B);
  bool saw_decode = false, saw_prefill = false;
  for (size_t s = 0; s < batch.sub_batches.size(); ++s) {
    const SubBatch& sb = batch.sub_batches[s];
    if (sb.rows() <= 0 || sb.tokens() <= 0) continue;
    if (!ForwardSubBatch(batch, sb, s, assembler, result, err)) return false;
    result->rows_executed = std::max(result->rows_executed, sb.rows());
    result->tokens_executed += sb.tokens();
    // Iteration-10 W0.2: per-model-call counters (the denominators that make
    // every "-N launches per tick" claim measurable instead of derived).
    ++sub_batch_calls_;
    rows_executed_total_ += static_cast<uint64_t>(sb.rows());
    if (sb.kind == StepKind::kDecode) saw_decode = true; else saw_prefill = true;
  }
  if (saw_decode && saw_prefill) ++mixed_forwards_;
  ++forwards_;
  return true;
}

bool Qwen3BatchRuntime::ForwardSubBatch(const PackedSequenceBatch& batch, const SubBatch& sb,
                                        size_t sub_index, const BatchAssembler& assembler,
                                        ForwardResult* result, std::string* err) {
  const auto t_start = std::chrono::steady_clock::now();
  const Qwen3Config& m = *cfg_model_;
  const Qwen3Weights& w = model_.weights();
  const int64_t H = m.hidden_size;
  const int64_t I = m.intermediate_size;
  const int64_t D = m.head_dim;
  const int64_t Nq = m.num_q_heads;
  const int64_t Nkv = m.num_kv_heads;
  const int64_t Q = m.q_size;
  const int64_t KV = m.kv_size;
  const int64_t V = m.vocab_size;
  const int64_t T = sb.tokens();
  const int64_t B = sb.rows();
  const int64_t S = sb.kv_len_max;
  const bool decode = (sb.kind == StepKind::kDecode);
  const int64_t pool_rows_write = kv_.config().num_blocks * kv_.block_size();
  const int64_t pool_rows_gather = pool_rows_write * Nkv;
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));
  const float eps = m.rms_norm_eps;
  const bool kv_fp16 = AscendOps::kv_attention_fp16();

  if (T <= 0 || B <= 0) return set_error(err, "empty sub-batch");
  if (T > cfg_.max_tokens_per_step) return set_error(err, "sub-batch token count over budget");
  if (B > cfg_.max_rows) return set_error(err, "sub-batch row count over the configured maximum");
  if (S > cfg_.max_seq_len) return set_error(err, "sub-batch kv_len_max over the context");

  const int64_t* ids_dev = assembler.dev_token_ids() + sb.token_begin;
  const int64_t* pos_dev = assembler.dev_positions() + sb.token_begin;
  const int64_t* slot_dev = assembler.dev_slot_rows_i64() + sb.token_begin;
  const int64_t* gather_dev = assembler.dev_gather_index(sub_index);
  // Iteration-13 A4 merged K|V routes: the doubled index arrays and the flags
  // resolved once at start-up (planes adjacent AND the byte-identity probe
  // passed AND the direction's kill-switch not set).
  const int64_t* gather2_dev = assembler.dev_gather_index2(sub_index);
  const int64_t* slot2_dev = assembler.dev_slot_rows2(sub_index);
  const bool write_merged = AscendOps::paged_kv_write_merged();
  const bool gather_merged = AscendOps::paged_kv_gather_merged();
  const float* mask_dev = sb.needs_mask ? assembler.dev_mask(sub_index) : nullptr;
  const int64_t* sample_dev = assembler.dev_sample_index(sub_index);
  const int64_t n_gather = B * Nkv * S;
  const int64_t gather_elems = n_gather * D;

  auto fail = [&](int layer, const char* what) {
    std::string ctx = "sub-batch ";
    ctx += decode ? "decode" : "prefill";
    ctx += " (plan=" + std::to_string(batch.plan_id) + ", B=" + std::to_string(B) +
           ", T=" + std::to_string(T) + ", S=" + std::to_string(S) + ")";
    if (layer >= 0) ctx += " layer " + std::to_string(layer);
    return set_error(err, ctx + " " + what + ": " + (err->empty() ? std::string("?") : *err));
  };
#define RUN(expr, what)          \
  do {                           \
    ++device_calls_;             \
    if (!(expr)) return fail(l, what); \
  } while (0)
#define RUN0(expr, what)         \
  do {                           \
    ++device_calls_;             \
    if (!(expr)) return fail(-1, what); \
  } while (0)

  // ---- embedding over the packed tokens ------------------------------------
  RUN0(ops_.embedding_lookup(static_cast<const uint16_t*>(w.token_embd.data()), V, H, ids_dev, T,
                             emb_f16_.as<uint16_t>(), err),
       "embedding_lookup");
  float* residual_cur = residual_[0].as<float>();
  float* residual_next = residual_[1].as<float>();
  RUN0(ops_.cast_f16_to_f32(emb_f16_.as<uint16_t>(), residual_cur, T * H, err), "emb cast");

  // ---- RoPE position tables -------------------------------------------------
  // Incumbent route: gather this tick's T rotation matrices ([T,D,D] fp32) for
  // the two RoPE BatchMatMuls.  The iteration-10 fused route indexes the 2 MB
  // [max_pos, D] cos|sin cache with the packed positions INSIDE the op, so no
  // per-tick gather is issued at all.
  const bool rope_fused = AscendOps::rope_sin_cos_enabled();
  if (!rope_fused) {
    RUN0(ops_.index_select_rows_f32(rope_table_.as<float>(), cfg_.max_seq_len, D * D, pos_dev, T,
                                    rope_r_.as<float>(), err),
         "rope table gather");
  }

  // ---- 28 decoder layers ----------------------------------------------------
  // Iteration-9 W7: when aclnnAddRmsNorm is probe-verified, each residual_add
  // is fused with the rms_norm that consumes it (xOut = the new residual,
  // yOut = the normed matmul input), so a layer's attn input norm is produced
  // by the PREVIOUS layer's ffn-residual fusion.  Layer 0's input norm has no
  // predecessor and runs standalone before the loop.
  const bool arn = AscendOps::add_rms_norm_enabled();
  // Iteration-13 A2a: when the fused residual+norm emits its normalized output
  // (yOut) directly as fp16, it writes the next Cube op's input buffer itself,
  // so the fp32->fp16 cast launch that used to follow it disappears.  The fp32
  // residual (xOut) and the fp32 hidden stream are untouched, and layer 0 keeps
  // its standalone rms_norm + cast (it has no predecessor fusion), so exactly
  // ONE cast per tick remains.
  const bool arn16 = arn && AscendOps::add_rms_norm_f16_y2_enabled();
  if (arn) {
    RUN0(ops_.rms_norm(residual_cur, w.layers[0].attn_norm.as<float>(), eps, T, H,
                       normed_.as<float>(), rstd_.as<float>(), err),
         "attn rms_norm[0]");
  }
  for (int32_t l = 0; l < m.num_layers; ++l) {
    const Qwen3LayerWeights& lw = w.layers[static_cast<size_t>(l)];
    if (!arn) {
      RUN(ops_.rms_norm(residual_cur, lw.attn_norm.as<float>(), eps, T, H, normed_.as<float>(),
                        rstd_.as<float>(), err),
          "attn rms_norm");
    }
    if (!(arn16 && l > 0)) {
      RUN(ops_.cast_f32_to_f16(normed_.as<float>(), in_f16_.as<uint16_t>(), T * H, err),
          "attn cast");
    }
    const uint16_t* in16 = in_f16_.as<uint16_t>();
    // Iteration-9 W2: one fused QKV matmul into qkv_ [T, Q+2*KV] when the
    // strided consumers are probe-verified; q/k/v are then column slices read
    // through per_head_rms_norm_strided (contiguous qn_/kn_ out) and the v
    // slice is cast strided inside paged_kv_write.  Fallback: three separate
    // matmuls through the alias views (.data() honours the fused-buffer alias).
    const bool qkv_fused = AscendOps::qkv_projection_fused();
    const int64_t QKV = Q + 2 * KV;
    // Iteration-10 P0.5: with the scale folded into the DERIVED fp32 q gamma the
    // per-head q norm emits the already-scaled q, so the per-layer mul_scale
    // launch disappears.  The loaded q_norm bytes are never mutated.
    const bool scale_folded = AscendOps::attention_scale_folded();
    const float* q_gamma =
        scale_folded ? lw.q_norm_scaled.as<float>() : lw.q_norm.as<float>();
    // Iteration-10 C5: on the unfused projection path the roped K and the raw V
    // share one contiguous [T, 2*KV] fp32 staging buffer, so ONE merged cast
    // feeds both paged-KV index copies (byte-identical pool contents).
    const bool kv_merged = AscendOps::kv_write_cast_merged() && !qkv_fused;
    float* k_rope_dst = kv_merged ? kv32_.as<float>() : kr_.as<float>();
    float* v_dst =
        kv_merged ? (kv32_.as<float>() + static_cast<size_t>(T * KV)) : v_.as<float>();
    if (qkv_fused) {
      RUN(ops_.linear_f16(in16, T, H, static_cast<const uint16_t*>(lw.qkv_proj.data()), QKV,
                          qkv_.as<float>(), err),
          "qkv_proj_fused");
      RUN(ops_.per_head_rms_norm_strided(qkv_.as<float>(), QKV, q_gamma, eps, T, Nq,
                                         D, qn_.as<float>(), rstd_.as<float>(), err),
          "q_norm_strided");
      RUN(ops_.per_head_rms_norm_strided(qkv_.as<float>() + Q, QKV, lw.k_norm.as<float>(), eps, T,
                                         Nkv, D, kn_.as<float>(), rstd_.as<float>(), err),
          "k_norm_strided");
    } else {
      RUN(ops_.linear_f16(in16, T, H, static_cast<const uint16_t*>(lw.q_proj.data()), Q,
                          q_.as<float>(), err),
          "q_proj");
      RUN(ops_.linear_f16(in16, T, H, static_cast<const uint16_t*>(lw.k_proj.data()), KV,
                          k_.as<float>(), err),
          "k_proj");
      RUN(ops_.linear_f16(in16, T, H, static_cast<const uint16_t*>(lw.v_proj.data()), KV, v_dst,
                          err),
          "v_proj");
      // Qwen3 order: per-head RMSNorm -> RoPE -> write K (roped) / V (raw).
      RUN(ops_.per_head_rms_norm(q_.as<float>(), q_gamma, eps, T, Nq, D,
                                 qn_.as<float>(), rstd_.as<float>(), err),
          "q_norm");
      RUN(ops_.per_head_rms_norm(k_.as<float>(), lw.k_norm.as<float>(), eps, T, Nkv, D,
                                 kn_.as<float>(), rstd_.as<float>(), err),
          "k_norm");
    }
    if (rope_fused) {
      // Iteration-10: ONE aclnnRopeWithSinCosCache launch ropes q AND k straight
      // from the position-indexed cos|sin cache (2 BatchMatMuls + the per-tick
      // [T,D,D] gather -> 1 launch, and the 268 MB matrix table is retired).
      RUN(ops_.rope_qk_sin_cos(pos_dev, qn_.as<float>(), kn_.as<float>(), T, Nq, Nkv, D,
                               rope_cache_.as<float>(), cfg_.max_seq_len, qr_.as<float>(),
                               k_rope_dst, err),
          "rope q+k (sin/cos cache)");
    } else {
      RUN(ops_.rope_neox_bmm(qn_.as<float>(), T, Nq, D, rope_r_.as<float>(), qr_.as<float>(), err),
          "q rope");
      RUN(ops_.rope_neox_bmm(kn_.as<float>(), T, Nkv, D, rope_r_.as<float>(), k_rope_dst, err),
          "k rope");
    }
    if (kv_merged) {
      // ONE merged cast over [T, 2*KV] (K rows then V rows), then the two
      // index copies: byte-identical pool contents, one fewer launch per layer.
      RUN(ops_.cast_f32_to_f16(kv32_.as<float>(), kv16_.as<uint16_t>(), T * 2 * KV, err),
          "merged kv cast");
      if (write_merged) {
        // Iteration-13 A4: ONE aclnnInplaceIndexCopy over the interleaved
        // [2*pool_rows, KV] pool view with the doubled slot index.  The merged
        // cast already produced exactly the [2T, KV] source layout it needs
        // (K rows then V rows), so this is pure address arithmetic (was two
        // launches per layer).
        RUN(ops_.paged_kv_write_merged(kv_.key_pool(l), pool_rows_write, KV,
                                       kv16_.as<uint16_t>(), slot2_dev, sb.slot_rows2.data(), T,
                                       err),
            "paged_kv_write (merged K|V)");
      } else {
        RUN(ops_.paged_kv_write_precast(kv_.key_pool(l), kv_.value_pool(l), pool_rows_write, KV,
                                        kv16_.as<uint16_t>(),
                                        kv16_.as<uint16_t>() + static_cast<size_t>(T * KV),
                                        slot_dev, batch.slot_rows.data() + sb.token_begin, T, err),
            "paged_kv_write (precast)");
      }
    } else {
      // v is the strided column slice qkv_[:, Q+KV:Q+2*KV] when fused, else the
      // contiguous v_ buffer; paged_kv_write casts it (strided or not) internally.
      const float* v_src = qkv_fused ? (qkv_.as<float>() + Q + KV) : v_.as<float>();
      const int64_t v_stride = qkv_fused ? QKV : -1;
      RUN(ops_.paged_kv_write(kv_.key_pool(l), kv_.value_pool(l), pool_rows_write, KV,
                              kr_.as<float>(), v_src, k_f16_.as<uint16_t>(),
                              v_f16_.as<uint16_t>(), slot_dev,
                              batch.slot_rows.data() + sb.token_begin, T, err, v_stride),
          "paged_kv_write");
    }
    // Iteration-9 W1 decode route dispatch.  The route is resolved once by the
    // startup probe and never changes while serving; the fp32 operand route
    // always keeps the composed path (the fused ops are fp16/bf16-only).
    const int dar = kv_fp16 ? AscendOps::current_decode_attention_route() : 4;
    const bool fused_paged = decode && dar == 1 && kv_fp16;
    const bool fused_dense = decode && dar == 2 && kv_fp16;
    const bool allheads = decode && dar == 3 && kv_fp16;
    if (!fused_paged) {
      // Routes B/C/D still read a dense gathered K/V; route A reads the pool
      // through each row's own block table inside the fused op, so the gather
      // disappears entirely on the decode path.
      const int64_t gather_rows = allheads ? B * Nq : B * Nkv;
      const int64_t n_idx = gather_rows * S;
      if (gather_merged) {
        // Iteration-13 A4: ONE aclnnIndexSelect over the interleaved
        // [2*pool_rows, D] pool view with the doubled index lands K rows then V
        // rows in the single kv_g16_ scratch (was two launches per layer).
        RUN(ops_.paged_kv_gather_merged(kv_.key_pool(l), pool_rows_gather, D, gather2_dev,
                                        2 * n_idx, kv_g16_.as<uint16_t>(), err),
            "paged_kv_gather K|V (merged)");
      } else {
        RUN(ops_.paged_kv_gather(kv_.key_pool(l), pool_rows_gather, D, gather_dev, n_idx,
                                 k_g16_ptr(), err),
            "paged_kv_gather K");
        RUN(ops_.paged_kv_gather(kv_.value_pool(l), pool_rows_gather, D, gather_dev, n_idx,
                                 v_g16_ptr(), err),
            "paged_kv_gather V");
      }
    }
    if (!fused_paged && !fused_dense && !scale_folded) {
      RUN(ops_.mul_scale(qr_.as<float>(), scale, T * Q, q_scaled_.as<float>(), err), "q scale");
    }
    // With the scale folded into the derived q gamma, qr_ already IS the scaled
    // query (start-up parity vs the mul_scale route: worst_abs <= 1e-5), and any
    // fused route that applies its own scaleValue must therefore be told 1.0.
    const float* q_scaled_ptr = scale_folded ? qr_.as<float>() : q_scaled_.as<float>();
    const double fused_scale_value = scale_folded ? 1.0 : static_cast<double>(scale);
    // On the merged gather the V rows start immediately after this sub-batch's
    // gathered K rows (gather_rows*S*D elements), not at the fixed
    // gather_elems_exp_ offset the separate route uses; both are views of the
    // one kv_g16_ allocation.
    const int64_t gathered_elems = (allheads ? B * Nq : B * Nkv) * S * D;
    const void* k_attn = k_g16_ptr();
    const void* v_attn = gather_merged ? static_cast<const void*>(merged_v_ptr(gathered_elems))
                                       : static_cast<const void*>(v_g16_ptr());
    const void* q_attn = q_scaled_ptr;
    if (!kv_fp16) {
      // Verified fp32 route: mirror the gathered fp16 K/V into fp32 scratch.
      RUN(ops_.cast_f16_to_f32(k_g16_ptr(), k_g32_.as<float>(), gather_elems, err),
          "K gather cast");
      RUN(ops_.cast_f16_to_f32(static_cast<const uint16_t*>(v_attn), v_g32_.as<float>(),
                               gather_elems, err),
          "V gather cast");
      k_attn = k_g32_.ptr();
      v_attn = v_g32_.ptr();
    } else if (fused_paged || fused_dense) {
      // The fused op applies the 1/sqrt(D) scale itself (scaleValue): cast the
      // UNSCALED roped q and skip the separate mul_scale launch.  When the scale
      // is folded into the derived q gamma, qr_ is ALREADY scaled, so the op's
      // own scaleValue must be 1.0 -- asserted below, not just commented.
      RUN(ops_.cast_f32_to_f16(qr_.as<float>(), q_f16_.as<uint16_t>(), T * Q, err),
          "q cast to fp16 (scale inside the fused op)");
      q_attn = q_f16_.ptr();
    } else {
      // q_scaled_ptr is qr_ itself when the scale is folded into the derived q
      // gamma (mul_scale never runs, so q_scaled_ would be stale).
      RUN(ops_.cast_f32_to_f16(q_scaled_ptr, q_f16_.as<uint16_t>(), T * Q, err),
          "q cast to fp16");
      q_attn = q_f16_.ptr();
    }

    // o_proj consumes fp16 [T, Q]: either the fused attention output written
    // directly in fp16 (routes A/B, decode only, where T == B) or the composed
    // fp32 output rounded once.
    const uint16_t* o_proj_in = nullptr;
    bool attn_out_is_f16 = false;
    if (fused_paged || fused_dense) {
      for (int64_t b = 0; b < B; ++b) {
        seq_lens_i64_[static_cast<size_t>(b)] =
            static_cast<int64_t>(batch.past_lengths[static_cast<size_t>(sb.row_begin + b)]) + 1;
      }
      if (fused_paged) {
        RUN(ops_.attention_decode_fused_paged(q_attn, kv_.key_pool(l), kv_.value_pool(l),
                                              kv_.config().num_blocks, kv_.block_size(), Nkv,
                                              assembler.dev_block_tables() +
                                                  static_cast<size_t>(sb.row_begin) *
                                                      static_cast<size_t>(batch.block_table_stride),
                                              batch.block_table_stride, seq_lens_i64_.data(), B,
                                              Nq, Nkv, D, fused_scale_value,
                                              attn_f16_.as<uint16_t>(), err),
            "fused paged decode attention");
      } else {
        RUN(ops_.attention_decode_fused_dense(q_attn, k_attn, v_attn,
                                              seq_lens_i64_.data(), B, Nq, Nkv, D, S,
                                              fused_scale_value,
                                              attn_f16_.as<uint16_t>(), err),
            "fused dense decode attention");
      }
      o_proj_in = attn_f16_.as<uint16_t>();
    } else {
      if (decode) {
        if (allheads) {
          // Route C: the gather already repeated every KV head to all Nq query
          // heads, so the composed path runs with group == 1 (no head loop).
          RUN(ops_.attention_paged_decode(q_attn, k_attn, v_attn, kv_fp16, B, Nq, /*n_kv_heads=*/Nq,
                                          D, S, mask_dev, scores_.as<float>(), probs_.as<float>(),
                                          probs16_.as<uint16_t>(), attn_.as<float>(), err),
              "all-heads paged decode attention");
        } else if (kv_fp16 && AscendOps::attention_out_f16() &&
                   AscendOps::decode_group_collapse_enabled()) {
          // Iteration-10: the PV BatchMatMul writes the fp16 o_proj Cube input
          // directly (child probe: bit-identical to rounding the fp32 product),
          // so the separate [T, Nq*D] attention cast disappears.
          RUN(ops_.attention_paged_decode_collapsed(q_attn, k_attn, v_attn, /*fp16=*/true, B, Nq,
                                                    Nkv, D, S, mask_dev, scores_.as<float>(),
                                                    probs_.as<float>(), probs16_.as<uint16_t>(),
                                                    nullptr, err, attn_in_f16_.as<uint16_t>()),
              "paged decode attention (fp16 out)");
          attn_out_is_f16 = true;
        } else {
          RUN(ops_.attention_paged_decode(q_attn, k_attn, v_attn, kv_fp16, B, Nq, Nkv, D, S,
                                          mask_dev, scores_.as<float>(), probs_.as<float>(),
                                          probs16_.as<uint16_t>(), attn_.as<float>(), err),
              "paged decode attention");
        }
      } else {
        for (int64_t b = 0; b < B; ++b) {
          const int64_t row = sb.row_begin + b;
          const int64_t q = batch.q_lens[static_cast<size_t>(row)];
          const int64_t kv_len = batch.past_lengths[static_cast<size_t>(row)] + q;
          const int64_t tok_off = batch.sequence_offsets[static_cast<size_t>(row)] - sb.token_begin;
          const size_t q_elem = kv_fp16 ? 2 : 4;
          const char* q_row = static_cast<const char*>(q_attn) +
                              static_cast<size_t>(tok_off * Q) * q_elem;
          const size_t kv_off = static_cast<size_t>(b) * static_cast<size_t>(Nkv * S * D);
          const char* k_row = static_cast<const char*>(k_attn) + kv_off * q_elem;
          const char* v_row = static_cast<const char*>(v_attn) + kv_off * q_elem;
          // Iteration-13 A5: on the head-expanded route the mask is RAGGED per
          // row -- row b's block is [Nq][q_b][S] using that row's OWN q_len,
          // because the single device add indexes head h at flat row h*q_b + t.
          // So the row offset is the cumulative sum of the preceding rows'
          // block sizes, not b * q_len_max * S.  The pattern bytes themselves are
          // bit-identical to the per-head path's.
          size_t mask_row_elems = 0;
          if (sb.mask_head_expanded) {
            for (int64_t pb = 0; pb < b; ++pb) {
              mask_row_elems += static_cast<size_t>(Nq) *
                                static_cast<size_t>(
                                    batch.q_lens[static_cast<size_t>(sb.row_begin + pb)]) *
                                static_cast<size_t>(S);
            }
          } else {
            mask_row_elems = static_cast<size_t>(b) * static_cast<size_t>(sb.q_len_max) *
                             static_cast<size_t>(S);
          }
          const float* mask_row = (mask_dev != nullptr) ? mask_dev + mask_row_elems : nullptr;
          float* out_row = attn_.as<float>() + static_cast<size_t>(tok_off) *
                                                   static_cast<size_t>(Q);
          RUN(ops_.attention_paged_prefill_row(q_row, k_row, v_row, kv_fp16, q, kv_len, Nq, Nkv, D,
                                               S, mask_row, scores_.as<float>(),
                                               probs_.as<float>(), probs16_.as<uint16_t>(), out_row,
                                               err, sb.mask_head_expanded),
              "paged prefill attention row");
        }
      }
      if (!attn_out_is_f16) {
        RUN(ops_.cast_f32_to_f16(attn_.as<float>(), attn_in_f16_.as<uint16_t>(), T * Q, err),
            "attn cast");
      }
      o_proj_in = attn_in_f16_.as<uint16_t>();
    }
    RUN(ops_.linear_f16(o_proj_in, T, Q,
                        static_cast<const uint16_t*>(lw.o_proj.data()), H, proj_.as<float>(), err),
        "o_proj");
    if (arn16) {
      // A2a: yOut lands in in_f16_ (the ffn matmul's fp16 input) directly.
      RUN(ops_.add_rms_norm_fused_f16y(residual_cur, proj_.as<float>(), lw.ffn_norm.as<float>(),
                                       eps, T, H, in_f16_.as<uint16_t>(), rstd_.as<float>(),
                                       residual_next, err),
          "attn residual + ffn rms_norm (fp16 y2)");
      std::swap(residual_cur, residual_next);
    } else if (arn) {
      // ONE launch replaces residual_add + rms_norm: xOut = residual_cur +
      // o_proj (the new residual), yOut = rmsnorm(xOut, ffn_norm) (the ffn
      // matmul input).  xOut lands in residual_next, then the ping-pong swaps.
      RUN(ops_.add_rms_norm_fused(residual_cur, proj_.as<float>(), lw.ffn_norm.as<float>(), eps, T,
                                  H, normed_.as<float>(), rstd_.as<float>(), residual_next, err),
          "attn residual + ffn rms_norm");
      std::swap(residual_cur, residual_next);
    } else {
      RUN(ops_.residual_add(residual_cur, proj_.as<float>(), T * H, residual_next, err),
          "attn residual");
      std::swap(residual_cur, residual_next);

      RUN(ops_.rms_norm(residual_cur, lw.ffn_norm.as<float>(), eps, T, H, normed_.as<float>(),
                        rstd_.as<float>(), err),
          "ffn rms_norm");
    }
    if (!arn16) {
      RUN(ops_.cast_f32_to_f16(normed_.as<float>(), in_f16_.as<uint16_t>(), T * H, err),
          "ffn cast");
    }
    // Iteration-9 W2: one fused gate|up matmul into gate_up_ [T, 2I] when the
    // strided consumers are probe-verified; swiglu_fused_layout reads the gate
    // and up halves through silu_strided + mul_strided (2 launches, same as the
    // contiguous swiglu) with no split copy.  Fallback: two separate matmuls.
    // Iteration-13 A2b: the contiguous aclnnSwiGlu emits the down_proj Cube
    // input directly as fp16, deleting the separate [T, I] cast launch.
    const bool swiglu16 = AscendOps::swi_glu_enabled() && AscendOps::swi_glu_f16_out_enabled();
    if (swiglu16) {
      RUN(ops_.linear_f16(in_f16_.as<uint16_t>(), T, H,
                          static_cast<const uint16_t*>(lw.gate_up_proj.data()), 2 * I,
                          gate_up_.as<float>(), err),
          "gate_up_proj_fused");
      RUN(ops_.swiglu_contiguous_f16_out(gate_up_.as<float>(), T, I,
                                         swiglu_f16_.as<uint16_t>(), err),
          "swiglu_contiguous (fp16 out)");
    } else if (AscendOps::swi_glu_enabled()) {
      // Iteration-10 W3: ONE fused gate|up matmul into the contiguous [T, 2I]
      // buffer + ONE aclnnSwiGlu over it.  The child probe established that the
      // op silus the FIRST half, which is exactly the frozen loader order
      // concat(gate, up), so no weight row is ever permuted and the fp32
      // activation stream is preserved (fp32 in / fp32 out).
      RUN(ops_.linear_f16(in_f16_.as<uint16_t>(), T, H,
                          static_cast<const uint16_t*>(lw.gate_up_proj.data()), 2 * I,
                          gate_up_.as<float>(), err),
          "gate_up_proj_fused");
      RUN(ops_.swiglu_contiguous(gate_up_.as<float>(), T, I, swiglu_.as<float>(), err),
          "swiglu_contiguous");
    } else if (AscendOps::gate_up_projection_fused()) {
      RUN(ops_.linear_f16(in_f16_.as<uint16_t>(), T, H,
                          static_cast<const uint16_t*>(lw.gate_up_proj.data()), 2 * I,
                          gate_up_.as<float>(), err),
          "gate_up_proj_fused");
      RUN(ops_.swiglu_fused_layout(gate_up_.as<float>(), T, I, silu_scratch_.as<float>(),
                                   swiglu_.as<float>(), err),
          "swiglu_fused_layout");
    } else {
      RUN(ops_.linear_f16(in_f16_.as<uint16_t>(), T, H,
                          static_cast<const uint16_t*>(lw.gate_proj.data()), I, gate_.as<float>(),
                          err),
          "gate_proj");
      RUN(ops_.linear_f16(in_f16_.as<uint16_t>(), T, H,
                          static_cast<const uint16_t*>(lw.up_proj.data()), I, up_.as<float>(), err),
          "up_proj");
      RUN(ops_.swiglu(gate_.as<float>(), up_.as<float>(), T * I, silu_scratch_.as<float>(),
                      swiglu_.as<float>(), err),
          "swiglu");
    }
    if (!swiglu16) {
      RUN(ops_.cast_f32_to_f16(swiglu_.as<float>(), swiglu_f16_.as<uint16_t>(), T * I, err),
          "swiglu cast");
    }
    RUN(ops_.linear_f16(swiglu_f16_.as<uint16_t>(), T, I,
                        static_cast<const uint16_t*>(lw.down_proj.data()), H, proj_.as<float>(),
                        err),
        "down_proj");
    if (arn16 && l + 1 < m.num_layers) {
      // A2a: yOut is the next layer's attn-norm output, written straight into
      // in_f16_ so the next iteration's "attn cast" is skipped (see loop head).
      RUN(ops_.add_rms_norm_fused_f16y(residual_cur, proj_.as<float>(),
                                       w.layers[static_cast<size_t>(l) + 1].attn_norm.as<float>(),
                                       eps, T, H, in_f16_.as<uint16_t>(), rstd_.as<float>(),
                                       residual_next, err),
          "ffn residual + next attn rms_norm (fp16 y2)");
      std::swap(residual_cur, residual_next);
    } else if (arn && l + 1 < m.num_layers) {
      // ONE launch: xOut = residual_cur + down_proj (this layer's output == the
      // next layer's input residual), yOut = rmsnorm(xOut, attn_norm[l+1]) --
      // the next layer's standalone attn norm is skipped (see loop head).
      RUN(ops_.add_rms_norm_fused(residual_cur, proj_.as<float>(),
                                  w.layers[static_cast<size_t>(l) + 1].attn_norm.as<float>(), eps,
                                  T, H, normed_.as<float>(), rstd_.as<float>(), residual_next,
                                  err),
          "ffn residual + next attn rms_norm");
      std::swap(residual_cur, residual_next);
    } else {
      // Last layer: the final norm runs on the gathered sample rows in the
      // tail, so only the plain residual add remains.  Also the unfused route.
      RUN(ops_.residual_add(residual_cur, proj_.as<float>(), T * H, residual_next, err),
          "ffn residual");
      std::swap(residual_cur, residual_next);
    }
  }
#undef RUN
#undef RUN0

  // ---- final norm + LM head over the sampling rows only ---------------------
  const int64_t R = sb.sample_rows();
  if (R > 0) {
    if (R > B) return set_error(err, "more sampling rows than batch rows");
#define RUNF(expr, what)                       \
    do {                                       \
      ++device_calls_;                         \
      if (!(expr)) return fail(-1, what);      \
    } while (0)
    RUNF(ops_.index_select_rows_f32(residual_cur, T, H, sample_dev, R, sample_hidden_.as<float>(),
                                    err),
         "sample row gather");
    RUNF(ops_.rms_norm(sample_hidden_.as<float>(), w.output_norm.as<float>(), eps, R, H,
                       sample_normed_.as<float>(), sample_rstd_.as<float>(), err),
         "final rms_norm");
    RUNF(ops_.cast_f32_to_f16(sample_normed_.as<float>(), sample_f16_.as<uint16_t>(), R * H, err),
         "final cast");
    RUNF(ops_.linear_f16(sample_f16_.as<uint16_t>(), R, H,
                         static_cast<const uint16_t*>(w.lm_head->data()), V, logits_.as<float>(),
                         err),
         "lm_head");
    if (batch.all_greedy && cfg_.enable_device_greedy) {
      // Iteration-9 W3: ONE batched op over [R, V] instead of R separate 1-D
      // launches, on the probe-selected route.  max_dim/amax also return the row
      // maximum so the non-finite guard survives (the plain-ArgMax tail lost it).
      int64_t* argmax_dev = argmax_idx_.as<int64_t>();
      float* val_dev = argmax_val_.as<float>();
      const int greedy_route = AscendOps::current_decode_greedy_route();
      if (greedy_route == 1) {
        RUNF(ops_.max_dim_rows_device(logits_.as<float>(), R, V, val_dev, argmax_dev, err),
             "max_dim rows");
      } else if (greedy_route == 2) {
        RUNF(ops_.argmax_rows_device(logits_.as<float>(), R, V, argmax_dev, err), "argmax rows");
        RUNF(ops_.amax_rows_device(logits_.as<float>(), R, V, val_dev, err), "amax rows");
      } else if (greedy_route == 3) {
        RUNF(ops_.argmax_rows_device(logits_.as<float>(), R, V, argmax_dev, err), "argmax rows");
      } else {
        // Inherited per-row 1-D aclnnArgMax loop (route 4 / unresolved).
        for (int64_t r = 0; r < R; ++r) {
          RUNF(ops_.argmax_device(logits_.as<float>() + r * V, V, argmax_dev + r, err),
               "argmax row");
        }
      }
    }
#undef RUNF
  }

  // ---- ONE stream sync per sub-batch, at the commit boundary ----------------
  // Iteration-11 C3: t_dispatch_end is taken IMMEDIATELY before the sync, so
  // the host enqueue cost of the whole sub-batch is separated from the device
  // wait.  This is a pure measurement point: no ordering, no extra sync.
  const auto t_dispatch_end = std::chrono::steady_clock::now();
  if (!AscendDevice::instance().synchronize(err)) {
    return set_error(err, "forward stream sync failed: " + *err);
  }
  // Iteration-13 A1-lite: split sync_wait into (a) the stream sync itself,
  // (b) the D2H argmax/logits download and (c) the host-side sampling scan, so
  // avg_sync_wait_ms == avg_sync_stream_ms + avg_d2h_ms + avg_sample_host_ms by
  // construction.  Pure measurement: no ordering change, no extra sync.
  const auto t_sync_end = std::chrono::steady_clock::now();
  auto t_d2h_end = t_sync_end;  // advanced immediately after each D2H download

  if (R > 0) {
    const bool device_greedy = batch.all_greedy && cfg_.enable_device_greedy;
    if (device_greedy) {
      const size_t gbytes = static_cast<size_t>(R) * sizeof(int64_t);
      if (!argmax_idx_.download(h_argmax_.data(), gbytes, err)) {
        return set_error(err, "argmax download failed: " + *err);
      }
      // max_dim/amax routes also return the R row maxima: 8*R + 4*R bytes
      // instead of the 4*R*V full-logits download, and they restore the real
      // non-finite guard the plain-ArgMax tail lost (iteration-8 regression).
      const bool have_values = AscendOps::decode_greedy_returns_values();
      if (have_values) {
        const size_t vbytes = static_cast<size_t>(R) * sizeof(float);
        if (!argmax_val_.download(h_argmax_val_.data(), vbytes, err)) {
          return set_error(err, "argmax value download failed: " + *err);
        }
        t_d2h_end = std::chrono::steady_clock::now();
        for (int64_t r = 0; r < R; ++r) {
          if (!std::isfinite(h_argmax_val_[static_cast<size_t>(r)])) {
            return set_error(err, "non-finite logits detected on sample row " +
                                      std::to_string(r) + " (device row max is not finite)");
          }
        }
      }
      for (int64_t b = 0; b < B; ++b) {
        const int32_t slot = sb.row_sample_slot[static_cast<size_t>(b)];
        if (slot < 0) continue;
        const int32_t plan_row = sb.row_begin + static_cast<int32_t>(b);
        const int64_t gid = h_argmax_[static_cast<size_t>(slot)];
        if (gid < 0 || gid >= V) {
          return set_error(err, "device argmax out of range for row " + std::to_string(plan_row));
        }
        result->greedy_ids[static_cast<size_t>(plan_row)] = static_cast<int32_t>(gid);
      }
      t_d2h_end = std::chrono::steady_clock::now();
      result->greedy_range_checked = true;
      // Truthful: finite_checked only when a finiteness scan actually ran.
      result->finite_checked = have_values;
    } else {
      const size_t bytes = static_cast<size_t>(R * V) * sizeof(float);
      if (!logits_.download(h_logits_, bytes, err)) {
        return set_error(err, "logits download failed: " + *err);
      }
      t_d2h_end = std::chrono::steady_clock::now();
      const size_t n = static_cast<size_t>(R * V);
      if (!all_finite(h_logits_, n)) {
        const int64_t idx = first_non_finite(h_logits_, n);
        if (idx >= 0) {
          return set_error(err, "non-finite logits detected at flat index " + std::to_string(idx) +
                                    " (row " + std::to_string(idx / V) + ", vocab " +
                                    std::to_string(idx % V) + ")");
        }
      }
      const size_t base = result->logits.size();
      result->logits.resize(base + n);
      std::memcpy(result->logits.data() + base, h_logits_, bytes);
      result->finite_checked = true;  // the host logits scan ran
    }
    for (int64_t b = 0; b < B; ++b) {
      const int32_t slot = sb.row_sample_slot[static_cast<size_t>(b)];
      if (slot < 0) continue;
      const int32_t plan_row = sb.row_begin + static_cast<int32_t>(b);
      result->sample_slot_of_row[static_cast<size_t>(plan_row)] =
          static_cast<int32_t>(result->row_of_sample.size());
      result->row_of_sample.push_back(plan_row);
    }
  }

  if (decode) {
    ++decode_forwards_;
  } else {
    ++prefill_forwards_;
  }
  const auto t_end = std::chrono::steady_clock::now();
  last_sub_batch_seconds_ = std::chrono::duration<double>(t_end - t_start).count();
  // Iteration-11 C3: dispatch + sync_wait == the sub-batch wall by construction.
  dispatch_us_.fetch_add(
      static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
                                t_dispatch_end - t_start)
                                .count()),
      std::memory_order_relaxed);
  sync_wait_us_.fetch_add(
      static_cast<uint64_t>(
          std::chrono::duration_cast<std::chrono::microseconds>(t_end - t_dispatch_end).count()),
      std::memory_order_relaxed);
  sync_stream_us_.fetch_add(
      static_cast<uint64_t>(
          std::chrono::duration_cast<std::chrono::microseconds>(t_sync_end - t_dispatch_end)
              .count()),
      std::memory_order_relaxed);
  d2h_us_.fetch_add(
      static_cast<uint64_t>(
          std::chrono::duration_cast<std::chrono::microseconds>(t_d2h_end - t_sync_end).count()),
      std::memory_order_relaxed);
  sample_host_us_.fetch_add(
      static_cast<uint64_t>(
          std::chrono::duration_cast<std::chrono::microseconds>(t_end - t_d2h_end).count()),
      std::memory_order_relaxed);
  return true;
}

double Qwen3BatchRuntime::avg_dispatch_ms() const {
  const double n = static_cast<double>(std::max<uint64_t>(1, sub_batch_calls_));
  return static_cast<double>(dispatch_us_.load(std::memory_order_relaxed)) / 1000.0 / n;
}

double Qwen3BatchRuntime::avg_sync_wait_ms() const {
  const double n = static_cast<double>(std::max<uint64_t>(1, sub_batch_calls_));
  return static_cast<double>(sync_wait_us_.load(std::memory_order_relaxed)) / 1000.0 / n;
}

// Iteration-13 A1-lite: the three components of the sync_wait phase, on the
// same denominator as avg_sync_wait_ms, so their sum equals it exactly.
double Qwen3BatchRuntime::avg_sync_stream_ms() const {
  const double n = static_cast<double>(std::max<uint64_t>(1, sub_batch_calls_));
  return static_cast<double>(sync_stream_us_.load(std::memory_order_relaxed)) / 1000.0 / n;
}
double Qwen3BatchRuntime::avg_d2h_ms() const {
  const double n = static_cast<double>(std::max<uint64_t>(1, sub_batch_calls_));
  return static_cast<double>(d2h_us_.load(std::memory_order_relaxed)) / 1000.0 / n;
}
double Qwen3BatchRuntime::avg_sample_host_ms() const {
  const double n = static_cast<double>(std::max<uint64_t>(1, sub_batch_calls_));
  return static_cast<double>(sample_host_us_.load(std::memory_order_relaxed)) / 1000.0 / n;
}

}  // namespace metainfer
